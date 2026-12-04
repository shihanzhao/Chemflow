"""扫描现有 LMDB，按 93 个 benchmark pocket 划分 train/val/test 索引。

不重建 LMDB — 只输出索引文件，训练时用 Subset 过滤。

逻辑:
  1. 遍历 LMDB 每条记录的 meta.protein_filename → 提取 pocket 目录名
  2. 属于 93 个 benchmark pocket 的条目 → test（排除出训练）
  3. 从剩余 pocket 中随机留出 --n_val 个 pocket → val（早停/过拟合监控）
  4. 其余 → train
  5. 输出 clean_split.pt = {train_indices, val_indices, test_indices,
                            train_pockets, val_pockets, test_pockets}
     + 自检报告

用法 (lthpc):
  cd /nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
  python -m optdiffusion.prep_clean_split_v2 \
      --lmdb /nvme/zhaosh/data/lmdb_v2_clean/crossdocked_pocket10_v2clean.lmdb \
      --benchmark_dir /nvme/zhaosh/benchmark/pockets \
      --out /nvme/zhaosh/data/clean_split_v2.pt \
      --n_val 30 --seed 42
"""
import argparse
import lmdb
import os
import pickle
import random
from collections import defaultdict

import torch


def pocket_dir_from_fn(protein_filename: str) -> str:
    """从 'ABL2_HUMAN_274_551_0/4dht_A_rec.pdb' 提取 'ABL2_HUMAN_274_551_0'"""
    return str(protein_filename).split("/")[0]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--lmdb", required=True, help="现有全量 LMDB 路径")
    ap.add_argument("--benchmark_dir", required=True,
                    help="benchmark pocket 目录 (含 *_pocket.pdb)")
    ap.add_argument("--out", required=True, help="输出 clean_split.pt 路径")
    ap.add_argument("--n_val", type=int, default=30,
                    help="从 train 留出几个 pocket 当 validation")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    # ── 1. 获取 93 个 benchmark pocket 名 ──
    bench_pockets = set()
    for f in os.listdir(args.benchmark_dir):
        if f.endswith("_pocket.pdb"):
            bench_pockets.add(f.replace("_pocket.pdb", ""))
        elif os.path.isdir(os.path.join(args.benchmark_dir, f)):
            bench_pockets.add(f)
    print(f"[split] benchmark pocket 数: {len(bench_pockets)}")

    # ── 2. 遍历 LMDB，按 pocket 归类 ──
    db = lmdb.open(args.lmdb, map_size=100*(1024**3),
                   create=False, subdir=False, readonly=True,
                   lock=False, readahead=False, meminit=False)
    pocket_to_indices = defaultdict(list)
    n_total = 0
    with db.begin() as txn:
        cursor = txn.cursor()
        for key, val in cursor:
            idx = int(key.decode())
            rec = pickle.loads(val)
            pdir = pocket_dir_from_fn(rec["meta"]["protein_filename"])
            pocket_to_indices[pdir].append(idx)
            n_total += 1
    db.close()
    print(f"[split] LMDB 总条目: {n_total}, 唯一 pocket 目录: {len(pocket_to_indices)}")

    # ── 3. 划分 ──
    test_pockets = sorted(bench_pockets & set(pocket_to_indices.keys()))
    bench_not_in_lmdb = bench_pockets - set(pocket_to_indices.keys())
    non_test_pockets = sorted(set(pocket_to_indices.keys()) - bench_pockets)

    print(f"[split] benchmark pocket 在 LMDB 中: {len(test_pockets)}")
    if bench_not_in_lmdb:
        print(f"[split] benchmark pocket 不在 LMDB 中 ({len(bench_not_in_lmdb)}): "
              f"{sorted(bench_not_in_lmdb)[:5]}...")

    # 从 non-test 随机留 val
    rng = random.Random(args.seed)
    rng.shuffle(non_test_pockets)
    val_pockets = sorted(non_test_pockets[:args.n_val])
    train_pockets = sorted(non_test_pockets[args.n_val:])

    # 索引列表
    test_indices = sorted(sum((pocket_to_indices[p] for p in test_pockets), []))
    val_indices = sorted(sum((pocket_to_indices[p] for p in val_pockets), []))
    train_indices = sorted(sum((pocket_to_indices[p] for p in train_pockets), []))

    # ── 4. 自检 ──
    assert len(set(train_indices) & set(val_indices)) == 0, "train/val 重叠!"
    assert len(set(train_indices) & set(test_indices)) == 0, "train/test 重叠!"
    assert len(set(val_indices) & set(test_indices)) == 0, "val/test 重叠!"
    assert len(train_indices) + len(val_indices) + len(test_indices) == n_total, \
        f"条目总数不匹配: {len(train_indices)}+{len(val_indices)}+{len(test_indices)} != {n_total}"
    print(f"[split] ✓ train/val/test 两两不相交, 总数校验通过")

    print(f"\n[split] 最终划分:")
    print(f"  train: {len(train_indices)} 条 / {len(train_pockets)} pocket")
    print(f"  val:   {len(val_indices)} 条 / {len(val_pockets)} pocket")
    print(f"  test:  {len(test_indices)} 条 / {len(test_pockets)} pocket (= benchmark, 排除出训练)")

    # ── 5. 存盘 ──
    out = {
        "train_indices": train_indices,
        "val_indices": val_indices,
        "test_indices": test_indices,
        "train_pockets": train_pockets,
        "val_pockets": val_pockets,
        "test_pockets": test_pockets,
    }
    torch.save(out, args.out)
    print(f"\n[split] 已保存 → {args.out}")
    print("[split] 下一步: 用 --clean_split 参数启动训练 (pl_train_flow_v2.py 会自动 Subset)")


if __name__ == "__main__":
    main()
