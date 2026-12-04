import argparse
import lmdb
import os
import pickle
import random
from collections import defaultdict

import torch


def pocket_dir_from_fn(protein_filename: str) -> str:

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


    bench_pockets = set()
    for f in os.listdir(args.benchmark_dir):
        if f.endswith("_pocket.pdb"):
            bench_pockets.add(f.replace("_pocket.pdb", ""))
        elif os.path.isdir(os.path.join(args.benchmark_dir, f)):
            bench_pockets.add(f)
    print(f"[split] benchmark pocket 数: {len(bench_pockets)}")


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


    test_pockets = sorted(bench_pockets & set(pocket_to_indices.keys()))
    bench_not_in_lmdb = bench_pockets - set(pocket_to_indices.keys())
    non_test_pockets = sorted(set(pocket_to_indices.keys()) - bench_pockets)

    print(f"[split] benchmark pocket 在 LMDB 中: {len(test_pockets)}")
    if bench_not_in_lmdb:
        print(f"[split] benchmark pocket 不在 LMDB 中 ({len(bench_not_in_lmdb)}): "
              f"{sorted(bench_not_in_lmdb)[:5]}...")


    rng = random.Random(args.seed)
    rng.shuffle(non_test_pockets)
    val_pockets = sorted(non_test_pockets[:args.n_val])
    train_pockets = sorted(non_test_pockets[args.n_val:])


    test_indices = sorted(sum((pocket_to_indices[p] for p in test_pockets), []))
    val_indices = sorted(sum((pocket_to_indices[p] for p in val_pockets), []))
    train_indices = sorted(sum((pocket_to_indices[p] for p in train_pockets), []))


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
