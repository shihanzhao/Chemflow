"""
strain_energy_eval.py  (任务3: 能量评测口径改造, 2026-06-19)
===========================================================
POSECHECK 构象 strain energy (SE) 的**独立评测**工具, 用来在能量面板里
**替换 MacroModel 的 势能(pot) + 扭转(tor) 两列**。能量面板新口径 = {Vina, SE, Glide}。

参考: Harris et al., "Benchmarking Generated Poses" (POSECHECK)。
  SE = E_UFF(生成姿态) - E_UFF(无约束弛豫), 只算配体, RDKit UFF。

设计要点:
  - **torch-free**: 只依赖 rdkit + numpy, 可在 .156 CPU 评测机直接跑 (不像 reward_functions.py 带 torch)。
  - **在生成原始姿态上算**: 读未经 LigPrep 处理的生成 SDF (LigPrep 会改几何/质子化 → 污染应变)。
  - **同口径可跑 baseline**: 对 baseline 的 SDF 同样跑, 保证 paper 对比公平 (方法学红线)。
  - **算法与 RL reward 完全一致**: 与 `RLutils/reward_functions.py:strain_energy` 同一 UFF 实现
    (单一真源原则; 改一处记得两处同步)。

报数口径 (与 能量评测资产明细 §6 一致): SE 重尾 → 主报 **median**; 另给 iter-3σ mean/std/drop_pct。

用法:
    # 在 .156 (或任何有 rdkit 的机器) 上:
    python strain_energy_eval.py \
        --benchmark_dir /home/ZhaoSH/benchmark_split \
        --out_dir       /home/ZhaoSH/benchmark_split/strain_eval \
        [--sdf_name generated_mols.sdf] [--per_mol]
"""
import argparse
import csv
import glob
import math
import os

import numpy as np
from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger

RDLogger.DisableLog("rdApp.*")


# ---------------------------------------------------------------------------
# 核心: SE 计算 (与 RLutils.reward_functions.strain_energy 同一算法, 保持同步)
# ---------------------------------------------------------------------------
def strain_energy(mol, max_iters: int = 200):
    """SE = E_UFF(pose) - E_UFF(无约束弛豫); 只算配体; >=0; None=算不出。
    方法学: 弛豫仅作参照算 E_relaxed, 报告的是 as-generated 姿态的应变 (不改坐标,
    无法靠弛豫刷分)。"""
    if mol is None or mol.GetNumConformers() == 0:
        return None
    try:
        molH = Chem.AddHs(mol, addCoords=True)
        ff_pose = AllChem.UFFGetMoleculeForceField(molH)
        if ff_pose is None:
            return None
        e_pose = float(ff_pose.CalcEnergy())
        relaxed = Chem.Mol(molH)
        ff_relax = AllChem.UFFGetMoleculeForceField(relaxed)
        if ff_relax is None:
            return None
        ff_relax.Minimize(maxIts=max_iters)
        e_relaxed = float(ff_relax.CalcEnergy())
        return float(max(0.0, e_pose - e_relaxed))
    except Exception:
        return None


# ---------------------------------------------------------------------------
# 迭代 3σ 截断 (与能量主表 energy_3sigma_global_iter 同口径)
# ---------------------------------------------------------------------------
def iter_3sigma(values, max_iter: int = 10):
    a = np.asarray(values, dtype=float)
    a = a[np.isfinite(a)]
    n_raw = len(a)
    if n_raw == 0:
        return dict(n_raw=0, raw_mean=float("nan"), n_kept=0, mean_3sigma=float("nan"),
                    std_3sigma=float("nan"), median=float("nan"), drop_pct=float("nan"))
    raw_mean = float(a.mean())
    kept = a.copy()
    for _ in range(max_iter):
        mu, sd = kept.mean(), kept.std()
        if sd == 0:
            break
        m = (kept >= mu - 3 * sd) & (kept <= mu + 3 * sd)
        if m.all():
            break
        kept = kept[m]
    return dict(
        n_raw=n_raw,
        raw_mean=raw_mean,
        n_kept=len(kept),
        mean_3sigma=float(kept.mean()),
        std_3sigma=float(kept.std()),
        median=float(np.median(a)),          # median 用全量 (重尾指标主报值)
        drop_pct=float(100.0 * (n_raw - len(kept)) / n_raw),
    )


# ---------------------------------------------------------------------------
# SDF 发现 + 遍历
# ---------------------------------------------------------------------------
def collect_pocket_sdfs(benchmark_dir, sdf_name):
    """返回 {pocket_name: [sdf_path,...]}。优先每口袋合并 SDF, 退回 mol_*.sdf。"""
    out = {}
    merged = sorted(glob.glob(os.path.join(benchmark_dir, "*", sdf_name)))
    if merged:
        for p in merged:
            out[os.path.basename(os.path.dirname(p))] = [p]
        return out
    for p in sorted(glob.glob(os.path.join(benchmark_dir, "*", "mol_*.sdf"))):
        pk = os.path.basename(os.path.dirname(p))
        out.setdefault(pk, []).append(p)
    return out


def mols_from(sdf_paths):
    for p in sdf_paths:
        try:
            supp = Chem.SDMolSupplier(p, removeHs=False, sanitize=True)
        except Exception:
            continue
        for m in supp:
            if m is not None:
                yield m


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_dir", required=True, help="含每口袋子目录的采样根目录")
    ap.add_argument("--out_dir", required=True, help="输出 CSV 目录")
    ap.add_argument("--sdf_name", default="generated_mols.sdf")
    ap.add_argument("--max_iters", type=int, default=200)
    ap.add_argument("--per_mol", action="store_true", help="额外写逐分子 SE (供与 vina/Glide 按分子合并)")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    pockets = collect_pocket_sdfs(args.benchmark_dir, args.sdf_name)
    if not pockets:
        print(f"[ERR] {args.benchmark_dir} 下没找到 {args.sdf_name} 或 mol_*.sdf")
        return
    print(f"[info] {len(pockets)} 个口袋, 开始算 SE ...")

    per_pocket_rows = []
    all_se = []
    per_mol_rows = []
    for pk, sdfs in sorted(pockets.items()):
        ses = []
        for idx, m in enumerate(mols_from(sdfs)):
            se = strain_energy(m, max_iters=args.max_iters)
            if se is None:
                continue
            ses.append(se)
            if args.per_mol:
                per_mol_rows.append((pk, idx, f"{se:.4f}"))
        if not ses:
            continue
        all_se.extend(ses)
        st = iter_3sigma(ses)
        per_pocket_rows.append((pk, len(ses), f"{st['median']:.4f}",
                                f"{st['mean_3sigma']:.4f}", f"{st['std_3sigma']:.4f}",
                                f"{st['drop_pct']:.2f}"))
        print(f"  {pk:<32} n={len(ses):4d}  median SE={st['median']:.2f}")

    # 逐口袋
    pp = os.path.join(args.out_dir, "strain_energy_per_pocket.csv")
    with open(pp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pocket", "n_mols", "se_median", "se_mean_3sigma", "se_std_3sigma", "se_drop_pct"])
        w.writerows(per_pocket_rows)

    # 全局 iter-3σ
    g = iter_3sigma(all_se)
    gp = os.path.join(args.out_dir, "strain_energy_global.csv")
    with open(gp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["metric", "n_raw", "raw_mean", "n_kept", "mean_3sigma", "std_3sigma", "median", "drop_pct"])
        w.writerow(["strain_energy", g["n_raw"], f"{g['raw_mean']:.4f}", g["n_kept"],
                    f"{g['mean_3sigma']:.4f}", f"{g['std_3sigma']:.4f}",
                    f"{g['median']:.4f}", f"{g['drop_pct']:.2f}"])

    if args.per_mol:
        mp = os.path.join(args.out_dir, "strain_energy_per_mol.csv")
        with open(mp, "w", newline="") as f:
            w = csv.writer(f)
            w.writerow(["pocket", "mol_idx", "strain_energy"])
            w.writerows(per_mol_rows)

    print("\n===== 全局 SE (kcal/mol) =====")
    print(f"  分子 {g['n_raw']}  ->  median {g['median']:.2f}  |  iter-3σ mean {g['mean_3sigma']:.2f} "
          f"± {g['std_3sigma']:.2f}  (drop {g['drop_pct']:.1f}%)")
    print(f"[out] {pp}\n[out] {gp}" + (f"\n[out] {mp}" if args.per_mol else ""))
    print("\n报数: SE 重尾, paper 主报 median; per-pocket-mean 口径用 per_pocket.csv 跨口袋平均。")


if __name__ == "__main__":
    main()
