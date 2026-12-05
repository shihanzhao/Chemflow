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


def strain_energy(mol, max_iters: int = 200):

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
        median=float(np.median(a)),
        drop_pct=float(100.0 * (n_raw - len(kept)) / n_raw),
    )


def collect_pocket_sdfs(benchmark_dir, sdf_name):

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
    ap.add_argument("--benchmark_dir", required=True, help='Generated-molecule directory with pocket subdirectories.')
    ap.add_argument("--out_dir", required=True, help='Output directory.')
    ap.add_argument("--sdf_name", default="generated_mols.sdf")
    ap.add_argument("--max_iters", type=int, default=200)
    ap.add_argument("--per_mol", action="store_true", help='Write per-molecule strain-energy results.')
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


    pp = os.path.join(args.out_dir, "strain_energy_per_pocket.csv")
    with open(pp, "w", newline="") as f:
        w = csv.writer(f)
        w.writerow(["pocket", "n_mols", "se_median", "se_mean_3sigma", "se_std_3sigma", "se_drop_pct"])
        w.writerows(per_pocket_rows)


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
    print('Global SE median is reported above. Per-pocket statistics are saved in per_pocket.csv.')


if __name__ == "__main__":
    main()
