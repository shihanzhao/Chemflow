#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""score_druglikeness.py — 对 93-pocket benchmark SDF 计算类药五指标
==============================================================
指标:
  Lipinski (0~5 整数)  : MW<=500, LogP<=5, HBA<=10, HBD<=5, TPSA<=140 各 +1
  SA       (0~1)      : sa_norm = (10 - sascorer.calculateScore) / 9
  LogP                 : Crippen.MolLogP 原始值
  QED                  : rdkit.Chem.QED.qed
聚合: 两套口径同时给
  per_pocket_means : 先 pocket 内 mean, 再对 93 个 pocket-mean 求 mean/var
  pooled_all       : 把所有 valid mol 合并成一池求 mean/var
方差均用样本方差 (ddof=1). sanitize fail 直接 skip.
SDF 读取强制 removeHs=True (sascorer 用 Morgan fp 比对 fragment 库,
显式 H 会让 atom-env hash 全部错位; baseline 都按 heavy-atom-only 计算).
"""
from __future__ import annotations
import argparse, csv, os, sys, math
from pathlib import Path
from typing import List, Dict, Optional, Tuple
import numpy as np


def _candidate_sascorer_dirs() -> List[Path]:
    cands: List[Path] = []
    if os.environ.get("SASCORER_DIR"):
        cands.append(Path(os.environ["SASCORER_DIR"]))
    try:
        from rdkit.Chem import RDConfig
        cands.append(Path(RDConfig.RDContribDir) / "SA_Score")
    except Exception:
        pass
    cp = os.environ.get("CONDA_PREFIX")
    if cp:
        cands.append(Path(cp) / "share" / "RDKit" / "Contrib" / "SA_Score")
    try:
        import rdkit
        cands.append(Path(rdkit.__path__[0]) / "Contrib" / "SA_Score")
    except Exception:
        pass
    cands += [Path("/usr/share/RDKit/Contrib/SA_Score"),
              Path("/opt/conda/share/RDKit/Contrib/SA_Score")]
    return cands


def import_sascorer(explicit_dir: Optional[str] = None):
    cands: List[Path] = []
    if explicit_dir:
        cands.append(Path(explicit_dir))
    cands += _candidate_sascorer_dirs()
    seen, tried = set(), []
    for d in cands:
        if str(d) in seen:
            continue
        seen.add(str(d))
        tried.append(d)
        if not d.exists():
            continue
        f = d / "sascorer.py"
        if not f.exists():
            continue
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
        try:
            import sascorer
            print(f"[sascorer] loaded: {f}")
            return sascorer
        except Exception as exc:
            print(f"[sascorer] found {f} but import failed: {exc}")
    raise RuntimeError("[sascorer] not found, tried: " + "; ".join(str(p) for p in tried))


def _lipinski_count(mol) -> int:
    from rdkit.Chem import Descriptors, Lipinski, Crippen
    n = 0
    n += int(Descriptors.MolWt(mol) <= 500.0)
    n += int(Crippen.MolLogP(mol) <= 5.0)
    n += int(Lipinski.NumHAcceptors(mol) <= 10)
    n += int(Lipinski.NumHDonors(mol) <= 5)
    n += int(Descriptors.TPSA(mol) <= 140.0)
    return n


def compute_metrics_for_mol(mol, sascorer) -> Optional[Dict[str, float]]:
    from rdkit.Chem import Crippen, QED
    try:
        lip = _lipinski_count(mol)
        sa_raw = sascorer.calculateScore(mol)
        sa_norm = (10.0 - sa_raw) / 9.0
        sa_norm = float(min(max(sa_norm, 0.0), 1.0))
        return {
            "lipinski": float(lip),
            "sa_norm": sa_norm,
            "sa_raw": float(sa_raw),
            "logp": float(Crippen.MolLogP(mol)),
            "qed": float(QED.qed(mol)),
        }
    except Exception:
        return None


def iter_mols_in_sdf(path: Path):
    from rdkit import Chem
    try:
        suppl = Chem.SDMolSupplier(str(path), sanitize=True, removeHs=True)
    except Exception:
        return
    for mol in suppl:
        if mol is None:
            continue
        try:
            mol = Chem.RemoveHs(mol)
        except Exception:
            pass
        yield mol


def find_pockets(benchmark_dir: Path) -> List[Path]:
    subs = []
    for p in sorted(benchmark_dir.iterdir()):
        if not p.is_dir():
            continue
        if any(p.glob("mol_*.sdf")):
            subs.append(p)
    return subs


METRIC_KEYS = ["lipinski", "sa_norm", "logp", "qed"]
METRIC_LABELS = {"lipinski": "Lipinski(0-5)", "sa_norm": "SA(0-1)",
                 "logp": "LogP", "qed": "QED"}


def _stats(values: List[float]) -> Tuple[float, float, int]:
    n = len(values)
    if n == 0:
        return float("nan"), float("nan"), 0
    if n == 1:
        return float(values[0]), float("nan"), 1
    return float(np.mean(values)), float(np.var(values, ddof=1)), n


def process_one_pocket(pocket_dir: Path, sascorer, pattern: str = "mol_*.sdf") -> Dict:
    per_mol: List[Dict[str, float]] = []
    n_read = 0
    for sdf in sorted(pocket_dir.glob(pattern)):
        for mol in iter_mols_in_sdf(sdf):
            n_read += 1
            m = compute_metrics_for_mol(mol, sascorer)
            if m is not None:
                per_mol.append(m)
    row = {"pocket_id": pocket_dir.name, "n_total_read": n_read, "n_valid": len(per_mol)}
    for k in METRIC_KEYS:
        mean, var, _ = _stats([m[k] for m in per_mol])
        row[f"{k}_mean"] = mean
        row[f"{k}_var"] = var
    row["sa_raw_mean"], row["sa_raw_var"], _ = _stats([m["sa_raw"] for m in per_mol])
    return {"row": row, "per_mol": per_mol}


def aggregate(per_pocket_rows: List[Dict], all_mol_records: List[Dict[str, float]]) -> List[Dict]:
    out = []
    for k in METRIC_KEYS:
        pocket_means = [r[f"{k}_mean"] for r in per_pocket_rows
                        if not math.isnan(r[f"{k}_mean"])]
        m_pp, v_pp, n_pp = _stats(pocket_means)
        pooled = [m[k] for m in all_mol_records]
        m_po, v_po, n_po = _stats(pooled)
        out.append({"metric": METRIC_LABELS[k], "n_pockets": n_pp,
                    "per_pocket_mean": m_pp, "per_pocket_var": v_pp,
                    "n_molecules": n_po, "pooled_mean": m_po, "pooled_var": v_po})
    return out


def _fmt(v) -> str:
    if v is None:
        return "-"
    if isinstance(v, float):
        if math.isnan(v):
            return "nan"
        if abs(v) >= 1000 or (abs(v) < 0.01 and v != 0):
            return f"{v:.4g}"
        return f"{v:.4f}"
    return str(v)


def print_per_pocket(rows: List[Dict]) -> None:
    headers = ["pocket_id", "n", "lip_mean", "lip_var", "sa_mean", "sa_var",
               "logp_mean", "logp_var", "qed_mean", "qed_var"]
    table = [headers]
    for r in rows:
        table.append([r["pocket_id"], str(r["n_valid"]),
                      _fmt(r["lipinski_mean"]), _fmt(r["lipinski_var"]),
                      _fmt(r["sa_norm_mean"]), _fmt(r["sa_norm_var"]),
                      _fmt(r["logp_mean"]), _fmt(r["logp_var"]),
                      _fmt(r["qed_mean"]), _fmt(r["qed_var"])])
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    sep = "  ".join("-" * w for w in widths)
    print(sep)
    for i, row in enumerate(table):
        print("  ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print(sep)
    print(sep)


def print_aggregate(rows: List[Dict]) -> None:
    headers = ["metric", "n_pockets", "per_pocket_mean", "per_pocket_var",
               "n_mols", "pooled_mean", "pooled_var"]
    table = [headers]
    for r in rows:
        table.append([r["metric"], str(r["n_pockets"]),
                      _fmt(r["per_pocket_mean"]), _fmt(r["per_pocket_var"]),
                      str(r["n_molecules"]),
                      _fmt(r["pooled_mean"]), _fmt(r["pooled_var"])])
    widths = [max(len(row[i]) for row in table) for i in range(len(headers))]
    sep = "  ".join("-" * w for w in widths)
    print(sep)
    for i, row in enumerate(table):
        print("  ".join(row[j].ljust(widths[j]) for j in range(len(headers))))
        if i == 0:
            print(sep)
    print(sep)


def write_csv(path: Path, fieldnames: List[str], rows: List[Dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fieldnames)
        w.writeheader()
        for r in rows:
            w.writerow(r)


def parse_args():
    p = argparse.ArgumentParser()
    p.add_argument("--benchmark_dir", required=True)
    p.add_argument("--output_dir", required=True)
    p.add_argument("--pattern", default="mol_*.sdf")
    p.add_argument("--sascorer_dir", default=None)
    p.add_argument("--quiet", action="store_true")
    return p.parse_args()


def main():
    args = parse_args()
    bench = Path(args.benchmark_dir).expanduser().resolve()
    out_dir = Path(args.output_dir).expanduser().resolve()
    if not bench.exists():
        sys.exit(f"[fatal] benchmark_dir not found: {bench}")
    out_dir.mkdir(parents=True, exist_ok=True)
    sascorer = import_sascorer(args.sascorer_dir)
    pockets = find_pockets(bench)
    if not pockets:
        sys.exit(f"[fatal] no pocket subdir with {args.pattern} under {bench}")
    print(f"[info] found {len(pockets)} pocket subdirs")

    per_pocket_rows: List[Dict] = []
    all_mol_records: List[Dict[str, float]] = []
    n_skip_pocket_empty = 0
    for i, pdir in enumerate(pockets):
        res = process_one_pocket(pdir, sascorer, pattern=args.pattern)
        row = res["row"]
        per_pocket_rows.append(row)
        all_mol_records.extend(res["per_mol"])
        if row["n_valid"] == 0:
            n_skip_pocket_empty += 1
        if (i + 1) % 10 == 0 or i + 1 == len(pockets):
            print(f"  [{i+1}/{len(pockets)}] {pdir.name}: n_valid={row['n_valid']}/{row['n_total_read']}")

    write_csv(out_dir / "per_pocket.csv",
              ["pocket_id", "n_total_read", "n_valid",
               "lipinski_mean", "lipinski_var",
               "sa_norm_mean", "sa_norm_var",
               "sa_raw_mean", "sa_raw_var",
               "logp_mean", "logp_var",
               "qed_mean", "qed_var"], per_pocket_rows)
    agg_rows = aggregate(per_pocket_rows, all_mol_records)
    write_csv(out_dir / "aggregate.csv",
              ["metric", "n_pockets", "per_pocket_mean", "per_pocket_var",
               "n_molecules", "pooled_mean", "pooled_var"], agg_rows)

    if not args.quiet:
        print("\n=== Per-pocket table ===")
        print_per_pocket(per_pocket_rows)
    print("\n=== Aggregate (across pockets) ===")
    print_aggregate(agg_rows)

    n_total_valid = sum(r["n_valid"] for r in per_pocket_rows)
    n_total_read = sum(r["n_total_read"] for r in per_pocket_rows)
    print(f"\n[summary] pockets={len(per_pocket_rows)}  empty_pockets={n_skip_pocket_empty}"
          f"  valid_mols={n_total_valid}/{n_total_read}  csv_out={out_dir}")


if __name__ == "__main__":
    main()
