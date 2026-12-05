#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os

import numpy as np
from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def read_pocket_mols(pocket_dir: str):

    g = os.path.join(pocket_dir, "generated_mols.sdf")
    out, n_bad = [], 0
    if os.path.isfile(g):
        for m in Chem.SDMolSupplier(g, removeHs=False, sanitize=False):
            if m is None:
                n_bad += 1
                continue
            try:
                Chem.SanitizeMol(m)
            except Exception:
                pass
            out.append(m)
        if out:
            return out, n_bad
    for p in sorted(glob.glob(os.path.join(pocket_dir, "mol_*.sdf"))):
        for m in Chem.SDMolSupplier(p, removeHs=False, sanitize=False):
            if m is None:
                n_bad += 1
                continue
            try:
                Chem.SanitizeMol(m)
            except Exception:
                pass
            out.append(m)
            break
    return out, n_bad


def flatten(entry):

    xyz, els = [], []
    for fr in entry["frags"]:
        xyz.extend(fr["xyz"])
        els.extend(fr["elements"])
    pt = Chem.GetPeriodicTable()
    nums = [pt.GetAtomicNumber(s) if s != "Other" else 6 for s in els]
    return np.asarray(xyz, dtype=np.float64), els, nums


def judge(out_mol, ref_xyz, ref_nums, bonds, arom, tol):

    oo = out_mol.GetConformer().GetPositions()
    o_nums = np.array([a.GetAtomicNum() for a in out_mol.GetAtoms()])
    k = ref_xyz.shape[0]

    mapping, dists, n_elem_mismatch = {}, [], 0
    for i in range(k):
        d = np.linalg.norm(oo - ref_xyz[i], axis=1)
        j = int(d.argmin())
        if d[j] > tol:
            continue
        mapping[i] = j
        dists.append(float(d[j]))
        if o_nums[j] != ref_nums[i]:
            n_elem_mismatch += 1
    placed = len(mapping)

    bmap = {(min(a, b), max(a, b)): t for a, b, t, _ in bonds}
    n_pair = n_bond_same = 0
    for a in range(k):
        for b in range(a + 1, k):
            if a not in mapping or b not in mapping:
                continue
            n_pair += 1
            rt = bmap.get((a, b))
            ob = out_mol.GetBondBetweenAtoms(mapping[a], mapping[b])
            ot = str(ob.GetBondType()) if ob else None
            if rt == ot:
                n_bond_same += 1

    n_arom_ref = len(arom)
    n_arom_kept = sum(1 for i in arom
                      if i in mapping and out_mol.GetAtomWithIdx(mapping[i]).GetIsAromatic())

    inside = set(mapping.values())
    n_cross = sum(1 for j in inside
                  for nb in out_mol.GetAtomWithIdx(j).GetNeighbors()
                  if nb.GetIdx() not in inside)

    intact = (placed == k and n_elem_mismatch == 0
              and n_pair > 0 and n_bond_same == n_pair
              and n_arom_kept == n_arom_ref)
    return {"placed": placed, "k": k, "elem_mismatch": n_elem_mismatch,
            "n_pair": n_pair, "bond_same": n_bond_same,
            "arom_ref": n_arom_ref, "arom_kept": n_arom_kept,
            "n_cross": n_cross, "max_d": max(dists) if dists else float("nan"),
            "intact": intact}


def main():
    ap = argparse.ArgumentParser(description='Evaluate fixed-core preservation.')
    ap.add_argument("--run_dir", required=True)
    ap.add_argument("--spec", required=True)
    ap.add_argument("--out_csv", default="")
    ap.add_argument("--tol", type=float, default=1e-3)
    args = ap.parse_args()
    if args.tol <= 0:
        raise SystemExit("[fatal] --tol 必须为正")

    with io.open(args.spec, encoding="utf-8") as fh:
        spec = json.load(fh)
    if spec.get("spec_version") != 1:
        raise SystemExit(f"[fatal] Unsupported spec_version={spec.get('spec_version')!r}; expected 1.")
    if spec.get("coord_space") != "real":
        raise SystemExit(f"[fatal] Unsupported coord_space={spec.get('coord_space')!r}; expected real.")

    rows = []
    agg = {"n_mol": 0, "intact": 0, "pair": 0, "bond_same": 0,
           "arom_ref": 0, "arom_kept": 0, "placed": 0, "k_tot": 0, "cross": 0}

    for pid, entry in sorted(spec["pockets"].items()):
        d = os.path.join(args.run_dir, pid)
        base = {"pocket": pid, "k": 0,
                "frag": ".".join(f["smiles"] for f in entry["frags"]),
                "src_id": entry.get("src_id", "")}
        ref_xyz, els, nums = flatten(entry)
        base["k"] = ref_xyz.shape[0]

        if not os.path.isdir(d):
            rows.append({**base, "status": "no_dir", "n_mol": 0})
            continue
        mols, n_bad = read_pocket_mols(d)
        if not mols:
            rows.append({**base, "status": "no_mols", "n_mol": 0})
            continue

        bonds = entry.get("anchor_bonds")
        arom = entry.get("anchor_aromatic")
        if bonds is None or arom is None:
            raise SystemExit(
                f'[fatal] Pocket {pid}: missing anchor_bonds or anchor_aromatic in the specification.')

        per = []
        for m in mols:
            if m.GetNumConformers() == 0:
                continue
            per.append(judge(m, ref_xyz, nums, bonds, arom, args.tol))
        if not per:
            rows.append({**base, "status": "no_conf", "n_mol": 0})
            continue

        n = len(per)
        f = lambda key: sum(p[key] for p in per)
        rows.append({
            **base, "status": "ok", "n_mol": n, "n_unreadable": n_bad,
            "就位率": round(f("placed") / (n * base["k"]), 4),
            "全就位分子比例": round(sum(p["placed"] == p["k"] for p in per) / n, 4),
            "元素错配数": f("elem_mismatch"),
            "内部键一致率": round(f("bond_same") / max(f("n_pair"), 1), 4),
            "芳香保持率": (round(f("arom_kept") / f("arom_ref"), 4) if f("arom_ref") else ""),
            "片段完整率": round(sum(p["intact"] for p in per) / n, 4),
            "完整锚定分子": sum(p["intact"] for p in per),
            "平均跨界键数": round(f("n_cross") / n, 2),
        })
        agg["n_mol"] += n
        agg["intact"] += sum(p["intact"] for p in per)
        agg["pair"] += f("n_pair"); agg["bond_same"] += f("bond_same")
        agg["arom_ref"] += f("arom_ref"); agg["arom_kept"] += f("arom_kept")
        agg["placed"] += f("placed"); agg["k_tot"] += n * base["k"]
        agg["cross"] += f("n_cross")

    if not rows:
        raise SystemExit("[fatal] spec 里一个口袋都没有")

    w = max(len(r["pocket"]) for r in rows)
    print(f"\n{'pocket'.ljust(w)}  {'k':>3} {'n':>4} {'就位':>6} {'键一致':>7} "
          f"{'芳香':>6} {'完整':>6} {'个数':>5} {'跨界':>5}  frag")
    for r in rows:
        if r["status"] != "ok":
            print(f"{r['pocket'].ljust(w)}  {r['k']:>3} {'-':>4}  [{r['status']}]  {r['frag']}")
            continue
        print(f"{r['pocket'].ljust(w)}  {r['k']:>3} {r['n_mol']:>4} "
              f"{r['就位率']:>6} {r['内部键一致率']:>7} {str(r['芳香保持率']):>6} "
              f"{r['片段完整率']:>6} {r['完整锚定分子']:>5} {r['平均跨界键数']:>5}  {r['frag']}")

    if agg["n_mol"]:
        print(f"\n合计 {agg['n_mol']} 个分子：")
        print(f"  锚点就位率      {agg['placed']/max(agg['k_tot'],1):.4f}")
        print(f"  内部键一致率    {agg['bond_same']/max(agg['pair'],1):.4f}")
        if agg["arom_ref"]:
            print(f"  芳香保持率      {agg['arom_kept']/agg['arom_ref']:.4f}")
        print(f"  平均跨界键数    {agg['cross']/agg['n_mol']:.2f}")
        print(f"  片段完整率      {agg['intact']/agg['n_mol']:.4f}")
        print(f"Molecules preserving all anchor fragments: {agg['intact']}")
    else:
        print('No molecules were read. Check the input directory and status column.')
    miss = [r["pocket"] for r in rows if r["status"] != "ok"]
    if miss:
        print(f'Pockets without products: {len(miss)}; IDs: {miss}')

    out_csv = args.out_csv or os.path.join(args.run_dir, "self_fidelity.csv")
    cols = ["pocket", "status", "k", "n_mol", "n_unreadable", "就位率", "全就位分子比例",
            "元素错配数", "内部键一致率", "芳香保持率", "片段完整率", "完整锚定分子",
            "平均跨界键数", "src_id", "frag"]
    with io.open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols, extrasaction="ignore")
        wr.writeheader()
        wr.writerows(rows)
    print(f"\n写出 → {out_csv}")


if __name__ == "__main__":
    main()
