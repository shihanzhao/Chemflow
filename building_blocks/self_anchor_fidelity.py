#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""阶段 2a 的保真率判决 —— 比对基准是 **spec**，不是 benchmark 的参考配体。

为什么不能用 tools/anchor_fidelity.py
------------------------------------
`anchor_fidelity.py` 拿 `ref_idx` 去 benchmark 的参考配体上取坐标。2a 的"参考"是
**模型自己生成的那个分子**（记在 spec 里），两者毫无关系。用它会拿错基准，
而且**不会报错**，只会给出一个看着正常其实无意义的数。

口径与 anchor_fidelity 逐条对齐（这样三轮数字可以横向比）
--------------------------------------------------------
  锚点就位率    = 就位锚点数 / (分子数 × k)            —— 原子级
  内部键一致率  = 一致的原子对 / 可比原子对             —— 对级，含"两边都无键"算一致
  芳香保持率    = 输出里仍芳香的 / spec 里芳香的        —— 原子级
  片段完整率    = 四条同时成立的分子比例                —— 分子级，严格 AND
  **完整锚定分子绝对数** = 上面那条的分子个数            —— 判决用这个，不用比率

用法（仓库根目录）
------------------
    python tools/self_anchor_fidelity.py \\
        --run_dir /nvme/zhaosh/runs/self2_10 \\
        --spec    /nvme/zhaosh/runs/spec_self2.json \\
        --out_csv /nvme/zhaosh/runs/self2_10/self_fidelity.csv
"""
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
    """与 tools/anchor_fidelity.py::read_outputs 逐条一致 —— 两处口径必须同源。

    \U0001f534 必须 sanitize=False 读进来后**再试 SanitizeMol**：SDF 里是 Kekule 式，
       不 sanitize 则芳香标志全为 False、芳香键读成 SINGLE/DOUBLE，
       「芳香保持率」会恒为 0、「键一致率」会莫名偏低 —— 跑得通、有输出、全是错的。
    """
    g = os.path.join(pocket_dir, "generated_mols.sdf")
    out, n_bad = [], 0
    if os.path.isfile(g):
        for m in Chem.SDMolSupplier(g, removeHs=False, sanitize=False):
            if m is None:
                n_bad += 1
                continue
            try:
                Chem.SanitizeMol(m)
            except Exception:       # noqa: BLE001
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
            except Exception:       # noqa: BLE001
                pass
            out.append(m)
            break
    return out, n_bad


def flatten(entry):
    """spec 的一个口袋 → (真实空间坐标 [k,3], 元素 [k], 原子序数 [k])。"""
    xyz, els = [], []
    for fr in entry["frags"]:
        xyz.extend(fr["xyz"])
        els.extend(fr["elements"])
    pt = Chem.GetPeriodicTable()
    nums = [pt.GetAtomicNumber(s) if s != "Other" else 6 for s in els]
    return np.asarray(xyz, dtype=np.float64), els, nums


def judge(out_mol, ref_xyz, ref_nums, bonds, arom, tol):
    """把 spec 的 k 个锚点逐位映射到输出分子上，按 anchor_fidelity 的口径打分。"""
    oo = out_mol.GetConformer().GetPositions()
    o_nums = np.array([a.GetAtomicNum() for a in out_mol.GetAtoms()])
    k = ref_xyz.shape[0]

    mapping, dists, n_elem_mismatch = {}, [], 0
    for i in range(k):
        d = np.linalg.norm(oo - ref_xyz[i], axis=1)
        j = int(d.argmin())
        if d[j] > tol:
            continue                        # 该锚点在输出里找不到原子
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
            rt = bmap.get((a, b))                      # None = spec 里两者无键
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
    ap = argparse.ArgumentParser(description="阶段 2a 保真率（基准 = spec）")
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
        raise SystemExit(f"[fatal] spec_version={spec.get('spec_version')!r}，本版只认 1")
    if spec.get("coord_space") != "real":
        raise SystemExit(f"[fatal] coord_space={spec.get('coord_space')!r}，本版只认 'real'")

    rows = []
    agg = {"n_mol": 0, "intact": 0, "pair": 0, "bond_same": 0,
           "arom_ref": 0, "arom_kept": 0, "placed": 0, "k_tot": 0, "cross": 0}

    for pid, entry in sorted(spec["pockets"].items()):
        d = os.path.join(args.run_dir, pid)
        base = {"pocket": pid, "k": 0,   # 下面用 ref_xyz 的行数覆盖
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
                f"[fatal] spec 的口袋 {pid} 缺 anchor_bonds / anchor_aromatic —— "
                f"这是旧版 make_anchor_spec 产出的 spec，重新生成一份再判决。"
                f"（缺了只能算就位率，等于只测最容易过的那一条）")

        per = []
        for m in mols:
            if m.GetNumConformers() == 0:
                continue
            per.append(judge(m, ref_xyz, nums, bonds, arom, args.tol))
        if not per:
            rows.append({**base, "status": "no_conf", "n_mol": 0})
            continue

        n = len(per)
        f = lambda key: sum(p[key] for p in per)          # noqa: E731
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
        print(f"  \U0001f7e2 完整锚定分子绝对数  {agg['intact']}   ← 判决用这个")
    else:
        print("\n\U0001f534 一个分子都没读到 —— 不是 0 分，是这轮没产出或目录不对，先查 status 列")
    miss = [r["pocket"] for r in rows if r["status"] != "ok"]
    if miss:
        print(f"  ⚠ 无产出口袋 {len(miss)} 个：{miss}")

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
