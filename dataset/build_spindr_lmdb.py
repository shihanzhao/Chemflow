#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""把 SPINDR(全蛋白 PDB + 配体 SDF) 转成与 CrossDocked 同 schema 的 LMDB（§1.36）。

复用 CrossDocked 同一套特征器（extract_ligand_features / PDBProtein / compute_pocket_pharm），
逐复合物产出与 crossdock_dataset_v2 完全一致的 record，便于后续 ConcatDataset + 并集 split。

要点（对齐 CrossDocked）：
  - 配体 SDF → RDKit mol(removeHs) → extract_ligand_features(mean_center=True)
  - 全蛋白 PDB → PDBProtein.to_dict_atom() → 口袋按 lig 质心移到原点 → **裁到 --pocket_cutoff_A(默认10Å)**
    （CrossDocked LMDB 存的是 pocket10，这里把全蛋白裁成同口径；运行时 collate 仍有 500-cap）
  - 跳过 --exclude_file 里的泄漏系统（与 benchmark 同一蛋白）
  - meta 记 sysid + split(train/val)，并产出 spindr_split.pt 供并集 split 用

用法:
  python -m optdiffusion.build_spindr_lmdb \
      --spindr_root /nvme/zhaosh/data/spindr \
      --splits train val \
      --exclude_file /nvme/zhaosh/data/spindr/leak_filter/exclude_systems.txt \
      --out_dir /nvme/zhaosh/data/spindr/lmdb \
      --pocket_cutoff_A 10.0 [--limit 0]
输出: <out_dir>/spindr_atomspace_v2.lmdb + <out_dir>/spindr_split.pt
"""
import argparse, glob, os, pickle, sys
import lmdb
import numpy as np
import torch
from rdkit import Chem
from tqdm.auto import tqdm

from optdiffusion.protein_ligand_process import PDBProtein
from optdiffusion.pharm_features import compute_pocket_pharm
from optdiffusion.ligand_features import extract_ligand_features, pocket_pharm_to_7class


def first_valid_mol(sdf_path):
    try:
        for cand in Chem.SDMolSupplier(sdf_path, removeHs=True):
            if cand is not None and cand.GetNumConformers() > 0:
                return cand
    except Exception:
        return None
    return None


def build_record(pdb_path, sdf_path, cutoff_A):
    """返回与 CrossDocked 同 schema 的 record 或 None。"""
    mol = first_valid_mol(sdf_path)
    if mol is None:
        return None
    lig = extract_ligand_features(mol, mean_center=True)

    pdict = PDBProtein(pdb_path).to_dict_atom()
    pocket_xyz = pdict["pos"]; pocket_elem = pdict["atom"]
    pocket_res = pdict["res"]; pocket_bb = pdict["is_backbone"]
    if pocket_xyz.numel() == 0:
        return None

    lig_mean = torch.from_numpy(mol.GetConformer().GetPositions().mean(axis=0).astype("float32"))
    pocket_xyz = pocket_xyz - lig_mean

    # 全蛋白 → 裁到 ligand 周围 cutoff_A（对齐 CrossDocked pocket10）
    if cutoff_A > 0:
        d = torch.cdist(pocket_xyz, lig["xyz"])
        keep = d.min(dim=-1).values <= cutoff_A
        if keep.sum().item() == 0:
            return None
        pocket_xyz = pocket_xyz[keep]; pocket_elem = pocket_elem[keep]
        pocket_res = pocket_res[keep]; pocket_bb = pocket_bb[keep]

    pocket_pharm = pocket_pharm_to_7class(compute_pocket_pharm(pocket_elem, pocket_res, pocket_bb))

    return {
        "ligand": {"xyz": lig["xyz"], "atom_type": lig["atom_type"],
                   "bond_type": lig["bond_type"], "pharm": lig["pharm"]},
        "pocket": {"xyz": pocket_xyz, "element": pocket_elem, "residue": pocket_res,
                   "is_backbone": pocket_bb, "pharm": pocket_pharm},
        "meta": {"protein_filename": os.path.basename(pdb_path),
                 "ligand_filename": os.path.basename(sdf_path),
                 "n_atoms": int(mol.GetNumAtoms())},
    }


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--spindr_root", required=True)
    ap.add_argument("--splits", nargs="+", default=["train", "val"])
    ap.add_argument("--exclude_file", required=True, help="leak_filter/exclude_systems.txt")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--pocket_cutoff_A", type=float, default=10.0)
    ap.add_argument("--limit", type=int, default=0, help=">0 时每 split 只处理前 N 个（smoke）")
    a = ap.parse_args()

    os.makedirs(a.out_dir, exist_ok=True)
    lmdb_path = os.path.join(a.out_dir, "spindr_atomspace_v2.lmdb")
    split_path = os.path.join(a.out_dir, "spindr_split.pt")

    exclude = set()
    if os.path.isfile(a.exclude_file):
        exclude = {l.strip() for l in open(a.exclude_file) if l.strip()}
    print(f"排除清单: {len(exclude)} 个泄漏系统")

    db = lmdb.open(lmdb_path, map_size=100 * (1024 ** 3), create=True, subdir=False, readonly=False)
    split_keys = {s: [] for s in a.splits}
    sysid2key = {}
    next_idx = 0
    n_ok = n_skip_leak = n_fail = 0
    buf = []

    for split in a.splits:
        d = os.path.join(a.spindr_root, split)
        if not os.path.isdir(d):
            print(f"[warn] 跳过不存在的 split 目录: {d}"); continue
        pdbs = sorted(glob.glob(os.path.join(d, "*.pdb")))
        if a.limit > 0:
            pdbs = pdbs[:a.limit]
        for pdb in tqdm(pdbs, desc=f"[spindr:{split}]"):
            sysid = os.path.splitext(os.path.basename(pdb))[0]
            if sysid in exclude:
                n_skip_leak += 1; continue
            sdf = os.path.join(d, sysid + ".sdf")
            if not os.path.isfile(sdf):
                n_fail += 1; continue
            try:
                rec = build_record(pdb, sdf, a.pocket_cutoff_A)
            except Exception:
                rec = None
            if rec is None:
                n_fail += 1; continue
            rec["meta"]["sysid"] = sysid
            rec["meta"]["split"] = split
            buf.append((next_idx, rec))
            split_keys[split].append(next_idx)
            sysid2key[sysid] = next_idx
            next_idx += 1; n_ok += 1
            if len(buf) >= 2000:
                with db.begin(write=True) as txn:
                    for k, r in buf:
                        txn.put(str(k).encode(), pickle.dumps(r))
                buf.clear()
    if buf:
        with db.begin(write=True) as txn:
            for k, r in buf:
                txn.put(str(k).encode(), pickle.dumps(r))
    db.sync(); db.close()

    torch.save({"train": split_keys.get("train", []), "val": split_keys.get("val", []),
                "sysid2key": sysid2key, "lmdb": lmdb_path}, split_path)
    print(f"\n[spindr] ok={n_ok}  跳过泄漏={n_skip_leak}  失败={n_fail}")
    print(f"LMDB → {lmdb_path}")
    print(f"split(train/val keys) → {split_path}  (train {len(split_keys.get('train',[]))} / val {len(split_keys.get('val',[]))})")
    print("\n→ 先 --limit 50 smoke 跑一遍确认 ok/fail 比例正常，再去掉 --limit 全量。")


if __name__ == "__main__":
    main()
