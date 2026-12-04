"""分子重建模块 — 主路径用 liGAN/TargetDiff 的 OpenBabel+fixup 重建。

背景（2026-05-29 诊断闭环）：
  旧版用 MolFromXYZBlock + rdDetermineBonds，对纯重原子骨架是错误工具：
  它"闭壳饱和"用键级填满价、从不补隐式 H，连真实 GT 药物都重建成
  sa_raw~6.5 的无 H alkyne/cumulene 怪结构（GT validity 仅 31%）。
  GT 对照证明问题在重建器 primitive，不是模型 bond head / 几何尺度。

  正解（TargetDiff/DiffSBDD 行业标准）：OpenBabel connect_the_dots +
  PerceiveBondOrders + radical→H fixup + SANITIZE^KEKULIZE。
  实测：GT sa_raw 6.51→4.15 / validity 100%；生成 sa_raw 6.77→4.39 / 98.5%。

API（保持不变）
---
reconstruct_mol(xyz, atom_type_idx, ...) -> Optional[Mol]
reconstruct_mol_strict(xyz, atom_type_idx) -> (mol, level)  # 2=full / 1=connectivity / 0=fail
"""
from __future__ import annotations
from typing import Optional, Sequence, Tuple
import numpy as np
import torch
from rdkit import Chem
from rdkit.Chem import rdDetermineBonds

from optdiffusion.ligand_features import ATOM_TYPES
from optdiffusion.targetdiff_recon import reconstruct_from_generated, MolReconsError

# ATOM_TYPES = ['C','N','O','F','P','S','Cl','Br','I','Other']
_ATOM_NUM = {"C": 6, "N": 7, "O": 8, "F": 9, "P": 15,
             "S": 16, "Cl": 17, "Br": 35, "I": 53, "Other": 6}


def _as_np(xyz, atom_type_idx):
    if torch.is_tensor(xyz):
        xyz = xyz.detach().cpu().numpy()
    if torch.is_tensor(atom_type_idx):
        atom_type_idx = atom_type_idx.detach().cpu().numpy()
    xyz = np.asarray(xyz, dtype=np.float64)
    atom_type_idx = np.asarray(atom_type_idx, dtype=np.int64).reshape(-1)
    assert xyz.shape[0] == atom_type_idx.shape[0], "xyz / atype 长度不一致"
    return xyz, atom_type_idx


def _largest_frag(mol):
    """取最大连通片段（处理生成几何偶发断裂）。"""
    frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    if len(frags) <= 1:
        return mol
    big = max(frags, key=lambda m: m.GetNumAtoms())
    Chem.SanitizeMol(big)
    return big


def _to_xyz_block(xyz, atom_type_idx) -> str:
    lines = [f"{xyz.shape[0]}", "covagen reconstruct"]
    for i in range(xyz.shape[0]):
        sym = ATOM_TYPES[int(atom_type_idx[i])]
        if sym == "Other":
            sym = "C"
        lines.append(f"{sym:2s} {xyz[i,0]:12.6f} {xyz[i,1]:12.6f} {xyz[i,2]:12.6f}")
    return "\n".join(lines) + "\n"


def _rdkit_fallback(xyz, atom_type_idx, charge_attempts, allow_partial):
    """旧 rdDetermineBonds 路径，仅作 OpenBabel 失败时兜底。"""
    raw = Chem.MolFromXYZBlock(_to_xyz_block(xyz, atom_type_idx))
    if raw is None:
        return None
    for charge in charge_attempts:
        try:
            mol = Chem.Mol(raw)
            rdDetermineBonds.DetermineBonds(mol, charge=int(charge))
            Chem.SanitizeMol(Chem.Mol(mol))
            return mol
        except Exception:
            continue
    if allow_partial:
        try:
            mol = Chem.Mol(raw)
            rdDetermineBonds.DetermineConnectivity(mol)
            return mol
        except Exception:
            return None
    return None


def reconstruct_mol(
    xyz,
    atom_type_idx,
    charge_attempts: Sequence[int] = (0, -1, 1, -2, 2),
    allow_partial: bool = False,
    keep_largest_frag: bool = True,
) -> Optional[Chem.Mol]:
    """从 (xyz, atom_type) 重建 RDKit Mol。主路径 TargetDiff，失败回退 rdDetermineBonds。"""
    if hasattr(xyz, "shape") and xyz.shape[0] < 2:
        return None
    try:
        xyz, atom_type_idx = _as_np(xyz, atom_type_idx)
    except Exception:
        return None

    # ── 主路径：liGAN/TargetDiff OpenBabel + fixup ──
    try:
        nums = [_ATOM_NUM[ATOM_TYPES[int(a)]] for a in atom_type_idx]
        xyz_list = xyz.tolist()
        mol = reconstruct_from_generated(xyz_list, nums, basic_mode=True)
        Chem.SanitizeMol(mol)
        if keep_largest_frag:
            mol = _largest_frag(mol)
        return mol
    except (MolReconsError, Exception):
        pass

    # ── 兜底：旧 rdDetermineBonds ──
    return _rdkit_fallback(xyz, atom_type_idx, charge_attempts, allow_partial)


def reconstruct_mol_strict(xyz, atom_type_idx) -> Tuple[Optional[Chem.Mol], int]:
    mol_full = reconstruct_mol(xyz, atom_type_idx, allow_partial=False)
    if mol_full is not None:
        return mol_full, 2
    mol_conn = reconstruct_mol(xyz, atom_type_idx, allow_partial=True)
    if mol_conn is not None:
        return mol_conn, 1
    return None, 0


def _smoke():
    xyz = np.array([[1.39, 0, 0], [0.70, 1.20, 0], [-0.70, 1.20, 0],
                    [-1.39, 0, 0], [-0.70, -1.20, 0], [0.70, -1.20, 0]])
    mol, level = reconstruct_mol_strict(xyz, np.array([0] * 6))
    smi = Chem.MolToSmiles(mol) if mol else "None"
    print(f"smoke benzene: level={level}, smiles={smi}")
    assert level == 2 and smi in ("c1ccccc1", "C1=CC=CC=C1"), f"benzene 失败 level={level} smi={smi}"
    print("[smoke] OK")


if __name__ == "__main__":
    _smoke()
