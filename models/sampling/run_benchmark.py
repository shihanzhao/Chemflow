from __future__ import annotations

import argparse
import csv
import datetime
import json
import logging
import os
import re
import subprocess
import sys
import tempfile
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F
from tqdm import tqdm

from rdkit import Chem
from rdkit.Chem import AllChem, Descriptors, QED, rdMolDescriptors
from rdkit.Chem import DataStructs
from rdkit import RDLogger


from optdiffusion.crossdock_dataset_v2 import (
    N_ELEMENT_POCKET,
    N_RESIDUE,
    POCKET_MAX_ATOMS,
)
from optdiffusion.flow_matching_v2 import AtomSpaceFlowMatching
from optdiffusion.ligand_features import (
    ATOM_TYPES,
    N_ATOM_TYPES,
    N_BOND_TYPES,
    N_PHARM,
    extract_ligand_features,
    pocket_pharm_to_7class,
)
from optdiffusion.pharm_features import compute_pocket_pharm
from optdiffusion.protein_ligand_process import PDBProtein


from optdiffusion.mol_reconstruct import reconstruct_mol_strict
from optdiffusion.pl_sample_flow_v2 import (
    assemble_mol,
    build_model,
    load_ckpt,
    sample_for_pocket,
    set_seed,
    write_sdf,
)

RDLogger.DisableLog("rdApp.*")


def get_args():
    p = argparse.ArgumentParser(
        description="CovaGen-3D-v2 Benchmark Runner（含 pocket-conditioned 采样 + RDKit 评估）"
    )


    p.add_argument("--ckpt", required=True,
                   help="训练 checkpoint (.pt)，例如 /nvme/zhaosh/runs/flow_v2_full4/final_step_00700000.pt")
    p.add_argument("--d_model",  type=int, default=256)
    p.add_argument("--n_layers", type=int, default=12)
    p.add_argument("--n_heads",  type=int, default=8)
    p.add_argument("--atype_mode", type=str, default="absorbing",
                   choices=["absorbing", "hard", "soft"],
                   help="一般会被 ckpt['args']['atype_mode'] 覆盖")
    p.add_argument("--use_ema", action="store_true", default=True,
                   help="加载 EMA 权重（推荐）")
    p.add_argument("--no_ema",  dest="use_ema", action="store_false")
    p.add_argument("--device",  default="cuda:0")


    p.add_argument("--benchmark_root", required=True,
                   help="benchmark 根目录，需含 pocket/ 和 reference_ligand/")
    p.add_argument("--pocket_subdir",   default="pockets",
                   help="pocket PDB 子目录名（默认 pocket）")
    p.add_argument("--ligand_subdir",   default="reference_ligands",
                   help="参考配体 SDF 子目录名（默认 reference_ligand）")
    p.add_argument("--pocket_suffix",   default="_pocket.pdb",
                   help="pocket 文件后缀（用于剥离 ID）")
    p.add_argument("--ligand_suffix",   default="_ligand.sdf",
                   help="ligand 文件后缀（用于剥离 ID）")


    p.add_argument("--target_valid", type=int, default=100,
                   help="每口袋目标有效分子数（循环采样直到凑够）")
    p.add_argument("--n_per_pocket", type=int, default=20,
                   help="每一轮采样的分子数（凑不够会继续循环）")
    p.add_argument("--batch_within_pocket", type=int, default=10,
                   help="同一 pocket 内并行采样的 mini-batch 大小（OOM 时自动降到 1）")
    p.add_argument("--max_rounds", type=int, default=10,
                   help="单 pocket 最多循环采样轮数（防止极端无效分子卡死）")


    p.add_argument("--quality_gate", action="store_true", default=False,
                   help="开启采样器内几何拒绝采样：strain<strain_min 的分子丢弃重采")
    p.add_argument("--strain_min", type=float, default=0.5,
                   help="geom_strain_score 阈值（[0,1]，1=干净）；< 此值的分子被门拒")

    p.add_argument("--druglike_gate", action="store_true", default=False,
                   help="开启采样器内药性拒绝采样：芳香环<require_aromatic 或 QED警报>max_alerts 的分子丢弃重采")
    p.add_argument("--require_aromatic", type=int, default=1, help="最少芳香环数（默认 1）")
    p.add_argument("--max_alerts", type=int, default=0, help="最多 QED 结构警报数（默认 0）")


    p.add_argument("--require_rings", type=int, default=0,
                   help="最少环数（任意类型，含脂肪环）。挡无环的松散链状垃圾；0=关闭（默认，向后兼容）")


    p.add_argument("--gate_max_tier", type=int, default=0,
                   help="药性门退避的最大档位（0=关闭退避，默认；建议 2~3）")

    p.add_argument("--dedup_sampling", action="store_true", default=False,
                   help="同一 pocket 内按 canonical SMILES 去重：重复分子丢弃重采，只有唯一分子计入 target_valid")
    p.add_argument("--early_stop_rounds", type=int, default=0,
                   help="连续 N 轮无新唯一分子则停止本 pocket（0=关）。防 mode-collapse 口袋空转烧算力")
    p.add_argument("--short_bond_A", type=float, default=1.15,
                   help="超短键判据 (Å)，与 TD-9 / reward_functions 口径一致")
    p.add_argument("--clash_A", type=float, default=0.9,
                   help="非键 clash 判据 (Å)，与 TD-9 / reward_functions 口径一致")
    p.add_argument("--max_ring_max", type=int, default=8,
                   help="最大环(SSSR)上限：> 此值判为巨环垃圾被拒（药物罕见 >8 元环）；0=关闭环门")


    p.add_argument("--n_steps",    type=int, default=50)
    p.add_argument("--solver",     default="heun", choices=["euler", "heun"])
    p.add_argument("--sigma_init", type=float, default=1.0)
    p.add_argument("--sigma_min",  type=float, default=1e-4)
    p.add_argument("--pocket_cutoff_A", type=float, default=10.0,
                   help="按最近 ligand 原子距离裁 pocket，匹配训练 LMDB；0=不裁")


    p.add_argument("--n_atoms_mode", default="gt",
                   choices=["gt", "fixed", "uniform", "pocket"],
                   help="gt: 用参考配体的真实重原子数（**需要答案**，新靶点用不了）；"
                        "fixed: 用 --n_atoms_fixed；uniform: [min,max] 均匀采样（无信息）；"
                        "pocket: 按 p(N_L|N_P) 条件分布采样（**不需要参考配体**，需 --n_atoms_prior）")


    p.add_argument("--n_atoms_prior", type=str, default=None,
                   help="build_natoms_prior.py 产出的 .npz；--n_atoms_mode pocket 时必需")
    p.add_argument("--n_atoms_fixed", type=int, default=24)
    p.add_argument("--n_atoms_min",   type=int, default=8)
    p.add_argument("--n_atoms_max",   type=int, default=48,
                   help="硬上限，防 pairwise bond tensor OOM")


    p.add_argument("--pocket_radius", type=float, default=0.0,
                   help="若 > 0，先以参考配体几何中心为圆心切 radius Å 内残基；"
                        "默认 0 = 不切，仅靠 collate runtime cap=500，匹配训练行为")
    p.add_argument("--pocket_max_atoms", type=int, default=POCKET_MAX_ATOMS,
                   help=f"pocket 原子上限（默认 {POCKET_MAX_ATOMS}，匹配 collate_atomspace 行为）")


    p.add_argument("--vina_exe", default=None,
                   help="AutoDock Vina 可执行文件路径，例如 /nvme/zhaosh/vina/vina_1.2.7_linux_x86_64；"
                        "不指定则跳过 docking")
    p.add_argument("--vina_box_size", type=float, default=25.0,
                   help="Vina docking box 边长 (Å)")
    p.add_argument("--vina_timeout", type=int, default=60,
                   help="单分子 Vina 超时 (秒)")
    p.add_argument("--vina_mmff_relax", action="store_true", default=True,
                   help="Vina 前做约束 MMFF 弛豫（默认开启，改善局部应变）")
    p.add_argument("--no_vina_mmff_relax", dest="vina_mmff_relax", action="store_false")
    p.add_argument("--vina_dock", action="store_true", default=False,
                   help="用 Vina Dock（完整对接搜索，与 .156 evaluate_molecules 同口径）替代 score_only；"
                        "默认 off=score_only。Dock 慢很多，记得抬 --vina_timeout，box 建议 20 对齐 .156")
    p.add_argument("--vina_exhaustiveness", type=int, default=8,
                   help="Vina Dock 搜索强度（与 .156 一致默认 8）")
    p.add_argument("--obabel_exe", default="obabel",
                   help="OpenBabel 可执行文件路径")


    p.add_argument("--tanimoto_threshold", type=float, default=0.4,
                   help="Tanimoto 命中阈值")


    p.add_argument("--output_dir", default=None,
                   help="输出目录；默认 <benchmark_root>/results/run_<timestamp>")
    p.add_argument("--resume", action="store_true",
                   help="续跑：已存在且 >= target_valid 的 pocket 跳过采样，仍重算指标")
    p.add_argument("--limit_pockets", type=int, default=0,
                   help="只评估前 N 个 pocket（0 = 全部），调试 / 抽样用")
    p.add_argument("--shuffle_pockets", action="store_true",
                   help="评估前打乱 pocket 顺序（配合 limit_pockets 做随机抽样）")
    p.add_argument("--shard", default="1/1",
                   help='多 GPU 并行：形如 "1/3" "2/3" "3/3"，i 从 1 起。'
                        '不同 shard 跑不交集 pocket，log/csv 也分文件名')


    p.add_argument("--save_traj", type=str, default=None,
                   help="导出一条真实采样轨迹到该目录（Fig.1 的 t=0→1 分子演化）")
    p.add_argument("--traj_ts", type=str, default="0,0.25,0.5,0.75,1.0",
                   help="导出的时间点，逗号分隔，范围 [0,1]")
    p.add_argument("--traj_row", type=int, default=0,
                   help="导出 batch 中第几个分子的轨迹")
    p.add_argument("--reconstruct_mode", default="model",
                   choices=["model", "rdkit"],
                   help="model: 用模型预测的 bond（旧路径，validity 低）；"
                        "rdkit: 丢掉模型 bond，用 rdDetermineBonds 重建（推荐）")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--dry_run", action="store_true",
                   help="只跑 1 个 pocket、不写 SDF/PDB；smoke 用")

    return p.parse_args()


def setup_logger(out_dir: Path, suffix: str = "") -> logging.Logger:

    logger = logging.getLogger("covagen_benchmark")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:
        logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(out_dir / f"benchmark{suffix}.log", mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def collect_benchmark_pairs(
    benchmark_root: Path,
    pocket_subdir: str,
    ligand_subdir: str,
    pocket_suffix: str,
    ligand_suffix: str,
    logger: logging.Logger,
) -> List[Tuple[str, Path, Path]]:

    pocket_dir = benchmark_root / pocket_subdir
    ligand_dir = benchmark_root / ligand_subdir
    if not pocket_dir.is_dir():
        raise RuntimeError(f"pocket 目录不存在: {pocket_dir}")
    if not ligand_dir.is_dir():
        raise RuntimeError(f"reference_ligand 目录不存在: {ligand_dir}")

    def strip(stem: str, suffix: str) -> str:

        suf = suffix.rsplit(".", 1)[0] if "." in suffix else suffix
        return stem[: -len(suf)] if suf and stem.endswith(suf) else stem

    pdb_map = {
        strip(pdb.stem, pocket_suffix): pdb
        for pdb in sorted(pocket_dir.glob("*.pdb"))
    }
    sdf_map = {
        strip(sdf.stem, ligand_suffix): sdf
        for sdf in sorted(ligand_dir.glob("*.sdf"))
    }
    common_ids = sorted(set(pdb_map) & set(sdf_map))

    only_pdb = set(pdb_map) - set(sdf_map)
    only_sdf = set(sdf_map) - set(pdb_map)
    if only_pdb:
        logger.warning(f"以下 pocket 缺少配对 ligand SDF，已跳过 ({len(only_pdb)} 个): "
                       f"{sorted(only_pdb)[:5]}{'...' if len(only_pdb) > 5 else ''}")
    if only_sdf:
        logger.warning(f"以下 ligand 缺少配对 pocket PDB，已跳过 ({len(only_sdf)} 个): "
                       f"{sorted(only_sdf)[:5]}{'...' if len(only_sdf) > 5 else ''}")

    logger.info(f"benchmark 成功配对 {len(common_ids)} 个 (pocket, ligand) 对")
    return [(pid, pdb_map[pid], sdf_map[pid]) for pid in common_ids]


def _read_reference_ligand(sdf_path: Path) -> Optional[Chem.Mol]:

    supplier = Chem.SDMolSupplier(str(sdf_path), removeHs=True)
    for cand in supplier:
        if cand is not None and cand.GetNumConformers() > 0:
            return cand
    return None


def _radius_cut_pocket(
    pocket_dict: Dict[str, torch.Tensor],
    center: torch.Tensor,
    radius: float,
) -> Dict[str, torch.Tensor]:

    d = (pocket_dict["pos"] - center.view(1, 3)).norm(dim=-1)
    keep = d <= radius
    if keep.sum().item() == 0:

        return pocket_dict
    return {
        "pos":         pocket_dict["pos"][keep],
        "atom":        pocket_dict["atom"][keep],
        "res":         pocket_dict["res"][keep],
        "is_backbone": pocket_dict["is_backbone"][keep],
    }


def build_pocket_batch_from_pdb(
    pdb_path: Path,
    ref_mol: Chem.Mol,
    radius: float,
    pocket_max: int,
    device: torch.device,
    pocket_cutoff_A: float = 10.0,
) -> Tuple[Dict[str, torch.Tensor], torch.Tensor]:

    protein = PDBProtein(str(pdb_path))
    pd_raw = protein.to_dict_atom()
    if pd_raw["pos"].numel() == 0:
        raise RuntimeError(f"PDB 解析后 0 原子: {pdb_path}")


    ref_xyz = torch.from_numpy(
        ref_mol.GetConformer().GetPositions().astype("float32")
    )
    ref_centroid = ref_xyz.mean(dim=0)


    pd = {
        "pos":         pd_raw["pos"] - ref_centroid.view(1, 3),
        "atom":        pd_raw["atom"],
        "res":         pd_raw["res"],
        "is_backbone": pd_raw["is_backbone"],
    }


    if radius > 0:

        pd = _radius_cut_pocket(pd, center=torch.zeros(3), radius=radius)


    if pocket_cutoff_A > 0:
        lig_xyz_c = ref_xyz - ref_centroid.view(1, 3)
        dmin = torch.cdist(pd["pos"], lig_xyz_c).min(dim=-1).values
        keep = dmin <= pocket_cutoff_A
        if int(keep.sum().item()) > 0:
            pd = {k: v[keep] for k, v in pd.items()}
    pharm_6 = compute_pocket_pharm(pd["atom"], pd["res"], pd["is_backbone"])
    pharm_7 = pocket_pharm_to_7class(pharm_6)


    P = pd["pos"].shape[0]
    if P > pocket_max:
        d_to_lig = pd["pos"].norm(dim=-1)
        _, idx = d_to_lig.topk(pocket_max, largest=False)
        idx = idx.sort().values
        pd = {k: v[idx] for k, v in pd.items()}
        pharm_7 = pharm_7[idx]
        P = pocket_max


    el = F.one_hot(pd["atom"], num_classes=N_ELEMENT_POCKET).float()
    rs = F.one_hot(pd["res"], num_classes=N_RESIDUE).float()
    bb = pd["is_backbone"].view(-1, 1).float()
    feat = torch.cat([el, rs, bb, pharm_7], dim=-1)

    pocket_b1 = {
        "feat":  feat.unsqueeze(0).to(device),
        "xyz":   pd["pos"].unsqueeze(0).to(device),
        "pharm": pharm_7.unsqueeze(0).to(device),
        "mask":  torch.ones(1, P, dtype=torch.bool, device=device),
    }
    return pocket_b1, ref_centroid


def load_natoms_prior(path: str):

    z = np.load(path, allow_pickle=True)
    return {
        "p_cond": z["p_cond"], "marginal": z["marginal"],
        "np_lo": int(z["np_lo"]), "np_hi": int(z["np_hi"]),
        "nl_lo": int(z["nl_lo"]), "nl_hi": int(z["nl_hi"]),
        "pocket_max": int(z["pocket_max"]), "n_pairs": int(z["n_pairs"]),
    }


def decide_n_atoms(mode: str, args, gt_n: Optional[int], rng: np.random.RandomState,
                   n_pocket: Optional[int] = None, prior: Optional[dict] = None) -> int:
    if mode == "gt" and gt_n is not None:
        n = int(gt_n)
    elif mode == "pocket":


        if prior is None or n_pocket is None:
            raise ValueError("n_atoms_mode=pocket 需要 --n_atoms_prior 且能拿到口袋原子数")

        idx = min(max(int(n_pocket), prior["np_lo"]), prior["np_hi"]) - prior["np_lo"]
        row = prior["p_cond"][idx]
        tot = float(row.sum())
        row = prior["marginal"] if tot <= 0 else row / tot
        n = prior["nl_lo"] + int(rng.choice(len(row), p=row))
    elif mode == "fixed":
        n = int(args.n_atoms_fixed)
    elif mode == "uniform":
        n = int(rng.randint(args.n_atoms_min, args.n_atoms_max + 1))
    else:
        n = int(args.n_atoms_fixed)
    return max(args.n_atoms_min, min(args.n_atoms_max, n))


def _shift_mol_to_real_space(mol: Chem.Mol, shift: torch.Tensor) -> None:

    conf = mol.GetConformer()
    s = shift.tolist()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + s[0], p.y + s[1], p.z + s[2]))


def _strict_sanitize_ok(mol: Chem.Mol) -> bool:

    try:
        Chem.SanitizeMol(Chem.Mol(mol))
        return True
    except Exception:
        return False


def assemble_and_validate(
    samples: List[Dict[str, torch.Tensor]],
    ref_centroid: torch.Tensor,
    mode: str = "model",
) -> Tuple[List[Optional[Chem.Mol]], List[bool], List[bool]]:

    mols: List[Optional[Chem.Mol]] = []
    assembled: List[bool] = []
    sanitized: List[bool] = []
    PARTIAL_OPS = Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES
    for s in samples:
        if mode == "rdkit":

            mol, _level = reconstruct_mol_strict(s["xyz"], s["atom_type"])
        else:
            try:
                mol = assemble_mol(s["xyz"], s["atom_type"], s["bond_type"])
            except Exception:
                mol = None
        if mol is None:
            mols.append(None); assembled.append(False); sanitized.append(False)
            continue
        _shift_mol_to_real_space(mol, ref_centroid)

        partial_ok = False
        try:
            tmp = Chem.Mol(mol); Chem.SanitizeMol(tmp)
            mol = tmp; partial_ok = True
        except Exception:
            try:
                tmp = Chem.Mol(mol)
                Chem.SanitizeMol(tmp, sanitizeOps=PARTIAL_OPS)
                mol = tmp; partial_ok = True
            except Exception:
                pass

        mols.append(mol); assembled.append(True); sanitized.append(partial_ok)
    return mols, assembled, sanitized


def _max_ring_size(mol) -> int:

    try:
        m = Chem.Mol(mol)
        Chem.GetSSSR(m)
        return max((len(r) for r in m.GetRingInfo().AtomRings()), default=0)
    except Exception:
        return 0


def _canon_smiles(mol):

    if mol is None:
        return None
    try:
        m = Chem.Mol(mol)
        Chem.SanitizeMol(m)
        return Chem.MolToSmiles(Chem.RemoveHs(m))
    except Exception:
        return None


_TIER_INF = 10 ** 6


def gate_criteria(args, tier: int = 0):

    min_rings = int(getattr(args, "require_rings", 0))
    min_arom = int(getattr(args, "require_aromatic", 1))
    max_alert = int(getattr(args, "max_alerts", 0))
    if tier >= 1:
        min_arom = 0
    if tier >= 2:
        max_alert += 2
    if tier >= 3:
        max_alert = _TIER_INF
    return min_rings, min_arom, max_alert


def next_effective_tier(args, tier: int, max_tier: int) -> int:

    cur = gate_criteria(args, tier)
    t = tier
    while t < max_tier:
        t += 1
        if gate_criteria(args, t) != cur:
            return t
    return tier


def _gate_rule_str(args, tier: int) -> str:

    r, a, k = gate_criteria(args, tier)
    return "ring>=%d,arom>=%d,alerts<=%s" % (r, a, "inf" if k >= _TIER_INF else k)


def passes_druglike_gate(mol, args, tier: int = 0) -> bool:

    if mol is None:
        return False
    try:
        from rdkit.Chem import QED
        m = Chem.Mol(mol)
        Chem.SanitizeMol(m)
        m = Chem.RemoveHs(m)
        min_rings, min_arom, max_alert = gate_criteria(args, tier)
        ri = m.GetRingInfo()


        if min_rings and ri.NumRings() < min_rings:
            return False
        if min_arom:
            narom = sum(1 for r in ri.AtomRings()
                        if all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r))
            if narom < min_arom:
                return False
        if max_alert < _TIER_INF and int(QED.properties(m).ALERTS) > max_alert:
            return False
    except Exception:
        return False
    return True


def passes_quality_gate(mol, args) -> bool:

    if mol is None:
        return False
    try:
        from RLutils.reward_functions import geom_strain_score
    except Exception:
        return True


    try:
        mol = Chem.RemoveHs(mol)
    except Exception:
        pass
    if geom_strain_score(mol, short_bond_A=args.short_bond_A, clash_A=args.clash_A) < args.strain_min:
        return False

    mr = getattr(args, "max_ring_max", 0)
    if mr and _max_ring_size(mol) > mr:
        return False
    return True


def save_molecules(
    valid_mols: List[Chem.Mol],
    pocket_out: Path,
    logger: logging.Logger,
) -> List[Tuple[str, str]]:

    saved: List[Tuple[str, str]] = []

    merged_path = pocket_out / "generated_mols.sdf"
    merged_writer = Chem.SDWriter(str(merged_path))
    for mol in valid_mols:
        try:
            merged_writer.write(mol)
        except Exception as e:
            logger.debug(f"  merged SDF 写入失败: {e}")
    merged_writer.close()

    for idx, mol in enumerate(valid_mols):
        tag = f"mol_{idx:03d}"
        sdf_path = pocket_out / f"{tag}.sdf"
        pdb_path = pocket_out / f"{tag}.pdb"

        sdf_p_str = ""
        pdb_p_str = ""
        try:
            w = Chem.SDWriter(str(sdf_path))
            w.write(mol)
            w.close()
            sdf_p_str = str(sdf_path)
        except Exception as e:
            logger.debug(f"  {tag} SDF 写入失败: {e}")

        try:
            Chem.MolToPDBFile(mol, str(pdb_path))
            pdb_p_str = str(pdb_path)
        except Exception as e:
            logger.debug(f"  {tag} PDB 写入失败: {e}")

        saved.append((sdf_p_str, pdb_p_str))

    return saved


def _try_import_sa_scorer():

    try:

        sys.path.insert(
            0,
            str(Path(__file__).resolve().parents[2] / "results" / "Docking" / "evaluateUtils"),
        )
        from sascorer import calculateScore
        return calculateScore
    except Exception as e:
        print(f"[bench] sascorer 不可用，SA score 将留空: {e}")
        return None


_SA_FN = _try_import_sa_scorer()


def rdkit_mol_props(mol: Chem.Mol) -> Dict[str, Optional[float]]:

    out: Dict[str, Optional[float]] = {
        "SA": None, "QED": None, "LogP": None, "MW": None,
        "HBD": None, "HBA": None, "RotBonds": None, "Lipinski": None,
    }
    if mol is None:
        return out

    if _SA_FN is not None:
        try:
            out["SA"] = float(_SA_FN(mol))
        except Exception:
            out["SA"] = None

    try:
        out["QED"]      = float(QED.qed(mol))
        out["LogP"]     = float(Descriptors.MolLogP(mol))
        out["MW"]       = float(Descriptors.MolWt(mol))
        out["HBD"]      = int(rdMolDescriptors.CalcNumHBD(mol))
        out["HBA"]      = int(rdMolDescriptors.CalcNumHBA(mol))
        out["RotBonds"] = int(rdMolDescriptors.CalcNumRotatableBonds(mol))
        out["Lipinski"] = bool(
            out["MW"] <= 500 and out["LogP"] <= 5
            and out["HBD"] <= 5 and out["HBA"] <= 10
        )
    except Exception:
        pass
    return out


def eval_tanimoto(
    gen_mols: List[Optional[Chem.Mol]],
    ref_mol: Optional[Chem.Mol],
    logger: logging.Logger,
) -> List[Optional[float]]:
    if ref_mol is None:
        logger.warning("  参考分子 None，跳过 Tanimoto")
        return [None] * len(gen_mols)
    try:
        ref_fp = AllChem.GetMorganFingerprintAsBitVect(ref_mol, radius=2, nBits=2048)
    except Exception as e:
        logger.warning(f"  参考配体指纹计算失败: {e}")
        return [None] * len(gen_mols)

    scores: List[Optional[float]] = []
    for mol in gen_mols:
        if mol is None:
            scores.append(None)
            continue
        try:
            fp = AllChem.GetMorganFingerprintAsBitVect(mol, radius=2, nBits=2048)
            scores.append(float(DataStructs.TanimotoSimilarity(ref_fp, fp)))
        except Exception:
            scores.append(None)
    return scores


def safe_mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def safe_fmt(v, spec=".3f", na="N/A"):

    try:
        return format(v, spec)
    except Exception:
        return na


def fmt(v, d=4):
    return round(v, d) if isinstance(v, (int, float)) else ""


def _prep_receptor_pdbqt(pdb_path: str, out_pdbqt: str,
                         obabel_exe: str = "obabel") -> Optional[str]:

    if os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    try:
        d = os.path.dirname(out_pdbqt)
        if d:
            os.makedirs(d, exist_ok=True)
        subprocess.run([obabel_exe, str(pdb_path), "-O", out_pdbqt, "-xr"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        return out_pdbqt if (os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0) else None
    except Exception:
        return None


def _mmff_relax_constrained(mol: Chem.Mol, max_displ: float = 0.4) -> Chem.Mol:

    try:
        molH = Chem.AddHs(mol, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(molH)
        if props is None:
            return mol
        ff = AllChem.MMFFGetMoleculeForceField(molH, props)
        if ff is None:
            return mol
        for a in molH.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), max_displ, 1.0e3)
        ff.Minimize(maxIts=200)
        return Chem.RemoveHs(molH)
    except Exception:
        return mol


def _vina_score_mol(mol: Chem.Mol, receptor_pdbqt: str,
                    center: np.ndarray, vina_exe: str,
                    box_size: float = 25.0, timeout: int = 60,
                    mmff_relax: bool = True,
                    obabel_exe: str = "obabel") -> Optional[float]:

    if mol is None or receptor_pdbqt is None:
        return None
    try:
        m = Chem.Mol(mol)
        if mmff_relax:
            m = _mmff_relax_constrained(m)
        if m.GetNumConformers() == 0:
            return None
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()
            subprocess.run([obabel_exe, sdf, "-O", pdbqt],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt,
                 "--score_only",
                 "--center_x", f"{cx:.3f}",
                 "--center_y", f"{cy:.3f}",
                 "--center_z", f"{cz:.3f}",
                 "--size_x", str(box_size),
                 "--size_y", str(box_size),
                 "--size_z", str(box_size)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            out = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for pat in (r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+\.?\d*)",
                        r"Affinity\s*:\s*([-+]?\d+\.?\d*)"):
                mm = re.search(pat, out)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


def _vina_dock_mol(mol, receptor_pdbqt, center, vina_exe,
                   box_size=20.0, exhaustiveness=8, timeout=120,
                   obabel_exe="obabel"):

    if mol is None or receptor_pdbqt is None:
        return None
    try:
        m = Chem.Mol(mol)
        if m.GetNumConformers() == 0:
            return None
        cx, cy, cz = float(center[0]), float(center[1]), float(center[2])
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            out = os.path.join(td, "out.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()
            subprocess.run([obabel_exe, sdf, "-O", pdbqt],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt,
                 "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                 "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size),
                 "--out", out, "--num_modes", "1", "--exhaustiveness", str(exhaustiveness),
                 "--cpu", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            txt = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for line in txt.splitlines():
                mm = re.match(r"\s+1\s+([-+]?\d+\.\d+)", line)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


def run_vina_for_pocket(
    valid_mols: List[Chem.Mol],
    pdb_path: Path,
    ref_centroid: torch.Tensor,
    pocket_out: Path,
    args,
    logger: logging.Logger,
) -> List[Optional[float]]:


    rec_pdbqt = str(pocket_out / "receptor.pdbqt")
    rec_pdbqt = _prep_receptor_pdbqt(str(pdb_path), rec_pdbqt, obabel_exe=args.obabel_exe)
    if rec_pdbqt is None:
        logger.warning("  [Vina] receptor PDBQT 转换失败, 跳过本 pocket docking")
        return [None] * len(valid_mols)


    center = ref_centroid.numpy()


    scores: List[Optional[float]] = []
    n_ok = 0
    for idx, mol in enumerate(valid_mols):
        if getattr(args, "vina_dock", False):
            aff = _vina_dock_mol(
                mol, rec_pdbqt, center, args.vina_exe,
                box_size=args.vina_box_size, exhaustiveness=args.vina_exhaustiveness,
                timeout=args.vina_timeout, obabel_exe=args.obabel_exe,
            )
        else:
            aff = _vina_score_mol(
                mol, rec_pdbqt, center, args.vina_exe,
                box_size=args.vina_box_size, timeout=args.vina_timeout,
                mmff_relax=args.vina_mmff_relax, obabel_exe=args.obabel_exe,
            )
        scores.append(aff)
        if aff is not None:
            n_ok += 1
    logger.info(f"  [Vina] {n_ok}/{len(valid_mols)} 成功, "
                f"mean={safe_fmt(safe_mean(scores), '.2f')} kcal/mol")
    return scores


def main():
    args = get_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    set_seed(args.seed)

    benchmark_root = Path(args.benchmark_root).expanduser().resolve()
    if args.output_dir is None:
        ts = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        out_dir = benchmark_root / "results" / f"run_{ts}"
    else:
        out_dir = Path(args.output_dir).expanduser().resolve()
    out_dir.mkdir(parents=True, exist_ok=True)


    try:
        _si0, _sn0 = args.shard.split("/")
        _log_suffix = "" if int(_sn0) == 1 else f"_shard{int(_si0)}of{int(_sn0)}"
    except Exception:
        _log_suffix = ""
    logger = setup_logger(out_dir, suffix=_log_suffix)
    logger.info("=" * 70)
    logger.info("CovaGen-3D-v2 Benchmark Runner")
    logger.info(f"benchmark_root : {benchmark_root}")
    logger.info(f"output_dir     : {out_dir}")
    logger.info(f"device         : {device}")
    logger.info(f"ckpt           : {args.ckpt}")
    logger.info(f"atype_mode     : {args.atype_mode} (会被 ckpt 覆盖)")
    logger.info(f"target_valid   : {args.target_valid}  n_per_pocket: {args.n_per_pocket}")
    logger.info(f"n_steps        : {args.n_steps}  solver: {args.solver}")
    logger.info(f"n_atoms_mode   : {args.n_atoms_mode}")
    _natoms_prior = None
    if args.n_atoms_mode == "pocket":
        if not args.n_atoms_prior:
            raise SystemExit("--n_atoms_mode pocket 必须同时传 --n_atoms_prior <npz>")
        _natoms_prior = load_natoms_prior(args.n_atoms_prior)
        logger.info(f"n_atoms_prior  : {args.n_atoms_prior}  "
                    f"(N_P {_natoms_prior['np_lo']}..{_natoms_prior['np_hi']}, "
                    f"N_L {_natoms_prior['nl_lo']}..{_natoms_prior['nl_hi']}, "
                    f"{_natoms_prior['n_pairs']} 训练对)")

        if _natoms_prior["pocket_max"] and _natoms_prior["pocket_max"] != args.pocket_max_atoms:
            raise SystemExit(
                f"先验拟合用的 pocket cap={_natoms_prior['pocket_max']}，"
                f"本次推理是 {args.pocket_max_atoms} —— 口径不一致，N_P 查表会错。"
                f"请用同样的 --pocket_max_atoms 重跑，或重建先验。")
    logger.info(f"vina_exe       : {args.vina_exe or '(关闭)'}")


    logger.info("加载模型 + ckpt ...")
    model, train_args = load_ckpt(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {n_params:,}  (训练时 args 摘要: "
                f"atype_mode={train_args.get('atype_mode', '?')}, "
                f"d_model={train_args.get('d_model', '?')}, "
                f"n_layers={train_args.get('n_layers', '?')})")

    fm = AtomSpaceFlowMatching(
        sigma_min=args.sigma_min,
        use_per_sample_ot=False,
        atype_mode=args.atype_mode,
    )


    pairs = collect_benchmark_pairs(
        benchmark_root, args.pocket_subdir, args.ligand_subdir,
        args.pocket_suffix, args.ligand_suffix, logger,
    )
    if not pairs:
        logger.error("benchmark 目录下未找到任何 (pdb, sdf) 对，请检查路径 / suffix")
        sys.exit(1)


    try:
        _si, _sn = args.shard.split("/")
        shard_i, shard_n = int(_si), int(_sn)
        assert 1 <= shard_i <= shard_n
    except Exception:
        logger.error(f"--shard 格式错误: {args.shard}，应该形如 '1/3'")
        sys.exit(1)
    if args.shuffle_pockets:
        import random
        random.Random(args.seed).shuffle(pairs)
    if shard_n > 1:
        pairs = pairs[shard_i - 1 :: shard_n]
        logger.info(f"shard {shard_i}/{shard_n}：本进程处理 {len(pairs)} 个 pocket")
    if args.limit_pockets and args.limit_pockets > 0:
        pairs = pairs[: args.limit_pockets]
        logger.info(f"--limit_pockets {args.limit_pockets} 生效，实际评估 {len(pairs)} 个")

    rng = np.random.RandomState(args.seed)
    summary_rows: List[Dict] = []
    t_all = time.time()

    _traj_emitted = False
    _traj_rdkit_done = False
    for p_idx, (pocket_id, pdb_path, sdf_path) in enumerate(tqdm(pairs, desc="Benchmark")):
        logger.info("─" * 60)
        logger.info(f"[{p_idx+1}/{len(pairs)}] {pocket_id}")
        pocket_out = out_dir / pocket_id
        pocket_out.mkdir(exist_ok=True)


        ref_mol = _read_reference_ligand(sdf_path)
        if ref_mol is None:
            logger.error(f"  reference ligand 无法读取 / 无 3D 构象: {sdf_path}")
            summary_rows.append({"pocket_id": pocket_id, "error": "ref_ligand_unreadable"})
            continue
        gt_n_atoms = int(ref_mol.GetNumAtoms())

        try:
            pocket_b1, ref_centroid = build_pocket_batch_from_pdb(
                pdb_path, ref_mol,
                radius=args.pocket_radius,
                pocket_cutoff_A=args.pocket_cutoff_A,
                pocket_max=args.pocket_max_atoms,
                device=device,
            )
        except Exception as e:
            logger.error(f"  pocket 构建失败: {e}")
            summary_rows.append({"pocket_id": pocket_id, "error": f"pocket_build:{e}"})
            continue
        logger.info(f"  pocket atoms after cap: {pocket_b1['xyz'].shape[1]}  "
                    f"ref_ligand heavy atoms: {gt_n_atoms}")


        if (args.n_atoms_mode == "gt" and gt_n_atoms is not None
                and not (args.n_atoms_min <= gt_n_atoms <= args.n_atoms_max)):
            logger.warning(
                f"  ⚠ gt 原子数 {gt_n_atoms} 超出 [{args.n_atoms_min},{args.n_atoms_max}]，"
                f"实际会按 {max(args.n_atoms_min, min(args.n_atoms_max, gt_n_atoms))} 生成 "
                f"—— 本 pocket 的 gt 并未真正生效。建议 --n_atoms_min 6 --n_atoms_max 60")


        valid_mols: List[Chem.Mol] = []
        total_attempts = 0
        total_assembled = 0
        total_sanitized = 0
        total_gate_eval = 0
        total_gate_pass = 0
        total_sanitized_strict = 0
        if args.resume:
            existing = pocket_out / "generated_mols.sdf"
            if existing.exists():
                suppl = Chem.SDMolSupplier(str(existing), removeHs=False)
                valid_mols = [m for m in suppl if m is not None]
                logger.info(f"  [续跑] 已有 {len(valid_mols)} 个分子")


        _seen_smi = set()
        _stall_rounds = 0

        _gate_tier = 0


        total_dg_eval = 0
        total_dg_pass = 0
        total_dup_skipped = 0
        if getattr(args, "dedup_sampling", False) and valid_mols:
            _kept = []
            for _m in valid_mols:
                _s = _canon_smiles(_m)
                if _s is None or _s in _seen_smi:
                    continue
                _seen_smi.add(_s)
                _kept.append(_m)
            if len(_kept) != len(valid_mols):
                logger.info(f"  [续跑·去重] {len(valid_mols)} → {len(_kept)} 个唯一有效分子")
            valid_mols = _kept


        if len(valid_mols) >= args.target_valid:
            valid_mols = valid_mols[: args.target_valid]
            logger.info(f"  达到 {args.target_valid}，跳过采样")
        else:
            for round_idx in range(1, args.max_rounds + 1):
                if len(valid_mols) >= args.target_valid:
                    break
                needed = args.target_valid - len(valid_mols)
                n_this_round = min(args.n_per_pocket, max(needed, 4))

                Nl_list = [
                    decide_n_atoms(args.n_atoms_mode, args, gt_n_atoms, rng,
                                   n_pocket=pocket_b1["xyz"].shape[1],
                                   prior=_natoms_prior)
                    for _ in range(n_this_round)
                ]
                logger.info(f"  [round {round_idx}] 采 {n_this_round} 个分子；"
                            f"Nl 列表 (前 10): {Nl_list[:10]}")


                round_samples: List[Dict[str, torch.Tensor]] = []
                for b0 in range(0, n_this_round, args.batch_within_pocket):
                    sub = Nl_list[b0: b0 + args.batch_within_pocket]

                    _tc = None
                    if args.save_traj and not _traj_emitted:
                        _tc = {"ts": [float(x) for x in args.traj_ts.split(",") if x.strip()],
                               "out_dir": args.save_traj, "row": args.traj_row}
                        _traj_emitted = True
                        logger.info(f"  [traj] 导出采样轨迹 → {args.save_traj}")
                    try:
                        round_samples.extend(sample_for_pocket(
                            model, fm, pocket_b1, sub,
                            n_steps=args.n_steps, solver=args.solver,
                            sigma_init=args.sigma_init, device=device,
                            traj_cfg=_tc,
                        ))
                    except torch.cuda.OutOfMemoryError:
                        logger.warning(f"  OOM at round {round_idx} batch {b0}; "
                                       f"retry batch=1")
                        torch.cuda.empty_cache()
                        for n_l in sub:
                            try:
                                round_samples.extend(sample_for_pocket(
                                    model, fm, pocket_b1, [n_l],
                                    n_steps=args.n_steps, solver=args.solver,
                                    sigma_init=args.sigma_init, device=device,
                                ))
                            except Exception as e:
                                logger.error(f"    单分子采样仍失败 (Nl={n_l}): {e}")
                    except Exception as e:
                        logger.error(f"  采样失败: {e}; 跳过本 mini-batch")
                        continue

                if not round_samples:
                    logger.error(f"  [round {round_idx}] 本轮 0 个样本，跳过本 pocket")
                    break

                mols_raw, assembled, sanitized = assemble_and_validate(
                    round_samples, ref_centroid, mode=args.reconstruct_mode,
                )


                if args.save_traj and _traj_emitted and not _traj_rdkit_done and mols_raw:
                    _i = min(args.traj_row, len(mols_raw) - 1)
                    _m = mols_raw[_i] if _i >= 0 else None
                    if _m is not None:
                        try:
                            os.makedirs(args.save_traj, exist_ok=True)
                            _p = os.path.join(args.save_traj, "traj_t100_rdkit.sdf")
                            with open(_p, "w") as _f:
                                _f.write(Chem.MolToMolBlock(_m, kekulize=False))
                                _f.write("$$$$\n")
                            logger.info(f"  [traj] t=1 重建版({args.reconstruct_mode}) → {_p}")
                        except Exception as e:
                            logger.warning(f"  [traj] 重建版写出失败: {e}")
                    _traj_rdkit_done = True

                total_attempts += len(round_samples)
                total_assembled += int(sum(assembled))
                total_sanitized += int(sum(sanitized))

                total_sanitized_strict += sum(
                    1 for m, ok in zip(mols_raw, sanitized)
                    if ok and m is not None and _strict_sanitize_ok(m)
                )


                new_valid = []
                for mol, san in zip(mols_raw, sanitized):
                    if not (san and mol is not None):
                        continue
                    if args.quality_gate:
                        total_gate_eval += 1
                        if not passes_quality_gate(mol, args):
                            continue
                        total_gate_pass += 1
                    if args.druglike_gate:
                        total_dg_eval += 1
                        if not passes_druglike_gate(mol, args, _gate_tier):
                            continue
                        total_dg_pass += 1
                    if getattr(args, "dedup_sampling", False):
                        _s = _canon_smiles(mol)
                        if _s is None or _s in _seen_smi:
                            total_dup_skipped += 1
                            continue
                        _seen_smi.add(_s)
                    new_valid.append(mol)
                valid_mols.extend(new_valid)

                if getattr(args, "early_stop_rounds", 0) > 0:
                    _stall_rounds = 0 if new_valid else _stall_rounds + 1
                    if _stall_rounds >= args.early_stop_rounds:


                        _nt = (next_effective_tier(args, _gate_tier, args.gate_max_tier)
                               if (args.druglike_gate and getattr(args, "gate_max_tier", 0) > 0)
                               else _gate_tier)
                        if _nt != _gate_tier:
                            _gate_tier = _nt
                            _stall_rounds = 0
                            _mr, _ma, _mk = gate_criteria(args, _gate_tier)
                            logger.info(
                                f"  [退避] 连续 {args.early_stop_rounds} 轮无新分子 → "
                                f"药性门降到第 {_gate_tier} 档"
                                f"（环>={_mr} 芳香>={_ma} 警报<="
                                f"{'∞' if _mk >= _TIER_INF else _mk}）")
                        else:
                            logger.info(f"  [早停] 连续 {_stall_rounds} 轮无新唯一分子；"
                                        f"停在 {len(valid_mols)}/{args.target_valid}"
                                        f"（药性门已在第 {_gate_tier} 档，无档可降）")
                            break
                _gate_msg = (f"  gate_pass={total_gate_pass}/{total_gate_eval}"
                             if args.quality_gate else "")
                logger.info(f"  [round {round_idx}] assembled={sum(assembled)}/{len(round_samples)}  "
                            f"sanitized={sum(sanitized)}/{len(round_samples)}{_gate_msg}  "
                            f"累计 valid={len(valid_mols)}/{args.target_valid}")


                if valid_mols and not args.dry_run:
                    save_molecules(valid_mols[: args.target_valid], pocket_out, logger)

            valid_mols = valid_mols[: args.target_valid]

        if not valid_mols:


            summary_rows.append({
                "pocket_id":     pocket_id,
                "num_attempts":  total_attempts,
                "num_valid":     0,
                "validity":      0.0,
                "gt_heavy_atoms": gt_n_atoms,
                "druglike_gate": "on" if args.druglike_gate else "off",
                "dg_eval":       total_dg_eval if args.druglike_gate else "",
                "dg_pass_rate":  (fmt(total_dg_pass / total_dg_eval)
                                  if (args.druglike_gate and total_dg_eval) else ""),
                "dup_skipped":   total_dup_skipped if getattr(args, "dedup_sampling", False) else "",
                "gate_tier":     (_gate_tier if args.druglike_gate else ""),
                "gate_rule":     (_gate_rule_str(args, _gate_tier)
                                  if args.druglike_gate else ""),
            })
            logger.warning(f"  本 pocket 0 个 valid 分子，跳过指标")
            continue


        saved_paths = (
            save_molecules(valid_mols, pocket_out, logger)
            if not args.dry_run else [("", "") for _ in valid_mols]
        )


        validity_rate = (
            total_sanitized_strict / total_attempts if total_attempts else 0.0
        )
        validity_partial_rate = (
            total_sanitized / total_attempts if total_attempts else 0.0
        )
        assembled_rate = total_assembled / total_attempts if total_attempts else 1.0


        chem_rows = [rdkit_mol_props(mol) for mol in valid_mols]
        mean_sa   = safe_mean([r["SA"]   for r in chem_rows])
        mean_qed  = safe_mean([r["QED"]  for r in chem_rows])
        mean_logp = safe_mean([r["LogP"] for r in chem_rows])
        mean_mw   = safe_mean([r["MW"]   for r in chem_rows])
        lip_rate  = safe_mean([
            int(r["Lipinski"]) for r in chem_rows if r["Lipinski"] is not None
        ])
        logger.info(f"  validity(strict)={validity_rate:.2%}  "
                    f"validity(partial)={validity_partial_rate:.2%}  "
                    f"assembled={assembled_rate:.2%}  "
                    f"valid={len(valid_mols)}/{total_attempts}")
        logger.info(f"  SA={safe_fmt(mean_sa,'.3f')}  QED={safe_fmt(mean_qed,'.3f')}  "
                    f"LogP={safe_fmt(mean_logp,'.3f')}  MW={safe_fmt(mean_mw,'.1f')}  "
                    f"Lipinski={safe_fmt(lip_rate,'.2%')}")


        tan_scores = eval_tanimoto(valid_mols, ref_mol, logger)
        mean_tan = safe_mean(tan_scores)
        hit_rate = sum(
            1 for s in tan_scores if s is not None and s >= args.tanimoto_threshold
        ) / max(len(tan_scores), 1)
        logger.info(f"  Tanimoto avg={safe_fmt(mean_tan,'.3f')}  "
                    f"hit(≥{args.tanimoto_threshold})={safe_fmt(hit_rate,'.2%')}")


        vina_scores: List[Optional[float]] = [None] * len(valid_mols)
        mean_vina = None
        if args.vina_exe and not args.dry_run:
            vina_scores = run_vina_for_pocket(
                valid_mols, pdb_path, ref_centroid, pocket_out, args, logger,
            )
            mean_vina = safe_mean(vina_scores)


        summary_rows.append({
            "pocket_id":         pocket_id,
            "num_attempts":      total_attempts,
            "num_valid":         len(valid_mols),
            "validity":          fmt(validity_rate),
            "validity_partial":  fmt(validity_partial_rate),
            "assembled_rate":    fmt(assembled_rate),
            "mean_SA":           fmt(mean_sa),
            "mean_QED":          fmt(mean_qed),
            "mean_LogP":         fmt(mean_logp),
            "mean_MW":           fmt(mean_mw),
            "lipinski_rate":     fmt(lip_rate),
            "mean_tanimoto":     fmt(mean_tan),
            "tanimoto_hit_rate": fmt(hit_rate),
            "mean_dock_score":   fmt(mean_vina, 2) if mean_vina is not None else "",
            "gt_heavy_atoms":    gt_n_atoms,
            "quality_gate":      "on" if args.quality_gate else "off",

            "druglike_gate":     "on" if args.druglike_gate else "off",
            "dg_pass_rate":      (fmt(total_dg_pass / total_dg_eval)
                                  if (args.druglike_gate and total_dg_eval) else ""),
            "dg_eval":           total_dg_eval if args.druglike_gate else "",


            "gate_tier":         (_gate_tier if args.druglike_gate else ""),
            "gate_rule":         (_gate_rule_str(args, _gate_tier)
                                  if args.druglike_gate else ""),
            "dup_skipped":       (total_dup_skipped
                                  if getattr(args, "dedup_sampling", False) else ""),
            "n_unique":          (len(_seen_smi)
                                  if getattr(args, "dedup_sampling", False) else ""),
            "gate_pass_rate":    (fmt(total_gate_pass / total_gate_eval)
                                  if (args.quality_gate and total_gate_eval) else ""),
        })


        detail = {
            "pocket_id":  pocket_id,
            "pdb_path":   str(pdb_path),
            "sdf_path":   str(sdf_path),
            "ref_centroid": ref_centroid.tolist(),
            "molecules": [
                {
                    "mol_idx":   idx,
                    "sdf_file":  sdf_p,
                    "pdb_file":  pdb_p,
                    "chem":      chem,
                    "tanimoto":  tan,
                    "vina_raw":  vina,
                }
                for idx, (chem, tan, vina, (sdf_p, pdb_p))
                in enumerate(zip(chem_rows, tan_scores, vina_scores, saved_paths))
            ],
        }
        if not args.dry_run:
            with open(pocket_out / "detail.json", "w") as f:
                json.dump(detail, f, indent=2)

        if args.dry_run:
            logger.info("--dry_run: 一个 pocket 跑完，停止")
            break


    csv_suffix = "" if shard_n == 1 else f"_shard{shard_i}of{shard_n}"
    csv_path = out_dir / f"results_summary{csv_suffix}.csv"
    if summary_rows:
        all_keys = sorted({k for r in summary_rows for k in r.keys()})
        for r in summary_rows:
            for k in all_keys:
                r.setdefault(k, "")
        with open(csv_path, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=all_keys)
            w.writeheader()
            w.writerows(summary_rows)


    valid_rows = [r for r in summary_rows
                  if "error" not in r and r.get("num_valid", 0)]
    logger.info("=" * 70)
    logger.info(f"全局统计：总 pocket={len(pairs)}  成功={len(valid_rows)}  "
                f"用时={time.time() - t_all:.1f}s")
    if valid_rows:
        def gm(k):
            return safe_mean([r[k] for r in valid_rows if r.get(k) not in ("", None)])
        logger.info(f"  平均 validity(strict):  {safe_fmt(gm('validity'),'.2%')}")
        logger.info(f"  平均 validity(partial): {safe_fmt(gm('validity_partial'),'.2%')}")
        logger.info(f"  平均 assembled:         {safe_fmt(gm('assembled_rate'),'.2%')}")
        logger.info(f"  平均 SA:                {safe_fmt(gm('mean_SA'),'.3f')}")
        logger.info(f"  平均 QED:               {safe_fmt(gm('mean_QED'),'.3f')}")
        logger.info(f"  平均 LogP:              {safe_fmt(gm('mean_LogP'),'.3f')}")
        logger.info(f"  平均 MW:                {safe_fmt(gm('mean_MW'),'.1f')}")
        logger.info(f"  Lipinski 通过率:        {safe_fmt(gm('lipinski_rate'),'.2%')}")
        logger.info(f"  平均 Tanimoto:          {safe_fmt(gm('mean_tanimoto'),'.3f')}")
        logger.info(f"  Tanimoto 命中率:        {safe_fmt(gm('tanimoto_hit_rate'),'.2%')}")
        if args.vina_exe:
            logger.info(f"  平均 Vina:              {safe_fmt(gm('mean_dock_score'),'.2f')} kcal/mol")
        else:
            logger.info(f"  (Vina docking: 未开启, 加 --vina_exe <路径> 启用)")

    logger.info(f"汇总 CSV   → {csv_path}")
    logger.info(f"分子文件   → {out_dir}/<pocket_id>/mol_XXX.sdf / .pdb / generated_mols.sdf")


if __name__ == "__main__":
    main()
