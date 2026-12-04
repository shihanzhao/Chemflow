"""CovaGen-3D-v2 Benchmark Evaluation Script
==============================================

把 `pl_sample_flow_v2` 的采样管线包装成 benchmark 评估：
  1. 扫描 ``<benchmark_root>/pocket/*.pdb`` + ``<benchmark_root>/reference_ligand/*.sdf``
  2. 每个 pocket 用 absorbing-state DFM 采 ``--target_valid`` 个有效分子
     （循环采样直到凑够）
  3. 写 SDF + PDB（每分子单独 + 合并）
  4. 用纯 RDKit 算 validity / QED / LogP / MW / Lipinski / SA / Tanimoto
  5. (可选) 指定 --vina_exe 后自动跑 AutoDock Vina --score_only docking

Spec / 项目架构.md 对照：
  - pocket → § 2.2 / § 3.2 (PocketEncoder 输入)
  - sample → § 3.7 + pl_sample_flow_v2._sample_absorbing_with_mask
  - ligand pharm 在 forward 由 PharmPredictor 在线推断（§ 3.4），benchmark 不喂 GT

测试集结构（用户实际路径）::

    /nvme/zhaosh/benchmark/
    ├── pocket/             <ID>_pocket.pdb          (CovaGen 训练同源命名)
    └── reference_ligand/   <ID>_ligand.sdf          (RDKit readable)

输出结构::

    <output_dir>/
    ├── <pocket_id>/
    │   ├── generated_mols.sdf        本 pocket 所有有效分子合并
    │   ├── mol_000.sdf  mol_000.pdb  每分子单独（供 Vina 输入）
    │   ├── ...
    │   └── detail.json               逐分子 RDKit 指标 + 文件路径
    ├── results_summary.csv           每 pocket 平均指标，可直接读 Excel
    └── benchmark.log

CLI 标准用法（lthpc，GPU 5）::

    cd /nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training

    CUDA_VISIBLE_DEVICES=5 nohup python -m optdiffusion.run_benchmark \\
        --ckpt /nvme/zhaosh/runs/flow_v2_full4/final_step_00700000.pt \\
        --benchmark_root /nvme/zhaosh/benchmark \\
        --output_dir     /nvme/zhaosh/runs/flow_v2_full4/benchmark_700k/ \\
        --target_valid 100 \\
        --n_per_pocket 20 \\
        --n_steps 50 --solver heun \\
        --n_atoms_mode gt \\
        > /nvme/zhaosh/runs/flow_v2_full4/benchmark_700k.launch.log 2>&1 &
"""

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

# ── 工程模块（与 pl_sample_flow_v2 同包，复用其采样实现） ──────────────────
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

# 复用 pl_sample_flow_v2 的核心函数 —— 不要复制一份，避免日后修了 sampler 忘了同步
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


# ─────────────────────────────────────────────────────────────────────────────
# CLI
# ─────────────────────────────────────────────────────────────────────────────


def get_args():
    p = argparse.ArgumentParser(
        description="CovaGen-3D-v2 Benchmark Runner（含 pocket-conditioned 采样 + RDKit 评估）"
    )

    # 模型 / ckpt（pl_sample_flow_v2 的 load_ckpt 会自动从 ckpt['args'] 恢复 d_model / atype_mode 等）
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

    # benchmark 数据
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

    # 采样规模 / 控制
    p.add_argument("--target_valid", type=int, default=100,
                   help="每口袋目标有效分子数（循环采样直到凑够）")
    p.add_argument("--n_per_pocket", type=int, default=20,
                   help="每一轮采样的分子数（凑不够会继续循环）")
    p.add_argument("--batch_within_pocket", type=int, default=10,
                   help="同一 pocket 内并行采样的 mini-batch 大小（OOM 时自动降到 1）")
    p.add_argument("--max_rounds", type=int, default=10,
                   help="单 pocket 最多循环采样轮数（防止极端无效分子卡死）")

    # 采样器内拒绝采样（quality gate）— 几何应变门，过不了的不计入 target_valid，重采补足。
    # 门只看几何（短键/clash，独立于 binding 指标），可安全报 Vina/Tanimoto（§5.1 / TD-9）。
    # 默认 off，向后兼容。门严时按需抬 --max_rounds。
    p.add_argument("--quality_gate", action="store_true", default=False,
                   help="开启采样器内几何拒绝采样：strain<strain_min 的分子丢弃重采")
    p.add_argument("--strain_min", type=float, default=0.5,
                   help="geom_strain_score 阈值（[0,1]，1=干净）；< 此值的分子被门拒")
    # 采样器内药性拒绝采样 — 芳香/警报门（探针汇总 §5）
    p.add_argument("--druglike_gate", action="store_true", default=False,
                   help="开启采样器内药性拒绝采样：芳香环<require_aromatic 或 QED警报>max_alerts 的分子丢弃重采")
    p.add_argument("--require_aromatic", type=int, default=1, help="最少芳香环数（默认 1）")
    p.add_argument("--max_alerts", type=int, default=0, help="最多 QED 结构警报数（默认 0）")
    # ── A 部分：结构底线（2026-08-26 新增）──────────────────────────────────
    # 实测（tools/mol_chem_profile.py + gate_variant_sweep.py，88,341 个分子）：
    #   旧门 `arom>=1 & alerts=0` 只放行 **21.5% 的共晶配体**（73/93 口袋的参考配体
    #   自己都过不了），且 24 个口袋整块归零。晶体配体 ALERTS 中位数就是 1。
    #   改成 `ring>=1 & alerts<=2`：晶体通过率 81.7%、我们门前通过率 10.6%→76.5%、
    #   全灭口袋 45→6。标定口径 =「让 80% 以上实验观测到的结合物能通过」。
    # ⚠ 默认值 0 / 保持旧行为，新行为必须显式开启，否则历史命令不可复现。
    p.add_argument("--require_rings", type=int, default=0,
                   help="最少环数（任意类型，含脂肪环）。挡无环的松散链状垃圾；0=关闭（默认，向后兼容）")
    # ── C 部分：退避（2026-08-26 新增）─────────────────────────────────────
    # 某 pocket 连续 --early_stop_rounds 轮无新分子时，**先放宽一档再放弃**。
    # 放宽顺序：先去掉芳香要求（最易与口袋天然化学冲突 —— 糖结合位点靠 CH/π 结合，
    # 其配体本就无芳香环），再逐步放警报，最后只留"至少一个环"。
    # 档位写进 results_summary.csv，"多少口袋满足第 0 档"本身就是可报告的结果。
    p.add_argument("--gate_max_tier", type=int, default=0,
                   help="药性门退避的最大档位（0=关闭退避，默认；建议 2~3）")
    # 采样内去重 + 早停（2026-08-02，配合 druglike_gate 的 fail-close 修复）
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

    # ODE 设置
    p.add_argument("--n_steps",    type=int, default=50)
    p.add_argument("--solver",     default="heun", choices=["euler", "heun"])
    p.add_argument("--sigma_init", type=float, default=1.0)
    p.add_argument("--sigma_min",  type=float, default=1e-4)
    p.add_argument("--pocket_cutoff_A", type=float, default=10.0,
                   help="按最近 ligand 原子距离裁 pocket，匹配训练 LMDB；0=不裁")

    # N_l 决策
    p.add_argument("--n_atoms_mode", default="gt",
                   choices=["gt", "fixed", "uniform", "pocket"],
                   help="gt: 用参考配体的真实重原子数（**需要答案**，新靶点用不了）；"
                        "fixed: 用 --n_atoms_fixed；uniform: [min,max] 均匀采样（无信息）；"
                        "pocket: 按 p(N_L|N_P) 条件分布采样（**不需要参考配体**，需 --n_atoms_prior）")
    # ── TODO-1：口袋条件的原子数先验（2026-08-26 新增）─────────────────────
    # gt 模式把参考配体的重原子数直接抄进输入：新靶点没有这个数，且同一口袋 20 个分子
    # 尺寸全一样（日志 `Nl 列表 = [21,21,...]`），人为砍掉一个多样性维度。
    # pocket 模式对齐 DiffSBDD 的 N_L ~ p(N_L|N_P)（Nat Comput Sci 2024），先验由
    # tools/build_natoms_prior.py 在**训练集**上拟合。默认仍是 gt，向后兼容。
    p.add_argument("--n_atoms_prior", type=str, default=None,
                   help="build_natoms_prior.py 产出的 .npz；--n_atoms_mode pocket 时必需")
    p.add_argument("--n_atoms_fixed", type=int, default=24)
    p.add_argument("--n_atoms_min",   type=int, default=8)
    p.add_argument("--n_atoms_max",   type=int, default=48,
                   help="硬上限，防 pairwise bond tensor OOM")

    # pocket 处理（与训练管线对齐：mean-center + runtime cap 500）
    p.add_argument("--pocket_radius", type=float, default=0.0,
                   help="若 > 0，先以参考配体几何中心为圆心切 radius Å 内残基；"
                        "默认 0 = 不切，仅靠 collate runtime cap=500，匹配训练行为")
    p.add_argument("--pocket_max_atoms", type=int, default=POCKET_MAX_ATOMS,
                   help=f"pocket 原子上限（默认 {POCKET_MAX_ATOMS}，匹配 collate_atomspace 行为）")

    # Vina docking（默认关闭，指定 --vina_exe 时开启）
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

    # 评估
    p.add_argument("--tanimoto_threshold", type=float, default=0.4,
                   help="Tanimoto 命中阈值")

    # 输出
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
    # ── Fig.1 采样轨迹导出 ────────────────────────────────────────────
    # 放在 run_benchmark 而不是 pl_sample_flow_v2，是为了让图里的分子与论文
    # 正式 pipeline **完全同口径**：同样的 benchmark 93 口袋、同样的
    # --pocket_cutoff_A 10.0（铁律）、同样的 --reconstruct_mode。
    # pl_sample_flow_v2 不做 bond reconstruct（valency 不可信）且无 cutoff 参数，
    # 拿它导出的轨迹画图会与主表数据来自不同流程。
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


# ─────────────────────────────────────────────────────────────────────────────
# logger
# ─────────────────────────────────────────────────────────────────────────────


def setup_logger(out_dir: Path, suffix: str = "") -> logging.Logger:
    """文件 + 控制台双输出。suffix 给 shard 区分用，如 "_shard1of3"。"""
    logger = logging.getLogger("covagen_benchmark")
    logger.setLevel(logging.INFO)
    logger.propagate = False
    if logger.handlers:  # 避免多次 setup 重复 handler
        logger.handlers.clear()

    fmt = logging.Formatter("[%(asctime)s] %(message)s", datefmt="%H:%M:%S")
    fh = logging.FileHandler(out_dir / f"benchmark{suffix}.log", mode="a")
    fh.setFormatter(fmt)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(fmt)
    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


# ─────────────────────────────────────────────────────────────────────────────
# benchmark 文件扫描
# ─────────────────────────────────────────────────────────────────────────────


def collect_benchmark_pairs(
    benchmark_root: Path,
    pocket_subdir: str,
    ligand_subdir: str,
    pocket_suffix: str,
    ligand_suffix: str,
    logger: logging.Logger,
) -> List[Tuple[str, Path, Path]]:
    """按 ID 配对 pocket PDB 与 reference ligand SDF。

    ID 提取规则::
        ABC_pocket.pdb   →  ABC
        ABC_ligand.sdf   →  ABC

    若 suffix 不匹配（例如 pocket 文件没有 _pocket 后缀），自动 fallback 到
    用整个 stem 当 ID。
    """
    pocket_dir = benchmark_root / pocket_subdir
    ligand_dir = benchmark_root / ligand_subdir
    if not pocket_dir.is_dir():
        raise RuntimeError(f"pocket 目录不存在: {pocket_dir}")
    if not ligand_dir.is_dir():
        raise RuntimeError(f"reference_ligand 目录不存在: {ligand_dir}")

    def strip(stem: str, suffix: str) -> str:
        # suffix 形如 "_pocket.pdb" → 真实剥离的是 "_pocket"（扩展名 stem 已自动去）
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


# ─────────────────────────────────────────────────────────────────────────────
# pocket 装配（与 _make_pocket_batch 等价，但从 raw PDB + ref SDF 出发）
# ─────────────────────────────────────────────────────────────────────────────


def _read_reference_ligand(sdf_path: Path) -> Optional[Chem.Mol]:
    """读取 reference ligand（不去 H、取首个含 3D 构象的 mol）。"""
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
    """按 ligand center 切 radius Å 内的原子（同时切所有 per-atom 字段）。"""
    d = (pocket_dict["pos"] - center.view(1, 3)).norm(dim=-1)
    keep = d <= radius
    if keep.sum().item() == 0:
        # 没有原子在范围内 → 退化为全保留，让 runtime cap 处理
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
    """从 raw PDB + reference ligand → 模型可吃的 pocket batch (B=1)。

    复现 CovaGen 训练时的 LMDB 处理流程（crossdock_dataset_v2._process 中的
    pocket 部分），保证 train / benchmark 输入分布一致：

      1. PDBProtein(pdb).to_dict_atom() → (pos, atom, res, is_backbone)
      2. pocket_xyz -= reference_ligand_centroid                  # 与训练一致
      3. (可选) radius cut
      4. compute_pocket_pharm + pocket_pharm_to_7class
      5. 拼 feat = one_hot(element,6) + one_hot(res,21) + bb(1) + pharm(7) = 35 维
      6. runtime cap=pocket_max（取距 ligand 中心最近的原子）

    Returns
    -------
    pocket_b1 : dict 与 pl_sample_flow_v2._make_pocket_batch 同 schema
    ref_centroid : (3,) — 用于把模型在 mean-centered 空间生成的坐标搬回真实空间
    """
    protein = PDBProtein(str(pdb_path))
    pd_raw = protein.to_dict_atom()
    if pd_raw["pos"].numel() == 0:
        raise RuntimeError(f"PDB 解析后 0 原子: {pdb_path}")

    # ── reference ligand 质心（float32，对齐 LMDB 处理） ─────────────────
    ref_xyz = torch.from_numpy(
        ref_mol.GetConformer().GetPositions().astype("float32")
    )
    ref_centroid = ref_xyz.mean(dim=0)  # (3,)

    # ── mean-center pocket：减 ligand 质心 ──────────────────────────────
    pd = {
        "pos":         pd_raw["pos"] - ref_centroid.view(1, 3),
        "atom":        pd_raw["atom"],
        "res":         pd_raw["res"],
        "is_backbone": pd_raw["is_backbone"],
    }

    # ── 可选 radius cut（默认 0 = 不切，靠 runtime cap） ────────────────
    if radius > 0:
        # 切完后 ligand 质心仍在原点（因为我们已经减去 ref_centroid）
        pd = _radius_cut_pocket(pd, center=torch.zeros(3), radius=radius)

    # ── pocket pharm（6 类 → 7 类，与训练一致） ─────────────────────────
    # ── ligand cut（匹配训练 LMDB：到最近 ligand 原子距离 <= cutoff）──
    if pocket_cutoff_A > 0:
        lig_xyz_c = ref_xyz - ref_centroid.view(1, 3)
        dmin = torch.cdist(pd["pos"], lig_xyz_c).min(dim=-1).values
        keep = dmin <= pocket_cutoff_A
        if int(keep.sum().item()) > 0:
            pd = {k: v[keep] for k, v in pd.items()}
    pharm_6 = compute_pocket_pharm(pd["atom"], pd["res"], pd["is_backbone"])
    pharm_7 = pocket_pharm_to_7class(pharm_6)              # (P, 7)

    # ── runtime cap：取距 ligand 中心（原点）最近的 pocket_max 个 ──────
    P = pd["pos"].shape[0]
    if P > pocket_max:
        d_to_lig = pd["pos"].norm(dim=-1)
        _, idx = d_to_lig.topk(pocket_max, largest=False)
        idx = idx.sort().values
        pd = {k: v[idx] for k, v in pd.items()}
        pharm_7 = pharm_7[idx]
        P = pocket_max

    # ── 拼 35 维 feat ───────────────────────────────────────────────────
    el = F.one_hot(pd["atom"], num_classes=N_ELEMENT_POCKET).float()   # (P, 6)
    rs = F.one_hot(pd["res"], num_classes=N_RESIDUE).float()           # (P, 21)
    bb = pd["is_backbone"].view(-1, 1).float()                         # (P, 1)
    feat = torch.cat([el, rs, bb, pharm_7], dim=-1)                    # (P, 35)

    pocket_b1 = {
        "feat":  feat.unsqueeze(0).to(device),
        "xyz":   pd["pos"].unsqueeze(0).to(device),
        "pharm": pharm_7.unsqueeze(0).to(device),
        "mask":  torch.ones(1, P, dtype=torch.bool, device=device),
    }
    return pocket_b1, ref_centroid


# ─────────────────────────────────────────────────────────────────────────────
# N_l 决策
# ─────────────────────────────────────────────────────────────────────────────


def load_natoms_prior(path: str):
    """读 build_natoms_prior.py 产出的 p(N_L | N_P)。"""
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
        # p(N_L | N_P)：**每个分子独立采样**，所以同一口袋里尺寸会有分布，
        # 这既断掉了对参考配体的依赖，也恢复了被 gt 砍掉的尺寸多样性。
        if prior is None or n_pocket is None:
            raise ValueError("n_atoms_mode=pocket 需要 --n_atoms_prior 且能拿到口袋原子数")
        # N_P 落在训练范围外就夹到边界（外推没有依据，夹住比乱猜安全）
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


# ─────────────────────────────────────────────────────────────────────────────
# 重建 → 校验 → 写文件
# ─────────────────────────────────────────────────────────────────────────────


def _shift_mol_to_real_space(mol: Chem.Mol, shift: torch.Tensor) -> None:
    """采样输出在 mean-centered 空间，写盘前加回 ligand 质心，方便 Vina/PyMOL 对齐。"""
    conf = mol.GetConformer()
    s = shift.tolist()
    for i in range(mol.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, (p.x + s[0], p.y + s[1], p.z + s[2]))


def _strict_sanitize_ok(mol: Chem.Mol) -> bool:
    """严格 SanitizeMol 是否通过（包括 valency check） — 论文可比口径。"""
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
    """assemble + 宽松 sanitize 验证（valency overflow 用 partial 路径救回）。

    宽松 sanitize：先 try strict SanitizeMol；失败则 sanitizeOps =
    SANITIZE_ALL ^ SANITIZE_PROPERTIES（跳 valency check）。这样 bond 预测
    把 C 顶到 5、O 顶到 3 也能继续算 QED/LogP/Tanimoto；论文 validity
    在 main 里另外用 _strict_sanitize_ok 二次扫描，作为可比 baseline 口径。

    Returns
    -------
    mols       : sanitize 后的 Mol（带 3D conformer）；assemble 失败为 None
    assembled  : assemble_mol 返回非 None
    sanitized  : 至少 partial 通过 — 此后可放心算化学性质
    """
    mols: List[Optional[Chem.Mol]] = []
    assembled: List[bool] = []
    sanitized: List[bool] = []
    PARTIAL_OPS = Chem.SANITIZE_ALL ^ Chem.SANITIZE_PROPERTIES
    for s in samples:
        if mode == "rdkit":
            # 丢掉模型预测的 bond，从 xyz + atom_type 用 rdDetermineBonds 重建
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
    """最小环集(SSSR)里的最大环原子数；无环/失败返回 0。必须用 SSSR：FastFindRings/
    AtomRings 会把稠环外周大环也算进来（naphthalene 误报 10），SSSR 才给最小环（=6）。"""
    try:
        m = Chem.Mol(mol)
        Chem.GetSSSR(m)
        return max((len(r) for r in m.GetRingInfo().AtomRings()), default=0)
    except Exception:
        return 0


def _canon_smiles(mol):
    """严格 SanitizeMol 后的 canonical SMILES；**失败返回 None**（= 坏分子，调用方须当拒绝处理）。
    口径与下游 score_druglikeness / gate_ab_align 的 SDMolSupplier(sanitize=True) 一致。"""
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
    """返回 (最少环数, 最少芳香环数, 最多警报数)。tier 越大越宽松。

    tier 0 = 命令行原样。每升一档放宽一项，顺序是刻意的：
      1 档：去掉**芳香环**要求 —— 它最容易和口袋的天然化学冲突。实测基准里
            天然配体无芳香环的 30 个口袋，其结合位点芳香残基密度反而高一倍
            （4Å 内 31.5% vs 16.7%），那是碳水化合物识别的 CH/π 平台。
      2 档：警报上限 +2
      3 档：不再限制警报

    ⚠ **环数底线在所有档位保持不变**（由 --require_rings 决定，不随档位变化）。
      2026-08-26 曾在 3 档里写 `min_rings = max(min_rings, 1)`，被冒烟测试的
      单调性断言抓出来：那会让"无环无警报"的分子能过 2 档却过不了 3 档 ——
      **降档反而拒掉已接受的分子**，退避机制就失去意义了。
      放宽阶梯必须严格单调；结构底线属于基础配置，不属于阶梯。
    """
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
    """跳过那些"升了档但判据没变"的空档（例如本来就没要求芳香环时的 1 档）。"""
    cur = gate_criteria(args, tier)
    t = tier
    while t < max_tier:
        t += 1
        if gate_criteria(args, t) != cur:
            return t
    return tier


def _gate_rule_str(args, tier: int) -> str:
    """档位判据的人类可读串，写进 results_summary.csv 的 gate_rule 列。
    正常行和空口袋行共用这一个函数 —— 两处各写一份格式化代码迟早会漂移。"""
    r, a, k = gate_criteria(args, tier)
    return "ring>=%d,arom>=%d,alerts<=%s" % (r, a, "inf" if k >= _TIER_INF else k)


def passes_druglike_gate(mol, args, tier: int = 0) -> bool:
    """采样器内药性门：要求 >=require_aromatic 个芳香环 且 QED 结构警报 <=max_alerts。
    针对 chemflow 非芳香/带警报的类药短板（探针汇总 §5）；只看拓扑、独立于 binding。

    ⚠ **fail-CLOSE**（2026-08-02 修）：严格 SanitizeMol，算不出来的分子一律**拒绝**。
    旧版这里两处 `except: return True` 是 fail-open —— 超价等坏分子过不了 QED.properties()
    却被放行，而好分子只有 ~7.4% 能过门 → 坏分子被门**富集**：实测门后严格 sanitize
    通过率仅 76.5%（门前 99.3%），4510 个分子里 1383 个是垃圾且占着 target_valid 名额。
    见 `门前vs门后_类药门对比_20260802.md` §2.4。"""
    if mol is None:
        return False
    try:
        from rdkit.Chem import QED
        m = Chem.Mol(mol)
        Chem.SanitizeMol(m)          # 严格，与评测口径一致
        m = Chem.RemoveHs(m)
        min_rings, min_arom, max_alert = gate_criteria(args, tier)
        ri = m.GetRingInfo()
        # A 部分：至少一个环（任意类型）。放在最前面 —— 最便宜，且能挡掉
        # "无环松散链状垃圾"这个 AROM 短板真正想治的病。
        if min_rings and ri.NumRings() < min_rings:
            return False
        if min_arom:            # 只在真要求时才算芳香环，省一次遍历
            narom = sum(1 for r in ri.AtomRings()
                        if all(m.GetAtomWithIdx(a).GetIsAromatic() for a in r))
            if narom < min_arom:
                return False
        if max_alert < _TIER_INF and int(QED.properties(m).ALERTS) > max_alert:
            return False
    except Exception:
        return False                 # ← fail-close，不再放行坏分子
    return True


def passes_quality_gate(mol, args) -> bool:
    """采样器内几何拒绝采样的门：geom_strain_score >= strain_min 才通过。

    复用 RLutils.reward_functions.geom_strain_score（TD-9 口径）。门只看几何，
    独立于 Vina/Tanimoto，过门集上报 binding 不构成循环作弊（§5.1）。
    导入失败则降级为放行（不阻断评测）。"""
    if mol is None:
        return False
    try:
        from RLutils.reward_functions import geom_strain_score
    except Exception:
        return True  # 降级放行：拿不到打分器时不卡评测
    # 必须在重原子骨架上打分：geom_strain 的短键阈值 1.15Å 会把正常 C-H(~1.09Å)
    # 误判成超短键，若 mol 带显式 H（重建补 H，§3.8）则干净分子也被误杀。
    try:
        mol = Chem.RemoveHs(mol)
    except Exception:
        pass
    if geom_strain_score(mol, short_bond_A=args.short_bond_A, clash_A=args.clash_A) < args.strain_min:
        return False
    # 拓扑门：最大环(SSSR)过大 = 巨环垃圾（非药物，§1.28 正值-Vina 尾巴真凶之一），独立于 binding
    mr = getattr(args, "max_ring_max", 0)
    if mr and _max_ring_size(mol) > mr:
        return False
    return True


def save_molecules(
    valid_mols: List[Chem.Mol],
    pocket_out: Path,
    logger: logging.Logger,
) -> List[Tuple[str, str]]:
    """每个分子写 sdf + pdb，并合并写一个 generated_mols.sdf。"""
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


# ─────────────────────────────────────────────────────────────────────────────
# RDKit 评估（纯 Python，不依赖外部对接软件）
# ─────────────────────────────────────────────────────────────────────────────


def _try_import_sa_scorer():
    """sascorer 在某些 RDKit 版本下因 rdkit.six 缺失会失败，做防御性导入。"""
    try:
        # 项目根目录里的 sascorer
        sys.path.insert(
            0,
            str(Path(__file__).resolve().parents[2] / "results" / "Docking" / "evaluateUtils"),
        )
        from sascorer import calculateScore  # noqa: WPS433
        return calculateScore
    except Exception as e:
        print(f"[bench] sascorer 不可用，SA score 将留空: {e}")
        return None


_SA_FN = _try_import_sa_scorer()


def rdkit_mol_props(mol: Chem.Mol) -> Dict[str, Optional[float]]:
    """单分子化学性质。任一项失败回退 None。"""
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


# ─────────────────────────────────────────────────────────────────────────────
# 小工具
# ─────────────────────────────────────────────────────────────────────────────


def safe_mean(values):
    vals = [v for v in values if v is not None]
    return float(np.mean(vals)) if vals else None


def safe_fmt(v, spec=".3f", na="N/A"):
    """None 或非数值时返回 na，否则按 spec 格式化。所有 logger.info 里 .Xf 都该走这个。"""
    try:
        return format(v, spec)
    except Exception:
        return na


def fmt(v, d=4):
    return round(v, d) if isinstance(v, (int, float)) else ""


# ─────────────────────────────────────────────────────────────────────────────
# Vina docking（--vina_exe 开启时生效）
# ─────────────────────────────────────────────────────────────────────────────


def _prep_receptor_pdbqt(pdb_path: str, out_pdbqt: str,
                         obabel_exe: str = "obabel") -> Optional[str]:
    """全蛋白 PDB → 刚性 receptor PDBQT (obabel -xr)。已存在直接复用。"""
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
    """重原子约束 MMFF 极小化 (修局部应变保 pose); 失败返回原 mol。"""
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
    """对已在真实空间的 mol 跑 Vina --score_only, 返回 affinity (kcal/mol) 或 None。

    流程: (可选)约束 MMFF 弛豫 → 写 SDF → obabel 转 PDBQT → vina --score_only。
    mol 坐标已由 _shift_mol_to_real_space 搬回真实空间, 与 receptor 对齐。
    """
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
    """Vina Dock（完整对接搜索，与 .156 evaluate_molecules.run_vina_batch 同命令）：
    在 box 内搜最优姿态，返回 mode-1 affinity。**不做 mmff_relax**（对接自带搜索）。"""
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
    """对一个 pocket 的所有 valid mol 跑 Vina --score_only, 返回逐分子 affinity 列表。"""
    # 1. receptor PDBQT（缓存到 pocket 输出目录）
    rec_pdbqt = str(pocket_out / "receptor.pdbqt")
    rec_pdbqt = _prep_receptor_pdbqt(str(pdb_path), rec_pdbqt, obabel_exe=args.obabel_exe)
    if rec_pdbqt is None:
        logger.warning("  [Vina] receptor PDBQT 转换失败, 跳过本 pocket docking")
        return [None] * len(valid_mols)

    # 2. docking box 中心 = reference ligand 质心（真实空间）
    center = ref_centroid.numpy()

    # 3. 逐分子打分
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


# ─────────────────────────────────────────────────────────────────────────────
# 主流程
# ─────────────────────────────────────────────────────────────────────────────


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

    # 提前解析 shard 给 log 文件名用（详细切片在 pair 处理时）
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
        # 先验拟合时的 cap 必须和本次推理一致，否则大口袋会查错行
        if _natoms_prior["pocket_max"] and _natoms_prior["pocket_max"] != args.pocket_max_atoms:
            raise SystemExit(
                f"先验拟合用的 pocket cap={_natoms_prior['pocket_max']}，"
                f"本次推理是 {args.pocket_max_atoms} —— 口径不一致，N_P 查表会错。"
                f"请用同样的 --pocket_max_atoms 重跑，或重建先验。")
    logger.info(f"vina_exe       : {args.vina_exe or '(关闭)'}")

    # ── 模型 ──────────────────────────────────────────────────────────────
    logger.info("加载模型 + ckpt ...")
    model, train_args = load_ckpt(args, device)
    n_params = sum(p.numel() for p in model.parameters())
    logger.info(f"模型参数量: {n_params:,}  (训练时 args 摘要: "
                f"atype_mode={train_args.get('atype_mode', '?')}, "
                f"d_model={train_args.get('d_model', '?')}, "
                f"n_layers={train_args.get('n_layers', '?')})")

    fm = AtomSpaceFlowMatching(
        sigma_min=args.sigma_min,
        use_per_sample_ot=False,   # 采样阶段不需要 OT 匹配（只 loss 用）
        atype_mode=args.atype_mode,  # ckpt 是 absorbing，显式传；不传 use_soft_atype 防 back-compat 覆盖
    )

    # ── benchmark 文件配对 ────────────────────────────────────────────────
    pairs = collect_benchmark_pairs(
        benchmark_root, args.pocket_subdir, args.ligand_subdir,
        args.pocket_suffix, args.ligand_suffix, logger,
    )
    if not pairs:
        logger.error("benchmark 目录下未找到任何 (pdb, sdf) 对，请检查路径 / suffix")
        sys.exit(1)

    # ── shard 切片（多 GPU 分工，每 shard 处理 pairs[i-1::N]） ───────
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

    _traj_emitted = False          # --save_traj 只导一条轨迹，导完置位
    _traj_rdkit_done = False       # t=1 重建版同样只导一次
    for p_idx, (pocket_id, pdb_path, sdf_path) in enumerate(tqdm(pairs, desc="Benchmark")):
        logger.info("─" * 60)
        logger.info(f"[{p_idx+1}/{len(pairs)}] {pocket_id}")
        pocket_out = out_dir / pocket_id
        pocket_out.mkdir(exist_ok=True)

        # ── 1. 读 reference ligand + 构 pocket batch ──────────────────────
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
        # ⚠ 2026-08-26 补的告警：decide_n_atoms 末尾会把 N_l 夹到
        #   [--n_atoms_min, --n_atoms_max]，**这一步在 gt 之后执行**。
        #   所以参考配体超出这个区间时，"gt 模式"拿到的并不是真实原子数，
        #   而且以前是**完全静默**的。实测 benchmark 93 个口袋里有 4 个越界
        #   （FKB1A 真实 57→48；3 个 <8 被抬到 8），占 4.3%。
        #   修法不是改默认值（会让历史命令不可复现），而是显式传更宽的边界：
        #       --n_atoms_min 6 --n_atoms_max 60
        #   键张量是 N×N，60² vs 48² 只有 1.56 倍，A100 上可忽略。
        if (args.n_atoms_mode == "gt" and gt_n_atoms is not None
                and not (args.n_atoms_min <= gt_n_atoms <= args.n_atoms_max)):
            logger.warning(
                f"  ⚠ gt 原子数 {gt_n_atoms} 超出 [{args.n_atoms_min},{args.n_atoms_max}]，"
                f"实际会按 {max(args.n_atoms_min, min(args.n_atoms_max, gt_n_atoms))} 生成 "
                f"—— 本 pocket 的 gt 并未真正生效。建议 --n_atoms_min 6 --n_atoms_max 60")

        # ── 2. 续跑：读已有结果 ───────────────────────────────────────────
        valid_mols: List[Chem.Mol] = []
        total_attempts = 0
        total_assembled = 0
        total_sanitized = 0
        total_gate_eval = 0   # 进入几何门评判的分子数（已过 sanitize）
        total_gate_pass = 0   # 通过几何门的分子数
        total_sanitized_strict = 0
        if args.resume:
            existing = pocket_out / "generated_mols.sdf"
            if existing.exists():
                suppl = Chem.SDMolSupplier(str(existing), removeHs=False)
                valid_mols = [m for m in suppl if m is not None]
                logger.info(f"  [续跑] 已有 {len(valid_mols)} 个分子")

        # 采样内去重状态：跨轮维护已见 canonical SMILES；resume 的旧分子先过一遍
        _seen_smi = set()
        _stall_rounds = 0
        # C 部分：药性门当前档位（0=最严）。连续无产出时先降档再放弃，见下方早停处。
        _gate_tier = 0
        # 药性门接受率统计（旧版只统计 quality_gate，druglike_gate 的接受率一直是从
        # 探针 §5.3 推的 7.4%，从未实测）
        total_dg_eval = 0
        total_dg_pass = 0
        total_dup_skipped = 0
        if getattr(args, "dedup_sampling", False) and valid_mols:
            _kept = []
            for _m in valid_mols:
                _s = _canon_smiles(_m)
                if _s is None or _s in _seen_smi:      # None = 严格 sanitize 失败，一并清掉
                    continue
                _seen_smi.add(_s)
                _kept.append(_m)
            if len(_kept) != len(valid_mols):
                logger.info(f"  [续跑·去重] {len(valid_mols)} → {len(_kept)} 个唯一有效分子")
            valid_mols = _kept

        # ── 3. 循环采样到 target_valid ───────────────────────────────────
        if len(valid_mols) >= args.target_valid:
            valid_mols = valid_mols[: args.target_valid]
            logger.info(f"  达到 {args.target_valid}，跳过采样")
        else:
            for round_idx in range(1, args.max_rounds + 1):
                if len(valid_mols) >= args.target_valid:
                    break
                needed = args.target_valid - len(valid_mols)
                n_this_round = min(args.n_per_pocket, max(needed, 4))
                # 决定本轮每个分子的 N_l
                Nl_list = [
                    decide_n_atoms(args.n_atoms_mode, args, gt_n_atoms, rng,
                                   n_pocket=pocket_b1["xyz"].shape[1],
                                   prior=_natoms_prior)
                    for _ in range(n_this_round)
                ]
                logger.info(f"  [round {round_idx}] 采 {n_this_round} 个分子；"
                            f"Nl 列表 (前 10): {Nl_list[:10]}")

                # mini-batch 拆 batch_within_pocket（OOM 自动降到 1）
                round_samples: List[Dict[str, torch.Tensor]] = []
                for b0 in range(0, n_this_round, args.batch_within_pocket):
                    sub = Nl_list[b0: b0 + args.batch_within_pocket]
                    # 轨迹只导一次：第一个 pocket 的第一轮第一个 mini-batch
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

                # t=1 的**重建版**：sample_for_pocket 导出的 traj_t100.sdf 用的是
                # 模型预测 bond，而主表分子都经过 --reconstruct_mode 重建。
                # 坐标不变、只重推键 → 视角一致，画图时可直接替换 traj_t100。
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
                # 论文可比 validity = 严格 SanitizeMol 通过率（baseline 口径）
                total_sanitized_strict += sum(
                    1 for m, ok in zip(mols_raw, sanitized)
                    if ok and m is not None and _strict_sanitize_ok(m)
                )

                # 收 valid = assembled 且 sanitize 通过的（与 TargetDiff 版口径一致）；
                # quality_gate 开启时再过一道几何门，过不了的丢弃（重采补足）。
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
                # 早停：连续 N 轮 0 个新唯一分子 = mode collapse，继续采也只是重复
                if getattr(args, "early_stop_rounds", 0) > 0:
                    _stall_rounds = 0 if new_valid else _stall_rounds + 1
                    if _stall_rounds >= args.early_stop_rounds:
                        # C 部分：**先放宽再放弃**。旧版直接 break，导致 24 个口袋
                        # 整块归零 —— 而它们恰好是天然配体无芳香环的那批（糖/肽
                        # 结合位点），门与口袋的真实化学冲突，不是模型采不出来。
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

                # 每轮立即落盘，防止崩了丢进度
                if valid_mols and not args.dry_run:
                    save_molecules(valid_mols[: args.target_valid], pocket_out, logger)

            valid_mols = valid_mols[: args.target_valid]

        if not valid_mols:
            # ⚠ 2026-08-26 补：这一行原本只写 4 个字段，**门的统计和档位全丢**。
            #   后果是空口袋的 dg_eval / gate_tier 一律空白 —— 而空口袋恰恰是
            #   最需要知道"降到第几档还是没产出"的那批：没有档位就无法区分
            #   "门仍然太严" 和 "模型在这个口袋根本画不出东西"。
            #   （2026-08-22 排查 24 个 EMPTY_AFTER 时就是被这个空白卡住的。）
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

        # ── 4. 写 SDF / PDB（最终版） ────────────────────────────────────
        saved_paths = (
            save_molecules(valid_mols, pocket_out, logger)
            if not args.dry_run else [("", "") for _ in valid_mols]
        )

        # ── 5. validity / stability 比率（两级口径） ─────────────────────
        # validity         = 严格 sanitize 通过率（论文报这个，可比 TargetDiff/FLOWR）
        # validity_partial = 宽松（跳 valency）通过率（"可算化学性质"的比例）
        validity_rate = (
            total_sanitized_strict / total_attempts if total_attempts else 0.0
        )
        validity_partial_rate = (
            total_sanitized / total_attempts if total_attempts else 0.0
        )
        assembled_rate = total_assembled / total_attempts if total_attempts else 1.0

        # ── 6. RDKit 化学性质 ────────────────────────────────────────────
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

        # ── 7. Tanimoto ───────────────────────────────────────────────────
        tan_scores = eval_tanimoto(valid_mols, ref_mol, logger)
        mean_tan = safe_mean(tan_scores)
        hit_rate = sum(
            1 for s in tan_scores if s is not None and s >= args.tanimoto_threshold
        ) / max(len(tan_scores), 1)
        logger.info(f"  Tanimoto avg={safe_fmt(mean_tan,'.3f')}  "
                    f"hit(≥{args.tanimoto_threshold})={safe_fmt(hit_rate,'.2%')}")

        # ── 7b. Vina docking（--vina_exe 开启时） ────────────────────────
        vina_scores: List[Optional[float]] = [None] * len(valid_mols)
        mean_vina = None
        if args.vina_exe and not args.dry_run:
            vina_scores = run_vina_for_pocket(
                valid_mols, pdb_path, ref_centroid, pocket_out, args, logger,
            )
            mean_vina = safe_mean(vina_scores)

        # ── 8. CSV 汇总行 ────────────────────────────────────────────────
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
            # 药性门实测接受率（此前只有 §5.3 推的 7.4%，无逐口袋实测值）
            "druglike_gate":     "on" if args.druglike_gate else "off",
            "dg_pass_rate":      (fmt(total_dg_pass / total_dg_eval)
                                  if (args.druglike_gate and total_dg_eval) else ""),
            "dg_eval":           total_dg_eval if args.druglike_gate else "",
            # C 部分：这个 pocket 最终用的是第几档、判据是什么。
            # 汇总时统计"多少口袋停在第 0 档"，是覆盖率代价的直接报告口径。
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

        # ── 9. 逐分子 detail.json ────────────────────────────────────────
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

    # ── 写汇总 CSV ────────────────────────────────────────────────────────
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

    # ── 全局统计 ──────────────────────────────────────────────────────────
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