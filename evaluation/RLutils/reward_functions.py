"""
reward_functions.py
====================
3D-aware reward functions for RL fine-tuning of ChemPriorVelocityField.

设计原则:
  - 输入是 RDKit Mol (PaiNN-VAE 解码后的 3D 结构), 不是 SMILES
  - 各 reward 项独立, 归一化到 [0, 1]
  - 综合 reward = 加权求和 + 类药性硬阈值兜底, 防止 reward hacking

核心 reward 项:
  1. qed_score           - 类药性 (QED, [0,1])
  2. sa_score            - 合成可及性 (归一化, [0,1])
  3. validity_score      - RDKit 合法性 (0/1)
  4. geometry_score      - 简版 PoseBusters: 无 clash, 无散落原子 (0/1)
  5. physics_interaction - 复用 chem_prior_M, 在 ligand-pocket 3D 上算物理直觉分
  6. vina_reward         - 可选 AutoDock Vina (慢, 评估用)

接口入口: RewardComposer(...)(mol, pocket_*) -> dict
"""

import math
import os
import re
import subprocess
import tempfile
from typing import Optional, Dict

import numpy as np
import torch

try:
    from rdkit import Chem
    from rdkit.Chem import QED, AllChem, Descriptors
    RDKIT_AVAILABLE = True
except ImportError:
    RDKIT_AVAILABLE = False
    Chem = None

# RL 内循环会生成大量非法中间体 (超价 N/C、断键碎片), RDKit 会往 stderr 刷
# "Explicit valence..." / "RingInfo not initialized" 等噪声。这些分子本就由 gate
# 淘汰, 日志无价值, 全局关掉 rdApp 日志。同时建一个非弃用的 Morgan 指纹生成器。
_MORGAN_GEN = None
if RDKIT_AVAILABLE:
    try:
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception:
        pass
    try:
        from rdkit.Chem import rdFingerprintGenerator
        _MORGAN_GEN = rdFingerprintGenerator.GetMorganGenerator(radius=2, fpSize=2048)
    except Exception:
        _MORGAN_GEN = None


def _ensure_ring_info(mol):
    """Morgan 指纹 / QED 需要 RingInfo; 重建取最大连通片段 (GetMolFrags) 后的 mol
    可能没初始化 → 触发 'RingInfo not initialized' 预条件违规。先补算。"""
    try:
        mol.UpdatePropertyCache(strict=False)
        Chem.FastFindRings(mol)
    except Exception:
        pass

# 复用 pharmacophore 常量和先验矩阵
try:
    from optdiffusion.pharm_features import (
        compute_pocket_pharm, init_chem_prior_matrix, N_PHARM,
        PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM,
    )
except ImportError:
    # 允许独立测试时不依赖整个工程
    N_PHARM = 6
    PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM = range(6)
    init_chem_prior_matrix = None


# ─────────────────────────────────────────────────────────────────────────
# 1. 类药性 (QED)
# ─────────────────────────────────────────────────────────────────────────

def qed_score(mol) -> float:
    """QED, 越高越像药. 已经在 [0, 1]."""
    if mol is None:
        return 0.0
    try:
        _ensure_ring_info(mol)        # QED 需要 ring/芳香信息, 防碎片 mol 的 RingInfo 违规
        return float(QED.qed(mol))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 2. 合成可及性 (SA score)
# ─────────────────────────────────────────────────────────────────────────

def sa_score(mol) -> float:
    """
    Synthetic Accessibility score, 原始范围 [1, 10] (低=易合成).
    归一化到 [0, 1] (高=好).
    若 sascorer 不可用, 用分子量近似.
    """
    if mol is None:
        return 0.0
    try:
        from rdkit.Chem import sascorer
        sa = sascorer.calculateScore(mol)
        return float(max(0.0, min(1.0, (10.0 - sa) / 9.0)))
    except Exception:
        # 降级: 用分子量近似
        try:
            mw = Descriptors.MolWt(mol)
            return float(max(0.0, min(1.0, (500.0 - mw) / 500.0)))
        except Exception:
            return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 3. RDKit 合法性
# ─────────────────────────────────────────────────────────────────────────

def validity_score(mol) -> float:
    """RDKit Sanitize 通过返回 1, 否则 0."""
    if mol is None:
        return 0.0
    try:
        Chem.SanitizeMol(mol)
        return 1.0
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 4. 几何健全性 (简版 PoseBusters)
# ─────────────────────────────────────────────────────────────────────────

def geometry_score(mol,
                   min_dist: float = 0.5,
                   max_diameter: float = 30.0) -> float:
    """
    检查 3D 几何是否合理:
      - 任意原子对距离 >= min_dist (无 clash)
      - 全局直径 <= max_diameter (无散落)
    返回 0/1.
    """
    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        if n < 2:
            return 0.0
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z] for i in range(n)])
        d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        if float(d.min()) < min_dist:
            return 0.0
        if float(d[np.isfinite(d)].max()) > max_diameter:
            return 0.0
        return 1.0
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 5. 物理直觉的口袋-配体兼容性 (复用 chem prior matrix)
# ─────────────────────────────────────────────────────────────────────────

def get_ligand_pharm(mol) -> Optional[torch.Tensor]:
    """
    每个配体原子的 6 类 pharm 多标签 [N, 6].
    与 pharm_features.compute_pocket_pharm 用同一套类别定义.
    """
    if mol is None:
        return None
    try:
        n = mol.GetNumAtoms()
        pharm = torch.zeros(n, N_PHARM)
        for i, atom in enumerate(mol.GetAtoms()):
            sym = atom.GetSymbol()
            fc  = atom.GetFormalCharge()
            ar  = atom.GetIsAromatic()
            hs  = atom.GetTotalNumHs()
            if sym == 'O':
                pharm[i, PHARM_HBA] = 1.0
                if hs > 0:
                    pharm[i, PHARM_HBD] = 1.0
                if fc < 0:
                    pharm[i, PHARM_NEG] = 1.0
            elif sym == 'N':
                if fc > 0:
                    pharm[i, PHARM_POS] = 1.0
                if hs > 0:
                    pharm[i, PHARM_HBD] = 1.0
                else:
                    pharm[i, PHARM_HBA] = 1.0
                if ar:
                    pharm[i, PHARM_AROM] = 1.0
            elif sym == 'C':
                pharm[i, PHARM_HPB] = 1.0
                if ar:
                    pharm[i, PHARM_AROM] = 1.0
                    pharm[i, PHARM_HPB] = 0.5
            elif sym == 'S':
                pharm[i, PHARM_HBA] = 0.5
                if hs > 0:
                    pharm[i, PHARM_HBD] = 0.5
            elif sym in ('F', 'Cl', 'Br', 'I'):
                pharm[i, PHARM_HBA] = 0.3
        return pharm
    except Exception:
        return None


def physics_interaction_score(mol,
                              pocket_pos: torch.Tensor,
                              pocket_pharm: torch.Tensor,
                              chem_prior_M: Optional[torch.Tensor] = None,
                              cutoff: float = 5.0,
                              mu: float = 3.5,
                              sigma: float = 1.0,
                              norm_const: float = 15.0) -> float:
    """
    Σ_{i,j: d_ij<cutoff} M[lig_pharm_i, pkt_pharm_j] * gauss(d_ij; mu, sigma)
    与训练时的 attention bias 同源.
    归一化到 [0, 1] (clip).
    """
    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    if pocket_pos is None or pocket_pharm is None:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        lig_pos = torch.tensor([[conf.GetAtomPosition(i).x,
                                 conf.GetAtomPosition(i).y,
                                 conf.GetAtomPosition(i).z] for i in range(n)],
                               dtype=torch.float32)
        lig_pharm = get_ligand_pharm(mol)
        if lig_pharm is None or lig_pharm.shape[0] == 0:
            return 0.0

        # 距离矩阵 [N_lig, N_pkt]
        d = (lig_pos.unsqueeze(1) - pocket_pos.unsqueeze(0)).norm(dim=-1)
        gauss = torch.exp(-((d - mu) ** 2) / (2.0 * sigma ** 2))
        gauss = gauss * (d < cutoff).float()

        if chem_prior_M is None:
            assert init_chem_prior_matrix is not None
            chem_prior_M = init_chem_prior_matrix()

        chem = torch.einsum('np,pq,mq->nm', lig_pharm, chem_prior_M, pocket_pharm)
        score = float((chem * gauss).sum().item())
        return float(max(0.0, min(1.0, score / norm_const)))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 5b. 几何应变 (TD-9: 短键 + clash 尾巴, 比 geometry_score 更细)
# ─────────────────────────────────────────────────────────────────────────

def geom_strain_score(mol,
                      short_bond_A: float = 1.15,
                      clash_A: float = 0.9) -> float:
    """
    TD-9 专用几何健康分: 把"13% 正值-Vina 尾巴"的局部应变量化到 [0,1] (1=干净)。

    与 §1.15 / §1.16 的诊断口径对齐:
      - 超短键 (相邻原子 < short_bond_A=1.15Å)   → 物理上不可能, 强惩罚
      - 非键 clash (任意原子对 < clash_A=0.9Å)    → vdW 严重重叠
    评分 = 1 - (0.7·短键原子占比 + 0.3·clash原子占比), clip 到 [0,1]。

    设计动机: geometry_score 的 min_dist=0.5Å 门槛太松, 抓不到 1.0~1.15Å 这段
    "能过 sanitize 但应变巨大"的坏几何 (正是 TD-9 尾巴的成因)。本函数用 1.15Å
    的物理键长下限做闸, 让 RWR 的 reward 能把这条尾巴压下去。
    """
    if mol is None or mol.GetNumConformers() == 0:
        return 0.0
    try:
        conf = mol.GetConformer()
        n = mol.GetNumAtoms()
        if n < 2:
            return 0.0
        coords = np.array([[conf.GetAtomPosition(i).x,
                            conf.GetAtomPosition(i).y,
                            conf.GetAtomPosition(i).z] for i in range(n)])
        d = np.linalg.norm(coords[:, None] - coords[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        nn = d.min(axis=1)                                  # 每原子最近邻距离
        frac_short = float((nn < short_bond_A).mean())      # 超短键原子占比
        frac_clash = float((d < clash_A).any(axis=1).mean())  # clash 原子占比
        penalty = 0.7 * frac_short + 0.3 * frac_clash
        return float(max(0.0, min(1.0, 1.0 - penalty)))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 5c. Tanimoto 相似度 (vs 参考配体, 化学先验的卖点指标)
# ─────────────────────────────────────────────────────────────────────────

def tanimoto_reward(mol, ref_mol, radius: int = 2, n_bits: int = 2048) -> float:
    """
    生成分子与参考配体的 Morgan(ECFP) Tanimoto 相似度 ∈ [0,1]。

    §1.19 证明化学先验耦合专一地抬 Tanimoto (0.231 反超 baseline ~0.15);
    把它放进 reward 就是给"放大化学先验"一个训练里缺失的直接动机
    (C1 调参证伪: 重建 loss 不含这个信号, 模型没动机多用化学先验, §1.18/C1)。
    """
    if mol is None or ref_mol is None:
        return 0.0
    try:
        from rdkit import DataStructs

        def _fp(m):
            _ensure_ring_info(m)                 # 防 RingInfo not initialized
            if _MORGAN_GEN is not None:
                return _MORGAN_GEN.GetFingerprint(m)   # 新 API, 无 deprecation
            from rdkit.Chem import rdMolDescriptors  # 老 rdkit 兜底
            return rdMolDescriptors.GetMorganFingerprintAsBitVect(m, radius, nBits=n_bits)

        return float(DataStructs.TanimotoSimilarity(_fp(mol), _fp(ref_mol)))
    except Exception:
        return 0.0


# ─────────────────────────────────────────────────────────────────────────
# 6. AutoDock Vina docking (可选, 评估用)
# ─────────────────────────────────────────────────────────────────────────

def vina_reward(mol,
                pocket_pdbqt: str,
                vina_exe: str = 'vina',
                center=(0.0, 0.0, 0.0),
                box_size=(20.0, 20.0, 20.0),
                timeout: int = 60) -> float:
    """
    用 AutoDock Vina --score_only 算 affinity, 返回归一化 reward ∈ [0,1].
    归一化: sigmoid((-affinity - 6) / 2.5), -8 kcal/mol -> ~0.80.
    需要原始 kcal/mol (用于追踪 −6→−8 目标) 时调 vina_affinity_raw().
    """
    aff = vina_affinity_raw(mol, pocket_pdbqt, vina_exe, center, box_size, timeout)
    if aff is None:
        return 0.0
    return float(1.0 / (1.0 + math.exp(-(-aff - 6.0) / 2.5)))


def vina_affinity_raw(mol,
                      pocket_pdbqt: str,
                      vina_exe: str = 'vina',
                      center=(0.0, 0.0, 0.0),
                      box_size=(20.0, 20.0, 20.0),
                      timeout: int = 60) -> Optional[float]:
    """
    Vina --score_only 的原始 affinity (kcal/mol, 越负越好); 失败返回 None.
    要求: vina/qvina2 在 PATH, meeko 装好 (mol → pdbqt).
    注意: ligand 与 receptor 必须在同一坐标系 (本工程 pocket 已减 ligand 质心 →
    生成配体也在 mean-centered 空间; receptor pdbqt 需用同样减质心后的坐标生成,
    否则 center 要设成 ref_centroid)。
    """
    if mol is None:
        return None
    try:
        from meeko import MoleculePreparation
    except ImportError:
        return None
    try:
        with tempfile.TemporaryDirectory() as tdir:
            prep = MoleculePreparation()
            prep.prepare(mol)
            lig_pdbqt = os.path.join(tdir, 'lig.pdbqt')
            prep.write_pdbqt_file(lig_pdbqt)
            cmd = [vina_exe,
                   '--receptor', pocket_pdbqt,
                   '--ligand',   lig_pdbqt,
                   '--score_only',
                   '--center_x', str(center[0]),
                   '--center_y', str(center[1]),
                   '--center_z', str(center[2]),
                   '--size_x',   str(box_size[0]),
                   '--size_y',   str(box_size[1]),
                   '--size_z',   str(box_size[2]),
                   '--cpu',      '1']
            res = subprocess.run(cmd, capture_output=True, text=True,
                                 timeout=timeout)
            for line in res.stdout.splitlines():
                if 'Affinity' in line:
                    return float(line.split(':')[1].split('(')[0].strip())
        return None
    except Exception:
        return None


# ─────────────────────────────────────────────────────────────────────────
# 7. 综合 reward (带类药性硬阈值兜底)
# ─────────────────────────────────────────────────────────────────────────


# ─────────────────────────────────────────────────────────────────────────
# 6b. 全蛋白 Vina (in-loop RL reward 用): receptor 缓存 prep + 质心回真实空间 +
#     约束 MMFF 弛豫 + score_only。配体在 mean-centered 空间, 加回质心对齐全蛋白。
# ─────────────────────────────────────────────────────────────────────────

def prep_receptor_pdbqt(protein_pdb, out_pdbqt, obabel_exe="obabel"):
    """全蛋白 PDB → 刚性 receptor pdbqt (obabel -xr)。缓存感知: 已存在直接复用。"""
    if os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0:
        return out_pdbqt
    try:
        d = os.path.dirname(out_pdbqt)
        if d:
            os.makedirs(d, exist_ok=True)
        subprocess.run([obabel_exe, protein_pdb, "-O", out_pdbqt, "-xr"],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=180)
        return out_pdbqt if (os.path.isfile(out_pdbqt) and os.path.getsize(out_pdbqt) > 0) else None
    except Exception:
        return None


def ligand_centroid(sdf_path):
    """原始配体 SDF 的真实空间质心 (LMDB 减去的就是它)。返回 (3,) float32 或 None。"""
    try:
        for m in Chem.SDMolSupplier(sdf_path, sanitize=False):
            if m is None or m.GetNumConformers() == 0:
                continue
            c = m.GetConformer()
            p = np.array([list(c.GetAtomPosition(i)) for i in range(m.GetNumAtoms())])
            return p.mean(0).astype("float32")
    except Exception:
        pass
    return None


def mmff_relax_constrained(mol, max_displ=0.4):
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


# ─────────────────────────────────────────────────────────────────────────
# 5d. 构象 strain energy (POSECHECK 口径, TD-9 的物理度量, RL reward 能量项)
# ─────────────────────────────────────────────────────────────────────────

def strain_energy(mol, max_iters: int = 200) -> Optional[float]:
    """POSECHECK 口径的构象 strain energy (kcal/mol, >=0, 越小越好)。

    strain = E_UFF(生成姿态) − E_UFF(无约束弛豫后), 只算配体 (无口袋), 用 UFF。
    参考: Harris et al., "Benchmarking Generated Poses" (POSECHECK), strain-energy 定义:
      "the difference between the internal energy of a relaxed pose and the generated
       pose (without pocket). Both relaxation and energy evaluation use UFF in RDKit."

    方法学红线 (与 §1.28 narrative A 对照): 弛豫仅作参照算 E_relaxed, 报告/惩罚的是
    as-generated 姿态的应变, 不改对外坐标; SE 只会让数字更难看, 无法靠弛豫刷分
    (完美模型直接生成弛豫态 → SE≈0)。

    用 UFF 而非 MMFF: ① 忠于文献原版; ② UFF 原子类型覆盖广, RL 中间体 (超价/怪键)
    更不易建不起力场。返回 None = 无法评估 (无构象/UFF 失败), 调用方按 gate 处理。
    """
    if not RDKIT_AVAILABLE or mol is None or mol.GetNumConformers() == 0:
        return None
    try:
        molH = Chem.AddHs(mol, addCoords=True)
        # E_pose: 生成姿态上的 UFF 能量 (不极小化)
        ff_pose = AllChem.UFFGetMoleculeForceField(molH)
        if ff_pose is None:
            return None
        e_pose = float(ff_pose.CalcEnergy())
        # E_relaxed: 同一分子图无约束 UFF 极小化后的能量 (用完即弃, 不保留坐标)
        relaxed = Chem.Mol(molH)
        ff_relax = AllChem.UFFGetMoleculeForceField(relaxed)
        if ff_relax is None:
            return None
        ff_relax.Minimize(maxIts=max_iters)
        e_relaxed = float(ff_relax.CalcEnergy())
        return float(max(0.0, e_pose - e_relaxed))   # clamp 数值噪声的微小负值
    except Exception:
        return None


def strain_energy_reward(mol, tau: float = 100.0, max_iters: int = 200) -> float:
    """把 strain energy 映射到 [0,1] reward (1=无应变, 0=应变巨大)。

    f(SE) = exp(−SE / tau); tau 越大越宽容。**tau 需从 baseline (flow_v2_clean)
    的 SE 分布标定** (待标定, 同 §1.34 quality gate 模式)。无法评估时返回 0.0
    (与 gate 一致, 不奖励算不出能量的怪结构)。
    """
    se = strain_energy(mol, max_iters=max_iters)
    if se is None:
        return 0.0
    return float(math.exp(-se / max(tau, 1e-6)))


def vina_fullrec_raw(mol, receptor_pdbqt, centroid, vina_exe,
                     box_size=25.0, timeout=30, mmff_relax=True, obabel_exe="obabel"):
    """全蛋白 Vina --score_only 原始 affinity (kcal/mol, 越负越好); 失败返回 None。
    (可选)约束 MMFF 弛豫 → 加回质心回真实空间 → obabel 转配体 pdbqt → score_only。"""
    if mol is None or receptor_pdbqt is None or centroid is None:
        return None
    try:
        m = Chem.Mol(mol)
        if mmff_relax:
            m = mmff_relax_constrained(m)
        if m.GetNumConformers() == 0:
            return None
        from rdkit.Geometry import Point3D
        conf = m.GetConformer()
        cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
        for i in range(m.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(float(p.x) + cx, float(p.y) + cy, float(p.z) + cz))
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()
            subprocess.run([obabel_exe, sdf, "-O", pdbqt],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt, "--score_only",
                 "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                 "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size)],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            out = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for pat in (r"Estimated Free Energy of Binding\s*:\s*([-+]?\d+\.\d+)",
                        r"Affinity\s*:\s*([-+]?\d+\.\d+)"):
                mm = re.search(pat, out)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


def vina_fullrec_dock(mol, receptor_pdbqt, centroid, vina_exe,
                      box_size=20.0, exhaustiveness=8, num_modes=1,
                      timeout=90, obabel_exe="obabel", box_center=None):
    """全蛋白 Vina **Dock**(完整对接搜索)原始 affinity (kcal/mol, 越负越好); 失败返回 None。

    与 score_only 版 vina_fullrec_raw 的关键区别 (口径对齐主表/§1.35 evaluate_molecules
    的 Vina Dock):
      - **不加 --score_only**: Vina 在 box 内做完整位姿+扭转搜索, 返回 mode-1 affinity。
      - **不做 mmff_relax**: 对接自带搜索, 生成姿态只作为搜索起点, 无需先弛豫。
      - box 居中于 ligand 真实空间质心 (centroid), box_size 默认 20 对齐 .156。

    ⚠️ 方法学注记: Dock 会**重搜姿态**, 因此这个 reward 对策略生成的**具体构象**是
    半盲的 (分数由分子图 + box 内 Vina 自搜的最优姿态决定, 不直接由生成 pose 决定)。
    好处是 reward 口径与论文主表 (Vina Dock) 完全一致; 代价是 (a) 比 score_only 慢
    一个量级 (完整搜索), (b) 对 SE/几何的梯度信号更弱 (SE 项仍打生成姿态, 二者口径
    有意不同: binding 用 Dock 对齐主表, 几何用 as-generated 直击 TD-9)。

    命令与 patch_vina_dock._vina_dock_mol / .156 run_vina_batch 一致:
      vina --receptor R --ligand L --center_xyz C --size_xyz box
           --out O --num_modes 1 --exhaustiveness 8 --cpu 1
    解析 stdout 结果表的 mode-1 行 (`^\\s+1\\s+<affinity>`)。
    """
    if mol is None or receptor_pdbqt is None or centroid is None:
        return None
    try:
        from rdkit.Geometry import Point3D
        m = Chem.Mol(mol)                    # Dock 不 mmff_relax: 生成姿态仅作搜索起点
        if m.GetNumConformers() == 0:
            return None
        conf = m.GetConformer()
        cx, cy, cz = float(centroid[0]), float(centroid[1]), float(centroid[2])
        # 配体加回真实空间 (LMDB 减过质心), 使其落在 receptor 坐标系内
        for i in range(m.GetNumAtoms()):
            p = conf.GetAtomPosition(i)
            conf.SetAtomPosition(i, Point3D(float(p.x) + cx, float(p.y) + cy, float(p.z) + cz))
        # box 中心: 默认用配体质心; 传了 box_center(口袋几何中心, 对齐主表
        # evaluate_molecules 的 get_box_center)则用它。box_center 已是真实空间坐标。
        if box_center is not None:
            bx, by, bz = float(box_center[0]), float(box_center[1]), float(box_center[2])
        else:
            bx, by, bz = cx, cy, cz
        with tempfile.TemporaryDirectory() as td:
            sdf = os.path.join(td, "lig.sdf")
            pdbqt = os.path.join(td, "lig.pdbqt")
            out = os.path.join(td, "out.pdbqt")
            w = Chem.SDWriter(sdf); w.write(m); w.close()
            # 配体加氢 (-h), 与主表 evaluate_molecules.convert_to_pdbqt 同口径
            subprocess.run([obabel_exe, sdf, "-O", pdbqt, "-h"],
                           stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, timeout=30)
            if not (os.path.isfile(pdbqt) and os.path.getsize(pdbqt) > 0):
                return None
            res = subprocess.run(
                [vina_exe, "--receptor", receptor_pdbqt, "--ligand", pdbqt,
                 "--center_x", f"{bx:.3f}", "--center_y", f"{by:.3f}", "--center_z", f"{bz:.3f}",
                 "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size),
                 "--out", out, "--num_modes", str(num_modes),
                 "--exhaustiveness", str(exhaustiveness), "--cpu", "1"],
                stdout=subprocess.PIPE, stderr=subprocess.PIPE, timeout=timeout)
            txt = res.stdout.decode(errors="replace") + res.stderr.decode(errors="replace")
            for line in txt.splitlines():
                mm = re.match(r"\s+1\s+([-+]?\d+\.\d+)", line)
                if mm:
                    return float(mm.group(1))
        return None
    except Exception:
        return None


class RewardComposer:
    """
    组合多个 reward 项, 防 reward hacking。Phase D RL (RWR) 的标量 reward 入口。

    项 (全部归一化到 [0,1], 越大越好):
      - vina      : Vina --score_only 归一化 (binding, 推 −6→−8 的主信号)
      - tanimoto  : 与参考配体 ECFP 相似度 (放大化学先验, §1.19 卖点)
      - strain    : 几何应变健康分 (TD-9: 短键/clash 尾巴, 修 13% 正值-Vina)
      - physics   : ChemPriorBias 同源的口袋-配体兼容性
      - qed / sa  : 类药性 (保住, 不退化)

    硬阈值兜底 (gate, reward→0, 防 hacking):
      - qed     < qed_min     (默认 0.40)
      - strain  < strain_min  (默认 0.5; TD-9: 应变太大直接淘汰)
      - validity < 0.5
    gate 比软权重更可靠 (用户协作偏好 §5.1: 安全靠结构约束, 不靠权重)。

    权重默认值 (Phase D 起步): binding + 化学先验为主, 类药性兜底:
      w_vina=0.40, w_tanimoto=0.25, w_strain=0.15, w_physics=0.10,
      w_qed=0.05, w_sa=0.05。use_vina=False 时 w_vina 自动归零并重归一化,
      此时 tanimoto/physics/strain 接管 (proxy reward, 暖启动用)。
    """

    def __init__(self,
                 w_vina:       float = 0.40,
                 w_tanimoto:   float = 0.25,
                 w_strain:     float = 0.15,
                 w_physics:    float = 0.10,
                 w_qed:        float = 0.05,
                 w_sa:         float = 0.05,
                 w_geom:       float = 0.0,
                 use_vina:     bool  = False,
                 vina_exe:     str   = 'vina',
                 vina_box:     float = 20.0,
                 vina_timeout: int   = 60,
                 qed_min:      float = 0.40,
                 strain_min:   float = 0.50,
                 strain_required:   bool = True,
                 validity_required: bool = True,
                 # ── v6 新增: 双指标精简 reward (任务2, §1.36 后) ──
                 reward_mode:       str   = 'legacy',   # 'legacy'(7项) | 'vina_strain'(vina+SE)
                 w_strain_energy:   float = 0.40,       # vina_strain 模式下 SE 项权重
                 strain_tau:        float = 100.0):     # SE→reward 的温度 (待标定)
        self.w_vina     = w_vina if use_vina else 0.0
        self.w_tanimoto = w_tanimoto
        self.w_strain   = w_strain
        self.w_physics  = w_physics
        self.w_qed      = w_qed
        self.w_sa       = w_sa
        self.w_geom     = w_geom
        self.use_vina   = use_vina
        self.vina_exe   = vina_exe
        self.vina_box   = vina_box
        self.vina_timeout = vina_timeout
        self.qed_min    = qed_min
        self.strain_min = strain_min
        self.strain_req = strain_required
        self.valid_req  = validity_required
        self.reward_mode     = reward_mode
        self.w_strain_energy = w_strain_energy
        self.strain_tau      = strain_tau

        if reward_mode == 'vina_strain':
            # 只保留 vina(结合) + strain_energy(构象应变) 两个软项;
            # tanimoto/physics/qed/sa 全部移出加权和 (qed 仅作宽松 gate)。
            # use_vina=False 时退化为纯 SE reward (proxy 暖启动)。
            sw = self.w_strain_energy
            total = self.w_vina + sw
            assert total > 0, 'vina_strain 模式: w_vina + w_strain_energy 必须 > 0'
            self.w_vina          = self.w_vina / total
            self.w_strain_energy = sw / total
        elif reward_mode == 'vina_qed':
            # 只保留 vina(结合, Dock) + QED(类药) 两个软项, 去掉 SE。
            # QED 直接压 Vina 的尺寸/亲脂偏置(MW/logP) → 治 size-hacking;
            # 不再优化构象应变(SE), 灾难性几何仍由 geom_strain gate 兜底。
            total = self.w_vina + self.w_qed
            assert total > 0, 'vina_qed 模式: w_vina + w_qed 必须 > 0'
            self.w_vina = self.w_vina / total
            self.w_qed  = self.w_qed / total
        else:
            total = (self.w_vina + self.w_tanimoto + self.w_strain +
                     self.w_physics + self.w_qed + self.w_sa + self.w_geom)
            assert total > 0
            for k in ('w_vina', 'w_tanimoto', 'w_strain', 'w_physics',
                      'w_qed', 'w_sa', 'w_geom'):
                setattr(self, k, getattr(self, k) / total)

    def __call__(self,
                 mol,
                 ref_mol=None,
                 pocket_pos:   Optional[torch.Tensor] = None,
                 pocket_pharm: Optional[torch.Tensor] = None,
                 chem_prior_M: Optional[torch.Tensor] = None,
                 pocket_pdbqt: Optional[str] = None,
                 vina_center=(0.0, 0.0, 0.0),
                 vina_raw=None) -> Dict[str, float]:
        if self.reward_mode == 'vina_strain':
            return self._call_vina_strain(mol, pocket_pdbqt, vina_center, vina_raw)
        if self.reward_mode == 'vina_qed':
            return self._call_vina_qed(mol, pocket_pdbqt, vina_center, vina_raw)
        qed    = qed_score(mol)
        sa     = sa_score(mol)
        valid  = validity_score(mol)
        geom   = geometry_score(mol)
        strain = geom_strain_score(mol)
        tani   = tanimoto_reward(mol, ref_mol) if ref_mol is not None else 0.0
        phys   = physics_interaction_score(mol, pocket_pos, pocket_pharm,
                                           chem_prior_M=chem_prior_M)

        # gate 先算 (省 vina: 不过 gate 的不 dock)
        gate_pass = True
        if qed < self.qed_min:
            gate_pass = False
        if self.strain_req and strain < self.strain_min:
            gate_pass = False
        if self.valid_req and valid < 0.5:
            gate_pass = False

        # vina: 优先用外部注入的 vina_raw (worker 算的全蛋白); 否则自算 (standalone)
        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = (self.w_vina * vina_n + self.w_tanimoto * tani +
             self.w_strain * strain + self.w_physics * phys +
             self.w_qed * qed + self.w_sa * sa + self.w_geom * geom)
        if not gate_pass:
            r = 0.0

        return {
            'reward':   float(r),
            'vina':     float(vina_n),
            'vina_raw': (float(vina_raw) if vina_raw is not None else float('nan')),
            'tanimoto': float(tani),
            'strain':   float(strain),
            'physics':  float(phys),
            'qed':      float(qed),
            'sa':       float(sa),
            'geom':     float(geom),
            'validity': float(valid),
            'gate':     float(1.0 if gate_pass else 0.0),
        }

    def _call_vina_strain(self, mol, pocket_pdbqt, vina_center, vina_raw) -> Dict[str, float]:
        """任务2 精简 reward: reward = w_vina * sigmoid(vina) + w_strain_energy * exp(-SE/tau)。

        软项只有两个 (binding + 构象应变), 消除类药 vs 能量的梯度冲突 (见 SPINDR 后诊断)。
        类药性退化为**宽松 gate**: qed < qed_min(建议 0.25) 才淘汰, 不进梯度。
        gate (reward->0): validity + 宽松 qed + 灾难性几何 (geom_strain < strain_min)。
        SE 口径 = POSECHECK UFF strain, 与任务3 评测口径统一, 直击 TD-9。
        """
        valid       = validity_score(mol)
        qed         = qed_score(mol)
        strain_geom = geom_strain_score(mol)        # 仅作灾难性几何 gate (短键/clash)
        # 诊断字段 (不进 reward, 只为监控 Vina size-hacking): 分子量 + 重原子数。
        # Vina 分数偏爱大/油分子; 若训练中 mw↑/qed↓ 说明策略在靠做大骗 Vina。
        try:
            mw      = float(Descriptors.MolWt(mol)) if mol is not None else float('nan')
            n_heavy = float(mol.GetNumHeavyAtoms()) if mol is not None else float('nan')
        except Exception:
            mw, n_heavy = float('nan'), float('nan')
        se_raw      = strain_energy(mol)            # kcal/mol, None=算不出
        se_reward   = (float(math.exp(-se_raw / max(self.strain_tau, 1e-6)))
                       if se_raw is not None else 0.0)

        gate_pass = True
        if self.valid_req and valid < 0.5:
            gate_pass = False
        if qed < self.qed_min:                      # 宽松类药底线, 防退化成非药物怪结构
            gate_pass = False
        if self.strain_req and strain_geom < self.strain_min:
            gate_pass = False
        if se_raw is None:                           # UFF 都建不起来的结构直接淘汰
            gate_pass = False

        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = self.w_vina * vina_n + self.w_strain_energy * se_reward
        if not gate_pass:
            r = 0.0

        return {
            'reward':        float(r),
            'vina':          float(vina_n),
            'vina_raw':      (float(vina_raw) if vina_raw is not None else float('nan')),
            'strain_energy': (float(se_raw) if se_raw is not None else float('nan')),
            'se_reward':     float(se_reward),
            'qed':           float(qed),
            'mw':            float(mw),
            'n_heavy':       float(n_heavy),
            'strain_geom':   float(strain_geom),
            'validity':      float(valid),
            'gate':          float(1.0 if gate_pass else 0.0),
        }

    def _call_vina_qed(self, mol, pocket_pdbqt, vina_center, vina_raw) -> Dict[str, float]:
        """reward = w_vina * sigmoid(vina) + w_qed * QED。**去掉 SE, 用 QED 做第二软项。**

        动机 (2026-07-02): v6-dock 发现 vina-Dock 被 size-hacking——策略靠做大分子
        (MW↑) 刷 Vina 分, 同时 QED↓、SE↑ (mw/qed 诊断日志实锤)。QED 直接惩罚大/亲脂
        分子 (QED 含 MW/logP 项), 放进加权和能压住这条 hacking 路径, 且比 SE 好优化。
        代价: 不再优化构象应变 (SE), 灾难性几何仍由 geom_strain gate (短键/clash) 兜底。

        gate (reward->0): validity + 灾难性几何 (geom_strain < strain_min)。qed_min 作
        宽松地板 (soft QED 已在梯度里, gate 只挡最烂的)。**不算 strain_energy (省时)。**
        """
        valid       = validity_score(mol)
        qed         = qed_score(mol)
        strain_geom = geom_strain_score(mol)        # 灾难性几何 gate (短键/clash)
        try:
            mw      = float(Descriptors.MolWt(mol)) if mol is not None else float('nan')
            n_heavy = float(mol.GetNumHeavyAtoms()) if mol is not None else float('nan')
        except Exception:
            mw, n_heavy = float('nan'), float('nan')

        gate_pass = True
        if self.valid_req and valid < 0.5:
            gate_pass = False
        if qed < self.qed_min:                       # 宽松类药地板 (soft QED 是主力)
            gate_pass = False
        if self.strain_req and strain_geom < self.strain_min:
            gate_pass = False

        vina_n = 0.0
        if self.use_vina and gate_pass:
            if vina_raw is None and pocket_pdbqt:
                box = (self.vina_box, self.vina_box, self.vina_box)
                vina_raw = vina_affinity_raw(mol, pocket_pdbqt, self.vina_exe,
                                             center=vina_center, box_size=box,
                                             timeout=self.vina_timeout)
            if vina_raw is not None:
                vina_n = float(1.0 / (1.0 + math.exp(-(-vina_raw - 6.0) / 2.5)))

        r = self.w_vina * vina_n + self.w_qed * qed
        if not gate_pass:
            r = 0.0

        return {
            'reward':      float(r),
            'vina':        float(vina_n),
            'vina_raw':    (float(vina_raw) if vina_raw is not None else float('nan')),
            'qed':         float(qed),
            'mw':          float(mw),
            'n_heavy':     float(n_heavy),
            'strain_geom': float(strain_geom),
            'validity':    float(valid),
            'gate':        float(1.0 if gate_pass else 0.0),
        }


# ---------------------------------------------------------------------------
# 8. 自检 (运行: python reward_functions.py)  [含 strain_energy 自检, 任务2]
# ---------------------------------------------------------------------------

if __name__ == '__main__':
    print('=== reward_functions.py 自检 ===')

    if not RDKIT_AVAILABLE:
        print('SKIP: RDKit 未安装')
        exit(0)

    from rdkit.Geometry import Point3D
    import numpy as _np

    # 用阿司匹林做 sanity check
    smi = 'CC(=O)Oc1ccccc1C(=O)O'
    mol = Chem.MolFromSmiles(smi)
    mol = Chem.AddHs(mol)
    AllChem.EmbedMolecule(mol, randomSeed=42)
    AllChem.MMFFOptimizeMolecule(mol)

    print(f'qed         = {qed_score(mol):.3f}')
    print(f'sa          = {sa_score(mol):.3f}')
    print(f'validity    = {validity_score(mol):.3f}')
    print(f'geometry    = {geometry_score(mol):.3f}')
    print(f'strain_geom = {geom_strain_score(mol):.3f}')

    # 任务2: POSECHECK strain energy. 弛豫态分子 SE 应接近 0
    se = strain_energy(mol)
    print(f'strain_energy (relaxed mol, 应≈0) = {se}')
    print(f'se_reward     (tau=100)           = {strain_energy_reward(mol, tau=100.0):.4f}')

    # 故意扰动坐标制造高应变构象 -> SE 应明显 > relaxed
    bad = Chem.Mol(mol)
    conf = bad.GetConformer()
    rng = _np.random.RandomState(0)
    for i in range(bad.GetNumAtoms()):
        p = conf.GetAtomPosition(i)
        conf.SetAtomPosition(i, Point3D(p.x + float(rng.randn()) * 0.3,
                                        p.y + float(rng.randn()) * 0.3,
                                        p.z + float(rng.randn()) * 0.3))
    se_bad = strain_energy(bad)
    print(f'strain_energy (扰动构象, 应 > relaxed) = {se_bad}')
    assert se is not None and se_bad is not None and se_bad > se, 'SE 未能区分应变!'

    # vina_strain 模式 (use_vina=False -> 纯 SE reward), 验证两项精简 reward 通路
    comp = RewardComposer(reward_mode='vina_strain', use_vina=False,
                          w_strain_energy=1.0, strain_tau=100.0, qed_min=0.25)
    out = comp(mol)
    print('vina_strain 模式输出:', {k: round(v, 3) for k, v in out.items()})
    assert 0.0 <= out['reward'] <= 1.0
    print('=== 自检通过 ===')
