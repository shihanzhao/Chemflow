"""
pharm_features.py
==================
口袋原子级 6 类药效团特征 (Pharmacophore) 在线提取。

┌─ 权威来源（改动前必读，2026-08-22 加）────────────────────────────────────┐
│ 本文件**只负责口袋侧的 6 类规则提取**。以下东西的定义都**不在这里**：      │
│                                                                            │
│   化学先验矩阵 M  →  modules_v2/velocity_field_v2.py::_M_INIT              │
│                      **7x7**（HBA/HBD/HPB/POS/NEG/AROM/**None**），可学习   │
│   配体侧药效团     →  ligand_features.py::N_PHARM = **7**（6 类 + None）    │
│   模型内 pharm 维  →  口袋也是 (B, Np, **7**)，本文件的 6 列进模型前补 None │
│                                                                            │
│ ⚠ 本文件下方的 `init_chem_prior_matrix()` 是**废弃的 6x6 版本，从未被调用**。│
│   它与真实 M **尺寸和数值都不同**（AROM-AROM 0.7 vs 0.8、HPB-HPB 0.5 vs    │
│   1.0、多了一个模型里根本没有的 cation-π 0.3）。2026-08-22 曾因读到它而误判 │
│   "M 是 6x6"，几乎把三处错误的物理初始化写进论文。**它现在会直接抛异常。** │
└────────────────────────────────────────────────────────────────────────────┘

输入: pocket dict 中已有的 pocket['atom']/['res']/['is_backbone']
输出: [N, 6] 浮点张量, 每行多标签 one-hot (单原子可同时是 HBD+POS 等)

依据:
  PDBProtein.atom_dic = ['C','N','H','S','O','unk']   ← element index
  AA_NAME_SYM 顺序定义氨基酸 index, 来自 protein_ligand_process.py

约定的 6 类:
  0 = HBA   (H-bond Acceptor)
  1 = HBD   (H-bond Donor)
  2 = HPB   (Hydrophobic)
  3 = POS   (Positively charged)
  4 = NEG   (Negatively charged)
  5 = AROM  (Aromatic)

特征是基于残基类型+原子元素+主链/侧链 的规则集, 与 RDKit 的 BaseFeatures.fdef
取向不完全一致, 但对蛋白质口袋足够; 不需要 H 原子或额外几何信息。
"""

import torch

# ─────────────────────────────────────────────────────────────
# 索引常量
# ─────────────────────────────────────────────────────────────

PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM = range(6)
N_PHARM = 6

# element idx 对应 PDBProtein.atom_dic
EL_C, EL_N, EL_H, EL_S, EL_O, EL_UNK = 0, 1, 2, 3, 4, 5

# AA idx 对应 AA_NAME_SYM 字典顺序
# {'ALA','CYS','ASP','GLU','PHE','GLY','HIS','ILE','LYS','LEU',
#  'MET','ASN','PRO','GLN','ARG','SER','THR','VAL','TRP','TYR'}
AA_ALA, AA_CYS, AA_ASP, AA_GLU, AA_PHE = 0, 1, 2, 3, 4
AA_GLY, AA_HIS, AA_ILE, AA_LYS, AA_LEU = 5, 6, 7, 8, 9
AA_MET, AA_ASN, AA_PRO, AA_GLN, AA_ARG = 10, 11, 12, 13, 14
AA_SER, AA_THR, AA_VAL, AA_TRP, AA_TYR = 15, 16, 17, 18, 19


# ─────────────────────────────────────────────────────────────
# 主函数
# ─────────────────────────────────────────────────────────────

def compute_pocket_pharm(atom_idx: torch.Tensor,
                         res_idx: torch.Tensor,
                         is_backbone: torch.Tensor) -> torch.Tensor:
    """
    Parameters
    ----------
    atom_idx    : [N] LongTensor   元素索引 (0..5)
    res_idx     : [N] LongTensor   残基索引 (0..19)
    is_backbone : [N] Tensor       主链 mask (0/1, bool 或数值)

    Returns
    -------
    pharm : [N, 6] FloatTensor     多标签 0/1 (个别项允许 0.5 表示弱)
    """
    N = atom_idx.shape[0]
    device = atom_idx.device
    pharm = torch.zeros(N, N_PHARM, dtype=torch.float32, device=device)

    bb = is_backbone.bool() if is_backbone.dtype != torch.bool else is_backbone

    # ── 主链 ───────────────────────────────────────────────────
    pharm[bb & (atom_idx == EL_C), PHARM_HPB] = 1.0  # backbone Cα 等 → 疏水
    pharm[bb & (atom_idx == EL_N), PHARM_HBD] = 1.0  # backbone N-H → 供体
    pharm[bb & (atom_idx == EL_O), PHARM_HBA] = 1.0  # backbone C=O → 受体

    # ── 侧链 ───────────────────────────────────────────────────
    sc = ~bb

    # 酸性 (Asp/Glu) O: HBA + NEG
    acid = sc & (atom_idx == EL_O) & ((res_idx == AA_ASP) | (res_idx == AA_GLU))
    pharm[acid, PHARM_HBA] = 1.0
    pharm[acid, PHARM_NEG] = 1.0

    # 碱性 (Lys/Arg) N: HBD + POS
    base = sc & (atom_idx == EL_N) & ((res_idx == AA_LYS) | (res_idx == AA_ARG))
    pharm[base, PHARM_HBD] = 1.0
    pharm[base, PHARM_POS] = 1.0

    # His 咪唑 N: HBD + HBA + 弱 POS (部分质子化)
    his_n = sc & (atom_idx == EL_N) & (res_idx == AA_HIS)
    pharm[his_n, PHARM_HBD] = 1.0
    pharm[his_n, PHARM_HBA] = 1.0
    pharm[his_n, PHARM_POS] = 0.5

    # Ser/Thr/Tyr 羟基/酚羟基 O: HBA + HBD
    oh = sc & (atom_idx == EL_O) & ((res_idx == AA_SER) | (res_idx == AA_THR) | (res_idx == AA_TYR))
    pharm[oh, PHARM_HBA] = 1.0
    pharm[oh, PHARM_HBD] = 1.0

    # Asn/Gln 酰胺: 侧链 O = HBA, N = HBD
    amide_o = sc & (atom_idx == EL_O) & ((res_idx == AA_ASN) | (res_idx == AA_GLN))
    amide_n = sc & (atom_idx == EL_N) & ((res_idx == AA_ASN) | (res_idx == AA_GLN))
    pharm[amide_o, PHARM_HBA] = 1.0
    pharm[amide_n, PHARM_HBD] = 1.0

    # Trp NE1: HBD (吲哚)
    trp_n = sc & (atom_idx == EL_N) & (res_idx == AA_TRP)
    pharm[trp_n, PHARM_HBD] = 1.0

    # Cys 硫醇 S: HBA (弱) + HBD (弱)
    cys_s = sc & (atom_idx == EL_S) & (res_idx == AA_CYS)
    pharm[cys_s, PHARM_HBA] = 1.0
    pharm[cys_s, PHARM_HBD] = 0.5

    # Met 硫醚 S: 弱 HBA
    met_s = sc & (atom_idx == EL_S) & (res_idx == AA_MET)
    pharm[met_s, PHARM_HBA] = 0.5

    # 芳香侧链碳 (Phe/Tyr/Trp/His 环): AROM + 弱 HPB
    arom = sc & (atom_idx == EL_C) & (
        (res_idx == AA_PHE) | (res_idx == AA_TYR) |
        (res_idx == AA_TRP) | (res_idx == AA_HIS)
    )
    pharm[arom, PHARM_AROM] = 1.0
    pharm[arom, PHARM_HPB] = 0.5

    # 脂肪侧链碳 (Ala/Ile/Leu/Val/Met/Pro): HPB
    aliph = sc & (atom_idx == EL_C) & (
        (res_idx == AA_ALA) | (res_idx == AA_ILE) | (res_idx == AA_LEU) |
        (res_idx == AA_VAL) | (res_idx == AA_MET) | (res_idx == AA_PRO)
    )
    pharm[aliph, PHARM_HPB] = 1.0

    return pharm


def init_chem_prior_matrix(n_pharm: int = N_PHARM) -> "torch.Tensor":
    """⛔ 已废弃（2026-08-22）—— 调用即抛异常，不要恢复。

    这是一个 **6x6** 的旧矩阵，**模型从未使用过它**。真实的化学先验矩阵是
    `modules_v2/velocity_field_v2.py::_M_INIT`，**7x7**，且数值不同：

        项目            本废弃版(6x6)   真实版(7x7)
        AROM-AROM            0.7           0.8
        HPB-HPB              0.5           1.0
        POS-AROM (cation-pi) 0.3           0.0  ← 模型里根本没有这一项
        HBA-HBA / HBD-HBD   -0.3           0.0
        HBA-POS / HBD-NEG    无            0.5
        HBA-AROM/HBD-AROM    无           -0.2

    若论文里描述 M 的物理初始化时抄了本函数，会写错至少三处，并声称一个模型中
    不存在的 cation-pi 项。故此处**主动炸掉**，而不是留着让人误读。

    原实现见本函数下方的注释块（仅供追溯，不要取消注释）。
    """
    raise NotImplementedError(
        "init_chem_prior_matrix() 已废弃：这是死的 6x6 矩阵。"
        "真实 M 为 velocity_field_v2._M_INIT (7x7)。详见本函数 docstring。"
    )


# ── 以下为废弃实现，仅供追溯，切勿恢复 ────────────────────────────────────
#   def init_chem_prior_matrix(n_pharm: int = N_PHARM) -> torch.Tensor:
#       """
#       构造化学相互作用先验矩阵 M [n_pharm, n_pharm]，对称、物理直觉初始化。
#
#       用法: nn.Parameter(init_chem_prior_matrix())
#       经验值，训练时随梯度自动调整。
#       """
#       M = torch.zeros(n_pharm, n_pharm, dtype=torch.float32)
#       # H-bond donor ↔ acceptor 互补 (+)
#       M[PHARM_HBA, PHARM_HBD] = M[PHARM_HBD, PHARM_HBA] = 1.0
#       # 同类排斥 (−)
#       M[PHARM_HBA, PHARM_HBA] = -0.3
#       M[PHARM_HBD, PHARM_HBD] = -0.3
#       # 盐桥 (Salt bridge): POS ↔ NEG 强吸引
#       M[PHARM_POS, PHARM_NEG] = M[PHARM_NEG, PHARM_POS] = 1.5
#       # 同电荷排斥
#       M[PHARM_POS, PHARM_POS] = -1.0
#       M[PHARM_NEG, PHARM_NEG] = -1.0
#       # 疏水聚集 (vdW)
#       M[PHARM_HPB, PHARM_HPB] = 0.5
#       # π-stacking
#       M[PHARM_AROM, PHARM_AROM] = 0.7
#       # Cation-π (POS ↔ AROM)
#       M[PHARM_POS, PHARM_AROM] = M[PHARM_AROM, PHARM_POS] = 0.3
#       return M


# ─────────────────────────────────────────────────────────────
# 自检
# ─────────────────────────────────────────────────────────────

if __name__ == '__main__':
    # 模拟一个 Asp 残基: 主链 C/N/O + 侧链 OD1/OD2
    atom = torch.tensor([EL_C, EL_N, EL_O, EL_O, EL_O])      # CA, N, O, OD1, OD2
    res  = torch.tensor([AA_ASP] * 5)
    bb   = torch.tensor([True, True, True, False, False])
    p = compute_pocket_pharm(atom, res, bb)
    print("Asp pocket atoms pharm:")
    print(p)
    print("OD1/OD2 应同时是 HBA+NEG:", p[3], p[4])

    M = init_chem_prior_matrix()
    print("\nChem prior matrix M:")
    print(M)
