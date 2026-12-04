import torch


PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM = range(6)
N_PHARM = 6


EL_C, EL_N, EL_H, EL_S, EL_O, EL_UNK = 0, 1, 2, 3, 4, 5


AA_ALA, AA_CYS, AA_ASP, AA_GLU, AA_PHE = 0, 1, 2, 3, 4
AA_GLY, AA_HIS, AA_ILE, AA_LYS, AA_LEU = 5, 6, 7, 8, 9
AA_MET, AA_ASN, AA_PRO, AA_GLN, AA_ARG = 10, 11, 12, 13, 14
AA_SER, AA_THR, AA_VAL, AA_TRP, AA_TYR = 15, 16, 17, 18, 19


def compute_pocket_pharm(atom_idx: torch.Tensor,
                         res_idx: torch.Tensor,
                         is_backbone: torch.Tensor) -> torch.Tensor:

    N = atom_idx.shape[0]
    device = atom_idx.device
    pharm = torch.zeros(N, N_PHARM, dtype=torch.float32, device=device)

    bb = is_backbone.bool() if is_backbone.dtype != torch.bool else is_backbone


    pharm[bb & (atom_idx == EL_C), PHARM_HPB] = 1.0
    pharm[bb & (atom_idx == EL_N), PHARM_HBD] = 1.0
    pharm[bb & (atom_idx == EL_O), PHARM_HBA] = 1.0


    sc = ~bb


    acid = sc & (atom_idx == EL_O) & ((res_idx == AA_ASP) | (res_idx == AA_GLU))
    pharm[acid, PHARM_HBA] = 1.0
    pharm[acid, PHARM_NEG] = 1.0


    base = sc & (atom_idx == EL_N) & ((res_idx == AA_LYS) | (res_idx == AA_ARG))
    pharm[base, PHARM_HBD] = 1.0
    pharm[base, PHARM_POS] = 1.0


    his_n = sc & (atom_idx == EL_N) & (res_idx == AA_HIS)
    pharm[his_n, PHARM_HBD] = 1.0
    pharm[his_n, PHARM_HBA] = 1.0
    pharm[his_n, PHARM_POS] = 0.5


    oh = sc & (atom_idx == EL_O) & ((res_idx == AA_SER) | (res_idx == AA_THR) | (res_idx == AA_TYR))
    pharm[oh, PHARM_HBA] = 1.0
    pharm[oh, PHARM_HBD] = 1.0


    amide_o = sc & (atom_idx == EL_O) & ((res_idx == AA_ASN) | (res_idx == AA_GLN))
    amide_n = sc & (atom_idx == EL_N) & ((res_idx == AA_ASN) | (res_idx == AA_GLN))
    pharm[amide_o, PHARM_HBA] = 1.0
    pharm[amide_n, PHARM_HBD] = 1.0


    trp_n = sc & (atom_idx == EL_N) & (res_idx == AA_TRP)
    pharm[trp_n, PHARM_HBD] = 1.0


    cys_s = sc & (atom_idx == EL_S) & (res_idx == AA_CYS)
    pharm[cys_s, PHARM_HBA] = 1.0
    pharm[cys_s, PHARM_HBD] = 0.5


    met_s = sc & (atom_idx == EL_S) & (res_idx == AA_MET)
    pharm[met_s, PHARM_HBA] = 0.5


    arom = sc & (atom_idx == EL_C) & (
        (res_idx == AA_PHE) | (res_idx == AA_TYR) |
        (res_idx == AA_TRP) | (res_idx == AA_HIS)
    )
    pharm[arom, PHARM_AROM] = 1.0
    pharm[arom, PHARM_HPB] = 0.5


    aliph = sc & (atom_idx == EL_C) & (
        (res_idx == AA_ALA) | (res_idx == AA_ILE) | (res_idx == AA_LEU) |
        (res_idx == AA_VAL) | (res_idx == AA_MET) | (res_idx == AA_PRO)
    )
    pharm[aliph, PHARM_HPB] = 1.0

    return pharm


def init_chem_prior_matrix(n_pharm: int = N_PHARM) -> "torch.Tensor":

    raise NotImplementedError(
        "init_chem_prior_matrix() 已废弃：这是死的 6x6 矩阵。"
        "真实 M 为 velocity_field_v2._M_INIT (7x7)。详见本函数 docstring。"
    )


if __name__ == '__main__':

    atom = torch.tensor([EL_C, EL_N, EL_O, EL_O, EL_O])
    res  = torch.tensor([AA_ASP] * 5)
    bb   = torch.tensor([True, True, True, False, False])
    p = compute_pocket_pharm(atom, res, bb)
    print("Asp pocket atoms pharm:")
    print(p)
    print("OD1/OD2 应同时是 HBA+NEG:", p[3], p[4])

    M = init_chem_prior_matrix()
    print("\nChem prior matrix M:")
    print(M)
