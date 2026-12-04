"""Ligand atom-level feature extraction from RDKit Mol.

Per architecture_spec_v1.0 §2.1:
  atom_type ∈ [0, 10):  C, N, O, F, P, S, Cl, Br, I, Other
  bond_type ∈ [0, 5):   none, single, double, triple, aromatic   (pairwise N_l × N_l)
  pharm     ∈ [0, 7):   HBA, HBD, HPB, POS, NEG, AROM, None       (soft labels)

All extraction is online from a RDKit Mol with a 3D conformer.
No SMILES / VAE path — atom-space throughout.
"""

import os
from typing import Dict, Tuple

import numpy as np
import torch
from rdkit import Chem, RDConfig
from rdkit.Chem import AllChem, ChemicalFeatures

# ── Atom type table (10 classes) ────────────────────────────────────────────
ATOM_TYPES = ["C", "N", "O", "F", "P", "S", "Cl", "Br", "I", "Other"]
ATOM_TYPE_TO_IDX = {s: i for i, s in enumerate(ATOM_TYPES)}
N_ATOM_TYPES = len(ATOM_TYPES)  # 10

# ── Bond type table (5 classes) ─────────────────────────────────────────────
BOND_TYPE_TO_IDX = {
    Chem.BondType.SINGLE: 1,
    Chem.BondType.DOUBLE: 2,
    Chem.BondType.TRIPLE: 3,
    Chem.BondType.AROMATIC: 4,
}
N_BOND_TYPES = 5

# ── Pharm classes (7 = 6 + None) ────────────────────────────────────────────
PHARM_HBA, PHARM_HBD, PHARM_HPB, PHARM_POS, PHARM_NEG, PHARM_AROM, PHARM_NONE = range(7)
N_PHARM = 7

_RDKIT_FAMILY_MAP = {
    "Acceptor":         PHARM_HBA,
    "Donor":            PHARM_HBD,
    "Hydrophobe":       PHARM_HPB,
    "LumpedHydrophobe": PHARM_HPB,
    "PosIonizable":     PHARM_POS,
    "NegIonizable":     PHARM_NEG,
    "Aromatic":         PHARM_AROM,
}

_FEATURE_FACTORY = None


def _get_feature_factory():
    global _FEATURE_FACTORY
    if _FEATURE_FACTORY is None:
        fdef = os.path.join(RDConfig.RDDataDir, "BaseFeatures.fdef")
        _FEATURE_FACTORY = ChemicalFeatures.BuildFeatureFactory(fdef)
    return _FEATURE_FACTORY


def atom_symbol_to_idx(sym: str) -> int:
    return ATOM_TYPE_TO_IDX.get(sym, ATOM_TYPE_TO_IDX["Other"])


def extract_ligand_features(mol: Chem.Mol, mean_center: bool = True) -> Dict[str, torch.Tensor]:
    """Extract atom-level features from a RDKit Mol with a 3D conformer."""
    if mol is None:
        raise ValueError("Mol is None")
    if mol.GetNumConformers() == 0:
        raise ValueError("Mol has no 3D conformer")

    mol = Chem.RemoveHs(mol)
    N = mol.GetNumAtoms()
    if N == 0:
        raise ValueError("Mol has 0 heavy atoms")

    conf = mol.GetConformer()
    xyz = np.asarray(conf.GetPositions(), dtype=np.float32)
    if mean_center:
        xyz = xyz - xyz.mean(axis=0, keepdims=True)

    atom_type = np.array(
        [atom_symbol_to_idx(a.GetSymbol()) for a in mol.GetAtoms()],
        dtype=np.int64,
    )

    bond_type = np.zeros((N, N), dtype=np.int64)
    for b in mol.GetBonds():
        i, j = b.GetBeginAtomIdx(), b.GetEndAtomIdx()
        bt = BOND_TYPE_TO_IDX.get(b.GetBondType(), 1)
        bond_type[i, j] = bt
        bond_type[j, i] = bt

    factory = _get_feature_factory()
    pharm = np.zeros((N, N_PHARM), dtype=np.float32)
    try:
        feats = factory.GetFeaturesForMol(mol)
        for f in feats:
            fam = f.GetFamily()
            if fam not in _RDKIT_FAMILY_MAP:
                continue
            idx_cls = _RDKIT_FAMILY_MAP[fam]
            for a in f.GetAtomIds():
                pharm[a, idx_cls] = 1.0
    except Exception:
        pass
    no_pharm_mask = (pharm[:, :6].sum(axis=-1) == 0)
    pharm[no_pharm_mask, PHARM_NONE] = 1.0

    return {
        "xyz":       torch.from_numpy(xyz),
        "atom_type": torch.from_numpy(atom_type),
        "bond_type": torch.from_numpy(bond_type),
        "pharm":     torch.from_numpy(pharm),
    }


def pocket_pharm_to_7class(pharm_6: torch.Tensor) -> torch.Tensor:
    """Extend pocket [N,6] multi-hot to [N,7] soft labels with None column."""
    no_pharm = (pharm_6.sum(dim=-1) == 0).float().unsqueeze(-1)
    return torch.cat([pharm_6, no_pharm], dim=-1)
