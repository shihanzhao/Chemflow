"""CrossDocked atom-space dataset (architecture_spec_v1.0 §2 + §7.2).

Output per __getitem__ (one sample, unpadded):
    {
      "ligand": {xyz, atom_type, bond_type, pharm},
      "pocket": {xyz, element, residue, is_backbone, pharm},
      "meta":   {protein_filename, ligand_filename, n_atoms},
    }

LMDB caches the atom-level features (no VAE encoding!).
Element class space: 6 (C, N, H, S, O, unk)  — matches PDBProtein.atom_dic.
Residue class space: 21 (20 AAs + unk).
"""

from __future__ import annotations

import os
import pickle
import time
from typing import Dict, Optional

import lmdb
import torch
from rdkit import Chem
from torch.utils.data import Dataset
from tqdm.auto import tqdm

from optdiffusion.protein_ligand_process import PDBProtein
from optdiffusion.pharm_features import compute_pocket_pharm
from optdiffusion.ligand_features import (
    extract_ligand_features,
    pocket_pharm_to_7class,
    N_ATOM_TYPES,
    N_BOND_TYPES,
    N_PHARM,
)

N_ELEMENT_POCKET = 6
N_RESIDUE = 21
POCKET_MAX_ATOMS = 500  # runtime cap to prevent OOM on huge proteins


class CrossDockedAtomSpace(Dataset):
    """Atom-space dataset for v2 architecture."""

    LMDB_TAG = "atomspace_v2"

    def __init__(
        self,
        raw_path: str,
        save_path: str,
        pocket_cutoff_A: float = 0.0,
        transform=None,
    ):
        super().__init__()
        self.raw_path = raw_path.rstrip("/")
        self.index_path = os.path.join(self.raw_path, "crossdocked_pocket10", "index.pkl")
        self.pocket_cutoff_A = pocket_cutoff_A
        # 口袋裁剪口径写进 LMDB 文件名：不同 cutoff 各自重建、防止悄悄复用错口径库（统一 10Å，工作进展 §9）
        _tag = self.LMDB_TAG if pocket_cutoff_A <= 0 else f"{self.LMDB_TAG}_cut{int(round(pocket_cutoff_A))}"
        self.processed_path = os.path.join(save_path, f"crossdocked_pocket10_{_tag}.lmdb")
        self.name2id_path  = os.path.join(save_path, f"crossdocked_pocket10_name2id_{_tag}.pt")
        os.makedirs(save_path, exist_ok=True)
        self.transform = transform
        self.db = None
        self.keys = None

        if not os.path.exists(self.processed_path):
            self._process()
        if not os.path.exists(self.name2id_path):
            self._precompute_name2id()
        self.name2id = torch.load(self.name2id_path)

    def _connect_db(self):
        assert self.db is None
        self.db = lmdb.open(
            self.processed_path,
            map_size=100 * (1024 ** 3),
            create=False, subdir=False, readonly=True,
            lock=False, readahead=False, meminit=False,
        )
        with self.db.begin() as txn:
            self.keys = list(txn.cursor().iternext(values=False))

    def __len__(self):
        if self.db is None:
            self._connect_db()
        return len(self.keys)

    def getdata(self, idx):
        if self.db is None:
            self._connect_db()
        return pickle.loads(self.db.begin().get(self.keys[idx]))

    @staticmethod
    def _maybe_cut_pocket(pocket_xyz: torch.Tensor, ligand_xyz: torch.Tensor, cutoff: float):
        if cutoff <= 0:
            return torch.ones(pocket_xyz.shape[0], dtype=torch.bool)
        d = torch.cdist(pocket_xyz, ligand_xyz)
        return (d.min(dim=-1).values <= cutoff)

    def _process(self):
        with open(self.index_path, "rb") as f:
            index = pickle.load(f)

        success = fail = 0
        records = []
        # open LMDB once and write incrementally
        _db = lmdb.open(
            self.processed_path,
            map_size=100 * (1024 ** 3),
            create=True, subdir=False, readonly=False,
        )
        _next_idx = [0]  # mutable counter
        pbar = tqdm(index, desc=f"[{self.LMDB_TAG}] processing")
        for entry in pbar:
            if len(entry) == 3:
                pocket_fn, ligand_fn, _ = entry
            elif len(entry) == 4:
                pocket_fn, ligand_fn, _, _ = entry
            else:
                fail += 1
                continue
            if pocket_fn is None:
                fail += 1
                continue

            sdf_path = os.path.join(self.raw_path, "crossdocked_pocket10", ligand_fn)
            pdb_path = os.path.join(self.raw_path, "crossdocked_pocket10", pocket_fn)
            try:
                supplier = Chem.SDMolSupplier(sdf_path, removeHs=True)
                mol = None
                for cand in supplier:
                    if cand is not None and cand.GetNumConformers() > 0:
                        mol = cand
                        break
                if mol is None:
                    fail += 1
                    continue
                lig = extract_ligand_features(mol, mean_center=True)

                pocket_dict_raw = PDBProtein(pdb_path).to_dict_atom()
                pocket_xyz = pocket_dict_raw["pos"]
                pocket_elem = pocket_dict_raw["atom"]
                pocket_res  = pocket_dict_raw["res"]
                pocket_bb   = pocket_dict_raw["is_backbone"]
                if pocket_xyz.numel() == 0:
                    fail += 1
                    continue

                lig_mean = torch.from_numpy(
                    mol.GetConformer().GetPositions().mean(axis=0).astype("float32")
                )
                pocket_xyz = pocket_xyz - lig_mean

                if self.pocket_cutoff_A > 0:
                    keep = self._maybe_cut_pocket(pocket_xyz, lig["xyz"], self.pocket_cutoff_A)
                    if keep.sum().item() == 0:
                        fail += 1
                        continue
                    pocket_xyz = pocket_xyz[keep]
                    pocket_elem = pocket_elem[keep]
                    pocket_res  = pocket_res[keep]
                    pocket_bb   = pocket_bb[keep]

                pocket_pharm_6 = compute_pocket_pharm(pocket_elem, pocket_res, pocket_bb)
                pocket_pharm = pocket_pharm_to_7class(pocket_pharm_6)

                record = {
                    "ligand": {
                        "xyz":       lig["xyz"],
                        "atom_type": lig["atom_type"],
                        "bond_type": lig["bond_type"],
                        "pharm":     lig["pharm"],
                    },
                    "pocket": {
                        "xyz":         pocket_xyz,
                        "element":     pocket_elem,
                        "residue":     pocket_res,
                        "is_backbone": pocket_bb,
                        "pharm":       pocket_pharm,
                    },
                    "meta": {
                        "protein_filename": pocket_fn,
                        "ligand_filename":  ligand_fn,
                        "n_atoms":          int(mol.GetNumAtoms()),
                    },
                }
                records.append(record)
                success += 1
                # incremental commit every BATCH records
                if len(records) >= 5000:
                    with _db.begin(write=True) as _txn:
                        for _r in records:
                            _txn.put(str(_next_idx[0]).encode(), pickle.dumps(_r))
                            _next_idx[0] += 1
                    records.clear()
            except Exception:
                fail += 1
                continue
            pbar.set_postfix({"ok": success, "fail": fail, "written": _next_idx[0]})

        # flush remainder
        if records:
            with _db.begin(write=True) as _txn:
                for _r in records:
                    _txn.put(str(_next_idx[0]).encode(), pickle.dumps(_r))
                    _next_idx[0] += 1
            records.clear()
        _db.sync()
        _db.close()
        print(f"[{self.LMDB_TAG}] processed: {success} ok, {fail} fail, written: {_next_idx[0]}")
        print(f"[{self.LMDB_TAG}] LMDB at: {self.processed_path}")

    def _precompute_name2id(self):
        name2id = {}
        for i in tqdm(range(self.__len__()), "Indexing"):
            try:
                d = self.getdata(i)
            except Exception:
                continue
            m = d["meta"]
            name2id[(m["protein_filename"], m["ligand_filename"])] = i
        torch.save(name2id, self.name2id_path)

    def __getitem__(self, idx):
        d = self.getdata(idx)
        if self.transform is not None:
            d = self.transform(d)
        return d


def collate_atomspace(batch):
    """Pad ligand/pocket to max(N) in batch; returns (ligand_dict, pocket_dict, meta_list)."""
    import torch.nn.functional as F

    B = len(batch)
    Nl_max = max(s["ligand"]["xyz"].shape[0] for s in batch)
    Np_max = max(s["pocket"]["xyz"].shape[0] for s in batch)

    lig_xyz      = torch.zeros(B, Nl_max, 3)
    lig_atype_oh = torch.zeros(B, Nl_max, N_ATOM_TYPES)
    lig_bond_oh  = torch.zeros(B, Nl_max, Nl_max, N_BOND_TYPES)
    lig_bond_oh[..., 0] = 1.0
    lig_pharm    = torch.zeros(B, Nl_max, N_PHARM)
    lig_mask     = torch.zeros(B, Nl_max, dtype=torch.bool)

    pkt_feat_dim = N_ELEMENT_POCKET + N_RESIDUE + 1 + N_PHARM  # 35
    pkt_feat  = torch.zeros(B, Np_max, pkt_feat_dim)
    pkt_xyz   = torch.zeros(B, Np_max, 3)
    pkt_pharm = torch.zeros(B, Np_max, N_PHARM)
    pkt_mask  = torch.zeros(B, Np_max, dtype=torch.bool)

    # ── runtime cap pocket atoms (keep nearest to ligand center) ─────────
    capped_batch = []
    for s in batch:
        P = s["pocket"]["xyz"].shape[0]
        if P > POCKET_MAX_ATOMS:
            # ligand is mean-centered (origin); pocket was shifted by lig_mean
            # so nearest = smallest |pocket_xyz|
            d_to_lig = s["pocket"]["xyz"].norm(dim=-1)
            _, idx = d_to_lig.topk(POCKET_MAX_ATOMS, largest=False)
            idx = idx.sort().values  # keep stable order
            s_new = dict(s)
            s_new["pocket"] = {k: (v[idx] if torch.is_tensor(v) else v)
                               for k, v in s["pocket"].items()}
            capped_batch.append(s_new)
        else:
            capped_batch.append(s)
    batch = capped_batch
    # recompute Np_max after capping
    Np_max = max(s["pocket"]["xyz"].shape[0] for s in batch)
    # rebuild pkt buffers (Nl_max unchanged, lig buffers fine)
    pkt_feat  = torch.zeros(B, Np_max, pkt_feat_dim)
    pkt_xyz   = torch.zeros(B, Np_max, 3)
    pkt_pharm = torch.zeros(B, Np_max, N_PHARM)
    pkt_mask  = torch.zeros(B, Np_max, dtype=torch.bool)

    for b, s in enumerate(batch):
        L = s["ligand"]["xyz"].shape[0]
        lig_xyz[b, :L]      = s["ligand"]["xyz"]
        lig_atype_oh[b, :L] = F.one_hot(s["ligand"]["atom_type"], num_classes=N_ATOM_TYPES).float()
        bt = s["ligand"]["bond_type"]
        lig_bond_oh[b, :L, :L] = F.one_hot(bt, num_classes=N_BOND_TYPES).float()
        lig_pharm[b, :L]    = s["ligand"]["pharm"]
        lig_mask[b, :L]     = True

        P = s["pocket"]["xyz"].shape[0]
        el = F.one_hot(s["pocket"]["element"], num_classes=N_ELEMENT_POCKET).float()
        rs = F.one_hot(s["pocket"]["residue"], num_classes=N_RESIDUE).float()
        bb = s["pocket"]["is_backbone"].view(-1, 1).float()
        ph = s["pocket"]["pharm"]
        feat = torch.cat([el, rs, bb, ph], dim=-1)
        pkt_feat[b, :P]  = feat
        pkt_xyz[b, :P]   = s["pocket"]["xyz"]
        pkt_pharm[b, :P] = ph
        pkt_mask[b, :P]  = True

    ligand = {
        "xyz":       lig_xyz,
        "atom_type": lig_atype_oh,
        "bond_type": lig_bond_oh,
        "pharm":     lig_pharm,
        "mask":      lig_mask,
    }
    pocket = {
        "feat":  pkt_feat,
        "xyz":   pkt_xyz,
        "pharm": pkt_pharm,
        "mask":  pkt_mask,
    }
    meta = [s["meta"] for s in batch]
    return ligand, pocket, meta
