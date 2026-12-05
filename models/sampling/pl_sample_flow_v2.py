from __future__ import annotations

import argparse
import json
import os
import pickle
import random
import sys
import time
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F


from optdiffusion.crossdock_dataset_v2 import (
    CrossDockedAtomSpace,
    collate_atomspace,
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
)
from optdiffusion.modules_v2.pocket_encoder import PocketEncoder
from optdiffusion.modules_v2.velocity_field_v2 import VelocityFieldV2


from rdkit import Chem
from rdkit.Chem import AllChem
from rdkit import RDLogger
RDLogger.DisableLog("rdApp.*")


_BOND_IDX_TO_RDKIT = {
    1: Chem.BondType.SINGLE,
    2: Chem.BondType.DOUBLE,
    3: Chem.BondType.TRIPLE,
    4: Chem.BondType.AROMATIC,
}


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_model(args) -> VelocityFieldV2:

    n_in = N_ATOM_TYPES + 1 if args.atype_mode == "absorbing" else N_ATOM_TYPES
    model = VelocityFieldV2(
        d=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        n_atom_types=N_ATOM_TYPES, n_atom_types_in=n_in,
        n_bond_types=N_BOND_TYPES, n_pharm=N_PHARM,
    )

    model.pocket_encoder = PocketEncoder(
        d=args.d_model, n_heads=args.n_heads, n_layers=6,
        n_element=N_ELEMENT_POCKET, n_residue=N_RESIDUE, n_pharm=N_PHARM,
    )
    return model


def load_ckpt(args, device) -> Tuple[VelocityFieldV2, Dict]:
    ck = torch.load(args.ckpt, map_location=device)
    train_args = ck.get("args", {})

    for key in ("d_model", "n_layers", "n_heads"):
        if key in train_args and getattr(args, key) != train_args[key]:
            print(f"[sample] overriding --{key}: cli={getattr(args, key)} → ckpt={train_args[key]}")
            setattr(args, key, train_args[key])

    if "atype_mode" in train_args and train_args["atype_mode"] != args.atype_mode:
        print(f"[sample] overriding --atype_mode: cli={args.atype_mode} → ckpt={train_args['atype_mode']}")
        args.atype_mode = train_args["atype_mode"]

    model = build_model(args).to(device)
    state = ck.get("ema") if args.use_ema and "ema" in ck else ck["model"]

    target_in = model.atom_emb.n_atom_types_in
    key = "atom_emb.atype_proj.weight"
    if key in state and state[key].shape[1] != target_in:
        w = state[key]
        if w.shape[1] < target_in:
            pad = torch.zeros(w.shape[0], target_in - w.shape[1],
                              dtype=w.dtype, device=w.device)
            state[key] = torch.cat([w, pad], dim=1).contiguous()
            print(f"[sample] expanded {key}: {w.shape[1]} → {target_in} (zero MASK col)")
        else:
            state[key] = w[:, :target_in].contiguous()
            print(f"[sample] truncated {key}: {w.shape[1]} → {target_in}")
    msg = model.load_state_dict(state, strict=False)
    if hasattr(msg, "missing_keys") and (msg.missing_keys or msg.unexpected_keys):
        print(f"[sample] load_state_dict notes: missing={msg.missing_keys[:3]}... "
              f"unexpected={msg.unexpected_keys[:3]}...")
    model.eval()
    print(f"[sample] loaded ckpt step={ck.get('step', '?')} "
          f"(weights: {'EMA' if (args.use_ema and 'ema' in ck) else 'raw'}, "
          f"atype_mode={args.atype_mode})")
    return model, train_args


def _resolve_split_test_names(args, ds: CrossDockedAtomSpace) -> List[Tuple[str, str]]:

    if args.split_file and os.path.exists(args.split_file):
        sp = torch.load(args.split_file)

        cand = None
        if isinstance(sp, dict):
            for k in ("test", "val", "valid"):
                if k in sp:
                    cand = sp[k]
                    break
        if cand is None and isinstance(sp, (list, tuple)) and len(sp) == 2:
            cand = sp[1]
        if cand is None:
            raise RuntimeError(f"cannot find a test split inside {args.split_file}")

        if len(cand) > 0 and isinstance(cand[0], (tuple, list)):
            names = [tuple(x) for x in cand]
        else:

            id2name = {v: k for k, v in ds.name2id.items()}
            names = [id2name[int(i)] for i in cand if int(i) in id2name]
        return names

    print("[sample] no --split_file given; using deterministic tail 10% as test")
    n = len(ds)
    keys = sorted(ds.name2id.keys(), key=lambda k: ds.name2id[k])
    return keys[int(0.9 * n):]


def _sample_n_atoms(args, mode: str, gt_n: Optional[int], n_dist: np.ndarray) -> int:

    if mode == "gt" and gt_n is not None:
        return int(gt_n)
    if mode == "fixed":
        return int(args.n_atoms_fixed)


    if n_dist.size == 0:
        return 24
    return int(np.random.choice(n_dist))


def _gather_n_atoms_distribution(ds: CrossDockedAtomSpace, max_records: int = 5000) -> np.ndarray:

    n = min(max_records, len(ds))
    idxs = np.random.RandomState(0).choice(len(ds), n, replace=False)
    counts = []
    for i in idxs:
        try:
            d = ds.getdata(int(i))
            counts.append(int(d["ligand"]["xyz"].shape[0]))
        except Exception:
            continue
    return np.asarray(counts, dtype=np.int64)


def _make_pocket_batch(sample: dict, device, pocket_max: int = POCKET_MAX_ATOMS) -> Dict[str, torch.Tensor]:

    pkt = sample["pocket"]
    pxyz, pel, pres, pbb, pph = pkt["xyz"], pkt["element"], pkt["residue"], pkt["is_backbone"], pkt["pharm"]


    if pxyz.shape[0] > pocket_max:
        d_to_lig = pxyz.norm(dim=-1)
        _, idx = d_to_lig.topk(pocket_max, largest=False)
        idx = idx.sort().values
        pxyz, pel, pres, pbb, pph = pxyz[idx], pel[idx], pres[idx], pbb[idx], pph[idx]

    P = pxyz.shape[0]
    el = F.one_hot(pel, num_classes=N_ELEMENT_POCKET).float()
    rs = F.one_hot(pres, num_classes=N_RESIDUE).float()
    bb = pbb.view(-1, 1).float()
    feat = torch.cat([el, rs, bb, pph], dim=-1)

    return {
        "feat":  feat.unsqueeze(0).to(device),
        "xyz":   pxyz.unsqueeze(0).to(device),
        "pharm": pph.unsqueeze(0).to(device),
        "mask":  torch.ones(1, P, dtype=torch.bool, device=device),
    }


@torch.no_grad()
def sample_for_pocket(
    model: VelocityFieldV2,
    fm: AtomSpaceFlowMatching,
    pocket_b1: Dict[str, torch.Tensor],
    Nl_list: List[int],
    n_steps: int,
    solver: str,
    sigma_init: float,
    device,
    traj_cfg: Optional[dict] = None,
) -> List[Dict[str, torch.Tensor]]:

    B = len(Nl_list)
    Nl_max = max(Nl_list)
    K_a, K_b = N_ATOM_TYPES, N_BOND_TYPES


    pocket = {k: v.expand(B, *v.shape[1:]).contiguous() for k, v in pocket_b1.items()}


    mask_l = torch.zeros(B, Nl_max, dtype=torch.bool, device=device)
    for b, n in enumerate(Nl_list):
        mask_l[b, :n] = True

    if fm.atype_mode == "absorbing":
        out_batch = _sample_absorbing_with_mask(
            fm, model, pocket, mask_l, Nl_max, n_steps, solver,
            K_a, K_b, N_PHARM, sigma_init, device, traj_cfg=traj_cfg,
        )
    else:

        out_batch = fm.sample(
            model, pocket, Nl=Nl_max, n_steps=n_steps, solver=solver,
            K_a=K_a, K_b=K_b, n_pharm=N_PHARM, sigma_init=sigma_init, device=device,
        )

    atype_idx = out_batch["atom_type"]
    bond_idx  = out_batch["bond_type"]
    x_xyz     = out_batch["xyz"]


    bond_idx = torch.minimum(bond_idx, bond_idx.transpose(1, 2))
    diag = torch.eye(Nl_max, dtype=torch.bool, device=device).unsqueeze(0).expand(B, -1, -1)
    bond_idx = bond_idx.masked_fill(diag, 0)

    out: List[Dict[str, torch.Tensor]] = []
    for b, n in enumerate(Nl_list):
        out.append({
            "xyz":       x_xyz[b, :n].cpu(),
            "atom_type": atype_idx[b, :n].cpu(),
            "bond_type": bond_idx[b, :n, :n].cpu(),
        })
    return out


@torch.no_grad()
def _sample_absorbing_with_mask(
    fm: AtomSpaceFlowMatching,
    model: VelocityFieldV2,
    pocket: Dict[str, torch.Tensor],
    mask_l: torch.Tensor,
    Nl_max: int,
    n_steps: int,
    solver: str,
    K_a: int,
    K_b: int,
    n_pharm: int,
    sigma_init: float,
    device,
    traj_cfg: Optional[dict] = None,
) -> Dict[str, torch.Tensor]:

    B = mask_l.shape[0]
    K_a_in = K_a + 1
    MASK_IDX = K_a
    row_N = mask_l.sum(-1)

    state_idx = torch.full((B, Nl_max), MASK_IDX, dtype=torch.long, device=device)


    state_idx.masked_fill_(~mask_l, 0)

    x_xyz = torch.randn(B, Nl_max, 3, device=device) * sigma_init
    x_xyz = x_xyz * mask_l.unsqueeze(-1).float()
    lig_pharm = torch.zeros(B, Nl_max, n_pharm, device=device)
    lig_pharm[..., -1] = 1.0
    pocket_b1_mask = pocket["mask"]

    dt = 1.0 / n_steps
    last_p_pred_bond = None


    snap_map = {}
    if traj_cfg:
        os.makedirs(traj_cfg["out_dir"], exist_ok=True)
        for tt in traj_cfg.get("ts", []):
            if tt >= 1.0:
                continue
            si = min(range(n_steps), key=lambda s: abs(s / n_steps - tt))

            if si in snap_map:
                print(f'[traj] Times {tt} and {snap_map[si]} map to step {si} with n_steps={n_steps}; skipping t={tt}.')
            snap_map.setdefault(si, tt)

    for i in range(n_steps):
        t = i / n_steps
        t_next = min(t + dt, 1.0)
        t_vec = torch.full((B,), t, device=device)

        atype_t_oh = F.one_hot(state_idx, K_a_in).float()
        ligand_t = {
            "xyz":       x_xyz,
            "atom_type": atype_t_oh,
            "pharm":     lig_pharm,
            "mask":      mask_l,
        }
        v_pred, p_pred_atype, p_pred_bond, _ = model(ligand_t, pocket, t_vec)
        last_p_pred_bond = p_pred_bond


        if i in snap_map:
            _snap_traj(traj_cfg, snap_map[i], x_xyz, state_idx,
                       p_pred_bond, mask_l, MASK_IDX)


            _snap_x1pred(traj_cfg, snap_map[i], x_xyz, v_pred,
                         p_pred_atype, p_pred_bond, mask_l)

        if solver == "heun":
            x_mid = x_xyz + dt * v_pred
            v_mid, _, _, _ = model(
                {**ligand_t, "xyz": x_mid}, pocket,
                torch.full((B,), t_next, device=device),
            )
            x_xyz = x_xyz + dt * 0.5 * (v_pred + v_mid)
        else:
            x_xyz = x_xyz + dt * v_pred
        x_xyz = x_xyz * mask_l.unsqueeze(-1).float()


        target_unmasked = (t_next * row_N.float()).round().long()

        is_masked = (state_idx == MASK_IDX) & mask_l
        currently_unmasked = mask_l.sum(-1) - is_masked.sum(-1)
        n_to_unmask = (target_unmasked - currently_unmasked).clamp(min=0)

        if (n_to_unmask > 0).any():
            prob = F.softmax(p_pred_atype.float(), dim=-1)
            max_conf, predicted_idx = prob.max(-1)
            score = max_conf.masked_fill(~is_masked, float("-inf"))
            k_max = int(n_to_unmask.max().item())
            top_conf, top_pos = score.topk(k_max, dim=-1)
            picked_pred = predicted_idx.gather(-1, top_pos)
            row_thresh = n_to_unmask.unsqueeze(-1)
            col_idx = torch.arange(k_max, device=device).unsqueeze(0).expand(B, -1)
            keep = (col_idx < row_thresh) & torch.isfinite(top_conf)
            if keep.any():
                batch_idx = torch.arange(B, device=device).unsqueeze(-1).expand(-1, k_max)
                new_state = state_idx.clone()
                new_state[batch_idx[keep], top_pos[keep]] = picked_pred[keep]
                state_idx = new_state


    still_masked = (state_idx == MASK_IDX) & mask_l
    if still_masked.any():
        atype_t_oh = F.one_hot(state_idx, K_a_in).float()
        ligand_t = {
            "xyz":       x_xyz,
            "atom_type": atype_t_oh,
            "pharm":     lig_pharm,
            "mask":      mask_l,
        }
        _, p_pred_atype, p_pred_bond, _ = model(
            ligand_t, pocket, torch.ones(B, device=device)
        )
        last_p_pred_bond = p_pred_bond
        predicted_idx = F.softmax(p_pred_atype.float(), dim=-1).argmax(-1)
        state_idx = torch.where(still_masked, predicted_idx, state_idx)

    bond_idx = F.softmax(last_p_pred_bond.float(), dim=-1).argmax(-1)

    if traj_cfg and any(tt >= 1.0 for tt in traj_cfg.get("ts", [])):
        _snap_traj(traj_cfg, 1.0, x_xyz, state_idx,
                   last_p_pred_bond, mask_l, MASK_IDX)

        _snap_x1_final(traj_cfg, x_xyz, state_idx, bond_idx, mask_l, MASK_IDX)

    return {
        "xyz":       x_xyz,
        "atom_type": state_idx,
        "bond_type": bond_idx,
    }


def assemble_mol(
    xyz: torch.Tensor,
    atom_type: torch.Tensor,
    bond_type: torch.Tensor,
) -> Optional[Chem.Mol]:

    N = xyz.shape[0]
    if N <= 1:
        return None
    rw = Chem.RWMol()
    for i in range(N):
        sym = ATOM_TYPES[int(atom_type[i])]
        if sym == "Other":
            sym = "C"
        a = Chem.Atom(sym)
        rw.AddAtom(a)

    for i in range(N):
        for j in range(i + 1, N):
            bt = int(bond_type[i, j])
            rd_bt = _BOND_IDX_TO_RDKIT.get(bt)
            if rd_bt is None:
                continue
            try:
                rw.AddBond(i, j, rd_bt)
            except Exception:
                continue

    conf = Chem.Conformer(N)
    for i in range(N):
        x, y, z = float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])
        conf.SetAtomPosition(i, (x, y, z))
    rw.AddConformer(conf, assignId=True)

    mol = rw.GetMol()

    try:
        Chem.SanitizeMol(mol)
    except Exception:
        pass
    return mol


def write_sdf(mol: Chem.Mol, path: str) -> None:
    w = Chem.SDWriter(path)
    try:
        w.write(mol)
    finally:
        w.close()


MASK_PLACEHOLDER = "He"


def assemble_traj_mol(xyz, atom_type, bond_type, mask_idx):

    N = int(xyz.shape[0])
    if N < 1:
        return None
    rw = Chem.RWMol()
    is_mask = []
    for i in range(N):
        k = int(atom_type[i])
        if k == mask_idx:
            sym, m = MASK_PLACEHOLDER, True
        else:
            sym = ATOM_TYPES[k]
            sym = "C" if sym == "Other" else sym
            m = False
        is_mask.append(m)
        rw.AddAtom(Chem.Atom(sym))

    if bond_type is not None:
        for i in range(N):
            for j in range(i + 1, N):
                if is_mask[i] or is_mask[j]:
                    continue
                rd_bt = _BOND_IDX_TO_RDKIT.get(int(bond_type[i, j]))
                if rd_bt is None:
                    continue
                try:
                    rw.AddBond(i, j, rd_bt)
                except Exception:
                    continue

    conf = Chem.Conformer(N)
    for i in range(N):
        conf.SetAtomPosition(i, (float(xyz[i, 0]), float(xyz[i, 1]), float(xyz[i, 2])))
    rw.AddConformer(conf, assignId=True)
    return rw.GetMol()


def write_sdf_raw(mol: Chem.Mol, path: str) -> None:

    with open(path, "w") as f:
        f.write(Chem.MolToMolBlock(mol, kekulize=False))
        f.write("$$$$\n")


def _snap_traj(cfg, t, x_xyz, state_idx, p_bond, mask_l, mask_idx):

    r = int(cfg.get("row", 0))
    n = int(mask_l[r].sum().item())
    if n < 1:
        return
    bond = None
    if p_bond is not None:
        b = F.softmax(p_bond[r].float(), dim=-1).argmax(-1)
        bond = torch.minimum(b, b.t())[:n, :n].cpu()
    mol = assemble_traj_mol(x_xyz[r, :n].detach().cpu(),
                            state_idx[r, :n].detach().cpu(), bond, mask_idx)
    if mol is None:
        return
    path = os.path.join(cfg["out_dir"], f"traj_t{int(round(t * 100)):03d}.sdf")
    write_sdf_raw(mol, path)
    n_mask = int((state_idx[r, :n] == mask_idx).sum().item())
    print(f"[traj] t={t:.2f}  原子 {n}（其中 MASK {n_mask}）→ {path}")


def _snap_x1_final(cfg, x_xyz, state_idx, bond_idx, mask_l, mask_idx):

    rows = cfg.get("rows")
    if rows == "all":
        rows = list(range(int(mask_l.shape[0])))
    elif rows is None:
        rows = [int(cfg.get("row", 0))]
    else:
        rows = [int(x) for x in rows]

    n_written = n_leftover = 0
    for r in rows:
        n = int(mask_l[r].sum().item())
        if n < 1:
            continue
        st = state_idx[r, :n].detach().cpu()
        if bool((st == mask_idx).any()):
            n_leftover += 1
        mol = assemble_traj_mol(x_xyz[r, :n].detach().cpu(), st,
                                bond_idx[r, :n, :n].detach().cpu(), mask_idx)
        if mol is None:
            continue
        suffix = f"_r{r:03d}" if len(rows) > 1 else ""
        write_sdf_raw(mol, os.path.join(
            cfg["out_dir"], f"traj_t100_x1pred{suffix}.sdf"))
        n_written += 1
    msg = f"[traj] t=1.00  x1_pred(终态) 导出 {n_written}/{len(rows)} 行 → {cfg['out_dir']}"
    if n_leftover:
        msg += f'; rows containing MASK atoms: {n_leftover}'
    print(msg)


def _snap_x1pred(cfg, t, x_xyz, v_pred, p_atype, p_bond, mask_l, sigma_min=1e-4):


    rows = cfg.get("rows")
    if rows == "all":
        rows = list(range(int(mask_l.shape[0])))
    elif rows is None:
        rows = [int(cfg.get("row", 0))]
    else:
        rows = [int(x) for x in rows]

    n_written = 0
    for r in rows:
        n = int(mask_l[r].sum().item())
        if n < 1:
            continue
        x1 = (x_xyz[r, :n] + (1.0 - float(t)) * v_pred[r, :n]).detach().cpu()
        atype = p_atype[r, :n].float().argmax(-1).detach().cpu()

        bond = None
        if p_bond is not None:
            b = F.softmax(p_bond[r].float(), dim=-1).argmax(-1)
            bond = torch.minimum(b, b.t())[:n, :n].cpu()

        mol = assemble_traj_mol(x1, atype, bond, mask_idx=-1)
        if mol is None:
            continue
        suffix = f"_r{r:03d}" if len(rows) > 1 else ""
        path = os.path.join(cfg["out_dir"],
                            f"traj_t{int(round(t * 100)):03d}_x1pred{suffix}.sdf")
        write_sdf_raw(mol, path)
        n_written += 1
        if len(rows) == 1:
            print(f"[traj] t={t:.2f}  x1_pred 原子 {n}（MASK 0，按定义全解掩码）→ {path}")
    if len(rows) > 1:
        print(f"[traj] t={t:.2f}  x1_pred 导出 {n_written}/{len(rows)} 行 → {cfg['out_dir']}")


def main() -> None:
    ap = argparse.ArgumentParser(description="CovaGen-3D-v2 atom-space FM sampling")


    ap.add_argument("--ckpt",       required=True, help="trained checkpoint (.pt)")
    ap.add_argument("--data_dir",   required=True, help="parent of crossdocked_pocket10/")
    ap.add_argument("--save_path",  required=True, help="LMDB cache dir (matches training)")
    ap.add_argument("--out_dir",    required=True, help="where SDFs go")
    ap.add_argument("--split_file", type=str, default="",
                    help="split_by_name pt: dict{'test': ...} or (train,test) tuple. "
                         "If empty → uses deterministic tail 10% of dataset.")


    ap.add_argument("--d_model",  type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--n_heads",  type=int, default=8)


    ap.add_argument("--n_pockets",    type=int, default=100, help="number of test pockets to sample")
    ap.add_argument("--n_per_pocket", type=int, default=10,  help="molecules per pocket")
    ap.add_argument("--batch_within_pocket", type=int, default=10,
                    help="how many mols to sample in parallel for one pocket")
    ap.add_argument("--shuffle_pockets", action="store_true",
                    help="shuffle test pockets before truncation")


    ap.add_argument("--n_steps",    type=int,   default=50)
    ap.add_argument("--solver",     type=str,   default="heun", choices=["euler", "heun"])

    ap.add_argument("--save_traj", type=str, default=None,
                    help='Output directory for sampling-trajectory snapshots.')
    ap.add_argument("--traj_ts", type=str, default="0,0.25,0.5,0.75,1.0",
                    help='Comma-separated trajectory times in [0, 1].')
    ap.add_argument("--traj_row", type=int, default=0,
                    help='Zero-based sample index for trajectory export.')
    ap.add_argument("--sigma_init", type=float, default=1.0)
    ap.add_argument("--sigma_min",  type=float, default=1e-4)


    ap.add_argument("--n_atoms_mode", type=str, default="sample",
                    choices=["sample", "gt", "fixed"],
                    help="sample: from empirical dist; gt: use test ligand's true N; fixed: use --n_atoms_fixed")
    ap.add_argument("--n_atoms_fixed", type=int, default=24)
    ap.add_argument("--n_atoms_min",   type=int, default=8)
    ap.add_argument("--n_atoms_max",   type=int, default=48,
                    help="hard cap to avoid OOM on the bond pairwise tensor")


    ap.add_argument("--atype_mode", type=str, default="absorbing",
                    choices=["absorbing", "hard", "soft"],
                    help="default 'absorbing'; overridden by ckpt['args']['atype_mode'] when present.")


    ap.add_argument("--use_ema",  action="store_true", default=True,
                    help="prefer EMA weights from checkpoint")
    ap.add_argument("--no_ema",   dest="use_ema", action="store_false")
    ap.add_argument("--device",   type=str, default="cuda:0")
    ap.add_argument("--seed",     type=int, default=42)
    ap.add_argument("--dry_run",  action="store_true",
                    help="load + 1 pocket smoke test, no SDF written")

    args = ap.parse_args()
    set_seed(args.seed)
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    print(f"[sample] device={device}, ckpt={args.ckpt}")


    model, train_args = load_ckpt(args, device)


    fm = AtomSpaceFlowMatching(
        sigma_min=args.sigma_min,
        use_per_sample_ot=False,
        use_soft_atype=True,
    )


    print("[sample] opening LMDB...")
    ds = CrossDockedAtomSpace(raw_path=args.data_dir, save_path=args.save_path)
    ds._connect_db()
    print(f"[sample] dataset size: {len(ds)}")

    test_names = _resolve_split_test_names(args, ds)
    print(f"[sample] test split size: {len(test_names)}")
    if args.shuffle_pockets:
        rng = random.Random(args.seed)
        rng.shuffle(test_names)
    test_names = test_names[: args.n_pockets]


    n_dist = np.array([], dtype=np.int64)
    if args.n_atoms_mode == "sample":
        n_dist = _gather_n_atoms_distribution(ds)

        n_dist = n_dist[(n_dist >= args.n_atoms_min) & (n_dist <= args.n_atoms_max)]
        print(f"[sample] N_l empirical: mean={n_dist.mean():.1f} std={n_dist.std():.1f} "
              f"(after clip to [{args.n_atoms_min}, {args.n_atoms_max}])")


    os.makedirs(args.out_dir, exist_ok=True)
    summary = {
        "ckpt": args.ckpt,
        "n_pockets": len(test_names),
        "n_per_pocket": args.n_per_pocket,
        "n_steps": args.n_steps,
        "solver": args.solver,
        "n_atoms_mode": args.n_atoms_mode,
        "per_pocket": [],
    }

    t_all = time.time()
    for p_idx, names in enumerate(test_names):
        pocket_fn, ligand_fn = names
        ds_idx = ds.name2id.get(tuple(names))
        if ds_idx is None:
            print(f"[sample] WARN: ({pocket_fn}, {ligand_fn}) not in name2id; skip")
            continue
        try:
            d = ds.getdata(int(ds_idx))
        except Exception as e:
            print(f"[sample] failed to read pocket {pocket_fn}: {e}; skip")
            continue
        gt_n = int(d["ligand"]["xyz"].shape[0])
        pocket_b1 = _make_pocket_batch(d, device)


        Nl_list_full = []
        for _ in range(args.n_per_pocket):
            n_l = _sample_n_atoms(args, args.n_atoms_mode, gt_n, n_dist)
            n_l = max(args.n_atoms_min, min(args.n_atoms_max, int(n_l)))
            Nl_list_full.append(n_l)


        _traj_cfg = None
        if args.save_traj and p_idx == 0:
            _traj_cfg = {
                "ts": [float(x) for x in args.traj_ts.split(",") if x.strip()],
                "out_dir": args.save_traj,
                "row": args.traj_row,
            }


        out_pocket: List[Dict[str, torch.Tensor]] = []
        for b0 in range(0, args.n_per_pocket, args.batch_within_pocket):
            sub = Nl_list_full[b0: b0 + args.batch_within_pocket]
            _tc = _traj_cfg if b0 == 0 else None
            try:
                samples = sample_for_pocket(
                    model, fm, pocket_b1, sub,
                    n_steps=args.n_steps, solver=args.solver,
                    sigma_init=args.sigma_init, device=device,
                    traj_cfg=_tc,
                )
            except torch.cuda.OutOfMemoryError:

                print(f"[sample] OOM at pocket {p_idx}, retry with batch=1")
                torch.cuda.empty_cache()
                samples = []
                for n_l in sub:
                    samples.extend(
                        sample_for_pocket(
                            model, fm, pocket_b1, [n_l],
                            n_steps=args.n_steps, solver=args.solver,
                            sigma_init=args.sigma_init, device=device,
                        )
                    )
            out_pocket.extend(samples)


        pocket_id = pocket_fn.replace("/", "_").replace(".pdb", "")
        out_pocket_dir = os.path.join(args.out_dir, pocket_id)
        os.makedirs(out_pocket_dir, exist_ok=True)

        n_valid = 0
        n_sanitize = 0
        per_mol_meta = []
        for j, s in enumerate(out_pocket):
            mol = assemble_mol(s["xyz"], s["atom_type"], s["bond_type"])
            if mol is None:
                per_mol_meta.append({"idx": j, "ok": False, "reason": "empty"})
                continue
            n_valid += 1
            try:
                mol_clean = Chem.Mol(mol)
                Chem.SanitizeMol(mol_clean)
                n_sanitize += 1
                sanitized = True
            except Exception as e:
                sanitized = False

            if not args.dry_run:
                write_sdf(mol, os.path.join(out_pocket_dir, f"mol_{j:03d}.sdf"))
            per_mol_meta.append({
                "idx": j,
                "ok": True,
                "n_atoms": int(s["xyz"].shape[0]),
                "sanitized": sanitized,
                "atom_type": s["atom_type"].tolist(),
            })

        pmeta = {
            "pocket_fn": pocket_fn,
            "ligand_fn": ligand_fn,
            "gt_n_atoms": gt_n,
            "n_generated": len(out_pocket),
            "n_assemble_ok": n_valid,
            "n_sanitize_ok": n_sanitize,
            "Nl_used": Nl_list_full,
            "mols": per_mol_meta,
        }
        if not args.dry_run:
            with open(os.path.join(out_pocket_dir, "meta.json"), "w") as f:
                json.dump(pmeta, f, indent=2)
        summary["per_pocket"].append({
            k: pmeta[k] for k in ("pocket_fn", "ligand_fn", "gt_n_atoms",
                                  "n_generated", "n_assemble_ok", "n_sanitize_ok")
        })
        elapsed = time.time() - t_all
        print(f"[sample] [{p_idx+1}/{len(test_names)}] {pocket_id} "
              f"  gen={len(out_pocket)}  ok={n_valid}  sani={n_sanitize}  "
              f"elapsed={elapsed:.1f}s")

        if args.dry_run:
            print("[sample] --dry_run: stopping after first pocket")
            break


    if not args.dry_run:
        with open(os.path.join(args.out_dir, "summary.json"), "w") as f:
            json.dump(summary, f, indent=2)
    total_gen = sum(p["n_generated"] for p in summary["per_pocket"])
    total_ok  = sum(p["n_assemble_ok"] for p in summary["per_pocket"])
    total_san = sum(p["n_sanitize_ok"] for p in summary["per_pocket"])
    print(f"\n[sample] DONE in {time.time()-t_all:.1f}s")
    print(f"  pockets processed : {len(summary['per_pocket'])}")
    print(f"  mols generated    : {total_gen}")
    print(f"  assemble ok       : {total_ok} ({100*total_ok/max(1,total_gen):.1f}%)")
    print(f"  rdkit sanitize ok : {total_san} ({100*total_san/max(1,total_gen):.1f}%)")


if __name__ == "__main__":
    main()
