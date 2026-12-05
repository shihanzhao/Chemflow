#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Fixed-core flow-matching sampling."""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import BRICS

from optdiffusion import run_benchmark as RB
from optdiffusion.ligand_features import ATOM_TYPES, N_ATOM_TYPES, N_PHARM

_SYM2IDX = {s: i for i, s in enumerate(ATOM_TYPES)}
_OTHER_IDX = _SYM2IDX["Other"]
_PT = Chem.GetPeriodicTable()

_RCOV = torch.tensor(
    [_PT.GetRcovalent(6 if s == "Other" else _PT.GetAtomicNumber(s)) for s in ATOM_TYPES]
    + [_PT.GetRcovalent(6)],
    dtype=torch.float32)

_ANCHOR: Optional[dict] = None
_STATS: List[dict] = []
_SPEC: Optional[dict] = None


def pick_brics_fragment(*a, **kw):
    raise RuntimeError(
        'Use pick_brics_fragments(); returns List[List[int]].')


def brics_atom_components(mol: Chem.Mol) -> List[List[int]]:

    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    if not heavy:
        raise RuntimeError("参考配体没有重原子")

    bidx = []
    for a1, a2 in (b for b, _ in BRICS.FindBRICSBonds(mol)):
        b = mol.GetBondBetweenAtoms(int(a1), int(a2))
        if b is not None:
            bidx.append(b.GetIdx())

    if not bidx:
        raise RuntimeError(
            f'No BRICS bonds in reference ligand ({len(heavy)} heavy atoms).')
    broken = Chem.FragmentOnBonds(mol, sorted(set(bidx)), addDummies=False)
    frags = Chem.GetMolFrags(broken, asMols=False)

    return [sorted(i for i in f if i in heavy) for f in frags]


def pick_brics_fragments(mol: Chem.Mol, min_atoms: int, which: str,
                         max_atoms: int = 0, n_frags: int = 1) -> List[List[int]]:

    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    cand = brics_atom_components(mol)
    sizes = sorted((len(c) for c in cand), reverse=True)
    cand = [c for c in cand if len(c) >= min_atoms]
    if max_atoms > 0:
        cand = [c for c in cand if len(c) <= max_atoms]
    if len(cand) < n_frags:
        raise RuntimeError(
            f"Insufficient BRICS fragments: min_atoms={min_atoms}, max_atoms={max_atoms or 'inf'}, found={len(cand)}, required={n_frags}, sizes={sizes}.")
    cand.sort(key=len, reverse=True)
    picks = cand[:n_frags] if which == "largest" else cand[-n_frags:]


    union = set()
    for p in picks:
        union |= set(p)
    if len(union) != sum(len(p) for p in picks):
        raise RuntimeError('Selected BRICS fragments contain overlapping atoms.')
    if len(union) == len(heavy):
        raise RuntimeError(
            f'All {len(heavy)} heavy atoms are anchored; no free atoms remain.')
    return picks


def build_anchor(ref_mol: Chem.Mol, ref_centroid: torch.Tensor,
                 min_atoms: int, which: str,
                 max_atoms: int = 0, n_frags: int = 1) -> dict:
    conf = ref_mol.GetConformer()
    pos_all = torch.from_numpy(conf.GetPositions().astype("float32"))
    if pos_all.shape[0] != ref_mol.GetNumAtoms():
        raise RuntimeError("构象原子数与 Mol 原子数不一致")

    picks = pick_brics_fragments(ref_mol, min_atoms, which, max_atoms, n_frags)
    frag_idx = [i for p in picks for i in p]
    frag_bounds, _off = [], 0
    for p in picks:
        frag_bounds.append((_off, _off + len(p)))
        _off += len(p)
    xyz = pos_all[frag_idx] - ref_centroid.view(1, 3)

    atype, n_other = [], 0
    for i in frag_idx:
        sym = ref_mol.GetAtomWithIdx(int(i)).GetSymbol()
        atype.append(_SYM2IDX.get(sym, _OTHER_IDX))
        if sym not in _SYM2IDX:
            n_other += 1
    atype = torch.tensor(atype, dtype=torch.long)


    fset = set(frag_idx)
    iface_local = []
    for li, i in enumerate(frag_idx):
        for nb in ref_mol.GetAtomWithIdx(int(i)).GetNeighbors():
            if nb.GetAtomicNum() > 1 and nb.GetIdx() not in fset:
                iface_local.append(li)
                break
    if not iface_local:
        raise RuntimeError(
            'Anchor fragments have no external attachment sites.')

    if not torch.isfinite(xyz).all():
        raise RuntimeError("锚定坐标含 NaN/Inf")
    if bool((atype >= N_ATOM_TYPES).any()):
        raise RuntimeError("锚定原子类型越界（不得等于 MASK_IDX）")

    _smis = []
    for p in picks:
        try:
            _smis.append(Chem.MolFragmentToSmiles(ref_mol, atomsToUse=[int(i) for i in p]))
        except Exception:
            _smis.append("?")
    smi = ".".join(_smis)

    return {"ref_idx": [int(i) for i in frag_idx], "xyz": xyz, "atype": atype,
            "k": len(frag_idx), "smiles": smi, "n_other": n_other,
            "n_frags": len(picks), "frag_sizes": [len(p) for p in picks],
            "frag_bounds": frag_bounds,
            "iface": sorted(set(iface_local))}


def pocket_id_from_path(pdb_path) -> str:

    b = os.path.basename(str(pdb_path))
    for suf in ("_pocket.pdb", ".pdb"):
        if b.endswith(suf):
            return b[: -len(suf)]
    raise RuntimeError(f'Invalid pocket filename: {b!r}; expected <id>_pocket.pdb.')


def build_anchor_from_spec(entry: dict, ref_centroid: torch.Tensor,
                           pid: str) -> dict:

    frags = entry.get("frags")
    if not frags:
        raise RuntimeError(f'Pocket {pid} has no anchor fragments.')

    xyz_rows, atype, iface, bounds = [], [], [], []
    n_other, off = 0, 0
    for fi, fr in enumerate(frags):
        els, xs = fr.get("elements"), fr.get("xyz")
        if not els or not xs:
            raise RuntimeError(f'Pocket {pid}, fragment {fi}: missing elements or xyz.')
        if len(els) != len(xs):
            raise RuntimeError(
                f'Pocket {pid}, fragment {fi}: elements ({len(els)}) and xyz ({len(xs)}) lengths differ.')
        for sym, p in zip(els, xs):
            if len(p) != 3:
                raise RuntimeError(f'Pocket {pid}, fragment {fi}: invalid 3D coordinate {p!r}.')
            xyz_rows.append([float(v) for v in p])
            atype.append(_SYM2IDX.get(sym, _OTHER_IDX))
            if sym not in _SYM2IDX:
                n_other += 1
        for li in fr.get("iface_local", []):
            if not (0 <= int(li) < len(els)):
                raise RuntimeError(
                    f'Pocket {pid}, fragment {fi}: interface index {li} outside {len(els)} atoms.')
            iface.append(off + int(li))
        bounds.append((off, off + len(els)))
        off += len(els)

    if not iface:
        raise RuntimeError(
            f'Pocket {pid} has no attachment sites.')

    xyz = torch.tensor(xyz_rows, dtype=torch.float32) - ref_centroid.view(1, 3)
    if not torch.isfinite(xyz).all():
        raise RuntimeError(f'Pocket {pid} has non-finite anchor coordinates.')
    atype_t = torch.tensor(atype, dtype=torch.long)
    if bool((atype_t >= N_ATOM_TYPES).any()):
        raise RuntimeError(f'Pocket {pid} has invalid anchor atom types.')

    rmax = float(xyz.norm(dim=-1).max().item())
    if rmax > 60.0:
        raise RuntimeError(
            f'Pocket {pid}: maximum centered anchor distance is {rmax:.1f} A; check coordinate space.')

    smi = ".".join(str(fr.get("smiles", "?")) for fr in frags)
    return {"ref_idx": [], "xyz": xyz, "atype": atype_t, "k": len(atype),
            "smiles": smi, "n_other": n_other, "n_frags": len(frags),
            "frag_sizes": [b - a for a, b in bounds], "frag_bounds": bounds,
            "iface": sorted(set(iface)),
            "spec_src": entry.get("src_id", ""), "spec_pid": pid}


def load_spec(path: str) -> dict:
    with io.open(path, encoding="utf-8") as fh:
        sp = json.load(fh)
    if sp.get("spec_version") != 1:
        raise SystemExit(f"[fatal] Unsupported spec_version={sp.get('spec_version')!r}; expected 1.")
    if sp.get("coord_space") != "real":
        raise SystemExit(
            f"[fatal] Unsupported coord_space={sp.get('coord_space')!r}; expected real.")
    pk = sp.get("pockets")
    if not isinstance(pk, dict) or not pk:
        raise SystemExit("[fatal] spec 里没有 pockets，或不是字典")
    print(f"[anchor] 读入锚定规格 {path}  {len(pk)} 个口袋", flush=True)
    return sp


def repel_free_atoms(x: torch.Tensor, mask_l: torch.Tensor, state_idx: torch.Tensor,
                     k: int, r_anchor: torch.Tensor, iface_mask: torch.Tensor,
                     margin: float, iters: int) -> Tuple[torch.Tensor, int, float]:

    B, N, _ = x.shape
    dev = x.device
    free = mask_l.clone()
    free[:, :k] = False

    r_free = _RCOV.to(dev)[state_idx.clamp(max=N_ATOM_TYPES)]
    thr = r_free.unsqueeze(-1) + r_anchor.view(1, 1, k) + margin
    thr = thr.masked_fill(iface_mask.view(1, 1, k), -1.0)

    n_push, max_disp = 0, 0.0
    for _ in range(max(iters, 1)):
        d = torch.cdist(x, x[:, :k])
        viol = (thr - d).masked_fill(~free.unsqueeze(-1), -1e9)
        best, jbest = viol.max(-1)
        act = best > 0
        if not bool(act.any()):
            break
        aj = torch.gather(x[:, :k], 1, jbest.unsqueeze(-1).expand(B, N, 3))
        vec = x - aj
        nrm = vec.norm(dim=-1, keepdim=True)
        deg = nrm.squeeze(-1) < 1e-8
        if bool(deg.any()):
            vec = torch.where(deg.unsqueeze(-1), torch.randn_like(vec), vec)
            nrm = vec.norm(dim=-1, keepdim=True)
        target = torch.gather(thr, 2, jbest.unsqueeze(-1))
        newx = aj + vec / nrm.clamp_min(1e-8) * target
        disp = (newx - x).norm(dim=-1)
        max_disp = max(max_disp, float((disp * act).max().item()))
        n_push += int(act.sum().item())
        x = torch.where(act.unsqueeze(-1), newx, x)
        x = x * mask_l.unsqueeze(-1).float()
    return x, n_push, max_disp


@torch.no_grad()
def sample_anchored(model, pocket_b1, Nl_list, n_steps, solver, sigma_init,
                    device, anchor: dict, repel_margin: float = 0.0,
                    repel_iters: int = 3):

    B, Nl_max = len(Nl_list), max(Nl_list)
    K_a, MASK_IDX = N_ATOM_TYPES, N_ATOM_TYPES
    K_a_in = K_a + 1
    k = anchor["k"]

    if n_steps < 1 or solver not in ("euler", "heun"):
        raise ValueError("n_steps must be positive; solver must be euler or heun")

    if k >= min(Nl_list):
        raise RuntimeError(
            f'Anchor count {k} is not smaller than the minimum ligand atom count {min(Nl_list)}.')

    pocket = {kk: v.expand(B, *v.shape[1:]).contiguous() for kk, v in pocket_b1.items()}

    mask_l = torch.zeros(B, Nl_max, dtype=torch.bool, device=device)
    for b, n in enumerate(Nl_list):
        mask_l[b, :n] = True
    row_N = mask_l.sum(-1)

    a_xyz = anchor["xyz"].to(device).unsqueeze(0).expand(B, -1, -1).contiguous()
    a_typ = anchor["atype"].to(device).unsqueeze(0).expand(B, -1).contiguous()
    sl = slice(0, k)


    do_repel = repel_margin > 0.0
    r_anchor = _RCOV.to(device)[anchor["atype"].to(device)]
    iface_mask = torch.zeros(k, dtype=torch.bool, device=device)
    iface_mask[torch.tensor(anchor["iface"], dtype=torch.long, device=device)] = True
    if do_repel and bool(iface_mask.all()):
        raise RuntimeError('All anchor atoms are attachment sites; no repulsion targets remain.')

    state_idx = torch.full((B, Nl_max), MASK_IDX, dtype=torch.long, device=device)
    state_idx.masked_fill_(~mask_l, 0)
    state_idx[:, sl] = a_typ

    x_xyz = torch.randn(B, Nl_max, 3, device=device) * sigma_init
    x_xyz = x_xyz * mask_l.unsqueeze(-1).float()
    x_xyz[:, sl] = a_xyz

    lig_pharm = torch.zeros(B, Nl_max, N_PHARM, device=device)
    lig_pharm[..., -1] = 1.0

    dt = 1.0 / n_steps
    last_bond, n_unmask_events, first_unmask_step = None, 0, None
    n_push_tot, max_push_disp, n_steps_pushed = 0, 0.0, 0

    for i in range(n_steps):
        t, t_next = i / n_steps, min(i / n_steps + dt, 1.0)
        t_vec = torch.full((B,), t, device=device)
        ligand_t = {"xyz": x_xyz,
                    "atom_type": F.one_hot(state_idx, K_a_in).float(),
                    "pharm": lig_pharm, "mask": mask_l}

        v_pred, p_atype, p_bond, _ = model(ligand_t, pocket, t_vec)
        last_bond = p_bond

        if solver == "heun":
            x_mid = x_xyz + dt * v_pred
            x_mid = x_mid * mask_l.unsqueeze(-1).float()
            x_mid[:, sl] = a_xyz
            v_mid, _, _, _ = model({**ligand_t, "xyz": x_mid}, pocket,
                                   torch.full((B,), t_next, device=device))
            x_xyz = x_xyz + dt * 0.5 * (v_pred + v_mid)
        else:
            x_xyz = x_xyz + dt * v_pred
        x_xyz = x_xyz * mask_l.unsqueeze(-1).float()
        x_xyz[:, sl] = a_xyz

        if do_repel:
            x_xyz, npush, mdisp = repel_free_atoms(
                x_xyz, mask_l, state_idx, k, r_anchor, iface_mask,
                repel_margin, repel_iters)
            x_xyz[:, sl] = a_xyz
            if npush:
                n_push_tot += npush
                n_steps_pushed += 1
                max_push_disp = max(max_push_disp, mdisp)


        target_unmasked = (t_next * (row_N - k).float()).round().long() + k
        is_masked = (state_idx == MASK_IDX) & mask_l
        n_to_unmask = (target_unmasked - (row_N - is_masked.sum(-1))).clamp(min=0)

        if bool((n_to_unmask > 0).any()):
            prob = F.softmax(p_atype.float(), dim=-1)
            max_conf, pred_idx = prob.max(-1)
            score = max_conf.masked_fill(~is_masked, float("-inf"))
            k_max = int(n_to_unmask.max().item())
            top_conf, top_pos = score.topk(k_max, dim=-1)
            picked = pred_idx.gather(-1, top_pos)
            col = torch.arange(k_max, device=device).unsqueeze(0).expand(B, -1)
            keep = (col < n_to_unmask.unsqueeze(-1)) & torch.isfinite(top_conf)
            if bool(keep.any()):
                bi = torch.arange(B, device=device).unsqueeze(-1).expand(-1, k_max)
                ns = state_idx.clone()
                ns[bi[keep], top_pos[keep]] = picked[keep]
                state_idx = ns
                n_unmask_events += int(keep.sum().item())
                if first_unmask_step is None:
                    first_unmask_step = i

    still = (state_idx == MASK_IDX) & mask_l
    if bool(still.any()):
        ligand_t = {"xyz": x_xyz,
                    "atom_type": F.one_hot(state_idx, K_a_in).float(),
                    "pharm": lig_pharm, "mask": mask_l}
        _, p_atype, p_bond, _ = model(ligand_t, pocket, torch.ones(B, device=device))
        last_bond = p_bond
        state_idx = torch.where(still, F.softmax(p_atype.float(), -1).argmax(-1), state_idx)

    if do_repel:
        x_xyz, npush, mdisp = repel_free_atoms(
            x_xyz, mask_l, state_idx, k, r_anchor, iface_mask, repel_margin, repel_iters)
        x_xyz[:, sl] = a_xyz
        if npush:
            n_push_tot += npush; n_steps_pushed += 1
            max_push_disp = max(max_push_disp, mdisp)


    if not torch.equal(state_idx[:, sl], a_typ):
        raise RuntimeError('Anchor atom types changed during sampling.')
    dmax = float((x_xyz[:, sl] - a_xyz).abs().max().item())
    if dmax != 0.0:
        raise RuntimeError(f'Anchor coordinates changed; maximum deviation {dmax:.3e}.')
    if not torch.isfinite(x_xyz).all():
        raise RuntimeError('Non-finite coordinates encountered.')
    if int((row_N - k).min().item()) > 0:
        if first_unmask_step is None:
            raise RuntimeError('No atom-unmasking events occurred during sampling.')
        expected_first = next(j for j in range(n_steps) if bool(
            (min(j / n_steps + dt, 1.0) * (row_N - k).float()).round().gt(0).any()))
        if first_unmask_step != expected_first:
            raise RuntimeError(
                f"首次解掩 step={first_unmask_step}，按实际自由原子数应为 {expected_first}")
    if bool(((state_idx == MASK_IDX) & mask_l).any()):
        raise RuntimeError("采样结束仍有 MASK")

    bond_idx = F.softmax(last_bond.float(), -1).argmax(-1)
    bond_idx = torch.minimum(bond_idx, bond_idx.transpose(1, 2))
    diag = torch.eye(Nl_max, dtype=torch.bool, device=device).unsqueeze(0).expand(B, -1, -1)
    bond_idx = bond_idx.masked_fill(diag, 0)

    stats = {"n_push": n_push_tot, "steps_pushed": n_steps_pushed,
              "max_push_disp": round(max_push_disp, 4),
              "first_unmask_step": first_unmask_step,
              "n_free_min": int((row_N - k).min().item())}
    return ([{"xyz": x_xyz[b, :n].cpu(),
              "atom_type": state_idx[b, :n].cpu(),
              "bond_type": bond_idx[b, :n, :n].cpu()} for b, n in enumerate(Nl_list)],
            stats)


def install(anchor_which: str, anchor_min_atoms: int, strip_h: bool,
            repel_margin: float, repel_iters: int,
            anchor_max_atoms: int = 0, anchor_n_frags: int = 1,
            use_spec: bool = False):
    orig_build = RB.build_pocket_batch_from_pdb

    def build_patched(pdb_path, ref_mol, *a, **kw):
        global _ANCHOR
        _ANCHOR = None

        pocket_b1, ref_centroid = orig_build(pdb_path, ref_mol, *a, **kw)
        if use_spec:
            pid = pocket_id_from_path(pdb_path)
            entry = _SPEC["pockets"].get(pid)
            if entry is None:
                raise RuntimeError(
                    f"Pocket {pid} is absent from the specification ({len(_SPEC['pockets'])} pockets).")
            _ANCHOR = build_anchor_from_spec(entry, ref_centroid, pid)
        else:
            m = Chem.RemoveHs(Chem.Mol(ref_mol)) if strip_h else ref_mol
            _ANCHOR = build_anchor(m, ref_centroid, anchor_min_atoms, anchor_which,
                                   anchor_max_atoms, anchor_n_frags)
        print(f"  [anchor] k={_ANCHOR['k']}  n_frags={_ANCHOR['n_frags']}"
              f"  sizes={_ANCHOR['frag_sizes']}  iface={_ANCHOR['iface']}  "
              f"frag={_ANCHOR['smiles'] or '?'}"
              + (f"; Other-category atoms: {_ANCHOR['n_other']}" if _ANCHOR["n_other"] else ""),
              flush=True)
        _STATS.append({"pdb": str(pdb_path), "k": _ANCHOR["k"],
                       "n_frags": _ANCHOR["n_frags"], "frag_sizes": _ANCHOR["frag_sizes"],
                       "from_spec": bool(use_spec),
                       "spec_src": _ANCHOR.get("spec_src", ""),
                       "iface": _ANCHOR["iface"],
                       "smiles": _ANCHOR["smiles"], "ref_idx": _ANCHOR["ref_idx"],
                       "push": 0, "steps_pushed": 0, "max_push_disp": 0.0, "n_batches": 0})
        return pocket_b1, ref_centroid

    def sample_patched(model, fm, pocket_b1, Nl_list, n_steps, solver,
                       sigma_init, device, traj_cfg=None):
        if _ANCHOR is None:
            raise RuntimeError('Anchor context is required before sample_for_pocket.')
        if fm.atype_mode != "absorbing":
            raise RuntimeError(f'Anchored sampling requires absorbing mode; received {fm.atype_mode}.')
        if traj_cfg is not None:
            print('[anchor] Trajectory export is unavailable for anchored sampling; ignoring traj_cfg.', flush=True)
        out, st = sample_anchored(model, pocket_b1, Nl_list, n_steps, solver,
                                  sigma_init, device, _ANCHOR,
                                  repel_margin, repel_iters)
        if _STATS:
            s = _STATS[-1]
            s["push"] += st["n_push"]; s["steps_pushed"] += st["steps_pushed"]
            s["max_push_disp"] = max(s["max_push_disp"], st["max_push_disp"])
            s["n_batches"] += 1
        return out

    RB.build_pocket_batch_from_pdb = build_patched
    RB.sample_for_pocket = sample_patched
    print(f'[anchor] Sampling enabled: repel_margin={repel_margin}, iterations={repel_iters}', flush=True)


def _pop_flags(argv):

    which, min_atoms, strip_h = "largest", 5, True
    margin, iters, rest, i = 0.0, 3, [], 0
    max_atoms, n_frags, spec_path = 0, 1, ""
    seen_brics = set()
    NEED = {"--anchor_which", "--anchor_min_atoms", "--repel_margin", "--repel_iters",
            "--anchor_max_atoms", "--anchor_n_frags", "--anchor_spec"}
    BRICS_ONLY = {"--anchor_which", "--anchor_min_atoms",
                  "--anchor_max_atoms", "--anchor_n_frags"}
    while i < len(argv):
        a = argv[i]
        base = a.split("=", 1)[0]
        if base in NEED:
            if "=" in a:
                val, step = a.split("=", 1)[1], 1
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f"[fatal] {base} 后面没跟值")
                val, step = argv[i + 1], 2
            if base in BRICS_ONLY:
                seen_brics.add(base)
            if base == "--anchor_spec":
                spec_path = val
            elif base == "--anchor_which":
                which = val
            elif base == "--anchor_min_atoms":
                min_atoms = int(val)
            elif base == "--anchor_max_atoms":
                max_atoms = int(val)
            elif base == "--anchor_n_frags":
                n_frags = int(val)
            elif base == "--repel_margin":
                margin = float(val)
            else:
                iters = int(val)
            i += step
        elif a == "--anchor_keep_h":
            strip_h, i = False, i + 1
        else:
            rest.append(a); i += 1
    if which not in ("largest", "smallest"):
        raise SystemExit(f"[fatal] --anchor_which={which!r} 只能是 largest / smallest")
    if margin < 0:
        raise SystemExit("[fatal] --repel_margin 不能为负")
    if iters < 1:
        raise SystemExit("[fatal] --repel_iters 至少为 1")
    if max_atoms < 0:
        raise SystemExit("[fatal] --anchor_max_atoms 不能为负（0 = 不限）")
    if max_atoms and max_atoms < min_atoms:
        raise SystemExit(
            f"[fatal] --anchor_max_atoms={max_atoms} < --anchor_min_atoms={min_atoms}，无片段可选")
    if n_frags < 1:
        raise SystemExit("[fatal] --anchor_n_frags 至少为 1")
    if spec_path and seen_brics:
        raise SystemExit(
            f'[fatal] --anchor_spec cannot be combined with BRICS options: {sorted(seen_brics)}.')
    if spec_path and not os.path.isfile(spec_path):
        raise SystemExit(f"[fatal] --anchor_spec 指向的文件不存在：{spec_path}")
    return which, min_atoms, strip_h, margin, iters, max_atoms, n_frags, spec_path, rest


def _arg_of(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def main():
    (which, min_atoms, strip_h, margin, iters, max_atoms, n_frags,
     spec_path, rest) = _pop_flags(sys.argv[1:])

    if "-h" in rest or "--help" in rest:
        print(__doc__)
        sys.argv = [sys.argv[0]] + rest
        RB.main()
        return

    out_dir = _arg_of(rest, "--output_dir")
    if not out_dir:
        raise SystemExit(
            '[fatal] --output_dir is required for anchored sampling.')
    os.makedirs(out_dir, exist_ok=True)
    spec = {"anchor_source": "ref_brics", "anchor_which": which,
            "anchor_min_atoms": min_atoms, "strip_h": strip_h,
            "repel_margin": margin, "repel_iters": iters,
            "anchor_max_atoms": max_atoms, "anchor_n_frags": n_frags,
            "anchor_spec": os.path.basename(spec_path) if spec_path else "",
            "anchor_spec_md5": (
                hashlib.md5(open(spec_path, "rb").read()).hexdigest()
                if spec_path else "")}
    if spec_path:
        spec["anchor_source"] = "external_spec"


    marker = os.path.join(out_dir, "ANCHOR_MODE.json")
    if os.path.exists(marker):
        try:
            prev = json.load(open(marker, encoding="utf-8"))
        except Exception:
            prev = None
        if prev is not None:
            diff = {kk: (prev.get(kk), spec[kk]) for kk in spec if prev.get(kk) != spec[kk]}
            if diff:
                raise SystemExit(
                    f'[fatal] Output directory {out_dir} contains a different anchor configuration; changed fields: {diff}.')
    with open(marker, "w", encoding="utf-8") as fh:
        json.dump({**spec, "argv": sys.argv}, fh, ensure_ascii=False, indent=2)

    global _SPEC
    if spec_path:
        _SPEC = load_spec(spec_path)
    install(which, min_atoms, strip_h, margin, iters, max_atoms, n_frags,
            use_spec=bool(spec_path))
    sys.argv = [sys.argv[0]] + rest
    try:
        RB.main()
    finally:
        with open(os.path.join(out_dir, "anchor_report.json"), "w", encoding="utf-8") as fh:
            json.dump(_STATS, fh, ensure_ascii=False, indent=2)
        tot = sum(s["push"] for s in _STATS)
        print(f'[anchor] Pockets: {len(_STATS)}; displacement steps: {tot}; report: {out_dir}/anchor_report.json', flush=True)


if __name__ == "__main__":
    main()
