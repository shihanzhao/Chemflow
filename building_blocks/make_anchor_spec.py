#!/usr/bin/env python
# -*- coding: utf-8 -*-

from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def import_picker(training_dir: str):

    cands = [training_dir] if training_dir else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(here, "..", "CovaGen_uncond_cond", "training"),
              os.path.join(os.getcwd(), "CovaGen_uncond_cond", "training")]
    tried = []
    for d in cands:
        d = os.path.abspath(d)
        tried.append(d)
        if not os.path.isdir(os.path.join(d, "optdiffusion")):
            continue
        if d not in sys.path:
            sys.path.insert(0, d)
        try:
            from optdiffusion.anchor_sample import pick_brics_fragments
            return pick_brics_fragments
        except Exception as e:
            raise SystemExit(
                f'[fatal] Could not import optdiffusion from {d}: {e}. Install the model dependencies.')
    raise SystemExit(
        '[fatal] optdiffusion not found. Set --training_dir. Searched: ' + " | ".join(tried))


def read_pocket_mols(pocket_dir: str):

    g = os.path.join(pocket_dir, "generated_mols.sdf")
    out, n_bad = [], 0
    if os.path.isfile(g):
        for m in Chem.SDMolSupplier(g, sanitize=False):
            if m is None:
                n_bad += 1
                continue
            out.append(m)
        return out, n_bad, "generated_mols.sdf"
    for p in sorted(glob.glob(os.path.join(pocket_dir, "mol_*.sdf"))):
        m = Chem.MolFromMolFile(p, sanitize=False)
        if m is None:
            n_bad += 1
            continue
        out.append(m)
    return out, n_bad, ("mol_*.sdf" if out else "")


def usable(mol):

    if mol is None or mol.GetNumConformers() == 0:
        return None
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:
        return None
    try:
        m = Chem.RemoveHs(m)
    except Exception:
        return None
    if m.GetNumConformers() == 0:
        return None
    return m


def anchor_bonds_global(mol, flat):

    pos = {int(a): gi for gi, a in enumerate(flat)}
    out = []
    for gi, i in enumerate(flat):
        for nb in mol.GetAtomWithIdx(int(i)).GetNeighbors():
            j = nb.GetIdx()
            if j not in pos or pos[j] <= gi:
                continue
            b = mol.GetBondBetweenAtoms(int(i), int(j))
            if b is None:
                continue
            out.append([gi, pos[j], str(b.GetBondType()), bool(b.GetIsAromatic())])
    return out


def anchor_aromatic_global(mol, flat):

    return [gi for gi, i in enumerate(flat)
            if mol.GetAtomWithIdx(int(i)).GetIsAromatic()]


def iface_local(mol, idxs, anchored_set):

    out = []
    for li, i in enumerate(idxs):
        for nb in mol.GetAtomWithIdx(int(i)).GetNeighbors():
            if nb.GetAtomicNum() > 1 and nb.GetIdx() not in anchored_set:
                out.append(li)
                break
    return out


def main():
    ap = argparse.ArgumentParser(description='Prepare fixed-core anchor specifications.')
    ap.add_argument("--run_dir", required=True, help='Generated-molecule directory with pocket subdirectories.')
    ap.add_argument("--out", required=True, help='Output file path.')
    ap.add_argument("--out_csv", default="", help='Summary CSV path; defaults to the specification basename.')
    ap.add_argument("--n_frags", type=int, default=2)
    ap.add_argument("--frag_min_atoms", type=int, default=5)
    ap.add_argument("--frag_max_atoms", type=int, default=0, help='Maximum fragment atom count; 0 disables the upper limit.')
    ap.add_argument("--which", default="largest", choices=["largest", "smallest"])
    ap.add_argument("--pick_mode", default="first_ok", choices=["first_ok", "index"],
                    help='first_ok: first eligible molecule; index: molecule selected by --pick_index.')
    ap.add_argument("--pick_index", type=int, default=0,
                    help='Zero-based molecule index for --pick_mode index.')
    ap.add_argument("--training_dir", default="")
    ap.add_argument("--limit_pockets", type=int, default=0)
    args = ap.parse_args()

    if args.n_frags < 1:
        raise SystemExit("[fatal] --n_frags 至少为 1")
    if args.frag_max_atoms and args.frag_max_atoms < args.frag_min_atoms:
        raise SystemExit("[fatal] --frag_max_atoms < --frag_min_atoms")
    if args.pick_index < 0:
        raise SystemExit("[fatal] --pick_index 不能为负")
    if args.pick_mode == "first_ok" and args.pick_index != 0:
        raise SystemExit(
            '[fatal] --pick_index requires --pick_mode index.')

    pick_brics_fragments = import_picker(args.training_dir)

    dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                  if os.path.isdir(d))
    if not dirs:
        raise SystemExit(f"[fatal] {args.run_dir} 下没有口袋子目录")
    if args.limit_pockets:
        dirs = dirs[: args.limit_pockets]
    print(f"[1/3] {len(dirs)} 个口袋子目录", flush=True)

    pockets, rows = {}, []
    for d in dirs:
        pid = os.path.basename(d)
        mols, n_bad, srcfile = read_pocket_mols(d)
        if not mols:
            rows.append({"pocket": pid, "status": "no_mols", "reason": "目录里没有可读分子",
                         "src_file": srcfile, "n_read": 0, "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": "", "cover": "", "smiles": ""})
            continue

        ok = [(i, u) for i, m in enumerate(mols) for u in [usable(m)] if u is not None]
        if not ok:
            rows.append({"pocket": pid, "status": "no_usable",
                         "reason": "全部分子无构象或 sanitize 失败",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": "", "cover": "", "smiles": ""})
            continue
        if args.pick_mode == "index":
            if args.pick_index >= len(ok):
                rows.append({"pocket": pid, "status": "pick_oob",
                             "reason": f"--pick_index {args.pick_index} >= 可用分子数 {len(ok)}",
                             "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                             "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                             "n_heavy": "", "cover": "", "smiles": ""})
                continue
            cand = [ok[args.pick_index]]
        else:
            cand = ok


        src_i, mol, picks, last_err = None, None, None, ""
        for ci, cm in cand:
            try:
                picks = pick_brics_fragments(cm, args.frag_min_atoms, args.which,
                                             args.frag_max_atoms, args.n_frags)
            except Exception as e:
                last_err = str(e)[:160]
                picks = None
                continue
            src_i, mol = ci, cm
            break
        if picks is None:
            rows.append({"pocket": pid, "status": "no_frags",
                         "reason": f'No eligible anchors among {len(cand)} molecules: {last_err}',
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": ok[0][1].GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue

        flat = [int(i) for p in picks for i in p]
        anchored = set(flat)
        conf = mol.GetConformer()
        frags, empties = [], 0
        for p in picks:
            il = iface_local(mol, p, anchored)
            if not il:
                empties += 1
            frags.append({
                "smiles": Chem.MolFragmentToSmiles(mol, atomsToUse=[int(i) for i in p]),
                "elements": [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in p],
                "xyz": [[float(conf.GetAtomPosition(int(i)).x),
                         float(conf.GetAtomPosition(int(i)).y),
                         float(conf.GetAtomPosition(int(i)).z)] for i in p],
                "iface_local": il,
                "src_atom_idx": [int(i) for i in p],
            })
        abonds = anchor_bonds_global(mol, flat)
        arom = anchor_aromatic_global(mol, flat)
        if len(abonds) < len(flat) - len(picks):
            rows.append({"pocket": pid, "status": "no_bonds",
                         "reason": f"锚定原子间只有 {len(abonds)} 条键，少于 {len(flat)}"
                                   f" 个原子 {len(picks)} 块所需的最小连通数",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                         "frag_sizes": "|".join(str(len(p)) for p in picks),
                         "n_heavy": mol.GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue
        if all(not f["iface_local"] for f in frags):
            rows.append({"pocket": pid, "status": "no_iface",
                         "reason": 'No external attachment sites in selected fragments.',
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                         "frag_sizes": "|".join(str(len(p)) for p in picks),
                         "n_heavy": mol.GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue

        nh = mol.GetNumHeavyAtoms()
        pockets[pid] = {
            "src_id": f"{srcfile}#{src_i}",
            "src_smiles": Chem.MolToSmiles(mol),
            "src_n_heavy": nh,
            "frags": frags,
            "anchor_bonds": abonds,
            "anchor_aromatic": arom,
        }
        rows.append({"pocket": pid, "status": "ok", "reason": "",
                     "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                     "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                     "frag_sizes": "|".join(str(len(p)) for p in picks),
                     "n_heavy": nh, "cover": round(len(flat) / max(nh, 1), 4),
                     "smiles": ".".join(f["smiles"] for f in frags)})

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"[2/3] 造出 {n_ok} / {len(rows)} 个口袋的锚", flush=True)
    if n_ok == 0:
        raise SystemExit(
            '[fatal] No anchor specifications were generated. See the CSV status column.')

    spec = {"spec_version": 1, "coord_space": "real",
            "source_run_dir": os.path.abspath(args.run_dir),
            "built_by": "tools/make_anchor_spec.py",
            "params": {"n_frags": args.n_frags, "frag_min_atoms": args.frag_min_atoms,
                       "frag_max_atoms": args.frag_max_atoms, "which": args.which,
                       "pick_mode": args.pick_mode, "pick_index": args.pick_index},
            "pockets": pockets}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, ensure_ascii=False, indent=1)

    out_csv = args.out_csv or (os.path.splitext(args.out)[0] + ".csv")
    cols = ["pocket", "status", "reason", "src_file", "n_read", "n_unreadable",
            "src_index", "k", "n_frags", "frag_sizes", "n_heavy", "cover", "smiles"]
    with io.open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    ks = [r["k"] for r in rows if r["status"] == "ok"]
    cov = [r["cover"] for r in rows if r["status"] == "ok"]
    bad = {}
    for r in rows:
        if r["status"] != "ok":
            bad[r["status"]] = bad.get(r["status"], 0) + 1
    print(f'[3/3] Specification: {args.out}; summary: {out_csv}')
    print(f"      k: min {min(ks)} / 中位 {sorted(ks)[len(ks)//2]} / max {max(ks)}")
    print(f"      锚覆盖分子原子的比例: 中位 {sorted(cov)[len(cov)//2]:.3f} "
          f"(min {min(cov):.3f} / max {max(cov):.3f})")
    if bad:
        print(f"      跳过：{bad}")

    if max(cov) >= 0.999:
        print('Full-molecule anchors leave no free atoms and are rejected during sampling.')


if __name__ == "__main__":
    main()
