#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Real two-anchor regeneration: prepare -> run -> report [-> score].

Sampling uses production RB.main with the chosen druglike-gate mode. This is a
pilot, not a new benchmark row. Budgets are source-free-atoms + explicit offsets,
not a trained atom-count predictor. No building block replacement is done here.
"""
from __future__ import annotations

import argparse
from collections import Counter
import csv
import hashlib
import itertools
import json
import logging
import math
from pathlib import Path
import re
import shutil
import subprocess
import sys
from types import SimpleNamespace

import numpy as np
from rdkit import Chem

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "CovaGen_uncond_cond" / "training"
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(ROOT / "tools"))
from make_anchor_spec import usable, anchor_bonds_global, anchor_aromatic_global, iface_local
from self_anchor_fidelity import judge, flatten

VERSION = "multi-anchor-20260928-v4"
PREVIOUS_ANALYSIS_VERSION = "multi-anchor-20260927-v2"
PREVIOUS_SCRIPT_MD5 = "8a6b6833bee14a8ed4ac88c57c39ba2b"
V3_ANALYSIS_VERSION = "multi-anchor-20260928-v3"
V3_SCRIPT_MD5 = "7999ba41234dca03fccc1f268dcd2c7d"
GATE = SimpleNamespace(require_rings=0, require_aromatic=1, max_alerts=0)
SCRIPT_PATHS = [Path(__file__), ROOT / "tools/make_anchor_spec.py",
                ROOT / "tools/self_anchor_fidelity.py",
                TRAINING / "optdiffusion/anchor_sample.py",
                TRAINING / "optdiffusion/run_benchmark.py"]


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def script_hashes():
    return {p.relative_to(ROOT).as_posix(): md5(p) for p in SCRIPT_PATHS}


def write_json(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_csv(path, rows):
    require(bool(rows), f"No rows for {path}")
    fields = list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open("w", encoding="utf-8-sig", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=fields)
        w.writeheader()
        w.writerows(rows)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def read_source_summary(directory):
    """Read one benchmark summary or a complete, unmixed set of shard summaries."""
    directory = Path(directory)
    paths = sorted(directory.glob("results_summary*.csv"))
    require(paths, f"No results_summary.csv or results_summary_shard*.csv in {directory}")
    plain = directory / "results_summary.csv"
    if plain in paths:
        require(paths == [plain], f"Mixed full and shard source summaries in {directory}: {[p.name for p in paths]}")
    else:
        indexed = {}
        totals = set()
        for path in paths:
            match = re.fullmatch(r"results_summary_shard([1-9]\d*)of([1-9]\d*)\.csv", path.name)
            require(match is not None, f"Unrecognized source summary file: {path}")
            index, total = map(int, match.groups())
            require(index not in indexed, f"Duplicate source summary shard {index}: {directory}")
            indexed[index] = path
            totals.add(total)
        require(len(totals) == 1, f"Inconsistent source summary shard totals: {directory}")
        total = totals.pop()
        require(set(indexed) == set(range(1, total + 1)),
                f"Incomplete source summary shards in {directory}: got {sorted(indexed)}, expected 1..{total}")
        paths = [indexed[i] for i in range(1, total + 1)]
    rows, schema, provenance = [], None, []
    for path in paths:
        with path.open(encoding="utf-8-sig", newline="") as fh:
            reader = csv.DictReader(fh)
            fields = reader.fieldnames
            require(fields is not None and len(fields) == len(set(fields)),
                    f"Missing or duplicate CSV columns: {path}")
            require("pocket_id" in fields and "num_valid" in fields,
                    f"Source summary missing pocket_id/num_valid: {path}")
            if schema is None:
                schema = fields
            else:
                require(fields == schema, f"Source summary schema mismatch: {path}")
            shard_rows = list(reader)
        require(shard_rows, f"Empty source summary shard: {path}")
        rows.extend(shard_rows)
        provenance.append({"name": path.name, "md5": md5(path), "n_rows": len(shard_rows)})
    ids = [r.get("pocket_id") for r in rows]
    require(all(ids) and len(set(ids)) == len(ids),
            f"Missing or duplicate pocket IDs across source summaries: {directory}")
    return rows, provenance


def strict_mols(directory, expected=None):
    """Never hide unreadable output or fall back from a corrupt merged file."""
    directory = Path(directory)
    merged = directory / "generated_mols.sdf"
    files = [merged] if merged.is_file() else sorted(directory.glob("mol_*.sdf"))
    out = []
    for p in files:
        with p.open("rb") as fh:
            for i, mol in enumerate(Chem.ForwardSDMolSupplier(fh, sanitize=False, removeHs=False)):
                require(mol is not None, f"Unreadable molecule: {p} record {i}")
                m = usable(mol)
                require(m is not None, f"Invalid molecule/conformer: {p} record {i}")
                require(np.isfinite(m.GetConformer().GetPositions()).all(), f"Nonfinite coordinates: {p}")
                out.append(m)
    if expected is not None:
        require(len(out) == expected, f"SDF count {len(out)} != results_summary {expected}: {directory}")
    return out


def source_mol_records(directory, expected):
    """Keep the source denominator while excluding unreadable/invalid legacy SDF records."""
    directory = Path(directory)
    merged = directory / "generated_mols.sdf"
    files = [merged] if merged.is_file() else sorted(directory.glob("mol_*.sdf"))
    records = []
    for path in files:
        with path.open("rb") as fh:
            for raw in Chem.ForwardSDMolSupplier(fh, sanitize=False, removeHs=False):
                if raw is None:
                    records.append((None, "unread")); continue
                mol = usable(raw)
                if mol is None:
                    records.append((None, "invalid")); continue
                if not np.isfinite(mol.GetConformer().GetPositions()).all():
                    records.append((None, "nonfinite")); continue
                records.append((mol, "ok"))
    require(len(records) == expected,
            f"Source SDF count {len(records)} != results_summary {expected}: {directory}")
    return records


def components(mol, atoms):
    left = set(atoms)
    out = []
    while left:
        seed = min(left)
        seen, todo = {seed}, [seed]
        left.remove(seed)
        while todo:
            for nb in mol.GetAtomWithIdx(todo.pop()).GetNeighbors():
                j = nb.GetIdx()
                if j in left:
                    left.remove(j); seen.add(j); todo.append(j)
        out.append(seen)
    return out


def bridge_info(mol, picks):
    """True bridge = a free connected component touches both disjoint anchors."""
    a, b = map(set, picks)
    require(not a & b, "Overlapping anchors")
    if any(nb.GetIdx() in b for i in a for nb in mol.GetAtomWithIdx(i).GetNeighbors()):
        return None
    free = set(range(mol.GetNumAtoms())) - a - b
    bridges = []
    for comp in components(mol, free):
        touch = {nb.GetIdx() for i in comp for nb in mol.GetAtomWithIdx(i).GetNeighbors()}
        if touch & a and touch & b:
            bridges.append(comp)
    if not bridges:
        return None
    return {"n_free": len(free), "n_bridge_component": len(set.union(*bridges)),
            "n_other_free": len(free - set.union(*bridges))}


def entry_for(mol, picks, source_id):
    flat = [i for p in picks for i in p]
    anchored = set(flat)
    require(len(anchored) == len(flat), "Overlapping source atoms")
    require(len(Chem.GetMolFrags(mol)) == 1, "Source must be connected")
    xyz = mol.GetConformer().GetPositions()
    frags = []
    for p in picks:
        iface = iface_local(mol, p, anchored)
        require(bool(iface), "Anchor has no free-atom interface")
        frags.append({"smiles": Chem.MolFragmentToSmiles(mol, atomsToUse=p),
                      "elements": [mol.GetAtomWithIdx(i).GetSymbol() for i in p],
                      "xyz": xyz[p].tolist(), "iface_local": iface, "src_atom_idx": p})
    bonds = anchor_bonds_global(mol, flat)
    require(len(bonds) >= len(flat) - len(picks), "Disconnected anchor topology")
    capacity = {}
    for gi, i in enumerate(flat):
        capacity[str(gi)] = sum(b.GetBondTypeAsDouble() for b in mol.GetAtomWithIdx(i).GetBonds()
                                if b.GetOtherAtomIdx(i) not in anchored)
    return {"src_id": source_id, "src_smiles": Chem.MolToSmiles(mol),
            "src_n_heavy": mol.GetNumHeavyAtoms(), "frags": frags,
            "anchor_bonds": bonds, "anchor_aromatic": anchor_aromatic_global(mol, flat),
            "external_bond_order_capacity": capacity}


def choose_pair(mol, all_components, min_atoms, max_atoms, offsets):
    candidates = sorted((p for p in all_components if min_atoms <= len(p) <= max_atoms),
                        key=lambda p: (-len(p), tuple(p)))
    rejected = Counter()
    for pair in itertools.combinations(candidates, 2):
        info = bridge_info(mol, pair)
        if info is None:
            rejected["not_a_bridge"] += 1; continue
        k = sum(map(len, pair))
        budgets = [k + info["n_free"] + d for d in offsets]
        if any(n <= k or not 6 <= n <= 60 for n in budgets):
            rejected["budget_out_of_range"] += 1; continue
        try:
            entry = entry_for(mol, pair, "")
        except RuntimeError:
            rejected["invalid_spec"] += 1; continue
        entry.update(info)
        entry["k"] = k
        entry["cover"] = k / mol.GetNumHeavyAtoms()
        return entry, rejected
    return None, rejected


def benchmark_layout(root):
    root = Path(root).resolve()
    ps = [x for x in ("pockets", "pocket") if (root / x).is_dir()]
    ls = [x for x in ("reference_ligands", "reference_ligand") if (root / x).is_dir()]
    require(len(ps) == len(ls) == 1, f"Ambiguous/missing benchmark subdirectories: {root}; {ps}, {ls}")
    return ps[0], ls[0]


def budget_name(offset):
    return f"budget_{'m' if offset < 0 else 'p'}{abs(offset)}"


def validated_offsets(text):
    result = [int(x) for x in text.split(",")]
    require(bool(result) and len(set(result)) == len(result) and 0 in result,
            "Budget offsets must be unique and contain 0")
    return result


def prepare(args):
    from optdiffusion import run_benchmark as RB
    from optdiffusion.anchor_sample import brics_atom_components
    src, work = Path(args.source_run).resolve(), Path(args.work_dir).resolve()
    require(src.is_dir(), f"Source run missing: {src}")
    require(not (src / "ANCHOR_MODE.json").exists(), "Source is already anchored; use an unanchored run")
    require(not any(src.glob("*MODE.json")), "Source has experiment-mode markers; verify/use unmodified baseline")
    require(not work.exists(), f"Work directory already exists; choose a new path: {work}")
    require(args.max_pockets > 0 and 0 < args.frag_min_atoms <= args.frag_max_atoms, "Invalid selection limits")
    source_gate_mode = getattr(args, "source_gate_mode", "old")
    second_gate_mode = getattr(args, "second_gate_mode", "old")
    require(source_gate_mode in ("old", "off") and second_gate_mode in ("old", "off"),
            "Unknown gate mode")
    if source_gate_mode == "old":
        require(not getattr(args, "allow_legacy_source_without_gate_metadata", False),
                "--allow_legacy_source_without_gate_metadata requires --source_gate_mode off")
    offsets = validated_offsets(args.budget_offsets)
    summary, source_summary_files = read_source_summary(src)
    observed_gate = {r.get("druglike_gate", "") for r in summary}
    require(len(observed_gate) == 1, f"Mixed source druglike_gate values: {observed_gate}")
    observed_gate = observed_gate.pop()
    quality_states = {r.get("quality_gate", "") for r in summary}
    require(quality_states <= {"off", ""}, f"Source has an enabled quality gate: {quality_states}")
    observed_quality = ("off_or_missing" if len(quality_states) == 2 else
                        "off" if "off" in quality_states else "missing")
    if source_gate_mode == "old":
        require(observed_gate == "on" and all(r.get("gate_tier") == "0" for r in summary),
                "Source must be gated tier 0 for source_gate_mode=old")
    else:
        legacy_allowed = bool(getattr(args, "allow_legacy_source_without_gate_metadata", False))
        require(observed_gate == "off" or (observed_gate == "" and legacy_allowed),
                "Ungated source requires druglike_gate=off; for a documented legacy run "
                "without that column, explicitly add --allow_legacy_source_without_gate_metadata")
        if observed_gate == "off":
            require(all(r.get("gate_tier", "") == "" for r in summary),
                    "Source says druglike_gate=off but carries a gate tier")
    psub, lsub = benchmark_layout(args.benchmark_root)
    pairs = RB.collect_benchmark_pairs(Path(args.benchmark_root), psub, lsub,
                                      "_pocket.pdb", "_ligand.sdf", logging.getLogger(__name__))
    pairmap = {p: (str(x.resolve()), str(y.resolve())) for p, x, y in pairs}
    work.mkdir(parents=True)
    rows, pockets, provenance = [], {}, {}
    for row in sorted(summary, key=lambda x: x["pocket_id"]):
        pid = row["pocket_id"]
        require(Path(pid).name == pid and pid not in (".", ".."), f"Unsafe pocket ID: {pid}")
        n = int(row.get("num_valid") or 0)
        record = {"pocket": pid, "n_source": n, "status": "no_source", "n_scanned": 0,
                  "n_current_gate_pass": 0, "n_current_gate_rejected": 0, "n_old_gate_fail": 0,
                  "n_unread_source": 0, "n_invalid_source": 0, "n_nonfinite_source": 0}
        if n == 0:
            rows.append(record); continue
        require(pid in pairmap, f"Source pocket missing from benchmark: {pid}")
        mols = ([(mol, "ok") for mol in strict_mols(src / pid, n)] if source_gate_mode == "old"
                else source_mol_records(src / pid, n))
        counts, chosen, chosen_mol = Counter(), None, None
        for i, (mol, source_status) in enumerate(mols):
            record["n_scanned"] += 1
            if source_status != "ok":
                counts[f"source_{source_status}"] += 1
                record[f"n_{source_status}_source"] += 1
                continue
            # Historical tier-0 runs can contain molecules rejected by today's gate.
            # Count and exclude those molecules; one legacy mismatch must not abort
            # the real-pocket survey or silently become an eligible source anchor.
            source_old_gate_pass = bool(RB.passes_druglike_gate(mol, GATE, 0))
            if not source_old_gate_pass:
                record["n_old_gate_fail"] += 1
                if source_gate_mode == "old":
                    counts["current_gate_rejected"] += 1
                    record["n_current_gate_rejected"] += 1
                    continue
                counts["old_gate_fail_not_enforced"] += 1
            else:
                record["n_current_gate_pass"] += 1
            if len(Chem.GetMolFrags(mol)) != 1:
                counts["disconnected_source"] += 1; continue
            try:
                parts = brics_atom_components(mol)
            except RuntimeError:
                counts["no_brics_cut"] += 1; continue
            entry, failures = choose_pair(mol, parts, args.frag_min_atoms, args.frag_max_atoms, offsets)
            if entry is None:
                counts["no_eligible_pair"] += 1
                counts.update(failures)
                continue
            counts["eligible_molecules"] += 1
            if chosen is None:
                chosen, chosen_mol = entry, mol
                chosen["src_id"] = f"{src / pid / 'generated_mols.sdf'}#read_index={i}"
                chosen["source_index"] = i
                chosen["source_old_gate_pass"] = source_old_gate_pass
        record["selection_counts"] = json.dumps(dict(counts), sort_keys=True)
        if chosen is None:
            record["status"] = ("no_usable_source" if
                                record["n_scanned"] == (record["n_unread_source"] +
                                                        record["n_invalid_source"] +
                                                        record["n_nonfinite_source"]) else
                                "no_current_gate_source" if source_gate_mode == "old" and
                                record["n_current_gate_pass"] == 0 else "no_eligible_pair")
        elif len(pockets) >= args.max_pockets:
            record["status"] = "eligible_not_selected_limit"
        else:
            snapshot = work / "sources" / f"{pid}.sdf"
            snapshot.parent.mkdir(exist_ok=True)
            with snapshot.open("w", encoding="utf-8") as fh:
                writer = Chem.SDWriter(fh); writer.write(chosen_mol); writer.close()
            chosen["source_snapshot"] = str(snapshot)
            chosen["source_md5"] = md5(snapshot)
            chosen["pdb_path"], chosen["reference_path"] = pairmap[pid]
            chosen["pdb_md5"] = md5(chosen["pdb_path"])
            chosen["reference_md5"] = md5(chosen["reference_path"])
            pockets[pid] = chosen
            record.update({"status": "selected", "source_index": chosen["source_index"],
                           "source_old_gate_pass": chosen["source_old_gate_pass"],
                           "k": chosen["k"], "n_free": chosen["n_free"],
                           "n_bridge_component": chosen["n_bridge_component"],
                           "n_other_free": chosen["n_other_free"], "cover": round(chosen["cover"], 4),
                           "budget_totals": "|".join(str(chosen["src_n_heavy"] + d) for d in offsets),
                           "fragment_sizes": "|".join(str(len(f["elements"])) for f in chosen["frags"])})
        rows.append(record)
        provenance[pid] = row
    write_csv(work / "selection.csv", rows)  # Even zero selections leave diagnostics.
    n_old_fail = sum(r["n_old_gate_fail"] for r in rows)
    print(f"Selected {len(pockets)} / {len(summary)} source pockets; "
          f"{n_old_fail} source molecules fail the old gate "
          f"({'excluded' if source_gate_mode == 'old' else 'retained if structurally eligible'}). "
          f"See {work / 'selection.csv'}", flush=True)
    require(bool(pockets), "No eligible bridged pair; selection.csv explains failures. No GPU job started.")
    spec = {"spec_version": 1, "coord_space": "real", "validation_version": VERSION,
            "source_run_dir": str(src), "source_summary_files": source_summary_files,
            "source_rows": provenance, "benchmark_root": str(Path(args.benchmark_root).resolve()),
            "pocket_subdir": psub, "ligand_subdir": lsub, "budget_offsets": offsets,
            "gate_plan": {"source_mode": source_gate_mode, "source_observed": observed_gate or "missing",
                          "source_quality_observed": observed_quality,
                          "second_mode": second_gate_mode,
                          "legacy_source_without_gate_metadata": observed_gate == ""},
            "scripts": script_hashes(), "pockets": pockets,
            "selection": {"min_atoms": args.frag_min_atoms, "max_atoms": args.frag_max_atoms,
                          "max_pockets": args.max_pockets,
                          "source_gate_policy": source_gate_mode,
                          "rule": "first structurally eligible bridged molecule in SDF order, "
                                  "with old-gate requirement only when source_mode=old"}}
    write_json(work / "spec.json", spec)
    print(json.dumps({p: {k: e[k] for k in ("k", "n_free", "cover")} for p, e in pockets.items()}, indent=2))


def load_validated_spec(work, allow_previous_analysis=False):
    spec = read_json(Path(work) / "spec.json")
    current = script_hashes()
    if spec.get("validation_version") == VERSION:
        require(spec["scripts"] == current, "Scripts changed since prepare; prepare a new work directory")
        plan = spec.get("gate_plan", {})
        require(plan.get("source_mode") in ("old", "off") and plan.get("second_mode") in ("old", "off"),
                "Missing or invalid gate plan")
    elif allow_previous_analysis and spec.get("validation_version") in (PREVIOUS_ANALYSIS_VERSION,
                                                                         V3_ANALYSIS_VERSION):
        # Read-only analysis of frozen earlier samplers; never enter run/_sample.
        old = dict(spec["scripts"])
        expected = (PREVIOUS_SCRIPT_MD5 if spec["validation_version"] == PREVIOUS_ANALYSIS_VERSION
                    else V3_SCRIPT_MD5)
        require(old.pop("tools/multianchor_validation.py", None) == expected,
                "Unknown previous analysis script hash")
        current.pop("tools/multianchor_validation.py")
        if spec["validation_version"] == PREVIOUS_ANALYSIS_VERSION:
            current.pop("CovaGen_uncond_cond/training/optdiffusion/run_benchmark.py")
        require(old == current, "Other scripts changed since the earlier sampling")
    else:
        raise RuntimeError("Wrong validation spec version")
    require(bool(spec["pockets"]), "Empty spec")
    for pid, e in spec["pockets"].items():
        for key, digest in (("source_snapshot", "source_md5"), ("pdb_path", "pdb_md5"),
                            ("reference_path", "reference_md5")):
            require(md5(e[key]) == e[digest], f"Input changed: {pid}/{key}")
    return spec


def gate_plan(spec):
    if spec["validation_version"] in (PREVIOUS_ANALYSIS_VERSION, V3_ANALYSIS_VERSION):
        return {"source_mode": "old", "source_observed": "on", "second_mode": "old"}
    return spec["gate_plan"]


def run(args):
    work = Path(args.work_dir).resolve()
    spec = load_validated_spec(work)
    require(Path(args.ckpt).is_file(), f"Checkpoint missing: {args.ckpt}")
    require(args.target_valid > 0 and args.max_rounds > 0, "Invalid sampling limits")
    runroot = work / "runs"
    require(not runroot.exists(), "runs already exists: no resume or output mixing; use a new prepared directory")
    runroot.mkdir()
    plan = {"version": VERSION, "spec_md5": md5(work / "spec.json"), "scripts": script_hashes(),
            "ckpt": str(Path(args.ckpt).resolve()), "ckpt_bytes": Path(args.ckpt).stat().st_size,
            "target_valid": args.target_valid, "max_rounds": args.max_rounds, "seed": args.seed,
            "gate_plan": gate_plan(spec),
            "sampling": {"n_per_pocket": 20, "dedup_sampling": True,
                         "early_stop_rounds": 15, "quality_gate": False,
                         "reconstruct_mode": "rdkit"},
            "budget_rule": "N2 = k + source_free_atoms + offset (not a learned predictor)",
            "status": "running", "completed": []}
    write_json(work / "run_manifest.json", plan)
    try:
        for delta in spec["budget_offsets"]:
            name = budget_name(delta)
            cmd = [sys.executable, str(Path(__file__).resolve()), "_sample", "--work_dir", str(work),
                   "--ckpt", plan["ckpt"], "--offset", str(delta), "--target_valid", str(args.target_valid),
                   "--max_rounds", str(args.max_rounds), "--seed", str(args.seed)]
            print(f"Starting {name}; log: {runroot / (name + '.log')}", flush=True)
            with (runroot / (name + ".log")).open("w", encoding="utf-8") as fh:
                proc = subprocess.run(cmd, cwd=str(TRAINING), stdout=fh, stderr=subprocess.STDOUT)
            require(proc.returncode == 0, f"{name} failed (exit {proc.returncode}); inspect its log")
            plan["completed"].append(name)
            write_json(work / "run_manifest.json", plan)
        plan["status"] = "sampling_complete"
        write_json(work / "run_manifest.json", plan)
        report(SimpleNamespace(work_dir=str(work), clash_scale=0.65))
        plan["status"] = "complete"
        plan["report_status"] = read_json(work / "validation_report.json")["status"]
        plan["report_version"] = VERSION
    except BaseException as exc:
        plan["status"] = "failed"; plan["error"] = str(exc)
        raise
    finally:
        write_json(work / "run_manifest.json", plan)
def sample_arm(args):
    import torch
    from optdiffusion import anchor_sample as AS
    RB = AS.RB
    work = Path(args.work_dir).resolve()
    spec = load_validated_spec(work)
    require(torch.cuda.is_available(), "CUDA unavailable; refusing accidental CPU sampling")
    require(args.offset in spec["budget_offsets"], "Offset not in prepared plan")
    out = work / "runs" / budget_name(args.offset)
    require(not out.exists(), f"Output exists: {out}")
    selected = set(spec["pockets"])
    original_collect, original_decide, original_main = RB.collect_benchmark_pairs, RB.decide_n_atoms, RB.main

    def collect(*a, **kw):
        pairs = original_collect(*a, **kw)
        chosen = [p for p in pairs if p[0] in selected]
        require({p[0] for p in chosen} == selected, "Prepared pockets missing from benchmark")
        return chosen

    def decide(mode, rb_args, gt_n, rng, **kw):
        require(mode == "fixed" and AS._ANCHOR is not None, "Budget hook called without fixed/spec context")
        entry = spec["pockets"][AS._ANCHOR["spec_pid"]]
        total = entry["k"] + entry["n_free"] + args.offset
        require(entry["k"] < total and 6 <= total <= 60, "Invalid second-stage budget")
        clone = SimpleNamespace(**vars(rb_args)); clone.n_atoms_fixed = total
        actual = original_decide("fixed", clone, gt_n, rng, **kw)
        require(actual == total, "Budget was clipped downstream")
        return actual

    def guarded_main():
        original_sample = RB.sample_for_pocket  # AS.install has already run.
        def sample(*a, **kw):
            try:
                return original_sample(*a, **kw)
            except torch.cuda.OutOfMemoryError:
                raise  # Keep the production batch=1 retry.
            except Exception as exc:
                raise SystemExit(f"Fatal sampler error (not a molecular failure): {exc}") from exc
        RB.sample_for_pocket = sample
        return original_main()

    RB.collect_benchmark_pairs, RB.decide_n_atoms, RB.main = collect, decide, guarded_main
    second_mode = gate_plan(spec)["second_mode"]
    sys.argv = [str(__file__), "--anchor_spec", str(work / "spec.json"), "--repel_margin", "0.45",
                "--repel_iters", "3", "--output_dir", str(out), "--ckpt", args.ckpt,
                "--benchmark_root", spec["benchmark_root"], "--pocket_subdir", spec["pocket_subdir"],
                "--ligand_subdir", spec["ligand_subdir"],
                "--n_atoms_mode", "fixed", "--n_atoms_min", "6", "--n_atoms_max", "60",
                "--target_valid", str(args.target_valid), "--max_rounds", str(args.max_rounds),
                "--n_per_pocket", "20", "--batch_within_pocket", "10", "--n_steps", "50",
                "--solver", "heun", "--pocket_cutoff_A", "10.0", "--pocket_max_atoms", "500",
                "--reconstruct_mode", "rdkit", "--dedup_sampling", "--early_stop_rounds", "15",
                "--seed", str(args.seed)]
    if second_mode == "old":
        sys.argv.extend(["--druglike_gate", "--require_aromatic", "1", "--require_rings", "0",
                         "--max_alerts", "0", "--gate_max_tier", "0"])
    AS.main()
    rows = read_csv(out / "results_summary.csv")
    require({r["pocket_id"] for r in rows} == selected and len(rows) == len(selected), "Missing/duplicate sampled pockets")
    require(all(not r.get("error") and int(r.get("num_attempts") or 0) > 0 for r in rows),
            "Pocket build/sample failure or zero attempts; not a valid negative experiment")
    require(all(r.get("druglike_gate") == ("on" if second_mode == "old" else "off") and
                r.get("gate_tier", "") == ("0" if second_mode == "old" else "") and
                (r.get("quality_gate") == "off" if int(r.get("num_valid") or 0) else
                 r.get("quality_gate", "") in ("", "off")) for r in rows),
            "Sampler did not apply the prepared gate plan")
    write_json(out / "budget_manifest.json", {"spec_md5": md5(work / "spec.json"), "offset": args.offset,
               "second_gate_mode": second_mode,
               "n_atoms": {p: e["k"] + e["n_free"] + args.offset for p, e in spec["pockets"].items()}})


def pocket_arrays(pdb):
    mol = Chem.MolFromPDBBlock(Path(pdb).read_text(encoding="utf-8"), sanitize=False,
                               removeHs=False, proximityBonding=False)
    require(mol is not None and mol.GetNumConformers() > 0, f"Unreadable pocket PDB: {pdb}")
    idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
    require(bool(idx), f"No pocket heavy atoms: {pdb}")
    pt = Chem.GetPeriodicTable()
    pos = mol.GetConformer().GetPositions()[idx]
    require(np.isfinite(pos).all(), f"Nonfinite pocket coordinates: {pdb}")
    return pos, np.array([pt.GetRvdw(mol.GetAtomWithIdx(i).GetAtomicNum()) for i in idx])


def pocket_geometry(mol, pocket, scale):
    xyz = mol.GetConformer().GetPositions()
    pt = Chem.GetPeriodicTable()
    radii = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    coords, pr = pocket
    ratios = np.linalg.norm(xyz[:, None] - coords[None], axis=-1) / (radii[:, None] + pr[None])
    return {"clash_atoms": int((ratios.min(axis=1) < scale).sum()),
            "clash_fraction": float((ratios.min(axis=1) < scale).mean()),
            "min_vdw_ratio": float(ratios.min())}


def judge_bridge(mol, entry, tol=1e-3):
    xyz, _, nums = flatten(entry)
    pos = mol.GetConformer().GetPositions()
    dist = np.linalg.norm(xyz[:, None] - pos[None], axis=-1)
    mapping = dist.argmin(axis=1).tolist()
    matched = bool((dist.min(axis=1) <= tol).all()) and len(set(mapping)) == len(mapping)
    base = judge(mol, xyz, nums, entry["anchor_bonds"], entry["anchor_aromatic"], tol)
    intact = bool(base["intact"] and matched)
    conn = len(Chem.GetMolFrags(mol)) == 1
    bridge, iface_ok, capacity_ok = False, False, False
    if matched:
        groups, offset, allowed = [], 0, set()
        for f in entry["frags"]:
            count = len(f["elements"])
            groups.append(mapping[offset:offset + count])
            allowed.update(mapping[offset + i] for i in f["iface_local"])
            offset += count
        anchored = set(mapping)
        iface_ok = all(i in allowed for i in anchored for nb in mol.GetAtomWithIdx(i).GetNeighbors()
                       if nb.GetIdx() not in anchored)
        capacity_ok = all(sum(b.GetBondTypeAsDouble() for b in mol.GetAtomWithIdx(i).GetBonds()
                             if b.GetOtherAtomIdx(i) not in anchored)
                          <= float(entry["external_bond_order_capacity"][str(gi)]) + 1e-6
                          for gi, i in enumerate(mapping))
        bridge = bridge_info(mol, groups) is not None
    return {"intact": intact, "connected": conn, "bridge": bridge, "allowed_interfaces": iface_ok,
            "interface_capacity_ok": capacity_ok,
            "bridge_success": bool(intact and conn and bridge and iface_ok and capacity_ok)}


def report(args):
    from optdiffusion import run_benchmark as RB
    work = Path(args.work_dir).resolve()
    spec = load_validated_spec(work, allow_previous_analysis=True)
    plan = gate_plan(spec)
    old_gate_enforced = plan["second_mode"] == "old"
    manifest = read_json(work / "run_manifest.json")
    require(manifest["status"] in ("sampling_complete", "complete"),
            "Sampling not complete; inspect run_manifest.json and budget logs")
    require(manifest["spec_md5"] == md5(work / "spec.json"), "Run/spec mismatch")
    if spec["validation_version"] == VERSION:
        require(manifest.get("gate_plan") == plan, "Run gate plan differs from spec")
    require(0 < args.clash_scale < 1, "clash_scale must be between 0 and 1")
    per_mol, rows, sources = [], [], []
    pockets = {p: pocket_arrays(e["pdb_path"]) for p, e in spec["pockets"].items()}
    for pid, e in spec["pockets"].items():
        m = usable(Chem.MolFromMolBlock(Path(e["source_snapshot"]).read_text(encoding="utf-8"),
                                       sanitize=False, removeHs=False))
        require(m is not None, f"Source snapshot unreadable: {pid}")
        geom = pocket_geometry(m, pockets[pid], args.clash_scale)
        sources.append({"pocket": pid, **geom})
    source_geom = {x["pocket"]: x for x in sources}
    for delta in spec["budget_offsets"]:
        name = budget_name(delta)
        run_dir = work / "runs" / name
        bm = read_json(run_dir / "budget_manifest.json")
        require(bm["spec_md5"] == manifest["spec_md5"] and bm["offset"] == delta, "Budget provenance mismatch")
        if spec["validation_version"] == VERSION:
            require(bm.get("second_gate_mode") == plan["second_mode"], "Budget gate mode differs from spec")
        stats = read_csv(run_dir / "results_summary.csv")
        require(len(stats) == len(spec["pockets"]) and {r["pocket_id"] for r in stats} == set(spec["pockets"]),
                "Result pocket set mismatch")
        for s in stats:
            pid = s["pocket_id"]; e = spec["pockets"][pid]
            require(s.get("druglike_gate") == ("on" if old_gate_enforced else "off"),
                    "Gate configuration drift")
            if old_gate_enforced:
                require(s.get("gate_tier") == "0", "Old gate tier drift")
            else:
                require(s.get("gate_tier", "") == "", "Ungated run has a gate tier")
            if spec["validation_version"] == VERSION:
                require(s.get("quality_gate") == "off" if int(s["num_valid"]) else
                        s.get("quality_gate", "") in ("", "off"),
                        "Quality gate unexpectedly enabled")
            n, attempts = int(s["num_valid"]), int(s["num_attempts"])
            require(attempts > 0, "Zero attempts is not a molecular failure")
            mols = strict_mols(run_dir / pid, n)
            local = []
            for i, mol in enumerate(mols):
                gate_pass = bool(RB.passes_druglike_gate(mol, GATE, 0))
                result = {"budget": name, "offset": delta, "pocket": pid, "mol_index": i,
                          "n_atoms_requested": bm["n_atoms"][pid], "n_atoms_delivered": mol.GetNumAtoms(),
                          "current_gate_pass": gate_pass, "old_gate_pass": gate_pass,
                          "status": ("ok" if gate_pass else
                                     "output_gate_mismatch" if old_gate_enforced else
                                     "old_gate_fail_not_enforced"),
                          **judge_bridge(mol, e), **pocket_geometry(mol, pockets[pid], args.clash_scale)}
                result["atom_count_preserved"] = result["n_atoms_delivered"] == result["n_atoms_requested"]
                result["bridge_success"] = (result["bridge_success"] and
                                            result["atom_count_preserved"] and
                                            (gate_pass or not old_gate_enforced))
                result["source_clash_fraction"] = source_geom[pid]["clash_fraction"]
                result["bridge_no_severe_clash"] = result["bridge_success"] and result["clash_atoms"] == 0
                local.append(result); per_mol.append(result)
            hits = sum(x["bridge_success"] for x in local)
            fit = sum(x["bridge_no_severe_clash"] for x in local)
            old_gate_fail = sum(not x["old_gate_pass"] for x in local)
            gate_mismatch = old_gate_fail if old_gate_enforced else 0
            rows.append({"budget": name, "pocket": pid, "k": e["k"], "free_budget": e["n_free"] + delta,
                         "n_atoms_requested": bm["n_atoms"][pid], "attempts": attempts,
                         "n_saved": n, "n_gated": n if old_gate_enforced else 0,
                         "n_current_gate_pass": n - old_gate_fail,
                         "n_old_gate_pass": n - old_gate_fail, "n_old_gate_fail": old_gate_fail,
                         "n_output_gate_mismatch": gate_mismatch,
                         "n_atom_count_preserved": sum(x["atom_count_preserved"] for x in local),
                         "n_intact": sum(x["intact"] for x in local), "n_bridge_success": hits,
                         "n_bridge_old_gate_pass": sum(x["bridge_success"] and x["old_gate_pass"] for x in local),
                         "n_bridge_old_gate_fail": sum(x["bridge_success"] and not x["old_gate_pass"] for x in local),
                         "n_bridge_no_severe_clash": fit, "success_per_attempt": hits / attempts,
                         "success_per_saved": hits / n if n else "",
                         "success_per_gated": hits / n if old_gate_enforced and n else "",
                         "status": (("zero_gated_output" if old_gate_enforced else "zero_saved_output") if not n else
                                    "output_gate_mismatch_present" if gate_mismatch else
                                    "ok" if old_gate_enforced else "ungated_output")})
    write_csv(work / "source_geometry.csv", sources)
    write_csv(work / "validation_summary.csv", rows)
    if per_mol:
        write_csv(work / "validation_molecules.csv", per_mol)
    totals = []
    for delta in spec["budget_offsets"]:
        name = budget_name(delta); rr = [r for r in rows if r["budget"] == name]
        t = {"budget": name, **{k: sum(r[k] for r in rr) for k in
             ("attempts", "n_saved", "n_gated", "n_current_gate_pass", "n_old_gate_pass",
              "n_old_gate_fail", "n_output_gate_mismatch",
              "n_intact", "n_bridge_success", "n_bridge_old_gate_pass", "n_bridge_old_gate_fail",
              "n_bridge_no_severe_clash")}}
        t["successful_pockets"] = sum(r["n_bridge_success"] > 0 for r in rr)
        t["success_per_attempt"] = t["n_bridge_success"] / t["attempts"]
        totals.append(t)
    write_json(work / "validation_report.json", {"version": VERSION,
               "source_validation_version": spec["validation_version"],
               "gate_plan": plan,
               "analysis_script_md5": md5(Path(__file__)), "spec_md5": md5(work / "spec.json"),
               "analysis_gate_md5": md5(TRAINING / "optdiffusion/run_benchmark.py"),
               "clash_scale": args.clash_scale, "clash_definition": "d < scale * (RDKit vdW radii sum), pocket PDB heavy atoms",
               "binding_affinity_verified": False, "budgets": totals,
               "status": ("complete_with_output_gate_mismatch" if
                          any(t["n_output_gate_mismatch"] for t in totals) else "complete"),
               "interpretation": "All saved outputs counted. The old druglike gate is measured on every output; it is required for bridge success only when second_mode=old. Structural validity, bridge and clash are separate from druglikeness; geometry is not binding affinity."})
    manifest["report_status"] = read_json(work / "validation_report.json")["status"]
    manifest["report_version"] = VERSION
    write_json(work / "run_manifest.json", manifest)
    print(json.dumps(totals, indent=2), flush=True)
    print(f"Report: {work / 'validation_report.json'}", flush=True)


def score(args):
    """Paired current-pose Vina score; no MMFF, no docking, no silent failed scores."""
    from optdiffusion import run_benchmark as RB
    work = Path(args.work_dir).resolve()
    spec = load_validated_spec(work, allow_previous_analysis=True)
    plan = gate_plan(spec)
    old_gate_enforced = plan["second_mode"] == "old"
    require(read_json(work / "run_manifest.json")["status"] == "complete", "Run incomplete")
    structural_report = read_json(work / "validation_report.json")
    require(structural_report["spec_md5"] == md5(work / "spec.json"),
            "Validated structural report missing or from another spec")
    if spec["validation_version"] == VERSION:
        require(structural_report.get("gate_plan") == plan, "Score/report gate plan mismatch")
    exe = args.vina_exe or shutil.which("vina")
    if not exe:
        found = sorted(p for p in Path(args.vina_root).rglob("vina*") if p.is_file() and p.name == "vina")
        require(len(found) == 1, f"Specify --vina_exe explicitly. Candidates: {[str(p) for p in found]}")
        exe = str(found[0])
    require(shutil.which(args.obabel_exe) is not None, "obabel missing from PATH; set --obabel_exe")
    require(shutil.which(exe) is not None, f"Vina executable unavailable: {exe}")
    out = Path(getattr(args, "score_output", "") or (work / "pose_scores")).resolve()
    require(not out.exists(), f"Score output exists: {out}")
    out.mkdir()
    counts, budgets = {}, {}
    for delta in spec["budget_offsets"]:
        name = budget_name(delta)
        stats = read_csv(work / "runs" / name / "results_summary.csv")
        require(len(stats) == len(spec["pockets"]) and {r["pocket_id"] for r in stats} == set(spec["pockets"]),
                f"Score input pocket mismatch: {name}")
        require(all(r.get("druglike_gate") == ("on" if old_gate_enforced else "off") and
                    r.get("gate_tier", "") == ("0" if old_gate_enforced else "") for r in stats),
                f"Score gate configuration drift: {name}")
        counts[name] = {r["pocket_id"]: int(r["num_valid"]) for r in stats}
        bm = read_json(work / "runs" / name / "budget_manifest.json")
        require(bm["spec_md5"] == md5(work / "spec.json") and bm["offset"] == delta,
                f"Score budget provenance mismatch: {name}")
        if spec["validation_version"] == VERSION:
            require(bm.get("second_gate_mode") == plan["second_mode"], "Score budget gate mode mismatch")
        budgets[name] = bm["n_atoms"]
    rows, paired = [], []
    for pid, e in spec["pockets"].items():
        receptor = RB._prep_receptor_pdbqt(e["pdb_path"], str(out / f"{pid}.pdbqt"), args.obabel_exe)
        require(receptor is not None, f"Receptor preparation failed: {pid}")
        ref = RB._read_reference_ligand(Path(e["reference_path"]))
        require(ref is not None, f"Reference unreadable: {pid}")
        center = ref.GetConformer().GetPositions().mean(axis=0)
        src = usable(Chem.MolFromMolBlock(Path(e["source_snapshot"]).read_text(encoding="utf-8"),
                                         sanitize=False, removeHs=False))
        def energy(m):
            return RB._vina_score_mol(m, receptor, center, exe, box_size=25.0,
                                      timeout=120, mmff_relax=False, obabel_exe=args.obabel_exe)
        source_e = energy(src)
        require(source_e is not None and math.isfinite(source_e), f"Source scoring failed: {pid}")
        rows.append({"pocket": pid, "budget": "source", "mol_index": e["source_index"],
                     "score": source_e, "status": "ok", "n_heavy": src.GetNumAtoms()})
        for delta in spec["budget_offsets"]:
            name = budget_name(delta)
            mols = strict_mols(work / "runs" / name / pid, counts[name][pid])
            changes, bridge_changes = [], []
            bridge_old_gate_pass_scored = 0
            gate_mismatch = 0
            old_gate_fail = 0
            requested = int(budgets[name][pid])
            for i, mol in enumerate(mols):
                val = energy(mol)
                ok = val is not None and math.isfinite(val)
                gate_pass = bool(RB.passes_druglike_gate(mol, GATE, 0))
                old_gate_fail += not gate_pass
                gate_mismatch += old_gate_enforced and not gate_pass
                structural = judge_bridge(mol, e)
                structural["atom_count_preserved"] = mol.GetNumAtoms() == requested
                structural["bridge_success"] = (structural["bridge_success"] and
                                                structural["atom_count_preserved"] and
                                                (gate_pass or not old_gate_enforced))
                rows.append({"pocket": pid, "budget": name, "mol_index": i,
                             "score": val if ok else "",
                             "status": ("score_failed" if not ok else
                                        "output_gate_mismatch" if old_gate_enforced and not gate_pass else
                                        "old_gate_fail_not_enforced" if not gate_pass else "ok"),
                             "current_gate_pass": gate_pass, "old_gate_pass": gate_pass,
                             "source_score": source_e, "delta_score": val - source_e if ok else "",
                             "n_heavy": mol.GetNumAtoms(), **structural})
                if ok:
                    changes.append(val - source_e)
                    if structural["bridge_success"]:
                        bridge_changes.append(val - source_e)
                        bridge_old_gate_pass_scored += gate_pass
            paired.append({"pocket": pid, "budget": name, "n_saved": len(mols),
                           "n_gated": len(mols) if old_gate_enforced else 0,
                           "n_old_gate_pass": len(mols) - old_gate_fail,
                           "n_old_gate_fail": old_gate_fail,
                           "n_scored": len(changes), "n_failed": len(mols) - len(changes),
                           "n_output_gate_mismatch": gate_mismatch,
                           "n_bridge_scored": len(bridge_changes),
                           "n_bridge_old_gate_pass_scored": bridge_old_gate_pass_scored,
                           "n_bridge_old_gate_fail_scored": len(bridge_changes) - bridge_old_gate_pass_scored,
                           "median_delta_score": float(np.median(changes)) if changes else "",
                           "fraction_not_worse": sum(x <= 0 for x in changes) / len(changes) if changes else "",
                           "median_delta_score_bridge": float(np.median(bridge_changes)) if bridge_changes else "",
                           "fraction_bridge_not_worse": sum(x <= 0 for x in bridge_changes) / len(bridge_changes)
                           if bridge_changes else ""})
        write_csv(out / "molecules.csv", rows)
        write_csv(out / "paired.csv", paired)
    failures = sum(r["n_failed"] for r in paired)
    write_json(out / "manifest.json", {"vina_exe": str(exe), "obabel_exe": args.obabel_exe,
               "mode": "score_only", "mmff_relax": False, "box_size": 25.0,
               "gate_plan": plan,
               "analysis_gate_md5": md5(TRAINING / "optdiffusion/run_benchmark.py"),
               "spec_md5": md5(work / "spec.json"), "n_failed": failures,
               "n_old_gate_fail": sum(r["n_old_gate_fail"] for r in paired),
               "n_output_gate_mismatch": sum(r["n_output_gate_mismatch"] for r in paired),
               "status": ("incomplete_scores" if failures else
                          "complete_with_output_gate_mismatch" if any(r["n_output_gate_mismatch"] for r in paired)
                          else "complete"),
               "caution": "Current-pose prediction only; not experimental affinity; report atom-count changes."})
    require(failures == 0, f"{failures} scores failed; retained in denominator/status, inspect pose_scores")
    print(f"Paired current-pose scores: {out / 'paired.csv'}")


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="action", required=True)
    p = sub.add_parser("prepare")
    p.add_argument("--source_run", required=True)
    p.add_argument("--benchmark_root", required=True)
    p.add_argument("--work_dir", required=True)
    p.add_argument("--max_pockets", type=int, default=3)
    p.add_argument("--frag_min_atoms", type=int, default=5)
    p.add_argument("--frag_max_atoms", type=int, default=12)
    p.add_argument("--budget_offsets", default="-2,0,2")
    p.add_argument("--source_gate_mode", choices=("old", "off"), default="old",
                   help="old: source must pass tier-0 old gate; off: accept structurally usable ungated source")
    p.add_argument("--second_gate_mode", choices=("old", "off"), default="old",
                   help="old: reject during second-stage sampling; off: measure old gate only after sampling")
    p.add_argument("--allow_legacy_source_without_gate_metadata", action="store_true",
                   help="Explicitly accept a legacy source CSV lacking druglike_gate; recorded as unverified")
    p.set_defaults(func=prepare)
    for name, fn in (("run", run), ("_sample", sample_arm)):
        p = sub.add_parser(name)
        p.add_argument("--work_dir", required=True)
        p.add_argument("--ckpt", required=True)
        p.add_argument("--target_valid", type=int, default=20)
        p.add_argument("--max_rounds", type=int, default=200)
        p.add_argument("--seed", type=int, default=42)
        if name == "_sample":
            p.add_argument("--offset", type=int, required=True)
        p.set_defaults(func=fn)
    p = sub.add_parser("report")
    p.add_argument("--work_dir", required=True)
    p.add_argument("--clash_scale", type=float, default=0.65)
    p.set_defaults(func=report)
    p = sub.add_parser("score")
    p.add_argument("--work_dir", required=True)
    p.add_argument("--vina_exe", default="")
    p.add_argument("--vina_root", default="/nvme/zhaosh/vina")
    p.add_argument("--obabel_exe", default="obabel")
    p.add_argument("--score_output", default="", help="New output directory; allows retrying only the scoring step")
    p.set_defaults(func=score)
    args = ap.parse_args()
    try:
        args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        ap.exit(2, f"[fatal] {exc}\n")


if __name__ == "__main__":
    main()
