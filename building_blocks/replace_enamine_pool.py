#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Search real Enamine replacements across source molecules and BRICS anchor pairs.

This is a prepare-only step. It does not launch flow sampling. Source molecules
come from the ungated first-flow run recorded in a validated self-anchor spec.
Only real catalog reagents and single-handle product cores enter the output
spec. Multi-interface source fragments may nominate one site touching the same
bridge; discarded source bonds are recorded. This does not prove a full route.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import itertools
import json
from pathlib import Path
import shutil

import numpy as np
from rdkit import Chem
import rdkit

import multianchor_validation as V
import replace_enamine_anchors as R
from optdiffusion.anchor_sample import brics_atom_components


def bridging_interface_choices(mol, pair):
    """Choose one site on each anchor touching the same original free bridge."""
    anchors = [set(p) for p in pair]
    free = set(range(mol.GetNumAtoms())) - anchors[0] - anchors[1]
    choices = set()
    for component in V.components(mol, free):
        sites = []
        for fragment in pair:
            sites.append([li for li, atom_id in enumerate(fragment)
                          if any(nb.GetIdx() in component
                                 for nb in mol.GetAtomWithIdx(atom_id).GetNeighbors())])
        choices.update(itertools.product(*sites))
    return sorted(choices)


def select_source_interfaces(entry, choice):
    """Record old boundary sites dropped when mapping one handle per block."""
    selected = copy.deepcopy(entry)
    original = [list(fr["iface_local"]) for fr in selected["frags"]]
    dropped = [[li for li in original[fi] if li != choice[fi]] for fi in range(2)]
    capacities = {key: 0.0 for key in selected["external_bond_order_capacity"]}
    offset = 0
    for fi, fr in enumerate(selected["frags"]):
        local_site = choice[fi]
        V.require(local_site in original[fi], "Selected interface missing from source boundary")
        global_site = offset + local_site
        capacity = float(entry["external_bond_order_capacity"][str(global_site)])
        V.require(capacity > 0, "Selected interface has no external bond-order capacity")
        capacities[str(global_site)] = capacity
        fr["iface_local"] = [local_site]
        offset += len(fr["elements"])
    selected["external_bond_order_capacity"] = capacities
    selected["source_original_iface_local"] = original
    selected["dropped_source_iface_local"] = dropped
    selected["n_dropped_interfaces"] = sum(map(len, dropped))
    selected["interface_policy"] = ("collapsed_to_one_bridge_site" if selected["n_dropped_interfaces"]
                                    else "original_single_interface")
    return selected


def source_pool(base, out, min_atoms, max_atoms, interface_policy):
    """Enumerate source molecules, BRICS pairs and explicit bridge interfaces."""
    entries, variant_owner, rows, source_files = {}, {}, [], []
    for pid, parent in base["pockets"].items():
        expected = int(base["source_rows"][pid]["num_valid"])
        source_dir = Path(base["source_run_dir"]) / pid
        merged = source_dir / "generated_mols.sdf"
        paths = [merged] if merged.is_file() else sorted(source_dir.glob("mol_*.sdf"))
        V.require(bool(paths), f"Missing first-flow SDF records: {pid}")
        file_rows = [{"pocket": pid, "path": str(path), "bytes": path.stat().st_size,
                      "md5": V.md5(path)} for path in paths]
        records = V.source_mol_records(source_dir, expected)
        V.require(all(path.stat().st_size == item["bytes"] and V.md5(path) == item["md5"]
                      for path, item in zip(paths, file_rows)),
                  f"Source SDF changed while reading: {pid}")
        initial = V.usable(Chem.MolFromMolBlock(
            Path(parent["source_snapshot"]).read_text(encoding="utf-8"),
            sanitize=False, removeHs=False))
        initial_index = int(parent["source_index"])
        observed = records[initial_index][0] if 0 <= initial_index < len(records) else None
        V.require(initial is not None and observed is not None and
                  Chem.MolToSmiles(initial) == Chem.MolToSmiles(observed) and
                  np.allclose(initial.GetConformer().GetPositions(),
                              observed.GetConformer().GetPositions(), atol=1e-3),
                  f"First-flow source SDF no longer matches prepared snapshot: {pid}")
        source_files.extend(file_rows)
        V.require(len(records) == expected, f"Source denominator changed: {pid}")
        base_pair = tuple(tuple(f["src_atom_idx"]) for f in parent["frags"])
        for source_index, (mol, input_status) in enumerate(records):
            row = {"pocket": pid, "source_index": source_index,
                   "input_status": input_status, "status": input_status,
                   "n_components": 0, "n_candidate_pairs": 0,
                   "n_single_interface_pairs": 0, "n_multi_interface_pairs": 0,
                   "n_variants": 0, "n_collapsed_variants": 0,
                   "reject_counts": "{}"}
            if input_status != "ok":
                rows.append(row)
                continue
            if len(Chem.GetMolFrags(mol)) != 1:
                row["status"] = "disconnected_source"
                rows.append(row)
                continue
            try:
                components = brics_atom_components(mol)
            except RuntimeError:
                row["status"] = "no_brics_cut"
                rows.append(row)
                continue
            row["n_components"] = len(components)
            eligible = sorted((p for p in components if min_atoms <= len(p) <= max_atoms),
                              key=lambda p: (-len(p), tuple(p)))
            reject = Counter()
            source_snapshot = None
            for pair_index, pair in enumerate(itertools.combinations(eligible, 2)):
                row["n_candidate_pairs"] += 1
                info = V.bridge_info(mol, pair)
                if info is None:
                    reject["not_a_bridge"] += 1
                    continue
                k = sum(map(len, pair))
                if info["n_free"] <= 0 or not 6 <= k + info["n_free"] <= 60:
                    reject["budget_out_of_range"] += 1
                    continue
                try:
                    entry = V.entry_for(mol, pair, "")
                except (RuntimeError, ValueError):
                    reject["invalid_spec"] += 1
                    continue
                multi = any(len(f["iface_local"]) != 1 for f in entry["frags"])
                row["n_multi_interface_pairs" if multi else "n_single_interface_pairs"] += 1
                if multi and interface_policy == "single_only":
                    reject["multiple_interfaces"] += 1
                    continue
                choices = bridging_interface_choices(mol, pair)
                V.require(bool(choices), "Bridge pair has no shared free-component interface")
                if source_snapshot is None:
                    source_snapshot = out / "source_pool" / pid / f"source_{source_index:04d}.sdf"
                    source_snapshot.parent.mkdir(parents=True, exist_ok=True)
                    with source_snapshot.open("w", encoding="utf-8") as fh:
                        writer = Chem.SDWriter(fh)
                        writer.write(mol)
                        writer.close()
                entry.update(info)
                entry.update({"k": k, "cover": k / mol.GetNumAtoms(),
                              "source_index": source_index,
                              "src_id": f"{base['source_run_dir']}/{pid}#read_index={source_index}",
                              "source_snapshot": str(source_snapshot),
                              "source_md5": V.md5(source_snapshot),
                              "pdb_path": parent["pdb_path"], "pdb_md5": parent["pdb_md5"],
                              "reference_path": parent["reference_path"],
                              "reference_md5": parent["reference_md5"],
                              "source_pair_index": pair_index,
                              "same_as_initial_pair": (tuple(tuple(f["src_atom_idx"])
                                                             for f in entry["frags"]) == base_pair and
                                                       source_index == parent["source_index"])})
                for choice_index, choice in enumerate(choices):
                    vid = (f"{pid}__source{source_index:04d}_pair{pair_index:02d}"
                           f"_iface{choice_index:02d}")
                    V.require(vid not in entries, f"Duplicate source variant: {vid}")
                    variant = select_source_interfaces(entry, choice)
                    variant["interface_choice_index"] = choice_index
                    entries[vid] = variant
                    variant_owner[vid] = pid
                    row["n_variants"] += 1
                    row["n_collapsed_variants"] += bool(variant["n_dropped_interfaces"])
            row["reject_counts"] = json.dumps(dict(reject), sort_keys=True)
            row["status"] = "has_variants" if row["n_variants"] else "no_eligible_pair"
            rows.append(row)
    V.require(len(rows) == sum(int(base["source_rows"][pid]["num_valid"])
                               for pid in base["pockets"]), "Source record ledger is incomplete")
    return entries, variant_owner, rows, source_files


def evenly_spaced_variants(entries, owner, cap):
    """Bound scan cost while sampling across the full source/pair enumeration."""
    if cap == 0:
        return entries, owner, {pid: sum(p == pid for p in owner.values())
                                for pid in dict.fromkeys(owner.values())}
    chosen = set()
    for pid in dict.fromkeys(owner.values()):
        ids = [vid for vid in entries if owner[vid] == pid]
        if len(ids) <= cap:
            chosen.update(ids)
        elif cap == 1:
            chosen.add(ids[(len(ids) - 1) // 2])
        else:
            chosen.update(ids[round(i * (len(ids) - 1) / (cap - 1))] for i in range(cap))
    selected = {vid: entry for vid, entry in entries.items() if vid in chosen}
    counts = Counter(owner[vid] for vid in selected)
    return selected, {vid: owner[vid] for vid in selected}, dict(counts)


def candidate_pair(placed, original, args):
    pairs = []
    for a in placed[0]:
        for b in placed[1]:
            if R.pair_clash(a, b, args.clash_scale):
                continue
            total = a["core"].GetNumAtoms() + b["core"].GetNumAtoms() + original["n_free"]
            if not 6 <= total <= 60:
                continue
            strict = all(hit["rmsd"] <= 1.5 and
                         abs(hit["core"].GetNumAtoms() - len(original["frags"][fi]["elements"])) <= 2
                         for fi, hit in enumerate((a, b)))
            rank = (0 if strict else 1, a["clash_atoms"] + b["clash_atoms"],
                    -(a["similarity"] + b["similarity"]), a["rmsd"] + b["rmsd"],
                    a["reagent_id"], b["reagent_id"])
            pairs.append((rank, (a, b), strict))
    return min(pairs, default=None, key=lambda x: x[0])


def prepare(args):
    base_work = Path(args.self_work_dir).resolve()
    library = Path(args.enamine_sdf).resolve()
    out = Path(args.out_work_dir).resolve()
    V.require(library.is_file() and library.stat().st_size > 0, f"Missing Enamine SDF: {library}")
    V.require(not out.exists(), f"Output already exists: {out}")
    V.require(0 < args.frag_min_atoms <= args.frag_max_atoms and
              args.interface_policy in {"single_only", "collapse"} and
              args.max_variants_per_pocket >= 0,
              "Invalid source pool limits")
    V.require(args.top_k > 0 and args.max_geometry_attempts > 0 and args.n_conformers > 0 and
              0 <= args.max_size_delta <= 5 and args.max_ref == 0,
              "Invalid retrieval/geometry limits")
    V.require(0 <= args.min_similarity <= 1 and args.max_rmsd > 0 and
              0 < args.clash_scale < 1 and args.max_anchor_clash_atoms >= 0,
              "Invalid chemistry/geometry thresholds")
    base = V.load_validated_spec(base_work)
    V.require(base["gate_plan"]["source_mode"] == "off" and
              base["gate_plan"]["second_mode"] == "off", "Expected ungated two-stage source plan")
    V.require(all(V.md5(Path(base["source_run_dir"]) / item["name"]) == item["md5"]
                  for item in base["source_summary_files"]),
              "First-flow source summary changed since self-anchor prepare")
    library_stat = library.stat()
    out.mkdir(parents=True)
    entries, owner, source_rows, source_files = source_pool(base, out, args.frag_min_atoms,
                                                           args.frag_max_atoms,
                                                           args.interface_policy)
    total_variants = len(entries)
    total_collapsed = sum(bool(e["n_dropped_interfaces"]) for e in entries.values())
    entries, owner, selected_counts = evenly_spaced_variants(entries, owner,
                                                              args.max_variants_per_pocket)
    selected_by_source = Counter((owner[vid], entry["source_index"])
                                 for vid, entry in entries.items())
    for row in source_rows:
        row["n_selected_variants"] = selected_by_source[(row["pocket"], row["source_index"])]
    V.write_csv(out / "replacement_source_pool.csv", source_rows)
    V.require(bool(entries), "No eligible BRICS anchor pairs; see replacement_source_pool.csv")
    queries = R.source_queries({"pockets": entries}, R.FPMaker())
    preflight = [{"pocket": owner[vid], "variant": vid,
                  "source_index": entry["source_index"], "pair_index": entry["source_pair_index"],
                  "fragment": fi, "status": q["status"], "reason": q.get("reason", ""),
                  "source_smiles": fr["smiles"], "fragment_atoms": len(fr["elements"]),
                  "same_as_initial_pair": entry["same_as_initial_pair"],
                  "interface_choice_index": entry["interface_choice_index"],
                  "interface_policy": entry["interface_policy"],
                  "selected_iface_local": fr["iface_local"][0],
                  "source_original_iface_local": json.dumps(entry["source_original_iface_local"][fi]),
                  "dropped_source_iface_local": json.dumps(entry["dropped_source_iface_local"][fi]),
                  "n_dropped_interfaces": len(entry["dropped_source_iface_local"][fi])}
                 for vid, entry in entries.items()
                 for fi, fr in enumerate(entry["frags"])
                 for q in [queries[(vid, fi)]]]
    V.write_csv(out / "replacement_source_preflight.csv", preflight)
    usable_variant_ids = {vid for vid in entries
                          if queries[(vid, 0)]["status"] == "ok" and
                          queries[(vid, 1)]["status"] == "ok"}
    V.require(bool(usable_variant_ids),
              "No usable two-anchor variants; see replacement_source_preflight.csv")
    print(f"Enumerated {total_variants} anchor-pair variants from {len(source_rows)} first-flow molecules; "
          f"selected {len(entries)} ({len(usable_variant_ids)} usable) across "
          f"{len(base['pockets'])} real pockets for stock scan", flush=True)
    scan_queries = {key: q for key, q in queries.items() if key[0] in usable_variant_ids}
    buckets, scan_counts = R.scan_library(library, scan_queries, args.top_k, args.min_similarity,
                                          args.max_ref, args.max_size_delta)
    V.require(library.stat().st_size == library_stat.st_size and
              library.stat().st_mtime_ns == library_stat.st_mtime_ns,
              "Enamine SDF changed during full-library scan")
    V.require(all(Path(item["path"]).stat().st_size == item["bytes"] and
                  V.md5(item["path"]) == item["md5"] for item in source_files),
              "First-flow source SDF changed during replacement scan")
    pocket_geometry = {pid: V.pocket_arrays(entry["pdb_path"])
                       for pid, entry in base["pockets"].items()}
    best_by_pocket = {}
    variant_rows, candidates = [], []
    for vid, original in entries.items():
        pid = owner[vid]
        placed = []
        for fi in range(2):
            q = queries[(vid, fi)]
            if vid not in usable_variant_ids or q["status"] != "ok":
                placed.append([])
                q["geometry_failures"] = {}
                continue
            hits, failures = R.placed_candidates(q, buckets[(vid, fi)], pocket_geometry[pid], args)
            placed.append(hits)
            q["geometry_failures"] = failures
            for hit in hits:
                candidates.append({"pocket": pid, "variant": vid,
                                   "source_index": original["source_index"], "fragment": fi,
                                   "interface_policy": original["interface_policy"],
                                   "n_dropped_interfaces": original["n_dropped_interfaces"],
                                   "reagent_id": hit["reagent_id"], "handle": hit["handle"],
                                   "path_tanimoto": hit["similarity"], "pose_rmsd": hit["rmsd"],
                                   "retrieval_rank": hit["retrieval_rank"],
                                   "geometry_rank": hit["geometry_rank"],
                                   "source_fragment_atoms": len(original["frags"][fi]["elements"]),
                                   "product_core_atoms": hit["core"].GetNumAtoms(),
                                   "changed_atoms": hit["changed_atoms"],
                                   "clash_atoms": hit["clash_atoms"]})
        pair = candidate_pair(placed, original, args)
        if pair is not None:
            rank, chosen, strict = pair
            full_rank = (*rank[:4], original["source_index"], original["source_pair_index"],
                         *rank[4:])
            if pid not in best_by_pocket or full_rank < best_by_pocket[pid][0]:
                best_by_pocket[pid] = (full_rank, vid, chosen, strict)
        status = ("pair_found" if pair is not None else
                  "no_replacement_pair" if all(placed) else "missing_replacement_fragment")
        variant_rows.append({"pocket": pid, "variant": vid, "source_index": original["source_index"],
                             "pair_index": original["source_pair_index"],
                             "same_as_initial_pair": original["same_as_initial_pair"],
                             "interface_choice_index": original["interface_choice_index"],
                             "interface_policy": original["interface_policy"],
                             "n_dropped_interfaces": original["n_dropped_interfaces"],
                             "status": status, "n_candidates_0": len(placed[0]),
                             "n_candidates_1": len(placed[1]),
                             "n_retrieved_0": len(buckets.get((vid, 0), {})),
                             "n_retrieved_1": len(buckets.get((vid, 1), {})),
                             "geometry_diagnostics_0": json.dumps(queries[(vid, 0)].get("geometry_failures", {})),
                             "geometry_diagnostics_1": json.dumps(queries[(vid, 1)].get("geometry_failures", {})),
                             "source_status_0": queries[(vid, 0)]["status"],
                             "source_status_1": queries[(vid, 1)]["status"],
                             "passes_v2_size_rmsd": pair[2] if pair else False,
                             "reagent_ids": "|".join(h["reagent_id"] for h in pair[1]) if pair else ""})
    V.write_csv(out / "replacement_variant_selection.csv", variant_rows)
    if candidates:
        V.write_csv(out / "replacement_candidates.csv", candidates)
    final_entries, summary = {}, []
    for pid in base["pockets"]:
        variants = [r for r in variant_rows if r["pocket"] == pid]
        source_records = [r for r in source_rows if r["pocket"] == pid]
        selected = best_by_pocket.get(pid)
        if selected is not None:
            _, vid, chosen, strict = selected
            original = entries[vid]
            entry = R.substituted_entry(original, chosen)
            snapshot = out / "sources" / f"{pid}.sdf"
            snapshot.parent.mkdir(exist_ok=True)
            shutil.copy2(original["source_snapshot"], snapshot)
            entry["source_snapshot"] = str(snapshot)
            entry["source_md5"] = V.md5(snapshot)
            final_entries[pid] = entry
        summary.append({"pocket": pid, "status": "selected" if selected else "no_replacement_pair",
                        "n_source_records": len(source_records),
                        "n_usable_source_records": sum(r["input_status"] == "ok" for r in source_records),
                        "n_source_with_eligible_pair": sum(r["n_variants"] > 0 for r in source_records),
                        "n_anchor_pair_variants_total": sum(r["n_variants"] for r in source_records),
                        "n_anchor_pair_variants_collapsed_total": sum(r["n_collapsed_variants"] for r in source_records),
                        "n_anchor_pair_variants_selected": len(variants),
                        "n_anchor_pair_variants_collapsed_selected": sum(r["n_dropped_interfaces"] > 0 for r in variants),
                        "n_anchor_pair_variants_usable": sum(r["variant"] in usable_variant_ids
                                                             for r in variants),
                        "n_anchor_pair_variants_collapsed_usable": sum(r["variant"] in usable_variant_ids and
                                                                          r["n_dropped_interfaces"] > 0
                                                                          for r in variants),
                        "n_variants_with_two_replacements": sum(r["status"] == "pair_found" for r in variants),
                        "n_collapsed_variants_with_two_replacements": sum(r["status"] == "pair_found" and
                                                                            r["n_dropped_interfaces"] > 0
                                                                            for r in variants),
                        "selected_source_index": entries[selected[1]]["source_index"] if selected else "",
                        "selected_pair_index": entries[selected[1]]["source_pair_index"] if selected else "",
                        "selected_interface_policy": entries[selected[1]]["interface_policy"] if selected else "",
                        "selected_n_dropped_interfaces": entries[selected[1]]["n_dropped_interfaces"] if selected else "",
                        "selected_same_as_initial_pair": entries[selected[1]]["same_as_initial_pair"] if selected else "",
                        "selected_passes_v2_size_rmsd": selected[3] if selected else "",
                        "selected_retrieval_ranks": "|".join(str(h["retrieval_rank"])
                                                               for h in selected[2]) if selected else "",
                        "selected_geometry_ranks": "|".join(str(h["geometry_rank"])
                                                              for h in selected[2]) if selected else "",
                        "reagent_ids": "|".join(h["reagent_id"] for h in selected[2]) if selected else "",
                        "handles": "|".join(h["handle"] for h in selected[2]) if selected else ""})
    V.write_csv(out / "replacement_selection.csv", summary)
    criteria = {"frag_min_atoms": args.frag_min_atoms, "frag_max_atoms": args.frag_max_atoms,
                "interface_policy": args.interface_policy,
                "max_variants_per_pocket": args.max_variants_per_pocket,
                "variant_sample_rule": "evenly spaced over all eligible source-index/pair-index variants",
                "top_k": args.top_k, "max_geometry_attempts": args.max_geometry_attempts,
                "min_similarity": args.min_similarity, "max_rmsd": args.max_rmsd,
                "max_size_delta": args.max_size_delta, "clash_scale": args.clash_scale,
                "max_anchor_clash_atoms": args.max_anchor_clash_atoms,
                "n_conformers": args.n_conformers, "seed": args.seed}
    manifest = {"version": "enamine-pool-multi-interface-20260930-v4",
                "source_spec_md5": V.md5(base_work / "spec.json"),
                "enamine_sdf": str(library), "enamine_bytes": library.stat().st_size,
                "enamine_md5": R.md5_stream(library),
                "pool_script_md5": V.md5(__file__), "replacement_core_md5": V.md5(R.__file__),
                "retrieval_dependency_md5": V.md5(R.EN.__file__),
                "rdkit_version": rdkit.__version__, "criteria": criteria,
                "source_files": source_files,
                "scan_counts": scan_counts, "n_source_pockets": len(base["pockets"]),
                "n_source_records": len(source_rows),
                "n_anchor_pair_variants_total": total_variants,
                "n_anchor_pair_variants_collapsed_total": total_collapsed,
                "n_anchor_pair_variants_selected": len(entries),
                "n_anchor_pair_variants_collapsed_selected": sum(bool(e["n_dropped_interfaces"])
                                                                 for e in entries.values()),
                "n_anchor_pair_variants_usable": len(usable_variant_ids),
                "n_anchor_pair_variants_collapsed_usable": sum(vid in usable_variant_ids and
                                                               bool(e["n_dropped_interfaces"])
                                                               for vid, e in entries.items()),
                "selected_variants_by_pocket": selected_counts,
                "n_replaced_pockets": len(final_entries), "max_ref": args.max_ref,
                "complete_library_scan": args.max_ref == 0}
    V.write_json(out / "replacement_scan.json", manifest)
    V.require(bool(final_entries), "No pocket has two replaced anchors; see replacement_selection.csv")
    new_spec = copy.deepcopy(base)
    new_spec["pockets"] = final_entries
    new_spec["selection"] = {"rule": "all first-flow source records and eligible BRICS pairs; multi-interface sources may collapse to one shared-bridge site per anchor; real Enamine product cores with topology, pose and clash checks",
                             "parent_selection": base["selection"]}
    new_spec["replacement"] = {**manifest,
                               "caution": "Collapsed source interfaces remove original source bonds; real building-block anchors do not establish a synthetic route or retained binding affinity."}
    V.write_json(out / "spec.json", new_spec)
    V.load_validated_spec(out)
    print(f"Replaced two anchors in {len(final_entries)}/{len(base['pockets'])} real pockets; "
          f"see {out / 'replacement_selection.csv'}", flush=True)


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self_work_dir", required=True)
    ap.add_argument("--enamine_sdf", required=True)
    ap.add_argument("--out_work_dir", required=True)
    ap.add_argument("--frag_min_atoms", type=int, default=4)
    ap.add_argument("--frag_max_atoms", type=int, default=14)
    ap.add_argument("--interface_policy", choices=("single_only", "collapse"), default="collapse",
                    help="Collapse multi-interface sources to one bridge-connected site per block")
    ap.add_argument("--max_variants_per_pocket", type=int, default=40,
                    help="After enumerating all sources/pairs, evenly sample this many per pocket; 0 scans all")
    ap.add_argument("--top_k", type=int, default=200)
    ap.add_argument("--max_geometry_attempts", type=int, default=30,
                    help="Maximum topology-compatible candidates embedded per source fragment")
    ap.add_argument("--min_similarity", type=float, default=0.0)
    ap.add_argument("--max_rmsd", type=float, default=2.0)
    ap.add_argument("--max_size_delta", type=int, default=3)
    ap.add_argument("--clash_scale", type=float, default=0.65)
    ap.add_argument("--max_anchor_clash_atoms", type=int, default=0)
    ap.add_argument("--n_conformers", type=int, default=4)
    ap.add_argument("--max_ref", type=int, default=0,
                    help="Must remain 0; partial stock scans cannot estimate pocket coverage")
    ap.add_argument("--seed", type=int, default=42)
    prepare(ap.parse_args())


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"[fatal] {exc}")
