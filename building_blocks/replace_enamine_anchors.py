#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Build a real two-Enamine-block anchor spec from a prepared self-anchor spec.

Only supported reagent handles are converted to product-side anchors: aryl
Cl/Br/I, carboxylic acid OH, and free non-amide amine. A candidate must share
most of the source-fragment graph after handle conversion, with a real atom or
substituent change and the reaction site mapped to the original linker
interface. The second atom budget follows the actual replacement size. This tests actual replacement;
it does not claim a complete synthetic route for the generated linker.
"""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import copy
import csv
import hashlib
import math
from pathlib import Path
import shutil

import numpy as np
import rdkit
from rdkit import Chem, DataStructs
from rdkit.Chem import AllChem, rdFMCS

import multianchor_validation as V
import enamine_similarity as EN
from enamine_similarity import FPMaker, iter_ref, largest_fragment

SUPPORTED = {"C", "N", "O", "F", "P", "S", "Cl", "Br", "I"}
ARYL_HALIDE = Chem.MolFromSmarts("[c]-[Cl,Br,I]")
ACID = Chem.MolFromSmarts("[CX3](=[OX1])[OX2H1]")


def md5_stream(path):
    digest = hashlib.md5()
    with Path(path).open("rb") as fh:
        for chunk in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def strip_atoms(mol, removed, interface):
    rw = Chem.RWMol(mol)
    for i in sorted(removed, reverse=True):
        rw.RemoveAtom(i)
    core = rw.GetMol()
    Chem.SanitizeMol(core)
    core.RemoveAllConformers()
    new_interface = interface - sum(i < interface for i in removed)
    return core, new_interface


def is_free_amine(atom):
    if atom.GetSymbol() != "N" or atom.GetIsAromatic() or atom.GetFormalCharge() != 0:
        return False
    if atom.GetTotalNumHs() < 1:
        return False
    for nb in atom.GetNeighbors():
        if nb.GetSymbol() in ("C", "S") and any(
                bond.GetBondTypeAsDouble() == 2 and bond.GetOtherAtom(nb).GetSymbol() in ("O", "S")
                for bond in nb.GetBonds()):
            return False
    return True


def reagent_cores(raw):
    """Yield explicit reagent-to-product transformations, never arbitrary trimming."""
    mol = Chem.RemoveHs(Chem.Mol(largest_fragment(raw)))
    Chem.SanitizeMol(mol)
    seen = set()
    choices = []
    for site, leaving in mol.GetSubstructMatches(ARYL_HALIDE):
        choices.append(("aryl_halide", site, [leaving]))
    for site, _, leaving in mol.GetSubstructMatches(ACID):
        choices.append(("carboxylic_acid", site, [leaving]))
    for atom in mol.GetAtoms():
        if is_free_amine(atom):
            choices.append(("free_amine", atom.GetIdx(), []))
    for handle, site, removed in choices:
        try:
            core, iface = strip_atoms(mol, removed, site)
        except Exception:
            continue
        if (len(Chem.GetMolFrags(core)) != 1 or core.GetNumAtoms() != core.GetNumHeavyAtoms()
                or not all(a.GetSymbol() in SUPPORTED for a in core.GetAtoms())):
            continue
        key = (Chem.MolToSmiles(core), iface, handle)
        if key in seen:
            continue
        seen.add(key)
        yield core, iface, handle


def fragment_from_source(source, atom_ids):
    keep = set(atom_ids)
    rw = Chem.RWMol(source)
    for i in range(source.GetNumAtoms() - 1, -1, -1):
        if i not in keep:
            rw.RemoveAtom(i)
    frag = rw.GetMol()
    # A BRICS component can inherit aromatic flags from the parent while its
    # isolated subgraph cannot be kekulized. Keep its original aromatic bonds
    # and sanitize every other property; do not invent a different bond graph.
    Chem.SanitizeMol(frag, sanitizeOps=(Chem.SanitizeFlags.SANITIZE_ALL ^
                                      Chem.SanitizeFlags.SANITIZE_KEKULIZE))
    V.require(frag.GetNumConformers() == 1 and frag.GetNumAtoms() == len(keep),
              "Source fragment lost its three-dimensional atom mapping")
    return frag, {old: local for local, old in enumerate(sorted(keep))}


def source_queries(spec, fp_maker):
    queries = {}
    for pid, entry in spec["pockets"].items():
        source = V.usable(Chem.MolFromMolBlock(Path(entry["source_snapshot"]).read_text(encoding="utf-8"),
                                                sanitize=False, removeHs=False))
        V.require(source is not None and V.md5(entry["source_snapshot"]) == entry["source_md5"],
                  f"Changed/unreadable source snapshot: {pid}")
        V.require(len(entry["frags"]) == 2, f"Expected exactly two source anchors: {pid}")
        for fi, fr in enumerate(entry["frags"]):
            key = (pid, fi)
            if len(fr["iface_local"]) != 1:
                queries[key] = {"status": "source_has_multiple_interfaces"}
                continue
            try:
                atom_ids = [int(i) for i in fr["src_atom_idx"]]
                mol, old_to_new = fragment_from_source(source, atom_ids)
                iface = old_to_new[atom_ids[int(fr["iface_local"][0])]]
                queries[key] = {"status": "ok", "mol": mol, "fp": fp_maker(mol)[1],
                                "smiles": Chem.MolToSmiles(mol), "iface": iface,
                                "source_ids": sorted(atom_ids), "source_entry": fr,
                                "size": mol.GetNumAtoms(), "bonds": mol.GetNumBonds()}
            except (RuntimeError, ValueError, IndexError, KeyError) as exc:
                queries[key] = {"status": "source_fragment_unusable", "reason": str(exc)}
    return queries


def retain_candidate(bucket, hit, top_k):
    key = (hit["core_smiles"], hit["iface"], hit["handle"])
    if key in bucket:
        return
    if len(bucket) >= top_k:
        worst = min(bucket, key=lambda k: (bucket[k]["similarity"], k))
        if hit["similarity"] <= bucket[worst]["similarity"]:
            return
        del bucket[worst]
    bucket[key] = hit


def scan_library(path, queries, top_k, min_similarity, max_ref, max_size_delta=2):
    maker = FPMaker()
    by_size = defaultdict(list)
    for key, q in queries.items():
        if q["status"] == "ok":
            for size in range(max(1, q["size"] - max_size_delta), q["size"] + max_size_delta + 1):
                by_size[size].append(key)
    buckets = {key: {} for key in queries}
    counts = Counter()
    for raw, rid in iter_ref(str(path), 0, 1):
        counts["library_records"] += 1
        if max_ref and counts["library_records"] > max_ref:
            counts["library_records"] -= 1
            break
        if raw is None:
            counts["unreadable_reagent"] += 1
            continue
        if rid.startswith("ref") and rid[3:].isdigit():
            counts["missing_catalog_id"] += 1
            continue
        try:
            reagent_smiles = Chem.MolToSmiles(largest_fragment(raw))
            variants = list(reagent_cores(raw))
        except Exception:
            counts["invalid_reagent"] += 1
            continue
        for core, iface, handle in variants:
            counts["reactive_variants"] += 1
            keys = by_size.get(core.GetNumAtoms(), [])
            if not keys:
                continue
            _, fp = maker(core)
            core_smiles = Chem.MolToSmiles(core)
            for key in keys:
                q = queries[key]
                if core_smiles == q["smiles"]:
                    counts["identical_core_skipped"] += 1
                    continue
                if core.GetAtomWithIdx(iface).GetSymbol() != q["mol"].GetAtomWithIdx(q["iface"]).GetSymbol():
                    continue
                sim = float(DataStructs.TanimotoSimilarity(q["fp"], fp))
                if sim < min_similarity:
                    continue
                hit = {"core": core, "core_smiles": core_smiles, "reagent_smiles": reagent_smiles,
                       "reagent_id": rid, "iface": iface, "handle": handle, "similarity": sim}
                retain_candidate(buckets[key], hit, top_k)
                counts["retrieval_hits"] += 1
        if counts["library_records"] % 100000 == 0:
            print(f"scanned {counts['library_records']} Enamine records", flush=True)
    V.require(counts["library_records"] > 0, "No Enamine records read")
    return buckets, dict(counts)


def candidate_mappings(q, hit):
    """Require a shared product graph with the reagent handle at the source interface."""
    source, core = q["mol"], hit["core"]
    mcs = rdFMCS.FindMCS([source, core], atomCompare=rdFMCS.AtomCompare.CompareAny,
                         bondCompare=rdFMCS.BondCompare.CompareOrderExact,
                         ringMatchesRingOnly=True, completeRingsOnly=True, timeout=2)
    if (mcs.canceled or mcs.numAtoms < math.ceil(0.75 * source.GetNumAtoms())
            or mcs.numAtoms < math.ceil(0.75 * core.GetNumAtoms())
            or mcs.numBonds < min(source.GetNumBonds(), core.GetNumBonds()) - 2):
        return None, "topology_mismatch"
    pattern = Chem.MolFromSmarts(mcs.smartsString)
    src_matches = source.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    dst_matches = core.GetSubstructMatches(pattern, uniquify=False, maxMatches=32)
    mappings = []
    for sm in src_matches:
        if q["iface"] not in sm:
            continue
        iface_pattern = sm.index(q["iface"])
        for dm in dst_matches:
            if dm[iface_pattern] == hit["iface"]:
                mappings.append((sm, dm))
    if not mappings:
        return None, "interface_mismatch"
    return mappings, "ok"


def align_candidate(q, hit, n_conformers, seed, mappings=None):
    """Map the full product graph and interface; choose lowest-RMSD 3D placement."""
    if mappings is None:
        mappings, status = candidate_mappings(q, hit)
        if mappings is None:
            return None, status
    source, core = q["mol"], hit["core"]
    embedded = Chem.AddHs(Chem.Mol(core))
    params = AllChem.ETKDGv3()
    params.randomSeed = seed
    params.numThreads = 1
    ids = list(AllChem.EmbedMultipleConfs(embedded, numConfs=n_conformers, params=params))
    if not ids:
        return None, "embedding_failed"
    src_pos = source.GetConformer().GetPositions()
    best = None
    for cid in ids:
        pos = embedded.GetConformer(cid).GetPositions()[:core.GetNumAtoms()]
        for sm, dm in mappings:
            fixed = src_pos[list(sm)]
            moving = pos[list(dm)]
            mc, fc = moving.mean(axis=0), fixed.mean(axis=0)
            u, _, vt = np.linalg.svd((moving - mc).T @ (fixed - fc))
            sign = 1.0 if np.linalg.det(u @ vt) >= 0 else -1.0
            rot = u @ np.diag([1.0, 1.0, sign]) @ vt
            aligned = (pos - mc) @ rot + fc
            rmsd = float(np.sqrt(np.mean(np.sum((aligned[list(dm)] - fixed) ** 2, axis=1))))
            mapping = {d: s for s, d in zip(sm, dm)}
            changed = (sum(core.GetAtomWithIdx(d).GetAtomicNum() != source.GetAtomWithIdx(s).GetAtomicNum()
                           for d, s in mapping.items())
                       + source.GetNumAtoms() - len(mapping) + core.GetNumAtoms() - len(mapping))
            if changed == 0:
                continue
            if best is None or rmsd < best["rmsd"]:
                best = {"xyz": aligned, "rmsd": rmsd, "changed_atoms": changed,
                        "source_map": [q["source_ids"][mapping[d]] if d in mapping else None
                                       for d in range(core.GetNumAtoms())]}
    return (best, "ok") if best is not None else (None, "no_real_substitution")


def clash_count(mol, xyz, pocket, scale):
    pt = Chem.GetPeriodicTable()
    radii = np.array([pt.GetRvdw(a.GetAtomicNum()) for a in mol.GetAtoms()])
    pos, protein_radii = pocket
    ratio = np.linalg.norm(xyz[:, None] - pos[None], axis=-1) / (radii[:, None] + protein_radii[None])
    return int((ratio.min(axis=1) < scale).sum())


def placed_candidates(q, bucket, pocket, args):
    source_clash = clash_count(q["mol"], q["mol"].GetConformer().GetPositions(), pocket, args.clash_scale)
    good, failures = [], Counter()
    ranked = sorted(bucket.values(), key=lambda h: (-h["similarity"], h["reagent_id"]))
    n_geometry = 0
    n_examined = 0
    for retrieval_rank, hit in enumerate(ranked, 1):
        if n_geometry >= args.max_geometry_attempts:
            break
        n_examined += 1
        mappings, status = candidate_mappings(q, hit)
        if mappings is None:
            failures[status] += 1
            continue
        n_geometry += 1
        pose, status = align_candidate(q, hit, args.n_conformers, args.seed, mappings=mappings)
        if pose is None:
            failures[status] += 1
            continue
        if pose["rmsd"] > args.max_rmsd:
            failures["pose_rmsd"] += 1
            continue
        clashes = clash_count(hit["core"], pose["xyz"], pocket, args.clash_scale)
        if clashes > args.max_anchor_clash_atoms:
            failures["pocket_severe_clash"] += 1
            continue
        good.append({**hit, **pose, "clash_atoms": clashes, "source_clash_atoms": source_clash,
                     "retrieval_rank": retrieval_rank, "geometry_rank": n_geometry})
    good.sort(key=lambda h: (h["clash_atoms"], -h["similarity"], h["rmsd"], h["reagent_id"]))
    failures["n_geometry_attempts"] = n_geometry
    failures["n_retrieved_examined"] = n_examined
    return good, dict(failures)


def pair_clash(a, b, scale):
    pt = Chem.GetPeriodicTable()
    ar = np.array([pt.GetRvdw(x.GetAtomicNum()) for x in a["core"].GetAtoms()])
    br = np.array([pt.GetRvdw(x.GetAtomicNum()) for x in b["core"].GetAtoms()])
    ratio = np.linalg.norm(a["xyz"][:, None] - b["xyz"][None], axis=-1) / (ar[:, None] + br[None])
    return bool((ratio < scale).any())


def substituted_entry(original, chosen):
    entry = copy.deepcopy(original)
    frags, bonds, aromatic, capacities, metadata = [], [], [], {}, []
    offset = 0
    for fi, hit in enumerate(chosen):
        mol = hit["core"]
        frags.append({"smiles": hit["core_smiles"],
                      "elements": [a.GetSymbol() for a in mol.GetAtoms()],
                      "xyz": hit["xyz"].tolist(), "iface_local": [hit["iface"]],
                      "mapped_source_atom_idx": hit["source_map"]})
        for bond in mol.GetBonds():
            bonds.append([offset + bond.GetBeginAtomIdx(), offset + bond.GetEndAtomIdx(),
                          str(bond.GetBondType()), bool(bond.GetIsAromatic())])
        aromatic.extend(offset + a.GetIdx() for a in mol.GetAtoms() if a.GetIsAromatic())
        source_iface = original["frags"][fi]["iface_local"][0]
        old_offset = sum(len(fr["elements"]) for fr in original["frags"][:fi])
        cap = float(original["external_bond_order_capacity"][str(old_offset + source_iface)])
        V.require(cap > 0, "Source interface has no external bond-order capacity")
        # Every supported reagent transformation exposes one attachment bond.
        # Do not inherit a multi-bond source interface as extra product capacity.
        product_cap = 1.0
        for i in range(mol.GetNumAtoms()):
            capacities[str(offset + i)] = product_cap if i == hit["iface"] else 0.0
        metadata.append({"reagent_id": hit["reagent_id"], "reagent_smiles": hit["reagent_smiles"],
                         "product_core_smiles": hit["core_smiles"], "handle": hit["handle"],
                         "path_tanimoto": hit["similarity"], "pose_rmsd": hit["rmsd"],
                         "anchor_clash_atoms": hit["clash_atoms"], "changed_atoms": hit["changed_atoms"],
                         "product_external_bond_order_capacity": product_cap})
        offset += mol.GetNumAtoms()
    entry.update({"frags": frags, "anchor_bonds": bonds, "anchor_aromatic": aromatic,
                  "external_bond_order_capacity": capacities, "building_blocks": metadata,
                  "replacement_mode": "supported_handle_mcs_3d_different_atoms_or_size",
                  "k": offset, "cover": offset / (offset + original["n_free"])})
    return entry


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--self_work_dir", required=True)
    ap.add_argument("--enamine_sdf", required=True)
    ap.add_argument("--out_work_dir", required=True)
    ap.add_argument("--top_k", type=int, default=80)
    ap.add_argument("--max_geometry_attempts", type=int, default=30,
                    help="Topology-compatible candidates allowed to enter 3D embedding")
    ap.add_argument("--min_similarity", type=float, default=0.0,
                    help="Optional path-Tanimoto floor; full graph/interface/pose checks remain mandatory")
    ap.add_argument("--max_rmsd", type=float, default=1.5)
    ap.add_argument("--max_size_delta", type=int, default=2,
                    help="Maximum heavy-atom difference per replacement core")
    ap.add_argument("--clash_scale", type=float, default=0.65)
    ap.add_argument("--max_anchor_clash_atoms", type=int, default=0)
    ap.add_argument("--n_conformers", type=int, default=4)
    ap.add_argument("--max_ref", type=int, default=0, help="Only for development; nonzero output marked incomplete")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()
    source_work, library, out = Path(args.self_work_dir).resolve(), Path(args.enamine_sdf).resolve(), Path(args.out_work_dir).resolve()
    V.require(library.is_file() and library.stat().st_size > 0, f"Missing Enamine SDF: {library}")
    V.require(not out.exists(), f"Output already exists: {out}")
    V.require(args.top_k > 0 and args.max_geometry_attempts > 0 and args.n_conformers > 0 and args.max_ref >= 0
              and 0 <= args.max_size_delta <= 5
              and args.max_anchor_clash_atoms >= 0,
              "Invalid retrieval/geometry limits")
    V.require(0 <= args.min_similarity <= 1 and args.max_rmsd > 0 and 0 < args.clash_scale < 1,
              "Invalid similarity/geometry thresholds")
    spec = V.load_validated_spec(source_work)
    V.require(spec["gate_plan"]["second_mode"] == "off", "Expected ungated second-stage plan")
    maker = FPMaker()
    queries = source_queries(spec, maker)
    out.mkdir(parents=True)
    preflight = [{"pocket": pid, "fragment": fi, "status": q["status"],
                  "reason": q.get("reason", ""), "source_smiles": fr["smiles"]}
                 for pid, entry in spec["pockets"].items()
                 for fi, fr in enumerate(entry["frags"])
                 for q in [queries[(pid, fi)]]]
    V.write_csv(out / "replacement_source_preflight.csv", preflight)
    V.require(any(queries[(pid, 0)]["status"] == "ok" and queries[(pid, 1)]["status"] == "ok"
                  for pid in spec["pockets"]),
              "No pocket has two usable source fragments; see replacement_source_preflight.csv")
    buckets, scan_counts = scan_library(library, queries, args.top_k, args.min_similarity,
                                       args.max_ref, args.max_size_delta)
    pocket_entries, rows, candidates = {}, [], []
    for pid, original in spec["pockets"].items():
        pocket = V.pocket_arrays(original["pdb_path"])
        placed = []
        for fi in range(2):
            key, q = (pid, fi), queries[(pid, fi)]
            if q["status"] != "ok":
                placed.append([])
                continue
            hits, failures = placed_candidates(q, buckets[key], pocket, args)
            placed.append(hits)
            for hit in hits:
                candidates.append({"pocket": pid, "fragment": fi, "reagent_id": hit["reagent_id"],
                                   "handle": hit["handle"], "reagent_smiles": hit["reagent_smiles"],
                                   "product_core_smiles": hit["core_smiles"], "path_tanimoto": hit["similarity"],
                                   "pose_rmsd": hit["rmsd"], "changed_atoms": hit["changed_atoms"],
                                   "clash_atoms": hit["clash_atoms"]})
            queries[key]["geometry_failures"] = failures
        pairs = [(a, b) for a in placed[0][:10] for b in placed[1][:10]
                 if not pair_clash(a, b, args.clash_scale)
                 and 6 <= a["core"].GetNumAtoms() + b["core"].GetNumAtoms() + original["n_free"] <= 60]
        if pairs:
            pairs.sort(key=lambda x: (x[0]["clash_atoms"] + x[1]["clash_atoms"],
                                      -(x[0]["similarity"] + x[1]["similarity"]),
                                      x[0]["rmsd"] + x[1]["rmsd"]))
            chosen = pairs[0]
            entry = substituted_entry(original, chosen)
            snap = out / "sources" / f"{pid}.sdf"
            snap.parent.mkdir(exist_ok=True)
            shutil.copy2(original["source_snapshot"], snap)
            entry["source_snapshot"] = str(snap)
            entry["source_md5"] = V.md5(snap)
            pocket_entries[pid] = entry
            status = "selected"
        else:
            status = "no_replacement_pair" if all(placed) else "missing_replacement_fragment"
        rows.append({"pocket": pid, "status": status, "n_candidates_0": len(placed[0]),
                     "n_candidates_1": len(placed[1]),
                     "n_retrieved_0": len(buckets[(pid, 0)]),
                     "n_retrieved_1": len(buckets[(pid, 1)]),
                     "geometry_failures_0": str(queries[(pid, 0)].get("geometry_failures", {})),
                     "geometry_failures_1": str(queries[(pid, 1)].get("geometry_failures", {})),
                     "source_status_0": queries[(pid, 0)]["status"],
                     "source_status_1": queries[(pid, 1)]["status"],
                     "reagent_ids": "|".join(x["reagent_id"] for x in chosen) if pairs else "",
                     "handles": "|".join(x["handle"] for x in chosen) if pairs else ""})
    V.write_csv(out / "replacement_selection.csv", rows)
    if candidates:
        V.write_csv(out / "replacement_candidates.csv", candidates)
    library_md5 = md5_stream(library)
    criteria = {"top_k": args.top_k, "max_geometry_attempts": args.max_geometry_attempts,
                "min_similarity": args.min_similarity, "max_rmsd": args.max_rmsd,
                "max_size_delta": args.max_size_delta, "clash_scale": args.clash_scale,
                "max_anchor_clash_atoms": args.max_anchor_clash_atoms,
                "n_conformers": args.n_conformers, "seed": args.seed}
    V.write_json(out / "replacement_scan.json", {"source_spec_md5": V.md5(source_work / "spec.json"),
                 "enamine_sdf": str(library), "enamine_bytes": library.stat().st_size,
                 "enamine_md5": library_md5,
                 "script_md5": V.md5(__file__), "retrieval_dependency_md5": V.md5(EN.__file__),
                 "rdkit_version": rdkit.__version__, "criteria": criteria, "scan_counts": scan_counts,
                 "n_source_pockets": len(spec["pockets"]), "n_replaced_pockets": len(pocket_entries),
                 "max_ref": args.max_ref, "complete_library_scan": args.max_ref == 0})
    V.require(bool(pocket_entries), "No pocket has two placeable, changed Enamine anchors; see replacement_selection.csv")
    new_spec = copy.deepcopy(spec)
    new_spec["pockets"] = pocket_entries
    new_spec["selection"] = {"rule": "two real Enamine reagents with supported handles, >=75% common graph/interface mapping, changed atoms/size and 3D placement",
                             "parent_selection": spec["selection"]}
    new_spec["replacement"] = {"source_spec_md5": V.md5(source_work / "spec.json"),
                                "script_md5": V.md5(__file__),
                                "retrieval_dependency_md5": V.md5(EN.__file__),
                                "rdkit_version": rdkit.__version__, "enamine_sdf": str(library),
                                "enamine_bytes": library.stat().st_size, "enamine_md5": library_md5,
                                "criteria": criteria,
                                "complete_library_scan": args.max_ref == 0,
                                "caution": "Building-block anchors are real catalog reagents; linker reaction feasibility remains unverified."}
    V.write_json(out / "spec.json", new_spec)
    V.load_validated_spec(out)
    print(f"Replaced both anchors in {len(pocket_entries)}/{len(spec['pockets'])} real pockets; see {out / 'replacement_selection.csv'}", flush=True)


if __name__ == "__main__":
    try:
        main()
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        raise SystemExit(f"[fatal] {exc}")
