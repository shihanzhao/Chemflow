#!/usr/bin/env python
"""Full real-stock two-anchor trial: index -> prepare -> run -> report.

Every source record, eligible BRICS pair/interface and qualified stock-core
pair is enumerated. No top-K, geometry-candidate cap or best-pair selection.
Catalog aliases of the same chemical core/handle are retained in the index.
Every pair gets a complete first sampling pass before the pocket target can
stop further passes. Graph reconstruction and production sampler are reused.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import contextmanager, closing
import copy
import csv
import hashlib
import io
import itertools
import json
import logging
import math
import os
from pathlib import Path
import signal
import sqlite3
import subprocess
import sys
import time
from types import SimpleNamespace

ROOT = Path(__file__).resolve().parents[1]
TRAINING = ROOT / "CovaGen_uncond_cond/training"
sys.path.insert(0, str(TRAINING))
sys.path.insert(0, str(ROOT / "tools"))
VERSION = "multianchor-full-20261002-v1"
SELF = Path(__file__).resolve()
DEPENDENCIES = [SELF, ROOT / "tools/multianchor_validation.py",
    ROOT / "tools/replace_enamine_pool.py", ROOT / "tools/replace_enamine_anchors.py",
    ROOT / "tools/enamine_similarity.py", ROOT / "tools/make_anchor_spec.py",
    ROOT / "tools/self_anchor_fidelity.py"] + [TRAINING / "optdiffusion" / name for name in
    ("anchor_sample.py", "anchor_graph_reconstruct.py", "run_benchmark.py",
     "pl_sample_flow_v2.py", "targetdiff_recon.py")]
DEPENDENCIES += [TRAINING / "optdiffusion" / name for name in
    ("ligand_features.py", "pharm_features.py", "protein_ligand_process.py",
     "crossdock_dataset_v2.py", "mol_reconstruct.py", "flow_matching_v2.py")]
DEPENDENCIES += sorted((TRAINING / "optdiffusion/modules_v2").glob("*.py"))


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def digest(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def dumps(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def key(value):
    return hashlib.sha256(dumps(value).encode()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(dumps(value), encoding="utf-8")
    temporary.replace(path)


def hashes():
    return {p.relative_to(ROOT).as_posix(): digest(p) for p in DEPENDENCIES}


def chemistry():
    import numpy as np
    import rdkit
    from rdkit import Chem, DataStructs
    from rdkit.Chem import rdFMCS
    import multianchor_validation as V
    import replace_enamine_pool as P
    import replace_enamine_anchors as R
    from optdiffusion import anchor_graph_reconstruct as G
    from optdiffusion import anchor_sample as AS
    return SimpleNamespace(np=np, rdkit=rdkit, Chem=Chem, DS=DataStructs,
                           FMCS=rdFMCS, V=V, P=P, R=R, G=G, AS=AS)


@contextmanager
def lock(path):
    path = Path(path)
    try:
        fd = os.open(str(path), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f"Existing writer/unclean termination: {path}; verify its PID before removing lock") from exc
    os.write(fd, str(os.getpid()).encode()); os.close(fd)
    try:
        yield
    finally:
        path.unlink()


def connect(path, readonly=False):
    if readonly:
        db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True, timeout=60)
    else:
        db = sqlite3.connect(path, timeout=60)
    db.row_factory = sqlite3.Row
    return db


def interface_key(Chem, mol, iface):
    marked = Chem.Mol(mol)
    for atom in marked.GetAtoms():
        atom.SetAtomMapNum(1 if atom.GetIdx() == iface else 0)
    return Chem.MolToSmiles(marked, isomericSmiles=True)


def index_stock(args):
    C = chemistry(); path = Path(args.enamine_sdf).resolve(); out = Path(args.index_dir).resolve()
    require(path.is_file() and not out.exists(), "Missing catalog or index directory already exists")
    stat = path.stat(); out.mkdir(parents=True)
    plan = {"version": VERSION, "scripts": hashes(), "rdkit_version": C.rdkit.__version__,
            "catalog": str(path), "catalog_bytes": stat.st_size, "status": "running"}
    write_json(out / "index_manifest.json", plan)
    counts = Counter(); maker = C.R.FPMaker()
    with lock(out / ".index.lock"), closing(connect(out / "catalog.sqlite")) as db:
        db.executescript("""
            CREATE TABLE cores(id INTEGER PRIMARY KEY, identity TEXT UNIQUE, smiles TEXT,
                n_atoms INTEGER, iface INTEGER, iface_element TEXT, handle TEXT, mol BLOB, fp BLOB);
            CREATE TABLE reagents(core_id INTEGER, reagent_id TEXT, reagent_smiles TEXT,
                PRIMARY KEY(core_id,reagent_id,reagent_smiles));
            CREATE INDEX core_size ON cores(n_atoms,iface_element);
        """)
        try:
            for raw, rid in C.R.iter_ref(str(path), 0, 1):
                counts["library_records"] += 1
                if raw is None:
                    counts["unreadable_reagent"] += 1; continue
                if not rid or (rid.startswith("ref") and rid[3:].isdigit()):
                    counts["missing_catalog_id"] += 1; continue
                try:
                    reagent_smiles = C.Chem.MolToSmiles(C.R.largest_fragment(raw))
                    cores = list(C.R.reagent_cores(raw))
                except (RuntimeError, ValueError) as exc:
                    counts["invalid_reagent"] += 1; continue
                if not cores:
                    counts["no_supported_handle"] += 1
                for mol, iface, handle in cores:
                    counts["reactive_variants"] += 1
                    identity = key([interface_key(C.Chem, mol, iface), handle])
                    row = db.execute("SELECT id FROM cores WHERE identity=?", (identity,)).fetchone()
                    if row is None:
                        cursor = db.execute("INSERT INTO cores(identity,smiles,n_atoms,iface,iface_element,handle,mol,fp) VALUES(?,?,?,?,?,?,?,?)",
                            (identity, C.Chem.MolToSmiles(mol), mol.GetNumAtoms(), iface,
                             mol.GetAtomWithIdx(iface).GetSymbol(), handle, mol.ToBinary(), maker(mol)[1].ToBinary()))
                        cid = cursor.lastrowid
                    else:
                        cid = row["id"]
                    db.execute("INSERT OR IGNORE INTO reagents VALUES(?,?,?)", (cid, rid, reagent_smiles))
                if counts["library_records"] % 10000 == 0:
                    db.commit()
                    write_json(out / "index_progress.json", dict(counts))
                    print(f"Index scanned {counts['library_records']} stock records", flush=True)
            require(counts["library_records"] > 0, "Catalog scan read zero records")
            require(path.stat().st_size == stat.st_size and path.stat().st_mtime_ns == stat.st_mtime_ns,
                    "Catalog changed during scan")
            counts["unique_cores"] = db.execute("SELECT count(*) FROM cores").fetchone()[0]
            counts["catalog_aliases"] = db.execute("SELECT count(*) FROM reagents").fetchone()[0]
            require(counts["unique_cores"] > 0, "No usable catalog cores")
            db.commit()
            plan.update(status="complete", counts=dict(counts), catalog_sha256=digest(path))
        except BaseException as exc:
            plan.update(status="failed", error=str(exc)); write_json(out / "index_manifest.json", plan)
            raise
    plan["database_sha256"] = digest(out / "catalog.sqlite")
    write_json(out / "index_manifest.json", plan)
    print(f"Index complete: {counts['unique_cores']} unique core/handle identities; all aliases retained", flush=True)


def exhaustive_mappings(C, q, hit, timeout):
    source, core = q["mol"], hit["core"]
    mcs = C.FMCS.FindMCS([source, core], atomCompare=C.FMCS.AtomCompare.CompareAny,
        bondCompare=C.FMCS.BondCompare.CompareOrderExact, ringMatchesRingOnly=True,
        completeRingsOnly=True, timeout=timeout)
    if mcs.canceled:
        return None, "mcs_timeout_unresolved"
    if (mcs.numAtoms < math.ceil(.75 * source.GetNumAtoms()) or
        mcs.numAtoms < math.ceil(.75 * core.GetNumAtoms()) or
        mcs.numBonds < min(source.GetNumBonds(), core.GetNumBonds()) - 2):
        return None, "topology_mismatch"
    pattern = C.Chem.MolFromSmarts(mcs.smartsString)
    maximum = 4294967295  # Native uint ceiling, no 32-match truncation.
    sm = source.GetSubstructMatches(pattern, uniquify=False, maxMatches=maximum)
    dm = core.GetSubstructMatches(pattern, uniquify=False, maxMatches=maximum)
    require(len(sm) < maximum and len(dm) < maximum, "Native substructure matches truncated")
    matches = [(a, b) for a in sm if q["iface"] in a for b in dm
               if b[a.index(q["iface"])] == hit["iface"]]
    return (matches, "ok") if matches else (None, "interface_mismatch")


def placed_all(C, catalog, q, pocket, criteria, maker):
    """C++ bulk similarities; all qualifying hits receive topology/3D checks."""
    low, high = max(1, q["size"] - criteria["max_size_delta"]), q["size"] + criteria["max_size_delta"]
    element = q["mol"].GetAtomWithIdx(q["iface"]).GetSymbol()
    cursor = catalog.execute("SELECT * FROM cores WHERE n_atoms BETWEEN ? AND ? AND iface_element=? ORDER BY id",
                             (low, high, element))
    good, counts = [], Counter()
    while True:
        rows = cursor.fetchmany(4096)
        if not rows:
            break
        similarities = C.DS.BulkTanimotoSimilarity(q["fp"], [C.DS.ExplicitBitVect(r["fp"]) for r in rows])
        for row, similarity in zip(rows, similarities):
            counts["n_compared"] += 1
            if similarity < criteria["min_similarity"]:
                continue
            counts["n_similarity_pass"] += 1
            aliases = [dict(a) for a in catalog.execute("SELECT reagent_id,reagent_smiles FROM reagents WHERE core_id=? ORDER BY reagent_id,reagent_smiles", (row["id"],))]
            require(aliases, "Indexed core has no catalog identity")
            hit = {"core": C.Chem.Mol(row["mol"]), "core_smiles": row["smiles"], "iface": row["iface"],
                   "handle": row["handle"], "similarity": float(similarity), **aliases[0],
                   "catalog_core_id": row["id"], "catalog_aliases": aliases}
            if row["smiles"] == q["smiles"]:
                # A chemically identical core in REAL stock is a legitimate
                # purchasable match. Reuse its atom-mapped source pose rather
                # than the pilot's deliberate different-atom-only aligner.
                matches = q["mol"].GetSubstructMatches(hit["core"], useChirality=True,
                    uniquify=False, maxMatches=4294967295)
                matched = next((m for m in matches if m[hit["iface"]] == q["iface"]), None)
                if matched is None:
                    counts["interface_mismatch"] += 1; continue
                counts["n_geometry_attempts"] += 1
                pose, reason = {"xyz": q["mol"].GetConformer().GetPositions()[list(matched)],
                    "rmsd": 0., "changed_atoms": 0,
                    "source_map": [q["source_ids"][i] for i in matched]}, "ok"
                counts["identical_stock_core_included"] += 1
            else:
                mappings, reason = exhaustive_mappings(C, q, hit, criteria["mcs_timeout"])
                if mappings is None:
                    counts[reason] += 1; continue
                counts["n_geometry_attempts"] += 1
                candidate_seed = int(key([criteria["seed"], row["identity"]])[:8], 16) % 2147483647
                pose, reason = C.R.align_candidate(q, hit, criteria["n_conformers"], candidate_seed, mappings)
            if pose is None:
                counts[reason] += 1; continue
            if pose["rmsd"] > criteria["max_rmsd"]:
                counts["pose_rmsd"] += 1; continue
            clashes = C.R.clash_count(hit["core"], pose["xyz"], pocket, criteria["clash_scale"])
            if clashes > criteria["max_anchor_clash_atoms"]:
                counts["pocket_severe_clash"] += 1; continue
            good.append({**hit, **pose, "clash_atoms": clashes})
    counts["n_placed"] = len(good)
    return good, dict(counts)


def serialize_hits(hits):
    return [{k: (v.ToBinary().hex() if k == "core" else v.tolist() if k == "xyz" else v)
             for k, v in hit.items()} for hit in hits]


def deserialize_hits(C, values):
    return [{**hit, "core": C.Chem.Mol(bytes.fromhex(hit["core"])), "xyz": C.np.asarray(hit["xyz"])} for hit in values]


def variant_entries(C, mol, pid, source_index, snapshot, pocket, criteria, counts):
    try:
        parts = C.AS.brics_atom_components(mol)
    except RuntimeError:
        counts["no_brics_cut"] += 1; return
    eligible = sorted((p for p in parts if criteria["frag_min_atoms"] <= len(p) <= criteria["frag_max_atoms"]), key=lambda p: tuple(p))
    for pair_index, pair in enumerate(itertools.combinations(eligible, 2)):
        counts["n_brics_pairs"] += 1
        bridge = C.V.bridge_info(mol, pair)
        if bridge is None:
            counts["not_a_bridge"] += 1; continue
        try:
            entry = C.V.entry_for(mol, pair, f"{pid}#read_index={source_index}")
        except (RuntimeError, ValueError):
            counts["invalid_source_spec"] += 1; continue
        entry.update(bridge)
        entry.update(k=sum(map(len, pair)), source_index=source_index, source_snapshot=str(snapshot),
                     source_md5=C.V.md5(snapshot), source_pair_index=pair_index,
                     pdb_path=pocket["pdb_path"], reference_path=pocket["reference_path"])
        for choice_index, choice in enumerate(C.P.bridging_interface_choices(mol, pair)):
            selected = C.P.select_source_interfaces(entry, choice)
            selected["interface_choice_index"] = choice_index
            counts["n_interface_variants"] += 1
            yield selected


def all_pairs(C, placed, original, criteria, counts):
    for a, b in itertools.product(*placed):
        counts["n_pair_products_checked"] += 1
        if C.R.pair_clash(a, b, criteria["clash_scale"]):
            counts["pair_clash"] += 1; continue
        total = a["core"].GetNumAtoms() + b["core"].GetNumAtoms() + original["n_free"]
        if not 6 <= total <= 60:
            counts["budget_out_of_range"] += 1; continue
        entry = C.R.substituted_entry(original, (a, b))
        entry["replacement_mode"] = "real_stock_core_handle_mapped_pose_including_identical"
        for metadata, hit in zip(entry["building_blocks"], (a, b)):
            metadata.update(catalog_core_id=hit["catalog_core_id"], catalog_aliases=hit["catalog_aliases"])
        try:
            C.G.validate_entry(entry)
        except RuntimeError as exc:
            counts["anchor_template_rejected:" + str(exc)] += 1; continue
        counts["n_qualified_pairs"] += 1
        yield entry


def prepare(args):
    C = chemistry()
    source, benchmark, index, work = [Path(v).resolve() for v in
        (args.source_run, args.benchmark_root, args.index_dir, args.work_dir)]
    require(not (work / "run_plan.json").exists(), "Sampling already started; preparation is frozen")
    require(source.is_dir(), "Missing source run")
    require(not any(source.glob("*MODE.json")), "Anchored/modified first-stage source")
    catalog_plan = read_json(index / "index_manifest.json")
    require(catalog_plan["status"] == "complete" and catalog_plan["scripts"] == hashes() and
            catalog_plan["rdkit_version"] == C.rdkit.__version__ and
            catalog_plan["database_sha256"] == digest(index / "catalog.sqlite"), "Incomplete/changed stock index")
    parent = Path(args.criteria_from).resolve()
    legacy = read_json(parent)
    require(all(legacy["gate_plan"][k] == "off" for k in ("source_mode", "second_mode")), "Unexpected pilot gate plan")
    old = legacy["replacement"]["criteria"]
    criteria = {k: old[k] for k in ("frag_min_atoms", "frag_max_atoms", "max_rmsd", "max_size_delta",
                                  "clash_scale", "max_anchor_clash_atoms", "n_conformers", "seed")}
    criteria.update(min_similarity=args.min_similarity, mcs_timeout=args.mcs_timeout,
                    interface_policy="collapse", require_real_change=False, allow_identical_stock_core=True, top_k=None,
                    max_geometry_attempts=None, max_variants_per_pocket=None, best_pair_only=False)
    require(0 <= args.min_similarity <= 1 and args.mcs_timeout > 0 and args.expect_pockets > 0,
            "Invalid preparation criteria")
    rows, summaries = C.V.read_source_summary(source)
    require(len(rows) == args.expect_pockets, "Source pocket count differs from formal plan")
    require(all(r.get("druglike_gate", "") in ("", "off") and r.get("quality_gate", "") in ("", "off") for r in rows),
            "Source has an enabled/mixed gate")
    ps, ls = C.V.benchmark_layout(benchmark)
    pairs = C.AS.RB.collect_benchmark_pairs(benchmark, ps, ls, "_pocket.pdb", "_ligand.sdf", logging.getLogger(__name__))
    pairmap = {pid: (pdb, sdf) for pid, pdb, sdf in pairs}
    require(len(pairmap) == len(pairs), "Duplicate benchmark pocket IDs")
    inputs, pockets = {}, {}
    for row in rows:
        pid = row["pocket_id"]
        require(pid in pairmap and Path(pid).name == pid, f"Missing/unsafe benchmark pocket: {pid}")
        pdb, reference = pairmap[pid]
        merged = source / pid / "generated_mols.sdf"
        files = [merged] if merged.exists() else sorted((source / pid).glob("mol_*.sdf"))
        n = int(row["num_valid"])
        require(n >= 0 and (n == 0 or files), f"Missing source SDF: {pid}")
        for file in files + [pdb, reference]:
            inputs[str(file.resolve())] = digest(file)
        pockets[pid] = {"n_source": n, "pdb_path": str(pdb.resolve()), "reference_path": str(reference.resolve())}
    plan = {"version": VERSION, "scripts": hashes(), "rdkit_version": C.rdkit.__version__,
        "source_run": str(source), "source_summary_files": summaries, "source_files_sha256": inputs,
        "benchmark_root": str(benchmark), "index_dir": str(index), "index_manifest_sha256": digest(index / "index_manifest.json"),
        "criteria_from": str(parent), "criteria_from_sha256": digest(parent), "criteria": criteria,
        "gate_plan": {"source_mode": "off", "second_mode": "off",
                      "source_observed": sorted({r.get("druglike_gate", "missing") for r in rows})},
        "pockets": pockets, "expected_source_records": sum(p["n_source"] for p in pockets.values())}
    plan_key = key(plan)
    if work.exists():
        require(args.resume and read_json(work / "prepare_manifest.json")["plan_key"] == plan_key,
                "Existing preparation differs; use a new directory or identical --resume")
    else:
        require(not args.resume, "Nothing to resume")
        work.mkdir(parents=True)
    with lock(work / ".prepare.lock"), closing(connect(work / "jobs.sqlite")) as db, closing(connect(index / "catalog.sqlite", True)) as catalog:
        db.executescript("""
            CREATE TABLE IF NOT EXISTS jobs(id TEXT PRIMARY KEY,pocket TEXT,source_index INTEGER,entry TEXT);
            CREATE INDEX IF NOT EXISTS jobs_pocket ON jobs(pocket,id);
            CREATE TABLE IF NOT EXISTS sources(pocket TEXT,source_index INTEGER,counts TEXT,status TEXT,
                PRIMARY KEY(pocket,source_index));
            CREATE TABLE IF NOT EXISTS placements(id TEXT PRIMARY KEY,hits TEXT,counts TEXT);
        """)
        write_json(work / "prepare_manifest.json", {**plan, "plan_key": plan_key, "status": "running"})
        maker = C.R.FPMaker()
        try:
            for pid, pocket in pockets.items():
                records = C.V.source_mol_records(source / pid, pocket["n_source"])
                pocket_geometry = C.V.pocket_arrays(pocket["pdb_path"])
                for source_index, (mol, status) in enumerate(records):
                    if db.execute("SELECT 1 FROM sources WHERE pocket=? AND source_index=?", (pid, source_index)).fetchone():
                        continue
                    counts = Counter()
                    if status == "ok" and len(C.Chem.GetMolFrags(mol)) != 1:
                        status = "disconnected_source"
                    if status == "ok":
                        snapshot = work / "sources" / pid / f"source_{source_index:04d}.sdf"
                        snapshot.parent.mkdir(parents=True, exist_ok=True)
                        text = C.Chem.MolToMolBlock(mol) + "\n$$$$\n"
                        if snapshot.exists():
                            require(snapshot.read_text(encoding="utf-8") == text, "Source snapshot changed")
                        else:
                            snapshot.write_text(text, encoding="utf-8")
                        for entry in variant_entries(C, mol, pid, source_index, snapshot, pocket, criteria, counts):
                            qmap = C.R.source_queries({"pockets": {pid: entry}}, maker)
                            placed = []
                            for fi in range(2):
                                q = qmap[(pid, fi)]
                                if q["status"] != "ok":
                                    counts[q["status"]] += 1; placed.append([]); continue
                                cache_key = key([pid, source_index, q["source_ids"], q["iface"], criteria])
                                cached = db.execute("SELECT hits,counts FROM placements WHERE id=?", (cache_key,)).fetchone()
                                if cached is None:
                                    hits, measured = placed_all(C, catalog, q, pocket_geometry, criteria, maker)
                                    db.execute("INSERT INTO placements VALUES(?,?,?)", (cache_key, dumps(serialize_hits(hits)), dumps(measured)))
                                    db.commit()
                                else:
                                    hits, measured = deserialize_hits(C, json.loads(cached["hits"])), json.loads(cached["counts"])
                                placed.append(hits)
                            for replacement in all_pairs(C, placed, entry, criteria, counts):
                                jid = key([pid, replacement])
                                db.execute("INSERT OR IGNORE INTO jobs VALUES(?,?,?,?)", (jid, pid, source_index, dumps(replacement)))
                            db.commit()
                    db.execute("INSERT INTO sources VALUES(?,?,?,?)", (pid, source_index, dumps(dict(counts)), status))
                    db.commit()
                    measured = {"pocket": pid, "source_index": source_index,
                                "processed_sources": db.execute("SELECT count(*) FROM sources").fetchone()[0],
                                "qualified_pairs": db.execute("SELECT count(*) FROM jobs").fetchone()[0]}
                    write_json(work / "prepare_progress.json", measured)
                    print(dumps(measured), flush=True)
            require(db.execute("SELECT count(*) FROM sources").fetchone()[0] == plan["expected_source_records"],
                    "Not all first-stage records enumerated")
            require(all(digest(p) == h for p, h in inputs.items()) and digest(parent) == plan["criteria_from_sha256"],
                    "First-stage/criteria inputs changed during preparation")
            for item in summaries:
                require(C.V.md5(source / item["name"]) == item["md5"], "Source summary changed")
            require(digest(index / "index_manifest.json") == plan["index_manifest_sha256"], "Stock index manifest changed")
            db.commit()
            job_counts = {pid: db.execute("SELECT count(*) FROM jobs WHERE pocket=?", (pid,)).fetchone()[0] for pid in pockets}
            unresolved = sum(json.loads(r[0]).get("mcs_timeout_unresolved", 0) for r in db.execute("SELECT counts FROM placements"))
        except BaseException as exc:
            write_json(work / "prepare_manifest.json", {**plan, "plan_key": plan_key, "status": "failed", "error": str(exc)})
            raise
    final = {**plan, "plan_key": plan_key, "status": "complete", "jobs_sha256": digest(work / "jobs.sqlite"),
             "n_jobs": sum(job_counts.values()), "jobs_per_pocket": job_counts,
             "source_snapshots_sha256": {str(p.resolve()): digest(p) for p in sorted((work / "sources").glob("*/source_*.sdf"))},
             "mcs_timeout_unresolved": unresolved, "candidate_search_complete": unresolved == 0}
    write_json(work / "prepare_manifest.json", final)
    prepare_report(work, final)
    print(f"Prepared {len(pockets)} pockets / {plan['expected_source_records']} sources / {final['n_jobs']} qualified pairs; unresolved MCS={unresolved}", flush=True)
    require(final["n_jobs"] > 0, "No qualified pairs; see preparation_report.json/preparation_summary.csv")


def write_table(path, fields, rows):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    with temporary.open("w", newline="", encoding="utf-8-sig") as fh:
        writer = csv.DictWriter(fh, fieldnames=fields); writer.writeheader(); writer.writerows(rows)
    temporary.replace(path)


def prepare_report(work, plan):
    with closing(connect(work / "jobs.sqlite", True)) as db:
        rows = [{"pocket": pid, "n_source": p["n_source"], "n_qualified_pairs": plan["jobs_per_pocket"][pid],
                 "n_sources_with_pairs": db.execute("SELECT count(DISTINCT source_index) FROM jobs WHERE pocket=?", (pid,)).fetchone()[0],
                 "status": "ready" if plan["jobs_per_pocket"][pid] else "no_qualified_pair"} for pid, p in plan["pockets"].items()]
        write_table(work / "preparation_summary.csv", list(rows[0]), rows)
        write_table(work / "source_records.csv", ["pocket", "source_index", "status", "counts"],
                    (dict(r) for r in db.execute("SELECT pocket,source_index,status,counts FROM sources ORDER BY pocket,source_index")))
    write_json(work / "preparation_report.json", {"version": VERSION, "status": plan["status"],
        "n_pockets": len(rows), "n_source_records": plan["expected_source_records"], "n_qualified_pairs": plan["n_jobs"],
        "n_pockets_with_pairs": sum(r["n_qualified_pairs"] > 0 for r in rows),
        "min_similarity": plan["criteria"]["min_similarity"], "mcs_timeout_unresolved": plan["mcs_timeout_unresolved"],
        "candidate_search_complete": plan["candidate_search_complete"], "candidate_count_limits": "none"})


def validated_plan(work):
    work = Path(work)
    plan = read_json(work / "prepare_manifest.json")
    require(plan["version"] == VERSION and plan["status"] == "complete" and
            plan["scripts"] == hashes() and plan["jobs_sha256"] == digest(work / "jobs.sqlite"),
            "Incomplete preparation or changed scripts/jobs; never resume across code changes")
    require(all(digest(p) == h for p, h in plan["source_files_sha256"].items()), "Source/pocket/reference input changed")
    require(all(digest(p) == h for p, h in plan["source_snapshots_sha256"].items()), "Frozen source snapshot changed")
    require(digest(plan["criteria_from"]) == plan["criteria_from_sha256"], "Pilot criteria changed")
    for item in plan["source_summary_files"]:
        require(hashlib.md5((Path(plan["source_run"]) / item["name"]).read_bytes()).hexdigest() == item["md5"], "Source summary changed")
    return plan


def shard_pockets(plan, shard, count):
    require(0 <= shard < count and count > 0, "Invalid worker shard")
    return [pid for index, pid in enumerate(sorted(plan["pockets"])) if index % count == shard]


def results_schema(db):
    db.executescript("""
        CREATE TABLE IF NOT EXISTS metadata(key TEXT PRIMARY KEY,value TEXT);
        CREATE TABLE IF NOT EXISTS units(id TEXT PRIMARY KEY,job_id TEXT,pocket TEXT,pass INTEGER,
            batch INTEGER,seed INTEGER,n_requested INTEGER,state TEXT,raw BLOB,raw_sha256 TEXT);
        CREATE INDEX IF NOT EXISTS units_job ON units(job_id,pass,state);
        CREATE TABLE IF NOT EXISTS samples(unit_id TEXT,sample_index INTEGER,pocket TEXT,
            graph_status TEXT,no_clash INTEGER,smiles TEXT,molblock TEXT,
            PRIMARY KEY(unit_id,sample_index));
        CREATE TABLE IF NOT EXISTS products(pocket TEXT,smiles TEXT,molblock TEXT,job_id TEXT,
            source_index INTEGER,unit_id TEXT,sample_index INTEGER,PRIMARY KEY(pocket,smiles));
    """)


def encode_raw(C, samples, centroid):
    numbers = [C.Chem.GetPeriodicTable().GetAtomicNumber(s if s != "Other" else "C")
               for s in __import__("optdiffusion.ligand_features", fromlist=["ATOM_TYPES"]).ATOM_TYPES]
    as_numpy = lambda v: v.detach().cpu().numpy() if hasattr(v, "detach") else C.np.asarray(v)
    xyz = C.np.asarray([as_numpy(s["xyz"]) for s in samples], dtype=C.np.float64)
    xyz += as_numpy(centroid).reshape(1, 1, 3)
    atypes = C.np.asarray([as_numpy(s["atom_type"]) for s in samples], dtype=C.np.int64)
    require(bool(((atypes >= 0) & (atypes < len(numbers))).all()), "Invalid sampled atom type")
    nums = C.np.asarray(numbers)[atypes]
    bonds = C.np.asarray([as_numpy(s["bond_type"]) for s in samples])
    stream = io.BytesIO()
    C.np.savez_compressed(stream, xyz_real=xyz, atomic_numbers=nums, atom_type=atypes, model_bond_type=bonds)
    return stream.getvalue()


def process_unit(C, db, job, entry, unit, provider, runtime, pocket_geometry):
    uid = key([job["id"], unit["pass"], unit["batch"], runtime["seed"]])
    seed = int(uid[:8], 16) % 2147483647
    expected = {"job_id": job["id"], "pocket": job["pocket"], "pass": unit["pass"],
                "batch": unit["batch"], "seed": seed, "n_requested": unit["n_requested"]}
    saved = db.execute("SELECT * FROM units WHERE id=?", (uid,)).fetchone()
    if saved is not None:
        require(all(saved[k] == v for k, v in expected.items()), "Cached sample request changed")
        require(saved["state"] in ("running", "sampled", "complete"), "Unknown unit state")
        if saved["raw"] is not None:
            require(hashlib.sha256(saved["raw"]).hexdigest() == saved["raw_sha256"], "Raw sample checksum mismatch")
        if saved["state"] == "complete":
            require(saved["raw"] is not None and db.execute("SELECT count(*) FROM samples WHERE unit_id=?", (uid,)).fetchone()[0]
                    == saved["n_requested"], "Completed unit has missing raw/classified samples")
            return
    else:
        db.execute("INSERT INTO units(id,job_id,pocket,pass,batch,seed,n_requested,state) VALUES(?,?,?,?,?,?,?,?)",
                   (uid, *expected.values(), "running")); db.commit()
    if saved is None or saved["raw"] is None:
        # A tool/CUDA interruption before returned samples is an infrastructure
        # failure, not a classified molecular failure; the request stays running.
        samples, centroid = provider(job["pocket"], entry, unit["n_requested"], seed)
        require(len(samples) == unit["n_requested"], "Sampler returned the wrong raw count")
        raw = encode_raw(C, samples, centroid)
        db.execute("UPDATE units SET state='sampled',raw=?,raw_sha256=? WHERE id=?",
                   (raw, hashlib.sha256(raw).hexdigest(), uid)); db.commit()
    else:
        raw = saved["raw"]
    with C.np.load(io.BytesIO(raw), allow_pickle=False) as data:
        xyz, nums = data["xyz_real"], data["atomic_numbers"]
    total = entry["k"] + entry["n_free"]
    require(xyz.shape == (unit["n_requested"], total, 3) and nums.shape == xyz.shape[:2], "Raw shape/budget mismatch")
    templates = C.G.validate_entry(entry)[0]
    # Classification and products commit together. If interrupted, reuse the
    # stored raw batch; never generate a different batch in its place.
    with db:
        for index, (positions, atomic_numbers) in enumerate(zip(xyz, nums)):
            status, no_clash, smiles, block = "not_processed", 0, "", ""
            try:
                mol = C.G.reconstruct(positions, atomic_numbers, entry, templates)
            except C.G.GraphReject as exc:
                status = str(exc)
            else:
                judged = C.V.judge_bridge(mol, entry)
                require(judged["bridge_success"] and mol.GetNumAtoms() == total, "Graph reconstruction violated final anchor/bridge/budget constraints")
                no_clash = int(C.V.pocket_geometry(mol, pocket_geometry, runtime["clash_scale"])["clash_atoms"] == 0)
                status = "accepted" if no_clash else "severe_pocket_clash"
                smiles = C.Chem.MolToSmiles(mol, isomericSmiles=True)
                require(bool(smiles), "Accepted product has empty canonical SMILES")
                block = C.Chem.MolToMolBlock(mol)
                if no_clash:
                    db.execute("INSERT OR IGNORE INTO products VALUES(?,?,?,?,?,?,?)",
                        (job["pocket"], smiles, block, job["id"], job["source_index"], uid, index))
            db.execute("INSERT INTO samples VALUES(?,?,?,?,?,?,?)", (uid, index, job["pocket"], status, no_clash, smiles, block))
        db.execute("UPDATE units SET state='complete' WHERE id=?", (uid,))


def schedule_worker(C, jobs, results, plan, runtime, shard, provider, progress):
    pids = shard_pockets(plan, shard, runtime["n_workers"])
    geometry = {pid: C.V.pocket_arrays(plan["pockets"][pid]["pdb_path"]) for pid in pids}
    for pass_index in range(1, runtime["max_passes"] + 1):
        for pid in pids:
            unique = results.execute("SELECT count(*) FROM products WHERE pocket=?", (pid,)).fetchone()[0]
            # Target is only a stopping condition after EVERY pair's first pass.
            if pass_index > 1 and unique >= runtime["target_per_pocket"]:
                continue
            for job in jobs.execute("SELECT * FROM jobs WHERE pocket=? ORDER BY id", (pid,)):
                entry = json.loads(job["entry"])
                for batch, start in enumerate(range(0, runtime["samples_per_pair"], runtime["batch_size"])):
                    process_unit(C, results, job, entry, {"pass": pass_index, "batch": batch,
                        "n_requested": min(runtime["batch_size"], runtime["samples_per_pair"] - start)},
                        provider, runtime, geometry[pid])
                measured = {"shard": shard + 1, "pass": pass_index, "pocket": pid, "job_id": job["id"],
                    "completed_units": results.execute("SELECT count(*) FROM units WHERE state='complete'").fetchone()[0],
                    "n_raw_received": results.execute("SELECT coalesce(sum(n_requested),0) FROM units WHERE raw IS NOT NULL").fetchone()[0],
                    "n_unique_valid": results.execute("SELECT count(*) FROM products WHERE pocket=?", (pid,)).fetchone()[0]}
                progress(measured)
                if pass_index > 1 and measured["n_unique_valid"] >= runtime["target_per_pocket"]:
                    break
        first_batches = math.ceil(runtime["samples_per_pair"] / runtime["batch_size"])
        expected_first = sum(plan["jobs_per_pocket"][pid] for pid in pids) * first_batches
        actual_first = results.execute("SELECT count(*) FROM units WHERE pass=1 AND state='complete'").fetchone()[0]
        require(actual_first == expected_first, "A qualified pair was skipped before completing first-pass coverage")
        if all(plan["jobs_per_pocket"][pid] == 0 or results.execute("SELECT count(*) FROM products WHERE pocket=?", (pid,)).fetchone()[0]
               >= runtime["target_per_pocket"] for pid in pids):
            break


def make_provider(C, runtime, plan):
    import torch
    RB = C.AS.RB
    require(torch.cuda.is_available(), "CUDA unavailable; refusing accidental CPU flow sampling")
    previous = sys.argv
    try:
        sys.argv = [str(SELF), "--ckpt", runtime["ckpt"], "--benchmark_root", plan["benchmark_root"],
                    "--n_atoms_mode", "fixed", "--n_atoms_min", "6", "--n_atoms_max", "60",
                    "--n_steps", "50", "--solver", "heun", "--pocket_cutoff_A", "10", "--pocket_max_atoms", "500"]
        args = RB.get_args()
    finally:
        sys.argv = previous
    require(not args.druglike_gate and not args.quality_gate, "Unexpected online gate")
    require(args.sigma_init == runtime["sampling"]["sigma_init"], "Sampler sigma default changed")
    device = torch.device("cuda:0")
    model, train_args = RB.load_ckpt(args, device)
    require(args.atype_mode == "absorbing", "Checkpoint is not an absorbing-state model")
    pockets = {}

    def provider(pid, entry, n, seed):
        RB.set_seed(seed)
        if pid not in pockets:
            reference = RB._read_reference_ligand(Path(plan["pockets"][pid]["reference_path"]))
            require(reference is not None, f"Unreadable reference ligand: {pid}")
            pockets[pid] = RB.build_pocket_batch_from_pdb(Path(plan["pockets"][pid]["pdb_path"]), reference,
                radius=args.pocket_radius, pocket_max=args.pocket_max_atoms, device=device, pocket_cutoff_A=args.pocket_cutoff_A)
        pocket, centroid = pockets[pid]
        anchor = C.AS.build_anchor_from_spec(entry, centroid, pid)
        require(anchor["k"] == entry["k"] and anchor["n_other"] == 0, "Anchor budget/element mapping failed")
        total = entry["k"] + entry["n_free"]
        clone = SimpleNamespace(**vars(args)); clone.n_atoms_fixed = total
        require(RB.decide_n_atoms("fixed", clone, None, None) == total, "Second-stage atom budget clipped")
        try:
            samples, _ = C.AS.sample_anchored(model, pocket, [total] * n, args.n_steps, args.solver,
                args.sigma_init, device, anchor, repel_margin=.45, repel_iters=3)
        except torch.cuda.OutOfMemoryError:
            if n == 1:
                raise
            torch.cuda.empty_cache(); samples = []
            print(f"OOM retry recorded: {pid}, requested batch {n}, retry batch=1", flush=True)
            for i in range(n):
                RB.set_seed((seed + i) % 2147483647)
                one, _ = C.AS.sample_anchored(model, pocket, [total], args.n_steps, args.solver,
                    args.sigma_init, device, anchor, repel_margin=.45, repel_iters=3)
                samples.extend(one)
        return samples, centroid
    return provider


def worker(args):
    C = chemistry(); work = Path(args.work_dir).resolve()
    plan, runtime = validated_plan(work), read_json(work / "run_plan.json")
    require(runtime["prepare_manifest_sha256"] == digest(work / "prepare_manifest.json") and
            runtime["ckpt_sha256"] == digest(runtime["ckpt"]) and runtime["scripts"] == hashes(), "Worker runtime/input drift")
    require(C.rdkit.__version__ == plan["rdkit_version"], "RDKit differs from preparation")
    out = work / "shards" / f"{args.shard + 1}of{runtime['n_workers']}"
    if out.exists():
        require(args.resume, "Worker output already exists; use identical --resume")
    else:
        out.mkdir(parents=True)
    status_path = out / "worker_manifest.json"
    state = {"runtime_key": key(runtime), "status": "running", "pid": os.getpid()}
    def interrupted(*_):
        raise KeyboardInterrupt("Worker received SIGTERM")
    signal.signal(signal.SIGTERM, interrupted)
    with lock(out / ".worker.lock"), closing(connect(out / "results.sqlite")) as results, closing(connect(work / "jobs.sqlite", True)) as jobs:
        results_schema(results)
        previous = results.execute("SELECT value FROM metadata WHERE key='runtime_key'").fetchone()
        require(previous is None or previous[0] == key(runtime), "Worker resume settings changed")
        results.execute("INSERT OR IGNORE INTO metadata VALUES('runtime_key',?)", (key(runtime),)); results.commit()
        write_json(status_path, state)
        try:
            provider = make_provider(C, runtime, plan)
            def progress(measured):
                write_json(out / "progress.json", measured)
                print(dumps(measured), flush=True)
            schedule_worker(C, jobs, results, plan, runtime, args.shard, provider, progress)
            state["status"] = "complete"
        except BaseException as exc:
            state.update(status="failed", error=str(exc)); raise
        finally:
            write_json(status_path, state)


def run(args):
    work = Path(args.work_dir).resolve(); plan = validated_plan(work)
    require(plan["n_jobs"] > 0 and plan["candidate_search_complete"],
            "No jobs or unresolved MCS candidates; inspect preparation report, resolve before claiming all candidates")
    ckpt = Path(args.ckpt).resolve()
    gpus = args.gpus.split(",")
    require(ckpt.is_file() and gpus and all(g.isdigit() for g in gpus) and len(set(gpus)) == len(gpus), "Invalid checkpoint/GPU list")
    require(0 < args.samples_per_pair and 0 < args.batch_size <= args.samples_per_pair and
            args.max_passes > 0 and args.target_per_pocket > 0 and 0 <= args.seed <= 2147483647,
            "Invalid formal sampling budget")
    runtime = {"version": VERSION, "scripts": hashes(), "prepare_manifest_sha256": digest(work / "prepare_manifest.json"),
        "ckpt": str(ckpt), "ckpt_sha256": digest(ckpt), "gpu_ids": gpus, "n_workers": len(gpus),
        "samples_per_pair": args.samples_per_pair, "batch_size": args.batch_size, "max_passes": args.max_passes,
        "target_per_pocket": args.target_per_pocket, "seed": args.seed, "clash_scale": plan["criteria"]["clash_scale"],
        "sampling": {"n_steps": 50, "solver": "heun", "sigma_init": 1., "pocket_cutoff_A": 10., "pocket_max_atoms": 500,
                     "repel_margin": .45, "repel_iters": 3, "druglike_gate": False, "quality_gate": False,
                     "budget_rule": "replacement k + source n_free; fixed branch verified un-clipped"},
        "first_pass_rule": "every qualified pair sampled before target stopping; no top-K or per-pocket pair cap",
        "valid_product_rule": "protected graph + full atom budget + bridge + no severe pocket clash; per-pocket canonical-SMILES dedup"}
    if (work / "run_plan.json").exists():
        require(args.resume and read_json(work / "run_plan.json") == runtime, "Run already exists or resume protocol drift")
    else:
        require(not args.resume, "No formal run to resume")
        require(not (work / "shards").exists(), "Unexpected old worker directory; refusing mixed outputs")
    with lock(work / ".run.lock"):
        write_json(work / "run_plan.json", runtime)
        state = {"version": VERSION, "status": "running", "runtime_key": key(runtime), "pid": os.getpid()}
        write_json(work / "run_manifest.json", state)
        children, handles = [], []
        original_signal = signal.getsignal(signal.SIGTERM)
        def interrupted(*_):
            raise KeyboardInterrupt("Received SIGTERM")
        signal.signal(signal.SIGTERM, interrupted)
        try:
            for shard, gpu in enumerate(gpus):
                directory = work / "shards" / f"{shard+1}of{len(gpus)}"
                # A never-started shard on parent recovery needs a fresh worker.
                resume_worker = directory.exists()
                directory.parent.mkdir(exist_ok=True)
                fh = (directory.parent / f"worker_{shard+1}of{len(gpus)}.log").open("a" if args.resume else "w", encoding="utf-8")
                handles.append(fh)
                command = [sys.executable, str(SELF), "_worker", "--work_dir", str(work), "--shard", str(shard)]
                if resume_worker:
                    command.append("--resume")
                env = dict(os.environ, CUDA_VISIBLE_DEVICES=gpu)
                children.append(subprocess.Popen(command, cwd=str(TRAINING), env=env, stdout=fh,
                                                 stderr=subprocess.STDOUT, start_new_session=(os.name == "posix")))
            while any(p.poll() is None for p in children):
                require(all(p.poll() in (None, 0) for p in children), "A GPU worker failed; inspect shards/worker_*.log")
                time.sleep(2)
            require(all(p.returncode == 0 for p in children), "A GPU worker failed")
            state["status"] = "sampling_complete"
            write_json(work / "run_manifest.json", state)
            report(SimpleNamespace(work_dir=str(work)))
            state["status"] = read_json(work / "full_report.json")["status"]
            print(f"Formal run finished: {work / 'full_summary.csv'}", flush=True)
        except BaseException as exc:
            state.update(status="interrupted" if isinstance(exc, KeyboardInterrupt) else "failed", error=str(exc)); raise
        finally:
            for proc in children:
                if proc.poll() is None:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGTERM)
                    else:
                        proc.terminate()
            for proc in children:
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    if os.name == "posix":
                        os.killpg(proc.pid, signal.SIGKILL)
                    else:
                        proc.kill()
                    proc.wait()
            for fh in handles:
                fh.close()
            signal.signal(signal.SIGTERM, original_signal)
            write_json(work / "run_manifest.json", state)


def report(args):
    work = Path(args.work_dir).resolve(); plan = read_json(work / "prepare_manifest.json")
    require(plan["status"] == "complete", "Preparation incomplete")
    runtime = read_json(work / "run_plan.json")
    require(runtime["prepare_manifest_sha256"] == digest(work / "prepare_manifest.json") and
            plan["jobs_sha256"] == digest(work / "jobs.sqlite"), "Report/input plan drift")
    columns = ["pocket", "n_source", "n_qualified_pairs", "n_pairs_first_pass_complete", "n_raw_received",
               "n_classified", "n_bridge", "n_bridge_no_severe_clash", "n_unique_valid", "target", "success_per_raw", "status"]
    rows, product_rows, all_complete, worker_states = [], [], True, []
    first_batches = math.ceil(runtime["samples_per_pair"] / runtime["batch_size"])
    with lock(work / ".report.lock"):
        for shard in range(runtime["n_workers"]):
            directory = work / "shards" / f"{shard+1}of{runtime['n_workers']}"
            worker_state = read_json(directory / "worker_manifest.json")["status"] if (directory / "worker_manifest.json").exists() else "not_started"
            worker_states.append(worker_state)
            path = directory / "results.sqlite"
            db = connect(path, True) if path.exists() else None
            try:
                if db is not None:
                    db.execute("BEGIN")
                    metadata = db.execute("SELECT value FROM metadata WHERE key='runtime_key'").fetchone()
                    require(metadata and metadata[0] == key(runtime), "Mixed worker results")
                for pid in shard_pockets(plan, shard, runtime["n_workers"]):
                    n_jobs = plan["jobs_per_pocket"][pid]
                    complete_pairs = raw = classified = bridge = clear = unique = 0
                    if db is not None:
                        complete_pairs = db.execute("SELECT count(*) FROM (SELECT job_id FROM units WHERE pocket=? AND pass=1 AND state='complete' GROUP BY job_id HAVING count(*)=?)", (pid, first_batches)).fetchone()[0]
                        raw = db.execute("SELECT coalesce(sum(n_requested),0) FROM units WHERE pocket=? AND raw IS NOT NULL", (pid,)).fetchone()[0]
                        classified = db.execute("SELECT count(*) FROM samples WHERE pocket=?", (pid,)).fetchone()[0]
                        bridge = db.execute("SELECT count(*) FROM samples WHERE pocket=? AND smiles!=''", (pid,)).fetchone()[0]
                        clear = db.execute("SELECT count(*) FROM samples WHERE pocket=? AND no_clash=1", (pid,)).fetchone()[0]
                        unique = db.execute("SELECT count(*) FROM products WHERE pocket=?", (pid,)).fetchone()[0]
                    require(0 <= unique <= clear <= bridge <= classified <= raw and complete_pairs <= n_jobs, "Invalid result denominators")
                    done = complete_pairs == n_jobs and raw == classified
                    all_complete = all_complete and done and worker_state == "complete"
                    status = "no_qualified_pair" if not n_jobs else "coverage_pending" if not done else "target_met" if unique >= runtime["target_per_pocket"] else "target_not_met"
                    rows.append(dict(zip(columns, [pid, plan["pockets"][pid]["n_source"], n_jobs, complete_pairs,
                        raw, classified, bridge, clear, unique, runtime["target_per_pocket"], clear/raw if raw else None, status])))
                    if db is not None and unique:
                        destination = work / "products" / pid; destination.mkdir(parents=True, exist_ok=True)
                        combined = destination / "generated_mols.sdf"
                        temporary = combined.with_suffix(".sdf.tmp")
                        with temporary.open("w", encoding="utf-8") as writer:
                            for index, product in enumerate(db.execute("SELECT * FROM products WHERE pocket=? ORDER BY smiles", (pid,))):
                                block = product["molblock"] + f"\n> <FULL_JOB_ID>\n{product['job_id']}\n\n> <SOURCE_INDEX>\n{product['source_index']}\n\n$$$$\n"
                                single = destination / f"mol_{index:05d}.sdf"; single.write_text(block, encoding="utf-8")
                                writer.write(block)
                                product_rows.append({"pocket": pid, "mol_index": index, "smiles": product["smiles"],
                                    "job_id": product["job_id"], "source_index": product["source_index"],
                                    "unit_id": product["unit_id"], "sample_index": product["sample_index"], "sdf": str(single)})
                        temporary.replace(combined)
            finally:
                if db is not None:
                    db.close()
        rows.sort(key=lambda row: row["pocket"])
        require(len(rows) == len(plan["pockets"]), "Report omitted pockets")
        write_table(work / "full_summary.csv", columns, rows)
        write_table(work / "products_index.csv", ["pocket", "mol_index", "smiles", "job_id", "source_index", "unit_id", "sample_index", "sdf"], product_rows)
        reached = sum(r["n_unique_valid"] >= runtime["target_per_pocket"] for r in rows)
        state = "running" if not all_complete else "complete" if reached == len(rows) else "complete_all_pairs_target_not_met"
        parent_state = read_json(work / "run_manifest.json").get("status") if (work / "run_manifest.json").exists() else None
        if "failed" in worker_states or parent_state in ("failed", "interrupted"):
            state = "failed_partial"
        write_json(work / "full_report.json", {"version": VERSION, "status": state,
            "n_pockets": len(rows), "n_target_met": reached, "n_no_qualified_pair": sum(r["n_qualified_pairs"] == 0 for r in rows),
            "n_qualified_pairs": sum(r["n_qualified_pairs"] for r in rows),
            "n_pairs_first_pass_complete": sum(r["n_pairs_first_pass_complete"] for r in rows),
            "n_raw_received": sum(r["n_raw_received"] for r in rows), "n_bridge": sum(r["n_bridge"] for r in rows),
            "n_bridge_no_severe_clash": sum(r["n_bridge_no_severe_clash"] for r in rows),
            "n_unique_valid": sum(r["n_unique_valid"] for r in rows), "min_similarity": plan["criteria"]["min_similarity"],
            "candidate_search_complete": plan["candidate_search_complete"], "mcs_timeout_unresolved": plan["mcs_timeout_unresolved"],
            "binding_affinity_verified": False, "synthetic_route_verified": False,
            "interpretation": "All prepared pairs must finish a first pass. Target is a minimum after global per-pocket SMILES dedup; "
                "outputs may exceed 100. All graph failures/clashes/duplicates remain in raw denominators. "
                "No druglike gate. Raw batches and all reconstructed poses are retained in shard SQLite databases."})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    p = sub.add_parser("index"); p.add_argument("--enamine_sdf", required=True); p.add_argument("--index_dir", required=True)
    p.set_defaults(func=index_stock)
    p = sub.add_parser("prepare")
    for name in ("source_run", "benchmark_root", "index_dir", "criteria_from", "work_dir"):
        p.add_argument("--" + name, required=True)
    p.add_argument("--expect_pockets", type=int, default=93)
    p.add_argument("--min_similarity", type=float, required=True)
    p.add_argument("--mcs_timeout", type=int, default=10)
    p.add_argument("--resume", action="store_true"); p.set_defaults(func=prepare)
    p = sub.add_parser("run")
    p.add_argument("--work_dir", required=True); p.add_argument("--ckpt", required=True)
    p.add_argument("--gpus", default="5,6,7"); p.add_argument("--samples_per_pair", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=10); p.add_argument("--max_passes", type=int, default=5)
    p.add_argument("--target_per_pocket", type=int, default=100); p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true"); p.set_defaults(func=run)
    p = sub.add_parser("_worker"); p.add_argument("--work_dir", required=True); p.add_argument("--shard", type=int, required=True)
    p.add_argument("--resume", action="store_true"); p.set_defaults(func=worker)
    p = sub.add_parser("report"); p.add_argument("--work_dir", required=True); p.set_defaults(func=report)
    args = parser.parse_args()
    try:
        args.func(args)
    except (RuntimeError, ValueError, OSError, sqlite3.Error) as exc:
        parser.exit(2, f"[fatal] {exc}\n")


if __name__ == "__main__":
    main()
