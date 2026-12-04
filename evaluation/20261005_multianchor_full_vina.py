#!/usr/bin/env python
"""Freeze all existing formal products on .66; paired Vina redocking on .156.

Multiple source controls per pocket, selected by exact source_index/job_id.
The two adjacent, byte-frozen helpers supply the established tool protocol
and Vina console/PDBQT rounding-interval check; old scripts are not edited.
"""
from __future__ import annotations

import argparse
from collections import Counter
from contextlib import closing
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import signal
import sqlite3
import statistics
import sys
import tarfile
import time

VERSION = "full-multisource-vina-20261005-v1"
FULL_VERSION = "multianchor-full-20261002-v1"
SELF = Path(__file__).resolve()
HELPERS = {"20261005_vina_protocol_frozen.py": "06c06690c0ea8aec24f85859d83c2070",
           "20261005_vina_precision_frozen.py": "290ce5a13f7e481614fa1cb64930fab6"}


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def sha(path):
    h = hashlib.sha256()
    with Path(path).open("rb") as fh:
        for block in iter(lambda: fh.read(8 * 1024 * 1024), b""):
            h.update(block)
    return h.hexdigest()


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, ensure_ascii=False, sort_keys=True,
                                    allow_nan=False).encode()).hexdigest()


def helper(name, expected):
    path = SELF.parent / name
    require(hashlib.md5(path.read_bytes()).hexdigest() == expected, f"Frozen helper changed: {name}")
    spec = importlib.util.spec_from_file_location(name[:-3], path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


P = helper(*next(iter(HELPERS.items())))
Q = helper(*list(HELPERS.items())[1])


def parse_dock(stdout, output):
    if not output.is_file():
        raise P.DockFailure("missing_docked_pose")
    try:
        diagnostic = Q.parse_scores(stdout, output.read_text(encoding="utf-8"))
    except (RuntimeError, ValueError) as exc:
        raise P.DockFailure(f"invalid_dock_output: {exc}") from exc
    if not diagnostic["rounding_compatible"]:
        raise P.DockFailure("inconsistent_dock_score")
    return diagnostic["score"]


# one_dock resolves parse_dock in its defining module at call time.
P.parse_dock = parse_dock


def read_db(path):
    db = sqlite3.connect(Path(path).resolve().as_uri() + "?mode=ro", uri=True)
    db.row_factory = sqlite3.Row
    db.execute("BEGIN")
    return db


def file_state(path):
    return [(str(p), p.stat().st_size, p.stat().st_mtime_ns) for p in
            (path, Path(str(path) + "-wal")) if p.exists()]


def export(args):
    work, dest = Path(args.work_dir).resolve(), Path(args.out_dir).resolve()
    archive = dest.with_suffix(".tar.gz")
    require(args.expect_pockets > 0 and args.expect_generated > 0, "Positive expected counts required")
    require(not dest.exists() and not archive.exists() and not Path(str(archive) + ".tmp").exists(),
            "Export output/archive exists; use a new dated directory")
    require(work != dest and work not in dest.parents and dest not in work.parents,
            "Keep export separate from generation inputs")
    require(P.re.fullmatch(r"\d{8}_[A-Za-z0-9_-]+", dest.name), "Dataset name must be date_source")
    require(not any((work / name).exists() for name in (".run.lock", ".report.lock", ".prepare.lock")),
            "Generation/preparation/report writer still locked")
    provenance_names = ("prepare_manifest.json", "run_plan.json", "run_manifest.json", "full_report.json", "full_summary.csv", "products_index.csv")
    input_hashes = {name: sha(work / name) for name in provenance_names}
    prep = P.read_json(work / "prepare_manifest.json")
    runtime = P.read_json(work / "run_plan.json")
    full = P.read_json(work / "full_report.json")
    parent = P.read_json(work / "run_manifest.json")
    completed = ("complete", "complete_all_pairs_target_not_met")
    require(prep["version"] == runtime["version"] == full["version"] == FULL_VERSION and
            prep["status"] == "complete" and full["status"] in completed and parent["status"] in completed,
            "Formal generation is not complete or has an unknown version")
    require(runtime["prepare_manifest_sha256"] == sha(work / "prepare_manifest.json") and
            prep["jobs_sha256"] == sha(work / "jobs.sqlite") and runtime["scripts"] == prep["scripts"],
            "Frozen generation plan/jobs changed")
    require(full["candidate_search_complete"] and full["mcs_timeout_unresolved"] == 0 and
            all(prep["gate_plan"][k] == "off" for k in ("source_mode", "second_mode")),
            "Unexpected incomplete candidate search/gate plan")
    rows = P.read_csv(work / "full_summary.csv")
    pocket_ids = set(prep["pockets"])
    require(len(rows) == len(pocket_ids) == args.expect_pockets and
            {r["pocket"] for r in rows} == pocket_ids, "Missing/duplicate full-summary pockets")
    by_pocket = {r["pocket"]: r for r in rows}
    require(sum(int(r["n_unique_valid"]) for r in rows) == full["n_unique_valid"] == args.expect_generated,
            "Product count differs from frozen full report/expected count")
    require(sum(int(r["n_raw_received"]) for r in rows) == full["n_raw_received"] and
            all(int(r["n_raw_received"]) == int(r["n_classified"]) and
                int(r["n_pairs_first_pass_complete"]) == int(r["n_qualified_pairs"]) for r in rows),
            "Incomplete raw classification/first-pass coverage")
    require(parent.get("runtime_key") == fingerprint(runtime), "Parent runtime identity changed")
    index = P.read_csv(work / "products_index.csv")
    require(len(index) == args.expect_generated and
            len({(r["pocket"], int(r["mol_index"])) for r in index}) == len(index) and
            len({(r["pocket"], r["smiles"]) for r in index}) == len(index), "Missing/duplicate products index")
    lookup = {(r["pocket"], r["smiles"]): r for r in index}
    jobs, source_jobs, product_jobs, payloads, proof_jobs = {}, {}, [], {}, {}
    dest.mkdir(parents=True)
    P.write_json(dest / "export_progress.json", {"status": "running", "expected_products": args.expect_generated})
    def put(relative, contents):
        path = dest / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        if isinstance(contents, bytes):
            path.write_bytes(contents)
        else:
            path.write_text(contents, encoding="utf-8")
        payloads[relative] = sha(path)
    with closing(read_db(work / "jobs.sqlite")) as jdb:
        require(jdb.execute("SELECT count(*) FROM jobs").fetchone()[0] == prep["n_jobs"], "Jobs count changed")
        for shard in range(runtime["n_workers"]):
            directory = work / "shards" / f"{shard+1}of{runtime['n_workers']}"
            require(not (directory / ".worker.lock").exists(), "Generation worker still locked")
            state = P.read_json(directory / "worker_manifest.json")
            require(state["status"] == "complete" and state["runtime_key"] == fingerprint(runtime),
                    "Incomplete/mixed worker")
            path = directory / "results.sqlite"
            before = file_state(path)
            with closing(read_db(path)) as db:
                meta = db.execute("SELECT value FROM metadata WHERE key='runtime_key'").fetchone()
                require(meta and meta[0] == fingerprint(runtime), "Mixed result database")
                assigned = [pid for i, pid in enumerate(sorted(pocket_ids)) if i % runtime["n_workers"] == shard]
                require({r[0] for r in db.execute("SELECT DISTINCT pocket FROM units")} <= set(assigned) and
                        {r[0] for r in db.execute("SELECT DISTINCT pocket FROM products")} <= set(assigned),
                        "Pocket in wrong result shard")
                for pid in assigned:
                    summary = by_pocket[pid]
                    raw = db.execute("SELECT coalesce(sum(n_requested),0) FROM units WHERE pocket=? AND raw IS NOT NULL", (pid,)).fetchone()[0]
                    classified = db.execute("SELECT count(*) FROM samples WHERE pocket=?", (pid,)).fetchone()[0]
                    require(raw == classified == int(summary["n_raw_received"]), "Raw denominator drift")
                    products = list(db.execute("SELECT * FROM products WHERE pocket=? ORDER BY smiles", (pid,)))
                    require(len(products) == int(summary["n_unique_valid"]), f"Product count drift: {pid}")
                    for mi, row in enumerate(products):
                        r = dict(row)
                        ix = lookup.get((pid, r["smiles"]))
                        require(ix and int(ix["mol_index"]) == mi and all(str(r[k]) == ix[k] for k in
                                ("job_id", "source_index", "unit_id", "sample_index")), "Product/index provenance differs")
                        sample = db.execute("SELECT * FROM samples WHERE unit_id=? AND sample_index=?",
                                            (r["unit_id"], r["sample_index"])).fetchone()
                        unit = db.execute("SELECT job_id,pocket,state,n_requested FROM units WHERE id=?", (r["unit_id"],)).fetchone()
                        require(sample and unit and unit["state"] == "complete" and unit["pocket"] == pid and
                                unit["job_id"] == r["job_id"] and 0 <= r["sample_index"] < unit["n_requested"] and
                                sample["no_clash"] == 1 and all(sample[k] == r[k] for k in ("pocket", "smiles", "molblock")),
                                "Product is not its frozen clash-free classified sample")
                        jid, si = r["job_id"], r["source_index"]
                        if jid not in jobs:
                            original = jdb.execute("SELECT * FROM jobs WHERE id=?", (jid,)).fetchone()
                            require(original is not None, "Product has unknown job")
                            entry = json.loads(original["entry"])
                            require(original["pocket"] == pid and original["source_index"] == si and
                                    entry["source_index"] == si and jid == fingerprint([pid, entry]), "Job/source identity mismatch")
                            jobs[jid] = entry
                            proof_jobs[jid] = dict(original)
                        entry = jobs[jid]
                        require(entry["source_index"] == si and 0 <= si < prep["pockets"][pid]["n_source"], "Source index out of range")
                        source = Path(entry["source_snapshot"])
                        require(source.resolve() == (work / "sources" / pid / f"source_{si:04d}.sdf").resolve(), "Unexpected source snapshot path")
                        control_id = f"{pid}/source/{si}"
                        base = {"pocket": pid, "source_index": si, "source_id": f"{pid}#read_index={si}",
                                "pocket_path": f"pockets/{pid}.pdb"}
                        if control_id not in source_jobs:
                            require(str(source) in prep["source_snapshots_sha256"] and
                                    sha(source) == prep["source_snapshots_sha256"][str(source)], "Frozen source snapshot changed")
                            require(len(P.sdf_records(source)) == 1, "Source snapshot is not one SDF record")
                            relative = f"sources/{pid}/mol_{si:05d}.sdf"
                            put(relative, source.read_bytes())
                            require(payloads[relative] == prep["source_snapshots_sha256"][str(source)], "Source changed while copying")
                            source_jobs[control_id] = {**base, "id": control_id, "role": "source", "mol_index": si,
                                                      "sdf": relative, "source_task_id": control_id}
                        block = r["molblock"] + f"\n> <FULL_JOB_ID>\n{jid}\n\n> <SOURCE_INDEX>\n{si}\n\n$$$$\n"
                        original_sdf = (work / "products" / pid / f"mol_{mi:05d}.sdf").resolve()
                        require(Path(ix["sdf"]).resolve() == original_sdf and original_sdf.read_text(encoding="utf-8") == block,
                                "Saved product SDF differs from frozen database")
                        relative = f"generated/{pid}/mol_{mi:05d}.sdf"
                        put(relative, block)
                        product_jobs.append({**base, "id": f"{pid}/generated/{mi}", "role": "generated", "mol_index": mi,
                            "sdf": relative, "source_task_id": control_id, "smiles": r["smiles"], "job_id": jid,
                            "unit_id": r["unit_id"], "sample_index": r["sample_index"],
                            "bridge_success": True, "bridge_no_severe_clash": True})
                    print(f"Export {pid}: {len(products)} products", flush=True)
            require(before == file_state(path), "Result database changed during export")
    require(len(product_jobs) == args.expect_generated and source_jobs, "Export did not process expected molecules")
    for pid, p in prep["pockets"].items():
        path = Path(p["pdb_path"])
        require(sha(path) == prep["source_files_sha256"][str(path)], "Frozen pocket input changed")
        put(f"pockets/{pid}.pdb", path.read_bytes())
        require(payloads[f"pockets/{pid}.pdb"] == prep["source_files_sha256"][str(path)], "Pocket changed while copying")
    require(sha(work / "jobs.sqlite") == prep["jobs_sha256"], "Frozen jobs changed during export")
    for name in provenance_names:
        put(f"provenance/{name}", (work / name).read_bytes())
        require(payloads[f"provenance/{name}"] == input_hashes[name], "Generation provenance changed during export")
    put("provenance/used_jobs.json", json.dumps(proof_jobs, ensure_ascii=False, indent=2))
    script_hashes = {SELF.name: sha(SELF), **{name: sha(SELF.parent / name) for name in HELPERS}}
    data = {"version": VERSION, "status": "complete", "script_hashes": script_hashes, "files": payloads,
            "generation_work_dir": str(work), "n_pockets": len(rows), "n_source": len(source_jobs),
            "n_generated": len(product_jobs), "n_tasks": len(source_jobs) + len(product_jobs),
            "first_stage_source_run": prep.get("source_run"),
            "first_stage_source_records": sum(p["n_source"] for p in prep["pockets"].values()),
            "source_scope": "unique (pocket, source_index) controls referenced by existing exported products",
            "jobs": sorted(source_jobs.values(), key=lambda j: (j["pocket"], j["mol_index"])) + product_jobs,
            "pockets": rows, "generation_report": full,
            "selection": "all per-pocket canonical-SMILES unique bridge-success/no-severe-clash products; no further filter"}
    P.write_json(dest / "dataset_manifest.json", data)
    P.write_json(dest / "export_summary.json", {k: v for k, v in data.items() if k not in ("files", "jobs", "pockets", "generation_report")})
    P.write_json(dest / "export_progress.json", {"status": "complete", "n_generated": len(product_jobs), "n_source": len(source_jobs)})
    validate_dataset(dest)
    temporary = Path(str(archive) + ".tmp")
    with tarfile.open(temporary, "w:gz") as tar:
        tar.add(dest, arcname=dest.name)
        for name in script_hashes:
            tar.add(SELF.parent / name, arcname=f"scripts/{name}")
    temporary.replace(archive)
    print(f"Export complete: {len(rows)} pockets, {len(product_jobs)} products + {len(source_jobs)} source controls", flush=True)
    print(f"Archive: {archive}\nSHA256: {sha(archive)}", flush=True)


def validate_dataset(root):
    root = Path(root).resolve()
    data = P.read_json(root / "dataset_manifest.json")
    require(data["version"] == VERSION and data["status"] == "complete", "Incomplete/unknown dataset")
    require(data["script_hashes"] == {SELF.name: sha(SELF), **{n: sha(SELF.parent / n) for n in HELPERS}}, "Export/run code changed")
    jobs = data["jobs"]
    require(len(jobs) == data["n_tasks"] > 0 and len({j["id"] for j in jobs}) == len(jobs), "Duplicate/missing tasks")
    for relative, digest in data["files"].items():
        require(sha(P.safe_path(root, relative)) == digest, f"Payload changed: {relative}")
    expected = {j["sdf"] for j in jobs}
    actual = {p.relative_to(root).as_posix() for d in ("sources", "generated") for p in (root / d).rglob("*.sdf")}
    require(len(expected) == len(jobs) and expected == actual, "Mixed/missing SDF files")
    controls = {j["id"]: j for j in jobs if j["role"] == "source"}
    outputs = [j for j in jobs if j["role"] == "generated"]
    require(len(controls) == data["n_source"] > 0 and len(outputs) == data["n_generated"] > 0 and
            len(controls) + len(outputs) == len(jobs), "Role/count mismatch")
    pockets = {p["pocket"]: p for p in data["pockets"]}
    require(len(pockets) == len(data["pockets"]) == data["n_pockets"], "Duplicate/missing pockets")
    counts = Counter(j["pocket"] for j in outputs)
    require(all(counts[pid] == int(p["n_unique_valid"]) for pid, p in pockets.items()), "Per-pocket product count mismatch")
    for j in jobs:
        pid = j["pocket"]
        require(pid in pockets and P.re.fullmatch(r"[A-Za-z0-9_-]+", pid) and
                j["id"] == f"{pid}/{j['role']}/{j['mol_index']}" and isinstance(j["mol_index"], int) and
                j["mol_index"] >= 0 and j["sdf"] in data["files"] and j["pocket_path"] in data["files"], "Unsafe/unhashed task")
        source = controls.get(j["source_task_id"])
        require(source and source["pocket"] == pid and source["source_index"] == j["source_index"] and
                source["mol_index"] == source["source_index"] and source["source_task_id"] == source["id"],
                "Product/control identity mismatch")
        if j["role"] == "generated":
            require(j["bridge_success"] is True and j["bridge_no_severe_clash"] is True, "Unexpected product selection")
    require({j["source_task_id"] for j in outputs} == set(controls), "Unreferenced/missing source controls")
    return data


def report(out, data, rows, state):
    lookup = {r["id"]: r for r in rows}
    require(set(lookup) == {j["id"] for j in data["jobs"]} and len(rows) == len(lookup), "Report task denominator mismatch")
    paired, pockets, deltas = [], [], []
    for r in rows:
        require(r["status"] in ("ok", "failed", "pending") and
                (isinstance(r["score"], (float, int)) and math.isfinite(r["score"]) if r["status"] == "ok" else r["score"] is None), "Invalid result status/score")
        if r["role"] != "generated":
            continue
        source = lookup[r["source_task_id"]]
        good = r["status"] == source["status"] == "ok"
        delta = r["score"] - source["score"] if good else None
        paired.append({"pocket": r["pocket"], "product_id": r["id"], "source_task_id": source["id"],
                       "source_index": r["source_index"], "job_id": r["job_id"], "smiles": r["smiles"],
                       "product_status": r["status"], "source_status": source["status"],
                       "product_score": r["score"], "source_score": source["score"], "delta_score": delta,
                       "not_worse": delta <= 0 if good else False, "pair_status": "ok" if good else "unscored",
                       "product_error": r["error"], "source_error": source["error"]})
        if good:
            deltas.append(delta)
    for p in data["pockets"]:
        pid = p["pocket"]
        local = [r for r in paired if r["pocket"] == pid]
        controls = [r for r in rows if r["pocket"] == pid and r["role"] == "source"]
        ds = [r["delta_score"] for r in local if r["pair_status"] == "ok"]
        scores = [r["product_score"] for r in local if r["product_status"] == "ok"]
        ns = [r["score"] for r in controls if r["status"] == "ok"]
        success = sum(d <= 0 for d in ds)
        pockets.append({"pocket": pid, "generation_status": p["status"], "n_raw_received": int(p["n_raw_received"]),
            "n_generated": len(local), "n_source_controls": len(controls), "n_source_scored": len(ns),
            "n_product_scored": len(scores), "n_product_failed": sum(r["product_status"] == "failed" for r in local),
            "n_source_failed": sum(r["status"] == "failed" for r in controls), "n_paired": len(ds),
            "median_product_score": statistics.median(scores) if scores else None,
            "median_source_score": statistics.median(ns) if ns else None,
            "median_delta_score": statistics.median(ds) if ds else None,
            "n_not_worse": success, "fraction_not_worse_paired": success/len(ds) if ds else None,
            "fraction_not_worse_all_products": success/len(local) if local else None,
            "n_positive_product_scores": sum(s > 0 for s in scores),
            "n_positive_source_scores": sum(s > 0 for s in ns),
            "status": "zero_products" if not local else "scored" if len(ds) == len(local) else "incomplete_pairs"})
    P.write_csv(out / "paired_molecules.csv", paired)
    P.write_csv(out / "paired_pockets.csv", pockets)
    result_fields = ["id", "pocket", "role", "mol_index", "source_index", "source_task_id", "status", "score", "error", "work_dir"]
    P.write_csv(out / "molecules.csv", [{k: r[k] for k in result_fields} for r in rows])
    pocket_medians = [p["median_delta_score"] for p in pockets if p["n_paired"]]
    summary = {"version": VERSION, "status": state, "n_tasks": len(rows), "n_source_expected": data["n_source"],
        "n_generated_expected": data["n_generated"], "n_failed": sum(r["status"] == "failed" for r in rows),
        "n_pending": sum(r["status"] == "pending" for r in rows), "n_pockets_total": len(pockets),
        "n_zero_product_pockets": sum(p["n_generated"] == 0 for p in pockets),
        "n_pockets_with_pairs": len(pocket_medians), "n_paired": len(deltas),
        "median_paired_delta": statistics.median(deltas) if deltas else None,
        "median_of_pocket_median_deltas": statistics.median(pocket_medians) if pocket_medians else None,
        "fraction_not_worse_paired": sum(d <= 0 for d in deltas)/len(deltas) if deltas else None,
        "fraction_not_worse_all_products": sum(d <= 0 for d in deltas)/data["n_generated"],
        "n_positive_product_scores": sum(p["n_positive_product_scores"] for p in pockets),
        "n_positive_source_scores": sum(p["n_positive_source_scores"] for p in pockets),
        "generation_report": data["generation_report"],
        "interpretation": "Redocked Vina: product minus its own frozen source, lower is better. All existing unique clear-bridge products included; no score/druglike filter. Failed scores are missing, never zero. Fractions over all products count failures as unsuccessful. Generation raw failures remain in generation_report. Positive/extreme scores retained. Redocking does not test fixed-anchor pose or establish a synthetic route."}
    P.write_json(out / "summary.json", summary)
    return summary


def task_cache(out, job):
    return out / "work" / job["pocket"] / f"{job['role']}_{job['mol_index']:03d}" / "result.json"


def audited_cached(job, root, out, protocol):
    path = task_cache(out, job)
    if not path.exists():
        return None
    cached = P.read_json(path)
    # The existing auditor checks commands, receptor/input identity and interval precision.
    checked, _, _ = Q.audit_task(P, job, root, out, protocol, cached)
    require(checked["status"] == cached["status"] and checked["score"] == cached["score"], "Cache requires repair; do not silently change frozen results")
    require(isinstance(cached.get("artifacts"), dict) and
            (cached["status"] != "ok" or bool(cached["artifacts"])) and
            all(Path(p).is_file() and P.md5(p) == h for p, h in cached["artifacts"].items()), "Cached artifacts changed")
    return cached


def dock(args):
    root = Path(args.dataset_dir).resolve()
    data = validate_dataset(root)
    require(1 <= args.cpu <= 10 and all(math.isfinite(x) and x > 0 for x in
            (args.dock_timeout, args.conversion_timeout, args.report_interval)), "Invalid CPU/timeout/report interval")
    from rdkit import rdBase
    protocol = {"mode": "vina_dock", "vina_exe": P.executable(args.vina_exe), "obabel_exe": P.executable(args.obabel_exe),
        "box_size": 20.0, "exhaustiveness": 8, "num_modes": 1, "cpu": args.cpu, "seed": 42,
        "dock_timeout": args.dock_timeout, "conversion_timeout": args.conversion_timeout,
        "reference_evaluate_md5": P.REFERENCE_MD5, "rdkit_version": rdBase.rdkitVersion,
        "centers": {j["pocket"]: P.pocket_center(P.safe_path(root, j["pocket_path"])) for j in data["jobs"] if j["role"] == "source"}}
    protocol.update(vina_exe_sha256=sha(protocol["vina_exe"]), obabel_exe_sha256=sha(protocol["obabel_exe"]))
    out = root / "vina_redock"
    plan = {"version": VERSION, "dataset_dir": str(root), "dataset_manifest_sha256": sha(root / "dataset_manifest.json"),
            "script_hashes": data["script_hashes"], "protocol": protocol}
    if out.exists():
        require(args.resume and (out / "run_manifest.json").exists(), "Output exists; identical --resume required")
        previous = P.read_json(out / "run_manifest.json")
        require(all(previous.get(k) == v for k, v in plan.items()), "Resume protocol/input/code drift")
    else:
        require(not args.resume, "Nothing to resume")
        out.mkdir()
    lock = out / ".run.lock"
    try:
        handle = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f"Existing writer/stale lock: {lock}; verify its PID before recovery") from exc
    os.write(handle, str(os.getpid()).encode()); os.close(handle)
    rows = [{**j, "status": "pending", "score": None, "error": "", "work_dir": ""} for j in data["jobs"]]
    state, fatal, last_report = "running", None, time.monotonic()
    try:
        P.write_json(out / "run_manifest.json", {**plan, "status": state, "pid": os.getpid()})
        report(out, data, rows, state)
        for i, job in enumerate(data["jobs"]):
            cached = audited_cached(job, root, out, protocol)
            if cached and not (cached["status"] == "failed" and args.retry_failed):
                rows[i] = cached
            else:
                attempts = max([int(p.name.split("_")[1]) for p in task_cache(out, job).parent.glob("attempt_*")] + [0]) + 1
                rows[i] = P.one_dock(job, root, out, protocol, attempts)
                directory = Path(rows[i]["work_dir"])
                rows[i]["artifacts"] = {str(p.resolve()): P.md5(p) for p in directory.iterdir() if p.is_file()}
                P.write_json(task_cache(out, job), rows[i])
            print(f"[{i+1}/{len(rows)}] {job['id']}: {rows[i]['status']} {rows[i]['score']} {rows[i]['error']}", flush=True)
            P.write_json(out / "progress.json", {"status": state, "completed": i+1, "total": len(rows),
                "last_id": job["id"], "last_status": rows[i]["status"], "pid": os.getpid()})
            if time.monotonic() - last_report >= args.report_interval:
                report(out, data, rows, state); last_report = time.monotonic()
        state = "complete_with_failures" if any(r["status"] == "failed" for r in rows) else "complete"
    except BaseException as exc:
        state = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        fatal = exc
    finally:
        try:
            summary = report(out, data, rows, state)
            P.write_json(out / "run_manifest.json", {**plan, "status": state, "pid": os.getpid(),
                "n_failed": summary["n_failed"], "n_pending": summary["n_pending"], "error": str(fatal) if fatal else ""})
            P.write_json(out / "progress.json", {"status": state, "completed": len(rows)-summary["n_pending"],
                "total": len(rows), "n_failed": summary["n_failed"], "pid": os.getpid()})
        finally:
            lock.unlink()
    if fatal:
        raise fatal
    print(f"{state}: {out / 'paired_pockets.csv'}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="action", required=True)
    exp = sub.add_parser("export")
    exp.add_argument("--work_dir", required=True)
    exp.add_argument("--out_dir", required=True)
    exp.add_argument("--expect_pockets", type=int, required=True)
    exp.add_argument("--expect_generated", type=int, required=True)
    exp.set_defaults(func=export)
    run = sub.add_parser("dock")
    run.add_argument("--dataset_dir", required=True)
    run.add_argument("--vina_exe", default="~/vina/vina_1.2.7_linux_x86_64")
    run.add_argument("--obabel_exe", default="obabel")
    run.add_argument("--cpu", type=int, default=10)
    run.add_argument("--dock_timeout", type=float, default=600.0)
    run.add_argument("--conversion_timeout", type=float, default=600.0)
    run.add_argument("--report_interval", type=float, default=60.0)
    run.add_argument("--resume", action="store_true")
    run.add_argument("--retry_failed", action="store_true")
    run.set_defaults(func=dock)
    args = parser.parse_args()
    if os.name == "posix":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    try:
        if args.action == "dock":
            require(not args.retry_failed or args.resume, "--retry_failed requires --resume")
        args.func(args)
    except (RuntimeError, ValueError, OSError, sqlite3.Error, KeyError) as exc:
        parser.exit(2, f"[fatal] {exc}\n")


if __name__ == "__main__":
    main()
