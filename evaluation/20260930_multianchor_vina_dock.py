#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Export frozen multi-anchor results on .66; paired Vina docking on .156.

Vina protocol follows evaluate_molecules.py supplied 2026-09-30: raw pocket
PDB -> obabel -xr; raw ligand SDF -> obabel -h; pocket atom centroid; 20 A box,
exhaustiveness 8, num_modes 1, CPU 10. Both source and products are redocked.
No Torch, ligand relaxation, druglike filtering, or Schrodinger dependency.
Input checksums, per-molecule IDs and failures remain in all denominators.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import io
import json
import math
import os
from pathlib import Path
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tarfile

VERSION = "paired-vina-dock-20260930-v1"
SELF = Path(__file__).resolve()
REFERENCE_MD5 = "35e3a8a918bdd21384e586cd863d3950"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def md5(path):
    return hashlib.md5(Path(path).read_bytes()).hexdigest()


def read_json(path):
    return json.loads(Path(path).read_text(encoding="utf-8-sig"))


def write_json(path, value):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")
    tmp.replace(path)


def read_csv(path):
    with Path(path).open(encoding="utf-8-sig", newline="") as fh:
        return list(csv.DictReader(fh))


def write_csv(path, rows):
    require(rows, f"Empty output table: {path}")
    keys = list(dict.fromkeys(k for row in rows for k in row))
    path = Path(path); tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w", encoding="utf-8-sig", newline="") as fh:
        writer = csv.DictWriter(fh, fieldnames=keys)
        writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def truth(value):
    if value is True or str(value).lower() in ("true", "1"):
        return True
    require(value is False or str(value).lower() in ("false", "0"), f"Invalid boolean: {value}")
    return False


def sdf_records(path):
    """Split at delimiters without stripping the first (possibly empty) title."""
    data = Path(path).read_text(encoding="utf-8")
    records, start = [], 0
    for match in re.finditer(r"(?m)^\$\$\$\$[ \t]*$", data):
        record = data[start:match.start()]
        require(record.strip(), f"Empty SDF record: {path}")
        records.append(record + "$$$$\n")
        start = match.end() + (data[match.end():match.end()+1] == "\n")
    tail = data[start:]
    if not records and "M  END" in tail:
        return [tail + ("" if tail.endswith("\n") else "\n") + "$$$$\n"]
    require(not tail.strip(), f"Unterminated or extra SDF record: {path}")
    return records


def export(args):
    work, dest = Path(args.work_dir).resolve(), Path(args.out_dir).resolve()
    require(re.fullmatch(r"\d{8}_[A-Za-z0-9_-]+", dest.name), "Use YYYYMMDD_source directory name")
    archive = dest.with_suffix(".tar.gz")
    require(not dest.exists() and not archive.exists(), f"Export destination already exists: {dest}")
    spec = read_json(work / "spec.json")
    run = read_json(work / "run_manifest.json")
    report = read_json(work / "validation_report.json")
    require(run["status"] == report["status"] == "complete", "Sampling/report not complete")
    require(run["spec_md5"] == report["spec_md5"] == md5(work / "spec.json"), "Spec/report hash mismatch")
    require(spec["budget_offsets"] == [0], "This paired export requires p0 only")
    require(spec["gate_plan"]["source_mode"] == spec["gate_plan"]["second_mode"] == "off", "Unexpected gate plan")
    require(spec.get("graph_reconstruction", {}).get("version") == "anchor-graph-smoke-20260930-v1",
            "Expected frozen real-block graph reconstruction")
    pockets = spec["pockets"]
    require(len(pockets) == args.expect_pockets > 0, "Pocket count differs from export plan")
    summary = read_csv(work / "validation_summary.csv")
    require(len(summary) == len(pockets) and {r["pocket"] for r in summary} == set(pockets), "Summary pocket mismatch")
    require(all(r["budget"] == "budget_p0" for r in summary), "Mixed budgets")
    counts = {r["pocket"]: int(r["n_saved"]) for r in summary}
    require(sum(counts.values()) == args.expect_generated > 0, "Generated count differs from export plan")
    details = read_csv(work / "validation_molecules.csv")
    keyed = {(r["pocket"], int(r["mol_index"])): r for r in details}
    require(len(keyed) == len(details) == args.expect_generated and
            set(keyed) == {(p, i) for p, n in counts.items() for i in range(n)}, "Molecule IDs mismatch")
    require(all(r["budget"] == "budget_p0" and truth(r["bridge_success"]) for r in details),
            "Saved output is not a validated graph bridge")
    # Collect and validate every input before creating an export directory.
    copies, texts, jobs, pocket_rows = [], [], [], []
    for pid, entry in pockets.items():
        require(re.fullmatch(r"[A-Za-z0-9_-]+", pid), f"Unsafe pocket ID: {pid}")
        require(len(entry.get("building_blocks", [])) == 2, f"Not real two-block anchors: {pid}")
        for key, digest in (("source_snapshot", "source_md5"), ("pdb_path", "pdb_md5")):
            require(md5(entry[key]) == entry[digest], f"Input changed: {pid}/{key}")
        require(len(sdf_records(entry["source_snapshot"])) == 1, f"Expected one source molecule: {pid}")
        receptor = f"pockets/{pid}_pocket.pdb"
        source = f"sources/{pid}/mol_000.sdf"
        copies.extend([(Path(entry["pdb_path"]), receptor), (Path(entry["source_snapshot"]), source)])
        base = {"pocket": pid, "source_index": entry["source_index"], "source_id": entry["src_id"],
                "pocket_path": receptor}
        jobs.append({**base, "id": f"{pid}/source/0", "role": "source", "mol_index": 0,
                     "sdf": source, "bridge_success": False, "bridge_no_severe_clash": False})
        n = counts[pid]
        generated = work / "runs/budget_p0" / pid / "generated_mols.sdf"
        records = sdf_records(generated) if generated.exists() else []
        if n and not generated.exists():
            singles = sorted((work / "runs/budget_p0" / pid).glob("mol_*.sdf"))
            require(len(singles) == n, f"Missing SDF outputs: {pid}")
            for single in singles:
                parsed = sdf_records(single)
                require(len(parsed) == 1, f"Not one molecule: {single}")
                records.extend(parsed)
        require(len(records) == n, f"Saved/SDF count mismatch: {pid}: {len(records)} != {n}")
        for i, record in enumerate(records):
            rel = f"generated/{pid}/mol_{i:03d}.sdf"
            texts.append((rel, record))
            detail = keyed[(pid, i)]
            jobs.append({**base, "id": f"{pid}/generated/{i}", "role": "generated", "mol_index": i,
                         "sdf": rel, "bridge_success": True,
                         "bridge_no_severe_clash": truth(detail["bridge_no_severe_clash"])})
        row = next(r for r in summary if r["pocket"] == pid)
        pocket_rows.append({"pocket": pid, "n_generated": n, "sampling_attempts": int(row["attempts"]),
                            "n_bridge_no_severe_clash": int(row["n_bridge_no_severe_clash"]),
                            "source_index": entry["source_index"], "source_id": entry["src_id"]})
    dest.mkdir(parents=True)
    for original, relative in copies:
        target = dest / relative; target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(original, target)
        require(md5(original) == md5(target), f"Copy mismatch: {original}")
    for relative, data in texts:
        target = dest / relative; target.parent.mkdir(parents=True, exist_ok=True)
        target.write_text(data, encoding="utf-8", newline="\n")
    provenance = dest / "provenance"; provenance.mkdir()
    for name in ("spec.json", "run_manifest.json", "validation_report.json", "validation_summary.csv", "validation_molecules.csv"):
        shutil.copy2(work / name, provenance / name)
    files = {p.relative_to(dest).as_posix(): md5(p) for p in sorted(dest.rglob("*")) if p.is_file()}
    manifest = {"version": VERSION, "script_name": SELF.name, "script_md5": md5(SELF),
                "origin_work_dir": str(work), "origin_spec_md5": md5(work / "spec.json"),
                "n_source": len(pockets), "n_generated": args.expect_generated,
                "n_tasks": len(jobs), "pockets": pocket_rows, "jobs": jobs, "files": files,
                "gate_plan": spec["gate_plan"], "status": "complete"}
    write_json(dest / "dataset_manifest.json", manifest)
    # Recheck against the frozen spec after copying, including possible races.
    for pid, entry in pockets.items():
        require(md5(dest / f"sources/{pid}/mol_000.sdf") == entry["source_md5"] and
                md5(dest / f"pockets/{pid}_pocket.pdb") == entry["pdb_md5"], f"Input changed during export: {pid}")
    require(md5(work / "spec.json") == report["spec_md5"], "Spec changed during export")
    write_csv(dest / "export_summary.csv", pocket_rows)
    validate_dataset(dest)
    with tarfile.open(archive, "w:gz") as tar:
        tar.add(dest, arcname=dest.name)
        tar.add(SELF, arcname=f"scripts/{SELF.name}")
    # export_summary is a convenience view, not an untracked docking input.
    print(f"Exported {len(pockets)} sources + {args.expect_generated} products = {len(jobs)} dock tasks", flush=True)
    print(f"Archive: {archive}\nMD5: {md5(archive)}", flush=True)


def safe_path(root, relative):
    require(isinstance(relative, str) and not Path(relative).is_absolute(), "Absolute payload path")
    path = (root / relative).resolve()
    require(path != root and root in path.parents, "Payload path escapes dataset")
    return path


def validate_dataset(root):
    root = Path(root).resolve()
    data = read_json(root / "dataset_manifest.json")
    require(data["version"] == VERSION and data["status"] == "complete", "Incomplete/unknown dataset")
    require(data["script_md5"] == md5(SELF), "Export/run script hash differs")
    jobs = data["jobs"]
    require(len(jobs) == data["n_tasks"] > 0 and len({j["id"] for j in jobs}) == len(jobs), "Missing/duplicate tasks")
    require(sum(j["role"] == "source" for j in jobs) == data["n_source"] > 0 and
            sum(j["role"] == "generated" for j in jobs) == data["n_generated"] > 0 and
            all(j["role"] in ("source", "generated") for j in jobs), "Task role/count mismatch")
    for relative, digest in data["files"].items():
        require(md5(safe_path(root, relative)) == digest, f"Payload changed: {relative}")
    expected_sdfs = {j["sdf"] for j in jobs}
    require(len(expected_sdfs) == len(jobs) and
            expected_sdfs == {p.relative_to(root).as_posix() for parent in ("sources", "generated")
                             for p in (root / parent).rglob("*.sdf")}, "Mixed or missing SDF files")
    require(len(data["pockets"]) == data["n_source"] and
            len({p["pocket"] for p in data["pockets"]}) == data["n_source"], "Pocket count mismatch")
    require({j["pocket"] for j in jobs} == {p["pocket"] for p in data["pockets"]}, "Task pocket set mismatch")
    for pocket in data["pockets"]:
        pid = pocket["pocket"]; local = [j for j in jobs if j["pocket"] == pid]
        require(sum(j["role"] == "source" for j in local) == 1 and
                sum(j["role"] == "generated" for j in local) == pocket["n_generated"], "Per-pocket count mismatch")
        require(sum(j["role"] == "generated" and truth(j["bridge_no_severe_clash"]) for j in local)
                == pocket["n_bridge_no_severe_clash"], "Clash metadata mismatch")
        for job in local:
            require(re.fullmatch(r"[A-Za-z0-9_-]+", pid) and job["id"] == f"{pid}/{job['role']}/{job['mol_index']}"
                    and int(job["mol_index"]) >= 0, "Unsafe/inconsistent task ID")
            require(job["sdf"] in data["files"] and job["pocket_path"] in data["files"], "Unhashed input")
            safe_path(root, job["sdf"]); safe_path(root, job["pocket_path"])
    return data


class DockFailure(Exception):
    pass


def execute(command, directory, timeout):
    """Record each tool command; kill the process group on timeout/interruption."""
    directory = Path(directory)
    ordinal = len(list(directory.glob("command_*.json")))
    write_json(directory / f"command_{ordinal:02d}.json", {"argv": command, "timeout": timeout})
    proc = subprocess.Popen(command, cwd=str(directory), stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                            text=True, errors="replace", start_new_session=(os.name == "posix"))
    def kill():
        if proc.poll() is None:
            if os.name == "posix":
                os.killpg(proc.pid, signal.SIGKILL)
            else:
                proc.kill()
    try:
        stdout, stderr = proc.communicate(timeout=timeout)
    except subprocess.TimeoutExpired:
        kill(); stdout, stderr = proc.communicate()
        (directory / f"command_{ordinal:02d}.log").write_text(stdout + stderr, encoding="utf-8")
        raise DockFailure("tool_timeout")
    except BaseException:
        kill(); proc.communicate(); raise
    (directory / f"command_{ordinal:02d}.log").write_text(stdout + stderr, encoding="utf-8")
    return proc.returncode, stdout, stderr


def pocket_center(path):
    coords = []
    for line in Path(path).read_text(encoding="utf-8").splitlines():
        if line.startswith(("ATOM", "HETATM")):
            try:
                coords.append(tuple(float(line[a:b]) for a, b in ((30, 38), (38, 46), (46, 54))))
            except ValueError as exc:
                raise RuntimeError(f"Malformed pocket coordinate: {path}") from exc
    require(coords and all(math.isfinite(x) for p in coords for x in p), f"Empty/nonfinite pocket: {path}")
    return [sum(p[i] for p in coords) / len(coords) for i in range(3)]


def valid_ligand(path):
    from rdkit import Chem
    require(len(sdf_records(path)) == 1, f"Expected one exported molecule: {path}")
    with Path(path).open("rb") as fh:
        mols = list(Chem.ForwardSDMolSupplier(fh, removeHs=False, sanitize=True))
    if len(mols) != 1 or mols[0] is None:
        raise DockFailure("invalid_ligand")
    mol = mols[0]
    if mol.GetNumConformers() != 1 or mol.GetNumHeavyAtoms() == 0 or len(Chem.GetMolFrags(mol)) != 1:
        raise DockFailure("invalid_ligand")
    if not all(math.isfinite(float(x)) for p in mol.GetConformer().GetPositions() for x in p):
        raise DockFailure("invalid_ligand")


def converted(command, output, directory, timeout):
    rc, _, _ = execute(command, directory, timeout)
    if rc != 0 or not output.is_file() or not any(line.startswith(("ATOM", "HETATM"))
                                               for line in output.read_text().splitlines()):
        raise DockFailure("conversion_failed")


def parse_dock(stdout, output):
    mode = re.search(r"(?m)^\s*1\s+([-+]?\d+(?:\.\d+)?)\s+", stdout)
    if mode is None or not output.is_file():
        raise DockFailure("missing_dock_score")
    data = output.read_text(encoding="utf-8", errors="replace")
    remark = re.search(r"REMARK VINA RESULT:\s*([-+]?\d+(?:\.\d+)?)", data)
    if remark is None or not any(line.startswith(("ATOM", "HETATM")) for line in data.splitlines()):
        raise DockFailure("missing_docked_pose")
    score, file_score = float(mode[1]), float(remark[1])
    if not math.isfinite(score) or abs(score - file_score) > 0.002:
        raise DockFailure("inconsistent_dock_score")
    return score


def one_dock(job, root, out, protocol, attempts):
    directory = out / "work" / job["pocket"] / f"{job['role']}_{job['mol_index']:03d}" / f"attempt_{attempts:03d}"
    directory.mkdir(parents=True)
    result = {**job, "status": "pending", "score": None, "error": "", "work_dir": str(directory)}
    try:
        sdf = safe_path(root, job["sdf"])
        valid_ligand(sdf)
        receptor = out / "receptors" / f"{job['pocket']}.pdbqt"
        receptor.parent.mkdir(exist_ok=True)
        receptor_record = receptor.with_suffix(".json")
        input_digest = md5(safe_path(root, job["pocket_path"]))
        if receptor.exists():
            require(receptor_record.exists(), "Untracked receptor cache")
            frozen = read_json(receptor_record)
            require(frozen == {"input_md5": input_digest, "pdbqt_md5": md5(receptor)}, "Receptor cache changed")
        if not receptor.exists():
            temporary = directory / "receptor.pdbqt"
            converted([protocol["obabel_exe"], str(safe_path(root, job["pocket_path"])), "-O", str(temporary), "-xr"],
                      temporary, directory, protocol["conversion_timeout"])
            shutil.copy2(temporary, receptor)
            write_json(receptor_record, {"input_md5": input_digest, "pdbqt_md5": md5(receptor)})
        ligand, docked = directory / "ligand.pdbqt", directory / "docked.pdbqt"
        converted([protocol["obabel_exe"], str(sdf), "-O", str(ligand), "-h"],
                  ligand, directory, protocol["conversion_timeout"])
        cx, cy, cz = protocol["centers"][job["pocket"]]
        command = [protocol["vina_exe"], "--receptor", str(receptor), "--ligand", str(ligand),
                   "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
                   "--size_x", str(protocol["box_size"]), "--size_y", str(protocol["box_size"]),
                   "--size_z", str(protocol["box_size"]), "--out", str(docked), "--num_modes", "1",
                   "--exhaustiveness", str(protocol["exhaustiveness"]), "--cpu", str(protocol["cpu"]),
                   "--seed", str(protocol["seed"])]
        rc, stdout, _ = execute(command, directory, protocol["dock_timeout"])
        if rc != 0:
            raise DockFailure(f"vina_exit_{rc}")
        result["score"] = parse_dock(stdout, docked)
        result["status"] = "ok"
        result["artifacts"] = {str(p): md5(p) for p in directory.glob("*") if p.is_file()}
    except DockFailure as exc:
        result["status"] = "failed"; result["error"] = str(exc)
    write_json(directory.parent / "result.json", result)
    return result


def stats(values):
    require(all(math.isfinite(x) for x in values), "Nonfinite score reached statistics")
    return {"median": statistics.median(values) if values else None,
            "mean": statistics.mean(values) if values else None,
            "std": statistics.stdev(values) if len(values) > 1 else None}


def report(out, data, rows, state):
    paired, scored_rows, all_delta, pocket_delta = [], [], [], []
    sources = {r["pocket"]: r for r in rows if r["role"] == "source"}
    for pocket in data["pockets"]:
        pid = pocket["pocket"]; src = sources[pid]
        local = [r for r in rows if r["pocket"] == pid and r["role"] == "generated"]
        delta, clear_delta, scores = [], [], []
        for row in local:
            comparison = {**row, "source_status": src["status"], "source_score": src["score"], "delta_score": None}
            if row["status"] == "ok":
                scores.append(row["score"])
                if src["status"] == "ok":
                    change = row["score"] - src["score"]
                    comparison["delta_score"] = change; delta.append(change)
                    if row["bridge_no_severe_clash"]:
                        clear_delta.append(change)
            scored_rows.append(comparison)
        scored_rows.append({**src, "source_status": src["status"], "source_score": src["score"], "delta_score": None})
        not_worse = sum(x <= 0 for x in delta)
        n = len(local)
        paired.append({"pocket": pid, "n_generated_expected": n, "n_scored": len(scores),
                       "n_failed": sum(r["status"] == "failed" for r in local),
                       "n_pending": sum(r["status"] == "pending" for r in local),
                       "source_status": src["status"], "source_score": src["score"], "n_paired": len(delta),
                       "median_vina_dock": stats(scores)["median"],
                       "median_delta_vina_dock": stats(delta)["median"],
                       "fraction_not_worse_scored": not_worse / len(delta) if delta else None,
                       "fraction_not_worse_all_generated": not_worse / n if n else None,
                       "n_no_severe_clash_expected": pocket["n_bridge_no_severe_clash"],
                       "n_no_severe_clash_paired": len(clear_delta),
                       "median_delta_no_severe_clash": stats(clear_delta)["median"],
                       "sampling_attempts": pocket["sampling_attempts"],
                       "status": ("zero_generation" if not n else "complete" if len(delta) == n else "incomplete_pairs")})
        all_delta.extend(delta)
        if delta:
            pocket_delta.append(statistics.median(delta))
    write_csv(out / "molecules.csv", scored_rows)
    write_csv(out / "paired.csv", paired)
    energy = []
    for role in ("source", "generated"):
        local = [r for r in rows if r["role"] == role]
        values = [r["score"] for r in local if r["status"] == "ok"]
        energy.append({"model": role, "metric": "vina_dock", **stats(values), "n_valid": len(values), "n_total": len(local)})
    energy.append({"model": "generated_minus_source", "metric": "paired_vina_dock_delta",
                   **stats(all_delta), "n_valid": len(all_delta), "n_total": data["n_generated"]})
    write_csv(out / "energy_summary.csv", energy)
    summary = {"version": VERSION, "status": state, "n_source_expected": data["n_source"],
               "n_generated_expected": data["n_generated"], "n_tasks": len(rows),
               "n_failed": sum(r["status"] == "failed" for r in rows),
               "n_pending": sum(r["status"] == "pending" for r in rows),
               "n_paired": len(all_delta), "median_paired_delta": stats(all_delta)["median"],
               "median_of_pocket_median_deltas": stats(pocket_delta)["median"],
               "n_pockets_with_pairs": len(pocket_delta), "n_pockets_total": len(data["pockets"]),
               "sampling_attempts": sum(p["sampling_attempts"] for p in data["pockets"]),
               "interpretation": "Redocked Vina, generated minus corresponding first-stage source; lower is better. "
                                 "Medians describe scored/paired molecules, failures stay in count denominators; "
                                 "redocked poses do not preserve fixed anchor placement or establish a synthetic route."}
    write_json(out / "summary.json", summary)


def executable(value):
    found = shutil.which(str(Path(value).expanduser()))
    require(found is not None and Path(found).is_file(), f"Executable missing: {value}")
    return str(Path(found).resolve())


def dock(args):
    root = Path(args.dataset_dir).resolve()
    data = validate_dataset(root)
    require(1 <= args.cpu <= 10 and args.exhaustiveness > 0 and 0 <= args.seed <= 2147483647 and
            all(math.isfinite(x) and x > 0 for x in
                (args.box_size, args.dock_timeout, args.conversion_timeout)), "Invalid docking parameters (CPU must be 1..10)")
    from rdkit import rdBase  # Check actual CPU reader dependency before any expensive work.
    protocol = {"mode": "vina_dock", "vina_exe": executable(args.vina_exe),
                "obabel_exe": executable(args.obabel_exe), "box_size": args.box_size,
                "exhaustiveness": args.exhaustiveness, "num_modes": 1, "cpu": args.cpu,
                "seed": args.seed, "dock_timeout": args.dock_timeout,
                "conversion_timeout": args.conversion_timeout,
                "reference_evaluate_md5": REFERENCE_MD5, "rdkit_version": rdBase.rdkitVersion,
                "centers": {p["pocket"]: pocket_center(safe_path(root, next(j["pocket_path"] for j in data["jobs"]
                                                     if j["pocket"] == p["pocket"]))) for p in data["pockets"]}}
    protocol["vina_exe_md5"] = md5(protocol["vina_exe"])
    protocol["obabel_exe_md5"] = md5(protocol["obabel_exe"])
    out = Path(args.outdir).resolve() if args.outdir else root / "vina_dock"
    plan = {"version": VERSION, "script_md5": md5(SELF), "dataset_manifest_md5": md5(root / "dataset_manifest.json"),
            "dataset_dir": str(root), "protocol": protocol}
    if out.exists():
        require(args.resume and (out / "run_manifest.json").exists(), "Output exists; use --resume with identical inputs")
        previous = read_json(out / "run_manifest.json")
        require(all(previous.get(k) == v for k, v in plan.items()), "Resume protocol/input drift")
    else:
        require(not args.resume, "Nothing to resume")
        out.mkdir(parents=True)
    lock = out / ".run.lock"
    try:
        handle = os.open(str(lock), os.O_WRONLY | os.O_CREAT | os.O_EXCL)
    except FileExistsError as exc:
        raise RuntimeError(f"Existing writer/unclean termination: {lock}; verify recorded PID before removing lock") from exc
    os.write(handle, str(os.getpid()).encode()); os.close(handle)
    rows = [{**j, "status": "pending", "score": None, "error": "", "work_dir": ""} for j in data["jobs"]]
    state, fatal = "running", None
    try:
        write_json(out / "run_manifest.json", {**plan, "status": state, "pid": os.getpid()})
        for i, job in enumerate(data["jobs"]):
            task_dir = out / "work" / job["pocket"] / f"{job['role']}_{job['mol_index']:03d}"
            cache = task_dir / "result.json"
            if cache.exists():
                previous = read_json(cache)
                require(all(previous.get(k) == v for k, v in job.items()), f"Cached task differs: {job['id']}")
                require(previous["status"] in ("ok", "failed"), "Unknown cached task status")
                if previous["status"] == "ok":
                    require(isinstance(previous["score"], (int, float)) and math.isfinite(previous["score"]), "Bad cached score")
                    require(previous.get("artifacts") and all(md5(p) == digest for p, digest in previous["artifacts"].items()),
                            "Successful cached artifacts changed")
                    rows[i] = previous
                    print(f"[{i+1}/{len(rows)}] cached {job['id']}: {previous['score']}", flush=True)
                    continue
            attempts = len(list(task_dir.glob("attempt_*"))) + 1
            rows[i] = one_dock(job, root, out, protocol, attempts)
            print(f"[{i+1}/{len(rows)}] {job['id']}: {rows[i]['status']} {rows[i]['score']} {rows[i]['error']}", flush=True)
            report(out, data, rows, "running")
        require(len(rows) == data["n_tasks"] and all(r["status"] != "pending" for r in rows), "Incomplete task loop")
        state = "complete_with_failures" if any(r["status"] == "failed" for r in rows) else "complete"
    except BaseException as exc:
        state = "interrupted" if isinstance(exc, (KeyboardInterrupt, SystemExit)) else "failed"
        fatal = exc
    finally:
        try:
            report(out, data, rows, state)
            write_json(out / "run_manifest.json", {**plan, "status": state, "pid": os.getpid(),
                       "n_failed": sum(r["status"] == "failed" for r in rows),
                       "n_pending": sum(r["status"] == "pending" for r in rows), "error": str(fatal) if fatal else ""})
        finally:
            lock.unlink()
    if fatal is not None:
        raise fatal
    require(state == "complete", "Some scores failed; failures retained. Inspect molecules.csv; identical --resume retries failures.")
    print(f"Complete: {out / 'paired.csv'}", flush=True)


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
    run.add_argument("--outdir", default="")
    run.add_argument("--vina_exe", default="~/vina/vina_1.2.7_linux_x86_64")
    run.add_argument("--obabel_exe", default="obabel")
    run.add_argument("--box_size", type=float, default=20.0)
    run.add_argument("--exhaustiveness", type=int, default=8)
    run.add_argument("--cpu", type=int, default=10)
    run.add_argument("--seed", type=int, default=42)
    run.add_argument("--dock_timeout", type=float, default=600.0)
    run.add_argument("--conversion_timeout", type=float, default=600.0)
    run.add_argument("--resume", action="store_true")
    run.set_defaults(func=dock)
    args = parser.parse_args()
    if os.name == "posix":
        signal.signal(signal.SIGTERM, lambda *_: (_ for _ in ()).throw(KeyboardInterrupt("SIGTERM")))
    try:
        args.func(args)
    except (RuntimeError, ValueError, FileNotFoundError) as exc:
        parser.exit(2, f"[fatal] {exc}\n")


if __name__ == "__main__":
    main()
