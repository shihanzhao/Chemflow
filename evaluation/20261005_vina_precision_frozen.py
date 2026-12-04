#!/usr/bin/env python
"""Recover frozen Vina results offline; never run Vina or OpenBabel.

Vina 1.2.7 vina.cpp prints the console affinity with 4 significant digits,
but vina_remarks writes 3 decimal places. Compare their rounding intervals,
not a fixed absolute tolerance. Keep console affinity as in the main table.
Original inputs/results are read-only; output must be a new directory.
"""
from __future__ import annotations

import argparse
from decimal import Decimal, localcontext
import importlib.util
import math
from pathlib import Path
import re
import sys

VERSION = "recover-vina-dock-20261002-v1"
ORIGINAL_NAME = "20260930_multianchor_vina_dock.py"
ORIGINAL_MD5 = "06c06690c0ea8aec24f85859d83c2070"
NUMBER = r"[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?"
SOURCE = "https://github.com/ccsb-scripps/AutoDock-Vina/blob/v1.2.7/src/lib/vina.cpp"


def require(ok, message):
    if not ok:
        raise RuntimeError(message)


def load_original(path):
    import hashlib
    path = Path(path).resolve()
    require(hashlib.md5(path.read_bytes()).hexdigest() == ORIGINAL_MD5,
            "Original evaluator changed; restore frozen 20260930 script")
    spec = importlib.util.spec_from_file_location("frozen_vina_dock", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def console_interval(value):
    """Bounds for defaultfloat precision=4, including decade boundaries."""
    if value == 0:
        return Decimal(0), Decimal(0)
    absolute = abs(value)
    order = absolute.adjusted()
    half = Decimal(5).scaleb(order - 4)
    lower_half = half / 10 if absolute == Decimal(1).scaleb(order) else half
    lower, upper = absolute - lower_half, absolute + half
    return (lower, upper) if value > 0 else (-upper, -lower)


def parse_scores(log_text, pose_text):
    rows = re.findall(rf"(?m)^\s*1\s+({NUMBER})\s+({NUMBER})\s+({NUMBER})\s*$", log_text)
    remarks = re.findall(r"(?m)^REMARK VINA RESULT:\s*([-+]?\d+\.\d{3})\s+", pose_text)
    require(len(rows) == len(remarks) == 1, "Missing/duplicate mode-1 score or invalid PDBQT precision")
    require(re.findall(r"(?m)^MODEL\s+(\d+)\s*$", pose_text) == ["1"] and
            len(re.findall(r"(?m)^ENDMDL\s*$", pose_text)) == 1 and
            any(line.startswith(("ATOM", "HETATM")) for line in pose_text.splitlines()),
            "Missing/extra docked models or atoms")
    console_token, file_token = rows[0][0], remarks[0]
    console, file_score = Decimal(console_token), Decimal(file_token)
    require(all(math.isfinite(float(v)) for v in (console, file_score)), "Nonfinite score")
    require(Decimal(format(float(console), ".4g")) == console,
            "Unexpected console precision; this repair supports default Vina verbosity only")
    require(Decimal(rows[0][1]) == Decimal(rows[0][2]) == 0, "Mode-1 RMSD differs from zero")
    with localcontext() as context:
        context.prec = 50
        lower, upper = console_interval(console)
        file_lower, file_upper = file_score - Decimal("0.0005"), file_score + Decimal("0.0005")
        compatible = max(lower, file_lower) <= min(upper, file_upper)
        difference = abs(console - file_score)
    return {"console_token": console_token, "pdbqt_token": file_token,
            "absolute_difference": float(difference), "rounding_compatible": compatible,
            "console_interval_lower": str(lower), "console_interval_upper": str(upper),
            "score": float(console)}


def expected_command(job, out, directory, protocol):
    cx, cy, cz = protocol["centers"][job["pocket"]]
    return [protocol["vina_exe"], "--receptor", str(out / "receptors" / f"{job['pocket']}.pdbqt"),
            "--ligand", str(directory / "ligand.pdbqt"),
            "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
            "--size_x", str(protocol["box_size"]), "--size_y", str(protocol["box_size"]),
            "--size_z", str(protocol["box_size"]), "--out", str(directory / "docked.pdbqt"),
            "--num_modes", "1", "--exhaustiveness", str(protocol["exhaustiveness"]),
            "--cpu", str(protocol["cpu"]), "--seed", str(protocol["seed"])]


def audit_task(old, job, root, out, protocol, cached):
    require(all(cached.get(k) == v for k, v in job.items()), f"Task/input ID changed: {job['id']}")
    require(cached["status"] in ("ok", "failed"), f"Incomplete task: {job['id']}")
    require((cached["status"] == "ok" and cached["error"] == "" and
             isinstance(cached["score"], (float, int)) and math.isfinite(cached["score"])) or
            (cached["status"] == "failed" and cached["score"] is None and cached["error"]),
            f"Invalid cached status/score: {job['id']}")
    parent = out / "work" / job["pocket"] / f"{job['role']}_{job['mol_index']:03d}"
    directory = Path(cached["work_dir"]).resolve()
    require(directory.parent == parent.resolve() and re.fullmatch(r"attempt_\d{3,}", directory.name),
            f"Task path changed: {job['id']}")
    require(directory.is_dir(), f"Missing attempt: {job['id']}")
    artifacts = {str(p.resolve()): old.md5(p) for p in directory.iterdir() if p.is_file()}
    if cached["status"] == "ok":
        require(cached.get("artifacts") and all(artifacts.get(str(Path(p).resolve())) == digest
                for p, digest in cached["artifacts"].items()), f"Successful artifacts changed: {job['id']}")
    # Only this old failure is known to have reached parsing after Vina exit=0.
    if cached["status"] == "failed" and cached["error"] != "inconsistent_dock_score":
        return dict(cached), {"id": job["id"], "action": "retained_other_failure",
                              "old_error": cached["error"]}, artifacts
    records = [(p, old.read_json(p)) for p in sorted(directory.glob("command_*.json"))]
    expected = expected_command(job, out, directory, protocol)
    dock_commands = [(p, record) for p, record in records
                     if record.get("argv", [None])[0] == protocol["vina_exe"]]
    require(len(dock_commands) == 1, f"Missing/extra Vina command: {job['id']}")
    command_path, command = dock_commands[0]
    require(command == {"argv": expected, "timeout": protocol["dock_timeout"]},
            f"Docking protocol changed: {job['id']}")
    expected_conversion = [protocol["obabel_exe"], str(old.safe_path(root, job["sdf"])),
                           "-O", str(directory / "ligand.pdbqt"), "-h"]
    require(sum(record == {"argv": expected_conversion, "timeout": protocol["conversion_timeout"]}
                for _, record in records) == 1, f"Ligand conversion changed: {job['id']}")
    receptor = out / "receptors" / f"{job['pocket']}.pdbqt"
    require(old.read_json(receptor.with_suffix(".json")) ==
            {"input_md5": old.md5(old.safe_path(root, job["pocket_path"])), "pdbqt_md5": old.md5(receptor)},
            f"Receptor changed: {job['id']}")
    artifacts[str(receptor)] = old.md5(receptor)
    artifacts[str(receptor.with_suffix(".json"))] = old.md5(receptor.with_suffix(".json"))
    require((directory / "ligand.pdbqt").is_file(), f"Missing ligand PDBQT: {job['id']}")
    diagnostic = parse_scores(command_path.with_suffix(".log").read_text(encoding="utf-8"),
                              (directory / "docked.pdbqt").read_text(encoding="utf-8"))
    row = dict(cached)
    if cached["status"] == "ok":
        require(diagnostic["rounding_compatible"] and cached["score"] == diagnostic["score"],
                f"Successful score changed: {job['id']}")
        action = "retained_success"
    elif diagnostic["rounding_compatible"]:
        row.update(status="ok", score=diagnostic["score"], error="", artifacts=artifacts)
        action = "recovered_rounding"
    else:
        require(cached["score"] is None, "Failed score must remain missing")
        action = "retained_inconsistent_score"
    row["original_status"], row["original_error"] = cached["status"], cached["error"]
    return row, {"id": job["id"], "action": action, "old_error": cached["error"], **diagnostic}, artifacts


def recover(args):
    old = load_original(args.original_script)
    root = Path(args.dataset_dir).resolve()
    out = root / "vina_dock"
    dest = Path(args.outdir).resolve()
    require(root in dest.parents and dest != out and out not in dest.parents and not dest.exists(),
            "Use a new output directory inside dataset, outside original vina_dock")
    require(not (out / ".run.lock").exists(), "Original evaluator still running or lock unresolved")
    data = old.validate_dataset(root)
    run_path = out / "run_manifest.json"
    run = old.read_json(run_path)
    require(run["version"] == old.VERSION and run["script_md5"] == ORIGINAL_MD5 and
            run["dataset_manifest_md5"] == old.md5(root / "dataset_manifest.json") and
            run["dataset_dir"] == str(root), "Original run/input identity mismatch")
    require(run["status"] in ("complete", "complete_with_failures") and run["n_pending"] == 0,
            "Original docking loop is incomplete")
    require(data["n_tasks"] == args.expect_tasks > 0 and run["n_failed"] == args.expect_failed >= 0,
            "Task/failure count differs from requested recovery plan")
    protocol = run["protocol"]
    require(protocol["mode"] == "vina_dock" and protocol["num_modes"] == 1 and
            protocol["reference_evaluate_md5"] == old.REFERENCE_MD5, "Unknown docking protocol")
    rows, diagnostics, frozen, old_failed = [], [], {}, 0
    frozen[str(run_path)] = old.md5(run_path)
    frozen[str(root / "dataset_manifest.json")] = old.md5(root / "dataset_manifest.json")
    for job in data["jobs"]:
        cache = out / "work" / job["pocket"] / f"{job['role']}_{job['mol_index']:03d}" / "result.json"
        frozen[str(cache)] = old.md5(cache)
        cached = old.read_json(cache)
        old_failed += cached["status"] == "failed"
        row, diagnostic, artifacts = audit_task(old, job, root, out, protocol, cached)
        rows.append(row); diagnostics.append(diagnostic); frozen.update(artifacts)
    require(old_failed == run["n_failed"], "Cached failure count differs from run manifest")
    old.validate_dataset(root)
    require(all(old.md5(p) == digest for p, digest in frozen.items()), "Artifacts changed during analysis")
    # mkdir is exclusive: a second analyst cannot overwrite this report.
    dest.mkdir()
    failed = sum(r["status"] == "failed" for r in rows)
    recovered = sum(d["action"] == "recovered_rounding" for d in diagnostics)
    state = "complete_with_failures" if failed else "complete"
    metadata = {"analysis_version": VERSION, "analysis_script_md5": old.md5(Path(__file__)),
                "source_run_manifest_md5": frozen[str(run_path)], "original_n_failed": old_failed,
                "n_recovered_rounding": recovered, "n_failed": failed, "n_pending": 0,
                "status": state, "protocol": protocol, "rounding_reference": SOURCE,
                "score_source": "console mode-1 affinity, unchanged from original main-table evaluator",
                "n_tool_invocations": 0, "original_artifacts": frozen,
                "provenance_note": "Old successes checked against original artifact hashes; old failed "
                    "attempts had no original artifact hashes, so their current bytes are hashed here."}
    old.write_json(dest / "run_manifest.json", {**metadata, "status": "writing_reports"})
    old.report(dest, data, rows, state)
    summary = old.read_json(dest / "summary.json")
    old.write_json(dest / "summary.json", {**summary, "analysis_version": VERSION,
                   "n_recovered_rounding": recovered, "original_n_failed": old_failed, "n_tool_invocations": 0})
    old.write_csv(dest / "score_diagnostics.csv", diagnostics)
    old.write_json(dest / "run_manifest.json", metadata)
    print(f"Tasks={len(rows)}; original failed={old_failed}; recovered rounding={recovered}; remaining failed={failed}")
    print(f"Tool invocations=0; reports: {dest}")
    return 2 if failed else 0


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--dataset_dir", required=True)
    parser.add_argument("--outdir", required=True)
    parser.add_argument("--expect_tasks", type=int, required=True)
    parser.add_argument("--expect_failed", type=int, required=True)
    parser.add_argument("--original_script", default=str(Path(__file__).with_name(ORIGINAL_NAME)))
    args = parser.parse_args()
    try:
        return recover(args)
    except (RuntimeError, OSError, ValueError, KeyError) as exc:
        print(f"[fatal] {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
