#!/usr/bin/env python
# -*- coding: utf-8 -*-


import os
import sys
import argparse
import subprocess
import re
import csv
import glob
import shutil
import numpy as np


SCHRODINGER = os.environ.get("SCHRODINGER", "/home/ZhaoSH/schrodinger2018-1")
VINA_BIN    = os.path.expanduser("~/vina/vina_1.2.7_linux_x86_64")
POCKETS_DIR   = os.path.expanduser(os.environ.get("POCKETS_DIR", "~/benchmark/pockets"))
RECEPTORS_DIR = os.path.expanduser(os.environ.get("RECEPTORS_DIR", "~/benchmark/receptors"))
CPU_LIMIT     = 10


TIMEOUT = {
    "prepwizard": 600,
    "ligprep":    1800,
    "bmin":       1800,
    "glide":      1800,
    "structalign": 120,
    "default":    600,
}


def run_cmd(cmd, cwd=None, timeout=None):

    if timeout is None:

        cmd_str = cmd if isinstance(cmd, str) else " ".join(str(c) for c in cmd)
        for key, t in TIMEOUT.items():
            if key in cmd_str:
                timeout = t
                break
        else:
            timeout = TIMEOUT["default"]

    try:
        if isinstance(cmd, list):
            result = subprocess.run(
                cmd, shell=False, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=timeout
            )
        else:
            result = subprocess.run(
                cmd, shell=True, cwd=cwd,
                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                timeout=timeout
            )
        return (result.returncode,
                result.stdout.decode(errors="replace"),
                result.stderr.decode(errors="replace"))
    except subprocess.TimeoutExpired:
        return (-1, "", f"TIMEOUT after {timeout}s")


def check_tools():
    errors = []
    if not os.path.isdir(SCHRODINGER):
        errors.append(f"SCHRODINGER 目录不存在: {SCHRODINGER}")
    for prog in ["ligprep", "bmin", "prime", "utilities/structconvert"]:
        p = os.path.join(SCHRODINGER, prog)
        if not os.path.isfile(p):
            errors.append(f"找不到程序: {p}")
    vina = os.path.expanduser(VINA_BIN)
    if not os.path.isfile(vina):
        errors.append(f"找不到 Vina: {vina}")
    if not os.path.isdir(POCKETS_DIR):
        errors.append(f"口袋目录不存在: {POCKETS_DIR}")
    if errors:
        for e in errors:
            print(f"[ERROR] {e}")
        sys.exit(1)
    print("[OK] 工具检查通过\n")


def find_pocket_pdb(pocket_name):

    expected = os.path.join(POCKETS_DIR, f"{pocket_name}_pocket.pdb")
    if os.path.isfile(expected):
        return expected

    matches = glob.glob(os.path.join(POCKETS_DIR, f"{pocket_name}*_pocket.pdb"))
    return matches[0] if matches else None


def find_receptor_pdb(pocket_name):

    expected = os.path.join(RECEPTORS_DIR, f"{pocket_name}_rec.pdb")
    if os.path.isfile(expected):
        return expected
    return None


def find_or_merge_sdf(pocket_dir, pocket_name):


    p = os.path.join(pocket_dir, "generated_mols.sdf")
    if os.path.isfile(p):
        return p


    p = os.path.join(pocket_dir, f"{pocket_name}_mols.sdf")
    if os.path.isfile(p):
        return p


    merged = os.path.join(pocket_dir, "generated_mols.sdf")
    for pattern in ["mol_*.sdf", "ligand_*.sdf", "sdf_ligands/*.sdf"]:
        files = sorted(glob.glob(os.path.join(pocket_dir, pattern)))
        if files:
            with open(merged, "w") as fout:
                for i, fpath in enumerate(files):
                    with open(fpath) as fin:
                        lines = fin.readlines()


                    if len(lines) >= 2:
                        second = lines[1].strip()
                        is_counts_line = (
                            "V2000" in second or "V3000" in second or
                            (len(second) > 0 and all(c.isdigit() or c == ' ' for c in second[:6]))
                        )
                        if is_counts_line:

                            mol_name = os.path.splitext(os.path.basename(fpath))[0]
                            lines = [f"{mol_name}\n", "     RDKit          3D\n", "\n"] + lines
                    fout.writelines(lines)

                    if lines and not lines[-1].strip() == "$$$$":
                        fout.write("$$$$\n")
            return merged

    return None


def get_pocket_subdirs(model_dir):

    subdirs = []
    for name in sorted(os.listdir(model_dir)):
        full = os.path.join(model_dir, name)
        if os.path.isdir(full):
            sdf = find_or_merge_sdf(full, name)
            if sdf is not None:
                subdirs.append((name, full, sdf))
    return subdirs


def run_ligprep(sdf_file, out_mae, workdir):
    cmd = [
        f"{SCHRODINGER}/ligprep",
        "-isd", sdf_file,
        "-omae", out_mae,
        "-bff", "14",
        "-i", "1",
        "-s", "1",
        "-WAIT", "-LOCAL"
    ]
    rc, stdout, stderr = run_cmd(cmd, cwd=workdir)
    ok = (rc == 0 and os.path.isfile(out_mae))
    return ok, stderr[:300]


def write_bmin_com(mae_file, out_mae, com_path):
    content = (
        f"{mae_file}\n"
        f"{out_mae}\n"
        " MMOD       0      1      0      0     0.0000     0.0000     0.0000     0.0000\n"
        " FFLD      14      1      0      0     1.0000     0.0000     0.0000     0.0000\n"
        " BGIN       0      0      0      0     0.0000     0.0000     0.0000     0.0000\n"
        " READ       0      0      0      0     0.0000     0.0000     0.0000     0.0000\n"
        " ELST      -1      0      0      0     0.0000     0.0000     0.0000     0.0000\n"
        " WRIT       0      0      0      0     0.0000     0.0000     0.0000     0.0000\n"
        " END        0      0      0      0     0.0000     0.0000     0.0000     0.0000\n"
    )
    with open(com_path, "w") as f:
        f.write(content)


def parse_bmin_log(log_path):

    pot_list, tor_list = [], []
    cur_pot, cur_tor   = None, None

    if not os.path.isfile(log_path):
        return [], []

    with open(log_path) as f:
        for line in f:

            if re.match(r"\s*Read\s+\d+\s+atoms", line):
                if cur_pot is not None:
                    pot_list.append(cur_pot)
                    tor_list.append(cur_tor)
                    cur_pot, cur_tor = None, None


            m_pot = re.match(r"\s+Total Energy\s*=\s*([-+]?\d+\.\d+)", line)
            if m_pot:
                cur_pot = float(m_pot.group(1))


            m_tor = re.match(r"\s+Torsion\s*=\s*([-+]?\d+\.\d+)", line)
            if m_tor:
                cur_tor = float(m_tor.group(1))


    if cur_pot is not None:
        pot_list.append(cur_pot)
        tor_list.append(cur_tor)

    return pot_list, tor_list


def run_macromodel_batch(mae_file, workdir, job_name):
    com_path = os.path.join(workdir, f"{job_name}.com")
    out_mae  = os.path.join(workdir, f"{job_name}-out.mae")
    log_path = os.path.join(workdir, f"{job_name}.log")
    write_bmin_com(mae_file, out_mae, com_path)
    run_cmd([f"{SCHRODINGER}/bmin", "-WAIT", "-LOCAL",
             "-HOST", f"localhost:{CPU_LIMIT}", job_name], cwd=workdir)
    return parse_bmin_log(log_path)


def write_mmgbsa_inp(receptor_mae, ligand_mae, inp_path):

    content = (
        f"STRUCT_FILE  {ligand_mae}\n"
        f"RECEPTOR_FILE  {receptor_mae}\n"
        "PRIME_TYPE  REAL_MIN\n"
        "OPLS_VERSION  OPLS_2005\n"
    )
    with open(inp_path, "w") as f:
        f.write(content)


def parse_mmgbsa_output(workdir, job_name):

    dg_list = []


    csv_path = os.path.join(workdir, f"{job_name}-out.csv")
    if os.path.isfile(csv_path):
        with open(csv_path) as f:
            reader = csv.DictReader(f)
            for row in reader:
                for key in row:
                    if "dG_Bind" in key or "MMGBSA" in key:
                        try:
                            dg_list.append(float(row[key]))
                        except ValueError:
                            pass
        if dg_list:
            return dg_list


    for ext in ["-out.maegz", "-out.mae"]:
        mae_path = os.path.join(workdir, f"{job_name}{ext}")
        if os.path.isfile(mae_path):
            with open(mae_path, errors="replace") as f:
                content = f.read()
            for m in re.finditer(
                r"r_psp_MMGBSA_dG_Bind\s*\n\s*([-+]?\d+\.\d+)", content
            ):
                dg_list.append(float(m.group(1)))
            if dg_list:
                return dg_list

    return dg_list


def run_mmgbsa_batch(receptor_mae, ligand_mae, workdir, job_name):

    local_rec = os.path.join(workdir, "receptor.mae")
    local_lig = os.path.join(workdir, "ligands.maegz")
    pv_file   = os.path.join(workdir, f"{job_name}_pv.mae")


    if not os.path.isfile(local_rec):
        shutil.copy2(receptor_mae, local_rec)
    if not os.path.isfile(local_lig):
        shutil.copy2(ligand_mae, local_lig)


    rc, stdout, stderr = run_cmd(
        [f"{SCHRODINGER}/utilities/structcat",
         "-imae", local_rec,
         "-imae", local_lig,
         "-omae", pv_file],
        cwd=workdir
    )
    if rc != 0 or not os.path.isfile(pv_file):
        print(f"  [WARN] structcat 合并失败: {stderr[:200]}")
        return []


    rc, stdout, stderr = run_cmd(
        [f"{SCHRODINGER}/prime_mmgbsa",
         "-j", job_name,
         "-csv_output", "yes",
         "-WAIT", "-LOCAL",
         pv_file],
        cwd=workdir
    )
    if rc != 0:
        print(f"  [WARN] prime_mmgbsa 返回码 {rc}: {stderr[:200]}")
    return parse_mmgbsa_output(workdir, job_name)


def align_full_protein_to_pocket(full_pdb, pocket_pdb, workdir, out_name):

    out_path = os.path.join(workdir, out_name)
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 10000:
        return out_path


    full_clean = os.path.join(workdir, "full_clean.pdb")
    if not os.path.isfile(full_clean):
        with open(full_pdb) as fin:
            lines = [l for l in fin if l.startswith("ATOM")]
        if not lines:
            return None
        with open(full_clean, "w") as fout:
            fout.writelines(lines)


    pocket_local = os.path.join(workdir, "pocket_ref.pdb")
    if not os.path.isfile(pocket_local):
        shutil.copy2(pocket_pdb, pocket_local)


    rc, _, stderr = run_cmd(
        [f"{SCHRODINGER}/utilities/structalign",
         "pocket_ref.pdb", "full_clean.pdb"],
        cwd=workdir
    )
    rotated = os.path.join(workdir, "rot-full_clean.pdb")
    if rc != 0 or not os.path.isfile(rotated):
        print(f"  [WARN] structalign 失败: {stderr[:200]}")
        return None

    shutil.move(rotated, out_path)
    return out_path


def clean_pdb(pdb_file, out_path):

    with open(pdb_file) as f:
        lines = [l for l in f if l.startswith("ATOM")]
    with open(out_path, "w") as f:
        f.writelines(lines)
    return out_path if lines else None


def prep_protein(pdb_file, workdir, out_name=None):
    basename = os.path.splitext(os.path.basename(pdb_file))[0]
    out_filename = out_name if out_name else f"{basename}_prep.mae"
    out_mae      = os.path.join(workdir, out_filename)

    if os.path.isfile(out_mae) and os.path.getsize(out_mae) > 100000:
        return out_mae


    if os.path.isfile(out_mae):
        os.remove(out_mae)


    in_filename = os.path.basename(pdb_file)
    in_path     = os.path.join(workdir, in_filename)
    if not os.path.isfile(in_path):
        shutil.copy2(pdb_file, in_path)

    cmd = [
        f"{SCHRODINGER}/utilities/prepwizard",
        in_filename, out_filename,
        "-WAIT", "-LOCAL"
    ]
    rc, stdout, stderr = run_cmd(cmd, cwd=workdir)
    if rc == 0 and os.path.isfile(out_mae):
        return out_mae

    print(f"  [WARN] prepwizard 失败 (rc={rc}): {stderr[:200]}")
    return None


def write_gridgen_inp(receptor_mae, cx, cy, cz, inp_path, job_name, workdir,
                      inner_box=10, outer_box=25):

    out_grid = os.path.join(workdir, job_name)
    content = (
        f"GRIDFILE  {out_grid}.zip\n"
        f"RECEP_FILE  {receptor_mae}\n"
        f"GRID_CENTER  {cx:.3f}, {cy:.3f}, {cz:.3f}\n"
        f"INNERBOX  {inner_box}, {inner_box}, {inner_box}\n"
        f"OUTERBOX  {outer_box}, {outer_box}, {outer_box}\n"
        "FORCEFIELD  OPLS_2005\n"
    )
    with open(inp_path, "w") as f:
        f.write(content)
    return f"{out_grid}.zip"


def write_glide_dock_inp(grid_zip, ligand_mae, inp_path, job_name, workdir):

    out_mae = os.path.join(workdir, f"{job_name}_pv.maegz")
    content = (
        f"GRIDFILE  {grid_zip}\n"
        f"LIGANDFILE  {ligand_mae}\n"
        "DOCKING_METHOD  confgen\n"
        "PRECISION  SP\n"
        "POSES_PER_LIG  1\n"
        "POSTDOCK_NPOSE  1\n"
        "FORCEFIELD  OPLS_2005\n"
    )
    with open(inp_path, "w") as f:
        f.write(content)
    return out_mae


def parse_glide_scores(workdir, job_name):


    candidates = [
        f"{job_name}_dock_pv.maegz",
        f"{job_name}_dock_pv.mae",
        f"{job_name}_pv.maegz",
        f"{job_name}_pv.mae",
    ]
    pv_file = None
    for name in candidates:
        path = os.path.join(workdir, name)
        if os.path.isfile(path):
            pv_file = path
            break
    if pv_file is None:
        return []


    helper = os.path.join(workdir, "read_glide_scores.py")
    out_txt = os.path.join(workdir, f"{job_name}_scores.txt")
    with open(helper, "w") as f:
        f.write(
            "from schrodinger.structure import StructureReader\n"
            "scores = []\n"
            "for st in StructureReader('%s'):\n"
            "    s = st.property.get('r_i_docking_score')\n"
            "    if s is not None:\n"
            "        scores.append(str(s))\n"
            "open('%s','w').write('\\n'.join(scores))\n" % (pv_file, out_txt)
        )

    run_cmd([f"{SCHRODINGER}/run", "python", helper], cwd=workdir)

    scores = []
    if os.path.isfile(out_txt):
        with open(out_txt) as f:
            for line in f:
                line = line.strip()
                if line:
                    try:
                        scores.append(float(line))
                    except ValueError:
                        pass
    return scores


def parse_glide_csv(workdir, job_name):
    return parse_glide_scores(workdir, job_name)


def run_glide_batch(receptor_mae, ligand_mae, cx, cy, cz, workdir, job_name):


    grid_inp  = os.path.join(workdir, f"{job_name}_gridgen.inp")
    grid_zip  = os.path.join(workdir, f"{job_name}_grid.zip")

    if not os.path.isfile(grid_zip):
        write_gridgen_inp(receptor_mae, cx, cy, cz,
                          grid_inp, f"{job_name}_grid", workdir)
        rc, stdout, stderr = run_cmd(
            [f"{SCHRODINGER}/glide", grid_inp, "-WAIT", "-LOCAL",
             "-HOST", f"localhost:{CPU_LIMIT}"],
            cwd=workdir
        )
        if rc != 0 or not os.path.isfile(grid_zip):
            print(f"  [WARN] Glide gridgen 失败 (rc={rc}): {stderr[:200]}")
            return []


    dock_inp = os.path.join(workdir, f"{job_name}_dock.inp")
    write_glide_dock_inp(grid_zip, ligand_mae, dock_inp, job_name, workdir)

    rc, stdout, stderr = run_cmd(
        [f"{SCHRODINGER}/glide", dock_inp, "-WAIT", "-LOCAL",
         "-HOST", f"localhost:{CPU_LIMIT}"],
        cwd=workdir
    )
    if rc != 0:
        print(f"  [WARN] Glide docking 失败 (rc={rc}): {stderr[:200]}")

    return parse_glide_csv(workdir, job_name)


def get_box_center(pdb_file):
    coords = []
    with open(pdb_file) as f:
        for line in f:
            if line.startswith(("ATOM", "HETATM")):
                try:
                    coords.append((float(line[30:38]),
                                   float(line[38:46]),
                                   float(line[46:54])))
                except ValueError:
                    continue
    if not coords:
        return 0.0, 0.0, 0.0
    arr = np.array(coords)
    return float(arr[:, 0].mean()), float(arr[:, 1].mean()), float(arr[:, 2].mean())


def convert_to_pdbqt(src, dst, is_receptor=False):

    rc, _, _ = run_cmd("which obabel")
    if rc == 0:
        if is_receptor:

            run_cmd(["obabel", src, "-O", dst, "-xr"])
        else:
            run_cmd(["obabel", src, "-O", dst, "-h"])
    else:
        run_cmd([f"{SCHRODINGER}/utilities/structconvert", src, dst])
    return os.path.isfile(dst)


def run_vina_batch(protein_pdbqt, pocket_dir, cx, cy, cz,
                   workdir, box_size=20.0):

    vina_bin  = os.path.expanduser(VINA_BIN)
    scores    = []
    sdf_files = sorted(glob.glob(os.path.join(pocket_dir, "mol_*.sdf")))
    if not sdf_files:
        sdf_files = sorted(glob.glob(os.path.join(pocket_dir, "ligand_*.sdf")))
    if not sdf_files:
        sdf_files = sorted(glob.glob(os.path.join(pocket_dir, "sdf_ligands", "*.sdf")))
    if not sdf_files:
      p = os.path.join(pocket_dir, "relaxed_mols.sdf")
      if os.path.isfile(p):
          sdf_files = [p]

    for sdf in sdf_files:
        mol_name  = os.path.splitext(os.path.basename(sdf))[0]
        pdbqt     = os.path.join(workdir, f"{mol_name}.pdbqt")
        out_pdbqt = os.path.join(workdir, f"{mol_name}_out.pdbqt")
        log_path  = os.path.join(workdir, f"{mol_name}_vina.log")

        if not convert_to_pdbqt(sdf, pdbqt):
            continue

        cmd = [
            vina_bin,
            "--receptor", protein_pdbqt, "--ligand", pdbqt,
            "--center_x", f"{cx:.3f}", "--center_y", f"{cy:.3f}", "--center_z", f"{cz:.3f}",
            "--size_x", str(box_size), "--size_y", str(box_size), "--size_z", str(box_size),
            "--out", out_pdbqt,
            "--num_modes", "1", "--exhaustiveness", "8",
            "--cpu", str(CPU_LIMIT)
        ]
        _, stdout, stderr = run_cmd(cmd, cwd=workdir)
        combined = stdout + stderr

        score = None
        for line in combined.splitlines():
            m = re.match(r"\s+1\s+([-+]?\d+\.\d+)", line)
            if m:
                score = float(m.group(1))
                break
        if score is not None:
            scores.append(score)

    return scores


def compute_stats(values):

    valid = [v for v in values if v is not None]
    if not valid:
        return None, None, None, 0
    arr = np.array(valid, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    return float(arr.mean()), std, float(np.median(arr)), len(valid)


def compute_strain_for_sdf(sdf_file, max_iters=200):

    try:
        sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
        from strain_energy_eval import strain_energy
        from rdkit import Chem
        from rdkit import RDLogger
        RDLogger.DisableLog("rdApp.*")
    except Exception as e:
        print(f"  [WARN] SE 依赖缺失, 跳过 (需同目录 strain_energy_eval.py + rdkit): {e}")
        return []
    out = []
    try:
        supp = Chem.SDMolSupplier(sdf_file, removeHs=False, sanitize=True)
    except Exception:
        return []
    for m in supp:
        if m is None:
            continue
        se = strain_energy(m, max_iters=max_iters)
        if se is not None:
            out.append(se)
    return out


def main():
    parser = argparse.ArgumentParser(description='Molecular energy evaluation.')
    parser.add_argument("--model_dir",   required=True,
                        help='Model output directory containing pocket subdirectories.')
    parser.add_argument("--outdir",      default=None,
                        help='Energy-score output directory; default: model_dir/energy_eval.')
    parser.add_argument("--box_size",    type=float, default=20.0,
                        help='Vina search-box side length in angstroms.')
    parser.add_argument("--skip_glide", action="store_true",
                        help='Skip Glide SP docking.')
    parser.add_argument("--skip_vina",   action="store_true",
                        help='Skip Vina evaluation.')
    parser.add_argument("--enable_macromodel", action="store_true",
                        help='Enable MacroModel potential and torsional energy calculations.')
    parser.add_argument("--skip_strain", action="store_true",
                        help='Skip conformational strain-energy calculation.')
    args = parser.parse_args()

    model_dir = os.path.expanduser(args.model_dir)
    if not os.path.isdir(model_dir):
        print(f"[ERROR] model_dir 不存在: {model_dir}")
        sys.exit(1)

    outdir = args.outdir or os.path.join(model_dir, "energy_eval")
    os.makedirs(outdir, exist_ok=True)
    workdir_root = os.path.join(outdir, "work")
    os.makedirs(workdir_root, exist_ok=True)

    check_tools()

    pocket_subdirs = get_pocket_subdirs(model_dir)
    print(f"[INFO] 找到 {len(pocket_subdirs)} 个口袋子文件夹\n")


    all_pot  = []
    all_tor  = []
    all_dg   = []
    all_vina = []
    all_se   = []

    for i, (pocket_name, pocket_dir, sdf_file) in enumerate(pocket_subdirs):
        print(f"[{i+1:02d}/{len(pocket_subdirs)}] {pocket_name}")

        pocket_pdb = find_pocket_pdb(pocket_name)
        if pocket_pdb is None:
            print(f"  [SKIP] 找不到对应口袋 PDB\n")
            continue

        workdir = os.path.join(workdir_root, pocket_name)
        os.makedirs(workdir, exist_ok=True)


        done_flag = os.path.join(workdir, "DONE")
        if os.path.isfile(done_flag):
            print(f"  [SKIP] 已完成，跳过")

            results_file = os.path.join(workdir, "results.txt")
            if os.path.isfile(results_file):
                with open(results_file) as f:
                    for line in f:
                        line = line.strip()
                        if line.startswith("pot:"):
                            all_pot.extend([float(x) for x in line[4:].split(",") if x])
                        elif line.startswith("tor:"):
                            all_tor.extend([float(x) for x in line[4:].split(",") if x])
                        elif line.startswith("dg:"):
                            all_dg.extend([float(x) for x in line[3:].split(",") if x])
                        elif line.startswith("vina:"):
                            all_vina.extend([float(x) for x in line[5:].split(",") if x])
                        elif line.startswith("se:"):
                            all_se.extend([float(x) for x in line[3:].split(",") if x])
            print()
            continue


        se_list = []
        if not args.skip_strain:
            print(f"  → Strain Energy (SE)...", end=" ", flush=True)
            se_list = compute_strain_for_sdf(sdf_file)
            all_se.extend(se_list)
            print(f"{len(se_list)} 条")


        receptor_mae = prep_protein(pocket_pdb, workdir)
        if receptor_mae is None:
            print(f"  [SKIP] 蛋白质准备失败\n")
            continue


        print(f"  → LigPrep...", end=" ", flush=True)
        ligand_mae = os.path.join(workdir, f"{pocket_name}_lig_prep.maegz")
        ok, err = run_ligprep(sdf_file, ligand_mae, workdir)
        if not ok:
            print(f"失败: {err[:100]}")
            ligand_mae = None
        else:
            print("完成")


        if ligand_mae and args.enable_macromodel:
            print(f"  → MacroModel...", end=" ", flush=True)
            pot_list, tor_list = run_macromodel_batch(
                ligand_mae, workdir, f"{pocket_name}_mm"
            )
            all_pot.extend(pot_list)
            all_tor.extend([t for t in tor_list if t is not None])
            print(f"势能 {len(pot_list)} 条, 扭转能 {len(tor_list)} 条")


        if ligand_mae and not args.skip_glide:
            print(f"  → Glide SP...", end=" ", flush=True)
            cx, cy, cz = get_box_center(pocket_pdb)


            full_pdb = find_receptor_pdb(pocket_name)
            if full_pdb is None:
                print(f"找不到完整蛋白，跳过")
            else:

                aligned_pdb = align_full_protein_to_pocket(
                    full_pdb, pocket_pdb, workdir, "full_aligned.pdb"
                )
                if aligned_pdb is None:
                    print(f"对齐失败，跳过")
                else:

                    rec_mae = os.path.join(workdir, "receptor_glide.mae")
                    if not os.path.isfile(rec_mae) or os.path.getsize(rec_mae) < 100000:
                        prep_protein(aligned_pdb, workdir, out_name="receptor_glide.mae")

                    local_lig = os.path.join(workdir, "ligands.maegz")
                    if not os.path.isfile(local_lig):
                        shutil.copy2(ligand_mae, local_lig)

                    if os.path.isfile(rec_mae) and os.path.getsize(rec_mae) > 100000:
                        glide_scores = run_glide_batch(
                            rec_mae, local_lig, cx, cy, cz,
                            workdir, f"{pocket_name}_glide"
                        )
                        all_dg.extend(glide_scores)
                        print(f"{len(glide_scores)} 条")
                    else:
                        print(f"prepwizard 失败，跳过")


        if not args.skip_vina:
            print(f"  → Vina...", end=" ", flush=True)
            receptor_pdbqt = os.path.join(workdir, f"{pocket_name}_receptor.pdbqt")
            if not os.path.isfile(receptor_pdbqt):
                convert_to_pdbqt(pocket_pdb, receptor_pdbqt, is_receptor=True)
            cx, cy, cz = get_box_center(pocket_pdb)
            vina_scores = run_vina_batch(
                receptor_pdbqt, pocket_dir, cx, cy, cz,
                workdir, box_size=args.box_size
            )
            all_vina.extend(vina_scores)
            print(f"{len(vina_scores)} 条")


        results_file = os.path.join(workdir, "results.txt")
        with open(results_file, "w") as f:
            pocket_pot  = [v for v in pot_list if v is not None] if 'pot_list' in dir() else []
            pocket_tor  = [v for v in tor_list if v is not None] if 'tor_list' in dir() else []
            pocket_dg   = glide_scores if 'glide_scores' in dir() else []
            pocket_vina = vina_scores if 'vina_scores' in dir() else []
            pocket_se   = se_list if 'se_list' in dir() else []
            f.write("pot:"  + ",".join(str(v) for v in pocket_pot)  + "\n")
            f.write("tor:"  + ",".join(str(v) for v in pocket_tor)  + "\n")
            f.write("dg:"   + ",".join(str(v) for v in pocket_dg)   + "\n")
            f.write("vina:" + ",".join(str(v) for v in pocket_vina) + "\n")
            f.write("se:"   + ",".join(str(v) for v in pocket_se)   + "\n")
        open(os.path.join(workdir, "DONE"), "w").close()
        print()


    total_mols = len(pocket_subdirs) * 100
    model_name = os.path.basename(model_dir.rstrip("/"))

    print("\n" + "=" * 65)
    print(f"  模型:     {model_name}")
    print(f"  口袋数:   {len(pocket_subdirs)}")
    print(f"  理论分子: {total_mols}")
    print("=" * 65)


    metric_specs = []
    if not args.skip_strain:
        metric_specs.append(("构象应变能 Strain Energy SE (kcal/mol)", "strain_energy", all_se))
    if args.enable_macromodel:
        metric_specs.append(("势能 Potential Energy (kcal/mol)",   "potential_energy", all_pot))
        metric_specs.append(("扭转能 Torsional Energy (kcal/mol)", "torsional_energy", all_tor))
    if not args.skip_glide:
        metric_specs.append(("结合自由能 Glide SP Score (kcal/mol)", "glide_sp_score", all_dg))
    if not args.skip_vina:
        metric_specs.append(("Vina Score (kcal/mol)",               "vina_score",     all_vina))

    summary_rows = []
    for label, key, values in metric_specs:
        mean, std, median, n = compute_stats(values)
        print(f"\n  {label}")
        print(f"    有效数据: {n} / {total_mols}")
        if mean is not None:
            print(f'    Median: {median:.4f}')
            print(f"    均值 Mean:     {mean:.4f}")
            print(f"    标准差 Std:    {std:.4f}")
        else:
            print(f"    无有效数据")
        summary_rows.append({
            "model":   model_name,
            "metric":  key,
            "median":  f"{median:.4f}" if median is not None else "N/A",
            "mean":    f"{mean:.4f}"   if mean   is not None else "N/A",
            "std":     f"{std:.4f}"    if std    is not None else "N/A",
            "n_valid": n,
            "n_total": total_mols,
        })


    csv_path = os.path.join(outdir, "energy_summary.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(
            f, fieldnames=["model", "metric", "median", "mean", "std",
                           "n_valid", "n_total"]
        )
        writer.writeheader()
        writer.writerows(summary_rows)

    print(f"\n[OK] 统计结果已保存: {csv_path}")
    print("完成！\n")


if __name__ == "__main__":
    main()

