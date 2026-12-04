#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
evaluate_molecules.py

对分子生成模型的输出进行能量指标评价。
输入：模型结果文件夹（含93个子文件夹，每个子文件夹有 generated_mols.sdf）
输出：4项指标（势能、扭转能、结合自由能MM-GBSA、Vina Score）的全局均值和方差

用法：
    python evaluate_molecules.py --model_dir /path/to/model_result_folder

示例：
    python evaluate_molecules.py \
        --model_dir ~/benchmark/results/run_20260420_111131\(targetdiff\) \
        --outdir    ~/benchmark/results/targetdiff_energy_eval

可选参数：
    --box_size    Vina 搜索盒子大小（Å，默认 20）
    --skip_mmgbsa 跳过 MM-GBSA 计算（耗时较长）
    --skip_vina   跳过 Vina 计算

依赖：
    - Schrodinger 2018-1（需设置 SCHRODINGER 环境变量）
    - AutoDock Vina 1.2.7
    - numpy（pip install numpy）
    - obabel（可选，用于格式转换；若无则用 Schrodinger structconvert）
"""

import os
import sys
import argparse
import subprocess
import re
import csv
import glob
import shutil
import numpy as np

# ============================================================
# >>>  路径配置（根据实际情况修改）  <<<
# ============================================================
SCHRODINGER = os.environ.get("SCHRODINGER", "/home/ZhaoSH/schrodinger2018-1")
VINA_BIN    = os.path.expanduser("~/vina/vina_1.2.7_linux_x86_64")
POCKETS_DIR   = os.path.expanduser(os.environ.get("POCKETS_DIR", "~/benchmark/pockets"))
RECEPTORS_DIR = os.path.expanduser(os.environ.get("RECEPTORS_DIR", "~/benchmark/receptors"))  # 完整蛋白 PDB（可被环境变量覆盖，PDBbind 参照用）
CPU_LIMIT     = 10   # 每个模型最多使用的 CPU 核数
# ============================================================


# ------------------------------------------------------------
# 工具函数
# ------------------------------------------------------------

# 各步骤超时设置（秒）
TIMEOUT = {
    "prepwizard": 600,   # 10分钟
    "ligprep":    1800,  # 30分钟
    "bmin":       1800,  # 30分钟
    "glide":      1800,  # 30分钟（gridgen+docking各30分钟）
    "structalign": 120,  # 2分钟
    "default":    600,   # 默认10分钟
}


def run_cmd(cmd, cwd=None, timeout=None):
    """
    cmd 可以是字符串或列表。
    timeout: 超时秒数，超时后强制终止进程
    """
    if timeout is None:
        # 根据命令自动推断超时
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
    """
    子文件夹名 -> 对应口袋 PDB 文件
    ABL2_HUMAN_274_551_0 -> ABL2_HUMAN_274_551_0_pocket.pdb
    """
    expected = os.path.join(POCKETS_DIR, f"{pocket_name}_pocket.pdb")
    if os.path.isfile(expected):
        return expected
    # 模糊匹配（应对命名略有差异的情况）
    matches = glob.glob(os.path.join(POCKETS_DIR, f"{pocket_name}*_pocket.pdb"))
    return matches[0] if matches else None


def find_receptor_pdb(pocket_name):
    """
    根据口袋名找到对应的完整蛋白 PDB 文件
    ABL2_HUMAN_274_551_0 -> ABL2_HUMAN_274_551_0_rec.pdb
    """
    expected = os.path.join(RECEPTORS_DIR, f"{pocket_name}_rec.pdb")
    if os.path.isfile(expected):
        return expected
    return None


def find_or_merge_sdf(pocket_dir, pocket_name):
    """
    在口袋目录中找到或合并配体 SDF 文件，返回 SDF 路径。
    支持以下格式：
      1. generated_mols.sdf（targetdiff、decompdiff、diffpharma、ecloudgen）
      2. {pocket_name}_mols.sdf（diffsbdd）
      3. mol_000.sdf ~ mol_NNN.sdf（pocket2mol）
      4. ligand_000.sdf ~ ligand_NNN.sdf（covagen）
    """
    # 格式1：generated_mols.sdf
    p = os.path.join(pocket_dir, "generated_mols.sdf")
    if os.path.isfile(p):
        return p

    # 格式2：{pocket_name}_mols.sdf
    p = os.path.join(pocket_dir, f"{pocket_name}_mols.sdf")
    if os.path.isfile(p):
        return p

    # 格式3/4/5：合并单独的 sdf 文件 (covagen=ligand_*; diffsbdd=sdf_ligands/ 子目录)
    merged = os.path.join(pocket_dir, "generated_mols.sdf")
    for pattern in ["mol_*.sdf", "ligand_*.sdf", "sdf_ligands/*.sdf"]:
        files = sorted(glob.glob(os.path.join(pocket_dir, pattern)))
        if files:
            with open(merged, "w") as fout:
                for i, fpath in enumerate(files):
                    with open(fpath) as fin:
                        lines = fin.readlines()
                    # 标准 SDF 需要3行头部：分子名、程序行、注释行
                    # 如果第二行看起来像原子计数行（包含 V2000/V3000 或全是数字空格）
                    # 说明缺少头部，需要补全
                    if len(lines) >= 2:
                        second = lines[1].strip()
                        is_counts_line = (
                            "V2000" in second or "V3000" in second or
                            (len(second) > 0 and all(c.isdigit() or c == ' ' for c in second[:6]))
                        )
                        if is_counts_line:
                            # 补全3行头部
                            mol_name = os.path.splitext(os.path.basename(fpath))[0]
                            lines = [f"{mol_name}\n", "     RDKit          3D\n", "\n"] + lines
                    fout.writelines(lines)
                    # 确保以 $$$$ 结尾
                    if lines and not lines[-1].strip() == "$$$$":
                        fout.write("$$$$\n")
            return merged

    return None


def get_pocket_subdirs(model_dir):
    """返回模型文件夹下所有有效的口袋子文件夹列表"""
    subdirs = []
    for name in sorted(os.listdir(model_dir)):
        full = os.path.join(model_dir, name)
        if os.path.isdir(full):
            sdf = find_or_merge_sdf(full, name)
            if sdf is not None:
                subdirs.append((name, full, sdf))
    return subdirs


# ------------------------------------------------------------
# Step 1: LigPrep — SDF -> MAE
# ------------------------------------------------------------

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


# ------------------------------------------------------------
# Step 2: MacroModel/bmin — 势能 + 扭转能
# ------------------------------------------------------------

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
    """
    从 MacroModel log 中提取每个分子的势能和扭转能
    返回 (list_pot, list_tor)
    log 格式示例:
        Total Energy =      68.4156 kJ/mol
        Torsion =      -64.8493 kJ/mol
        Read    40 atoms. Structure name ...   <- 新分子开始
    """
    pot_list, tor_list = [], []
    cur_pot, cur_tor   = None, None

    if not os.path.isfile(log_path):
        return [], []

    with open(log_path) as f:
        for line in f:
            # 遇到新分子 "Read N atoms" -> 保存上一个分子的结果
            if re.match(r"\s*Read\s+\d+\s+atoms", line):
                if cur_pot is not None:
                    pot_list.append(cur_pot)
                    tor_list.append(cur_tor)
                    cur_pot, cur_tor = None, None

            # 势能：匹配 "Total Energy =   68.4156 kJ/mol" 或 "T.E. for cross-checking"
            # 使用缩进版本（带前导空格）的 Total Energy，避免匹配标题行
            m_pot = re.match(r"\s+Total Energy\s*=\s*([-+]?\d+\.\d+)", line)
            if m_pot:
                cur_pot = float(m_pot.group(1))

            # 扭转能：匹配 "                        Torsion =      -64.8493 kJ/mol"
            m_tor = re.match(r"\s+Torsion\s*=\s*([-+]?\d+\.\d+)", line)
            if m_tor:
                cur_tor = float(m_tor.group(1))

    # 保存最后一个分子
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


# ------------------------------------------------------------
# Step 3: Prime MM-GBSA — 结合自由能
# ------------------------------------------------------------

def write_mmgbsa_inp(receptor_mae, ligand_mae, inp_path):
    # prime_mmgbsa 使用的输入格式
    content = (
        f"STRUCT_FILE  {ligand_mae}\n"
        f"RECEPTOR_FILE  {receptor_mae}\n"
        "PRIME_TYPE  REAL_MIN\n"
        "OPLS_VERSION  OPLS_2005\n"
    )
    with open(inp_path, "w") as f:
        f.write(content)


def parse_mmgbsa_output(workdir, job_name):
    """从 Prime 输出文件中提取所有分子的 dG_bind，返回 list of float"""
    dg_list = []

    # 优先读 CSV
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

    # 读 MAE/MAEGZ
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
    """
    prime_mmgbsa 需要一个 pose viewer 文件：受体作为第一个 entry，
    配体紧跟其后。用 structcat 合并受体和配体 MAE。
    """
    local_rec = os.path.join(workdir, "receptor.mae")
    local_lig = os.path.join(workdir, "ligands.maegz")
    pv_file   = os.path.join(workdir, f"{job_name}_pv.mae")

    # 复制到工作目录（避免路径特殊字符问题）
    if not os.path.isfile(local_rec):
        shutil.copy2(receptor_mae, local_rec)
    if not os.path.isfile(local_lig):
        shutil.copy2(ligand_mae, local_lig)

    # 合并受体 + 配体为 pose viewer 文件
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

    # 运行 prime_mmgbsa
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


# ------------------------------------------------------------
# Step 4: 蛋白质准备 PDB -> MAE
# ------------------------------------------------------------

def align_full_protein_to_pocket(full_pdb, pocket_pdb, workdir, out_name):
    """
    用 structalign 把完整蛋白对齐到口袋坐标系
    - 先清理 full_pdb（去除 HETATM）
    - 用 structalign 对齐
    - 输出对齐后的完整蛋白 PDB

    返回对齐后的完整蛋白 PDB 路径，失败返回 None
    """
    out_path = os.path.join(workdir, out_name)
    if os.path.isfile(out_path) and os.path.getsize(out_path) > 10000:
        return out_path

    # 清理完整蛋白（只保留 ATOM）
    full_clean = os.path.join(workdir, "full_clean.pdb")
    if not os.path.isfile(full_clean):
        with open(full_pdb) as fin:
            lines = [l for l in fin if l.startswith("ATOM")]
        if not lines:
            return None
        with open(full_clean, "w") as fout:
            fout.writelines(lines)

    # 复制口袋 PDB 到 workdir（避免路径问题）
    pocket_local = os.path.join(workdir, "pocket_ref.pdb")
    if not os.path.isfile(pocket_local):
        shutil.copy2(pocket_pdb, pocket_local)

    # 运行 structalign（口袋作为参考）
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
    """只保留 ATOM 行，去除 HETATM、水分子、金属离子等"""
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
        return out_mae   # 已准备好

    # 删除可能存在的小文件
    if os.path.isfile(out_mae):
        os.remove(out_mae)

    # prepwizard 要求输出文件用相对路径，所以在 workdir 下用文件名运行
    # 输入也复制到 workdir 避免路径问题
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


# ------------------------------------------------------------
# Step 4b: Glide SP Docking Score
# ------------------------------------------------------------

def write_gridgen_inp(receptor_mae, cx, cy, cz, inp_path, job_name, workdir,
                      inner_box=10, outer_box=25):
    """生成 Glide 格点生成输入文件"""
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
    """生成 Glide SP 对接输入文件"""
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
    """
    用 Schrodinger python2 从 MAE 文件中提取 docking score
    返回 list of float
    """
    # Glide 输出文件名跟随 inp 文件 basename，dock inp 是 {job_name}_dock.inp
    # 所以 pv 文件是 {job_name}_dock_pv.maegz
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

    # 写一个 python2 兼容的辅助脚本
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
    """
    生成 Glide 格点并对所有配体进行 SP 对接打分
    返回 list of docking_score (kcal/mol)
    """
    # Step 1: 生成格点（如果已存在则跳过）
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

    # Step 2: SP 对接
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


# ------------------------------------------------------------
# Step 5: AutoDock Vina
# ------------------------------------------------------------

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
    """
    转换为 PDBQT 格式。
    受体用 -xr 选项去掉 ROOT/ENDROOT 标签（否则 Vina 会报错）
    """
    rc, _, _ = run_cmd("which obabel")
    if rc == 0:
        if is_receptor:
            # 受体：去除扭转树标签，只保留坐标
            run_cmd(["obabel", src, "-O", dst, "-xr"])
        else:
            run_cmd(["obabel", src, "-O", dst, "-h"])
    else:
        run_cmd([f"{SCHRODINGER}/utilities/structconvert", src, dst])
    return os.path.isfile(dst)


def run_vina_batch(protein_pdbqt, pocket_dir, cx, cy, cz,
                   workdir, box_size=20.0):
    """对 pocket_dir 下所有 mol_*.sdf 逐一跑 Vina，返回 list of score"""
    vina_bin  = os.path.expanduser(VINA_BIN)
    scores    = []
    sdf_files = sorted(glob.glob(os.path.join(pocket_dir, "mol_*.sdf")))
    if not sdf_files:                                            # covagen: ligand_*.sdf
        sdf_files = sorted(glob.glob(os.path.join(pocket_dir, "ligand_*.sdf")))
    if not sdf_files:                                            # diffsbdd: sdf_ligands/ 子目录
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


# ------------------------------------------------------------
# 统计
# ------------------------------------------------------------

def compute_stats(values):
    """返回 (mean, std[ddof=1], median, n)。能量重尾,主报 median(§8 铁律);
       mean/std 仅参考。n<2 时 std=nan。"""
    valid = [v for v in values if v is not None]
    if not valid:
        return None, None, None, 0
    arr = np.array(valid, dtype=float)
    std = float(arr.std(ddof=1)) if len(arr) > 1 else float("nan")
    return float(arr.mean()), std, float(np.median(arr)), len(valid)


def compute_strain_for_sdf(sdf_file, max_iters=200):
    """对一个 SDF 里所有分子算 POSECHECK strain energy (SE)。返回 list[float]。

    任务3: SE = E_UFF(生成姿态) - E_UFF(无约束弛豫), 在**生成原始姿态**上算
    (读未经 LigPrep 的 SDF, 避免几何被改污染应变)。复用同目录 strain_energy_eval.py
    的 strain_energy (与 RL reward / reward_functions.py 同源算法)。惰性导入: 缺
    strain_energy_eval.py 或 rdkit 时优雅跳过 (返回空), 不影响 Glide/Vina。"""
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


# ------------------------------------------------------------
# 主流程
# ------------------------------------------------------------

def main():
    parser = argparse.ArgumentParser(description="分子生成模型能量指标评价")
    parser.add_argument("--model_dir",   required=True,
                        help="模型结果文件夹（含93个口袋子文件夹）")
    parser.add_argument("--outdir",      default=None,
                        help="输出目录（默认在 model_dir 下创建 energy_eval/）")
    parser.add_argument("--box_size",    type=float, default=20.0,
                        help="Vina 搜索盒子大小 Å（默认 20）")
    parser.add_argument("--skip_glide", action="store_true",
                        help="跳过 Glide SP 对接打分计算")
    parser.add_argument("--skip_vina",   action="store_true",
                        help="跳过 Vina 计算")
    parser.add_argument("--enable_macromodel", action="store_true",
                        help="开启 MacroModel 势能/扭转能计算（默认关闭，任务3 已由 SE 替代）")
    parser.add_argument("--skip_strain", action="store_true",
                        help="跳过 POSECHECK strain energy (SE) 计算（默认开启）")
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

    # 全局收集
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

        # 检查是否已完成（断点续跑）
        done_flag = os.path.join(workdir, "DONE")
        if os.path.isfile(done_flag):
            print(f"  [SKIP] 已完成，跳过")
            # 读取已保存的结果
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

        # POSECHECK strain energy (SE) — 默认开; 在生成原始姿态上算 (读 sdf_file,
        # 不经 LigPrep/Schrodinger), 因此 93/93 口袋都能出 (含 PrepWizard 失败的 8 个)。
        se_list = []
        if not args.skip_strain:
            print(f"  → Strain Energy (SE)...", end=" ", flush=True)
            se_list = compute_strain_for_sdf(sdf_file)
            all_se.extend(se_list)
            print(f"{len(se_list)} 条")

        # 蛋白质准备
        receptor_mae = prep_protein(pocket_pdb, workdir)
        if receptor_mae is None:
            print(f"  [SKIP] 蛋白质准备失败\n")
            continue

        # LigPrep
        print(f"  → LigPrep...", end=" ", flush=True)
        ligand_mae = os.path.join(workdir, f"{pocket_name}_lig_prep.maegz")
        ok, err = run_ligprep(sdf_file, ligand_mae, workdir)
        if not ok:
            print(f"失败: {err[:100]}")
            ligand_mae = None
        else:
            print("完成")

        # MacroModel 势能/扭转能 — 默认关 (任务3 已由 SE 替代; 且旧扭转口径存疑),
        # 需要旧口径时加 --enable_macromodel 开启。
        if ligand_mae and args.enable_macromodel:
            print(f"  → MacroModel...", end=" ", flush=True)
            pot_list, tor_list = run_macromodel_batch(
                ligand_mae, workdir, f"{pocket_name}_mm"
            )
            all_pot.extend(pot_list)
            all_tor.extend([t for t in tor_list if t is not None])
            print(f"势能 {len(pot_list)} 条, 扭转能 {len(tor_list)} 条")

        # Glide SP docking score（用对齐到口袋坐标系的完整蛋白）
        if ligand_mae and not args.skip_glide:
            print(f"  → Glide SP...", end=" ", flush=True)
            cx, cy, cz = get_box_center(pocket_pdb)

            # 找完整蛋白
            full_pdb = find_receptor_pdb(pocket_name)
            if full_pdb is None:
                print(f"找不到完整蛋白，跳过")
            else:
                # 把完整蛋白对齐到口袋坐标系
                aligned_pdb = align_full_protein_to_pocket(
                    full_pdb, pocket_pdb, workdir, "full_aligned.pdb"
                )
                if aligned_pdb is None:
                    print(f"对齐失败，跳过")
                else:
                    # 用对齐后的完整蛋白做 prepwizard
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

        # Vina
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

        # 保存本口袋结果并标记完成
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

    # ----------------------------------------------------------
    # 全局统计
    # ----------------------------------------------------------
    total_mols = len(pocket_subdirs) * 100
    model_name = os.path.basename(model_dir.rstrip("/"))

    print("\n" + "=" * 65)
    print(f"  模型:     {model_name}")
    print(f"  口袋数:   {len(pocket_subdirs)}")
    print(f"  理论分子: {total_mols}")
    print("=" * 65)

    # 能量面板新口径 = {SE, Glide, Vina}; pot/tor 仅在 --enable_macromodel 时出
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
            print(f"    中位数 Median: {median:.4f}   (主报, §8)")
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

    # 保存 CSV (median 主报 + mean/std 参考)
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
# eof
