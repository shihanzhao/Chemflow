"""把 benchmark 生成 SDF 做约束式 MMFF 弛豫并写出, 供 .156 重跑 Vina/能量 (post-relax 口径)。

约束 = 重原子位置 restraint(maxDispl=--max_displ), 修局部应变但保 pose。
弛豫后**按原始布局每分子写一个 mol_NNN.sdf**(evaluate_molecules.py 的 Vina 步 glob 'mol_*.sdf'!)
+ 一个合并 generated_mols.sdf。弛豫失败的分子原样保留(不丢)。

两种输入都支持(2026-09-11 修)：
  --sdf_glob ".../<pocket>/generated_mols.sdf"   每口袋一个合并文件(原设计)
  --sdf_glob ".../<pocket>/mol_*.sdf"            每口袋一堆逐分子文件

🔴 2026-09-11 修的静默数据丢失(真出过事, 别改回去)
------------------------------------------------
旧版按**输入文件**循环, 每个文件都 `SDWriter(od/'generated_mols.sdf')` 重开(=截断)一次,
且 `k` 每个文件都从 0 重新计数。喂逐分子 glob 时, 一个口袋的 100 个输入文件
全部写进同一个 mol_000.sdf 并把 merged 截断 100 次 → **每个口袋只活下来最后 1 个分子**,
4289 分子的目录实际只剩 70 个。而日志里那句"成功弛豫 4289"数的是**处理过**多少,
不是**写出来**多少, 所以全程不报错, 下游拿它算出来的 SE(13.0/76.5)全是废数。
现在: 按 pocket 分组, 每个口袋只开一次 merged writer, k 跨该口袋的所有输入文件累加,
并在结尾硬断言 写出数 == 读入数, 对不上直接非零退出。
"""
import argparse
import glob
import os
import sys
from collections import defaultdict

import numpy as np
from rdkit import Chem, RDLogger
from rdkit.Chem import AllChem
RDLogger.DisableLog("rdApp.*")


def constrained_relax(mol, max_displ):
    """重原子约束 MMFF 极小化; 返回 (弛豫后 mol, ΔE)。失败返回 (原 mol, None)。"""
    try:
        molH = Chem.AddHs(mol, addCoords=True)
        props = AllChem.MMFFGetMoleculeProperties(molH)
        if props is None:
            return mol, None
        ff = AllChem.MMFFGetMoleculeForceField(molH, props)
        if ff is None:
            return mol, None
        e0 = ff.CalcEnergy()
        for a in molH.GetAtoms():
            if a.GetAtomicNum() > 1:
                ff.MMFFAddPositionConstraint(a.GetIdx(), max_displ, 1.0e3)
        ff.Minimize(maxIts=300)
        de = e0 - ff.CalcEnergy()
        out = Chem.RemoveHs(molH)
        return out, de
    except Exception:
        return mol, None


def short_bond_frac(mol):
    try:
        conf = mol.GetConformer()
        idx = [a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1]
        if len(idx) < 2:
            return None
        p = np.array([list(conf.GetAtomPosition(i)) for i in idx])
        d = np.linalg.norm(p[:, None] - p[None, :], axis=-1)
        np.fill_diagonal(d, np.inf)
        return float((d.min(1) < 1.15).mean())
    except Exception:
        return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sdf_glob", required=True)
    ap.add_argument("--out_root", required=True)
    ap.add_argument("--max_displ", type=float, default=0.4)
    args = ap.parse_args()

    files = sorted(glob.glob(args.sdf_glob))
    if not files:
        sys.exit(f"[fatal] --sdf_glob 没匹配到任何文件: {args.sdf_glob}")

    out_root = os.path.abspath(args.out_root)
    for f in files:
        if os.path.abspath(os.path.dirname(os.path.dirname(f))) == out_root:
            sys.exit("[fatal] --out_root 就是输入所在目录, 会覆盖源数据。换一个输出目录。")

    # 按 pocket 分组：一个口袋的所有输入文件必须写进同一份 merged / 同一串 mol_NNN
    by_pocket = defaultdict(list)
    for f in files:
        by_pocket[os.path.basename(os.path.dirname(f))].append(f)
    print(f"[relax] {len(files)} 个输入 SDF / {len(by_pocket)} 个口袋 → {out_root}")

    os.makedirs(out_root, exist_ok=True)
    s0, s1, des = [], [], []
    n_read = n_written = n_relaxed = 0

    for pocket, flist in sorted(by_pocket.items()):
        od = os.path.join(out_root, pocket)
        os.makedirs(od, exist_ok=True)
        merged = Chem.SDWriter(os.path.join(od, "generated_mols.sdf"))
        k = 0
        for f in sorted(flist):
            for mol in Chem.SDMolSupplier(f, sanitize=True):
                if mol is None or mol.GetNumConformers() == 0:
                    continue
                n_read += 1
                b = short_bond_frac(mol)
                rel, de = constrained_relax(mol, args.max_displ)
                a = short_bond_frac(rel)
                if de is not None:
                    des.append(de); n_relaxed += 1
                if b is not None: s0.append(b)
                if a is not None: s1.append(a)
                # 每分子单独写 mol_NNN.sdf (Vina 步 glob 'mol_*.sdf' 要这个!)
                w = Chem.SDWriter(os.path.join(od, f"mol_{k:03d}.sdf"))
                w.write(rel); w.close()
                merged.write(rel)
                k += 1
                n_written += 1
        merged.close()
        on_disk = len(glob.glob(os.path.join(od, "mol_*.sdf")))
        if on_disk != k:
            sys.exit(f"[fatal] {pocket}: 写了 {k} 个分子但磁盘上只有 {on_disk} 个 mol_*.sdf — "
                     f"文件名撞了。这正是 2026-09-11 修掉的那个静默丢数, 不要忽略。")

    m = lambda x: float(np.mean(x)) if x else float("nan")
    print(f"[relax] 读入分子 {n_read}, 写出分子 {n_written}, 其中成功弛豫 {n_relaxed}")
    print(f"  超短键<1.15Å 占比  {m(s0):.3f} → {m(s1):.3f}")
    print(f"  MMFF ΔE median     {np.median(des) if des else float('nan'):.1f} kcal/mol")
    print(f"  输出: {out_root}/<pocket>/mol_NNN.sdf + generated_mols.sdf")
    print(f"  scp 到 .156, 用 evaluate_molecules.py --model_dir 指这个 out_root 重跑")

    # 🔴 硬断言：读入与写出必须相等。旧版就是在这里静默丢了 98% 的分子。
    if n_written != n_read:
        sys.exit(f"[fatal] 读入 {n_read} 个分子但只写出 {n_written} 个 — 不要拿这个目录去算任何指标。")
    print(f"[ok] 读入 == 写出 == {n_read}")


if __name__ == "__main__":
    main()
