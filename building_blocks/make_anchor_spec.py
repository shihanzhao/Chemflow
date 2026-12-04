#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""从一轮已有产出里造「锚定规格」（--anchor_spec 吃的 json）。

阶段 2a · 自锚重生成
--------------------
先让模型自由生成一轮 → 本脚本把每个口袋挑出的那个分子按 BRICS 拆成片段 →
选 m 块、连同**真实空间三维坐标**写成 spec → 再用
`python -m optdiffusion.anchor_recon_guard --anchor_spec <json>` 把这几块钉死、
让模型重新长出连接处。

**不换砌块**：2a 锚的就是分子自己的片段，它是检索版（2b）的上界 ——
自己的片段几何上本来就与口袋相容，连这个都修不回来，换外来砌块只会更差。

用法（从仓库根目录跑）
----------------------
    cd /nvme/zhaosh/code/CovaGen-main
    python tools/make_anchor_spec.py \\
        --run_dir /nvme/zhaosh/runs/bench_xxx \\
        --out /nvme/zhaosh/runs/spec_self2.json \\
        --n_frags 2 --frag_min_atoms 5 --frag_max_atoms 7

口径要点（写错了不报错，所以都加了断言）
----------------------------------------
1. 🔴 **坐标系**：generated_mols.sdf 里是**真实空间**坐标，spec 就存真实空间，
   由 anchor_sample 在拿到 ref_centroid 后自己减。spec 里 coord_space="real"，
   anchor_sample 只认这一个值。
2. 🔴 **BRICS 口径同源**：直接 import anchor_sample.pick_brics_fragments，
   不在这里重写一份。两处各有一份实现是本仓库 AGENTS.md 明令禁止的。
3. 🔴 **接口位**：锚定原子中，在**源分子**里与非锚定重原子成键的那些。
   为空则拒绝该口袋（开排斥后分子接不上锚）。
4. **spec 自洽**：口袋级存 `anchor_bonds`（**全局**下标 + 键级 + 芳香标志）与
   `anchor_aromatic`，判决工具据此比对，不回头翻源目录（源目录可能已被覆盖）。
   全局而非逐片段：两块锚可能在源分子里直接相连，逐片段会把这种键整条丢掉。
5. **fail-close**：读不出、拆不出、片段不够、接口位为空的口袋一律跳过并**记原因**，
   不静默丢；一个都没造出来则硬报错，不产出空 spec。
"""
from __future__ import annotations

import argparse
import csv
import glob
import io
import json
import os
import sys

from rdkit import Chem, RDLogger

RDLogger.DisableLog("rdApp.*")


def import_picker(training_dir: str):
    """口径同源：用 anchor_sample 里那一份 BRICS 拆解，不重写。"""
    cands = [training_dir] if training_dir else []
    here = os.path.dirname(os.path.abspath(__file__))
    cands += [os.path.join(here, "..", "CovaGen_uncond_cond", "training"),
              os.path.join(os.getcwd(), "CovaGen_uncond_cond", "training")]
    tried = []
    for d in cands:
        d = os.path.abspath(d)
        tried.append(d)
        if not os.path.isdir(os.path.join(d, "optdiffusion")):
            continue
        if d not in sys.path:
            sys.path.insert(0, d)
        try:
            from optdiffusion.anchor_sample import pick_brics_fragments
            return pick_brics_fragments
        except Exception as e:      # noqa: BLE001
            raise SystemExit(
                f"[fatal] 找到了 {d}/optdiffusion 但 import 失败：{e}\n"
                f"        （anchor_sample 依赖 torch/rdkit/run_benchmark，"
                f"请在 covagen 环境里跑）")
    raise SystemExit(
        "[fatal] 找不到 optdiffusion 包，用 --training_dir 指定 training/ 目录。\n"
        "        已试过：" + " | ".join(tried))


def read_pocket_mols(pocket_dir: str):
    """优先 generated_mols.sdf，缺失退回 mol_*.sdf（坑 #3：两种文件并存）。"""
    g = os.path.join(pocket_dir, "generated_mols.sdf")
    out, n_bad = [], 0
    if os.path.isfile(g):
        for m in Chem.SDMolSupplier(g, sanitize=False):
            if m is None:
                n_bad += 1
                continue
            out.append(m)
        return out, n_bad, "generated_mols.sdf"
    for p in sorted(glob.glob(os.path.join(pocket_dir, "mol_*.sdf"))):
        m = Chem.MolFromMolFile(p, sanitize=False)
        if m is None:
            n_bad += 1
            continue
        out.append(m)
    return out, n_bad, ("mol_*.sdf" if out else "")


def usable(mol):
    """能拆 BRICS 就得先能 sanitize；带 3D 构象是硬要求（要拿真实坐标）。"""
    if mol is None or mol.GetNumConformers() == 0:
        return None
    m = Chem.Mol(mol)
    try:
        Chem.SanitizeMol(m)
    except Exception:       # noqa: BLE001
        return None
    try:
        m = Chem.RemoveHs(m)
    except Exception:       # noqa: BLE001
        return None
    if m.GetNumConformers() == 0:
        return None
    return m


def anchor_bonds_global(mol, flat):
    """**全部**锚定原子之间的键，全局下标（0..k-1，flat 的顺序）。

    🔴 必须是全局而非逐片段：两块锚在源分子里可能直接相连（苯环–吗啉），
       逐片段存会把这种跨片段键整条丢掉，判决时被当成「本来就没有键」而算作一致 ——
       一个只会让数字变好看的静默错误。
    判决工具拿它当「原样」的基准，所以 spec 必须自洽，不回头翻源目录
    （源目录可能已被覆盖，那样会静默拿到另一批分子）。
    """
    pos = {int(a): gi for gi, a in enumerate(flat)}
    out = []
    for gi, i in enumerate(flat):
        for nb in mol.GetAtomWithIdx(int(i)).GetNeighbors():
            j = nb.GetIdx()
            if j not in pos or pos[j] <= gi:
                continue
            b = mol.GetBondBetweenAtoms(int(i), int(j))
            if b is None:
                continue
            out.append([gi, pos[j], str(b.GetBondType()), bool(b.GetIsAromatic())])
    return out


def anchor_aromatic_global(mol, flat):
    """锚定原子里芳香原子的全局下标。"""
    return [gi for gi, i in enumerate(flat)
            if mol.GetAtomWithIdx(int(i)).GetIsAromatic()]


def iface_local(mol, idxs, anchored_set):
    """片段内与「非锚定重原子」成键的原子（局部下标）。"""
    out = []
    for li, i in enumerate(idxs):
        for nb in mol.GetAtomWithIdx(int(i)).GetNeighbors():
            if nb.GetAtomicNum() > 1 and nb.GetIdx() not in anchored_set:
                out.append(li)
                break
    return out


def main():
    ap = argparse.ArgumentParser(description="造锚定规格 json（阶段 2a 自锚重生成）")
    ap.add_argument("--run_dir", required=True, help="已有产出目录，含 <pocket_id>/")
    ap.add_argument("--out", required=True, help="输出 spec json")
    ap.add_argument("--out_csv", default="", help="台账 csv，默认与 --out 同名 .csv")
    ap.add_argument("--n_frags", type=int, default=2)
    ap.add_argument("--frag_min_atoms", type=int, default=5)
    ap.add_argument("--frag_max_atoms", type=int, default=0, help="0 = 不限")
    ap.add_argument("--which", default="largest", choices=["largest", "smallest"])
    ap.add_argument("--pick_mode", default="first_ok", choices=["first_ok", "index"],
                    help="first_ok=按顺序扫到第一个能造出锚的分子（默认）；"
                         "index=只用 --pick_index 指定的那一个")
    ap.add_argument("--pick_index", type=int, default=0,
                    help="--pick_mode index 时用第几个可用分子（确定性）")
    ap.add_argument("--training_dir", default="")
    ap.add_argument("--limit_pockets", type=int, default=0)
    args = ap.parse_args()

    if args.n_frags < 1:
        raise SystemExit("[fatal] --n_frags 至少为 1")
    if args.frag_max_atoms and args.frag_max_atoms < args.frag_min_atoms:
        raise SystemExit("[fatal] --frag_max_atoms < --frag_min_atoms")
    if args.pick_index < 0:
        raise SystemExit("[fatal] --pick_index 不能为负")
    if args.pick_mode == "first_ok" and args.pick_index != 0:
        raise SystemExit(
            "[fatal] --pick_mode first_ok 会自己扫分子，--pick_index 不会生效。"
            "要指定分子请一并传 --pick_mode index。")

    pick_brics_fragments = import_picker(args.training_dir)

    dirs = sorted(d for d in glob.glob(os.path.join(args.run_dir, "*"))
                  if os.path.isdir(d))
    if not dirs:
        raise SystemExit(f"[fatal] {args.run_dir} 下没有口袋子目录")
    if args.limit_pockets:
        dirs = dirs[: args.limit_pockets]
    print(f"[1/3] {len(dirs)} 个口袋子目录", flush=True)

    pockets, rows = {}, []
    for d in dirs:
        pid = os.path.basename(d)
        mols, n_bad, srcfile = read_pocket_mols(d)
        if not mols:
            rows.append({"pocket": pid, "status": "no_mols", "reason": "目录里没有可读分子",
                         "src_file": srcfile, "n_read": 0, "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": "", "cover": "", "smiles": ""})
            continue

        ok = [(i, u) for i, m in enumerate(mols) for u in [usable(m)] if u is not None]
        if not ok:
            rows.append({"pocket": pid, "status": "no_usable",
                         "reason": "全部分子无构象或 sanitize 失败",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": "", "cover": "", "smiles": ""})
            continue
        if args.pick_mode == "index":
            if args.pick_index >= len(ok):
                rows.append({"pocket": pid, "status": "pick_oob",
                             "reason": f"--pick_index {args.pick_index} >= 可用分子数 {len(ok)}",
                             "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                             "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                             "n_heavy": "", "cover": "", "smiles": ""})
                continue
            cand = [ok[args.pick_index]]
        else:
            cand = ok          # 扫到第一个能造出锚的为止

        # 🔴 一个口袋有十几二十个分子，只试第一个就放弃会把口袋数严重低估。
        #    扫的顺序是确定的（SDF 里的顺序），所以结果仍可复现。
        src_i, mol, picks, last_err = None, None, None, ""
        for ci, cm in cand:
            try:
                picks = pick_brics_fragments(cm, args.frag_min_atoms, args.which,
                                             args.frag_max_atoms, args.n_frags)
            except Exception as e:      # noqa: BLE001
                last_err = str(e)[:160]
                picks = None
                continue
            src_i, mol = ci, cm
            break
        if picks is None:
            rows.append({"pocket": pid, "status": "no_frags",
                         "reason": f"试了 {len(cand)} 个分子都拆不出：{last_err}",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": "", "k": "", "n_frags": "", "frag_sizes": "",
                         "n_heavy": ok[0][1].GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue

        flat = [int(i) for p in picks for i in p]
        anchored = set(flat)
        conf = mol.GetConformer()
        frags, empties = [], 0
        for p in picks:
            il = iface_local(mol, p, anchored)
            if not il:
                empties += 1
            frags.append({
                "smiles": Chem.MolFragmentToSmiles(mol, atomsToUse=[int(i) for i in p]),
                "elements": [mol.GetAtomWithIdx(int(i)).GetSymbol() for i in p],
                "xyz": [[float(conf.GetAtomPosition(int(i)).x),
                         float(conf.GetAtomPosition(int(i)).y),
                         float(conf.GetAtomPosition(int(i)).z)] for i in p],
                "iface_local": il,
                "src_atom_idx": [int(i) for i in p],
            })
        abonds = anchor_bonds_global(mol, flat)
        arom = anchor_aromatic_global(mol, flat)
        if len(abonds) < len(flat) - len(picks):
            rows.append({"pocket": pid, "status": "no_bonds",
                         "reason": f"锚定原子间只有 {len(abonds)} 条键，少于 {len(flat)}"
                                   f" 个原子 {len(picks)} 块所需的最小连通数",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                         "frag_sizes": "|".join(str(len(p)) for p in picks),
                         "n_heavy": mol.GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue
        if all(not f["iface_local"] for f in frags):
            rows.append({"pocket": pid, "status": "no_iface",
                         "reason": "全部片段都没有对外连接，开排斥后接不上",
                         "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                         "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                         "frag_sizes": "|".join(str(len(p)) for p in picks),
                         "n_heavy": mol.GetNumHeavyAtoms(), "cover": "", "smiles": ""})
            continue

        nh = mol.GetNumHeavyAtoms()
        pockets[pid] = {
            "src_id": f"{srcfile}#{src_i}",
            "src_smiles": Chem.MolToSmiles(mol),
            "src_n_heavy": nh,
            "frags": frags,
            "anchor_bonds": abonds,
            "anchor_aromatic": arom,
        }
        rows.append({"pocket": pid, "status": "ok", "reason": "",
                     "src_file": srcfile, "n_read": len(mols), "n_unreadable": n_bad,
                     "src_index": src_i, "k": len(flat), "n_frags": len(picks),
                     "frag_sizes": "|".join(str(len(p)) for p in picks),
                     "n_heavy": nh, "cover": round(len(flat) / max(nh, 1), 4),
                     "smiles": ".".join(f["smiles"] for f in frags)})

    n_ok = sum(1 for r in rows if r["status"] == "ok")
    print(f"[2/3] 造出 {n_ok} / {len(rows)} 个口袋的锚", flush=True)
    if n_ok == 0:
        raise SystemExit(
            "[fatal] 一个口袋都没造出来 —— 不产出空 spec（跑起来会得到 0 结果却不报错）。"
            "看 csv 的 status 列定位原因。")

    spec = {"spec_version": 1, "coord_space": "real",
            "source_run_dir": os.path.abspath(args.run_dir),
            "built_by": "tools/make_anchor_spec.py",
            "params": {"n_frags": args.n_frags, "frag_min_atoms": args.frag_min_atoms,
                       "frag_max_atoms": args.frag_max_atoms, "which": args.which,
                       "pick_mode": args.pick_mode, "pick_index": args.pick_index},
            "pockets": pockets}
    os.makedirs(os.path.dirname(os.path.abspath(args.out)) or ".", exist_ok=True)
    with io.open(args.out, "w", encoding="utf-8") as fh:
        json.dump(spec, fh, ensure_ascii=False, indent=1)

    out_csv = args.out_csv or (os.path.splitext(args.out)[0] + ".csv")
    cols = ["pocket", "status", "reason", "src_file", "n_read", "n_unreadable",
            "src_index", "k", "n_frags", "frag_sizes", "n_heavy", "cover", "smiles"]
    with io.open(out_csv, "w", newline="", encoding="utf-8-sig") as fh:
        wr = csv.DictWriter(fh, fieldnames=cols)
        wr.writeheader()
        wr.writerows(rows)

    ks = [r["k"] for r in rows if r["status"] == "ok"]
    cov = [r["cover"] for r in rows if r["status"] == "ok"]
    bad = {}
    for r in rows:
        if r["status"] != "ok":
            bad[r["status"]] = bad.get(r["status"], 0) + 1
    print(f"[3/3] spec → {args.out}\n      台账 → {out_csv}")
    print(f"      k: min {min(ks)} / 中位 {sorted(ks)[len(ks)//2]} / max {max(ks)}")
    print(f"      锚覆盖分子原子的比例: 中位 {sorted(cov)[len(cov)//2]:.3f} "
          f"(min {min(cov):.3f} / max {max(cov):.3f})")
    if bad:
        print(f"      跳过：{bad}")
    # 🔴 覆盖率天花板提醒：BRICS 片段的并集从来不是全分子，连接链不属于任何片段。
    if max(cov) >= 0.999:
        print("      ⚠ 有口袋覆盖率=1.0（锚=整分子，无自由原子），下游会拒绝它")


if __name__ == "__main__":
    main()
