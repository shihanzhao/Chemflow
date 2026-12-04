#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""SPINDR 防泄漏过滤：找出与 benchmark(93 口袋) 是"同一蛋白"的 SPINDR 系统，输出排除清单。

判据：SPINDR 系统的任一蛋白链 与 任一 benchmark 口袋蛋白 序列同一性 >= --min_seq_id(默认0.95)
→ 视为同一蛋白 → 排除（防止把测试集蛋白混进训练）。同源但不同的蛋白（如 50%）保留。

流程：benchmark PDB → 序列(query) ；SPINDR PDB → 序列(target)；mmseqs easy-search；
解析命中 → 写 exclude_systems.txt（SPINDR sysid 清单）+ matches.tsv（审计：谁撞谁、同一性）。

用法:
  python -m optdiffusion.spindr_leak_filter \
      --benchmark_pockets /nvme/zhaosh/benchmark/pockets \
      --spindr_root /nvme/zhaosh/data/spindr \
      --spindr_splits train val \
      --min_seq_id 0.95 --min_aln_len 20 \
      --out_dir /nvme/zhaosh/data/spindr/leak_filter

前提：mmseqs 在 PATH（当前 conda env 已装）。SPINDR train/val tar 已解压成 <spindr_root>/{train,val}/*.pdb。
"""
import argparse, glob, os, subprocess, sys
from collections import defaultdict

THREE2ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'SEC': 'U', 'PYL': 'O',
}


def pdb_to_chain_seqs(pdb_path, min_len=10):
    """手工解析 PDB：每条链按残基号排序的 CA 序列（1-letter）。返回 {chain: seq}。"""
    chains = defaultdict(dict)   # chain -> {resseq(int): resname}
    try:
        for line in open(pdb_path):
            if line.startswith("ATOM") and line[12:16].strip() == "CA":
                ch = line[21]
                try:
                    resseq = int(line[22:26])
                except ValueError:
                    continue
                resname = line[17:20].strip()
                chains[ch].setdefault(resseq, resname)
    except Exception:
        return {}
    out = {}
    for ch, d in chains.items():
        seq = "".join(THREE2ONE.get(d[k], "X") for k in sorted(d))
        if len(seq) >= min_len:
            out[ch] = seq
    return out


def write_fasta(pdb_glob_dirs, fasta_path, tag, sysid_from_name):
    """把一批 PDB 的链序列写成 fasta；header = '<sysid>::<chain>'。返回 sysid 集合。"""
    n_seq = 0
    sysids = set()
    with open(fasta_path, "w") as fo:
        for d in pdb_glob_dirs:
            for pdb in sorted(glob.glob(os.path.join(d, "*.pdb"))):
                sysid = sysid_from_name(os.path.basename(pdb))
                seqs = pdb_to_chain_seqs(pdb)
                if seqs:
                    sysids.add(sysid)
                for ch, seq in seqs.items():
                    fo.write(f">{sysid}::{ch}\n{seq}\n")
                    n_seq += 1
    print(f"[{tag}] {len(sysids)} 系统 / {n_seq} 条链序列 → {fasta_path}")
    return sysids


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--benchmark_pockets", required=True, help="93 benchmark 口袋 PDB 目录")
    ap.add_argument("--spindr_root", required=True, help="SPINDR 根目录（含 train/ val/ 解压后子目录）")
    ap.add_argument("--spindr_splits", nargs="+", default=["train", "val"])
    ap.add_argument("--min_seq_id", type=float, default=0.95, help="判'同一蛋白'的序列同一性下限")
    ap.add_argument("--min_aln_len", type=int, default=20, help="比对长度下限，过滤虚假短命中")
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--mmseqs", default="mmseqs")
    a = ap.parse_args()

    out_dir = a.out_dir or os.path.join(a.spindr_root, "leak_filter")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "mmseqs_tmp")
    os.makedirs(tmp, exist_ok=True)

    bench_fa = os.path.join(out_dir, "benchmark.fasta")
    spindr_fa = os.path.join(out_dir, "spindr.fasta")

    # benchmark：口袋是裁过的，序列可能不连续，用 ≥95% 同一性 + 比对长度过滤即可
    write_fasta([a.benchmark_pockets], bench_fa, "benchmark",
                sysid_from_name=lambda n: os.path.splitext(n)[0])
    # SPINDR：sysid = 文件名去 .pdb（PLINDER 系统 ID，如 3hoh__1__1.A__1.E）
    spindr_dirs = [os.path.join(a.spindr_root, s) for s in a.spindr_splits]
    spindr_dirs = [d for d in spindr_dirs if os.path.isdir(d)]
    if not spindr_dirs:
        sys.exit(f"[err] 没找到 SPINDR split 目录：{spindr_dirs}（先解压 train/val tar）")
    spindr_sysids = write_fasta(spindr_dirs, spindr_fa, "spindr",
                                sysid_from_name=lambda n: os.path.splitext(n)[0])

    # mmseqs easy-search：query=benchmark, target=spindr
    m8 = os.path.join(out_dir, "hits.m8")
    cmd = [a.mmseqs, "easy-search", bench_fa, spindr_fa, m8, tmp,
           "--min-seq-id", str(a.min_seq_id), "-c", "0.5", "--cov-mode", "2",
           "--format-output", "query,target,pident,alnlen,qlen,tlen",
           "--threads", "8", "-v", "1"]
    print("[mmseqs]", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.isfile(m8):
        sys.exit("[err] mmseqs 失败；确认 mmseqs 在 PATH（conda install -c bioconda mmseqs2）")

    # 解析命中：pident 可能是 0-1 或 0-100，统一成 0-1
    exclude = {}    # spindr_sysid -> (best_pident, benchmark_pocket, alnlen)
    with open(m8) as fh:
        for line in fh:
            p = line.rstrip("\n").split("\t")
            if len(p) < 4:
                continue
            q, t = p[0], p[1]
            try:
                pid = float(p[2]); aln = int(p[3])
            except ValueError:
                continue
            if pid > 1.0:
                pid /= 100.0
            if pid < a.min_seq_id or aln < a.min_aln_len:
                continue
            bench_pocket = q.split("::")[0]
            spindr_sys = t.split("::")[0]
            if (spindr_sys not in exclude) or (pid > exclude[spindr_sys][0]):
                exclude[spindr_sys] = (pid, bench_pocket, aln)

    excl_path = os.path.join(out_dir, "exclude_systems.txt")
    with open(excl_path, "w") as fo:
        for s in sorted(exclude):
            fo.write(s + "\n")
    matches_path = os.path.join(out_dir, "matches.tsv")
    with open(matches_path, "w") as fo:
        fo.write("spindr_sysid\tbest_pident\tbenchmark_pocket\taln_len\n")
        for s in sorted(exclude, key=lambda k: -exclude[k][0]):
            pid, bp, aln = exclude[s]
            fo.write(f"{s}\t{pid:.3f}\t{bp}\t{aln}\n")

    print(f"\nSPINDR 系统总数: {len(spindr_sysids)}")
    print(f"判为'与 benchmark 同一蛋白'要排除: {len(exclude)} 个  → {excl_path}")
    print(f"审计表（谁撞谁）: {matches_path}")
    print(f"保留可用于训练的 SPINDR 系统: {len(spindr_sysids) - len(exclude)}")
    print("\n→ 人工抽查 matches.tsv 几行确认判得对，再进 build_spindr_lmdb（用 exclude_systems.txt 跳过）。")


if __name__ == "__main__":
    main()
