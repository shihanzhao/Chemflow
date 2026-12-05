#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse, glob, os, subprocess, sys
from collections import defaultdict

THREE2ONE = {
    'ALA': 'A', 'ARG': 'R', 'ASN': 'N', 'ASP': 'D', 'CYS': 'C', 'GLN': 'Q',
    'GLU': 'E', 'GLY': 'G', 'HIS': 'H', 'ILE': 'I', 'LEU': 'L', 'LYS': 'K',
    'MET': 'M', 'PHE': 'F', 'PRO': 'P', 'SER': 'S', 'THR': 'T', 'TRP': 'W',
    'TYR': 'Y', 'VAL': 'V', 'MSE': 'M', 'SEC': 'U', 'PYL': 'O',
}


def pdb_to_chain_seqs(pdb_path, min_len=10):

    chains = defaultdict(dict)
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
    ap.add_argument("--benchmark_pockets", required=True, help='Benchmark pocket PDB directory.')
    ap.add_argument("--spindr_root", required=True, help='SPINDR root containing extracted train and val directories.')
    ap.add_argument("--spindr_splits", nargs="+", default=["train", "val"])
    ap.add_argument("--min_seq_id", type=float, default=0.95, help='Minimum sequence identity for protein-overlap detection.')
    ap.add_argument("--min_aln_len", type=int, default=20, help='Minimum alignment length.')
    ap.add_argument("--out_dir", default=None)
    ap.add_argument("--mmseqs", default="mmseqs")
    a = ap.parse_args()

    out_dir = a.out_dir or os.path.join(a.spindr_root, "leak_filter")
    os.makedirs(out_dir, exist_ok=True)
    tmp = os.path.join(out_dir, "mmseqs_tmp")
    os.makedirs(tmp, exist_ok=True)

    bench_fa = os.path.join(out_dir, "benchmark.fasta")
    spindr_fa = os.path.join(out_dir, "spindr.fasta")


    write_fasta([a.benchmark_pockets], bench_fa, "benchmark",
                sysid_from_name=lambda n: os.path.splitext(n)[0])

    spindr_dirs = [os.path.join(a.spindr_root, s) for s in a.spindr_splits]
    spindr_dirs = [d for d in spindr_dirs if os.path.isdir(d)]
    if not spindr_dirs:
        sys.exit(f"[err] 没找到 SPINDR split 目录：{spindr_dirs}（先解压 train/val tar）")
    spindr_sysids = write_fasta(spindr_dirs, spindr_fa, "spindr",
                                sysid_from_name=lambda n: os.path.splitext(n)[0])


    m8 = os.path.join(out_dir, "hits.m8")
    cmd = [a.mmseqs, "easy-search", bench_fa, spindr_fa, m8, tmp,
           "--min-seq-id", str(a.min_seq_id), "-c", "0.5", "--cov-mode", "2",
           "--format-output", "query,target,pident,alnlen,qlen,tlen",
           "--threads", "8", "-v", "1"]
    print("[mmseqs]", " ".join(cmd))
    r = subprocess.run(cmd)
    if r.returncode != 0 or not os.path.isfile(m8):
        sys.exit("[err] mmseqs 失败；确认 mmseqs 在 PATH（conda install -c bioconda mmseqs2）")


    exclude = {}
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
    print(f'Sequence-alignment results: {matches_path}')
    print(f"保留可用于训练的 SPINDR 系统: {len(spindr_sysids) - len(exclude)}")
    print('Use exclude_systems.txt when preparing the SPINDR LMDB.')


if __name__ == "__main__":
    main()
