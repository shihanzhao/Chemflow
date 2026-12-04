#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""造"关化学先验"ckpt：把 alpha_pharm(可选连 alpha_dist)置零，另存。"""
import argparse, torch

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--mode", choices=["pharm", "both"], default="pharm")
    a = ap.parse_args()
    ck = torch.load(a.ckpt, map_location="cpu")
    suf = ["alpha_pharm"] + (["alpha_dist"] if a.mode == "both" else [])
    n = 0
    for st in ("model", "ema"):
        if st not in ck: continue
        for k, v in ck[st].items():
            if any(k.endswith(s) for s in suf) and ("chem_self" in k or "chem_cross" in k):
                v.zero_(); n += 1
    torch.save(ck, a.out)
    print(f"[ablate] mode={a.mode} 置零 {n} 张量 → {a.out}")

if __name__ == "__main__":
    main()
