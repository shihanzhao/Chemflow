#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""ChemPrior 调参后 leak 复诊(§1.10)：t=0.5 固定，比 alpha_pharm 正常 vs 置零 的 L_atype。
ΔL_atype≈0 → 无 leak(full4 是 +0.02)；回到 +2.29 → pharm→atype 泄漏激活, 此 finetune 作废。"""
import argparse, types, torch
from torch.utils.data import DataLoader
from optdiffusion.pl_train_flow_v2 import build_model
from optdiffusion.flow_matching_v2 import (AtomSpaceFlowMatching,
        DEFAULT_ATYPE_WEIGHTS, DEFAULT_BOND_WEIGHTS)
from optdiffusion.crossdock_dataset_v2 import CrossDockedAtomSpace, collate_atomspace
from optdiffusion.modules_v2.velocity_field_v2 import ChemPriorBias

def move(d, dev): return {k:(v.to(dev) if torch.is_tensor(v) else v) for k,v in d.items()}

def mean_losses(model, fm, batches, dev, t_val=0.5, seed=1234):
    torch.manual_seed(seed); model.eval(); la=lx=0.0; n=0
    with torch.no_grad():
        for ligand, pocket, _ in batches:
            ligand=move(ligand,dev); pocket=move(pocket,dev)
            t=torch.full((ligand["xyz"].shape[0],), t_val, device=dev)
            o=fm.compute_loss(model, ligand, pocket, t=t)
            la+=float(o["L_atype"]); lx+=float(o["L_xyz"]); n+=1
    return la/max(n,1), lx/max(n,1)

def main():
    ap=argparse.ArgumentParser()
    ap.add_argument("--ckpt", required=True)
    ap.add_argument("--data_dir", required=True)
    ap.add_argument("--save_path", required=True)
    ap.add_argument("--n_batches", type=int, default=40)
    ap.add_argument("--batch_size", type=int, default=8)
    ap.add_argument("--device", default="cuda:0")
    a=ap.parse_args(); dev=a.device
    args=types.SimpleNamespace(d_model=256,n_layers=12,n_heads=8,atype_mode="absorbing")
    model=build_model(args).to(dev)
    ck=torch.load(a.ckpt, map_location=dev)
    model.load_state_dict(ck.get("ema", ck["model"]), strict=False)
    print(f"[leak] ckpt={a.ckpt} step={ck.get('step','?')} weights=ema")
    fm=AtomSpaceFlowMatching(sigma_min=1e-4, use_per_sample_ot=False,
        lambda_xyz=1.0, lambda_atype=1.0, lambda_bond=2.0, lambda_pharm=0.3,
        atype_class_weights=DEFAULT_ATYPE_WEIGHTS, bond_class_weights=DEFAULT_BOND_WEIGHTS,
        atype_mode="absorbing")
    ds=CrossDockedAtomSpace(raw_path=a.data_dir, save_path=a.save_path)
    dl=DataLoader(ds, batch_size=a.batch_size, shuffle=False,
                  collate_fn=collate_atomspace, num_workers=2)
    it=iter(dl); batches=[]
    for _ in range(a.n_batches):
        try: batches.append(next(it))
        except StopIteration: break
    print(f"[leak] cached {len(batches)} batches (bs={a.batch_size})")
    la_n, lx_n = mean_losses(model, fm, batches, dev)
    apn=0.0
    with torch.no_grad():
        for m in model.modules():
            if isinstance(m, ChemPriorBias):
                apn+=float(m.alpha_pharm.norm()); m.alpha_pharm.zero_()
    la_z, lx_z = mean_losses(model, fm, batches, dev)
    print(f"\n[leak] alpha_pharm 各层和 = {apn:.3f}")
    print(f"[leak] L_atype 正常={la_n:.4f}  清零={la_z:.4f}  Δ={la_z-la_n:+.4f}")
    print(f"[leak] L_xyz   正常={lx_n:.4f}  清零={lx_z:.4f}  Δ={lx_z-lx_n:+.4f}")
    print("  判据: ΔL_atype≈0 → 无 leak(full4 +0.02); 若 ≈+2.29 → 泄漏激活, 作废")

if __name__=="__main__": main()
