"""Production training: atom-space Flow Matching v2 on CrossDocked2020.

Usage (3-GPU DDP, GPU 5/6/7):
    cd /nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
    CUDA_VISIBLE_DEVICES=5,6,7 torchrun --nproc_per_node=3 \\
        --master_port=29500 \\
        -m optdiffusion.pl_train_flow_v2 \\
        --data_dir   /nvme/zhaosh/data/ \\
        --save_path  /nvme/zhaosh/data/lmdb_v2/ \\
        --output_dir /nvme/zhaosh/runs/flow_v2_full1/ \\
        --batch_size 24 --total_steps 300000

Per spec §7.3:
  - DDP across N GPUs, AdamW + warmup + cosine, EMA decay 0.999,
    AMP fp16 (autocast + GradScaler), grad clip, NaN/Inf skip,
    periodic ckpt (master only).
"""

import argparse
import copy
import math
import os
import time
from contextlib import nullcontext

import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP
from torch.optim import AdamW
from torch.utils.data import DataLoader, DistributedSampler, Subset, ConcatDataset

from optdiffusion.crossdock_dataset_v2 import CrossDockedAtomSpace, collate_atomspace
from optdiffusion.flow_matching_v2 import (
    AtomSpaceFlowMatching,
    DEFAULT_ATYPE_WEIGHTS,
    DEFAULT_BOND_WEIGHTS,
)
from optdiffusion.modules_v2.pocket_encoder import PocketEncoder
from optdiffusion.modules_v2.velocity_field_v2 import VelocityFieldV2


def ddp_setup():
    dist.init_process_group(backend="nccl")
    local_rank = int(os.environ["LOCAL_RANK"])
    torch.cuda.set_device(local_rank)
    return local_rank


def cleanup_ddp():
    if dist.is_initialized():
        dist.destroy_process_group()


def is_master() -> bool:
    return (not dist.is_initialized()) or dist.get_rank() == 0


def build_model(args) -> VelocityFieldV2:
    n_atom_types = 10
    # absorbing-state DFM needs an extra MASK token in the input vocabulary
    n_atom_types_in = n_atom_types + 1 if args.atype_mode == "absorbing" else n_atom_types
    model = VelocityFieldV2(
        d=args.d_model, n_layers=args.n_layers, n_heads=args.n_heads,
        n_atom_types=n_atom_types,
        n_atom_types_in=n_atom_types_in,
        n_bond_types=5, n_pharm=7,
    )
    model.pocket_encoder = PocketEncoder(
        d=args.d_model, n_heads=args.n_heads, n_layers=6,
        n_element=6, n_residue=21, n_pharm=7,
    )
    if getattr(args, 'coord_scale_init', None) is not None:
        from optdiffusion.modules_v2.velocity_field_v2 import EquivariantCoordUpdate
        for _m in model.modules():
            if isinstance(_m, EquivariantCoordUpdate):
                import torch as _t
                with _t.no_grad(): _m.coord_scale.fill_(float(args.coord_scale_init))
                _m.coord_scale_max = float(getattr(args,'coord_scale_clamp',0.0))
        print(f'[geom] coord_scale_init={args.coord_scale_init} clamp={args.coord_scale_clamp}')
    model.source_sigma = float(getattr(args,'source_sigma',1.0))
    return model


def _expand_atype_proj_if_needed(state: dict, target_in: int) -> dict:
    """If checkpoint has atype_proj.weight of shape (d, K), and we want (d, K+m),
    pad with zeros for the new (MASK) columns. Modifies state in place + returns it.
    """
    key = "atom_emb.atype_proj.weight"
    if key not in state:
        return state
    w = state[key]
    if w.shape[1] == target_in:
        return state
    if w.shape[1] > target_in:
        print(f"[resume] WARN: ckpt atype_proj has {w.shape[1]} cols but target is {target_in}; truncating")
        state[key] = w[:, :target_in].contiguous()
        return state
    # expand: zero-pad new columns
    pad = torch.zeros(w.shape[0], target_in - w.shape[1], dtype=w.dtype, device=w.device)
    state[key] = torch.cat([w, pad], dim=1).contiguous()
    print(f"[resume] expanded {key}: {w.shape[1]} → {target_in} (zero-init MASK column)")
    return state


def lr_at(step: int, args) -> float:
    if step < args.warmup_steps:
        return args.lr * (step + 1) / args.warmup_steps
    progress = (step - args.warmup_steps) / max(1, args.total_steps - args.warmup_steps)
    progress = min(1.0, progress)
    return args.lr_min + 0.5 * (args.lr - args.lr_min) * (1.0 + math.cos(math.pi * progress))


@torch.no_grad()
def update_ema(ema_model, model, decay: float = 0.999):
    for ema_p, p in zip(ema_model.parameters(), model.parameters()):
        ema_p.mul_(decay).add_(p.detach(), alpha=1.0 - decay)


def move_to_device(d: dict, device) -> dict:
    return {k: v.to(device, non_blocking=True) if torch.is_tensor(v) else v for k, v in d.items()}


@torch.no_grad()
def evaluate_val(ema_model, fm, val_loader, device, use_amp, max_batches=50):
    """在 val 集上跑前向，返回各 loss 的均值。仅 master 调用。"""
    ema_model.eval()
    sums = {"L_xyz": 0., "L_atype": 0., "L_bond": 0., "L_pharm": 0., "loss": 0.}
    n = 0
    for i, batch in enumerate(val_loader):
        if i >= max_batches:
            break
        ligand, pocket, _meta = batch
        ligand = move_to_device(ligand, device)
        pocket = move_to_device(pocket, device)
        amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if use_amp else nullcontext()
        with amp_ctx:
            out = fm.compute_loss(ema_model, ligand, pocket)
        for k in sums:
            sums[k] += out[k].item() if k in out else 0.
        n += 1
    if n == 0:
        return None
    return {k: v / n for k, v in sums.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data_dir",   required=True)
    ap.add_argument("--save_path",  required=True)
    ap.add_argument("--pocket_cutoff_A", type=float, default=10.0,
                    help="口袋裁剪半径Å（统一标准 10Å，工作进展 §9；改值会用新 LMDB 文件名重建）")
    ap.add_argument("--output_dir", required=True)
    ap.add_argument("--resume",     type=str, default=None)
    ap.add_argument("--d_model",  type=int, default=256)
    ap.add_argument("--n_layers", type=int, default=12)
    ap.add_argument("--n_heads",  type=int, default=8)
    ap.add_argument("--batch_size",   type=int,   default=24)
    ap.add_argument("--lr",           type=float, default=2e-4)
    ap.add_argument("--lr_min",       type=float, default=1e-6)
    ap.add_argument("--warmup_steps", type=int,   default=5000)
    ap.add_argument("--total_steps",  type=int,   default=300000)
    ap.add_argument("--grad_clip",    type=float, default=0.5)
    ap.add_argument("--weight_decay", type=float, default=0.01)
    ap.add_argument("--ema_decay",    type=float, default=0.999)
    ap.add_argument("--lambda_xyz",   type=float, default=1.0)
    ap.add_argument("--lambda_atype", type=float, default=0.5)
    ap.add_argument("--lambda_bond",  type=float, default=2.0)
    ap.add_argument("--lambda_pharm", type=float, default=0.3,
                    help="auxiliary loss for PharmPredictor (multi-label BCE)")
    ap.add_argument("--use_per_sample_ot", action="store_true")
    ap.add_argument("--alpha_lr_mult", type=float, default=1.0)
    ap.add_argument("--alpha_pharm_init", type=float, default=None)
    ap.add_argument("--alpha_dist_init", type=float, default=None)
    ap.add_argument("--coord_scale_init", type=float, default=None)
    ap.add_argument("--coord_scale_clamp", type=float, default=0.0)
    ap.add_argument("--source_sigma", type=float, default=1.0)
    ap.add_argument("--atype_mode", type=str, default="absorbing",
                    choices=["absorbing", "hard", "soft"],
                    help="absorbing: DFM with MASK token (default, recommended). "
                         "hard: sample atype_t from categorical interp. "
                         "soft: legacy buggy mode that leaks GT — only for ablations.")
    ap.add_argument("--reinit_atype_proj", action="store_true",
                    help="when resuming, re-init atype_proj from scratch instead of expanding")
    ap.add_argument("--log_interval",  type=int, default=50)
    ap.add_argument("--save_interval", type=int, default=5000)
    ap.add_argument("--num_workers",   type=int, default=4)
    ap.add_argument("--use_amp",  action="store_true", default=True)
    ap.add_argument("--no_amp",   dest="use_amp", action="store_false")
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--clean_split", type=str, default=None,
                    help="clean_split_v2.pt 路径: 排除 benchmark pocket，只用 train 索引训练")
    ap.add_argument("--spindr_lmdb", type=str, default=None,
                    help="§1.36 SPINDR LMDB 路径；传了就 ConcatDataset 拼到 CrossDocked 后")
    ap.add_argument("--spindr_split", type=str, default=None,
                    help="§1.36 spindr_split.pt（含 train/val 整数 key）；与 --spindr_lmdb 配套")
    ap.add_argument("--val_interval", type=int, default=5000,
                    help="每隔多少步在 val 集上评估一次（需 --clean_split）")
    args = ap.parse_args()

    local_rank = ddp_setup()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{local_rank}")
    torch.manual_seed(args.seed + local_rank)
    torch.cuda.manual_seed_all(args.seed + local_rank)

    if is_master():
        os.makedirs(args.output_dir, exist_ok=True)
        log_path = os.path.join(args.output_dir, "train.log")
        log_f = open(log_path, "a")
        def log(msg):
            print(msg, flush=True); log_f.write(msg + "\n"); log_f.flush()
        log("=" * 70)
        log(f"[train] world_size={world_size}, local_rank={local_rank}")
        log(f"[train] args: {vars(args)}")
    else:
        def log(msg): pass

    ds_full = CrossDockedAtomSpace(raw_path=args.data_dir, save_path=args.save_path, pocket_cutoff_A=args.pocket_cutoff_A)
    # §1.36 SPINDR 并集：可选把 SPINDR LMDB 拼到 CrossDocked 后（ConcatDataset）
    base_ds = ds_full
    _spindr_train_off, _spindr_val_off = [], []
    if getattr(args, "spindr_lmdb", None):
        from optdiffusion.spindr_dataset import LmdbRecordDataset
        ds_spindr = LmdbRecordDataset(args.spindr_lmdb)
        _N1 = len(ds_full)
        base_ds = ConcatDataset([ds_full, ds_spindr])
        _sp = torch.load(args.spindr_split, weights_only=False)
        _spindr_train_off = [_N1 + int(k) for k in _sp.get("train", [])]
        _spindr_val_off = [_N1 + int(k) for k in _sp.get("val", [])]
        if is_master():
            log(f"[train] +SPINDR: {len(ds_spindr)} 条 (train +{len(_spindr_train_off)} / val +{len(_spindr_val_off)})")
    val_loader = None
    if args.clean_split:
        split_info = torch.load(args.clean_split, weights_only=False)
        train_indices = list(split_info["train_indices"]) + _spindr_train_off
        ds = Subset(base_ds, train_indices)
        if is_master():
            log(f"[train] clean_split: {args.clean_split}")
            log(f"[train] 全量 {len(ds_full)} → train {len(ds)} "
                f"(排除 {len(split_info['test_indices'])} test + "
                f"{len(split_info['val_indices'])} val)")
        # val 数据集（仅 master 评估，不需要 DDP sampler）
        val_indices = list(split_info.get("val_indices", [])) + _spindr_val_off
        if val_indices and is_master():
            ds_val = Subset(base_ds, val_indices)
            val_loader = DataLoader(
                ds_val, batch_size=args.batch_size,
                collate_fn=collate_atomspace, num_workers=2,
                shuffle=False, drop_last=False,
            )
            log(f"[train] val set: {len(ds_val)} 条, val_interval={args.val_interval}")
    else:
        ds = base_ds
    sampler = DistributedSampler(ds, num_replicas=world_size, rank=local_rank,
                                  shuffle=True, drop_last=True)
    loader = DataLoader(
        ds, batch_size=args.batch_size, sampler=sampler,
        collate_fn=collate_atomspace, num_workers=args.num_workers,
        pin_memory=True, drop_last=True,
        persistent_workers=args.num_workers > 0,
    )
    if is_master():
        log(f"[train] dataset size: {len(ds)}")
        log(f"[train] effective batch = {args.batch_size * world_size}")

    model = build_model(args).to(device)
    start_step = 0
    if args.resume:
        ckpt = torch.load(args.resume, map_location=device)
        # absorbing-state DFM may need atype_proj 10 → 11 expansion
        target_in = model.atom_emb.n_atom_types_in
        for st_key in ("model", "ema"):
            if st_key in ckpt:
                if args.reinit_atype_proj:
                    # drop atype_proj keys so they reinit from `build_model`
                    for k in list(ckpt[st_key].keys()):
                        if k.startswith("atom_emb.atype_proj"):
                            ckpt[st_key].pop(k)
                else:
                    _expand_atype_proj_if_needed(ckpt[st_key], target_in)
        # also drop head_atype if mode change requires (currently same 10-class output)
        msg = model.load_state_dict(ckpt["model"], strict=False)
        if is_master() and (msg.missing_keys or msg.unexpected_keys):
            log(f"[resume] state_dict notes: missing={msg.missing_keys[:3]}... "
                f"unexpected={msg.unexpected_keys[:3]}...")
        start_step = ckpt.get("step", 0)
        if is_master():
            log(f"[train] resumed from {args.resume} @ step {start_step} "
                f"(atype_mode={args.atype_mode}, reinit_atype_proj={args.reinit_atype_proj})")

    n_params = sum(p.numel() for p in model.parameters())
    if is_master():
        log(f"[train] model params: {n_params:,}")

    model = DDP(model, device_ids=[local_rank], find_unused_parameters=False)
    ema_model = copy.deepcopy(model.module).eval()
    if args.resume and "ema" in ckpt:
      ema_msg = ema_model.load_state_dict(ckpt["ema"], strict=False)
      if is_master():
          log(f"[train] EMA restored (missing={ema_msg.missing_keys[:3]}... "
              f"unexpected={ema_msg.unexpected_keys[:3]}...)")
    for p in ema_model.parameters():
        p.requires_grad_(False)

    _chem, _other = [], []
    for _n, _p in model.named_parameters():
        if not _p.requires_grad: continue
        (_chem if (_n.endswith('alpha_pharm') or _n.endswith('.M')) else _other).append(_p)
    opt = AdamW([{'params': _other, 'lr': args.lr, 'lr_mult': 1.0},
                 {'params': _chem, 'lr': args.lr*args.alpha_lr_mult, 'lr_mult': args.alpha_lr_mult}],
                lr=args.lr, weight_decay=args.weight_decay)
    log(f'[chemprior] high-lr group(alpha_pharm+M)={len(_chem)} other={len(_other)} mult={args.alpha_lr_mult}')
    if args.resume and "opt" in ckpt:
        try:
            opt.load_state_dict(ckpt["opt"])
            log("[train] optimizer state restored")
        except Exception as e:
            log(f"[train] WARN: failed to restore opt state: {e}")

    fm = AtomSpaceFlowMatching(
        sigma_min=1e-4,
        use_per_sample_ot=args.use_per_sample_ot,
        lambda_xyz=args.lambda_xyz,
        lambda_atype=args.lambda_atype,
        lambda_bond=args.lambda_bond,
        lambda_pharm=args.lambda_pharm,
        atype_class_weights=DEFAULT_ATYPE_WEIGHTS,
        bond_class_weights=DEFAULT_BOND_WEIGHTS,
        atype_mode=args.atype_mode,
    )
    fm.source_sigma = args.source_sigma
    scaler = torch.cuda.amp.GradScaler(enabled=args.use_amp)

    step = start_step
    epoch = 0
    sampler.set_epoch(epoch)
    loader_iter = iter(loader)
    nan_skips = 0
    t0 = time.time()
    last_log_t = t0
    last_log_step = step

    if is_master():
        log(f"[train] starting from step {step}, target {args.total_steps}")

    while step < args.total_steps:
        try:
            batch = next(loader_iter)
        except StopIteration:
            epoch += 1
            sampler.set_epoch(epoch)
            loader_iter = iter(loader)
            batch = next(loader_iter)
            if is_master():
                log(f"[train] epoch {epoch} starting (step {step})")

        ligand, pocket, _meta = batch
        ligand = move_to_device(ligand, device)
        pocket = move_to_device(pocket, device)

        cur_lr = lr_at(step, args)
        for pg in opt.param_groups:
            pg["lr"] = cur_lr * pg.get("lr_mult", 1.0)

        model.train()
        opt.zero_grad(set_to_none=True)

        amp_ctx = torch.cuda.amp.autocast(dtype=torch.float16) if args.use_amp else nullcontext()
        with amp_ctx:
            out = fm.compute_loss(model, ligand, pocket)
            loss = out["loss"]

        if not torch.isfinite(loss).all():
            nan_skips += 1
            if is_master() and nan_skips % 10 == 1:
                log(f"[train] step {step}: non-finite loss (skip_count={nan_skips})")
            step += 1
            continue

        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=args.grad_clip)
        scaler.step(opt)
        scaler.update()

        update_ema(ema_model, model.module, args.ema_decay)

        if is_master() and step % args.log_interval == 0:
            now = time.time()
            sps = (step - last_log_step) / max(1e-9, now - last_log_t)
            last_log_t, last_log_step = now, step
            extra = ""
            if "frac_masked" in out:
                extra = f" frac_masked={out['frac_masked'].item():.3f}"
            log(
                f"[train] step {step:7d}  "
                f"L_total={loss.item():.6f}  "
                f"L_xyz={out['L_xyz'].item():.4f}  "
                f"L_atype={out['L_atype'].item():.4f}  "
                f"L_bond={out['L_bond'].item():.4f}  "
                f"L_pharm={out['L_pharm'].item():.4f}  "
                f"lr={cur_lr:.2e}  "
                f"nan_skips={nan_skips}  "
                f"{sps:.2f} step/s{extra}"
            )

        if is_master() and (step + 1) % args.save_interval == 0 and step > 0:
            ck = {
                "step":  step + 1,
                "model": model.module.state_dict(),
                "ema":   ema_model.state_dict(),
                "opt":   opt.state_dict(),
                "args":  vars(args),
            }
            ckpt_path = os.path.join(args.output_dir, f"ckpt_{step+1:08d}.pt")
            torch.save(ck, ckpt_path)
            latest_path = os.path.join(args.output_dir, "latest.pt")
            torch.save(ck, latest_path)
            log(f"[train] saved {ckpt_path}")

        # ── val 评估（仅 master，用 EMA 模型，和 save 同频或自定义频率）──
        if (is_master() and val_loader is not None
                and (step + 1) % args.val_interval == 0 and step > 0):
            val_t0 = time.time()
            val_metrics = evaluate_val(ema_model, fm, val_loader, device, args.use_amp)
            val_dt = time.time() - val_t0
            if val_metrics:
                log(f"[val] step {step+1:7d}  "
                    f"L_total={val_metrics['loss']:.6f}  "
                    f"L_xyz={val_metrics['L_xyz']:.4f}  "
                    f"L_atype={val_metrics['L_atype']:.4f}  "
                    f"L_bond={val_metrics['L_bond']:.4f}  "
                    f"L_pharm={val_metrics['L_pharm']:.4f}  "
                    f"({val_dt:.1f}s)")
            model.train()  # 恢复训练模式

        step += 1

    if is_master():
        log(f"[train] FINISHED. total nan_skips: {nan_skips}")
        final_path = os.path.join(args.output_dir, f"final_step_{step:08d}.pt")
        torch.save({
            "step": step,
            "model": model.module.state_dict(),
            "ema":   ema_model.state_dict(),
            "args":  vars(args),
        }, final_path)
        log(f"[train] final ckpt: {final_path}")
        log_f.close()

    cleanup_ddp()


if __name__ == "__main__":
    main()
