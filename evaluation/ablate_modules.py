#!/usr/bin/env python
# -*- coding: utf-8 -*-


import torch
import torch.nn as nn

from optdiffusion.modules_v2.velocity_field_v2 import (
    ChemPriorBias,
    CrossAttn,
    EquivariantCoordUpdate,
    LigandSelfAttn,
)

ABLATE_MODES = ("none", "nochem", "noattn", "nogeom")


class LigandSelfAttnNoContent(LigandSelfAttn):


    def forward(self, h_l, bias, mask_l):
        B, N, d = h_l.shape
        H, dh = self.h, self.dh
        x = self.norm(h_l)
        qkv = self.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        v = qkv[2]
        attn = bias.masked_fill((~mask_l).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, N, d)
        return h_l + self.out(y)


class CrossAttnNoContent(CrossAttn):


    def forward(self, h_l, h_p, bias, mask_p):
        B, Nl, d = h_l.shape
        Np = h_p.shape[1]
        H, dh = self.h, self.dh
        kv = self.to_kv(self.norm_kv(h_p)).reshape(B, Np, 2, H, dh).permute(2, 0, 3, 1, 4)
        v = kv[1]
        attn = bias.masked_fill((~mask_p).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, Nl, d)
        return h_l + self.out(y)


@torch.no_grad()
def _zero(param: torch.Tensor, name: str, log: list) -> None:
    log.append((name, float(param.detach().float().norm().item())))
    param.zero_()


def apply_ablation(model: nn.Module, mode: str) -> dict:

    if mode not in ABLATE_MODES:
        raise ValueError(f"未知 mode={mode!r}，可选 {ABLATE_MODES}")
    rep = {"mode": mode, "n_modules": 0, "zeroed": [], "norm_before": 0.0}
    if mode == "none":
        return rep

    zeroed = []
    n = 0

    if mode == "nochem":
        for mn, m in model.named_modules():
            if type(m) is ChemPriorBias:
                _zero(m.alpha_pharm, f"{mn}.alpha_pharm", zeroed)
                n += 1

    elif mode == "nogeom":
        for mn, m in model.named_modules():
            if type(m) is ChemPriorBias:
                _zero(m.alpha_dist, f"{mn}.alpha_dist", zeroed)
                n += 1
            elif type(m) is EquivariantCoordUpdate:
                _zero(m.phi_lp[-1].weight, f"{mn}.phi_lp.-1.weight", zeroed)
                _zero(m.phi_lp[-1].bias, f"{mn}.phi_lp.-1.bias", zeroed)
                n += 1

    elif mode == "noattn":
        for m in model.modules():
            if type(m) is LigandSelfAttn:
                m.__class__ = LigandSelfAttnNoContent
                n += 1
            elif type(m) is CrossAttn:
                m.__class__ = CrossAttnNoContent
                n += 1

    rep["n_modules"] = n
    rep["zeroed"] = zeroed
    rep["norm_before"] = sum(v for _, v in zeroed)
    return rep


def expected_modules(mode: str, n_layers: int = 12) -> int:

    return {"none": 0, "nochem": 2, "nogeom": 3, "noattn": 2}[mode] * n_layers


def describe(model: nn.Module) -> dict:

    from collections import Counter
    c = Counter(type(m).__name__ for m in model.modules())
    watch = ("ChemPriorBias", "LigandSelfAttn", "LigandSelfAttnNoContent",
             "CrossAttn", "CrossAttnNoContent", "EquivariantCoordUpdate")
    return {
        "n_params": sum(p.numel() for p in model.parameters()),
        "modules": {k: c[k] for k in watch if c[k]},
    }
