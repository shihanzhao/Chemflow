#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三臂消融 —— **纯推理端**，不重训，不改任何生产文件一个字节。

口径与你已做的药效团消融（`ablate_chemprior.py`）一致：拿交付 ckpt
`flow_v2_spindr_10A/final_step_00700000.pt`，在推理时关掉一个东西，重采样重打分。
三臂都只能声称「**推理期贡献**」，不能声称「没有这个模块训不出来」——
这是 post-hoc 消融的固有边界，Methods 里要写明。

三个臂
------
  nochem   把所有 `ChemPriorBias.alpha_pharm` 置零 → 去掉 alpha_pharm·(p_iᵀ M p_j)。
           = `ablate_chemprior.py --mode pharm` 的等价实现。
  nogeom   把所有 `ChemPriorBias.alpha_dist` 置零（注意力不再看距离）
           **+** 所有 `EquivariantCoordUpdate.phi_lp` 末层置零
           （w_lp = tanh(0) = 0 → dx_lp = 0，坐标更新不再看口袋）。
           口袋的**特征**条件仍在（cross-attn 照跑），所以测的是「显式三维几何」的贡献。
  noattn   `attn = softmax(bias)` —— 只去掉 content 项 qkᵀ/√d。
           🔴 化学先验是**通过 bias 进到注意力里**的。常规做法（注意力换成均匀聚合）
           会把 bias 一起干掉 → 这一臂同时消融了药效团和距离先验，与另外两臂的结论
           互相污染。**必须保留 bias。** 保留 bias 还有一个好处：alpha_dist 实测范数
           41.4，softmax(bias) 不会退化成均匀分布，模型不会彻底崩，Δ 才有信息量。
           作用范围 = 速度场 12 层的 LigandSelfAttn + CrossAttn；
           PocketEncoder 的 PocketAttnBlock 和 PharmPredictor 的内联 cross-attn 不动。

🔴 为什么手术必须在 **load_state_dict 之后**
---------------------------------------------
`nochem`/`nogeom` 是**把训练好的权重置零**。若补在 `build_model` 上，
`pl_sample_flow_v2.load_ckpt()` 随后的 `load_state_dict` 会把训练值原样加载回来，
消融**完全失效且不报任何错**。所以驱动补的是 `run_benchmark.load_ckpt`。

🔴 置零前必须查范数
-------------------
`alpha_pharm` / `alpha_dist` / `phi_*` 末层在 `velocity_field_v2.py` 里**全都是零初始化**
（第 61/62/139/140 行）。所以在一个**没训练过**的模型上，这三个消融都是空操作。
真 ckpt 上也可能因为加载错文件而拿到零权重 —— 那时 Δ≈0 看起来像正常阴性结果，
实则整批白跑（§9.13 同款坑）。`apply_ablation` 因此返回每个被置零张量的**置零前范数**，
调用方必须在总范数为 0 时 fatal。

已知参考值（`inspect_chemprior.py` 实测，见 §9.13）：
  `flow_v2_spindr_10A`：sqrt(Σ|alpha_pharm|²) = **2.570**，alpha_dist = **41.427**。
  ⚠ 当年测出 +6.4% 的 clean-700k 是 alpha_pharm = 12.229 —— 这个 ckpt 的药效团开关
  本来就弱 4.8×，**若 nochem 的 Δ 很小，第一嫌疑人是"它本来就没怎么用药效团先验"**，
  而不是"别的模块吸收了贡献"。两个原因给出同一个观测，不做区分就下结论是过度归因。
"""

import torch
import torch.nn as nn

from optdiffusion.modules_v2.velocity_field_v2 import (
    ChemPriorBias,
    CrossAttn,
    EquivariantCoordUpdate,
    LigandSelfAttn,
)

ABLATE_MODES = ("none", "nochem", "noattn", "nogeom")


# ─────────────────────────────────────────────────────────────────────────────
# noattn：改 forward（没有权重可置零，靠换 __class__）
# ─────────────────────────────────────────────────────────────────────────────
class LigandSelfAttnNoContent(LigandSelfAttn):
    """attn = softmax(bias)，**bias（化学+几何先验）保留**。

    q/k 直接不算 —— 推理期没有 DDP 的"未用参数"约束，省掉整个 N² 的 qkᵀ。
    """

    def forward(self, h_l, bias, mask_l):
        B, N, d = h_l.shape
        H, dh = self.h, self.dh
        x = self.norm(h_l)
        qkv = self.qkv(x).reshape(B, N, 3, H, dh).permute(2, 0, 3, 1, 4)
        v = qkv[2]                                            # 只要 v
        attn = bias.masked_fill((~mask_l).unsqueeze(1).unsqueeze(2), -1e4)
        attn = torch.softmax(attn, dim=-1)
        y = (attn @ v).transpose(1, 2).reshape(B, N, d)
        return h_l + self.out(y)


class CrossAttnNoContent(CrossAttn):
    """同上，配体→口袋那一路。`to_q` 整个跳过。"""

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


# ─────────────────────────────────────────────────────────────────────────────
# 手术
# ─────────────────────────────────────────────────────────────────────────────
@torch.no_grad()
def _zero(param: torch.Tensor, name: str, log: list) -> None:
    log.append((name, float(param.detach().float().norm().item())))
    param.zero_()


def apply_ablation(model: nn.Module, mode: str) -> dict:
    """就地消融 `model`（**必须在 load_state_dict 之后调用**）。

    返回 {"mode", "n_modules", "zeroed": [(参数名, 置零前范数)], "norm_before"}。
    调用方必须检查：
      · n_modules == 期望值（0 说明类名/结构匹配失败）
      · 置零类消融的 norm_before > 0（0 说明权重本来就是零，消融是空操作）
    """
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
    """每个 mode 应该命中多少个模块。断言用。

    nochem : 每层 chem_self + chem_cross = 2
    nogeom : 每层 2 个 ChemPriorBias + 1 个 EquivariantCoordUpdate = 3
    noattn : 每层 self_attn + cross_attn = 2
    """
    return {"none": 0, "nochem": 2, "nogeom": 3, "noattn": 2}[mode] * n_layers


def describe(model: nn.Module) -> dict:
    """给日志用的模型指纹：参数量 + 消融相关模块的实际类名计数。"""
    from collections import Counter
    c = Counter(type(m).__name__ for m in model.modules())
    watch = ("ChemPriorBias", "LigandSelfAttn", "LigandSelfAttnNoContent",
             "CrossAttn", "CrossAttnNoContent", "EquivariantCoordUpdate")
    return {
        "n_params": sum(p.numel() for p in model.parameters()),
        "modules": {k: c[k] for k in watch if c[k]},
    }
