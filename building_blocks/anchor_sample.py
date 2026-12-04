#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""锚定采样 —— 在整条流上钉死配体的一个子结构（Replacement Guidance 风格）。

**纯推理端，不重训，不改 run_benchmark.py 一个字节。**
patch RB.build_pocket_batch_from_pdb（构锚）与 RB.sample_for_pocket（走锚定采样器）。

用法（必须从 training/ 目录跑）
------------------------------
    cd /nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
    python -m optdiffusion.anchor_sample --output_dir <DIR> <主表口径参数...>
    # 开启排斥约束（治 2026-09-22 测出的跨界多连）：加 --repel_margin 0.45

设计依据（2026-09-22 读代码确认）
--------------------------------
1. 锚定写回 x_t，不能写 x̃1。x̃1 每步由 x_t 重算，改它下一步就被覆盖。
2. 原子类型只需开局置好：`_sample_absorbing_with_mask` 只写 MASK 位置，
   全仓无 re-mask 分支，已解掩的类型天然冻结。
3. 解掩调度必须扣掉 k，否则前 k/N 的步数空转、末尾集中补齐（守卫会拦）。
4. 键不锚。交付口径 --reconstruct_mode rdkit 丢弃模型键，由 targetdiff_recon 的
   OpenBabel connect_the_dots + PerceiveBondOrders 从几何重建。
5. 坐标系：mean-centered（原点 = 参考配体质心），锚定坐标 = 真实坐标 − ref_centroid。
6. 采样循环与模型内部都不做去质心，故硬覆盖坐标安全。

排斥约束（2026-09-23 新增，--repel_margin > 0 时生效）
----------------------------------------------------
探针 #7 实测：锚定机制本身成功（就位 0.9611、键一致 0.9246、断言未开火），
但**片段完整率仅 0.2294**，主因是**跨界多连** —— 跨界键数与完整率几乎单调对应
（BAZ2A 跨界 1.0 → 完整 1.0；AKT1 跨界 8.08 → 完整 0）。

机制：锚定原子的坐标是真实晶体坐标，但周围自由原子由模型生成，而**模型看不到
"这些原子价态已饱和"** —— 它只吃 xyz + atom_type。自由原子被摆进成键距离内，
OpenBabel 纯按距离判键 → 芳香环被连死（芳香保持率仅 0.5718）。

对策：每步坐标更新后，把落在锚定原子共价成键半径内的自由原子沿径向推出，
**只放行原始片段真正的接口位**（参考配体中与非锚定原子成键的那些锚定原子）。
阈值 = r_cov(自由) + r_cov(锚定) + margin；MASK 态原子按碳的半径算。

⚠ 已知风险（必须在结果里看，不能假设不存在）：推得太开会让分子断裂，而
   mol_reconstruct 的 keep_largest_frag=True 会静默丢掉含锚定原子的碎片
   —— 表现为 anchor_fidelity 的**就位率下降**。修跨界和防断裂是一对权衡。

🔴 --output_dir 必填：run_benchmark 默认 None 会造带时间戳的目录，锚定标记落不进去。
"""
from __future__ import annotations

import hashlib
import io
import json
import os
import sys
from typing import List, Optional, Tuple

import torch
import torch.nn.functional as F
from rdkit import Chem
from rdkit.Chem import BRICS

from optdiffusion import run_benchmark as RB
from optdiffusion.ligand_features import ATOM_TYPES, N_ATOM_TYPES, N_PHARM

_SYM2IDX = {s: i for i, s in enumerate(ATOM_TYPES)}
_OTHER_IDX = _SYM2IDX["Other"]
_PT = Chem.GetPeriodicTable()
# ATOM_TYPES 的 Other 在重建时被当作 C（mol_reconstruct._ATOM_NUM），半径同样按 C 算
_RCOV = torch.tensor(
    [_PT.GetRcovalent(6 if s == "Other" else _PT.GetAtomicNumber(s)) for s in ATOM_TYPES]
    + [_PT.GetRcovalent(6)],          # 末位 = MASK 态，保守按碳
    dtype=torch.float32)

_ANCHOR: Optional[dict] = None
_STATS: List[dict] = []
_SPEC: Optional[dict] = None        # --anchor_spec 读进来的外部锚定规格（2a/2b 用）


# ════════════════════════ 锚的构造 ════════════════════════

def pick_brics_fragment(*a, **kw):
    raise RuntimeError(
        "🔴 pick_brics_fragment 已改名为 pick_brics_fragments，返回值也从 List[int] "
        "变成 List[List[int]]（多锚）。旧名在此硬报错，防止语义漂移导致的静默回归。")


def brics_atom_components(mol: Chem.Mol) -> List[List[int]]:
    """全部 BRICS 原子索引片段；选锚与验证工具共用，不去重、不滤小片段。"""
    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    if not heavy:
        raise RuntimeError("参考配体没有重原子")

    bidx = []
    for a1, a2 in (b for b, _ in BRICS.FindBRICSBonds(mol)):
        b = mol.GetBondBetweenAtoms(int(a1), int(a2))
        if b is not None:
            bidx.append(b.GetIdx())

    if not bidx:
        raise RuntimeError(
            f"参考配体无可切的 BRICS 键（{len(heavy)} 个重原子），锚定整分子无意义 —— 跳过该口袋")
    broken = Chem.FragmentOnBonds(mol, sorted(set(bidx)), addDummies=False)
    frags = Chem.GetMolFrags(broken, asMols=False)

    return [sorted(i for i in f if i in heavy) for f in frags]


def pick_brics_fragments(mol: Chem.Mol, min_atoms: int, which: str,
                         max_atoms: int = 0, n_frags: int = 1) -> List[List[int]]:
    """按大小选 n_frags 块；max_atoms 限制每块，不限制总锚原子数。"""
    heavy = {a.GetIdx() for a in mol.GetAtoms() if a.GetAtomicNum() > 1}
    cand = brics_atom_components(mol)
    sizes = sorted((len(c) for c in cand), reverse=True)
    cand = [c for c in cand if len(c) >= min_atoms]
    if max_atoms > 0:
        cand = [c for c in cand if len(c) <= max_atoms]
    if len(cand) < n_frags:
        raise RuntimeError(
            f"满足 min_atoms={min_atoms} / max_atoms={max_atoms or 'inf'} 的 BRICS 片段只有 "
            f"{len(cand)} 个，少于 n_frags={n_frags}（各片段重原子数={sizes}）—— 跳过该口袋")
    cand.sort(key=len, reverse=True)
    picks = cand[:n_frags] if which == "largest" else cand[-n_frags:]

    # 🔴 最大片段 == 全部重原子：锚定它等于把参考配体原样抄回去，模型什么都没生成。
    #    2026-09-22 AROE_THET8 就是这一种，当时错误地在下游以"无自由原子"报错、
    #    且每个 mini-batch 重复报一次。这里在构锚时一次性说清楚。
    union = set()
    for p in picks:
        union |= set(p)
    if len(union) != sum(len(p) for p in picks):
        raise RuntimeError("🔴 选中片段之间有重复原子 —— BRICS 拆分不应产生重叠")
    if len(union) == len(heavy):
        raise RuntimeError(
            f"选中片段并集就是整个分子（{len(heavy)} 个重原子全部入选），无自由原子 —— 跳过该口袋")
    return picks


def build_anchor(ref_mol: Chem.Mol, ref_centroid: torch.Tensor,
                 min_atoms: int, which: str,
                 max_atoms: int = 0, n_frags: int = 1) -> dict:
    conf = ref_mol.GetConformer()
    pos_all = torch.from_numpy(conf.GetPositions().astype("float32"))
    if pos_all.shape[0] != ref_mol.GetNumAtoms():
        raise RuntimeError("构象原子数与 Mol 原子数不一致")

    picks = pick_brics_fragments(ref_mol, min_atoms, which, max_atoms, n_frags)
    frag_idx = [i for p in picks for i in p]
    frag_bounds, _off = [], 0
    for p in picks:
        frag_bounds.append((_off, _off + len(p)))
        _off += len(p)
    xyz = pos_all[frag_idx] - ref_centroid.view(1, 3)

    atype, n_other = [], 0
    for i in frag_idx:
        sym = ref_mol.GetAtomWithIdx(int(i)).GetSymbol()
        atype.append(_SYM2IDX.get(sym, _OTHER_IDX))
        if sym not in _SYM2IDX:
            n_other += 1
    atype = torch.tensor(atype, dtype=torch.long)

    # ── 接口位：参考配体中与**非锚定重原子**成键的锚定原子 ──────────────
    fset = set(frag_idx)
    iface_local = []
    for li, i in enumerate(frag_idx):
        for nb in ref_mol.GetAtomWithIdx(int(i)).GetNeighbors():
            if nb.GetAtomicNum() > 1 and nb.GetIdx() not in fset:
                iface_local.append(li)
                break
    if not iface_local:
        raise RuntimeError(
            "锚定片段在参考配体中没有任何对外连接（接口位为空）—— "
            "开启排斥后分子将无法与锚定片段相连，拒绝该口袋")

    if not torch.isfinite(xyz).all():
        raise RuntimeError("锚定坐标含 NaN/Inf")
    if bool((atype >= N_ATOM_TYPES).any()):
        raise RuntimeError("锚定原子类型越界（不得等于 MASK_IDX）")

    _smis = []
    for p in picks:
        try:
            _smis.append(Chem.MolFragmentToSmiles(ref_mol, atomsToUse=[int(i) for i in p]))
        except Exception:
            _smis.append("?")
    smi = ".".join(_smis)

    return {"ref_idx": [int(i) for i in frag_idx], "xyz": xyz, "atype": atype,
            "k": len(frag_idx), "smiles": smi, "n_other": n_other,
            "n_frags": len(picks), "frag_sizes": [len(p) for p in picks],
            "frag_bounds": frag_bounds,
            "iface": sorted(set(iface_local))}


def pocket_id_from_path(pdb_path) -> str:
    """由口袋 pdb 路径推 pocket_id。benchmark 的命名是 <id>_pocket.pdb。"""
    b = os.path.basename(str(pdb_path))
    for suf in ("_pocket.pdb", ".pdb"):
        if b.endswith(suf):
            return b[: -len(suf)]
    raise RuntimeError(f"\U0001f534 认不出口袋 id：{b!r}（期望 <id>_pocket.pdb）")


def build_anchor_from_spec(entry: dict, ref_centroid: torch.Tensor,
                           pid: str) -> dict:
    """从外部 spec 构锚。与 build_anchor 返回同样的字段。

    \U0001f534 坐标系：spec 里存的是**真实空间**坐标（generated_mols.sdf 的口径），
       这里减去 ref_centroid 转成采样器内部的 mean-centered 空间。写错不报错、
       分子会整体平移到口袋外，所以下面有显式断言。
    """
    frags = entry.get("frags")
    if not frags:
        raise RuntimeError(f"\U0001f534 spec 中口袋 {pid} 的 frags 为空")

    xyz_rows, atype, iface, bounds = [], [], [], []
    n_other, off = 0, 0
    for fi, fr in enumerate(frags):
        els, xs = fr.get("elements"), fr.get("xyz")
        if not els or not xs:
            raise RuntimeError(f"\U0001f534 {pid} 第 {fi} 块缺 elements 或 xyz")
        if len(els) != len(xs):
            raise RuntimeError(
                f"\U0001f534 {pid} 第 {fi} 块 elements({len(els)}) 与 xyz({len(xs)}) 不等长")
        for sym, p in zip(els, xs):
            if len(p) != 3:
                raise RuntimeError(f"\U0001f534 {pid} 第 {fi} 块有非三维坐标：{p!r}")
            xyz_rows.append([float(v) for v in p])
            atype.append(_SYM2IDX.get(sym, _OTHER_IDX))
            if sym not in _SYM2IDX:
                n_other += 1
        for li in fr.get("iface_local", []):
            if not (0 <= int(li) < len(els)):
                raise RuntimeError(
                    f"\U0001f534 {pid} 第 {fi} 块 iface_local={li} 越界（该块 {len(els)} 个原子）")
            iface.append(off + int(li))
        bounds.append((off, off + len(els)))
        off += len(els)

    if not iface:
        raise RuntimeError(
            f"\U0001f534 {pid} 的接口位为空 —— 开排斥后自由原子无法与锚相连，拒绝该口袋")

    xyz = torch.tensor(xyz_rows, dtype=torch.float32) - ref_centroid.view(1, 3)
    if not torch.isfinite(xyz).all():
        raise RuntimeError(f"\U0001f534 {pid} 锚定坐标含 NaN/Inf")
    atype_t = torch.tensor(atype, dtype=torch.long)
    if bool((atype_t >= N_ATOM_TYPES).any()):
        raise RuntimeError(f"\U0001f534 {pid} 锚定原子类型越界")
    # 真实空间坐标本该落在口袋附近；减完质心若仍远在天边，多半是坐标系传错了
    rmax = float(xyz.norm(dim=-1).max().item())
    if rmax > 60.0:
        raise RuntimeError(
            f"\U0001f534 {pid} 去质心后锚定原子最远 {rmax:.1f} A —— "
            f"spec 里的坐标多半不是真实空间（coord_space 写错？）")

    smi = ".".join(str(fr.get("smiles", "?")) for fr in frags)
    return {"ref_idx": [], "xyz": xyz, "atype": atype_t, "k": len(atype),
            "smiles": smi, "n_other": n_other, "n_frags": len(frags),
            "frag_sizes": [b - a for a, b in bounds], "frag_bounds": bounds,
            "iface": sorted(set(iface)),
            "spec_src": entry.get("src_id", ""), "spec_pid": pid}


def load_spec(path: str) -> dict:
    with io.open(path, encoding="utf-8") as fh:
        sp = json.load(fh)
    if sp.get("spec_version") != 1:
        raise SystemExit(f"[fatal] spec_version={sp.get('spec_version')!r}，本版只认 1")
    if sp.get("coord_space") != "real":
        raise SystemExit(
            f"[fatal] coord_space={sp.get('coord_space')!r}，本版只认 'real'（真实空间）")
    pk = sp.get("pockets")
    if not isinstance(pk, dict) or not pk:
        raise SystemExit("[fatal] spec 里没有 pockets，或不是字典")
    print(f"[anchor] 读入锚定规格 {path}  {len(pk)} 个口袋", flush=True)
    return sp


# ════════════════════════ 排斥约束 ════════════════════════

def repel_free_atoms(x: torch.Tensor, mask_l: torch.Tensor, state_idx: torch.Tensor,
                     k: int, r_anchor: torch.Tensor, iface_mask: torch.Tensor,
                     margin: float, iters: int) -> Tuple[torch.Tensor, int, float]:
    """把自由原子沿径向推出锚定原子的成键半径之外。接口锚点不设限。

    返回 (新坐标, 推动次数, 最大位移)。纯几何操作，不消耗随机性（退化方向除外）。
    """
    B, N, _ = x.shape
    dev = x.device
    free = mask_l.clone()
    free[:, :k] = False                                       # 锚定原子自己不推

    r_free = _RCOV.to(dev)[state_idx.clamp(max=N_ATOM_TYPES)]  # (B,N) MASK→碳
    thr = r_free.unsqueeze(-1) + r_anchor.view(1, 1, k) + margin        # (B,N,k)
    thr = thr.masked_fill(iface_mask.view(1, 1, k), -1.0)      # 接口位放行

    n_push, max_disp = 0, 0.0
    for _ in range(max(iters, 1)):
        d = torch.cdist(x, x[:, :k])                           # (B,N,k)
        viol = (thr - d).masked_fill(~free.unsqueeze(-1), -1e9)
        best, jbest = viol.max(-1)                             # (B,N)
        act = best > 0
        if not bool(act.any()):
            break
        aj = torch.gather(x[:, :k], 1, jbest.unsqueeze(-1).expand(B, N, 3))
        vec = x - aj
        nrm = vec.norm(dim=-1, keepdim=True)
        deg = nrm.squeeze(-1) < 1e-8                           # 与锚点重合 → 方向未定义
        if bool(deg.any()):
            vec = torch.where(deg.unsqueeze(-1), torch.randn_like(vec), vec)
            nrm = vec.norm(dim=-1, keepdim=True)
        target = torch.gather(thr, 2, jbest.unsqueeze(-1))     # (B,N,1)
        newx = aj + vec / nrm.clamp_min(1e-8) * target
        disp = (newx - x).norm(dim=-1)
        max_disp = max(max_disp, float((disp * act).max().item()))
        n_push += int(act.sum().item())
        x = torch.where(act.unsqueeze(-1), newx, x)
        x = x * mask_l.unsqueeze(-1).float()
    return x, n_push, max_disp


# ════════════════════════ 锚定采样器 ════════════════════════

@torch.no_grad()
def sample_anchored(model, pocket_b1, Nl_list, n_steps, solver, sigma_init,
                    device, anchor: dict, repel_margin: float = 0.0,
                    repel_iters: int = 3):
    """_sample_absorbing_with_mask 的锚定版。差异以 # ANCHOR / # REPEL 标注。"""
    B, Nl_max = len(Nl_list), max(Nl_list)
    K_a, MASK_IDX = N_ATOM_TYPES, N_ATOM_TYPES
    K_a_in = K_a + 1
    k = anchor["k"]

    if n_steps < 1 or solver not in ("euler", "heun"):
        raise ValueError("n_steps must be positive; solver must be euler or heun")

    if k >= min(Nl_list):
        raise RuntimeError(
            f"🔴 锚定原子数 k={k} >= 最小配体原子数 {min(Nl_list)}，无自由原子可生成")

    pocket = {kk: v.expand(B, *v.shape[1:]).contiguous() for kk, v in pocket_b1.items()}

    mask_l = torch.zeros(B, Nl_max, dtype=torch.bool, device=device)
    for b, n in enumerate(Nl_list):
        mask_l[b, :n] = True
    row_N = mask_l.sum(-1)

    a_xyz = anchor["xyz"].to(device).unsqueeze(0).expand(B, -1, -1).contiguous()
    a_typ = anchor["atype"].to(device).unsqueeze(0).expand(B, -1).contiguous()
    sl = slice(0, k)

    # REPEL 预备
    do_repel = repel_margin > 0.0
    r_anchor = _RCOV.to(device)[anchor["atype"].to(device)]        # (k,)
    iface_mask = torch.zeros(k, dtype=torch.bool, device=device)
    iface_mask[torch.tensor(anchor["iface"], dtype=torch.long, device=device)] = True
    if do_repel and bool(iface_mask.all()):
        raise RuntimeError("🔴 全部锚定原子都是接口位 → 排斥是空操作，配置有误")

    state_idx = torch.full((B, Nl_max), MASK_IDX, dtype=torch.long, device=device)
    state_idx.masked_fill_(~mask_l, 0)
    state_idx[:, sl] = a_typ                          # ANCHOR-1 开局解掩

    x_xyz = torch.randn(B, Nl_max, 3, device=device) * sigma_init
    x_xyz = x_xyz * mask_l.unsqueeze(-1).float()
    x_xyz[:, sl] = a_xyz                              # ANCHOR-2 初值

    lig_pharm = torch.zeros(B, Nl_max, N_PHARM, device=device)
    lig_pharm[..., -1] = 1.0

    dt = 1.0 / n_steps
    last_bond, n_unmask_events, first_unmask_step = None, 0, None
    n_push_tot, max_push_disp, n_steps_pushed = 0, 0.0, 0

    for i in range(n_steps):
        t, t_next = i / n_steps, min(i / n_steps + dt, 1.0)
        t_vec = torch.full((B,), t, device=device)
        ligand_t = {"xyz": x_xyz,
                    "atom_type": F.one_hot(state_idx, K_a_in).float(),
                    "pharm": lig_pharm, "mask": mask_l}

        v_pred, p_atype, p_bond, _ = model(ligand_t, pocket, t_vec)
        last_bond = p_bond

        if solver == "heun":
            x_mid = x_xyz + dt * v_pred
            x_mid = x_mid * mask_l.unsqueeze(-1).float()
            x_mid[:, sl] = a_xyz  # 两次速度评估都必须看到同一组固定锚
            v_mid, _, _, _ = model({**ligand_t, "xyz": x_mid}, pocket,
                                   torch.full((B,), t_next, device=device))
            x_xyz = x_xyz + dt * 0.5 * (v_pred + v_mid)
        else:
            x_xyz = x_xyz + dt * v_pred
        x_xyz = x_xyz * mask_l.unsqueeze(-1).float()
        x_xyz[:, sl] = a_xyz                          # ANCHOR-3 每步硬覆盖

        if do_repel:                                  # REPEL 每步都做，含最后一步
            x_xyz, npush, mdisp = repel_free_atoms(
                x_xyz, mask_l, state_idx, k, r_anchor, iface_mask,
                repel_margin, repel_iters)
            x_xyz[:, sl] = a_xyz                      # 排斥不得动锚点（双保险）
            if npush:
                n_push_tot += npush
                n_steps_pushed += 1
                max_push_disp = max(max_push_disp, mdisp)

        # ANCHOR-4 解掩调度扣掉 k
        target_unmasked = (t_next * (row_N - k).float()).round().long() + k
        is_masked = (state_idx == MASK_IDX) & mask_l
        n_to_unmask = (target_unmasked - (row_N - is_masked.sum(-1))).clamp(min=0)

        if bool((n_to_unmask > 0).any()):
            prob = F.softmax(p_atype.float(), dim=-1)
            max_conf, pred_idx = prob.max(-1)
            score = max_conf.masked_fill(~is_masked, float("-inf"))
            k_max = int(n_to_unmask.max().item())
            top_conf, top_pos = score.topk(k_max, dim=-1)
            picked = pred_idx.gather(-1, top_pos)
            col = torch.arange(k_max, device=device).unsqueeze(0).expand(B, -1)
            keep = (col < n_to_unmask.unsqueeze(-1)) & torch.isfinite(top_conf)
            if bool(keep.any()):
                bi = torch.arange(B, device=device).unsqueeze(-1).expand(-1, k_max)
                ns = state_idx.clone()
                ns[bi[keep], top_pos[keep]] = picked[keep]
                state_idx = ns
                n_unmask_events += int(keep.sum().item())
                if first_unmask_step is None:
                    first_unmask_step = i

    still = (state_idx == MASK_IDX) & mask_l
    if bool(still.any()):
        ligand_t = {"xyz": x_xyz,
                    "atom_type": F.one_hot(state_idx, K_a_in).float(),
                    "pharm": lig_pharm, "mask": mask_l}
        _, p_atype, p_bond, _ = model(ligand_t, pocket, torch.ones(B, device=device))
        last_bond = p_bond
        state_idx = torch.where(still, F.softmax(p_atype.float(), -1).argmax(-1), state_idx)
    # 正常最后一步也会解掩；不能只在 cleanup 有剩余 MASK 时才做最终排斥。
    if do_repel:
        x_xyz, npush, mdisp = repel_free_atoms(
            x_xyz, mask_l, state_idx, k, r_anchor, iface_mask, repel_margin, repel_iters)
        x_xyz[:, sl] = a_xyz
        if npush:
            n_push_tot += npush; n_steps_pushed += 1
            max_push_disp = max(max_push_disp, mdisp)

    # ── 硬断言：静默失效的唯一防线 ─────────────────────────────────
    if not torch.equal(state_idx[:, sl], a_typ):
        raise RuntimeError("🔴 锚定原子类型在采样中被改写 —— 采样器行为与代码假设不符")
    dmax = float((x_xyz[:, sl] - a_xyz).abs().max().item())
    if dmax != 0.0:
        raise RuntimeError(f"🔴 锚定坐标未被完全覆盖，最大偏差 {dmax:.3e}")
    if not torch.isfinite(x_xyz).all():
        raise RuntimeError("🔴 坐标出现 NaN/Inf（排斥的退化方向分支？）")
    if int((row_N - k).min().item()) > 0:
        if first_unmask_step is None:
            raise RuntimeError("🔴 全程 0 次解掩事件 —— 解掩调度被锚定打死")
        expected_first = next(j for j in range(n_steps) if bool(
            (min(j / n_steps + dt, 1.0) * (row_N - k).float()).round().gt(0).any()))
        if first_unmask_step != expected_first:
            raise RuntimeError(
                f"首次解掩 step={first_unmask_step}，按实际自由原子数应为 {expected_first}")
    if bool(((state_idx == MASK_IDX) & mask_l).any()):
        raise RuntimeError("采样结束仍有 MASK")

    bond_idx = F.softmax(last_bond.float(), -1).argmax(-1)
    bond_idx = torch.minimum(bond_idx, bond_idx.transpose(1, 2))
    diag = torch.eye(Nl_max, dtype=torch.bool, device=device).unsqueeze(0).expand(B, -1, -1)
    bond_idx = bond_idx.masked_fill(diag, 0)

    stats = {"n_push": n_push_tot, "steps_pushed": n_steps_pushed,
              "max_push_disp": round(max_push_disp, 4),
              "first_unmask_step": first_unmask_step,
              "n_free_min": int((row_N - k).min().item())}
    return ([{"xyz": x_xyz[b, :n].cpu(),
              "atom_type": state_idx[b, :n].cpu(),
              "bond_type": bond_idx[b, :n, :n].cpu()} for b, n in enumerate(Nl_list)],
            stats)


# ════════════════════════ patch ════════════════════════

def install(anchor_which: str, anchor_min_atoms: int, strip_h: bool,
            repel_margin: float, repel_iters: int,
            anchor_max_atoms: int = 0, anchor_n_frags: int = 1,
            use_spec: bool = False):
    orig_build = RB.build_pocket_batch_from_pdb

    def build_patched(pdb_path, ref_mol, *a, **kw):
        global _ANCHOR
        _ANCHOR = None      # 🔴 先清空：构锚失败会被上游 continue 跳过，
                            #    不清空则下一个口袋可能用上一个口袋的陈旧锚。
        pocket_b1, ref_centroid = orig_build(pdb_path, ref_mol, *a, **kw)
        if use_spec:
            pid = pocket_id_from_path(pdb_path)
            entry = _SPEC["pockets"].get(pid)
            if entry is None:
                raise RuntimeError(
                    f"\U0001f534 spec 里没有口袋 {pid} —— 跳过该口袋"
                    f"（spec 共 {len(_SPEC['pockets'])} 个）")
            _ANCHOR = build_anchor_from_spec(entry, ref_centroid, pid)
        else:
            m = Chem.RemoveHs(Chem.Mol(ref_mol)) if strip_h else ref_mol
            _ANCHOR = build_anchor(m, ref_centroid, anchor_min_atoms, anchor_which,
                                   anchor_max_atoms, anchor_n_frags)
        print(f"  [anchor] k={_ANCHOR['k']}  n_frags={_ANCHOR['n_frags']}"
              f"  sizes={_ANCHOR['frag_sizes']}  iface={_ANCHOR['iface']}  "
              f"frag={_ANCHOR['smiles'] or '?'}"
              + (f"  ⚠ {_ANCHOR['n_other']} 个元素落入 Other" if _ANCHOR["n_other"] else ""),
              flush=True)
        _STATS.append({"pdb": str(pdb_path), "k": _ANCHOR["k"],
                       "n_frags": _ANCHOR["n_frags"], "frag_sizes": _ANCHOR["frag_sizes"],
                       "from_spec": bool(use_spec),
                       "spec_src": _ANCHOR.get("spec_src", ""),
                       "iface": _ANCHOR["iface"],
                       "smiles": _ANCHOR["smiles"], "ref_idx": _ANCHOR["ref_idx"],
                       "push": 0, "steps_pushed": 0, "max_push_disp": 0.0, "n_batches": 0})
        return pocket_b1, ref_centroid

    def sample_patched(model, fm, pocket_b1, Nl_list, n_steps, solver,
                       sigma_init, device, traj_cfg=None):
        if _ANCHOR is None:
            raise RuntimeError("🔴 sample_for_pocket 在锚未就位时被调用")
        if fm.atype_mode != "absorbing":
            raise RuntimeError(f"🔴 锚定采样器只支持 absorbing，当前 {fm.atype_mode}")
        if traj_cfg is not None:
            print("  [anchor] ⚠ 锚定采样器不支持轨迹导出，traj_cfg 被忽略", flush=True)
        out, st = sample_anchored(model, pocket_b1, Nl_list, n_steps, solver,
                                  sigma_init, device, _ANCHOR,
                                  repel_margin, repel_iters)
        if _STATS:
            s = _STATS[-1]
            s["push"] += st["n_push"]; s["steps_pushed"] += st["steps_pushed"]
            s["max_push_disp"] = max(s["max_push_disp"], st["max_push_disp"])
            s["n_batches"] += 1
        return out

    RB.build_pocket_batch_from_pdb = build_patched
    RB.sample_for_pocket = sample_patched
    print(f"[anchor] 已 patch build_pocket_batch_from_pdb / sample_for_pocket"
          f"  repel_margin={repel_margin} iters={repel_iters}", flush=True)


# ════════════════════════ 入口 ════════════════════════

def _pop_flags(argv):
    """摘掉 --anchor_* / --repel_* —— RB.get_args() 用 parse_args()，遇未知参数 exit(2)。"""
    which, min_atoms, strip_h = "largest", 5, True
    margin, iters, rest, i = 0.0, 3, [], 0
    max_atoms, n_frags, spec_path = 0, 1, ""
    seen_brics = set()
    NEED = {"--anchor_which", "--anchor_min_atoms", "--repel_margin", "--repel_iters",
            "--anchor_max_atoms", "--anchor_n_frags", "--anchor_spec"}
    BRICS_ONLY = {"--anchor_which", "--anchor_min_atoms",
                  "--anchor_max_atoms", "--anchor_n_frags"}
    while i < len(argv):
        a = argv[i]
        base = a.split("=", 1)[0]
        if base in NEED:
            if "=" in a:
                val, step = a.split("=", 1)[1], 1
            else:
                if i + 1 >= len(argv):
                    raise SystemExit(f"[fatal] {base} 后面没跟值")
                val, step = argv[i + 1], 2
            if base in BRICS_ONLY:
                seen_brics.add(base)
            if base == "--anchor_spec":
                spec_path = val
            elif base == "--anchor_which":
                which = val
            elif base == "--anchor_min_atoms":
                min_atoms = int(val)
            elif base == "--anchor_max_atoms":
                max_atoms = int(val)
            elif base == "--anchor_n_frags":
                n_frags = int(val)
            elif base == "--repel_margin":
                margin = float(val)
            else:
                iters = int(val)
            i += step
        elif a == "--anchor_keep_h":
            strip_h, i = False, i + 1
        else:
            rest.append(a); i += 1
    if which not in ("largest", "smallest"):
        raise SystemExit(f"[fatal] --anchor_which={which!r} 只能是 largest / smallest")
    if margin < 0:
        raise SystemExit("[fatal] --repel_margin 不能为负")
    if iters < 1:
        raise SystemExit("[fatal] --repel_iters 至少为 1")
    if max_atoms < 0:
        raise SystemExit("[fatal] --anchor_max_atoms 不能为负（0 = 不限）")
    if max_atoms and max_atoms < min_atoms:
        raise SystemExit(
            f"[fatal] --anchor_max_atoms={max_atoms} < --anchor_min_atoms={min_atoms}，无片段可选")
    if n_frags < 1:
        raise SystemExit("[fatal] --anchor_n_frags 至少为 1")
    if spec_path and seen_brics:
        raise SystemExit(
            f"[fatal] --anchor_spec 与 {sorted(seen_brics)} 互斥：传了 spec 就不做 BRICS 构锚，"
            f"那几个参数不会生效。删掉它们，或改用 BRICS 路径。")
    if spec_path and not os.path.isfile(spec_path):
        raise SystemExit(f"[fatal] --anchor_spec 指向的文件不存在：{spec_path}")
    return which, min_atoms, strip_h, margin, iters, max_atoms, n_frags, spec_path, rest


def _arg_of(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def main():
    (which, min_atoms, strip_h, margin, iters, max_atoms, n_frags,
     spec_path, rest) = _pop_flags(sys.argv[1:])

    if "-h" in rest or "--help" in rest:
        print(__doc__)
        sys.argv = [sys.argv[0]] + rest
        RB.main()
        return

    out_dir = _arg_of(rest, "--output_dir")
    if not out_dir:
        raise SystemExit(
            "[fatal] 必须显式传 --output_dir。run_benchmark 默认 None 会造带时间戳的\n"
            "        目录，ANCHOR_MODE.json 落不进真正的结果目录，事后分不清哪批是锚定产出。")
    os.makedirs(out_dir, exist_ok=True)
    spec = {"anchor_source": "ref_brics", "anchor_which": which,
            "anchor_min_atoms": min_atoms, "strip_h": strip_h,
            "repel_margin": margin, "repel_iters": iters,
            "anchor_max_atoms": max_atoms, "anchor_n_frags": n_frags,
            "anchor_spec": os.path.basename(spec_path) if spec_path else "",
            "anchor_spec_md5": (
                hashlib.md5(open(spec_path, "rb").read()).hexdigest()
                if spec_path else "")}
    if spec_path:
        spec["anchor_source"] = "external_spec"

    # 🔴 串目录守卫（坑 #2 同款：一个目录混着两套配置的产物，全程不报错）
    marker = os.path.join(out_dir, "ANCHOR_MODE.json")
    if os.path.exists(marker):
        try:
            prev = json.load(open(marker, encoding="utf-8"))
        except Exception:
            prev = None
        if prev is not None:
            diff = {kk: (prev.get(kk), spec[kk]) for kk in spec if prev.get(kk) != spec[kk]}
            if diff:
                raise SystemExit(
                    f"[fatal] {out_dir} 已是另一套锚定配置的输出目录，改了 {diff}。\n"
                    f"        混在同一目录会让两套配置的分子进同一张 results_summary，"
                    f"且不报任何错。换个 --output_dir。")
    with open(marker, "w", encoding="utf-8") as fh:
        json.dump({**spec, "argv": sys.argv}, fh, ensure_ascii=False, indent=2)

    global _SPEC
    if spec_path:
        _SPEC = load_spec(spec_path)
    install(which, min_atoms, strip_h, margin, iters, max_atoms, n_frags,
            use_spec=bool(spec_path))
    sys.argv = [sys.argv[0]] + rest
    try:
        RB.main()
    finally:
        with open(os.path.join(out_dir, "anchor_report.json"), "w", encoding="utf-8") as fh:
            json.dump(_STATS, fh, ensure_ascii=False, indent=2)
        tot = sum(s["push"] for s in _STATS)
        print(f"[anchor] 锚定台账（{len(_STATS)} 个口袋，累计推动 {tot} 次）"
              f"→ {out_dir}/anchor_report.json", flush=True)


if __name__ == "__main__":
    main()
