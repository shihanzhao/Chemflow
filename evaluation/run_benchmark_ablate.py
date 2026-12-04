#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""三臂消融的采样/评测驱动 —— **纯推理端，不重训**，不改 `run_benchmark.py` 一个字节。

做法：import 生产评测脚本，猴补它命名空间里的 `load_ckpt`，在**权重加载完成之后**
做消融手术，然后原样调用它的 `main()`。采样、门控、去重、打分、出表全部复用生产实现。

用法
----
    cd /nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training

    # 先空跑：只加载 ckpt、打印将被置零的张量范数，不采样（几秒）
    CUDA_VISIBLE_DEVICES=3 python -m optdiffusion.run_benchmark_ablate \\
        --ablate nochem --ablate_dry_run \\
        --ckpt /nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt \\
        --output_dir /nvme/zhaosh/runs/flow_v2_spindr_10A/ablate_nochem \\
        <...其余参数与主表口径逐字相同...>

    # 确认范数不为 0 后，去掉 --ablate_dry_run 正式跑

⚠ `--output_dir` 在这个包装器里是**必填**（`run_benchmark` 自己默认 None → 造带时间戳
  的目录，消融标记写不进去、三臂事后分不清）。
⚠ `--ablate_dry_run` 仍需凑齐 `run_benchmark` 的全部必填参数（它走的是同一个 get_args）。
  空跑会建出 out_dir 但不写 `ABLATE_MODE.json` / `ablate_report.json`。

三臂与对照
----------
    对照   = 主表已有的 `flow_v2_spindr_10A/bench_700k_druglike_v2`（不用重跑）
    nochem / nogeom / noattn = 同一个 ckpt + 同一套参数，只多一个 --ablate

🔴 **四臂必须逐字同参**（门、n_atoms 模式、TARGET_VALID、seed 全一样），
   否则表里的差不是消融造成的。参考 `run_chemprior_ablation_v2.sh` 的交付配置：
   `--druglike_gate --require_rings 1 --require_aromatic 0 --max_alerts 2
    --gate_max_tier 3 --n_atoms_mode pocket --n_atoms_prior ... --pocket_cutoff_A 10.0`

🔴 **补丁点是 `RB.load_ckpt` 而不是 `build_model`。**
   `nochem`/`nogeom` 是把训练好的权重置零；补在 `build_model` 上会被随后的
   `load_state_dict` 原样覆盖回去，消融**完全失效且不报任何错**。
   另外 `run_benchmark.py:97` 是 `from ... import load_ckpt`，名字在导入时就绑进了
   `run_benchmark` 的命名空间 —— 补 `pl_sample_flow_v2.load_ckpt` **没用**，
   必须补 `run_benchmark.load_ckpt`（`main()` 第 1100 行按模块全局查找）。
"""

import json
import os
import sys

from optdiffusion import run_benchmark as RB
from optdiffusion.ablate_modules import (
    ABLATE_MODES,
    apply_ablation,
    describe,
    expected_modules,
)


def _pop_flags(argv):
    """摘掉 --ablate / --ablate_dry_run —— RB.get_args() 用的是 parse_args()，
    见到不认识的参数会直接 exit(2)。"""
    mode, dry, rest, i = None, False, [], 0
    while i < len(argv):
        a = argv[i]
        if a == "--ablate":
            if i + 1 >= len(argv):
                raise SystemExit("[fatal] --ablate 后面没跟值")
            mode, i = argv[i + 1], i + 2
        elif a.startswith("--ablate="):
            mode, i = a.split("=", 1)[1], i + 1
        elif a == "--ablate_dry_run":
            dry, i = True, i + 1
        else:
            rest.append(a)
            i += 1
    return mode, dry, rest


def _arg_of(argv, name):
    for i, a in enumerate(argv):
        if a == name and i + 1 < len(argv):
            return argv[i + 1]
        if a.startswith(name + "="):
            return a.split("=", 1)[1]
    return None


def main():
    argv = sys.argv[1:]
    mode, dry, rest = _pop_flags(argv)

    if "-h" in rest or "--help" in rest:
        print(__doc__)
        sys.argv = [sys.argv[0]] + rest
        RB.main()
        return
    if mode is None:
        raise SystemExit(
            f"[fatal] 必须传 --ablate {{{','.join(ABLATE_MODES)}}}\n"
            f"        （对照臂不用跑这个脚本 —— 主表已有 bench_700k_druglike_v2）")
    if mode not in ABLATE_MODES:
        raise SystemExit(f"[fatal] --ablate={mode!r} 不认识，可选 {ABLATE_MODES}")

    # ── --output_dir 必填 ────────────────────────────────────────────────
    # 🔴 run_benchmark.py:250 的 --output_dir 默认是 None，此时它会自己造一个
    #    **带时间戳**的 benchmark_root/results/run_<ts>/。那样一来：
    #      · 我在这里写的 ABLATE_MODE.json 落不到真正的结果目录 → 防串臂形同虚设；
    #      · 结果目录里没有任何记录说明它是哪一臂产出的，事后无从分辨。
    #    所以这个包装器强制要求显式指定。
    out_dir = _arg_of(rest, "--output_dir")
    if not out_dir:
        raise SystemExit(
            "[fatal] 用这个包装器必须显式传 --output_dir。\n"
            "        run_benchmark 的默认值是 None → 它会造一个带时间戳的目录，\n"
            "        消融标记写不进去，三臂的结果事后分不清谁是谁。\n"
            "        建议：/nvme/zhaosh/runs/flow_v2_spindr_10A/ablate_<mode>/")

    marker = os.path.join(out_dir, "ABLATE_MODE.json")
    if os.path.exists(marker):
        try:
            prev = json.load(open(marker, encoding="utf-8")).get("ablate")
        except Exception:
            prev = None
        if prev is not None and prev != mode:
            raise SystemExit(
                f"[fatal] {out_dir} 已经是 ablate={prev!r} 那一臂的输出目录，"
                f"现在要跑 ablate={mode!r} —— 换个 --output_dir。")
    if not dry:
        os.makedirs(out_dir, exist_ok=True)
        json.dump({"ablate": mode}, open(marker, "w", encoding="utf-8"))

    # ── 猴补 RB.load_ckpt：手术在权重加载**之后** ─────────────────────────
    _orig_load = RB.load_ckpt

    def load_ckpt_ablated(args, device):
        model, train_args = _orig_load(args, device)      # 权重已就位
        n_layers = len(model.layers)
        rep = apply_ablation(model, mode)
        want = expected_modules(mode, n_layers)

        # 🔴 手术必须**不消耗任何随机性**：main() 在 load_ckpt 之前调了
        #    set_seed(args.seed)，四臂要从同一批初始噪声出发才可比。
        #    置零和换 __class__ 都不抽随机数 —— 这条性质不能在以后改动中破坏。
        used_ema = bool(getattr(args, "use_ema", True))
        print(f"\n[ablate] mode={mode}  n_layers={n_layers}  "
              f"命中模块 {rep['n_modules']}/{want}  "
              f"权重={'EMA' if used_ema else 'raw'}", flush=True)

        if rep["n_modules"] != want:
            raise SystemExit(
                f"[fatal] 期望命中 {want} 个模块，实际 {rep['n_modules']} 个。"
                f"\n  0 = 类名/结构匹配失败 → 会**静默产出与对照完全相同的模型**，"
                f"\n      最后 Δ≈0 看起来像正常阴性结果，实则整臂白跑（§9.13 同款坑）。")

        if rep["zeroed"]:
            tot = rep["norm_before"]
            # 按范数从大到小，只打前 6 条 + 合计
            top = sorted(rep["zeroed"], key=lambda kv: -kv[1])[:6]
            for name, nrm in top:
                print(f"[ablate]   置零前 ‖{name}‖ = {nrm:.4f}", flush=True)
            print(f"[ablate]   共置零 {len(rep['zeroed'])} 个张量，"
                  f"范数合计 {tot:.4f}", flush=True)
            if tot == 0.0:
                raise SystemExit(
                    "[fatal] 被置零的张量**本来就全是零** —— 这个消融是空操作。"
                    "\n  velocity_field_v2.py 里 alpha_pharm/alpha_dist/phi_* 末层都是零初始化，"
                    "\n  所以这多半是 ckpt 加载错了（拿到未训练权重）。"
                    "\n  参考值：flow_v2_spindr_10A 的 ‖alpha_pharm‖=2.570、‖alpha_dist‖=41.427。")

        info = describe(model)
        print(f"[ablate]   params={info['n_params']:,}  modules={info['modules']}\n",
              flush=True)

        # 落盘 —— stdout 会滚过去，而这些范数是"消融确实生效"的唯一证据。
        if not dry:
            with open(os.path.join(out_dir, "ablate_report.json"),
                      "w", encoding="utf-8") as fh:
                json.dump({
                    "ablate": mode,
                    "ckpt": getattr(args, "ckpt", None),
                    "weights": "ema" if used_ema else "raw",
                    "n_layers": n_layers,
                    "n_modules": rep["n_modules"],
                    "n_modules_expected": want,
                    "n_params": info["n_params"],
                    "modules": info["modules"],
                    "norm_before_total": rep["norm_before"],
                    "zeroed": [{"name": k, "norm_before": v} for k, v in rep["zeroed"]],
                }, fh, ensure_ascii=False, indent=2)

        if dry:
            raise SystemExit("[ablate] --ablate_dry_run：已验完，不采样，退出。")
        return model, train_args

    RB.load_ckpt = load_ckpt_ablated
    sys.argv = [sys.argv[0]] + rest
    RB.main()


if __name__ == "__main__":
    main()
