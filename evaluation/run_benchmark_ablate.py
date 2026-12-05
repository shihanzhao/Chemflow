#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""Benchmark component ablation."""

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
            f"[fatal] --ablate is required; choices: {','.join(ABLATE_MODES)}.")
    if mode not in ABLATE_MODES:
        raise SystemExit(f"[fatal] --ablate={mode!r} 不认识，可选 {ABLATE_MODES}")


    out_dir = _arg_of(rest, "--output_dir")
    if not out_dir:
        raise SystemExit(
            '[fatal] --output_dir is required for component ablation.')

    marker = os.path.join(out_dir, "ABLATE_MODE.json")
    if os.path.exists(marker):
        try:
            prev = json.load(open(marker, encoding="utf-8")).get("ablate")
        except Exception:
            prev = None
        if prev is not None and prev != mode:
            raise SystemExit(
                f'[fatal] Directory {out_dir} uses ablate={prev!r}; requested ablate={mode!r}. Use a separate directory.')
    if not dry:
        os.makedirs(out_dir, exist_ok=True)
        json.dump({"ablate": mode}, open(marker, "w", encoding="utf-8"))


    _orig_load = RB.load_ckpt

    def load_ckpt_ablated(args, device):
        model, train_args = _orig_load(args, device)
        n_layers = len(model.layers)
        rep = apply_ablation(model, mode)
        want = expected_modules(mode, n_layers)


        used_ema = bool(getattr(args, "use_ema", True))
        print(f"\n[ablate] mode={mode}  n_layers={n_layers}  "
              f"命中模块 {rep['n_modules']}/{want}  "
              f"权重={'EMA' if used_ema else 'raw'}", flush=True)

        if rep["n_modules"] != want:
            raise SystemExit(
                f"[fatal] Ablation module count mismatch: expected {want}, found {rep['n_modules']}.")

        if rep["zeroed"]:
            tot = rep["norm_before"]

            top = sorted(rep["zeroed"], key=lambda kv: -kv[1])[:6]
            for name, nrm in top:
                print(f"[ablate]   置零前 ‖{name}‖ = {nrm:.4f}", flush=True)
            print(f"[ablate]   共置零 {len(rep['zeroed'])} 个张量，"
                  f"范数合计 {tot:.4f}", flush=True)
            if tot == 0.0:
                raise SystemExit(
                    '[fatal] All selected tensors were already zero; the ablation has no effect.')

        info = describe(model)
        print(f"[ablate]   params={info['n_params']:,}  modules={info['modules']}\n",
              flush=True)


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
