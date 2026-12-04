#!/usr/bin/env bash
# =============================================================================
# 化学先验消融（narrative C）：withChem vs noChem，全量 benchmark，clean-700k 上重做。
# §1.19 初步 8-pocket 已显示 Tanimoto +13%；此脚本扩到全量取统计意义 + 误差棒，
# 并改在 flow_v2_clean（paper 主 ckpt，无泄漏）上做。RL 无关，独立成立的卖点。
#
# 做法：ablate_chemprior.py 把 clean-700k 的 alpha_pharm 置零 → noChem ckpt；
#       两个 ckpt 在同一组 benchmark 口袋上各采样，比 Tanimoto / 命中率 / 类药性。
# =============================================================================
set -euo pipefail

# ============================ 改这里 =========================================
BENCH_ROOT=/nvme/zhaosh/benchmark              # 93 口袋（含 pockets/ + reference_ligands/）
CLEAN=/nvme/zhaosh/runs/flow_v2_clean/ckpt_00700000.pt
OUT=/nvme/zhaosh/runs/chemprior_ablation_clean
TARGET_VALID=100                               # 每口袋分子数；想快可降到 50
GPU=6                                          # 挑空闲卡（别撞 v3 的 1/2/4/5）
CODE=/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
USE_VINA=0                                     # 化学先验主效应是 Tanimoto，默认不跑 vina（快）。
                                               # 想加结合验证：设 1
VINA=/nvme/zhaosh/vina/vina_1.2.7_linux_x86_64
# ============================================================================

source /nvme/zhaosh/miniconda3/etc/profile.d/conda.sh
conda activate /nvme/zhaosh/conda_envs/covagen
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$CODE
export TMPDIR=/nvme/zhaosh/tmp/
cd "$CODE"
mkdir -p "$OUT"

# 1) 造 noChem ckpt（置零 alpha_pharm）
NOCHEM="$OUT/clean_700k_noChem.pt"
if [[ ! -f "$NOCHEM" ]]; then
  echo "=== 造 noChem ckpt（alpha_pharm=0）==="
  python -m optdiffusion.ablate_chemprior --ckpt "$CLEAN" --out "$NOCHEM" --mode pharm
fi

VINA_ARG=""
[[ "$USE_VINA" == "1" ]] && VINA_ARG="--vina_exe $VINA"

run_one () {   # $1=tag  $2=ckpt
  local tag=$1 ckpt=$2
  if [[ -f "$OUT/$tag/results_summary.csv" ]]; then echo "=== skip $tag ==="; return; fi
  echo "=== 采样+评测 $tag ==="
  python -m optdiffusion.run_benchmark \
    --ckpt "$ckpt" \
    --benchmark_root "$BENCH_ROOT" \
    --reconstruct_mode rdkit \
    --pocket_cutoff_A 6.0 \
    --target_valid "$TARGET_VALID" \
    --n_steps 50 --solver heun \
    $VINA_ARG \
    --output_dir "$OUT/$tag" \
    --seed 42
}

run_one withChem "$CLEAN"
run_one noChem   "$NOCHEM"

echo "=== 聚合（配对对照 + 误差棒 + 配对 t 统计）==="
python "$CODE/optdiffusion/agg_chemprior_ablation.py" "$OUT/withChem/results_summary.csv" "$OUT/noChem/results_summary.csv" "$OUT/chemprior_ablation.md"
echo "完成：$OUT/chemprior_ablation.md"
