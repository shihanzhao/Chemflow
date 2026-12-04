#!/usr/bin/env bash


set -euo pipefail


BENCH_ROOT=/nvme/zhaosh/benchmark
CKPT=/nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt
PILOT_POCKETS=20


TARGET_VALID=50
GPU=${GPU:-3}


CODE=/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
USE_VINA=0

VINA=/nvme/zhaosh/vina/vina_1.2.7_linux_x86_64


source /nvme/zhaosh/miniconda3/etc/profile.d/conda.sh
conda activate /nvme/zhaosh/conda_envs/covagen
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$CODE
export TMPDIR=/nvme/zhaosh/tmp/
cd "$CODE"


if [[ "$PILOT_POCKETS" -gt 0 ]]; then
  OUT=/nvme/zhaosh/runs/chemprior_ablation_gated_10A_pilot${PILOT_POCKETS}
  LIMIT_ARG="--limit_pockets $PILOT_POCKETS"
  echo "### 试点模式：只跑前 $PILOT_POCKETS 个口袋 → $OUT"
  echo "### 试点 n 太小、出不了统计显著性，只看 Δ 的量级"
else
  OUT=/nvme/zhaosh/runs/chemprior_ablation_gated_10A
  LIMIT_ARG=""
  echo "### 全量模式：93 口袋 → $OUT"
fi
mkdir -p "$OUT"


NOCHEM="$OUT/spindr10A_700k_noChem.pt"
if [[ ! -f "$NOCHEM" ]]; then
  echo "=== 造 noChem ckpt（alpha_pharm=0）==="
  LOG=$(python -m optdiffusion.ablate_chemprior --ckpt "$CKPT" --out "$NOCHEM" --mode pharm)
  echo "$LOG"
  N=$(echo "$LOG" | grep -oP '置零 \K[0-9]+' || echo 0)
  if [[ "$N" == "0" ]]; then
    echo ""
    echo "!!! 致命：置零了 0 个张量 —— ablate_chemprior.py 的命名匹配对不上这个 ckpt。"
    echo "!!! 这样跑出来的 noChem 和 withChem 完全相同，Δ≈0 是假阴性，不是真结果。"
    echo "!!! 先跑 inspect_chemprior.py 看参数实际叫什么，改匹配规则后再来。"
    rm -f "$NOCHEM"
    exit 1
  fi
  echo "=== 已置零 $N 个张量 ==="
fi

VINA_ARG=""
[[ "$USE_VINA" == "1" ]] && VINA_ARG="--vina_exe $VINA"


run_one () {
  local tag=$1 ckpt=$2
  if [[ -f "$OUT/$tag/results_summary.csv" ]]; then echo "=== skip $tag（已有结果）==="; return; fi
  echo "=== 采样+评测 $tag ==="
  python -m optdiffusion.run_benchmark \
    --ckpt "$ckpt" \
    --benchmark_root "$BENCH_ROOT" \
    --reconstruct_mode rdkit \
    --pocket_cutoff_A 10.0 \
    --target_valid "$TARGET_VALID" \
    --n_steps 50 --solver heun \
    --n_atoms_mode gt \
    --druglike_gate --require_aromatic 1 --max_alerts 0 \
    --dedup_sampling --early_stop_rounds 15 --max_rounds 200 \
    $LIMIT_ARG \
    $VINA_ARG \
    --output_dir "$OUT/$tag" \
    --seed 42
}

run_one withChem_gated "$CKPT"
run_one noChem_gated   "$NOCHEM"


echo "=== 聚合（逐口袋配对 + 配对 t）==="
python "$CODE/optdiffusion/agg_chemprior_ablation.py" \
  "$OUT/withChem_gated/results_summary.csv" \
  "$OUT/noChem_gated/results_summary.csv" \
  "$OUT/chemprior_ablation_gated.md"

echo ""
echo "完成：$OUT/chemprior_ablation_gated.md"
echo "对照 §1.29 的门前结果（clean-700k / 6Å / 无门）："
echo "  Tanimoto 0.338 vs 0.318, Δ=+0.020 (+6.4%), 配对 t=6.56, 75/93 口袋更优"
echo "若门后 Δ 明显缩水 → 门与先验功能重叠，措辞需调整（见脚本开头注释）。"
