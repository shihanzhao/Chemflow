#!/usr/bin/env bash


set -euo pipefail


BENCH_ROOT=/nvme/zhaosh/benchmark
CLEAN=/nvme/zhaosh/runs/flow_v2_clean/ckpt_00700000.pt
OUT=/nvme/zhaosh/runs/chemprior_ablation_clean
TARGET_VALID=100
GPU=6
CODE=/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
USE_VINA=0

VINA=/nvme/zhaosh/vina/vina_1.2.7_linux_x86_64


source /nvme/zhaosh/miniconda3/etc/profile.d/conda.sh
conda activate /nvme/zhaosh/conda_envs/covagen
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$CODE
export TMPDIR=/nvme/zhaosh/tmp/
cd "$CODE"
mkdir -p "$OUT"


NOCHEM="$OUT/clean_700k_noChem.pt"
if [[ ! -f "$NOCHEM" ]]; then
  echo "=== 造 noChem ckpt（alpha_pharm=0）==="
  python -m optdiffusion.ablate_chemprior --ckpt "$CLEAN" --out "$NOCHEM" --mode pharm
fi

VINA_ARG=""
[[ "$USE_VINA" == "1" ]] && VINA_ARG="--vina_exe $VINA"

run_one () {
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
