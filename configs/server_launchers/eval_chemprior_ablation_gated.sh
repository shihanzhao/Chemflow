#!/usr/bin/env bash
# =============================================================================
# 化学先验消融 —— **门控 + 10Å 版**（2026-08-19）
#
# 为什么要重跑：老的 eval_chemprior_ablation.sh（§1.29，2026-06-10）跑的是
#   ckpt = /nvme/zhaosh/runs/flow_v2_clean/ckpt_00700000.pt
#   --pocket_cutoff_A 6.0
#   无药性门（门是 2026-08 才做的，那时还不存在）
# 而论文交付的 ChemFlow 是 **flow_v2_spindr_10A + 10Å + 药性门**。
# 三处都不一致 → 老消融描述的不是论文里的那个模型。本脚本全部对齐：
#   ① ckpt 换成 flow_v2_spindr_10A/final_step_00700000.pt
#   ② --pocket_cutoff_A 10.0（§9 铁律，训练/推理必须同口径）
#   ③ 两臂都开 --druglike_gate（+ dedup/early_stop，与生产版逐项一致）
#
# ⚠ 还要回答一个真问题：门（芳香环≥1 且 QED警报=0）和化学先验（药效团类型相容性）
#   **都在往"更像药"的方向推**，可能功能重叠。若门后 Tanimoto 增益缩水，说明先验的
#   贡献部分被门吸收了 —— 这个结果自己先知道，好过被审稿人问出来。
#
# ⚠⚠ ablate_chemprior.py 的匹配规则是 `endswith(alpha_pharm) and (chem_self|chem_cross in k)`，
#   是给**老模型**写的。若 SPINDR-10A 模块命名变了，它会**一个张量都不置零、静默产出
#   与原模型相同的 "noChem"**，最终得到 Δ≈0 —— 看起来像正常的阴性结果，实则是 bug。
#   所以第 1 步**必须**确认打印的"置零 N 张量" N>0，脚本里已加硬断言。
# =============================================================================
set -euo pipefail

# ============================ 改这里 =========================================
BENCH_ROOT=/nvme/zhaosh/benchmark
CKPT=/nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt   # ★ 论文主 ckpt
PILOT_POCKETS=20       # ★ >0 = 试点模式，只跑前 N 个口袋（快，看效应量级）
                       #   0  = 全量 93 口袋（出统计显著性，慢）
                       #   试点和全量写到不同目录，互不覆盖
TARGET_VALID=50        # 与 §1.29 老消融同口径（那次也是 50）；想更稳可提到 100，时间翻倍
GPU=${GPU:-3}          # 挑空闲卡。可命令行临时覆盖，不必改文件：GPU=4 bash 本脚本
                       # 选卡前先 nvidia-smi：只认「显存占用几乎为 0（~14MiB，那是 Xorg）」的卡。
                       # 显存被占但 Util 0% 的卡**不算空**——那是别人跑完没退或正在等 IO，
                       # 挤上去要么 OOM 要么互相拖慢。
CODE=/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training
USE_VINA=0             # 1 = 顺带跑 Vina。§1.19 待办②"两 ckpt 跑 Vina 验证结合"至今没做，
                       # 想一次补齐就设 1（会慢很多）
VINA=/nvme/zhaosh/vina/vina_1.2.7_linux_x86_64
# ============================================================================

source /nvme/zhaosh/miniconda3/etc/profile.d/conda.sh
conda activate /nvme/zhaosh/conda_envs/covagen
export CUDA_VISIBLE_DEVICES=$GPU
export PYTHONPATH=$CODE
export TMPDIR=/nvme/zhaosh/tmp/
cd "$CODE"

# 试点与全量分目录，避免半量结果被当成全量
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

# ---- 1) 造 noChem ckpt，并硬断言真的置零了 --------------------------------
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

# ---- 2) 两臂各跑一次全量采样（门全开，参数与生产版逐项一致）---------------
run_one () {   # $1=tag  $2=ckpt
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

# ---- 3) 配对聚合 ----------------------------------------------------------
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
