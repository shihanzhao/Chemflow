#!/usr/bin/env bash
# =============================================================================
# 化学先验消融 v2 —— **对齐当前交付配置**（2026-08-29）
#
#   withChem : 原 ckpt
#   noChem   : alpha_pharm 置零的 ckpt（ablate_chemprior.py --mode pharm）
#   两臂**只差化学先验这一个东西**，其余参数逐字相同。
#
# 与旧 eval_chemprior_ablation_gated.sh 的差别（旧版已不代表交付模型）
# -----------------------------------------------------------------
#   旧版：--druglike_gate --require_aromatic 1 --max_alerts 0     （老门）
#         --n_atoms_mode gt                                       （抄参考配体）
#         TARGET_VALID=50
#   本版：--druglike_gate --require_rings 1 --require_aromatic 0 --max_alerts 2
#         --gate_max_tier 3                                       （新门 A+C）
#         --n_atoms_mode pocket --n_atoms_prior ... --n_atoms_min 6 --n_atoms_max 60
#         TARGET_VALID=100                                        （主表口径）
#   ⚠ **药性门是模型不可缺的一环，两臂都带门。** 本项目不存在也不评估无门配置。
#
# ⚠⚠ 解读结果前必须先知道（inspect_chemprior.py 实测，2026-08-22）
# ----------------------------------------------------------------
# `flow_v2_spindr_10A` 的 sqrt(Σ|alpha_pharm|²) = **2.570**，
# 而当年测出 +6.4% 的 clean-700k 是 **12.229** —— **药效团先验的开关强度弱了约 4.8×**
# （同期 alpha_dist = 41.427，距离先验强 16×；|M − M₀| = 1.7~4.1 说明 7×7 矩阵确实被学到了，
#  小的是 α 这个门）。
# **所以若 Δ 很小，第一嫌疑人是"这个 ckpt 本来就没怎么用药效团先验"，
#   而不是"别的模块吸收了它的贡献"。两个原因给出同一个观测，不做区分就下结论是过度归因。**
# 要区分需要再加一臂（同门变 ckpt：clean-700k 也跑一次）。先看这一轮的量级再决定。
#
# ⚠ ablate_chemprior.py 的匹配规则是给老模型写的：
#   `endswith("alpha_pharm") and ("chem_self"|"chem_cross" in k)`。
#   若命名对不上，它会**一个张量都不置零、静默产出与原模型完全相同的 noChem**，
#   最终 Δ≈0 看起来像正常阴性结果，实则是 bug。下面有硬断言（置零数必须 >0）。
#   2026-08-22 已用 inspect_chemprior.py 实测命名对得上，此风险已排除，但断言保留。
#
# 用法
# ----
#   bash run_chemprior_ablation_v2.sh            # 启动两臂（各一张卡），立刻返回
#   bash run_chemprior_ablation_v2.sh status
#   bash run_chemprior_ablation_v2.sh report     # 两臂都跑完后出配对表
#   bash run_chemprior_ablation_v2.sh stop       # 停掉（先杀子进程再杀外壳）
#   GPUS=2,3 bash run_chemprior_ablation_v2.sh   # 手工指派卡
#   PILOT=20 bash run_chemprior_ablation_v2.sh   # 先跑前 20 个口袋看量级
#   GATE=old bash run_chemprior_ablation_v2.sh   # 老门（arom>=1 & alerts=0，无退避）
#   NATOMS=pocket bash run_chemprior_ablation_v2.sh
#   ⚠ 消融必须跑在**交付配置**上。GATE/NATOMS 组合不同 → 输出目录不同，互不覆盖。
#
# ⚠ 跑的期间不要 scp 覆盖本文件（worker 是 `bash "$0" __worker`，bash 增量读脚本）。
# =============================================================================
set -euo pipefail

# ⚠ $0 必须绝对化：下面造 noChem 那一步会 cd 到 $CODE，之后再用相对的 $0 去
#   `bash "$0" __worker` 就会报 "No such file or directory"，而且**第一次跑必然触发**
#   （noChem 还不存在 → 一定会进那个分支）。2026-08-29 在桩环境里实测到。
SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

PILOT=${PILOT:-0}                  # >0 = 只跑前 N 个口袋；0 = 全量 93
TARGET_VALID=${TARGET_VALID:-100}  # 主表口径

# ---- 两个配置开关：消融必须跑在**交付配置**上，所以门和原子数模式都要能选 ----
GATE=${GATE:-new}        # new = ring>=1 & arom>=0 & alerts<=2，退避到档 3
                         # old = arom>=1 & alerts=0，**无退避**
                         #   ⚠ 只有"门"这三个参数与历史 eval_chemprior_ablation_gated.sh
                         #     逐字一致（该脚本没传 --require_rings / --gate_max_tier，
                         #     两者默认都是 0，这里显式写 0 属等价）。
                         #     **其余三处本脚本故意与历史不同，不要说成"复刻"**：
                         #       target_valid 50 → 100（主表口径）
                         #       n_atoms_min/max 默认 8/48 → 显式 6/60
                         #         （默认会静默夹掉 4 个口袋，FKB1A 57→48 等）
                         #       20 口袋试点 → 全量 93
NATOMS=${NATOMS:-gt}     # gt = 抄参考配体原子数；pocket = p(N_L|N_P) 先验
                         # ⚠ 默认改成 gt：2026-08-29 定主表用 gt
                         #   （SE 2172 vs pocket 14110，93 口袋同规模实测差 6.5×）
case "$GATE" in
  new) GATE_ARGS="--require_rings 1 --require_aromatic 0 --max_alerts 2 --gate_max_tier ${GATE_MAX_TIER:-3}" ;;
  old) GATE_ARGS="--require_aromatic 1 --max_alerts 0 --gate_max_tier ${GATE_MAX_TIER:-0}" ;;
  *)   echo "!!! GATE 只能是 new 或 old，收到：$GATE"; exit 2 ;;
esac
case "$NATOMS" in
  gt)     NATOMS_ARGS="--n_atoms_mode gt" ;;
  pocket) NATOMS_ARGS="__POCKET__" ;;
  *)      echo "!!! NATOMS 只能是 gt 或 pocket，收到：$NATOMS"; exit 2 ;;
esac
GPU_POOL=${GPU_POOL:-2,3,4,5,6,7,0,1}
FREE_MB=${FREE_MB:-500}

CKPT=${CKPT:-/nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt}
BENCH=${BENCH:-/nvme/zhaosh/benchmark}
PRIOR=${PRIOR:-/nvme/zhaosh/data/natoms_prior_cd.npz}
CODE=${CODE:-/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training}
RUNS=${RUNS:-/nvme/zhaosh/runs}
CONDA_SH=${CONDA_SH:-/nvme/zhaosh/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/nvme/zhaosh/conda_envs/covagen}

[[ "$NATOMS_ARGS" == "__POCKET__" ]] && NATOMS_ARGS="--n_atoms_mode pocket --n_atoms_prior $PRIOR"

# 目录名带上配置，不同组合互不覆盖。
# ⚠ 历史遗留：2026-08-29 先跑完的那轮（新门 + pocket）在旧名字
#   $RUNS/chemprior_abl_v2_full93 下，没有按新命名。要归位就 mv 成
#   chemprior_abl_newgate_pocket_full93，不 mv 也不影响它已有的结果。
SUF=$([[ "$PILOT" -gt 0 ]] && echo "pilot${PILOT}" || echo "full93")
OUT=$RUNS/chemprior_abl_${GATE}gate_${NATOMS}_${SUF}
LIMIT=$([[ "$PILOT" -gt 0 ]] && echo "--limit_pockets $PILOT" || echo "")

# 兼容 2026-08-29 那轮：它跑在加开关之前，落在旧名字 chemprior_abl_v2_full93 下
# （配置 = 新门 + pocket + 全量）。不做这个回退的话，换脚本之后 report/status
# 找不到它 —— 而它已经跑完了，重跑要再烧十几个小时。
LEGACY=$RUNS/chemprior_abl_v2_full93
if [[ "$GATE" == "new" && "$NATOMS" == "pocket" && "$PILOT" -eq 0 \
      && ! -d "$OUT" && -d "$LEGACY" ]]; then
  echo "### [兼容] 用旧目录 $LEGACY（= 新门 + pocket + 全量，加开关之前跑的）"
  echo "###        想归位就： mv $LEGACY $OUT"
  OUT=$LEGACY
fi
NOCHEM="$OUT/spindr10A_700k_noChem.pt"

activate () {
  [[ -f "$CONDA_SH" ]] || { echo "!!! 找不到 $CONDA_SH"; exit 1; }
  set +u; . "$CONDA_SH"; conda activate "$CONDA_ENV"; set -u
  export PYTHONPATH="$CODE"
  export TMPDIR=${TMPDIR:-/nvme/zhaosh/tmp/}
  mkdir -p "$TMPDIR"
}

# conda env 里的 libnvidia-ml 与驱动不匹配会让 nvidia-smi 报 NVML mismatch、
# 把每张卡都判成占用（2026-08-29 实测）。必须绕开 conda 的 LD_LIBRARY_PATH。
SMI=${SMI:-/usr/bin/nvidia-smi}
[[ -x "$SMI" ]] || SMI=$(command -v nvidia-smi || true)
smi () { env -u LD_LIBRARY_PATH -u LD_PRELOAD "$SMI" "$@"; }
gpu_free () {
  local g=$1 used nproc
  used=$(smi --query-gpu=memory.used --format=csv,noheader,nounits -i "$g" 2>/dev/null) || return 1
  [[ "$used" =~ ^[0-9]+$ ]] || return 1
  nproc=$( (smi --query-compute-apps=pid --format=csv,noheader -i "$g" 2>/dev/null || true) | grep -c . || true)
  [[ "$used" -le "$FREE_MB" && "$nproc" -eq 0 ]]
}

worker () {
  local tag=$1 gpu=$2 ckpt=$3
  echo $$ > "$OUT/$tag.pid"
  activate
  export CUDA_VISIBLE_DEVICES=$gpu
  cd "$CODE"
  echo "=== [$tag] GPU=$gpu GATE=$GATE NATOMS=$NATOMS ckpt=$ckpt tv=$TARGET_VALID $(date '+%F %T')"
  # shellcheck disable=SC2086
  python -m optdiffusion.run_benchmark \
    --ckpt "$ckpt" --benchmark_root "$BENCH" \
    --reconstruct_mode rdkit --pocket_cutoff_A 10.0 \
    --target_valid "$TARGET_VALID" --n_steps 50 --solver heun \
    $NATOMS_ARGS --n_atoms_min 6 --n_atoms_max 60 \
    --druglike_gate $GATE_ARGS \
    --dedup_sampling --early_stop_rounds 15 --max_rounds 200 \
    $LIMIT --output_dir "$OUT/$tag" --seed 42
  echo "=== [$tag] 完成 $(date '+%F %T')"
}

CMD=${1:-start}
case "$CMD" in
  __worker) shift; worker "$@"; exit $? ;;

  status)
    for tag in withChem noChem; do
      pf="$OUT/$tag.pid"; lg="$OUT/$tag.log"; st="未启动"
      if [[ -f "$pf" ]] && kill -0 "$(cat "$pf")" 2>/dev/null; then st="运行中 pid=$(cat "$pf")"
      elif [[ -f "$OUT/$tag/results_summary.csv" ]]; then st="已完成"
      elif [[ -f "$pf" ]]; then st="**已退出但没有 csv —— 看日志**"; fi
      n=$( (find "$OUT/$tag" -mindepth 2 -maxdepth 2 -name generated_mols.sdf 2>/dev/null || true) | wc -l)
      echo "[$tag] $st   已出分子的口袋 $n   日志 $lg"
      [[ -f "$lg" ]] && tail -n 1 "$lg" | sed 's/^/      /'
    done
    exit 0 ;;

  report)
    for tag in withChem noChem; do
      [[ -f "$OUT/$tag/results_summary.csv" ]] || {
        echo "!!! $tag 还没有 results_summary.csv，两臂都跑完再来"; exit 1; }
    done
    activate
    # ⚠ 配对分析的前提是两臂覆盖**同一批口袋**。去掉化学先验可能改变覆盖率，
    #   两边口袋集合不同却做配对 t 检验是无效的。先核对再交给聚合脚本。
    python - "$OUT/withChem/results_summary.csv" "$OUT/noChem/results_summary.csv" <<'CHK'
import csv, sys
def load(p):
    rows = list(csv.DictReader(open(p, encoding="utf-8")))
    allp = {r["pocket_id"] for r in rows if r.get("pocket_id")}
    ok = {r["pocket_id"] for r in rows
          if r.get("pocket_id") and str(r.get("num_valid", "0")).strip() not in ("", "0")}
    return allp, ok
A, Aok = load(sys.argv[1]); B, Bok = load(sys.argv[2])
print(f"[核对] withChem 口袋 {len(A)}（有产出 {len(Aok)}）  "
      f"noChem 口袋 {len(B)}（有产出 {len(Bok)}）")
print(f"[核对] 有产出的交集 {len(Aok & Bok)}；"
      f"只 withChem 有 {sorted(Aok - Bok)[:5]}；只 noChem 有 {sorted(Bok - Aok)[:5]}")
if Aok != Bok:
    print("  ⚠ **两臂有产出的口袋集合不同** —— 配对统计只在交集上才有效。")
    print("    这本身也是一条消融结果：化学先验影响了覆盖率，要单独报，别混进 Δ 里。")
else:
    print("  ✔ 两臂口袋集合一致，可以做配对。")
CHK
    python "$CODE/optdiffusion/agg_chemprior_ablation.py" \
      "$OUT/withChem/results_summary.csv" \
      "$OUT/noChem/results_summary.csv" \
      "$OUT/chemprior_ablation_v2.md"
    echo ""
    echo "完成：$OUT/chemprior_ablation_v2.md"
    echo ""
    echo "判读："
    echo "  * Δ 的**方向和量级**先看，显著性其次（93 个配对口袋，配对 t 有意义）。"
    echo "  * Δ 小 → 第一嫌疑人是 alpha_pharm 本来就弱（2.570 vs clean-700k 的 12.229），"
    echo "    不是'别的模块吸收了先验'。要区分得再拿 clean-700k 同门跑一臂。"
    echo "  * Tanimoto 是次要指标：参考分子质量是额外变量，且我们没拿这批晶体训练。"
    echo "    主指标建议用口袋药效团互补性（tools/pocket_fidelity_stratified.py），"
    echo "    那才是化学先验机制上该影响的东西 —— 两臂的分子都在 $OUT 下，随时可算。"
    exit 0 ;;

  stop)
    # ⚠ 2026-08-29 实测踩过：`pkill -f '...__worker'` **只杀 bash 外壳**，
    #   真正吃显存的 `python -m optdiffusion.run_benchmark` 是它的子进程，
    #   命令行里不含那个匹配串 → 变成孤儿继续跑，而且继续往**同一个输出目录**写，
    #   和后来重起的进程互相覆盖，数据全脏。必须先杀子再杀父。
    for tag in withChem noChem; do
      pf="$OUT/$tag.pid"
      if [[ ! -f "$pf" ]]; then echo "[$tag] 没有 pid 文件，跳过"; continue; fi
      p=$(cat "$pf")
      if kill -0 "$p" 2>/dev/null; then
        ch=$(pgrep -P "$p" 2>/dev/null || true)
        if [[ -n "$ch" ]]; then echo "[$tag] 杀子进程 $ch"; kill $ch 2>/dev/null || true; sleep 2; fi
        kill "$p" 2>/dev/null || true
        echo "[$tag] 已停 pid=$p"
      else
        echo "[$tag] pid=$p 已不在"
      fi
    done
    # 再扫一遍孤儿：pid 文件被后来的启动覆盖之后，上一轮的 python 就认不出来了，
    # 但它的命令行里带着 --output_dir $OUT/...，按这个找既准又不会误伤别的作业。
    orph=""
    for d in /proc/[0-9]*; do
      pp=${d#/proc/}
      cl=$(tr '\0' ' ' < "$d/cmdline" 2>/dev/null) || continue
      if [[ "$cl" == *"optdiffusion.run_benchmark"* && "$cl" == *"$OUT/"* ]]; then
        orph="$orph $pp"
      fi
    done
    if [[ -n "$orph" ]]; then
      echo ""
      echo "[孤儿] 还有进程在写 $OUT ：$orph"
      echo "[孤儿] 这通常是上一轮没停干净（pid 文件被覆盖了）。一并杀掉："
      kill $orph 2>/dev/null || true
      sleep 2
      for pp in $orph; do kill -9 "$pp" 2>/dev/null || true; done
      echo "[孤儿] 已处理"
    fi
    echo ""
    echo "确认卡上干净了： /usr/bin/nvidia-smi --query-compute-apps=pid,used_memory --format=csv"
    echo "⚠ 停掉之后那两个目录里的分子是**半成品**，重跑前先删："
    echo "    rm -rf $OUT/withChem $OUT/noChem      （noChem ckpt 在 $OUT 下，会保留）"
    exit 0 ;;

  start) ;;
  *) echo "用法: bash $SELF [start|status|report|stop]"; exit 2 ;;
esac

# ---------------------------------------------------------------- 启动前检查
activate
echo "### 消融 v2：GATE=$GATE（$GATE_ARGS）  NATOMS=$NATOMS  PILOT=$PILOT  tv=$TARGET_VALID"
echo "### 输出 → $OUT"
H=$(cd "$CODE" && python -m optdiffusion.run_benchmark --help 2>&1 || true)
CHECK_ARGS="require_rings gate_max_tier"
[[ "$NATOMS" == "pocket" ]] && CHECK_ARGS="$CHECK_ARGS n_atoms_prior"
for A in $CHECK_ARGS; do
  grep -q -- "--$A" <<<"$H" || { echo "!!! 致命：--$A 没注册，run_benchmark.py 版本不对"; exit 1; }
done
[[ -f "$CKPT"  ]] || { echo "!!! 找不到 ckpt $CKPT"; exit 1; }
[[ "$NATOMS" != "pocket" || -f "$PRIOR" ]] || { echo "!!! NATOMS=pocket 但找不到先验 $PRIOR"; exit 1; }
[[ -d "$BENCH" ]] || { echo "!!! 找不到 benchmark $BENCH"; exit 1; }
mkdir -p "$OUT"

# 逐臂判断该不该跑。**不要因为一臂已完成就拒绝整次启动** ——
# 两臂各跑数小时，若 noChem 中途崩了而 withChem 已完成，旧写法会逼你把跑完的那臂
# 挪走才能重来，白烧一遍。已完成的臂跳过，只起没完成的。
TODO=()
for tag in withChem noChem; do
  if [[ -f "$OUT/$tag/results_summary.csv" ]]; then
    echo "### [$tag] 已有 results_summary.csv，跳过（要重跑先 mv 走这个目录）"
  else
    if [[ -d "$OUT/$tag" ]]; then
      echo "### [$tag] 目录存在但没有 csv（上次没跑完）→ 整个重跑。"
      echo "###   gated 跑**不能 resume**（gate_tier 会记成 0），是覆盖式重来不是续跑。"
    fi
    TODO+=("$tag")
  fi
done
if [[ ${#TODO[@]} -eq 0 ]]; then
  echo "### 两臂都已完成 —— 直接出表：bash $SELF report"; exit 0
fi
echo "### 本次要跑：${TODO[*]}"

# ---- 造 noChem ckpt，硬断言真的置零了 --------------------------------------
if [[ ! -f "$NOCHEM" ]]; then
  echo "=== 造 noChem ckpt（alpha_pharm 置零）==="
  # 用子 shell 进 $CODE，不改 launcher 自己的 cwd（配合上面的 $SELF 双保险）
  LOG=$(cd "$CODE" && python -m optdiffusion.ablate_chemprior \
        --ckpt "$CKPT" --out "$NOCHEM" --mode pharm)
  echo "$LOG"
  # 不用 grep -oP：某些 grep 没编 PCRE，失败会让 N=0，
  # 于是打出“命名匹配对不上”这个**错误的诊断**并删掉 ckpt。sed 是 POSIX 的。
  N=$(sed -n 's/.*置零 \([0-9][0-9]*\).*/\1/p' <<<"$LOG" | head -1)
  if [[ "${N:-0}" == "0" ]]; then
    echo ""
    echo "!!! 致命：置零了 0 个张量 —— ablate_chemprior.py 的命名匹配对不上这个 ckpt。"
    echo "!!! 这样两臂完全相同，Δ≈0 是**假阴性不是真结果**。"
    echo "!!! 先跑 inspect_chemprior.py 看参数实际叫什么，改匹配规则后再来。"
    rm -f "$NOCHEM"; exit 1
  fi
  echo "=== 已置零 $N 个张量 ✔ ==="
else
  echo "### 复用已有 noChem ckpt：$NOCHEM"
fi

# ---- 选卡 ------------------------------------------------------------------
NEED=${#TODO[@]}
PICK=()
if [[ -n "${GPUS:-}" ]]; then
  IFS=',' read -ra PICK <<< "$GPUS"
  [[ ${#PICK[@]} -eq "$NEED" ]] || { echo "!!! 本次要跑 $NEED 臂，GPUS 给了 ${#PICK[@]} 张"; exit 1; }
  echo "### 手工指定卡：${PICK[*]}（跳过空卡检查）"
else
  echo "### 需要 $NEED 张空卡，从 $GPU_POOL 里挑 …"
  smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
  IFS=',' read -ra CAND <<< "$GPU_POOL"
  for g in "${CAND[@]}"; do
    [[ ${#PICK[@]} -lt "$NEED" ]] || break
    if gpu_free "$g"; then PICK+=("$g"); echo "  GPU $g 空闲 ✔"; else echo "  GPU $g 占用，跳过"; fi
  done
  [[ ${#PICK[@]} -eq "$NEED" ]] || {
    echo "!!! 只找到 ${#PICK[@]} 张空卡，需要 $NEED 张。"
    echo "!!!   若上面报了 NVML mismatch 说明是误判，手工指派：GPUS=2,3 bash $SELF"
    exit 1; }
fi

# ---- 后台启动 --------------------------------------------------------------
SETSID=$(command -v setsid || true)
i=0
for tag in "${TODO[@]}"; do
  if [[ "$tag" == "withChem" ]]; then ck="$CKPT"; else ck="$NOCHEM"; fi
  gpu=${PICK[$i]}; i=$((i+1))
  mkdir -p "$OUT/$tag"; rm -f "$OUT/$tag.pid"
  $SETSID nohup bash "$SELF" __worker "$tag" "$gpu" "$ck" > "$OUT/$tag.log" 2>&1 &
  echo "### [$tag] 已后台启动  GPU=$gpu  日志 $OUT/$tag.log"
done

echo ""; echo -n "### 等 worker 自报 pid "
for _ in $(seq 1 60); do
  ok=1
  for tag in "${TODO[@]}"; do [[ -f "$OUT/$tag.pid" ]] || ok=0; done
  [[ "$ok" -eq 1 ]] && break
  echo -n "."; sleep 1
done
echo ""; sleep 8
echo "### 启动自检"
for tag in "${TODO[@]}"; do
  if [[ -f "$OUT/$tag.pid" ]] && kill -0 "$(cat "$OUT/$tag.pid")" 2>/dev/null; then
    echo "  [$tag] 存活 ✔ pid=$(cat "$OUT/$tag.pid")"
  elif [[ -f "$OUT/$tag/results_summary.csv" ]]; then
    echo "  [$tag] 已完成 ✔"
  else
    echo "  [$tag] **没起来** —— 日志末尾："
    tail -n 15 "$OUT/$tag.log" 2>/dev/null | sed 's/^/      /' || echo "      （没有日志）"
  fi
done

cat <<EOF

后台跑着，可以断 SSH。

  看进度   bash $SELF status
  卡上确认 /usr/bin/nvidia-smi --query-compute-apps=pid,used_memory --format=csv
  出配对表 bash $SELF report        （两臂都完成后）
  全停     bash $SELF stop
           ⚠ 别用 pkill -f '...__worker' —— 那只杀 bash 外壳，
             python 子进程会变孤儿继续跑并继续写同一个输出目录。
EOF
