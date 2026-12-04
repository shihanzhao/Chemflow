#!/usr/bin/env bash


set -euo pipefail


SELF="$(cd "$(dirname "$0")" && pwd)/$(basename "$0")"

PILOT=${PILOT:-0}
TARGET_VALID=${TARGET_VALID:-100}


GATE=${GATE:-new}


NATOMS=${NATOMS:-gt}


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


SUF=$([[ "$PILOT" -gt 0 ]] && echo "pilot${PILOT}" || echo "full93")
OUT=$RUNS/chemprior_abl_${GATE}gate_${NATOMS}_${SUF}
LIMIT=$([[ "$PILOT" -gt 0 ]] && echo "--limit_pockets $PILOT" || echo "")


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


if [[ ! -f "$NOCHEM" ]]; then
  echo "=== 造 noChem ckpt（alpha_pharm 置零）==="

  LOG=$(cd "$CODE" && python -m optdiffusion.ablate_chemprior \
        --ckpt "$CKPT" --out "$NOCHEM" --mode pharm)
  echo "$LOG"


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
