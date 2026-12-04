#!/usr/bin/env bash


set -euo pipefail

TARGET_VALID=${TARGET_VALID:-100}
NSHARD=${NSHARD:-2}
GPU_POOL=${GPU_POOL:-2,3,4,5,6,7,0,1}
FREE_MB=${FREE_MB:-500}
GATE_MAX_TIER=${GATE_MAX_TIER:-3}
ONLY=${ONLY:-both}

CKPT=${CKPT:-/nvme/zhaosh/runs/flow_v2_spindr_10A/final_step_00700000.pt}
BENCH=${BENCH:-/nvme/zhaosh/benchmark}
PRIOR=${PRIOR:-/nvme/zhaosh/data/natoms_prior_cd.npz}
CODE=${CODE:-/nvme/zhaosh/code/CovaGen-main/CovaGen_uncond_cond/training}
RUNS=${RUNS:-/nvme/zhaosh/runs}
CONDA_SH=${CONDA_SH:-/nvme/zhaosh/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/nvme/zhaosh/conda_envs/covagen}

OUT_GT=$RUNS/gate_ac_gt93
OUT_PK=$RUNS/gate_ac_pocket93
tag_out () { [[ "$1" == "gt" ]] && echo "$OUT_GT" || echo "$OUT_PK"; }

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
  [[ "${used:-99999}" -le "$FREE_MB" && "${nproc:-1}" -eq 0 ]]
}


worker () {
  local tag=$1 gpu=$2 si=$3 sn=$4 out extra
  out=$(tag_out "$tag")
  case "$tag" in
    gt)     extra="--n_atoms_mode gt" ;;
    pocket) extra="--n_atoms_mode pocket --n_atoms_prior $PRIOR" ;;
    *) echo "未知 tag: $tag"; return 2 ;;
  esac


  echo $$ > "${out}.s${si}of${sn}.pid"
  activate
  export CUDA_VISIBLE_DEVICES=$gpu
  cd "$CODE"
  echo "=== [$tag shard $si/$sn] GPU=$gpu out=$out target_valid=$TARGET_VALID $(date '+%F %T')"

  python -m optdiffusion.run_benchmark \
    --ckpt "$CKPT" --benchmark_root "$BENCH" \
    --reconstruct_mode rdkit --pocket_cutoff_A 10.0 \
    --target_valid "$TARGET_VALID" --n_steps 50 --solver heun \
    --n_atoms_min 6 --n_atoms_max 60 \
    --druglike_gate --require_rings 1 --require_aromatic 0 --max_alerts 2 \
    --gate_max_tier "$GATE_MAX_TIER" \
    --dedup_sampling --early_stop_rounds 15 --max_rounds 200 \
    --shard "${si}/${sn}" \
    $extra --output_dir "$out" --seed 42
  echo "=== [$tag shard $si/$sn] 完成 $(date '+%F %T')"
}


report_one () {
  local tag=$1 out; out=$(tag_out "$tag")
  local csvs=(); while IFS= read -r f; do csvs+=("$f"); done < <(ls "$out"/results_summary*.csv 2>/dev/null || true)
  [[ ${#csvs[@]} -gt 0 ]] || { echo "[$tag] 还没有 results_summary*.csv（$out）"; return; }
  echo ""; echo "============ [$tag] $out  （合并 ${#csvs[@]} 个分片 csv）============"
  python - "$tag" "${csvs[@]}" <<'PY'
import csv, sys
tag, paths = sys.argv[1], sys.argv[2:]
rows, seen = [], set()
for p in paths:
    for r in csv.DictReader(open(p, encoding="utf-8")):
        pid = r.get("pocket_id", "")
        if not pid or pid in seen:
            if pid: print(f"  [注意] pocket {pid} 在多个分片里出现，只取第一份")
            continue
        seen.add(pid); rows.append(r)
n = len(rows)
empty = [r for r in rows if str(r.get("num_valid", "0")) in ("", "0")]
tiers = {}
for r in rows:
    k = r.get("gate_tier", "") or "(空)"
    tiers[k] = tiers.get(k, 0) + 1
print(f"[{tag}] 合并后口袋 {n} 个" + ("" if n == 93 else f"  ← **不是 93，分片没跑完或有丢**"))
print(f"[{tag}] 产出为 0 的口袋 {len(empty)} 个"
      + (f" -> {[r['pocket_id'] for r in empty]}" if empty else ""))
print("档位分布:", dict(sorted(tiers.items())))
nv = sorted(int(r["num_valid"]) for r in rows if str(r.get("num_valid", "")).strip().isdigit())
if nv:
    print(f"num_valid 中位 {nv[len(nv)//2]}  最小 {nv[0]}  "
          f"够 100 的口袋 {sum(1 for x in nv if x >= 100)}/{n}")
rates = sorted(float(r["dg_pass_rate"]) for r in rows
               if (r.get("dg_pass_rate") or "").strip())
if rates:
    print(f"dg_pass_rate 中位 {rates[len(rates)//2]:.1%}  范围 {rates[0]:.1%} ~ {rates[-1]:.1%}")
    print(f"  预注册区间：gt 66%~87% / pocket 57%~78%（老门 gt 10.0% / pocket 3.0%）")
att = sorted(int(r["num_attempts"]) for r in rows if (r.get("num_attempts") or "").strip())
if att:
    print(f"num_attempts 中位 {att[len(att)//2]}  最大 {att[-1]}")
rules = sorted({r.get("gate_rule", "") for r in rows if r.get("gate_rule")})
print("gate_rule:", rules or "(空 —— 参数没传进去，检查！)")
PY
}

CMD=${1:-start}
case "$CMD" in
  __worker) shift; worker "$@"; exit $? ;;

  status)
    for tag in gt pocket; do
      out=$(tag_out "$tag")
      for pf in "$out".s*of*.pid; do
        [[ -e "$pf" ]] || continue
        lg="${pf%.pid}.log"; st="未知"
        if kill -0 "$(cat "$pf")" 2>/dev/null; then st="运行中 pid=$(cat "$pf")"
        elif ls "$out"/results_summary*.csv >/dev/null 2>&1; then st="已结束"
        else st="**已退出且没有 csv —— 看日志**"; fi
        echo "[$tag $(basename "${pf%.pid}" | sed 's/.*\.//')] $st"
        [[ -f "$lg" ]] && tail -n 1 "$lg" | sed 's/^/      /'
      done
      done_pk=$( (find "$out" -mindepth 2 -maxdepth 2 -name generated_mols.sdf 2>/dev/null || true) | wc -l)
      echo "  [$tag] 已出分子的口袋 $done_pk / 93"
    done
    exit 0 ;;

  report) activate; report_one gt; report_one pocket
    echo ""
    echo "判读顺序：① 合并后是不是 93 个口袋 ② 产出为 0 的口袋数（主表 n 就是它）"
    echo "          ③ gate_rule 必须是 ring>=1,arom>=0,alerts<=2 ④ dg_pass_rate 有没有落在预注册区间"
    exit 0 ;;

  start) ;;
  *) echo "用法: bash $0 [start|status|report]"; exit 2 ;;
esac


activate
echo "### target_valid=$TARGET_VALID（主表口径 100）  每配置分 $NSHARD 片  档位上限=$GATE_MAX_TIER"
H=$(cd "$CODE" && python -m optdiffusion.run_benchmark --help 2>&1 || true)
for A in require_rings gate_max_tier n_atoms_prior shard; do
  grep -q -- "--$A" <<<"$H" || { echo "!!! 致命：--$A 没注册，run_benchmark.py 版本不对"; exit 1; }
done
[[ -f "$CKPT"  ]] || { echo "!!! 找不到 ckpt $CKPT"; exit 1; }
[[ -d "$BENCH" ]] || { echo "!!! 找不到 benchmark $BENCH"; exit 1; }
[[ -f "$PRIOR" ]] || { echo "!!! 找不到先验 $PRIOR"; exit 1; }
[[ "$TARGET_VALID" -ge 100 ]] || echo "  [注意] target_valid=$TARGET_VALID < 100，与历史主表**不可比**"
echo "### 代码/权重/先验齐全 ✔"

TAGS=(); [[ "$ONLY" == "both" || "$ONLY" == "gt" ]] && TAGS+=(gt)
[[ "$ONLY" == "both" || "$ONLY" == "pocket" ]] && TAGS+=(pocket)
[[ ${#TAGS[@]} -gt 0 ]] || { echo "!!! ONLY=$ONLY 没选中任何配置"; exit 2; }

for tag in "${TAGS[@]}"; do
  out=$(tag_out "$tag")
  if ls "$out"/results_summary*.csv >/dev/null 2>&1; then
    echo "!!! $out 已有结果。gated 跑不能 resume（gate_tier 会记成 0）。"
    echo "!!! 先挪走：mv $out ${out}.bak_$(date +%m%d_%H%M)"
    exit 1
  fi
done

NEED=$(( ${#TAGS[@]} * NSHARD ))
PICK=()
if [[ -n "${GPUS:-}" ]]; then

  IFS=',' read -ra PICK <<< "$GPUS"
  [[ ${#PICK[@]} -eq $NEED ]] || {
    echo "!!! GPUS=$GPUS 给了 ${#PICK[@]} 张，但 ${#TAGS[@]} 配置 x $NSHARD 片 = 需要 $NEED 张"; exit 1; }
  echo "### 手工指定卡：${PICK[*]}（**跳过空卡检查**，请自己确认这几张确实空）"
else
  echo "### 需要 $NEED 张空卡，从 $GPU_POOL 里挑 …"
  smi --query-gpu=index,memory.used,utilization.gpu --format=csv || true
  IFS=',' read -ra CAND <<< "$GPU_POOL"
  for g in "${CAND[@]}"; do
    [[ ${#PICK[@]} -lt $NEED ]] || break
    if gpu_free "$g"; then PICK+=("$g"); echo "  GPU $g 空闲 ✔"; else echo "  GPU $g 占用，跳过"; fi
  done
  if [[ ${#PICK[@]} -lt $NEED ]]; then
    echo "!!! 只找到 ${#PICK[@]} 张空卡，需要 $NEED 张。"
    echo "!!!   若 nvidia-smi 上面报了 NVML mismatch，说明是**误判**，"
    echo "!!!   直接手工指派：GPUS=3,4 bash $0"
    echo "!!!   少分片：NSHARD=1 bash $0        （每配置一张卡，慢一倍）"
    echo "!!!   只跑一个配置：ONLY=pocket bash $0"
    exit 1
  fi
fi


SETSID=$(command -v setsid || true)
k=0
for tag in "${TAGS[@]}"; do
  out=$(tag_out "$tag"); mkdir -p "$out"
  for si in $(seq 1 "$NSHARD"); do
    gpu=${PICK[$k]}; k=$((k+1))
    base="${out}.s${si}of${NSHARD}"
    rm -f "$base.pid"
    $SETSID nohup bash "$0" __worker "$tag" "$gpu" "$si" "$NSHARD" > "$base.log" 2>&1 &
    echo "### [$tag shard $si/$NSHARD] GPU=$gpu  日志 $base.log"
  done
done

echo ""; echo -n "### 等 worker 自报 pid "
for _ in $(seq 1 60); do
  ok=1
  for tag in "${TAGS[@]}"; do
    out=$(tag_out "$tag")
    for si in $(seq 1 "$NSHARD"); do [[ -f "${out}.s${si}of${NSHARD}.pid" ]] || ok=0; done
  done
  [[ "$ok" -eq 1 ]] && break
  echo -n "."; sleep 1
done
echo ""; sleep 8
echo "### 启动自检"
for tag in "${TAGS[@]}"; do
  out=$(tag_out "$tag")
  for si in $(seq 1 "$NSHARD"); do
    base="${out}.s${si}of${NSHARD}"
    if [[ -f "$base.pid" ]] && kill -0 "$(cat "$base.pid")" 2>/dev/null; then
      echo "  [$tag s$si] 存活 ✔ pid=$(cat "$base.pid")"
    elif ls "$out"/results_summary*.csv >/dev/null 2>&1; then

      echo "  [$tag s$si] 已完成 ✔"
    else
      echo "  [$tag s$si] **没起来** —— 日志末尾："
      tail -n 15 "$base.log" 2>/dev/null | sed 's/^/      /' || echo "      （没有日志）"
    fi
  done
done

cat <<EOF

后台跑着，可以断 SSH。

  看进度   bash $0 status
  卡上确认 /usr/bin/nvidia-smi   （注意：在 conda env 里跑 nvidia-smi 会报 NVML mismatch）
  出验收表 bash $0 report
  全停     pkill -f 'run_gate_full93.sh __worker'
EOF
