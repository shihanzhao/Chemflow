#!/usr/bin/env bash
# =============================================================================
# 新门离线重放：A/B 两组已有分子 → 分子级通过率（2026-08-28，v3）
#
# ⚠ 需要配套的 tools/gate_variant_sweep.py **也是 v3**（加了 ring>=1 & alerts<=4
#   这一条 = 退避档 2）。两个文件一起 scp，缺一个下面第 8 步会硬停并提示。
#
# 目的：**不重新采样**，直接把候选门口径套到 run_natoms_ab.sh 已经落盘的分子上，
#       把"新门+gt / 新门+pocket 通过率大概多少"这个猜测换成实测数。
#
# 能测到什么 / 测不到什么（一定要分清，否则会高估）
# ------------------------------------------------
#   ✅ 能测：分子级通过率 frac_pass、口袋级全灭数 n_pockets_all_fail、
#            过门子集的 ΔQED 和芳香率 —— 这三个是选门的硬指标。
#   ❌ 测不到：口袋级的动态（哪个口袋会退到第几档、早停在第几轮）。
#
#   ⚠ **偏倚方向是「低估」，不是「高估」**（v2 这里写反了，v3 更正）：
#     · 去重 `dedup_sampling` 在 run_benchmark.py 第 1332 行，**排在门的计数器之后**
#       （total_dg_eval/total_dg_pass 在 1328-1331 就加完了），所以去重**完全不影响**
#       dg_pass_rate。v2 说"去重会拉低"是错的。
#     · 早停只决定何时停止收集，不改变通过/评估的**比值**。
#     · 退避 `--gate_max_tier 3` 只会**放宽**判据（档0 alerts<=2 → 档2 alerts<=4 →
#       档3 alerts 不限），所以难口袋上真实 dg_pass_rate **只会比档0高**。
#     结论：档 0 那一行是真实 dg_pass_rate 的**下界**，不是上界。所以本脚本把
#     档 0 / 档 2 / 档 3 三行**一起**打出来，真实值落在档0 与档3 之间。
#   ⚠ 前提：被重放的两组必须是**关着门**跑的（门前分布）。开着门跑的结果拿来重放，
#     通过率会假性接近 100%。脚本会读 results_summary.csv 的 druglike_gate 列硬校验。
#
# 用法
# ----
#   bash run_gate_replay_ab.sh
#   GT_DIR=/path/a PK_DIR=/path/b bash run_gate_replay_ab.sh      # 手动指定目录
#   ALLOW_GATED=1 bash run_gate_replay_ab.sh                      # 强行重放开门跑的结果
#
# v3 修的（v2 的**内容错**，比 v1 的路径坑严重）
# ---------------------------------------------
#   6. v2 只重放**档 0**，却把它当成"通过率上界"、还说真跑会"略低" —— 全反了。
#      生产版开着 --gate_max_tier 3，退避只会放宽判据；且去重排在门计数器之后
#      （run_benchmark.py:1332 在 1328-1331 之后），根本不影响 dg_pass_rate。
#      v3 改成把 档0/档2/档3 三行一起打，并明说真实值落在档0～档3 之间。
#
# v2 修的 5 个坑（v1 有）
# ----------------------
#   1. A/B 两组的目录后缀**各自独立探测**。v1 用 A 的后缀去拼 B 的路径，
#      实测 A 是 natoms_gt20、B 是 natoms_pocket20_vina 时直接报"找不到 B 组"。
#   2. 补 tools/*.py 的存在性硬断言（v1 缺，缺文件时只会甩一句 can't open file）。
#   3. 参考配体目录名单复数两种都试（run_benchmark 默认 reference_ligands，
#      但模块 docstring 写的是 reference_ligand），且**找不到就报错**而不是 warn 后静默少一行。
#   4. 口袋集合按 **gt ∩ pocket 交集**对齐，不是只按 gt。两组口袋数不等时
#      （resume 没跑完），v1 会让两个模型的 frac_pass 分母不同却看不出来。
#   5. 校验两组确实是关着门跑的；顺带对账分子数 vs results_summary 的 num_valid。
# =============================================================================
set -euo pipefail

CODE=${CODE:-/nvme/zhaosh/code/CovaGen-main}
BENCH=${BENCH:-/nvme/zhaosh/benchmark}
RUNS=${RUNS:-/nvme/zhaosh/runs}
OUT=${OUT:-$RUNS/gate_replay_ab}
CONDA_SH=${CONDA_SH:-/nvme/zhaosh/miniconda3/etc/profile.d/conda.sh}
CONDA_ENV=${CONDA_ENV:-/nvme/zhaosh/conda_envs/covagen}

# ---- 0. 环境 ----------------------------------------------------------------
if [[ "${SKIP_CONDA:-0}" != "1" ]]; then
  [[ -f "$CONDA_SH" ]] || { echo "!!! 找不到 $CONDA_SH（设 SKIP_CONDA=1 跳过）"; exit 1; }
  set +u                      # conda.sh 里有未定义变量，和 set -u 冲突
  # shellcheck disable=SC1090
  source "$CONDA_SH"
  conda activate "$CONDA_ENV"
  set -u
fi

# ---- 1. 工具脚本必须在（v1 缺这一步）----------------------------------------
for f in tools/mol_chem_profile.py tools/gate_variant_sweep.py; do
  [[ -f "$CODE/$f" ]] || {
    echo "!!! 致命：$CODE/$f 不存在。先在本地 scp 过来："
    echo "    scp .\\tools\\$(basename "$f") zhaosh@175.185.16.66:$CODE/tools/"
    exit 1; }
done
cd "$CODE"

# ---- 2. A/B 目录：两组**各自独立**探测后缀（v1 的 1 号坑）--------------------
SUFFIXES=(20_vina 20 full93_vina full93)
find_dir () {   # $1 = gt|pocket
  local tag=$1 s d hits=()
  for s in "${SUFFIXES[@]}"; do
    d="$RUNS/natoms_${tag}${s}"
    [[ -d "$d" ]] && hits+=("$d")
  done
  if [[ ${#hits[@]} -eq 0 ]]; then
    echo "!!! 找不到 $tag 组目录。现有的是：" >&2
    ls -d "$RUNS"/natoms_* 2>/dev/null >&2 || echo "  （一个都没有）" >&2
    echo "!!! 手动指定：GT_DIR=... PK_DIR=... bash $0" >&2
    return 1
  fi
  [[ ${#hits[@]} -gt 1 ]] && echo "  [注意] $tag 组有多个候选，选了第一个：${hits[*]}" >&2
  echo "${hits[0]}"
}
GT_DIR=${GT_DIR:-$(find_dir gt)}
PK_DIR=${PK_DIR:-$(find_dir pocket)}
[[ -d "$GT_DIR" ]] || { echo "!!! GT_DIR 不是目录：$GT_DIR"; exit 1; }
[[ -d "$PK_DIR" ]] || { echo "!!! PK_DIR 不是目录：$PK_DIR"; exit 1; }

n_sdf () { find "$1" -mindepth 2 -maxdepth 2 -name generated_mols.sdf 2>/dev/null | wc -l; }
NG=$(n_sdf "$GT_DIR"); NP=$(n_sdf "$PK_DIR")
echo "### A 组(gt)     : $GT_DIR   → $NG 个口袋有 generated_mols.sdf"
echo "### B 组(pocket) : $PK_DIR   → $NP 个口袋有 generated_mols.sdf"
[[ "$NG" -gt 0 && "$NP" -gt 0 ]] || {
  echo "!!! 有一组一个 generated_mols.sdf 都没有，目录选错了。"; exit 1; }
[[ "$NG" -eq "$NP" ]] || echo "  [注意] 两组口袋数不等（$NG vs $NP）；下面会按**交集**对齐再比。"

# ---- 3. 硬校验：这两组必须是关着门跑的（v1 没查）----------------------------
for d in "$GT_DIR" "$PK_DIR"; do
  s="$d/results_summary.csv"
  [[ -f "$s" ]] || { echo "  [注意] $s 不存在，跳过门状态校验"; continue; }
  g=$(python - "$s" <<'PY'
import csv, sys
vals = {r.get("druglike_gate", "") for r in csv.DictReader(open(sys.argv[1], encoding="utf-8"))}
print(",".join(sorted(v for v in vals if v)) or "unknown")
PY
)
  if [[ "$g" == *on* && "${ALLOW_GATED:-0}" != "1" ]]; then
    echo "!!! $d 是**开着药性门**跑的（druglike_gate=$g）。"
    echo "!!! 重放开门跑的结果会得到假性高通过率 —— 这批分子已经被门筛过一遍了。"
    echo "!!! 确实要看：ALLOW_GATED=1 bash $0"
    exit 1
  fi
  echo "### $(basename "$d") 门状态：druglike_gate=$g ✔"
done

# ---- 4. 参考配体目录：两种拼写都试，找不到就报错（v1 只 warn）--------------
REF=""
for cand in "$BENCH/reference_ligands" "$BENCH/reference_ligand"; do
  [[ -d "$cand" ]] && { REF="$cand"; break; }
done
[[ -n "$REF" ]] || {
  echo "!!! 找不到参考配体目录（试过 $BENCH/reference_ligand{s,}）。"
  echo "!!! REFERENCE(crystal) 是选门的天花板行，缺了这一行整个判读失效，所以这里硬停。"
  ls -d "$BENCH"/* 2>/dev/null; exit 1; }
echo "### 参考配体   : $REF   → $(ls "$REF"/*_ligand.sdf 2>/dev/null | wc -l) 个"

mkdir -p "$OUT"

# ---- 5. 逐分子化学画像 ------------------------------------------------------
python tools/mol_chem_profile.py \
  --model "natoms_gt=$GT_DIR" \
  --model "natoms_pocket=$PK_DIR" \
  --ref_ligands "$REF" \
  --out_dir "$OUT"

# ---- 6. 口袋集合对齐到 gt ∩ pocket 交集（v1 的 4 号坑）----------------------
python - "$OUT/per_molecule.csv" "$OUT/per_molecule_matched.csv" <<'PY'
import csv, sys
src, dst = sys.argv[1], sys.argv[2]
rows = list(csv.DictReader(open(src, encoding="utf-8")))
pk = {m: {r["pocket"] for r in rows if r["model"] == m}
      for m in ("natoms_gt", "natoms_pocket")}
for m, s in pk.items():
    if not s:
        raise SystemExit(f"!!! per_molecule.csv 里没有模型 {m}，检查 --model 名字/目录")
keep = pk["natoms_gt"] & pk["natoms_pocket"]
if not keep:
    raise SystemExit("!!! 两组口袋无交集 —— 目录选错了或口袋命名不一致")
drop = (pk["natoms_gt"] | pk["natoms_pocket"]) - keep
out = [r for r in rows if r["pocket"] in keep]
with open(dst, "w", newline="", encoding="utf-8") as fh:
    w = csv.DictWriter(fh, fieldnames=list(rows[0].keys())); w.writeheader(); w.writerows(out)
print(f"[ok] 口袋对齐：交集 {len(keep)} 个"
      + (f"，丢弃只有单边有的 {len(drop)} 个：{sorted(drop)[:6]}{'...' if len(drop) > 6 else ''}"
         if drop else "（两组完全一致）"))
n_ref = sum(1 for r in out if r["model"] == "REFERENCE(crystal)")
print(f"[ok] {len(rows)} → {len(out)} 行；其中晶体配体 {n_ref} 个（应等于交集口袋数）")
if n_ref != len(keep):
    print(f"  [注意] 晶体配体只有 {n_ref} 个但交集有 {len(keep)} 个口袋 —— "
          f"有口袋在 reference_ligands 里没有对应 *_ligand.sdf，天花板行会偏乐观")
PY

# ---- 7. 11 种门口径全扫 -----------------------------------------------------
python tools/gate_variant_sweep.py \
  --csv "$OUT/per_molecule_matched.csv" \
  --out "$OUT/gate_variants_ab.csv"

# ---- 8. 只把要的两行拎出来 --------------------------------------------------
echo ""
echo "============ 结论：老门 vs 新门的**整条退避梯**（A/B 两组）============"
python - "$OUT/gate_variants_ab.csv" <<'PY'
import csv, sys
rows = list(csv.DictReader(open(sys.argv[1], encoding="utf-8")))
# 生产版 run_gate_ac_pilot.sh：--require_rings 1 --require_aromatic 0 --max_alerts 2
#   --gate_max_tier 3  →  gate_criteria 的实际档梯（档1 判据不变，被 next_effective_tier 跳过）
WANT = [("老门（对照）", "现行 arom>=1 & alerts=0"),
        ("新门 档0",     "ring>=1 & alerts<=2"),
        ("新门 档2",     "ring>=1 & alerts<=4"),
        ("新门 档3",     "ring>=1 only")]
have = {r["variant"] for r in rows}
miss = [v for _, v in WANT if v not in have]
if miss:
    raise SystemExit(
        f"!!! gate_variants_ab.csv 里没有这些口径：{miss}\n"
        f"    服务器上的 tools/gate_variant_sweep.py 是旧版本（缺 ring>=1 & alerts<=4 那一条）。\n"
        f"    scp .\\tools\\gate_variant_sweep.py "
        f"zhaosh@175.185.16.66:/nvme/zhaosh/code/CovaGen-main/tools/\n"
        f"    现有的：{sorted(have)}")
print("  %-14s%-22s%9s%10s%9s%10s" % ("档", "模型", "通过率", "全灭口袋", "ΔQED", "芳香过门"))
for label, v in WANT:
    for r in (x for x in rows if x["variant"] == v):
        print("  %-14s%-22s%9s%10s%9s%10s" % (
            label, r["model"], "%.1f%%" % (100 * float(r["frac_pass"])),
            "%s/%s" % (r["n_pockets_all_fail"], r["n_pockets"]),
            r["delta_qed"] or "-", r["frac_arom_kept"] or "-"))
    print()
# 自检：退避梯必须**单调不降**。档位只会放宽判据，通过率不可能往下走；
# 走下去了说明 VARIANTS 的定义和 gate_criteria 的档梯对不上（v1 踩过一次同类问题：
# 档 3 抬了 min_rings，导致无环无警报的分子过得了档2、过不了档3）。
LADDER = ["ring>=1 & alerts<=2", "ring>=1 & alerts<=4", "ring>=1 only"]
bad = []
for m in sorted({r["model"] for r in rows}):
    seq = [float(next(x for x in rows if x["variant"] == v and x["model"] == m)["frac_pass"])
           for v in LADDER]
    if any(b < a - 1e-9 for a, b in zip(seq, seq[1:])):
        bad.append((m, seq))
if bad:
    raise SystemExit("!!! 退避梯非单调，判据定义有问题：\n" +
                     "\n".join(f"    {m}: {['%.4f' % x for x in s]}" for m, s in bad))
print("  [自检] 退避梯单调不降 ✔")
print("怎么读：")
print("  * 真实的 dg_pass_rate 落在 **档0 与 档3 之间** —— 好口袋停在档0，")
print("    难口袋会被退避推到档2/档3。档0 那行是**下界**，不是上界。")
print("  * natoms_gt / natoms_pocket 两行的差 = 原子数先验在化学质量上付的代价。")
print("    先验组 alerts 中位 2（gt 是 1），分布整体右移，越过 alerts<=2 的比例更高；")
print("    具体差多少以这张表为准，别先编叙事。")
print("  * REFERENCE(crystal) 是天花板：门连晶体配体都拦，模型再努力也没用。")
print("  * 『全灭口袋』比通过率更重要 —— 主表里 n 掉下去是它造成的，不是通过率。")
print("  ⚠ 这里测的是**分子级**判据，测不到「哪个口袋会退到第几档」。")
PY

echo ""
echo "[产物] $OUT/{per_molecule,per_molecule_matched,by_pocket,by_model,gate_variants_ab}.csv"
