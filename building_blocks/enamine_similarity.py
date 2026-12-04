#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""门控后分子 vs Enamine 参考库：相似性比较（片段级为主）。

**任务口径（2026-09-12 定死）**
  · 比的是**分子片段**，不是整分子 —— 师兄原话 building block。
  · **越相似越好**，主产物是按相似度降序的名单。

**指纹用 Enamine 自己的口径（2026-09-12 查证，不要再换）**
--------------------------------------------------
Enamine 官方 REAL Space API 文档明写：
  "Both stages — synthon selection and the final product filter — use the **RDKit path fingerprint**"
  Tanimoto，synthon 层默认阈值 0.5，产物层用 `filter.fp_sim`；且"It encodes no stereochemistry"。
所以本脚本**两种指纹都算**：pathFP（Enamine 口径）+ ECFP4（SBDD 论文通用口径）。
实测参考侧开销 ECFP4 0.014 / pathFP 0.179 / 两个都算 0.194 ms/分子 → 283 万砌块 9.2 分钟，付得起。

**为什么片段级要 Tversky 而不是 Tanimoto（跨尺寸）**
--------------------------------------------------
砌块按 Enamine 自己的定义 < 20 个有效重原子，我们生成的配体 20–35 重原子。
实测上限：把一个药和**它自己身上拆下来的**片段比，ECFP4 Tanimoto 只有
Imatinib 0.099 / Gefitinib 0.154 / Celecoxib 0.273 / Sildenafil 0.173。
**对称的 Tanimoto 在跨尺寸比较里排的是尺寸，不是化学。**

    Tversky(A,B) = c / (α·|A\\B| + β·|B\\A| + c)，α=1 β=0 → c/|A|
    = "A 这个片段有多少被砌块 B 覆盖了" —— 只惩罚片段有而砌块没有的部分

**客观选型（952 对，标签 = RDKit 的真子结构判定，不是手挑的例子）**
--------------------------------------------------
片段取自 10 个真实药物的 BRICS 拆解，砌块池 = 片段挂常见取代基（Boc/Br/COOH/…）+ 其它片段本身。
正例率 11.9%。

    度量                              AUC     正例中位   负例中位
    ECFP4  + Tanimoto                0.836    0.240     0.075
    ECFP4  + Tversky(1,0)            0.962    0.667     0.182
    pathFP + Tanimoto [Enamine 口径]  0.880    0.223     0.044
    **pathFP + Tversky(1,0)          1.000    1.000     0.155**   ← 默认

机制：path 指纹枚举线性路径，A 是 B 的子结构 ⇒ A 的每条路径都在 B 里 ⇒ Tversky 恰为 1.000。
ECFP4 编码的是圆形环境，**邻居一被取代环境就变**，所以哌啶→N-Boc-哌啶-4-甲酸
在 ECFP4 下只有 0.111（虽然它确实是子结构），在 pathFP 下是 1.000。

⚠ **作者在此处犯过一个错，留档**：早先只拿 4 个阴性对比较 ECFP4+Tanimoto vs ECFP4+Tversky，
  得出"Tversky 好 4 倍"。但那 4 个阴性**不含苯↛吡啶这类失败模式**；把它放进去之后
  ECFP4+Tversky 反而是最差的（判别间隔 −0.889）。**小样本手挑对照会选出错误结论**，
  所以才改用上面 952 对客观标签重做。

🔴 **Tversky 在小而对称的片段上仍会假阳性 —— 看 n_onbits 列**
  苯在 ECFP4 里**只有 3 个 on-bit**（六碳全等价），恰好全在吡啶里 → ECFP4 Tversky = 1.000，
  但苯不是吡啶的子结构。pathFP 下这一对是 0.667，好一些但仍偏高。
  **位数少 ≠ 原子少，是对称性高**，`--frag_min_heavy` 拦不住。
  输出给了 `n_onbits` / `low_info`（on-bit < --min_onbits，默认 8），只标记不过滤。
  要彻底判准只能真做子结构匹配 → `--substruct`。

🔴🔴 **2026-09-15 真实数据推翻了默认口径 —— 默认已从 path_tversky 改为 path_tanimoto**

在 110 万 Enamine 砌块库上只扫了 **2 万条（全库 1.8%）**，pathFP+Tversky 就已经：

    中位 0.798   四分位 [0.777, 0.865]   ≥0.7 占比 **100%**   ≥0.8 占比 48%

3536 个片段的排序全挤在 [0.78, 1.00] 这条窄带里，**没法用它挑出前 500 名**。
对照同一次跑的另外三个指标（都有正常展开）：

    pathFP+Tanimoto  中位 0.210  max 0.832   ← 改成默认
    ECFP4 +Tversky   中位 0.263  max 1.000
    ECFP4 +Tanimoto  中位 0.089  max 0.583

**两个原因，都是我先前推理里的漏洞：**

**① Tversky(1,0) 的基线本来就高，和库大小有关。** 独立夹具（查询片段与参考池分别构造、
互不包含）实测中位最近邻：

    参考库规模      pathFP+Tversky   pathFP+Tanimoto   ECFP4+Tversky   ECFP4+Tanimoto
         100           0.693            0.205            0.400           0.216
       6,387           0.730            0.418            0.600           0.391

pathFP+Tversky **在只有 100 个参考分子时就已经 0.69**。它不是"区分度好"，
是**下限高**：对 110 万个候选取 running max，总能找到一个分子把这个小片段的线性路径盖全。
952 对那次验的是"单对的区分度"，**没验"对百万候选取最大值之后还剩多少区分度"**。
取最大值这个操作本身会把高基线的度量推向饱和 —— 测试集规模没覆盖到的失效模式。

**② 我把"需要 Tversky"的论证错误地从整分子级延伸到了片段级。**
原论证是：我们的**配体** 20–35 重原子 vs 砌块 <20 重原子，跨尺寸 → 对称 Tanimoto 排的是尺寸。
但片段级比的是 **BRICS 片段**（`--frag_min_heavy` 5，典型 5–15 重原子）vs 砌块
（实测中位 17 重原子）—— **两边尺寸同级，跨尺寸的前提根本不成立**，
对称 Tanimoto 在这一级完全站得住。我没有重新检查前提就沿用了结论。

**所以：`--rank_by path_tanimoto`（默认）。** 它同时是 Enamine 官方 API 的口径，
跟师兄那边对数不用换算。四个指标仍然全报，想看别的加 `--rank_by` 换即可。
（整分子级 vs 砌块那个跨尺寸论证**依然成立**，那一级的 Tanimoto 仍然不能用。）

⚠ **四个指标全报，不要只看一个**，也不要混着说：
    nn_path_tversky    排序用（默认），AUC 1.000
    nn_path_tanimoto   Enamine 官方 REAL API 的口径 —— 跟他们那边对数就用这个
    nn_ecfp4_tversky
    nn_ecfp4_tanimoto  SBDD 论文通用口径 —— 正文跟别人比就用这个

产出：
  top_fragments.csv   ← **主交付物**（--fragments 时）：片段按相似度降序
  fragments.csv       全部片段
  per_molecule.csv    整分子级（参考库是 REAL/筛选库这类整分子时才有意义）
  top_similar.csv     整分子按相似度降序
  summary.json        分布统计

用法：

    python tools/enamine_similarity.py \\
        --gen_root /nvme/zhaosh/runs/flow_v2_spindr_10A/bench_700k_druglike_v2 \\
        --ref      Enamine_Building_Blocks.sdf \\
        --out_dir  /nvme/zhaosh/runs/enamine_bb_v1 \\
        --fragments --top_n 500

⚠ 身份键用 canonical SMILES，不用 InChIKey。实测每分子：
  flat SMILES 0.043ms / canonical 0.052ms / ECFP4 0.023ms / **InChIKey 0.253ms**。
  InChIKey 比指纹本身还贵 10 倍，283 万砌块要多花 ~12 分钟，只买到互变异构归一化。
  要那份严格性加 `--use_inchikey`。

⚠ 内存：小的一侧常驻，参考库**流式分块**流过去，多大都不 OOM。只依赖 rdkit + 标准库。
"""

from __future__ import annotations

import argparse
import csv
import glob
import gzip
import json
import os
from collections import defaultdict

from rdkit import Chem, DataStructs, RDLogger
from rdkit.Chem import BRICS
from rdkit.Chem.Scaffolds import MurckoScaffold

try:
    from rdkit.Chem import rdFingerprintGenerator as _rfg
except ImportError:
    _rfg = None

RDLogger.DisableLog("rdApp.*")
csv.field_size_limit(10 ** 7)

METRICS = ("path_tanimoto", "path_tversky", "ecfp4_tanimoto", "ecfp4_tversky")


class FPMaker:
    """一次产两种指纹：(ECFP4, pathFP)。两侧共用一个实例，保证口径一致。

    · ECFP4  = Morgan r=2，SBDD 论文的通用口径（正文要跟别人比就用它）
    · pathFP = RDKit path fingerprint，**Enamine 官方 REAL API 用的就是这个**
    实测参考侧开销：ECFP4 0.014 ms/分子，pathFP 0.179，两个都算 0.194
    → 283 万砌块 9.2 分钟。付得起，所以都算，不让下游二选一。
    """

    def __init__(self, radius: int = 2, n_bits: int = 2048):
        self.radius, self.n_bits = radius, n_bits
        self._m = _rfg.GetMorganGenerator(radius=radius, fpSize=n_bits)
        self._p = _rfg.GetRDKitFPGenerator(fpSize=n_bits)

    def __call__(self, mol):
        return self._m.GetFingerprint(mol), self._p.GetFingerprint(mol)


# ------------------------------------------------------------------ 清洗
def largest_fragment(mol):
    """脱盐：取重原子最多的连通片段。Enamine 的 SMILES 常带反离子。"""
    try:
        frags = Chem.GetMolFrags(mol, asMols=True, sanitizeFrags=False)
    except Exception:
        return mol
    return mol if len(frags) <= 1 else max(frags, key=lambda m: m.GetNumHeavyAtoms())


def prep(mol, strip_salts: bool = True, use_inchikey: bool = False):
    """→ (mol, ident, ident_flat)；失败 (None, None, None)。"""
    if mol is None:
        return None, None, None
    try:
        if strip_salts:
            mol = largest_fragment(mol)
        Chem.SanitizeMol(mol)
        smi = Chem.MolToSmiles(mol)
        if not smi:
            return None, None, None
        if not use_inchikey:
            return mol, smi, Chem.MolToSmiles(mol, isomericSmiles=False)
        try:
            key = Chem.MolToInchiKey(mol)
        except Exception:
            key = ""
        if not key:
            return mol, "SMI:" + smi, "SMI:" + Chem.MolToSmiles(mol, isomericSmiles=False)
        return mol, key, key.split("-")[0]
    except Exception:
        return None, None, None


def murcko(mol):
    try:
        s = MurckoScaffold.GetScaffoldForMol(mol)
        return Chem.MolToSmiles(s) if s is not None and s.GetNumAtoms() else ""
    except Exception:
        return ""


_DUMMY = Chem.MolFromSmarts("[#0]")


BRICS_FAIL = [0]          # 模块级计数器：BRICS 拆解抛异常的分子数


def brics_frags(mol, min_heavy: int = 5):
    """BRICS 拆片段，剥掉连接点标记后返回 canonical SMILES 集合。

    ⚠ 剥掉连接点 = 得到"裸"片段，真实砌块在同样位置带官能团。
      这正是上面要用 Tversky 而不是 Tanimoto 的原因。
    """
    out = set()
    try:
        for f in BRICS.BRICSDecompose(mol, returnMols=True):
            f = Chem.DeleteSubstructs(f, _DUMMY)
            try:
                Chem.SanitizeMol(f)
            except Exception:
                continue
            if f.GetNumHeavyAtoms() >= min_heavy:
                s = Chem.MolToSmiles(f)
                if s:
                    out.add(s)
    except Exception:
        # 🔴 迭代到一半抛异常时，已收集的片段照常返回 —— 这个分子被**悄悄少拆了**。
        #    计数并在汇总里报出来，不让它静默。
        BRICS_FAIL[0] += 1
    return out


# ------------------------------------------------------------------ 读入
def iter_ref(path: str, smiles_col: int, id_col: int):
    """流式产出参考库的 (mol, id)。.smi/.txt/.csv/.tsv/.sdf，可 .gz。

    SDF 直接产 mol 不绕 SMILES（否则几百万分子解析两遍）；
    CSV/TSV 用 csv.reader（否则 "Aspirin, USP grade" 这种带引号逗号会串列）。
    """
    low = path.lower()
    gz = low.endswith(".gz")
    base = low[:-3] if gz else low

    if base.endswith(".sdf"):
        fh = gzip.open(path, "rb") if gz else open(path, "rb")
        try:
            for i, m in enumerate(Chem.ForwardSDMolSupplier(fh)):
                if m is None:
                    # 🔴 2026-09-15：原来这里直接 `continue`，SDF 解析失败**永远不计数**，
                    #    于是无论文件多烂都报"解析失败 0"。必须 yield 出去让主循环计数。
                    yield None, ""
                    continue
                if True:
                    rid = (m.GetProp("_Name") or "").strip() if m.HasProp("_Name") else ""
                    if not rid:
                        # 🔴 Enamine 砌块 SDF 的真实字段名是 **Catalog_ID（带下划线）**，
                        #    而且第一行分子名是空的 → _Name 取不到东西。
                        #    2026-09-15 实测：漏了这个名字，nn_ref_id 会退化成 "ref123456"，
                        #    目录号丢光，结果既不能下单也没法给师兄核对。变体全列上。
                        for tag in ("Catalog_ID", "Catalog ID", "CatalogID", "catalog_id",
                                    "ID", "Id", "id", "idnumber", "ID_INDEX", "Code",
                                    "EN", "Enamine_ID", "PlateID"):
                            if m.HasProp(tag):
                                v = (m.GetProp(tag) or "").strip()
                                if v:
                                    rid = v
                                    break
                    yield m, (rid or f"ref{i}")
        finally:
            fh.close()
        return

    op = gzip.open if gz else open
    with op(path, "rt", encoding="utf-8", errors="replace", newline="") as fh:
        if base.endswith((".csv", ".tsv")):
            reader = csv.reader(fh, delimiter="," if base.endswith(".csv") else "\t")
        else:
            reader = (ln.split() for ln in fh)
        for i, parts in enumerate(reader):
            if len(parts) <= smiles_col:
                continue
            smi = parts[smiles_col].strip()
            if not smi or smi.lower() in ("smiles", "smile", "canonical_smiles", "structure"):
                continue
            m = Chem.MolFromSmiles(smi)
            if m is None:
                yield None, ""
                continue
            rid = parts[id_col].strip() if len(parts) > id_col else ""
            yield m, (rid or f"ref{i}")


def load_generated(gen_root: str, strip_salts: bool, use_inchikey: bool):
    """<pocket>/mol_*.sdf，或单个 .smi/.sdf。同一分子多口袋出现只算一次。"""
    records, n_read, n_bad = {}, 0, 0

    def add(mol, pocket):
        nonlocal n_read, n_bad
        n_read += 1
        m, ident, flat = prep(mol, strip_salts, use_inchikey)
        if m is None:
            n_bad += 1
            return
        smi = Chem.MolToSmiles(m)
        r = records.get(smi)
        if r is None:
            records[smi] = {"mol": m, "smiles": smi, "ident": ident,
                            "ident_flat": flat, "pockets": {pocket}}
        else:
            r["pockets"].add(pocket)

    if os.path.isfile(gen_root):
        low = gen_root.lower()
        if low.endswith((".sdf", ".sdf.gz")):
            fh = gzip.open(gen_root, "rb") if low.endswith(".gz") else open(gen_root, "rb")
            try:
                for m in Chem.ForwardSDMolSupplier(fh):
                    add(m, "-")
            finally:
                fh.close()
        else:
            with open(gen_root, "rt", encoding="utf-8", errors="replace") as fh:
                for line in fh:
                    p = line.split()
                    if p:
                        add(Chem.MolFromSmiles(p[0]), "-")
    else:
        for pat in (("*", "*.sdf"), ("*.sdf",), ("**", "*.sdf")):
            sdfs = sorted(glob.glob(os.path.join(gen_root, *pat), recursive=True))
            if sdfs:
                break
        if not sdfs:
            raise SystemExit(f"[fatal] {gen_root} 下找不到任何 .sdf")
        for p in sdfs:
            pocket = os.path.basename(os.path.dirname(p))
            with open(p, "rb") as fh:
                for m in Chem.ForwardSDMolSupplier(fh):
                    add(m, pocket)

    return records, n_read, n_bad


# ------------------------------------------------------------------ 主流程
def main():
    ap = argparse.ArgumentParser(description="门控后分子/片段 vs Enamine 参考库")
    ap.add_argument("--gen_root", required=True)
    ap.add_argument("--ref", required=True, help="参考库 .smi/.csv/.tsv/.sdf（可 .gz）")
    ap.add_argument("--out_dir", required=True)
    ap.add_argument("--ref_smiles_col", type=int, default=0)
    ap.add_argument("--ref_id_col", type=int, default=1)
    ap.add_argument("--radius", type=int, default=2)
    ap.add_argument("--n_bits", type=int, default=2048)
    ap.add_argument("--chunk", type=int, default=200_000)
    ap.add_argument("--max_ref", type=int, default=0)
    ap.add_argument("--top_n", type=int, default=500)
    ap.add_argument("--no_strip_salts", action="store_true")
    ap.add_argument("--use_inchikey", action="store_true")
    ap.add_argument("--scaffold", action="store_true",
                    help="整分子的 Murcko 骨架命中（要对每个参考分子算骨架，慢）")
    ap.add_argument("--fragments", action="store_true",
                    help="BRICS 片段级比较 —— 参考库是砌块时**必开**")
    ap.add_argument("--frag_min_heavy", type=int, default=5)
    ap.add_argument("--rank_by", default="path_tanimoto",
                    choices=["path_tversky", "path_tanimoto", "ecfp4_tversky", "ecfp4_tanimoto"],
                    help="片段排序用哪个指标。**默认 path_tanimoto**（Enamine 官方 API 口径）。"
                         "⚠ 不要用 path_tversky 排序 —— 它在真实规模上动态范围被压扁，"
                         "理由和实测数字见文件头「2026-09-15 真实数据推翻了默认口径」。")
    ap.add_argument("--tversky_a", type=float, default=1.0)
    ap.add_argument("--tversky_b", type=float, default=0.0)
    ap.add_argument("--min_onbits_path", type=int, default=25,
                    help="pathFP on-bit 下界（排序用 path_* 时生效）。pathFP 位数约为 ECFP4 的 3–4 倍："
                         "苯 ECFP4 3 / path 12，哌嗪 6 / 22，吡啶 9 / 31 —— 所以阈值不能共用。")
    ap.add_argument("--min_onbits", type=int, default=8,
                    help="片段 ECFP4 on-bit 少于这个数就标 low_info=1 —— 它的 Tversky 虚高不可信"
                         "（苯只有 3 个位，对吡啶能刷到 1.000）。只标记不过滤。")
    ap.add_argument("--substruct", action="store_true",
                    help="做真子结构匹配（pattern-FP 无假阴性预筛 + HasSubstructMatch），"
                         "产出**客观标签**而不是又一个有争议的度量。"
                         "实测 3500 片段 × 110 万砌块 ≈ **1 小时**（pattern FP 另 1 分钟，内存 <0.5GB）—— "
                         "比早先纸面外推的 2.6 小时便宜得多，因为 pattern FP 预筛通过率只有 ~2%。"
                         "默认找**最贴合**（重原子数最接近）的那个砌块并给出 substruct_coverage。")
    ap.add_argument("--substruct_fast", action="store_true",
                    help="配合 --substruct：命中第一个就停（≈0.1 小时），但记下的砌块是随意的、"
                         "substruct_coverage 没有意义。只在赶时间时用。")
    ap.add_argument("--progress", type=int, default=1_000_000)
    ap.add_argument("--frag_shard", default="",
                    help="片段分片并行，格式 i/N（如 0/8）。把 3536 个片段按 i::N 切开，"
                         "**每个分片独立跑全库**，互不依赖，跑完用 merge_shards.py 合并。"
                         "⚠ 本脚本是**纯 CPU 单线程**（RDKit C++），GPU 用不上；"
                         "想用满机器就开 N 个进程，N ≈ 空闲核数。"
                         "分片模式下**跳过整分子级**（那张表在砌块参考库下本来就不该用）。")
    args = ap.parse_args()

    os.makedirs(args.out_dir, exist_ok=True)
    fpm = FPMaker(args.radius, args.n_bits)
    strip = not args.no_strip_salts
    TA, TB = args.tversky_a, args.tversky_b

    # ---- 生成侧 ----------------------------------------------------------
    print(f"[1/4] 读生成分子：{args.gen_root}", flush=True)
    records, n_read, n_bad = load_generated(args.gen_root, strip, args.use_inchikey)
    if not records:
        raise SystemExit("[fatal] 一个合法分子都没读到")
    gen = list(records.values())
    for r in gen:
        r["fp_m"], r["fp_p"] = fpm(r["mol"])
        # 🔴 整分子级也要两个指标各自独立取 max（原来 nn_ptan 记的是
        #    "ECFP4 最近邻处的 path 值"，不是 path 的最近邻）。
        r.update(nn_tan=0.0, nn_ptan=0.0, nn_ref_smiles="", nn_ref_id="",
                 exact_hit=0, skeleton_hit=0, hit_ref_id="", scaf_hit=0)
    gen_fpm = [r["fp_m"] for r in gen]
    gen_fpp = [r["fp_p"] for r in gen]

    ident2idx, flat2idx = defaultdict(list), defaultdict(list)
    for i, r in enumerate(gen):
        ident2idx[r["ident"]].append(i)
        flat2idx[r["ident_flat"]].append(i)

    scaf2idx = defaultdict(list)
    if args.scaffold:
        for i, r in enumerate(gen):
            r["scaffold"] = murcko(r["mol"])
            if r["scaffold"]:
                scaf2idx[r["scaffold"]].append(i)

    # ⚠ 这四个必须在 if args.fragments 之外初始化 —— flush_chunk 是闭包，
    #   不开 --fragments 时也会引用它们（2026-09-12 回归抓到的 NameError）。
    frags, frag_fpm, frag_fpp, frag_pats = [], [], [], []
    fident2idx = defaultdict(list)
    if args.fragments:
        seen = {}
        for r in gen:
            for s in brics_frags(r["mol"], args.frag_min_heavy):
                d = seen.get(s)
                if d is None:
                    fm = Chem.MolFromSmiles(s)
                    if fm is None:
                        continue
                    _, fid, _ = prep(fm, False, args.use_inchikey)
                    if fid is None:
                        continue
                    _m, _p = fpm(fm)
                    seen[s] = d = {"smiles": s, "mol": fm, "fp_m": _m, "fp_p": _p,
                                   "ident": fid, "n_heavy": fm.GetNumHeavyAtoms(),
                                   "n_onbits": int(_m.GetNumOnBits()),
                                   "n_onbits_path": int(_p.GetNumOnBits()), "from_mols": 0,
                                   "pockets": set(),
                                   # 🔴 每个指标一份独立的 (score, ref_smiles, ref_id)。
                                   #    原来四个指标共用排序指标的 argmax → 换列重排是假的。
                                   "nn": {k: {"s": 0.0, "smi": "", "id": ""} for k in METRICS},
                                   "nn_ref_smiles": "", "nn_ref_id": "",
                                   "exact_hit": 0, "substruct_hit": 0, "substruct_ref_id": "",
                                   "substruct_cov": 0.0, "substruct_ref_smiles": ""}
                    # 🔴 low_info 必须跟着**排序实际使用的指纹**走。
                    #    原来恒用 ECFP4 位数，但排序已改 pathFP → 标记的和排序的不是一回事。
                    d["low_info"] = int(d["n_onbits_path"] < args.min_onbits_path
                                        if args.rank_by.startswith("path")
                                        else d["n_onbits"] < args.min_onbits)
                    frags.append(d)
                d["from_mols"] += 1
                d["pockets"] |= r["pockets"]
        frag_fpm = [d["fp_m"] for d in frags]
        frag_fpp = [d["fp_p"] for d in frags]
        for i, d in enumerate(frags):
            fident2idx[d["ident"]].append(i)
        if args.substruct:
            frag_pats = [Chem.PatternFingerprint(d["mol"]) for d in frags]
        print(f"      BRICS 片段 {len(frags)} 个（≥{args.frag_min_heavy} 重原子）", flush=True)
        if args.substruct:
            mode = "命中即停(fast)" if args.substruct_fast else "找最贴合的砌块"
            est = (0.1 if args.substruct_fast else 1.0) * (len(frags) / 3500.0)
            print(f"      --substruct 已开（{mode}）：110 万量级参考库预计额外 ~{est:.1f} 小时"
                  f"（实测外推，非纸面估算）", flush=True)

    # 分片**之前**的片段总数：写进每个分片的 summary，给 merge_shards 当独立校验基准
    # （各分片 n_unique 之和必须正好等于它；少一个就是有分片没跑完或切错了）。
    n_frags_all = len(frags)

    shard_i, shard_n = 0, 1
    if args.frag_shard:
        try:
            shard_i, shard_n = (int(x) for x in args.frag_shard.split("/"))
        except Exception:
            raise SystemExit("[fatal] --frag_shard 格式是 i/N，例如 0/8")
        if not (0 <= shard_i < shard_n):
            raise SystemExit(f"[fatal] --frag_shard {args.frag_shard} 越界")
        if not args.fragments:
            raise SystemExit("[fatal] --frag_shard 只在 --fragments 下有意义")
        # 先按 SMILES 排序保证各分片看到的顺序一致，再 i::N 切
        frags.sort(key=lambda d: d["smiles"])
        frags = frags[shard_i::shard_n]
        frag_fpm = [d["fp_m"] for d in frags]
        frag_fpp = [d["fp_p"] for d in frags]
        frag_pats = [Chem.PatternFingerprint(d["mol"]) for d in frags] if args.substruct else []
        fident2idx = defaultdict(list)
        for i, d in enumerate(frags):
            fident2idx[d["ident"]].append(i)
        gen_fpm, gen_fpp = [], []          # 分片模式跳过整分子级
        # 🔴 整分子级的三张查找表也要清空。分片模式下 molecule_level 最终被丢弃，
        #    但只要这三个 dict 非空，参考库的每一条都要白查一次表；
        #    scaf2idx 更贵 —— 它让 murcko(m) 对 110 万参考分子各算一遍，
        #    N 个分片就是 N 遍纯浪费。清空后 `if scaf2idx:` 直接短路。
        ident2idx, flat2idx, scaf2idx = {}, {}, {}
        print(f"      分片 {shard_i}/{shard_n}：本进程只算 {len(frags)} 个片段"
              f"（整分子级已跳过）", flush=True)

    n_pockets = len({p for r in gen for p in r["pockets"]})
    print(f"      读入 {n_read} 条，解析失败 {n_bad}，去重后 {len(gen)} 个唯一分子，"
          f"覆盖 {n_pockets} 个口袋", flush=True)

    # ---- 参考侧（流式） ---------------------------------------------------
    print(f"[2/4] 流式扫参考库：{args.ref}", flush=True)
    n_ref = n_ref_bad = 0
    buf_fpm, buf_fpp, buf_smi, buf_id, buf_mol, buf_pat = [], [], [], [], [], []

    def flush_chunk():
        if not buf_fpm:
            return
        # 整分子：ECFP4 / pathFP 两个 Tanimoto **各自**取 max
        for i, fp in enumerate(gen_fpm):
            tan = DataStructs.BulkTanimotoSimilarity(fp, buf_fpm)
            b = max(range(len(tan)), key=tan.__getitem__)
            if tan[b] > gen[i]["nn_tan"]:
                gen[i].update(nn_tan=tan[b], nn_ref_smiles=buf_smi[b], nn_ref_id=buf_id[b])
            ptan = DataStructs.BulkTanimotoSimilarity(gen_fpp[i], buf_fpp)
            pb = max(range(len(ptan)), key=ptan.__getitem__)
            if ptan[pb] > gen[i]["nn_ptan"]:
                gen[i]["nn_ptan"] = ptan[pb]
        # 片段：四个指标**各自**取自己的最近邻（不是共用排序指标的 argmax）
        for i in range(len(frag_fpm)):
            vals = {
                "ecfp4_tanimoto": DataStructs.BulkTanimotoSimilarity(frag_fpm[i], buf_fpm),
                "ecfp4_tversky":  DataStructs.BulkTverskySimilarity(frag_fpm[i], buf_fpm, TA, TB),
                "path_tanimoto":  DataStructs.BulkTanimotoSimilarity(frag_fpp[i], buf_fpp),
                "path_tversky":   DataStructs.BulkTverskySimilarity(frag_fpp[i], buf_fpp, TA, TB),
            }
            nn = frags[i]["nn"]
            for mname, v in vals.items():
                b = max(range(len(v)), key=v.__getitem__)
                if v[b] > nn[mname]["s"]:
                    nn[mname] = {"s": v[b], "smi": buf_smi[b], "id": buf_id[b]}
            top = nn[args.rank_by]
            frags[i]["nn_ref_smiles"], frags[i]["nn_ref_id"] = top["smi"], top["id"]
            if args.substruct and frags[i]["substruct_cov"] < 0.999:
                # 🔴 找**最贴合**的砌块，不是第一个碰到的。
                #    substruct_coverage = 片段重原子 / 砌块重原子：
                #      ≈1.0 → 砌块几乎就是这个片段本身（可直接买）
                #      ≈0.3 → 片段只是某个大砌块的一小块，"被包含"这件事没有信息量
                #              （苯被一堆砌块包含，但那不说明苯可以当砌块买）
                #    coverage 已经 ≈1.0 的片段跳过，省时间。
                fpat = frag_pats[i]
                fmol = frags[i]["mol"]
                nh_f = frags[i]["n_heavy"]
                for j, bp in enumerate(buf_pat):
                    # pattern FP 是子结构的**无假阴性**筛：片段的位必须是砌块位的子集
                    if not DataStructs.AllProbeBitsMatch(fpat, bp):
                        continue
                    nh_b = buf_mol[j].GetNumHeavyAtoms()
                    cov = nh_f / nh_b if nh_b else 0.0
                    if cov <= frags[i]["substruct_cov"]:
                        continue                      # 不比已有的更贴合，不用真做匹配
                    if buf_mol[j].HasSubstructMatch(fmol):
                        frags[i].update(substruct_hit=1, substruct_cov=cov,
                                        substruct_ref_id=buf_id[j],
                                        substruct_ref_smiles=buf_smi[j])
                        if args.substruct_fast or cov >= 0.999:
                            break
        for b in (buf_fpm, buf_fpp, buf_smi, buf_id, buf_mol, buf_pat):
            b.clear()

    for m_raw, rid in iter_ref(args.ref, args.ref_smiles_col, args.ref_id_col):
        if args.max_ref and n_ref >= args.max_ref:
            break
        m, ident, flat = prep(m_raw, strip, args.use_inchikey)
        if m is None:
            n_ref_bad += 1
            continue
        n_ref += 1
        for i in ident2idx.get(ident, ()):
            gen[i]["exact_hit"] = 1
            if not gen[i]["hit_ref_id"]:
                gen[i]["hit_ref_id"] = rid
        for i in flat2idx.get(flat, ()):
            gen[i]["skeleton_hit"] = 1
            if not gen[i]["hit_ref_id"]:
                gen[i]["hit_ref_id"] = rid
        for i in fident2idx.get(ident, ()):
            frags[i]["exact_hit"] = 1
        if scaf2idx:
            for i in scaf2idx.get(murcko(m), ()):
                gen[i]["scaf_hit"] = 1
        _m, _p = fpm(m)
        buf_fpm.append(_m); buf_fpp.append(_p)
        buf_smi.append(Chem.MolToSmiles(m)); buf_id.append(rid)
        if args.substruct:
            buf_mol.append(m); buf_pat.append(Chem.PatternFingerprint(m))
        if len(buf_fpm) >= args.chunk:
            flush_chunk()
        if args.progress and n_ref % args.progress == 0:
            print(f"      ...已扫 {n_ref:,}", flush=True)
    flush_chunk()
    print(f"      参考库有效 {n_ref:,}，解析失败 {n_ref_bad:,}", flush=True)
    if n_ref == 0:
        raise SystemExit("[fatal] 参考库一个分子都没读出来 —— 检查 --ref_smiles_col")

    # ---- 输出 ------------------------------------------------------------
    print("[3/4] 写结果", flush=True)
    W = lambda p: open(os.path.join(args.out_dir, p), "w", newline="", encoding="utf-8")

    mcols = ["rank", "smiles", "nn_ecfp4_tanimoto", "nn_path_tanimoto", "nn_ref_smiles", "nn_ref_id",
             "exact_hit", "skeleton_hit", "hit_ref_id", "n_pockets", "pockets"]
    if args.scaffold:
        mcols += ["scaffold", "scaf_hit"]
    ranked = sorted(gen, key=lambda d: -d["nn_tan"]) if not args.frag_shard else []
    for fname, subset in ((("per_molecule.csv", ranked),
                           ("top_similar.csv", ranked[:max(0, args.top_n)]))
                          if not args.frag_shard else ()):
        with W(fname) as fh:
            w = csv.writer(fh); w.writerow(mcols)
            for k, r in enumerate(subset, 1):
                row = [k, r["smiles"], f"{r['nn_tan']:.4f}", f"{r['nn_ptan']:.4f}",
                       r["nn_ref_smiles"], r["nn_ref_id"], r["exact_hit"],
                       r["skeleton_hit"], r["hit_ref_id"], len(r["pockets"]),
                       ";".join(sorted(r["pockets"]))]
                if args.scaffold:
                    row += [r.get("scaffold", ""), r["scaf_hit"]]
                w.writerow(row)

    if args.fragments:
        # 每个指标一列分数 + 一列它自己的最近邻 ID（四个指标可能指向不同砌块，
        # 这本身就是信息）。ref_smiles 只给排序指标那个，免得列爆炸。
        fcols = (["rank", "fragment_smiles", "n_heavy",
                  "n_onbits_ecfp4", "n_onbits_path", "low_info"]
                 + [f"nn_{k}" for k in METRICS]
                 + [f"nnref_{k}" for k in METRICS]
                 + ["nn_ref_smiles", "exact_hit", "n_source_mols", "pockets"])
        if args.substruct:
            fcols += ["substruct_hit", "substruct_coverage",
                      "substruct_ref_id", "substruct_ref_smiles"]
        # 🔴 第二关键字 smiles：同分数的片段在单进程和合并分片下要排成同一个顺序，
        #    否则 fragments.csv 的名次会随输入顺序漂，复跑对不上。
        franked = sorted(frags, key=lambda d: (-d["nn"][args.rank_by]["s"], d["smiles"]))
        # 分片模式只写 fragments.csv：分片里的 "top_n" 是**该分片内**的前 N，
        # 不是全局前 N，放在目录里只会被误当成结果看。全局 top 由 merge_shards 产出。
        _outs = (("fragments.csv", franked),) if args.frag_shard else \
                (("fragments.csv", franked),
                 ("top_fragments.csv", franked[:max(0, args.top_n)]))
        for fname, subset in _outs:
            with W(fname) as fh:
                w = csv.writer(fh); w.writerow(fcols)
                for k, d in enumerate(subset, 1):
                    row = ([k, d["smiles"], d["n_heavy"], d["n_onbits"],
                            d["n_onbits_path"], d["low_info"]]
                           + [f"{d['nn'][m]['s']:.4f}" for m in METRICS]
                           + [d["nn"][m]["id"] for m in METRICS]
                           + [d["nn_ref_smiles"], d["exact_hit"], d["from_mols"],
                              ";".join(sorted(d["pockets"]))])
                    if args.substruct:
                        row += [d["substruct_hit"], f"{d['substruct_cov']:.3f}",
                                d["substruct_ref_id"], d["substruct_ref_smiles"]]
                    w.writerow(row)

    # ---- 汇总 ------------------------------------------------------------
    print("[4/4] 汇总", flush=True)

    def dist(vals):
        v = sorted(vals)
        if not v:
            return None
        n = len(v)
        q = lambda p: v[min(n - 1, max(0, int(round(p * (n - 1)))))]
        return {"min": v[0], "q25": q(.25), "median": q(.5), "q75": q(.75),
                "q90": q(.90), "max": v[-1], "mean": sum(v) / n,
                "frac_ge": {f"{t:.1f}": sum(1 for x in v if x >= t) / n
                            for t in (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)}}

    summary = {
        "gen_root": args.gen_root, "ref": args.ref,
        "fingerprint": f"Morgan r={args.radius} nBits={args.n_bits} (ECFP{2*args.radius})",
        "identity_key": "InChIKey" if args.use_inchikey else "canonical SMILES",
        "fingerprints": "ECFP4 (Morgan r=2) + pathFP (RDKitFP, Enamine 官方口径)",
        "fragment_rank_by": args.rank_by,
        "tversky": {"alpha": TA, "beta": TB},
        "n_gen_raw": n_read, "n_gen_unique": len(gen), "n_gen_unparsable": n_bad,
        "n_pockets": n_pockets, "n_ref": n_ref, "n_ref_unparsable": n_ref_bad,
        "frag_shard": args.frag_shard or None,
        "molecule_level": {} if args.frag_shard else
                          {"nn_ecfp4_tanimoto": dist([r["nn_tan"] for r in gen]),
                           "nn_path_tanimoto": dist([r["nn_ptan"] for r in gen]),
                           "n_exact_hit": sum(r["exact_hit"] for r in gen),
                           "n_skeleton_hit": sum(r["skeleton_hit"] for r in gen)},
    }
    if args.scaffold and summary["molecule_level"]:
        summary["molecule_level"]["n_scaffold_hit"] = sum(r["scaf_hit"] for r in gen)
    # 🔴 条件不能带 frags：空分片（i 大于片段总数时会出现）如果不写 fragment_level，
    #    merge_shards.py 读 s["fragment_level"]["n_unique"] 会 KeyError 崩在合并那一步，
    #    而那时候八个进程已经跑了几个小时。空分片照样写，n_unique=0、分布为 null。
    if args.fragments:
        summary["fragment_level"] = {
            "n_unique": len(frags),
            "min_heavy_atoms": args.frag_min_heavy,
            **{f"nn_{m}": dist([d["nn"][m]["s"] for d in frags]) for m in METRICS},
            # 注意：BRICS 拆解发生在分片**之前**，所以这个数是全体分子的失败数，
            # 每个分片都记着同一个值。合并时取 max 而不是求和（求和会 ×N）。
            "n_brics_failed_mols": BRICS_FAIL[0],
            "n_frags_all_shards": n_frags_all,
            "n_exact_hit": sum(d["exact_hit"] for d in frags),
            "min_onbits": args.min_onbits,
            "n_low_info": sum(d["low_info"] for d in frags),
        }
        if args.substruct:
            covs = [d["substruct_cov"] for d in frags if d["substruct_hit"]]
            summary["fragment_level"]["substructure"] = {
                "n_hit": sum(d["substruct_hit"] for d in frags),
                "n_cov_ge_0.9": sum(1 for c in covs if c >= 0.9),
                "n_cov_ge_0.7": sum(1 for c in covs if c >= 0.7),
                "n_cov_lt_0.5": sum(1 for c in covs if c < 0.5),
                "coverage": dist(covs) if covs else None,
            }

    with W("summary.json") as fh:
        json.dump(summary, fh, indent=2, ensure_ascii=False)

    print("\n" + "=" * 66)
    print(f"生成 {len(gen)} 个唯一分子（{n_pockets} 口袋） vs 参考库 {n_ref:,}")
    if args.fragments and frags:
        f = summary["fragment_level"]
        print(f"\n【片段级】{f['n_unique']} 个唯一 BRICS 片段，排序依据 **{args.rank_by}**")
        print("  （四个指标各自独立取最近邻，可放心换列重排）")
        for m in METRICS:
            q = f[f"nn_{m}"]
            mark = " ←排序" if m == args.rank_by else ""
            print(f"  {m:16s} 中位 {q['median']:.3f}  [{q['q25']:.3f}, {q['q75']:.3f}]  "
                  f"q90 {q['q90']:.3f}  max {q['max']:.3f}{mark}")
        rq = f[f"nn_{args.rank_by}"]
        print("  排序指标各阈值占比： " + "  ".join(f"≥{k}:{v*100:.0f}%"
                                              for k, v in rq["frac_ge"].items()))
        if f["n_brics_failed_mols"]:
            print(f"  ⚠ BRICS 拆解抛异常的分子：{f['n_brics_failed_mols']} 个（这些被少拆了）")
        print(f"  库里已有该片段: {f['n_exact_hit']} / {f['n_unique']}")
        _topk = sorted(frags, key=lambda d: -d["nn"][args.rank_by]["s"])[:max(0, args.top_n)]
        _tl = sum(d["low_info"] for d in _topk)
        print(f"  ⚠ low_info（on-bit<{args.min_onbits}，Tversky 虚高不可信）: "
              f"{f['n_low_info']} / {f['n_unique']}，其中落在 top{len(_topk)} 里的有 {_tl} 个")
        if args.substruct:
            sb = f["substructure"]
            print(f"\n  【客观标签 · 子结构】是某砌块的真子结构: {sb['n_hit']} / {f['n_unique']}")
            print(f"    其中 coverage≥0.9（砌块几乎就是该片段本身，可直接买）: {sb['n_cov_ge_0.9']}")
            print(f"        coverage≥0.7                                  : {sb['n_cov_ge_0.7']}")
            print(f"        coverage<0.5（只是大砌块的一小块，信息量低）    : {sb['n_cov_lt_0.5']}")
    if summary["molecule_level"]:
        m = summary["molecule_level"]["nn_ecfp4_tanimoto"]
        print(f"\n【整分子级 · 参考】ECFP4 Tanimoto 中位 {m['median']:.3f}  max {m['max']:.3f}")
        print("  ⚠ 参考库若是砌块（<20 重原子），这一行是跨尺寸比较，排的是尺寸不是化学，别用。")
    print("=" * 66)
    if args.frag_shard:
        print(f"\n⚠ 这是分片 {args.frag_shard} 的**局部**结果，上面的中位数/占比都只统计了"
              f"本分片的 {len(frags)} 个片段，不能当结论看。")
        print(f"  等 {shard_n} 个分片全跑完后合并：")
        print(f"    python tools/merge_shards.py --shards <{shard_n} 个分片目录> --out <合并目录>")
        print(f"  本分片产出 → {os.path.join(args.out_dir, 'fragments.csv')}")
    else:
        tgt = "top_fragments.csv" if args.fragments else "top_similar.csv"
        print(f"\n主交付物 → {os.path.join(args.out_dir, tgt)}")


if __name__ == "__main__":
    main()
