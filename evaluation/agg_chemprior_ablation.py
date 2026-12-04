#!/usr/bin/env python3
"""化学先验消融配对对照：withChem vs noChem，逐口袋配对，出均值±std + 配对 t + 符号检验。

用法: python agg_chemprior_ablation.py <withChem.csv> <noChem.csv> [out.md]
     给了 out.md 时，同时写 <out 同名>_pairs.csv（逐口袋配对明细，画图用）。

主指标 = mean_tanimoto（化学先验的专一效应）；附 tanimoto_hit_rate 与类药性
（QED/SA/Lipinski/validity，预期持平 = 先验不碰类药性，是干净对照）。
配对：同 pocket_id 且**两臂都真出了分子**才比，Δ = withChem − noChem。

🔴 2026-09-11 修的三处口径错（真出过事，别改回去）
--------------------------------------------------
1. **mean_SA 的方向反了**：它是 raw sascorer(1–10, **越低越好**)，旧版写 bigger=True，
   于是"n更优"那一列数的是 withChem **更差**的口袋数，结论正好反过来。
   （§1.29 记过"已改 bigger=False"，但这份拷贝里没有 —— 修复丢失过一次，所以写在这里。）
   列名也从 'SA(0-1)' 改成 'SA(raw,↓)'：值是 3.7 量级，根本不是 0–1 归一化那个。
2. **表头的 n 是 pocket_id 交集(93)，而各行实际 n 是 49**：空口袋的 pocket_id 在两个 CSV
   里都有，但指标是空值，被逐指标过滤掉了。表头因此比真实样本量大一倍，直接抄进图注就是错数。
   现在表头报"两臂都有产出的口袋数"，每行再各自报自己的 n。
3. **validity 混进了空口袋**：空口袋的 validity 是数值 0，不会被"空值过滤"挡掉，
   于是 validity 在 93 个口袋上算、其它指标在 49 个上算，两者不是同一个样本集。
   现在所有指标统一用同一个 PAIRED 集合（两臂 num_valid>0）。

另：配对 t 假设 Δ 近似正态，而逐口袋 Δ 是重尾的。所以同时报**符号检验**（精确二项，
只看 Δ 的正负、不看大小），它对重尾稳健。两个结论不一致时以符号检验为准，并在正文写明。
"""
import csv
import math
import os
import sys
from math import comb

METRICS = [  # (列名, 越大越好?, 显示名)
    ('mean_tanimoto',     True,  'Tanimoto'),
    ('tanimoto_hit_rate', True,  'Tanimoto命中率'),
    ('mean_QED',          True,  'QED'),
    ('mean_SA',           False, 'SA(raw,↓)'),        # raw sascorer，越低越好
    ('lipinski_rate',     True,  'Lipinski通过率'),
    ('validity',          True,  'validity'),
    ('mean_dock_score',   False, 'Vina(越负越好)'),
]


def load(p):
    out = {}
    for r in csv.DictReader(open(p)):
        pid = r.get('pocket_id', '')
        if not pid or r.get('error'):
            continue
        out[pid] = r
    return out


def fnum(r, k):
    v = r.get(k, '')
    try:
        return float(v)
    except Exception:
        return None


def produced(r):
    """这个口袋这一臂到底有没有出分子。空口袋的 validity 仍是 0，不能靠空值判断。"""
    nv = fnum(r, 'num_valid')
    if nv is not None:
        return nv > 0
    return fnum(r, 'mean_tanimoto') is not None


def stats(xs):
    n = len(xs)
    if n == 0:
        return (float('nan'),) * 3
    m = sum(xs) / n
    sd = math.sqrt(sum((x - m) ** 2 for x in xs) / (n - 1)) if n > 1 else 0.0
    return m, sd, n


def sign_test_p(n_better, n_ties_excluded):
    """精确二项符号检验（双侧）。n_ties_excluded = 参与比较的口袋数（已去掉 Δ==0）。"""
    n, k = n_ties_excluded, n_better
    if n == 0:
        return float('nan')
    k = max(k, n - k)
    p = sum(comb(n, i) for i in range(k, n + 1)) / 2 ** n
    return min(1.0, 2 * p)


def main(a, b, out=None):
    A, B = load(a), load(b)
    ids = sorted(set(A) & set(B))
    paired = [p for p in ids if produced(A[p]) and produced(B[p])]
    only_a = sorted(p for p in ids if produced(A[p]) and not produced(B[p]))
    only_b = sorted(p for p in ids if produced(B[p]) and not produced(A[p]))

    lines = ['# 化学先验消融：withChem vs noChem（逐口袋配对）', '',
             f'> **两臂都有产出的口袋 n = {len(paired)}**（pocket_id 交集 {len(ids)}，'
             f'其中只 withChem 有 {len(only_a)} 个、只 noChem 有 {len(only_b)} 个）。',
             '> 所有指标用同一个配对集合。Δ = withChem − noChem。'
             ' 主指标 Tanimoto；类药性预期持平。',
             '> 配对 t 假设 Δ 正态，逐口袋 Δ 重尾时以**符号检验**为准。', '',
             '| 指标 | withChem (mean±std) | noChem (mean±std) | Δ mean | Δ std | 配对t | 符号检验p | n更优/n |',
             '|---|---|---|---|---|---|---|---|']

    pairs_rows = []
    for col, bigger, name in METRICS:
        use = [p for p in paired
               if fnum(A[p], col) is not None and fnum(B[p], col) is not None]
        if not use:
            continue
        wa = [fnum(A[p], col) for p in use]
        wb = [fnum(B[p], col) for p in use]
        d = [x - y for x, y in zip(wa, wb)]
        ma, sa, _ = stats(wa)
        mb, sb, _ = stats(wb)
        md, sd, n = stats(d)
        t = (md / (sd / math.sqrt(n))) if (n > 1 and sd > 0) else float('nan')
        nz = [x for x in d if abs(x) > 1e-9]
        better = sum(1 for x in nz if (x > 0) == bigger)
        sp = sign_test_p(better, len(nz))
        lines.append(f'| {name} | {ma:.3f}±{sa:.3f} | {mb:.3f}±{sb:.3f} | '
                     f'{md:+.3f} | {sd:.3f} | {t:+.2f} | {sp:.3f} | {better}/{len(nz)} |')
        for p, x, y in zip(use, wa, wb):
            pairs_rows.append({'pocket_id': p, 'metric': col, 'name': name,
                               'withChem': x, 'noChem': y, 'delta': x - y,
                               'bigger_is_better': int(bigger)})

    # 结论行（针对 Tanimoto）
    use = [p for p in paired
           if fnum(A[p], 'mean_tanimoto') is not None and fnum(B[p], 'mean_tanimoto') is not None]
    if use:
        dt = [fnum(A[p], 'mean_tanimoto') - fnum(B[p], 'mean_tanimoto') for p in use]
        md, sd, n = stats(dt)
        t = (md / (sd / math.sqrt(n))) if (n > 1 and sd > 0) else float('nan')
        base = sum(fnum(B[p], 'mean_tanimoto') for p in use) / n
        rel = 100 * md / base if base else float('nan')
        nz = [x for x in dt if abs(x) > 1e-9]
        better = sum(1 for x in nz if x > 0)
        sp = sign_test_p(better, len(nz))
        verdict = ('配对 t 与符号检验都显著 ✓' if (abs(t) > 2 and sp < 0.05) else
                   '符号检验显著、配对 t 未达（Δ 重尾，以符号检验为准）' if sp < 0.05 else
                   '配对 t 显著、符号检验未达（少数口袋主导，慎报）' if abs(t) > 2 else
                   '两个检验都未达显著')
        lines += ['', f'>>> Tanimoto: withChem 比 noChem 高 {md:+.3f}（相对 {rel:+.1f}%），'
                      f'配对 t={t:+.2f}，符号检验 p={sp:.3f}（{better}/{len(nz)} 个口袋更优，n={n}）。'
                      f' **{verdict}**']

    if only_a or only_b:
        lines += ['', f'> ⚠ 覆盖率差异单独报，不要混进 Δ：只 withChem 有 {only_a}；只 noChem 有 {only_b}。'
                      f' 差 {abs(len(only_a)-len(only_b))} 个口袋时基本是噪声，别当成"化学先验影响覆盖率"。']

    txt = '\n'.join(lines) + '\n'
    if out:
        open(out, 'w').write(txt)
        pc = os.path.splitext(out)[0] + '_pairs.csv'
        with open(pc, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['pocket_id', 'metric', 'name', 'withChem',
                                               'noChem', 'delta', 'bigger_is_better'])
            w.writeheader()
            w.writerows(pairs_rows)
        print(f'[ok] 逐口袋配对明细（画图用）: {pc}  共 {len(pairs_rows)} 行')
    print(txt)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit("用法: python agg_chemprior_ablation.py <withChem.csv> <noChem.csv> [out.md]")
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
