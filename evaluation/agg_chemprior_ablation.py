#!/usr/bin/env python3

import csv
import math
import os
import sys
from math import comb

METRICS = [
    ('mean_tanimoto',     True,  'Tanimoto'),
    ('tanimoto_hit_rate', True,  'Tanimoto命中率'),
    ('mean_QED',          True,  'QED'),
    ('mean_SA',           False, 'SA(raw,↓)'),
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
             '> Metrics use the same paired pocket set. Delta = withChem - noChem.',
             '> Paired t statistics and two-sided sign-test P values are reported.', '',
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
        verdict = ('Paired |t| > 2 and sign-test P < 0.05' if (abs(t) > 2 and sp < 0.05) else
                   'Sign-test P < 0.05; paired |t| <= 2' if sp < 0.05 else
                   'Paired |t| > 2; sign-test P >= 0.05' if abs(t) > 2 else
                   'Paired |t| <= 2 and sign-test P >= 0.05')
        lines += ['', f'>>> Tanimoto: withChem 比 noChem 高 {md:+.3f}（相对 {rel:+.1f}%），'
                      f'配对 t={t:+.2f}，符号检验 p={sp:.3f}（{better}/{len(nz)} 个口袋更优，n={n}）。'
                      f' **{verdict}**']

    if only_a or only_b:
        lines += ['', f'> Unpaired productive pockets: withChem-only {only_a}; noChem-only {only_b}. Absolute count difference: {abs(len(only_a) - len(only_b))}.']

    txt = '\n'.join(lines) + '\n'
    if out:
        open(out, 'w').write(txt)
        pc = os.path.splitext(out)[0] + '_pairs.csv'
        with open(pc, 'w', newline='') as fh:
            w = csv.DictWriter(fh, fieldnames=['pocket_id', 'metric', 'name', 'withChem',
                                               'noChem', 'delta', 'bigger_is_better'])
            w.writeheader()
            w.writerows(pairs_rows)
        print(f'[ok] Paired pocket results: {pc}; rows: {len(pairs_rows)}')
    print(txt)


if __name__ == '__main__':
    if len(sys.argv) < 3:
        sys.exit("用法: python agg_chemprior_ablation.py <withChem.csv> <noChem.csv> [out.md]")
    main(sys.argv[1], sys.argv[2], sys.argv[3] if len(sys.argv) > 3 else None)
