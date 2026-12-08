"""Aggregate evaluate.py JSON outputs into a markdown table (mean and min-max over seeds, pooled Wilson CI).

  python scripts/unicycle/summarize.py --glob "unicycle_results/test_D_*.json" --out unicycle_results/table_D.md
Files are grouped by label = filename without the trailing _s<seed>.json.
"""
import argparse
import glob
import json
import math
import os
import re
from collections import defaultdict


def wilson(k, n, z=1.96):
    if n == 0:
        return (float('nan'), float('nan'))
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return c - h, c + h


def fmt(vals, pct=True):
    if not vals:
        return '-'
    m = sum(vals) / len(vals)
    if pct:
        s = '%.1f' % (100 * m)
        if len(vals) > 1:
            s += ' (%.0f–%.0f)' % (100 * min(vals), 100 * max(vals))
        return s
    s = '%.2f' % m
    if len(vals) > 1:
        s += ' (%.2f–%.2f)' % (min(vals), max(vals))
    return s


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--glob', action='append', required=True)
    ap.add_argument('--out', default=None)
    ap.add_argument('--title', default='')
    a = ap.parse_args()
    groups = defaultdict(list)
    for g in a.glob:
        for f in sorted(glob.glob(g)):
            label = re.sub(r'_s\d+\.json$', '', os.path.basename(f)).replace('.json', '')
            groups[label].append(json.load(open(f)))
    lines = []
    if a.title:
        lines += ['**%s**' % a.title, '']
    lines += ['| policy | seeds | episodes | success % | collision % | ped.-induced coll. % | timeout % | success 95% CI (pooled) | nav time [s] | path / straight | min gap [m] | intrusion % |',
              '|---|---|---|---|---|---|---|---|---|---|---|---|']
    for label, rs in groups.items():
        S = [r['summary'] for r in rs]
        n = sum(s['episodes'] for s in S)
        k = sum(round(s['success'] * s['episodes']) for s in S)
        lo, hi = wilson(k, n)
        lines.append('| %s | %d | %d | %s | %s | %s | %s | %.1f–%.1f | %s | %s | %s | %s |' % (
            label, len(S), n, fmt([s['success'] for s in S]), fmt([s['collision'] for s in S]),
            fmt([s['pedestrian_induced_collision'] for s in S if 'pedestrian_induced_collision' in s]),
            fmt([s['timeout'] for s in S]), 100 * lo, 100 * hi, fmt([s['nav_time'] for s in S], False),
            fmt([s['path_ratio'] for s in S if s['path_ratio'] == s['path_ratio']], False),
            fmt([s['min_gap'] for s in S if s['min_gap'] == s['min_gap'] and s['min_gap'] < 100], False),
            fmt([s['intrusion'] for s in S])))
    text = '\n'.join(lines) + '\n'
    print(text)
    if a.out:
        with open(a.out, 'w', encoding='utf-8') as f:
            f.write(text)


if __name__ == '__main__':
    main()
