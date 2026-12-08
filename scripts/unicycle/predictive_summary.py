"""Summarize predictive controller panels and matched-seed confidence intervals."""

import argparse
import json
from pathlib import Path

import numpy as np

from next_phase_summary import wilson
from next_phase import SCENES


def paired_interval(new, baseline, outcome, block_size):
    def values(episodes):
        return np.array([e['outcome'] == outcome for e in episodes], dtype=float)
    delta = values(new) - values(baseline)
    blocks = delta.reshape(-1, block_size).mean(axis=1)
    samples = np.random.default_rng(8131).integers(0, len(blocks), (10000, len(blocks)))
    low, high = np.quantile(blocks[samples].mean(axis=1), [0.025, 0.975])
    return [100 * n for n in (delta.mean(), low, high)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('reference', type=Path)
    parser.add_argument('panels', nargs='+', type=Path)
    parser.add_argument('--block-size', type=int, default=12)
    parser.add_argument('--limit', type=int, help='compare the same prefix of each seed panel')
    args = parser.parse_args()
    for scene in SCENES:
        ref_path = args.reference / f'{scene}.json'
        if not ref_path.exists():
            continue
        ref = json.loads(ref_path.read_text())['episodes'][:args.limit]
        for panel in [args.reference, *args.panels]:
            path = panel / f'{scene}.json'
            if not path.exists():
                continue
            raw = json.loads(path.read_text())
            eps = raw['episodes'][:args.limit]
            if [e['seed'] for e in eps] != [e['seed'] for e in ref]:
                raise ValueError(f'Seed mismatch in {path}')
            s = raw['summary']
            success, collision, timeout = [sum(e['outcome'] == label for e in eps)
                                           for label in ('ReachGoal', 'Collision', 'Timeout')]
            ci = wilson(success, len(eps))
            row = {'scene': scene, 'panel': panel.name, 'n': len(eps),
                   'success': success / len(eps), 'collision': collision / len(eps), 'timeout': timeout / len(eps),
                   'success_wilson_95': ci, 'planner_p95_ms': s.get('planner_p95_ms'),
                   'intervention_rate': sum(e['interventions'] for e in eps) / sum(e['steps'] for e in eps)}
            if panel != args.reference:
                row['success_delta_pp'] = paired_interval(eps, ref, 'ReachGoal', args.block_size)
                row['collision_delta_pp'] = paired_interval(eps, ref, 'Collision', args.block_size)
            print(json.dumps(row))


if __name__ == '__main__':
    main()
