"""Print held-out uncertainty and save the four-way pilot validation curves."""

import argparse
import csv
import json
import math
from pathlib import Path

import numpy as np

SCENES = ('empty', 'static', 'mixed', 'oblivious')


def run_label(path):
    return '_'.join(path.name.split('_')[-2:])


def wilson(success, n):
    z = 1.95996398454
    p = success / n
    denominator = 1 + z * z / n
    mid = (p + z * z / (2 * n)) / denominator
    half = z * math.sqrt((p * (1 - p) + z * z / (4 * n)) / n) / denominator
    return max(0, mid - half), min(1, mid + half)


def load_episodes(file):
    episodes = sorted(json.loads(file.read_text())['episodes'], key=lambda ep: ep['seed'])
    seeds = [ep['seed'] for ep in episodes]
    if seeds != list(range(1000, 1000 + len(episodes))):
        raise ValueError(f'Unexpected held-out seeds in {file}')
    return episodes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('results', type=Path)
    parser.add_argument('--runs', nargs='*', type=Path, default=[])
    parser.add_argument('--plot', type=Path)
    parser.add_argument('--training-plot', type=Path)
    args = parser.parse_args()
    for scene in SCENES:
        data = {}
        for file in sorted(args.results.glob(f'*_{scene}.json')):
            if file.name.startswith('validation_'):
                continue
            episodes = load_episodes(file)
            wins = np.array([ep['outcome'] == 'ReachGoal' for ep in episodes])
            outcomes = [sum(ep['outcome'] == outcome for ep in episodes)
                        for outcome in ('ReachGoal', 'Collision', 'Timeout')]
            ci = wilson(wins.sum(), len(wins))
            print(f'{file.stem:35s} {outcomes} / {len(wins)} | '
                  f'{100 * wins.mean():.1f}% [{100 * ci[0]:.1f}, {100 * ci[1]:.1f}]')
            data[file.stem] = wins
        base = data.get(f'baseline_ppo_{scene}')
        if base is None:
            continue
        for label, wins in data.items():
            if label == f'baseline_ppo_{scene}':
                continue
            reference = 'shield' if label.startswith('candidate_shield_') else 'ppo'
            incumbent = data.get(f'baseline_{reference}_{scene}')
            if incumbent is None:
                continue
            paired = wins.astype(float) - incumbent[:len(wins)]
            blocks = paired.reshape(-1, 20).mean(axis=1)
            choices = np.random.default_rng(72).integers(0, len(blocks), (10000, len(blocks)))
            low, high = np.quantile(blocks[choices].mean(axis=1), [0.025, 0.975])
            print(f'  vs {reference} {label} {100 * paired.mean():+.1f} pp [{100 * low:+.1f}, {100 * high:+.1f}]')
    if args.plot:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(2, 2, figsize=(9, 6), sharex=True, sharey=True, layout='constrained')
        for run in args.runs:
            with (run / 'eval.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            for axis, scene, key in zip(axes.flat, SCENES, ('empty', 'static', 'moving', 'oblivious')):
                baseline = args.results / f'validation_incumbent_{scene}.json'
                x = [int(row['env_steps']) for row in rows]
                y = [100 * float(row[f'{key}_success']) for row in rows]
                if baseline.exists():
                    x.insert(0, 0)
                    y.insert(0, 100 * json.loads(baseline.read_text())['summary']['success'])
                axis.plot(x, y, marker='o', label=run_label(run))
                axis.set(title=scene, ylim=(-2, 102))
                axis.grid(alpha=0.3)
        fig.supxlabel('PPO fine-tuning steps')
        fig.supylabel('Validation success (%)')
        axes[0, 0].legend(fontsize='small')
        with args.plot.open('xb') as stream:
            fig.savefig(stream, format='png', dpi=160)
        plt.close(fig)
    if args.training_plot:
        import matplotlib
        matplotlib.use('Agg')
        from matplotlib import pyplot as plt
        fig, axes = plt.subplots(2, 3, figsize=(11, 6), sharex=True, layout='constrained')
        keys = [('ep_return', 'Episode reward'), ('success', 'Training success'),
                ('entropy', 'Policy entropy'), ('policy_loss', 'Policy loss'),
                ('value_loss', 'Value loss'), ('grad_norm', 'Gradient norm')]
        for run in args.runs:
            with (run / 'progress.csv').open(newline='') as stream:
                rows = list(csv.DictReader(stream))
            for axis, (key, title) in zip(axes.flat, keys):
                axis.plot([int(row['env_steps']) for row in rows], [float(row[key]) for row in rows],
                          marker='.', label=run_label(run))
                axis.set_title(title)
                axis.grid(alpha=0.3)
        axes[0, 0].legend(fontsize='small')
        fig.supxlabel('PPO fine-tuning steps')
        with args.training_plot.open('xb') as stream:
            fig.savefig(stream, format='png', dpi=160)
        plt.close(fig)


if __name__ == '__main__':
    main()
