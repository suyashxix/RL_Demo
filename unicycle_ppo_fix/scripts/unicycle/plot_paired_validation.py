"""Plot the paired Stage D validation curves for one or more fine-tuning runs."""

import argparse
import csv
from pathlib import Path

import matplotlib

matplotlib.use('Agg')
import matplotlib.pyplot as plt


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('runs', nargs='+', type=Path)
    parser.add_argument('--initial', nargs=2, type=float, required=True, metavar=('MOVING', 'STATIC'))
    parser.add_argument('--out', required=True, type=Path)
    args = parser.parse_args()

    fig, axes = plt.subplots(1, 3, figsize=(11, 3.6), sharey=True, layout='constrained')
    panels = [
        ('moving_success', 'Five moving', args.initial[0]),
        ('static_success', 'Three moving + two standing', args.initial[1]),
        ('success', 'Mean across scenarios', sum(args.initial) / 2),
    ]
    for run in args.runs:
        with (run / 'eval.csv').open(newline='') as source:
            rows = list(csv.DictReader(source))
        for axis, (key, title, initial) in zip(axes, panels):
            axis.plot([0] + [int(row['env_steps']) for row in rows],
                      [100 * initial] + [100 * float(row[key]) for row in rows],
                      marker='o', label=run.name.removeprefix('takeover_20261130_'))
            axis.set_title(title)
            axis.set_xlabel('Fine-tuning environment steps')
            axis.grid(alpha=0.25)
    axes[0].set_ylabel('Validation success (%)')
    axes[-1].legend()
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open('xb') as target:
        fig.savefig(target, format=args.out.suffix.lstrip('.'), dpi=170)
    plt.close(fig)


if __name__ == '__main__':
    main()
