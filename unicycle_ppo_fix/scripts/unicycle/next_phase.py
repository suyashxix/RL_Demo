"""Run or resume the bounded local unicycle evaluation and pilot matrix."""

import argparse
from pathlib import Path
import subprocess
import sys

from common import ROOT

INCUMBENT = 'unicycle_runs/takeover_20261130_empty_replay_s11'
ARMS = {
    'control': [],
    'balanced': ['--set', 'unicycle.moving_only_prob=0.6666666667',
                 '--set', 'unicycle.oblivious_episode_prob=0.5'],
    'clearance': ['--set', 'unicycle.future_clearance_weight=0.15'],
    'imitation': ['--imitation-steps', '256'],
}
SCENES = {
    'empty': ['--stage', 'A'],
    'static': ['--stage', 'D', '--scenario', 'mixed_awareness', '--set', 'unicycle.static_human_frac=0.4'],
    'mixed': ['--stage', 'D', '--scenario', 'mixed_awareness'],
    'oblivious': ['--stage', 'D', '--scenario', 'oblivious_humans'],
}


def run(script, flags, **kwargs):
    subprocess.run([sys.executable, f'scripts/unicycle/{script}.py', *map(str, flags)],
                   check=True, cwd=ROOT, **kwargs)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('phase', choices=('baseline', 'validation', 'pilots', 'candidate'))
    parser.add_argument('--tag', required=True)
    parser.add_argument('--candidate')
    parser.add_argument('--seed', type=int, default=21)
    parser.add_argument('--steps', type=int, default=3840)
    parser.add_argument('--arms', nargs='+', choices=ARMS, default=list(ARMS))
    args = parser.parse_args()
    if args.phase == 'pilots':
        for arm in args.arms:
            out = Path('unicycle_runs') / f'{args.tag}_{arm}_s{args.seed}'
            if (out / 'done.json').exists():
                continue
            if out.exists():
                raise SystemExit(f'Interrupted run exists at {out}. Preserve it and choose a new tag.')
            with Path(f'{out}.console.log').open('xb') as log:
                run('train', ['--stage', 'E', '--seed', args.seed, '--steps', args.steps,
                              '--num-processes', 8, '--four-way-val', '--eval-episodes', 32,
                              '--eval-interval', 0, '--normalize-returns', '--set',
                              'unicycle.empty_episode_prob=0.25', '--init',
                              f'{INCUMBENT}/checkpoints/best_val.pt', '--out', out, *ARMS[arm]],
                    stdout=log, stderr=subprocess.STDOUT)
        return

    if args.phase == 'candidate' and not args.candidate:
        parser.error('Provide --candidate with the validation-selected run directory')
    incumbent = args.candidate or INCUMBENT
    modes = {'ppo': ['--run', incumbent], 'shield': ['--run', incumbent, '--shield'],
             'dwa': ['--baseline', 'dwa', '--cpu']}
    for mode in {'baseline': modes, 'candidate': ('ppo', 'shield'), 'validation': ('ppo',)}[args.phase]:
        for scene, scenario in SCENES.items():
            name = f'{args.phase}_{mode}_{scene}'
            n, lanes, phase = (400 if args.phase == 'baseline' else 200), 20, 'test'
            if args.phase == 'validation':
                n, lanes, phase = 32, 8, 'val'
                name = f'validation_incumbent_{scene}'
                if scene == 'empty':
                    scenario = ['--stage', 'D', '--set', 'unicycle.parked_humans=true']
            out = Path('unicycle_results') / args.tag / f'{name}.json'
            if not out.exists():
                run('evaluate', [*modes[mode], *scenario, '--set', 'unicycle.empty_episode_prob=0',
                                 '--set', 'unicycle.oblivious_episode_prob=0', '--set',
                                 'unicycle.moving_only_prob=0', '--episodes', n, '--num-envs', lanes,
                                 '--phase', phase, '--out', out])


if __name__ == '__main__':
    main()
