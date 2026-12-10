"""Run one controller across the unchanged native-unicycle benchmark scenarios."""

import argparse
import json
from pathlib import Path
import subprocess
import sys

from common import ROOT
from next_phase import INCUMBENT, SCENES
from runcfg import parse_sets


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('mode', choices=('shield', 'ppo', 'dwa', 'mpc', 'vo', 'planner', 'hold', 'adaptive', 'oracle', 'intent'))
    parser.add_argument('--tag', required=True)
    parser.add_argument('--phase', choices=('val', 'test'), default='val')
    parser.add_argument('--scenes', nargs='+', choices=SCENES, default=list(SCENES))
    parser.add_argument('--episodes', type=int, default=48)
    parser.add_argument('--num-envs', type=int, default=12)
    parser.add_argument('--seed-offset', type=int, default=0)
    parser.add_argument('--horizon', type=float, default=2.5)
    parser.add_argument('--uncertainty', type=float, default=0.035)
    parser.add_argument('--noise', type=float, default=0.)
    parser.add_argument('--delay', type=int, default=0)
    parser.add_argument('--audit', action='store_true')
    parser.add_argument('--risk-attention', type=float, default=0.)
    parser.add_argument('--risk-residual')
    parser.add_argument('--sigma-scale', type=float, default=0.)
    parser.add_argument('--perception', action='store_true',
                        help='simulated LiDAR detection and Kalman tracking instead of perfect tracks')
    parser.add_argument('--perception-config', help='JSON overrides for the simulated detector and tracker')
    parser.add_argument('--robot-runtime', action='store_true',
                        help='drive the simulator through scripts/unicycle/runtime.py (needs --perception)')
    parser.add_argument('--gst-side', action='store_true',
                        help='planner uses GST forecasts while the policy keeps constant-velocity observations')
    parser.add_argument('--pred', choices=('const_vel', 'gst'),
                        help='pedestrian forecast in the observation (default: the run\'s own, else const_vel)')
    parser.add_argument('--set', action='append', default=[],
                        help='extra simulator override, e.g. unicycle.v_min=-0.22 (recorded in each JSON)')
    args = parser.parse_args()
    if args.mode == 'dwa':
        controller = ['--baseline', 'dwa']
    elif args.mode in ('planner', 'oracle', 'intent'):
        controller = ['--predictive', args.mode]
    else:
        controller = ['--run', INCUMBENT]
        if args.mode == 'shield':
            controller += ['--shield']
        elif args.mode != 'ppo':
            controller += ['--predictive', args.mode]
    directory = Path('unicycle_results') / args.tag
    directory.mkdir(parents=True, exist_ok=True)
    for scene in args.scenes:
        output = directory / f'{scene}.json'
        if output.exists():
            record = json.loads(output.read_text())
            settings = dict(phase=args.phase, seed_offset=args.seed_offset, horizon=args.horizon,
                            uncertainty=args.uncertainty, track_noise=args.noise, track_delay=args.delay,
                            shield=args.mode == 'shield',
                            predictive=None if args.mode in ('ppo', 'dwa', 'shield') else args.mode,
                            risk_attention=args.risk_attention, risk_residual=args.risk_residual)
            overrides = record['meta'].get('overrides', {})
            if record['summary']['episodes'] != args.episodes or any(
                    record['meta'].get(k, 0. if k == 'risk_attention' else None) != v
                    for k, v in settings.items()) or any(
                    overrides.get(k, object()) != v for k, v in parse_sets(args.set).items()) or (
                    args.pred and record['meta'].get('pred') != args.pred) or (
                    record['meta'].get('sigma_scale', 0.) != args.sigma_scale) or (
                    record['meta'].get('gst_side', False) != args.gst_side) or (
                    bool(record['meta'].get('perception')) != bool(args.perception or args.perception_config)) or (
                    record['meta'].get('robot_runtime', False) != args.robot_runtime):
                raise SystemExit(f'Existing {output} has different settings. Choose a new tag.')
            continue
        extra = [item for override in args.set for item in ('--set', override)]
        if args.pred:
            extra += ['--pred', args.pred]
        if args.sigma_scale:
            extra += ['--sigma-scale', args.sigma_scale]
        if args.gst_side:
            extra += ['--gst-side']
        if args.perception:
            extra += ['--perception']
        if args.robot_runtime:
            extra += ['--robot-runtime']
        if args.perception_config:
            extra += ['--perception-config', args.perception_config]
        command = [*controller, *SCENES[scene], '--cpu', '--set', 'unicycle.empty_episode_prob=0', *extra,
                   '--episodes', args.episodes, '--num-envs', args.num_envs, '--phase', args.phase,
                   '--seed-offset', args.seed_offset, '--horizon', args.horizon,
                   '--uncertainty', args.uncertainty, '--track-noise', args.noise, '--track-delay', args.delay,
                   '--risk-attention', args.risk_attention, '--out', output]
        if args.audit and scene != 'empty':
            command += ['--audit']
        if args.risk_residual:
            command += ['--risk-residual', args.risk_residual]
        log_path = directory / f'{scene}.console.log'
        retry = 0
        while log_path.exists():
            retry += 1
            log_path = directory / f'{scene}.retry{retry}.console.log'
        with log_path.open('xb') as log:
            subprocess.run([sys.executable, 'scripts/unicycle/evaluate.py', *map(str, command)],
                           cwd=ROOT, check=True, stdout=log, stderr=subprocess.STDOUT)


if __name__ == '__main__':
    main()
