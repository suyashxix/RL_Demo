"""Step responses of the legacy TurtleBot2 unicycle path vs the corrected Waffle Pi model (real env classes).

  python scripts/unicycle/dynamics_figure.py --out docs/unicycle_figures/dynamics_legacy_vs_waffle.png
"""
import argparse
import os

import numpy as np

from common import legacy_config, make_env, park_humans
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
from plots import C, INK2  # noqa: E402  (shared style)


def legacy_series(phase, action, steps=40):
    env = make_env(legacy_config(v_pref=0.22), phase=phase)
    env.reset()
    park_humans(env)
    env.robot.set(0., 0., 100., 0., 0., 0., 0.)
    env.desiredVelocity = [0., 0.]
    env.last_left = env.last_right = 0.
    xs, th = [(0., 0.)], [0.]
    for _ in range(steps):
        env.step(np.array(action, dtype=float))
        park_humans(env)
        xs.append((env.robot.px, env.robot.py))
        th.append(env.robot.theta)
    return np.array(xs), np.unwrap(th)


def waffle_series(action, steps=40):
    from arguments import get_args
    from crowd_nav.configs.config_unicycle import UnicycleConfig
    from crowd_sim.envs import CrowdSimPred
    cfg = UnicycleConfig(get_args(['--env-name', 'CrowdSimPred-v0', '--no-cuda']), stage='A')
    env = CrowdSimPred()
    env.configure(cfg)
    env.thisSeed, env.nenv, env.phase = 0, 1, 'train'
    env.reset()
    env.robot.set(0., 0., 100., 0., 0., 0., 0.)
    xs, th = [(0., 0.)], [0.]
    for _ in range(steps):
        env.step(np.array(action, dtype=float))
        xs.append((env.robot.px, env.robot.py))
        th.append(th[-1] + env.last_executed.r)
    return np.array(xs), np.array(th)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='docs/unicycle_figures/dynamics_legacy_vs_waffle.png')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    t = 0.25 * np.arange(41)
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.6))
    series = [('Waffle Pi model (corrected)', waffle_series([1.0, 0.0]), waffle_series([0.0, 1.0])),
              ('legacy, phase=train', legacy_series('train', [10.0, 0.0]), legacy_series('train', [0.0, 10.0])),
              ('legacy, phase=test', legacy_series('test', [10.0, 0.0]), legacy_series('test', [0.0, 10.0]))]
    for i, (label, (xs, _), (_, th)) in enumerate(series):
        v = np.r_[0, np.linalg.norm(np.diff(xs, axis=0), axis=1) / 0.25]
        axes[0].plot(t, v, color=C[i], label=label)
        axes[1].plot(t, np.degrees(th), color=C[i], label=label)
    axes[0].axhline(0.22, color=INK2, linewidth=1, linestyle='--')
    axes[0].text(10, 0.225, 'commanded 0.22 m/s', color=INK2, fontsize=8, ha='right', va='bottom')
    axes[0].set_title('full forward command from rest')
    axes[0].set_xlabel('time [s]')
    axes[0].set_ylabel('speed [m/s]')
    axes[1].text(10, 40, 'legacy train and test: 0 deg (TurtleBot2 deadband\nswallows the 0.24 rad/s limit)',
                 color=INK2, fontsize=8, ha='right', va='bottom')
    axes[1].text(5, 560, 'Waffle model: 1.82 rad/s after\n0.1 s latency + 0.15 s lag', color=INK2, fontsize=8,
                 ha='right', va='bottom')
    axes[1].set_title('largest in-place turn command')
    axes[1].set_xlabel('time [s]')
    axes[1].set_ylabel('heading change [deg]')
    axes[0].legend(loc='center right', fontsize=8)
    fig.tight_layout()
    fig.savefig(a.out, dpi=150)
    print('saved', a.out)


if __name__ == '__main__':
    main()
