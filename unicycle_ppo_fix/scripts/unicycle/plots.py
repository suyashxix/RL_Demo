"""Figures for the unicycle debugging report (reads unicycle_runs/*, unicycle_results/*.json).

  python scripts/unicycle/plots.py --runs unicycle_runs --results unicycle_results --out docs/unicycle_figures
"""
import argparse
import glob
import json
import os

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

# validated reference categorical palette (light mode), fixed order
C = ['#2a78d6', '#eb6834', '#1baf7a', '#eda100', '#e87ba4', '#008300', '#6250d6', '#e34948']
INK, INK2, GRID, SURF = '#0b0b0b', '#52514e', '#e4e3df', '#fcfcfb'
plt.rcParams.update({'figure.facecolor': SURF, 'axes.facecolor': SURF, 'axes.edgecolor': INK2,
                     'axes.labelcolor': INK, 'xtick.color': INK2, 'ytick.color': INK2, 'text.color': INK,
                     'axes.grid': True, 'grid.color': GRID, 'grid.linewidth': 0.8, 'axes.spines.top': False,
                     'axes.spines.right': False, 'font.size': 9, 'axes.titlesize': 10, 'legend.frameon': False,
                     'lines.linewidth': 2})
KFMT = FuncFormatter(lambda x, _: ('%.1fM' % (x / 1e6)) if x >= 1e6 else ('%dk' % round(x / 1e3)))


def kx(axes):
    for ax in np.ravel(axes):
        ax.xaxis.set_major_formatter(KFMT)


def load_eval(run):
    p = os.path.join(run, 'eval.csv')
    return pd.read_csv(p) if os.path.exists(p) and os.path.getsize(p) > 0 else None


def load_prog(run):
    p = os.path.join(run, 'progress.csv')
    return pd.read_csv(p) if os.path.exists(p) else None


def seeds(runs_dir, prefix):
    return sorted(d for d in glob.glob(os.path.join(runs_dir, prefix + '_s*')) if os.path.isdir(d))


def band(ax, dfs, x, y, color, label, offset=0.0):
    dfs = [d for d in dfs if d is not None and len(d)]
    if not dfs:
        return None
    n = min(len(d) for d in dfs)
    xs = dfs[0][x].values[:n] + offset
    ys = np.stack([d[y].values[:n] for d in dfs])
    ax.fill_between(xs, ys.min(0), ys.max(0), color=color, alpha=0.18, linewidth=0)
    ax.plot(xs, ys.mean(0), color=color, label=label)
    return xs, ys.mean(0)


def stage_a_ablation(runs, out):
    names = [('raw', 'legacy action clip\n(dv, dθ in physical units)'), ('w024', 'turn limit 0.24 rad/s'),
             ('tb2', 'TurtleBot2 wheel model'), ('world', 'world-frame obs'), ('late', 'reward 1 step late'),
             ('noreset', 'command kept across reset'), ('arena', 'legacy arena / goal range'),
             ('spin45', 'spin penalty 4.5'), ('noext', 'no v/ω command in obs')]
    ref = [load_eval(d) for d in seeds(runs, 'A_corr')]
    fig, axes = plt.subplots(3, 3, figsize=(10, 7.5), sharex=True, sharey=True)
    for ax, (key, title) in zip(axes.flat, names):
        band(ax, ref, 'env_steps', 'success', '#9a9994', 'corrected')
        band(ax, [load_eval(d) for d in seeds(runs, 'A_' + key)], 'env_steps', 'success', C[0], 'ablation')
        ax.set_title(title)
        ax.set_ylim(-0.03, 1.03)
    for ax in axes[-1]:
        ax.set_xlabel('environment steps')
    for ax in axes[:, 0]:
        ax.set_ylabel('validation success')
    axes[0, 0].legend(loc='lower right')
    kx(axes)
    fig.suptitle('Stage A (no pedestrians): one factor reverted to the legacy setting, 3 seeds (mean, min-max)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'stageA_ablations.png'), dpi=150)
    plt.close(fig)


def _baseline(results, name):
    p = os.path.join(results, name)
    return json.load(open(p))['summary'] if os.path.exists(p) else None


def curriculum(runs, out, results='unicycle_results'):
    """Validation curves through the curriculum for both pedestrian protocols, with held-out baseline levels."""
    protocols = [
        ('oblivious pedestrians (upstream robot.visible=False)',
         [('curriculum A→B→C→D', ['A_corr', 'B', 'C', 'D'], C[0])],
         [('stage D from scratch', 'Dscr', C[1]), ('legacy (previous) path, D', 'legD', C[2])],
         {'B': ('test_B_dwa.json', 'test_B_goal_p.json'), 'C': ('test_C_dwa.json', 'test_C_goal_p.json'),
          'D': ('test_D_dwa.json', 'test_D_goal_p.json')}),
        ('mixed awareness (50 % of pedestrians react to the robot)',
         [('curriculum, upstream PPO', ['A_corr', 'B', 'Cmix', 'Dmix'], C[0]),
          ('+ return normalisation', ['A_corr', 'B', 'Cmixrn', 'Dmixrn'], C[1])],
         [('+ return norm. + std 0.37 (D)', 'Dmixstd', C[2]), ('+ return norm. + GST (D)', 'Dmixgst', C[3])],
         {'C': ('mixC_dwa.json', 'mixC_goal_p.json'), 'D': ('mixD_dwa.json', 'mixD_goal_p.json')}),
    ]
    fig, axes = plt.subplots(2, 2, figsize=(12, 7.2), sharey=True)
    for row, (title, chains, singles, base) in enumerate(protocols):
        for col, (m, lab) in enumerate([('success', 'validation success'), ('collision', 'validation collision')]):
            ax = axes[row, col]
            bounds = {}
            for label, prefixes, color in chains:
                offset = 0
                for k, prefix in enumerate(prefixes):
                    dfs = [d for d in (load_eval(x) for x in seeds(runs, prefix)) if d is not None and len(d)]
                    if not dfs:
                        break
                    band(ax, dfs, 'env_steps', m, color, label if k == 0 else None, offset)
                    end = offset + min(d['env_steps'].values[-1] for d in dfs)
                    bounds.setdefault('ABCD'[k], (offset, end))
                    offset = end
            for label, prefix, color in singles:
                dfs = [d for d in (load_eval(x) for x in seeds(runs, prefix)) if d is not None and len(d)]
                start = 0 if prefix in ('Dscr', 'legD') else bounds.get('D', (0, 0))[0]
                band(ax, dfs, 'env_steps', m, color, label, start)
            right = ax.get_xlim()[1]
            for stage, (x0, x1) in bounds.items():
                ax.axvline(x0, color=GRID, linewidth=1)
                ax.text(x0, 1.02, stage, color=INK2, fontsize=8, va='bottom')
                for name, ls in zip(base.get(stage, ()), ('--', ':')):
                    bs = _baseline(results, name)
                    if bs is not None:
                        lbl = None
                        if stage == 'D':
                            lbl = 'DWA, held-out' if ls == '--' else 'goal-P, held-out'
                        ax.hlines(bs[m], x0, right if stage == 'D' else x1, colors=INK2, linestyles=ls,
                                  linewidth=1.2, label=lbl)
            ax.set_ylim(-0.03, 1.08)
            ax.set_title('%s: %s' % (lab, title), fontsize=9)
            if row == 1:
                ax.set_xlabel('cumulative environment steps')
        axes[row, 0].legend(loc='lower left', fontsize=7)
    kx(axes)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'curriculum_learning_curves.png'), dpi=150)
    plt.close(fig)


def diagnostics(runs, out, groups=(('Dmixrn', 'corrected D, mixed, return norm.'), ('Dmix', 'corrected D, mixed'),
                                   ('legD', 'legacy (previous) D'))):
    cols = [('ep_return', 'episode return (train, raw reward)'), ('entropy', 'policy entropy'), ('approx_kl', 'approx. KL'),
            ('clip_frac', 'clip fraction'), ('explained_var', 'explained variance'), ('grad_norm', 'grad norm (pre-clip)'),
            ('logstd_1', 'log-std of turn command'), ('exec_w_abs_mean', 'executed |ω| [rad/s]'),
            ('exec_v_mean', 'executed v [m/s]')]
    fig, axes = plt.subplots(3, 3, figsize=(11, 7.5), sharex=True)
    for ax, (col, lab) in zip(axes.flat, cols):
        for i, (prefix, label) in enumerate(groups):
            dfs = [load_prog(d) for d in seeds(runs, prefix)]
            dfs = [d.assign(**{col: d[col].rolling(5, min_periods=1).mean()}) for d in dfs if d is not None and col in d]
            band(ax, dfs, 'env_steps', col, C[i], label)
        ax.set_title(lab)
    for ax in axes[-1]:
        ax.set_xlabel('environment steps (this stage)')
    axes[0, 0].legend(loc='lower right', fontsize=7)
    kx(axes)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'training_diagnostics.png'), dpi=150)
    plt.close(fig)


def trajectories(path, out, name, n=6):
    if not os.path.exists(path):
        return
    res = json.load(open(path))
    trajs = res.get('trajs', [])
    # show a mix of outcomes: successes first, then collisions/timeouts
    succ = [t for t in trajs if t['outcome'] == 'ReachGoal'][:4]
    trajs = (succ + [t for t in trajs if t['outcome'] != 'ReachGoal'][:n - len(succ)])[:n]
    if not trajs:
        return
    fig, axes = plt.subplots(2, 3, figsize=(10, 6.8))
    for ax, t in zip(axes.flat, trajs):
        tr = np.array(t['traj'])
        H = t['humans']
        for j in range(len(H[0])):
            hp = np.array([[s[j][0], s[j][1]] for s in H])
            ax.plot(hp[:, 0], hp[:, 1], color='#b9b8b2', linewidth=1)
            ax.add_patch(plt.Circle(hp[-1], H[-1][j][2], fill=False, color=INK2, linewidth=1))
        ax.plot(tr[:, 0], tr[:, 1], color=C[0])
        ax.add_patch(plt.Circle(tr[-1, :2], 0.25, color=C[0], alpha=0.35))
        ax.plot(*t['goal'], marker='*', color=C[1], markersize=12, linestyle='none')
        ax.plot(tr[0, 0], tr[0, 1], marker='o', color=C[0], markersize=6)
        ax.arrow(tr[0, 0], tr[0, 1], 0.5 * np.cos(tr[0, 2]), 0.5 * np.sin(tr[0, 2]), width=0.03, color=C[0])
        ax.set_aspect('equal')
        lim = max(5.0, float(np.abs(tr[:, :2]).max()) + 0.7, float(np.abs(np.array(t['goal'])).max()) + 0.7)
        ax.set_xlim(-lim, lim)
        ax.set_ylim(-lim, lim)
        ax.set_title('seed %d: %s (%.1f s)' % (t['seed'], t['outcome'], 0.25 * (len(tr) - 1)))
    fig.suptitle(name + ': robot path (blue), pedestrians (grey, final position circled), goal (star)')
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'trajectories_%s.png' % name.replace(' ', '_').replace(',', '')), dpi=150)
    plt.close(fig)
    fig, axes = plt.subplots(2, 1, figsize=(9, 4.5), sharex=True)
    for i, t in enumerate(trajs[:3]):
        ts = 0.25 * np.arange(1, len(t['v']) + 1)
        axes[0].plot(ts, t['v'], color=C[i], linewidth=1.5, label='seed %d (%s)' % (t['seed'], t['outcome']))
        axes[1].plot(ts, t['w'], color=C[i], linewidth=1.5)
    axes[0].set_ylabel('executed v [m/s]')
    axes[1].set_ylabel('executed ω [rad/s]')
    axes[1].set_xlabel('time [s]')
    axes[0].legend(loc='upper right', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'actions_%s.png' % name.replace(' ', '_').replace(',', '')), dpi=150)
    plt.close(fig)


def action_hist(paths, out):
    fig, axes = plt.subplots(1, 2, figsize=(10, 3.4))
    for i, (label, p) in enumerate(paths):
        if not os.path.exists(p):
            continue
        res = json.load(open(p))
        trajs = res.get('trajs', [])
        if not trajs:
            continue
        tr = [np.array(t['traj']) for t in trajs]
        # executed speed / yaw rate from the pose sequence (works for legacy runs too)
        v = np.concatenate([np.linalg.norm(np.diff(x[:, :2], axis=0), axis=1) / 0.25 for x in tr])
        w = np.concatenate([np.diff(np.unwrap(x[:, 2])) / 0.25 for x in tr])
        axes[0].hist(v, bins=40, range=(-0.01, 0.3), histtype='step', color=C[i], linewidth=2, label=label, density=True)
        axes[1].hist(w, bins=60, range=(-2, 2), histtype='step', color=C[i], linewidth=2, density=True)
    axes[0].set_xlabel('executed linear speed v [m/s]')
    axes[1].set_xlabel('executed yaw rate ω [rad/s]')
    axes[0].set_ylabel('density')
    axes[0].legend(loc='upper left', fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(out, 'action_distributions.png'), dpi=150)
    plt.close(fig)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--runs', default='unicycle_runs')
    ap.add_argument('--results', default='unicycle_results')
    ap.add_argument('--out', default='docs/unicycle_figures')
    a = ap.parse_args()
    os.makedirs(a.out, exist_ok=True)
    stage_a_ablation(a.runs, a.out)
    curriculum(a.runs, a.out, a.results)
    diagnostics(a.runs, a.out)
    trajectories(os.path.join(a.results, 'eval_corrD_traj.json'), a.out, 'corrected PPO, stage D mixed')
    trajectories(os.path.join(a.results, 'eval_legD_traj.json'), a.out, 'legacy PPO, legacy sim D')
    trajectories(os.path.join(a.results, 'eval_dwaD_traj.json'), a.out, 'DWA, stage D mixed')
    action_hist([('corrected PPO (stage D, mixed)', os.path.join(a.results, 'eval_corrD_traj.json')),
                 ('legacy PPO (legacy sim, test phase)', os.path.join(a.results, 'eval_legD_traj.json')),
                 ('DWA baseline (stage D, mixed)', os.path.join(a.results, 'eval_dwaD_traj.json'))], a.out)


if __name__ == '__main__':
    main()
