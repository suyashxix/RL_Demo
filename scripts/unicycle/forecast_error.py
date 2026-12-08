"""Forecast error of the observation's pedestrian predictions against realised positions.

Drives the robot with the goal controller (non-yielding pedestrians ignore the robot, so robot motion
does not change their paths) and compares each visible track's predicted positions 1..5 ticks ahead
with where that pedestrian actually was. Reports mean (ADE) and final (FDE) displacement error, overall
and on the subset of near-robot tracks (within 2 m), where forecasts matter for collisions.

Example:
  python scripts/unicycle/forecast_error.py --pred gst --episodes 72 --seed-offset 600 --out unicycle_results/forecast_gst.json
"""
import argparse
import json
import os

import numpy as np
import torch

from common import ROOT  # noqa: F401
import runcfg
from vec import make_envs
from controllers import goal_command


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument('--pred', choices=('const_vel', 'gst'), required=True)
    ap.add_argument('--scenario', default='oblivious_humans')
    ap.add_argument('--episodes', type=int, default=72)
    ap.add_argument('--seed-offset', type=int, default=600)
    ap.add_argument('--phase', default='test')
    ap.add_argument('--near', type=float, default=2.0)
    ap.add_argument('--out')
    a = ap.parse_args()
    torch.set_num_threads(1)
    from crowd_nav.configs.config_unicycle import SCENARIOS
    overrides = {'unicycle.empty_episode_prob': 0, **SCENARIOS[a.scenario]}
    cfg, _, env_name = runcfg.build('corrected', 'D', overrides, a.pred, dict(num_processes=1), None, cuda=False)
    cfg.sim.expose_gst_sigma = a.pred == 'gst'
    envs, base = make_envs(env_name, cfg, 1, a.seed_offset, a.phase, 'cpu')
    env = base.envs[0]
    steps = cfg.sim.predict_steps if hasattr(cfg.sim, 'predict_steps') else 5
    obs = envs.reset()
    pending = []          # (tick_due, k, human_index, predicted_xy, robot_distance, sigma)
    zscores = {k: [] for k in range(1, steps + 1)}
    errors = {k: [] for k in range(1, steps + 1)}
    near = {k: [] for k in range(1, steps + 1)}
    tick, done_episodes, seeds = 0, 0, set()
    while done_episodes < a.episodes:
        robot = obs['robot_node'][0, 0, :2].numpy().astype(float)
        edges = obs['spatial_edges'][0].numpy().astype(float).reshape(-1, steps + 1, 2)
        truth_now = np.array([(h.px, h.py) for h in env.humans])
        sig = obs['spatial_sigma'][0].numpy().astype(float) if 'spatial_sigma' in obs else None
        for r, row in enumerate(edges):
            if np.all(row[0] == 15.):
                continue
            current = row[0] + robot
            j = int(np.argmin(np.linalg.norm(truth_now - current, axis=1)))
            if np.linalg.norm(truth_now[j] - current) > 1e-3:
                continue  # not an exact current-position match (should not happen without noise)
            for k in range(1, steps + 1):
                sigma = float('nan') if sig is None else float(sig[r, k - 1])
                pending.append((tick + k, k, j, row[k] + robot, float(np.linalg.norm(row[0])), sigma))
        action = np.asarray([env.unicycle_cmd.to_action(*goal_command(env))], dtype=np.float32)
        seed = env.rand_seed
        obs, _, done, _ = envs.step(torch.as_tensor(action))
        tick += 1
        if done[0]:
            # positions after the terminal step belong to the next episode; drop unresolved forecasts
            pending = []
            seeds.add(seed)
            done_episodes += 1
            continue
        truth = np.array([(h.px, h.py) for h in env.humans])
        keep = []
        for due, k, j, predicted, distance, sigma in pending:
            if due == tick:
                err = float(np.linalg.norm(predicted - truth[j]))
                errors[k].append(err)
                if np.isfinite(sigma) and sigma > 0:
                    zscores[k].append(err / sigma)
                if distance <= a.near:
                    near[k].append(err)
            else:
                keep.append((due, k, j, predicted, distance, sigma))
        pending = keep
    envs.close()
    dt = cfg.env.time_step
    result = dict(pred=a.pred, scenario=a.scenario, episodes=a.episodes, seeds=[min(seeds), max(seeds)],
                  horizon_s=[round(k * dt, 2) for k in range(1, steps + 1)],
                  mean_error_m=[float(np.mean(errors[k])) for k in errors],
                  p90_error_m=[float(np.quantile(errors[k], 0.9)) for k in errors],
                  near_mean_error_m=[float(np.mean(near[k])) if near[k] else None for k in near],
                  ade_m=float(np.mean([np.mean(errors[k]) for k in errors])),
                  fde_m=float(np.mean(errors[steps])),
                  near_ade_m=float(np.mean([np.mean(near[k]) for k in near if near[k]])),
                  samples=len(errors[steps]), near_samples=len(near[steps]))
    if any(zscores.values()):
        # Fraction of realised positions within c sigma (sigma = larger axis std). A calibrated isotropic
        # 2-D Gaussian gives 1 - exp(-c^2 / 2): 0.39, 0.86, 0.99 for c = 1, 2, 3.
        result['sigma_coverage'] = {str(c): [float(np.mean(np.asarray(zscores[k]) <= c)) for k in zscores]
                                    for c in (1, 2, 3)}
        result['sigma_needed_90pct'] = [float(np.quantile(zscores[k], 0.9)) for k in zscores]
        result['sigma_samples'] = [len(zscores[k]) for k in zscores]
    print(json.dumps(result, indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'x') as f:
            json.dump(result, f, indent=1)


if __name__ == '__main__':
    main()
