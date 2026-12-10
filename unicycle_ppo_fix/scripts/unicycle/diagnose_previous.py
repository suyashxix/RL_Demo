"""Quantify the failure modes of the committed (legacy) native-unicycle crowd_sim path.

Every number printed here is measured by stepping the unmodified environment classes
(crowd_sim.envs.CrowdSimPred with config.action_space.kinematics='unicycle'), except the
closed-form Gaussian clipping statistics in section 5.

Usage:  python scripts/unicycle/diagnose_previous.py [--out unicycle_results/diagnose_previous.json]
"""
import argparse
import json
import math
import os

from common import legacy_config, make_env, park_humans, np  # noqa: F401  (sets cwd/sys.path)


def fresh(env, theta=0.0):
    env.reset()
    park_humans(env)
    env.robot.set(0.0, 0.0, 100.0, 0.0, 0.0, 0.0, theta)
    env.desiredVelocity = [0.0, 0.0]
    env.last_left = env.last_right = 0.0
    env.potential = -100.0


def run(env, actions):
    poses = [(env.robot.px, env.robot.py, env.robot.theta)]
    for a in actions:
        env.step(np.array(a, dtype=float))
        park_humans(env)
        poses.append((env.robot.px, env.robot.py, env.robot.theta))
    return np.array(poses)


def unwrap_heading(poses):
    return np.unwrap(poses[:, 2])


def probe(v_pref, phase, seed=0):
    cfg = legacy_config(v_pref=v_pref)
    env = make_env(cfg, seed=seed, phase=phase)
    dt = env.time_step
    out = {}
    # (a) in-place rotation with the largest heading change the policy can request
    fresh(env)
    p = run(env, [(0.0, 10.0)] * 20)
    out['inplace_turn_rad_per_s'] = float((unwrap_heading(p)[-1] - unwrap_heading(p)[0]) / (20 * dt))
    out['inplace_turn_commanded_rad_per_s'] = 0.06 / dt
    # (b) straight-line acceleration to v_pref, then hold
    fresh(env)
    p = run(env, [(10.0, 0.0)] * 60)
    step_disp = np.linalg.norm(np.diff(p[:, :2], axis=0), axis=1) / dt
    out['straight_speed_profile_m_s'] = [round(float(x), 4) for x in step_disp[:16]]
    out['straight_steady_speed_m_s'] = float(step_disp[-10:].mean())
    out['straight_commanded_speed_m_s'] = float(min(v_pref, env.desiredVelocity[0]))
    out['steps_to_90pct_of_steady'] = int(np.argmax(step_disp >= 0.9 * step_disp[-10:].mean()))
    # (c) turning while driving at steady speed
    p2 = run(env, [(0.0, 10.0)] * 20)
    out['driving_turn_rad_per_s'] = float((unwrap_heading(p2)[-1] - unwrap_heading(p2)[0]) / (20 * dt))
    sp = np.linalg.norm(np.diff(p2[:, :2], axis=0), axis=1) / dt
    out['driving_turn_speed_m_s'] = float(sp.mean())
    out['min_turn_radius_m'] = float(sp.mean() / max(abs(out['driving_turn_rad_per_s']), 1e-9))
    # (d) small forward command: deadband
    fresh(env)
    p = run(env, [(0.05, 0.0)] + [(0.0, 0.0)] * 8)
    out['speed_after_dv_0.05_m_s'] = float(np.linalg.norm(p[-1, :2] - p[1, :2]) / (8 * dt))
    # (e) velocity integrator carried across reset
    fresh(env)
    run(env, [(10.0, 0.0)] * 12)
    before = float(env.desiredVelocity[0])
    env.reset()
    park_humans(env)
    out['desired_velocity_before_reset'] = before
    out['desired_velocity_after_reset'] = float(env.desiredVelocity[0])
    out['observed_speed_after_reset'] = float(math.hypot(env.robot.vx, env.robot.vy))
    x0 = np.array([env.robot.px, env.robot.py])
    env.step(np.array([0.0, 0.0]))
    out['first_step_speed_with_zero_action_m_s'] = float(np.linalg.norm(np.array([env.robot.px, env.robot.py]) - x0) / dt)
    return out


def reward_timing(seed=0):
    """Show that goal arrival is only detected one control step after it happens."""
    cfg = legacy_config(v_pref=1.0)
    env = make_env(cfg, seed=seed, phase='train')
    fresh(env)
    env.robot.set(0.0, 0.0, 2.0, 0.0, 0.0, 0.0, 0.0)
    env.potential = -2.0
    rows = []
    for k in range(40):
        _, r, done, info = env.step(np.array([10.0, 0.0]))
        park_humans(env)
        d = math.hypot(env.robot.px - 2.0, env.robot.py)
        rows.append(dict(step=k, dist_after_move=round(d, 3), done=bool(done), info=str(info['info'])))
        if done:
            break
    first_inside = next(r['step'] for r in rows if r['dist_after_move'] < 0.6)
    first_done = next(r['step'] for r in rows if r['done'])
    return dict(goal_radius=0.6, first_step_inside_goal=first_inside, first_step_done=first_done,
                delay_steps=first_done - first_inside, trace=rows[-4:])


def start_goal_feasibility(v_eff, n=3000, time_limit=50.0, dt=0.25, seed=0):
    """Sample the legacy unicycle reset distribution and bound the minimum travel time."""
    cfg = legacy_config(v_pref=1.0, human_num=5, env_name='CrowdSimVarNum-v0')
    from crowd_sim.envs import CrowdSimVarNum
    env = make_env(cfg, seed=seed, phase='train', env_cls=CrowdSimVarNum)
    dist, herr = [], []
    for _ in range(n):
        env.reset()
        g = np.array([env.robot.gx - env.robot.px, env.robot.gy - env.robot.py])
        dist.append(np.linalg.norm(g))
        e = math.atan2(g[1], g[0]) - env.robot.theta
        herr.append(abs(math.atan2(math.sin(e), math.cos(e))))
    dist, herr = np.array(dist), np.array(herr)
    usable = time_limit - 1.0  # timeout fires when global_time >= time_limit - 1
    res = dict(n=n, dist_mean=float(dist.mean()), dist_p50=float(np.median(dist)), dist_p90=float(np.percentile(dist, 90)),
               dist_max=float(dist.max()), heading_err_mean_deg=float(np.degrees(herr.mean())), usable_time_s=usable)
    for name, v, w in v_eff:
        t = herr / max(w, 1e-9) + np.maximum(dist - 0.6, 0.0) / max(v, 1e-9) if w > 0 else np.full_like(dist, np.inf)
        res['feasible_frac_' + name] = float(np.mean(t <= usable))
        res['median_min_time_s_' + name] = float(np.median(t))
    return res


def gaussian_clip_stats():
    from math import erf, sqrt
    Phi = lambda x: 0.5 * (1 + erf(x / sqrt(2)))
    rows = {}
    for name, lo, hi in [('delta_v', -0.1, 0.087), ('delta_theta', -0.06, 0.06)]:
        inside = Phi(hi) - Phi(lo)
        rows[name] = dict(clip=[lo, hi], init_std=1.0, frac_saturated_at_mean0=1 - inside,
                          d_executed_mean_d_policy_mean_at_mean0=inside,
                          clip_width_in_std=hi - lo)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--out', default='unicycle_results/diagnose_previous.json')
    a = ap.parse_args()
    os.makedirs(os.path.dirname(a.out), exist_ok=True)
    out = {}
    for v in (1.0, 0.26, 0.22):
        for phase in ('train', 'test'):
            out['dynamics_v%.2f_%s' % (v, phase)] = probe(v, phase)
    out['reward_timing'] = reward_timing()
    eff = [('waffle_ideal_0.22', 0.22, 1.82),
           ('legacy_vpref1_train', out['dynamics_v1.00_train']['straight_steady_speed_m_s'], out['dynamics_v1.00_train']['driving_turn_rad_per_s']),
           ('legacy_vpref0.22_train', out['dynamics_v0.22_train']['straight_steady_speed_m_s'], out['dynamics_v0.22_train']['driving_turn_rad_per_s'])]
    out['start_goal_feasibility'] = start_goal_feasibility(eff)
    out['gaussian_clip'] = gaussian_clip_stats()
    with open(a.out, 'w') as f:
        json.dump(out, f, indent=1)
    for k, v in out.items():
        print('==', k)
        print(json.dumps(v, indent=1)[:1600])


if __name__ == '__main__':
    main()
