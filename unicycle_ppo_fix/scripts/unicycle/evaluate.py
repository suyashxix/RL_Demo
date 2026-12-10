"""Evaluate a trained policy or a reference controller on held-out crowd_sim episodes.

Protocol: deterministic policy (Gaussian mean), phase 'test' seeds 1000..1000+N-1 (training uses >= 2000,
validation 0..N-1), one outcome per episode (ReachGoal / Collision / Timeout), path length without the
reset jump, minimum robot-pedestrian gap, intrusion (Danger) ratio, executed speed and yaw-rate statistics.

Examples:
  python scripts/unicycle/evaluate.py --run unicycle_runs/A_s1 --ckpt best_val.pt --episodes 500
  python scripts/unicycle/evaluate.py --baseline dwa --variant corrected --stage D --episodes 500
  python scripts/unicycle/evaluate.py --run unicycle_runs/D_s1 --scenario fast_humans --episodes 200
  python scripts/unicycle/evaluate.py --run unicycle_runs/legacyD_s1 --in-corrected-sim --stage D
"""
import argparse
import json
import math
import os
from collections import deque
from time import perf_counter

import numpy as np
import torch

from common import ROOT  # noqa: F401
import runcfg
from vec import make_envs
from crowd_sim.envs.utils.info import Danger, ReachGoal, Collision, Timeout


class Recorder:
    """Per-episode metrics and (optionally) full trajectories, captured before auto-reset."""

    def __init__(self, num_envs, quota, keep_traj=0):
        self.quota, self.keep_traj = quota, keep_traj
        self.done_count = [0] * num_envs
        self.cur = [None] * num_envs
        self.episodes = []
        self.trajs = []
        self.intervened = None
        self.snapshots = None
        self.failures = []

    def start(self, i, env):
        r = env.robot
        self.cur[i] = dict(path=0.0, last=(r.px, r.py), min_gap=math.inf, danger=0, steps=0, interventions=0,
                           first_intervention=None, audit=deque(maxlen=16), v=[], w=[],
                           traj=[(r.px, r.py, r.theta)], humans=[[(h.px, h.py, h.radius) for h in env.humans]],
                           goal=(r.gx, r.gy), start=(r.px, r.py, r.theta), cmd=[])

    def __call__(self, i, env, info, done, action):
        if self.done_count[i] >= self.quota:
            return
        c = self.cur[i]
        r = env.robot
        c['path'] += math.hypot(r.px - c['last'][0], r.py - c['last'][1])
        c['last'] = (r.px, r.py)
        c['steps'] += 1
        if self.intervened is not None:
            c['interventions'] += int(self.intervened[i])
            if self.intervened[i] and c['first_intervention'] is None:
                c['first_intervention'] = c['steps'] - 1
        if self.snapshots is not None:
            snapshot = self.snapshots[i]
            snapshot['executed'] = np.asarray(action).tolist()
            snapshot['next_pose'] = [r.px, r.py, r.theta]
            c['audit'].append(snapshot)
        gaps = [math.hypot(h.px - r.px, h.py - r.py) - h.radius - r.radius for h in env.humans]
        c['min_gap'] = min(c['min_gap'], min(gaps) if gaps else math.inf)
        ex = getattr(env, 'last_executed', None)
        if ex is not None:
            c['v'].append(ex.v)
            c['w'].append(ex.r / env.time_step)
        if isinstance(info['info'], Danger):
            c['danger'] += 1
        c['traj'].append((r.px, r.py, r.theta))
        c['humans'].append([(h.px, h.py, h.radius) for h in env.humans])
        c['cmd'].append([float(x) for x in np.asarray(action).reshape(-1)[:2]])
        if done:
            out = type(info['info']).__name__
            fault = None
            if out == 'Collision' and env.humans:
                # attribute the contact: closing speed contributed by the robot vs by the pedestrian
                j = int(np.argmin(gaps))
                h = env.humans[j]
                u = np.array([h.px - r.px, h.py - r.py])
                u = u / max(np.linalg.norm(u), 1e-9)
                robot_close = float(np.dot([r.vx, r.vy], u))
                human_close = float(-np.dot([h.vx, h.vy], u))
                fault = dict(robot_closing=robot_close, human_closing=human_close,
                             pedestrian_induced=bool(human_close > max(robot_close, 0.0)))
                if c['v']:
                    window = max(1, round(1.0 / env.time_step))
                    speeds = c['v'][-window:]
                    yaw_rates = c['w'][-window:]
                    fault.update(
                        impact_speed=float(speeds[-1]),
                        impact_yaw_rate=float(yaw_rates[-1]),
                        stop_spin_last_second=float(np.mean([
                            abs(v) < 0.03 and abs(w) >= 0.5 for v, w in zip(speeds, yaw_rates)
                        ])),
                        standing_pedestrian=h.v_pref == 0,
                        robot_aware=bool(env.robot.visible and getattr(h, 'robot_aware', True)),
                    )
            ep = dict(env=i, k=self.done_count[i], seed=env.rand_seed, outcome=out, time=float(env.global_time), fault=fault,
                      steps=c['steps'], interventions=c['interventions'],
                      first_intervention=c['first_intervention'],
                      path=c['path'], min_gap=c['min_gap'], intrusion=c['danger'] / max(1, c['steps']),
                      v_mean=float(np.mean(c['v'])) if c['v'] else float('nan'),
                      w_abs_mean=float(np.mean(np.abs(c['w']))) if c['w'] else float('nan'),
                      start_goal_dist=math.hypot(c['goal'][0] - c['start'][0], c['goal'][1] - c['start'][1]))
            self.episodes.append(ep)
            if out == 'Collision' and c['audit']:
                self.failures.append({'seed': env.rand_seed, 'steps': c['steps'], 'states': list(c['audit'])})
            if len(self.trajs) < self.keep_traj:
                self.trajs.append(dict(seed=env.rand_seed, outcome=out, goal=c['goal'], traj=c['traj'],
                                       humans=c['humans'], v=c['v'], w=c['w'], cmd=c['cmd']))
            self.done_count[i] += 1

    def finished(self):
        return all(d >= self.quota for d in self.done_count)


def summarise(episodes, time_limit):
    n = len(episodes)
    succ = [e for e in episodes if e['outcome'] == 'ReachGoal']
    return dict(episodes=n, success=len(succ) / n,
                collision=sum(e['outcome'] == 'Collision' for e in episodes) / n,
                timeout=sum(e['outcome'] == 'Timeout' for e in episodes) / n,
                intervention_rate=sum(e['interventions'] for e in episodes) / sum(e['steps'] for e in episodes),
                intervention_episode_rate=sum(e['interventions'] > 0 for e in episodes) / n,
                nav_time=float(np.mean([e['time'] for e in succ])) if succ else float(time_limit),
                path_len=float(np.mean([e['path'] for e in succ])) if succ else float('nan'),
                path_ratio=float(np.mean([e['path'] / e['start_goal_dist'] for e in succ])) if succ else float('nan'),
                intrusion=float(np.mean([e['intrusion'] for e in episodes])),
                min_gap=float(np.mean([e['min_gap'] for e in episodes if math.isfinite(e['min_gap'])] or [float('nan')])),
                pedestrian_induced_collision=sum(1 for e in episodes if e.get('fault') and e['fault']['pedestrian_induced']) / n,
                v_mean=float(np.nanmean([e['v_mean'] for e in episodes])),
                w_abs_mean=float(np.nanmean([e['w_abs_mean'] for e in episodes])))


class PublishedCommand:
    """Stands in for the simulator's command integrator: the env executes the command a runtime published."""

    def __init__(self, inner):
        self.inner = inner
        self.v_cmd = self.w_cmd = 0.
        self.next = None

    def __getattr__(self, name):
        return getattr(self.inner, name)

    def reset(self):
        self.inner.reset()
        self.v_cmd = self.w_cmd = 0.
        self.next = None

    def publish(self, v, w):
        self.next = (float(v), float(w))

    def __call__(self, action):
        if self.next is None:
            raise RuntimeError('No published command for this step')
        self.v_cmd, self.w_cmd = self.next
        self.next = None
        return self.v_cmd, self.w_cmd


def run_episodes(envs, base, act_fn, episodes, num_envs, keep_traj):
    quota = int(math.ceil(episodes / num_envs))
    rec = Recorder(num_envs, quota, keep_traj)
    obs = envs.reset()
    for i, env in enumerate(base.envs):
        rec.start(i, env)
    base.recorder = rec
    orig_reset = [env.reset for env in base.envs]

    def wrap_reset(i):
        def f(*args, **kw):
            ob = orig_reset[i](*args, **kw)
            rec.start(i, base.envs[i])
            return ob
        return f
    for i, env in enumerate(base.envs):
        env.reset = wrap_reset(i)
    state = act_fn('init', None, None)
    guard = 0
    while not rec.finished():
        action, state = act_fn('act', obs, state)
        rec.intervened = state.get('intervened') if state is not None else None
        rec.snapshots = state.get('snapshots') if state is not None else None
        obs, rew, done, infos = envs.step(action)
        state = act_fn('done', done, state)
        guard += 1
        if guard > 100000:
            raise RuntimeError('evaluation did not terminate')
    eps = sorted(rec.episodes, key=lambda e: e['seed'])[:episodes]
    kept = {episode['seed'] for episode in eps}
    return eps, rec.trajs, [failure for failure in rec.failures if failure['seed'] in kept]


def evaluate_nn(actor_critic, cfg, env_name, episodes, phase='test', num_envs=16, device='cpu', keep_traj=0,
                adapter=None, stochastic=False, shield=False, predictive=None, seed_offset=0,
                noise=0., delay=0, audit=False, risk_attention=0., risk_residual=None, gst_side=False,
                perception=None, robot_runtime=None):
    envs, base = make_envs(env_name, cfg, num_envs, seed_offset, phase, device)
    sensed = None
    if perception is not None:
        from perception import SimulatedPerception
        sensed = SimulatedPerception(perception, num_envs, envs.observation_space.spaces['spatial_edges'].shape[0],
                                     cfg.sim.predict_steps, cfg.env.time_step * base.envs[0].pred_interval)
    side = None
    if gst_side:
        from gst_side import GSTSide
        side = GSTSide(cfg, num_envs, device, identities=perception.tracks if perception is not None else None)
    if actor_critic is not None:
        actor_critic.base.nenv = num_envs
        actor_critic.base.risk_attention_weight = risk_attention
        actor_critic.base.risk_prediction_dt = cfg.env.time_step * base.envs[0].pred_interval
    H = envs.observation_space.spaces['spatial_edges'].shape[0]
    planner = None
    if shield:
        from controllers import DWAShield
        planner = DWAShield(cfg.humans.radius_range[1], cfg.env.time_step * base.envs[0].pred_interval)
    if predictive is not None:
        from predictive import AdaptivePredictiveShield, PredictiveShield
        options = predictive.copy()
        model = AdaptivePredictiveShield if options.pop('adaptive', False) else PredictiveShield
        oracle = options.pop('oracle', None)
        if oracle:
            from oracle import IntentPlanner, OraclePlanner
            model = OraclePlanner if oracle == 'oracle' else IntentPlanner
            options.pop('planner_only', None)
        planner = model(cfg.humans.radius_range[1], cfg.env.time_step * base.envs[0].pred_interval, **options)
    runtimes = None
    if robot_runtime is not None:
        # Each lane is driven by the robot control loop, fed only by simulated scans and odometry, and
        # executes exactly the command the runtime publishes (including any output caps).
        from runtime import UnicycleRuntime
        runtimes = [UnicycleRuntime(tracking=perception, **robot_runtime) for _ in range(num_envs)]
        for lane, rt, env in zip(sensed.lanes, runtimes, base.envs):
            lane.on_scan = rt.scan
            env.unicycle_cmd = PublishedCommand(env.unicycle_cmd)
    histories = [deque(maxlen=delay + 1) for _ in range(num_envs)]
    policy_ms, planner_ms = [], []

    def act_fn(kind, x, state):
        if kind == 'init':
            if actor_critic is None:
                return {}
            return dict(h={'human_node_rnn': torch.zeros(num_envs, 1, actor_critic.base.human_node_rnn_size, device=device),
                           'human_human_edge_rnn': torch.zeros(num_envs, H + 1, actor_critic.base.human_human_edge_rnn_size, device=device)},
                        m=torch.zeros(num_envs, 1, device=device))
        if kind == 'act':
            if sensed is not None:
                # The policy and planners see only simulated detector and tracker output.
                x = sensed.observe(x, base.envs)
            if runtimes is not None:
                actions, flags = [], []
                for env, rt in zip(base.envs, runtimes):
                    r = env.robot
                    speed = r.vx * np.cos(r.theta) + r.vy * np.sin(r.theta)
                    v, w, info = rt.control(env.global_time, (r.px, r.py, r.theta), (speed, env.last_w), (r.gx, r.gy))
                    env.unicycle_cmd.publish(v, w)
                    actions.append(info['action'])
                    flags.append(info['intervened'])
                state['intervened'] = flags
                return np.asarray(actions, dtype=np.float32), state
            if noise or delay:
                from predictive import perturb_tracks
                x = perturb_tracks(x, base.envs, histories, noise, delay)
            if actor_critic is None:
                from controllers import goal_command
                proposals = np.asarray([env.unicycle_cmd.to_action(*goal_command(env)) for env in base.envs])
            else:
                start = perf_counter()
                with torch.no_grad():
                    _, action, _, h = actor_critic.act(x, state['h'], state['m'], deterministic=not stochastic)
                    if risk_residual is not None:
                        action = risk_residual(x, action)
                state['h'] = h
                if adapter is not None:
                    action = adapter(action)
                proposals = action.detach().cpu().numpy()
                policy_ms.append(1e3 * (perf_counter() - start) / num_envs)
            action = proposals
            if planner is not None:
                robots = x['robot_node'].cpu().numpy()
                edges = x['spatial_edges'].cpu().numpy()
                sigmas = x['spatial_sigma'].cpu().numpy() if 'spatial_sigma' in x else None
                if side is not None:
                    # The policy above saw its own observation; only the planner sees GST forecasts.
                    if sensed is not None:
                        side.observe(base.envs, edges, robots, sensed.identities, sensed.reused)
                    else:
                        side.observe(base.envs, edges, robots)
                    edges, sigmas = side.forecast(edges, robots)
                selected = []
                snapshots = []
                for i, env in enumerate(base.envs):
                    if hasattr(planner, 'prepare'):
                        planner.prepare(env)  # simulation-only ground truth, outside the timed call
                    start = perf_counter()
                    extra = {} if sigmas is None or predictive is None else {'sigma': sigmas[i]}
                    chosen = planner.select(proposals[i], robots[i], edges[i], env.unicycle_cmd, env.actuator, **extra)
                    planner_ms.append(1e3 * (perf_counter() - start))
                    selected.append(chosen)
                    if audit:
                        snapshots.append(dict(node=robots[i].tolist(), tracks=edges[i].tolist(),
                                              proposed=proposals[i].tolist(), changed=bool(chosen[1]),
                                              command=[env.unicycle_cmd.v_cmd, env.unicycle_cmd.w_cmd],
                                              wheels=list(env.actuator.wheels), queue=list(env.actuator.queue)))
                if audit:
                    state['snapshots'] = snapshots
                actions, state['intervened'] = zip(*selected)
                action = np.asarray(actions, dtype=proposals.dtype)
            return action, state
        if actor_critic is not None:
            state['m'] = torch.tensor([[0.0] if d else [1.0] for d in x], dtype=torch.float32, device=device)
        for i, (history, done) in enumerate(zip(histories, x)):
            if done:
                history.clear()
                if side is not None:
                    side.reset_lane(i)
                if sensed is not None:
                    sensed.reset_lane(i)
                if runtimes is not None:
                    runtimes[i].reset()
        return state

    if actor_critic is not None:
        training = actor_critic.training
        actor_critic.eval()
    eps, trajs, failures = run_episodes(envs, base, act_fn, episodes, num_envs, keep_traj)
    if actor_critic is not None:
        actor_critic.train(training)
    envs.close()
    result = dict(summary=summarise(eps, cfg.env.time_limit), episodes=eps, trajs=trajs)
    if audit:
        result['failures'] = failures
    for name, samples in [('policy_batch_per_lane', policy_ms), ('planner', planner_ms)]:
        if samples:
            result['summary'][f'{name}_p95_ms'] = float(np.quantile(samples, 0.95))
    return result


def evaluate_baseline(name, cfg, env_name, episodes, phase='test', num_envs=16, keep_traj=0, seed=0,
                      seed_offset=0):
    import controllers
    pol = controllers.make(name, seed)
    envs, base = make_envs(env_name, cfg, num_envs, seed_offset, phase, 'cpu')
    last_obs = {}

    def act_fn(kind, x, state):
        if kind == 'init' or kind == 'done':
            return state
        acts = []
        for i, env in enumerate(base.envs):
            ob = {k: v[i].cpu().numpy() for k, v in x.items()}
            acts.append(pol(env, ob))
        return torch.tensor(np.array(acts), dtype=torch.float32), state

    eps, trajs, _ = run_episodes(envs, base, act_fn, episodes, num_envs, keep_traj)
    envs.close()
    return dict(summary=summarise(eps, cfg.env.time_limit), episodes=eps, trajs=trajs)


def legacy_to_corrected_adapter(cfg):
    """Feed a legacy-trained policy's raw (dv, dtheta) [m/s, rad] into the corrected simulator."""
    uc = cfg.unicycle

    def f(action):
        dv = action[:, 0].clamp(-0.1, 0.087) / uc.dv_max
        dth = action[:, 1].clamp(-0.06, 0.06) / (uc.w_max * cfg.env.time_step)
        return torch.stack((dv, dth), 1)
    return f


def load_run(run_dir):
    with open(os.path.join(run_dir, 'run.json')) as f:
        return json.load(f)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('--run', default=None)
    ap.add_argument('--ckpt', default='best_val.pt')
    ap.add_argument('--baseline', default=None, choices=['random', 'stationary', 'goal_p', 'dwa'])
    ap.add_argument('--variant', default='corrected', choices=['corrected', 'legacy'])
    ap.add_argument('--stage', default=None)
    ap.add_argument('--scenario', default='nominal')
    ap.add_argument('--set', action='append', default=[])
    ap.add_argument('--pred', default=None, choices=['const_vel', 'gst'])
    ap.add_argument('--episodes', type=int, default=500)
    ap.add_argument('--num-envs', type=int, default=20)
    ap.add_argument('--phase', default='test')
    ap.add_argument('--in-corrected-sim', action='store_true', help='evaluate a legacy policy in the corrected sim')
    ap.add_argument('--stochastic', action='store_true')
    ap.add_argument('--shield', action='store_true', help='filter PPO actions through observation-only DWA')
    ap.add_argument('--predictive', choices=['mpc', 'vo', 'planner', 'hold', 'adaptive', 'oracle', 'intent'],
                    help='oracle: planner-only with true pedestrian futures (headroom reference, one lane); '
                         'intent: planner-only knowing current goals and speeds but not interactions')
    ap.add_argument('--horizon', type=float, default=2.5)
    ap.add_argument('--uncertainty', type=float, default=0.035)
    ap.add_argument('--perception', action='store_true',
                    help='replace perfect tracks with simulated LiDAR detection and Kalman tracking')
    ap.add_argument('--perception-config', help='JSON overrides for LidarPersonModel (implies --perception)')
    ap.add_argument('--robot-runtime', action='store_true',
                    help='drive each lane with scripts/unicycle/runtime.py (needs --perception and --run)')
    ap.add_argument('--cap-v', type=float, help='robot runtime: published speed cap [m/s], e.g. the gate\'s 0.10')
    ap.add_argument('--cap-w', type=float, help='robot runtime: published yaw-rate cap [rad/s], e.g. 0.5')
    ap.add_argument('--gst-side', action='store_true',
                    help='predictive planners use GST forecasts; the policy keeps its constant-velocity observation')
    ap.add_argument('--sigma-scale', type=float, default=0.,
                    help='predictive planners: add this many GST 1-sigma forecast spreads to the clearance margin')
    ap.add_argument('--seed-offset', type=int, default=0)
    ap.add_argument('--track-noise', type=float, default=0.)
    ap.add_argument('--track-delay', type=int, default=0, help='pedestrian sensor delay in control ticks')
    ap.add_argument('--audit', action='store_true', help='preserve the last four seconds of collision states')
    ap.add_argument('--risk-attention', type=float, default=0.)
    ap.add_argument('--risk-residual', help='optional selective imitation residual checkpoint')
    ap.add_argument('--traj', type=int, default=0, help='number of trajectories to store')
    ap.add_argument('--out', default=None)
    ap.add_argument('--cpu', action='store_true')
    ap.add_argument('--threads', type=int, default=1)
    a = ap.parse_args()
    if not 1 <= a.horizon <= 4 or not all(math.isfinite(v) and v >= 0 for v in (
            a.uncertainty, a.track_noise, a.track_delay, a.seed_offset, a.risk_attention)):
        ap.error('Horizon must be 1–4 seconds, and uncertainty, noise, delay and offset nonnegative')
    if a.shield and a.predictive:
        ap.error('Choose the original shield or one predictive controller')
    if a.audit and not (a.shield or a.predictive):
        ap.error('Collision-state audit requires a shield or predictive controller')
    if a.phase in ('val', 'test') and a.seed_offset + a.episodes > 1000:
        ap.error('Seed panel must stay within the chosen validation or held-out block')
    if not (a.run or a.baseline or a.predictive in ('planner', 'oracle', 'intent')):
        ap.error('Provide --run, --baseline or --predictive planner/oracle')
    a.perception = a.perception or bool(a.perception_config)
    if a.perception and (a.track_noise or a.track_delay or a.baseline or a.pred == 'gst'
                         or a.predictive in ('oracle', 'intent')):
        ap.error('--perception replaces the noise/delay models and needs a constant-velocity observation')
    if a.robot_runtime and (not a.perception or not a.run or a.ckpt is None or a.gst_side or a.audit
                            or a.predictive not in (None, 'adaptive') or a.risk_residual or a.risk_attention):
        ap.error('--robot-runtime needs --run and --perception, with --shield, --predictive adaptive or plain PPO')
    if (a.cap_v is not None or a.cap_w is not None) and not a.robot_runtime:
        ap.error('--cap-v/--cap-w apply to --robot-runtime')
    if a.gst_side and (a.pred == 'gst' or a.predictive in (None, 'oracle', 'intent')):
        ap.error('--gst-side feeds a forecast-based --predictive controller next to a constant-velocity observation')
    if a.sigma_scale and (a.sigma_scale < 0 or not (a.pred == 'gst' or a.gst_side)
                          or a.predictive in (None, 'oracle', 'intent')):
        ap.error('--sigma-scale needs GST forecasts (--pred gst or --gst-side) and a forecast-based --predictive controller')
    if a.predictive in ('oracle', 'intent') and (a.num_envs != 1 or a.track_noise or a.track_delay or a.audit):
        ap.error('Oracle forecasts need one lane (shared goal-change RNG) and no observation perturbations')
    if a.baseline and (a.predictive or a.track_noise or a.track_delay or a.audit):
        ap.error('Use native PPO or planner-only for predictive control and observation perturbations')
    if a.risk_residual and (not a.run or a.baseline or a.predictive == 'planner' or a.in_corrected_sim):
        ap.error('Risk residual requires a native PPO run')
    torch.set_num_threads(a.threads)
    from crowd_nav.configs.config_unicycle import SCENARIOS
    overrides = runcfg.parse_sets(a.set)
    if a.run:
        meta = load_run(a.run)
        variant = meta['cli']['variant']
        stage = a.stage or meta['cli']['stage']
        pred = a.pred or meta['cli']['pred']
        rf = meta['robot_frame_obs']
        base_over = dict(meta.get('overrides', {}))
        if a.in_corrected_sim:
            if variant != 'legacy':
                raise SystemExit('--in-corrected-sim is for legacy policies')
            variant, base_over = 'corrected', {'unicycle.obs_extras': False}
        sim_variant = variant
    else:
        sim_variant, stage, pred, rf, base_over = a.variant, a.stage or 'A', a.pred or 'const_vel', None, {}
    # order: run's training overrides, then --set, then the unseen scenario (scenario always wins)
    base_over.update(overrides)
    if sim_variant == 'corrected':
        base_over.update(SCENARIOS[a.scenario])
    elif a.scenario != 'nominal':
        raise SystemExit('scenarios are defined for the corrected simulator')
    algo = dict(num_processes=a.num_envs)
    cfg, args, env_name = runcfg.build(sim_variant, stage, base_over, pred, algo, rf, cuda=not a.cpu)
    cfg.sim.expose_gst_sigma = bool(a.sigma_scale)
    if (a.shield or a.predictive) and (a.baseline or sim_variant != 'corrected' or a.in_corrected_sim
                     or cfg.unicycle.drive != 'waffle' or cfg.unicycle.action_mode == 'legacy_raw'):
        ap.error('--shield requires a native Waffle PPO checkpoint and actuator')
    if a.risk_residual and (sim_variant != 'corrected' or pred != 'const_vel'
                            or not cfg.unicycle.obs_extras or cfg.env.time_step != 0.25
                            or cfg.data.pred_timestep != 0.25):
        ap.error('The residual expects the native 0.25 s constant-velocity observation layout')
    device = torch.device(cfg.training.device)
    if a.baseline:
        if sim_variant != 'corrected':
            raise SystemExit('reference controllers act through the corrected Waffle model')
        res = evaluate_baseline(a.baseline, cfg, env_name, a.episodes, a.phase, a.num_envs, a.traj,
                                seed_offset=a.seed_offset)
        label = a.baseline
    else:
        from rl.networks.model import Policy
        from vec import InProcessVecEnv
        actor_critic = None
        if a.predictive not in ('planner', 'oracle', 'intent') and not a.robot_runtime:
            probe = InProcessVecEnv(env_name, cfg, 1, 0, a.phase)
            actor_critic = Policy(probe.observation_space.spaces, probe.action_space, base_kwargs=args,
                                  base=cfg.robot.policy).to(device)
            state = torch.load(os.path.join(a.run, 'checkpoints', a.ckpt), map_location=device, weights_only=True)
            actor_critic.load_state_dict(state, strict=True)
        predictive = None if not a.predictive else dict(
            horizon=a.horizon, uncertainty=a.uncertainty, velocity_obstacle=a.predictive == 'vo',
            sequences=a.predictive != 'hold', adaptive=a.predictive == 'adaptive')
        if predictive is not None and a.sigma_scale:
            predictive['sigma_scale'] = a.sigma_scale
        if a.predictive == 'planner':
            predictive['planner_only'] = True
        if a.predictive in ('oracle', 'intent'):
            predictive['oracle'] = a.predictive
        residual = None
        if a.risk_residual:
            from risk_student import RiskResidual
            residual = RiskResidual().to(device)
            residual.load_state_dict(torch.load(a.risk_residual, map_location=device, weights_only=True))
            residual.eval()
        adapter = legacy_to_corrected_adapter(cfg) if a.in_corrected_sim else None
        perception_model = None
        if a.perception:
            from perception import LidarPersonModel
            perception_model = LidarPersonModel.load(a.perception_config)
        res = evaluate_nn(actor_critic, cfg, env_name, a.episodes, a.phase, a.num_envs, device, a.traj, adapter,
                          a.stochastic, a.shield, predictive, a.seed_offset, a.track_noise, a.track_delay, a.audit,
                          a.risk_attention, residual, a.gst_side, perception_model,
                          dict(run_dir=a.run, ckpt=a.ckpt, horizon=a.horizon, uncertainty=a.uncertainty,
                               max_v=a.cap_v, max_w=a.cap_w,
                               controller='adaptive' if a.predictive == 'adaptive' else 'shield' if a.shield else 'ppo')
                          if a.robot_runtime else None)
        label = '%s:%s' % (a.run, a.ckpt) if actor_critic is not None or a.robot_runtime else 'planner'
    res['meta'] = dict(label=label, stage=stage, scenario=a.scenario, sim_variant=sim_variant, pred=pred,
                       phase=a.phase, overrides=base_over, stochastic=a.stochastic, shield=a.shield,
                       predictive=a.predictive, horizon=a.horizon, uncertainty=a.uncertainty,
                       seed_offset=a.seed_offset, track_noise=a.track_noise, track_delay=a.track_delay,
                       risk_attention=a.risk_attention, risk_residual=a.risk_residual, sigma_scale=a.sigma_scale, gst_side=a.gst_side, robot_runtime=a.robot_runtime,
                       cap_v=a.cap_v, cap_w=a.cap_w,
                       perception=perception_model.as_dict() if a.baseline is None and a.perception else None)
    print(json.dumps(dict(res['meta'], **res['summary']), indent=1))
    if a.out:
        os.makedirs(os.path.dirname(a.out) or '.', exist_ok=True)
        with open(a.out, 'x') as f:
            json.dump(res, f, default=float)


if __name__ == '__main__':
    main()
