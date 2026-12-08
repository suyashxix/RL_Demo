"""Non-learned reference controllers that act through exactly the same Waffle actuator as PPO.

They return normalised actions via env.unicycle_cmd.to_action(v, w), so the command integrator,
wheel limits, latency and lag are identical to what the learned policy experiences.
  random      uniform actions in [-1, 1]^2
  stationary  v = 0, w = 0 (diagnostic: collisions here are caused by pedestrians)
  goal_p      goal-directed proportional controller, ignores pedestrians
  dwa         dynamic-window approach using the policy's own observation (const-vel predictions)
"""
import math
from copy import copy

import numpy as np


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


class RandomPolicy:
    def __init__(self, rng):
        self.rng = rng

    def __call__(self, env, ob):
        return self.rng.uniform(-1, 1, 2)


class StationaryPolicy:
    def __call__(self, env, ob):
        return env.unicycle_cmd.to_action(0.0, 0.0)


def goal_command(env, k_w=2.5):
    r = env.robot
    uc = env.config.unicycle
    return goal_twist(r.gx - r.px, r.gy - r.py, r.theta, uc.v_max, uc.w_max, k_w)


def goal_twist(dx, dy, yaw, vmax, wmax, k_w=2.5):
    e = wrap(math.atan2(dy, dx) - yaw)
    w = max(-wmax, min(wmax, k_w * e))
    v = vmax * max(0.0, math.cos(e)) ** 3
    dist = math.hypot(dx, dy)
    v = min(v, max(0.05, dist / 1.0))
    return v, w


class GoalPPolicy:
    def __call__(self, env, ob):
        return env.unicycle_cmd.to_action(*goal_command(env))


def pedestrian_paths(edges, times, prediction_dt):
    """Interpolate the visible observation tracks, extrapolating with their mean velocity."""
    if not len(edges):
        return np.empty((0, len(times), 2))
    pts = np.asarray(edges, dtype=float).reshape(len(edges), -1, 2)
    pts = pts[np.all(np.isfinite(pts), axis=(1, 2)) & ~np.all(pts[:, 0] == 15.0, axis=1)]
    last = pts.shape[1] - 1
    if last == 0:
        return np.repeat(pts, len(times), axis=1)
    samples = np.asarray(times) / prediction_dt
    start = np.minimum(samples.astype(int), last - 1)
    frac = (np.minimum(samples, last) - start)[None, :, None]
    extra = np.maximum(samples - last, 0)[None, :, None]
    return pts[:, start] + frac * (pts[:, start + 1] - pts[:, start]) + extra * (pts[:, -1:] - pts[:, :1]) / last


def goal_cost(poses, goal, speed, previous_speed):
    delta = goal - poses[:, :2]
    heading = np.arctan2(delta[:, 1], delta[:, 0]) - poses[:, 2]
    heading = np.abs(np.arctan2(np.sin(heading), np.cos(heading)))
    return np.linalg.norm(delta, axis=1) + 0.3 * heading - 0.2 * speed + 0.05 * np.abs(speed - previous_speed)


class DWAPolicy:
    """Sampling-based DWA: (v, w) grid, 2 s rollout of ideal unicycle kinematics, pedestrians from the
    observation (current + 5 predicted positions at 0.25 s, extrapolated beyond), hard collision check
    with a safety margin, cost = goal distance + heading + clearance."""

    def __init__(self, horizon=2.0, dt=0.25, margin=0.1, nv=5, nw=15):
        self.horizon, self.dt, self.margin, self.nv, self.nw = horizon, dt, margin, nv, nw

    def __call__(self, env, ob):
        r = env.robot
        uc = env.config.unicycle
        times = self.dt * np.arange(1, round(self.horizon / self.dt) + 1)
        humans = pedestrian_paths(ob['spatial_edges'], times, env.time_step * env.pred_interval)
        v, w = command_grid(0.0, uc.v_max, uc.w_max, self.nv, self.nw).T
        half = 0.5 * w[:, None] * times
        distance = v[:, None] * times * np.sinc(half / np.pi)
        xy = distance[..., None] * np.stack((np.cos(r.theta + half), np.sin(r.theta + half)), axis=-1)
        end = np.column_stack((xy[:, -1], r.theta + 2 * half[:, -1]))
        cost = goal_cost(end, np.array([r.gx - r.px, r.gy - r.py]), v, env.unicycle_cmd.v_cmd)
        if len(humans):
            clearance = np.linalg.norm(xy[:, None] - humans, axis=-1).min(axis=(1, 2))
            clearance -= r.radius + env.config.humans.radius + self.margin
            cost += 2.0 * np.maximum(0.0, 1.0 - clearance) ** 2
            cost[clearance < 0] = np.inf
        best = (0.0, uc.w_max) if np.all(np.isinf(cost)) else (v[cost.argmin()], w[cost.argmin()])
        return env.unicycle_cmd.to_action(*best)


def command_grid(v_min, v_max, w_max, nv, nw):
    speed, yaw = np.meshgrid(np.linspace(v_min, v_max, nv), np.linspace(-w_max, w_max, nw), indexing='ij')
    return np.column_stack((speed.ravel(), yaw.ravel()))


class DWAShield:
    """Assess an action using policy observations and a local actuator state estimate.

    The caller supplies the command integrator and a WaffleActuator populated from
    wheel feedback and the controller's command history. Planning leaves both intact.
    """

    def __init__(self, pedestrian_radius, prediction_dt, horizon=2.0, margin=0.06):
        self.pedestrian_radius = pedestrian_radius
        self.prediction_dt = prediction_dt
        self.horizon = horizon
        self.margin = margin

    def select(self, proposed, robot_node, spatial_edges, command, actuator):
        x, y, radius, gx, gy, _, theta = np.asarray(robot_node).reshape(-1)[:7]
        steps = max(1, math.ceil(self.horizon / actuator.dt))
        humans = pedestrian_paths(spatial_edges, actuator.dt * np.arange(steps + 1), self.prediction_dt)
        if not len(humans):
            return proposed, False
        body_radius = radius + self.pedestrian_radius
        current_gap = np.linalg.norm(humans[:, 0], axis=-1) - body_radius
        # A separating axis beyond the maximum robot travel clears the full track.
        reach = command.v_max * steps * actuator.dt + body_radius + self.margin
        if np.all(np.any((humans.min(axis=1) > reach) | (humans.max(axis=1) < -reach), axis=1)):
            return proposed, False
        goal = np.array([gx - x, gy - y])

        def rollout(target):
            model = copy(actuator)
            model.queue = actuator.queue.copy()
            pose = (0.0, 0.0, theta)
            path = [pose[:2]]
            for _ in range(steps):
                pose = model.step(*pose, *target)[:3]
                path.append(pose[:2])
            relative = humans - np.asarray(path)
            # Find closest approach within each interval using relative segment motion.
            start = relative[:, :-1]
            delta = np.diff(relative, axis=1)
            fraction = np.clip(-np.sum(start * delta, axis=-1) /
                               np.maximum(np.sum(delta * delta, axis=-1), 1e-12), 0.0, 1.0)
            gap = np.linalg.norm(start + fraction[..., None] * delta, axis=-1) - body_radius
            return pose, gap.min(axis=0)

        target = copy(command)(proposed)
        _, proposal_gap = rollout(target)
        # Current margin violations should not block an action that is already clearing them.
        required = min(self.margin, max(0.0, float(current_gap.min()) - 0.005))
        if proposal_gap.min() >= required:
            return proposed, False

        grid = command_grid(command.v_min, command.v_max, command.w_max, 4, 9)
        actions = np.unique([command.to_action(v, w) for v, w in grid], axis=0)
        targets = np.array([copy(command)(action) for action in actions])
        outcomes = [rollout(target) for target in targets]
        poses, gaps = [np.asarray(part) for part in zip(*outcomes)]
        minimum = gaps.min(axis=1)
        v, w = targets.T
        cost = goal_cost(poses, goal, v, command.v_cmd)
        cost += 0.15 * np.abs(w - target[1]) + 0.15 * np.abs(v - target[0])
        safe = minimum >= required
        if np.any(safe):
            best = int(np.argmin(np.where(safe, cost, np.inf)))
        else:
            # Prefer delaying predicted contact, then improving the worst penetration.
            def risk(gap):
                hit = np.flatnonzero(gap < 0.0)
                return (int(hit[0]) if len(hit) else steps, float(gap.min()))
            best = max(range(len(actions)), key=lambda i: (*risk(gaps[i]), -cost[i]))
            if risk(gaps[best]) <= risk(proposal_gap):
                return proposed, False
        return actions[best], True


def make(name, seed=0):
    if name == 'random':
        return RandomPolicy(np.random.RandomState(seed))
    if name == 'stationary':
        return StationaryPolicy()
    if name == 'goal_p':
        return GoalPPolicy()
    if name == 'dwa':
        return DWAPolicy()
    raise KeyError(name)
