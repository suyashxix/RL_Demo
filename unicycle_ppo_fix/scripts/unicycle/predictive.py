"""Observation-only, receding-horizon controller for the Waffle Pi."""

from copy import copy
from functools import lru_cache
import math

import numpy as np

if __package__:
    from .controllers import DWAShield, command_grid, goal_cost, goal_twist, pedestrian_paths
else:
    from controllers import DWAShield, command_grid, goal_cost, goal_twist, pedestrian_paths


def perturb_tracks(observation, envs, histories, noise, delay):
    """Perturb the policy input while keeping simulator physics and episode RNG untouched."""
    source = observation['spatial_edges'].detach().cpu().numpy()
    robots = observation['robot_node'].detach().cpu().numpy().reshape(len(envs), -1)
    perturbed = np.full_like(source, 15.)
    counts = []
    for i, (env, history) in enumerate(zip(envs, histories)):
        rows = source[i][~np.all(source[i, :, :2] == 15., axis=1)]
        paths = rows.reshape(len(rows), source.shape[-1] // 2, 2).copy()
        paths += robots[i, :2]
        if noise:
            rng = np.random.default_rng([env.rand_seed, env.step_counter, 6721])
            paths += rng.normal(0., noise, (len(paths), 1, 2))
        history.append(paths)
        # Retain stale world tracks and express them relative to the robot's current pose.
        relative = history[-delay - 1 if len(history) > delay else 0] - robots[i, :2]
        order = np.argsort(np.linalg.norm(relative[:, 0], axis=1), kind='stable')
        perturbed[i, :len(order)] = relative[order].reshape(len(order), source.shape[-1])
        counts.append([max(1, len(order))])
    return {**observation,
            'spatial_edges': observation['spatial_edges'].new_tensor(perturbed),
            'detected_human_num': observation['detected_human_num'].new_tensor(counts)}


def closest_approach(relative_position, relative_velocity, horizon):
    """Finite-horizon velocity-obstacle test for a pair of moving discs."""
    speed_sq = np.sum(relative_velocity ** 2, axis=-1)
    t = np.clip(-np.sum(relative_position * relative_velocity, axis=-1) /
                np.maximum(speed_sq, 1e-12), 0., horizon)
    return t, np.linalg.norm(relative_position + t[..., None] * relative_velocity, axis=-1)


@lru_cache(maxsize=32)
def maneuver_bank(steps, dt, vmax, wmax, sequences, vmin=0.):
    grid = command_grid(0., vmax, wmax, 4, 9)
    if vmin < 0:
        # Backing away, straight or turning; only offered when the drive model allows reverse.
        grid = np.concatenate((grid, command_grid(vmin, 0.5 * vmin, wmax, 2, 9)))
    holds = np.broadcast_to(grid[:, None], (len(grid), steps, 2))
    if not sequences:
        return holds
    # A first turn or yield, followed by straight travel or a counter-turn.
    templates = []
    for duration in (0.5, 1.0):
        split = max(1, min(steps - 1, round(duration / dt)))
        for speed in (0., 0.55 * vmax, vmax):
            for steer in (-1., -0.55, 0., 0.55, 1.):
                for counter in (0., -0.65 * steer):
                    path = np.zeros((steps, 2))
                    path[:split] = [speed, steer * wmax]
                    path[split:] = [vmax, 0.]
                    path[split:min(steps, split * 2), 1] = counter * wmax
                    templates.append(path)
    return np.concatenate((holds, templates))


def feasible_commands(desired, command):
    """Apply the per-tick command integrator limits along every candidate."""
    targets = desired.copy()
    if command.mode == 'delta_v':
        speed = np.full(len(targets), command.v_cmd)
        for tick in range(targets.shape[1]):
            speed = np.clip(targets[:, tick, 0], speed - command.dv_max, speed + command.dv_max)
            targets[:, tick, 0] = speed
    return targets


class PredictiveShield:
    def __init__(self, pedestrian_radius, prediction_dt, horizon=2.5, uncertainty=0.035,
                 velocity_obstacle=False, planner_only=False, sequences=True, sigma_scale=0.):
        self.pedestrian_radius = pedestrian_radius
        self.prediction_dt = prediction_dt
        self.horizon = horizon
        self.uncertainty = uncertainty
        self.velocity_obstacle = velocity_obstacle
        self.planner_only = planner_only
        self.sequences = sequences
        self.sigma_scale = sigma_scale

    def forecast(self, spatial_edges, times):
        """Robot-relative pedestrian positions [human, time, xy] and optional per-pedestrian radii."""
        return pedestrian_paths(spatial_edges, times, self.prediction_dt), None

    def spread(self, spatial_edges, sigma, times):
        """Clearance margin [human, time] from the predictor's 1-sigma spread, or None.

        sigma holds one value per observation row and forecast step (NaN without a learned prediction).
        It is interpolated from zero at t = 0, and grows linearly beyond the last forecast step.
        """
        if sigma is None or not self.sigma_scale:
            return None
        pts = np.asarray(spatial_edges, dtype=float).reshape(len(spatial_edges), -1, 2)
        valid = np.all(np.isfinite(pts), axis=(1, 2)) & ~np.all(pts[:, 0] == 15.0, axis=1)
        values = np.nan_to_num(np.asarray(sigma, dtype=float).reshape(len(spatial_edges), -1)[valid], nan=0.)
        knots = self.prediction_dt * np.arange(values.shape[1] + 1)
        values = np.concatenate((np.zeros((len(values), 1)), values), axis=1)
        times = np.asarray(times)
        inside = np.array([np.interp(np.minimum(times, knots[-1]), knots, row) for row in values])
        beyond = values[:, -1:] * np.maximum(times / knots[-1], 1.)
        return self.sigma_scale * np.where(times <= knots[-1], inside, beyond)

    def select(self, proposed, robot_node, spatial_edges, command, actuator, audit=False, sigma=None):
        x, y, radius, gx, gy, _, theta = np.asarray(robot_node).reshape(-1)[:7]
        steps = max(1, round(self.horizon / actuator.dt))
        times = actuator.h * np.arange(steps * actuator.p.substeps + 1)
        humans, radii = self.forecast(spatial_edges, times)
        if not len(humans):
            return (proposed, False, {}) if audit else (proposed, False)
        # Per-pedestrian combined radius; a constant unless the forecast supplies true radii.
        body = radius + (np.full(len(humans), self.pedestrian_radius) if radii is None else radii)
        spread = self.spread(spatial_edges, sigma, times)
        reach = command.v_max * times[-1] + body.max() + 0.06 + self.uncertainty * times[-1]
        if spread is not None:
            reach += spread[:, -1].max()
        if not audit and np.all(np.any((humans.min(axis=1) > reach) | (humans.max(axis=1) < -reach), axis=1)):
            return proposed, False
        goal = np.array([gx - x, gy - y])
        term = copy(command)(proposed)
        required = np.clip((np.linalg.norm(humans[:, 0], axis=-1) - body).min() - 0.005, 0., 0.06)
        moving = np.linalg.norm(humans[:, 1] - humans[:, 0], axis=-1) > 0.05 * actuator.h
        padding = self.uncertainty * moving[:, None] * times[1:]
        if spread is not None:
            padding = padding + spread[:, 1:]

        def predict(commands):
            poses = actuator.rollout(theta, commands)
            xy = np.concatenate((np.zeros((len(poses), 1, 2)), poses[..., :2]), axis=1)
            r = humans[None] - xy[:, None]
            _, distances = closest_approach(r[..., :-1, :], np.diff(r, axis=2), 1.)
            gap = distances - body[None, :, None]
            return poses, gap.min(axis=1), (gap - padding).min(axis=1)

        proposal = np.broadcast_to(term, (1, steps, 2))
        first_pose, first_gap, first_robust = predict(proposal)
        if first_robust.min() >= required and not (audit or self.planner_only):
            return proposed, False
        desired = maneuver_bank(steps, actuator.dt, command.v_max, command.w_max, self.sequences, command.v_min)
        candidates = feasible_commands(desired, command)
        poses, gaps, robust = predict(candidates)
        last = poses[:, -1]
        v, w = candidates[:, 0].T
        cost = goal_cost(last, goal, v, command.v_cmd)
        cost += 0.08 * np.abs(w - command.w_cmd) + 0.15 * np.abs(w - term[1]) + 0.3 * np.abs(v - term[0])
        cost += 0.18 * np.maximum(0., 0.23 - robust).mean(axis=1)
        if self.velocity_obstacle:
            human_velocity = (humans[:, -1] - humans[:, -2]) / actuator.h
            robot_velocity = (poses[:, -1, :2] - poses[:, -2, :2]) / actuator.h
            rel = humans[:, -1] - last[:, None, :2]
            _, separation = closest_approach(rel, human_velocity - robot_velocity[:, None], 1.)
            cost += 0.8 * np.maximum(0., body[None] + 0.15 - separation).max(axis=1)
        safe = robust.min(axis=1) >= required
        if np.any(safe):
            best = int(np.argmin(np.where(safe, cost, np.inf)))
        else:
            # Physical clearance takes precedence when the growing margin cannot be met.
            contact = gaps < 0.
            first_hit = np.where(contact.any(axis=1), contact.argmax(axis=1), len(times))
            worst = gaps.min(axis=1)
            best = int(np.lexsort((cost, -worst, -first_hit))[0])
            initial_hits = np.flatnonzero(first_gap[0] < 0.)
            initial_hit = int(initial_hits[0]) if len(initial_hits) else len(times)
            if (first_hit[best], worst[best]) <= (initial_hit, first_gap.min()):
                best = None
        action = proposed if best is None else command.to_action(*candidates[best, 0])
        changed = best is not None and not np.allclose(candidates[best, 0], term)
        if not changed:
            action = proposed
        if not audit:
            return action, changed
        clearance = gaps.min(axis=1)
        hold_commands = np.broadcast_to(candidates[:36, :1], candidates[:36].shape)
        _, holds, _ = predict(hold_commands)
        reach_envelope = np.linalg.norm(humans, axis=-1) + command.v_max * times
        info = {
            'proposal_gap': float(first_gap.min()),
            'hold_gap': float(holds.min(axis=1).max()),
            'sequence_gap': float(clearance.max()),
            'escape_while_moving': bool(np.any((v > 0.03) & (clearance >= 0))),
            # A sufficient impossibility witness *under this forecast*, even allowing
            # arbitrary direction and immediate full speed from the current pose.
            'reach_disk_covered': bool(np.any(reach_envelope < body[:, None])),
            'reach_disk_covered_small_radius': bool(np.any(reach_envelope < radius + 0.25)),
            'first_pose': first_pose[0, actuator.p.substeps - 1].tolist(),
        }
        return action, changed, info


class AdaptivePredictiveShield:
    """Use goal-led planning amid moving tracks and retain PPO around standing tracks."""

    def __init__(self, radius, prediction_dt, **options):
        self.local = DWAShield(radius, prediction_dt)
        self.moving = PredictiveShield(radius, prediction_dt, planner_only=True, **options)
        self.prediction_dt = prediction_dt

    def select(self, proposed, robot_node, spatial_edges, command, actuator, sigma=None):
        humans = pedestrian_paths(spatial_edges, [0., self.prediction_dt], self.prediction_dt)
        if not len(humans):
            return proposed, False
        nearby = np.linalg.norm(humans[:, 0], axis=-1) < 3.
        moving = np.linalg.norm(humans[:, 1] - humans[:, 0], axis=-1) > 0.08 * self.prediction_dt
        if not np.any(nearby & moving) or np.any(nearby & ~moving):
            return self.local.select(proposed, robot_node, spatial_edges, command, actuator)
        x, y, _, gx, gy, _, theta = np.asarray(robot_node).reshape(-1)[:7]
        goal = command.to_action(*goal_twist(gx - x, gy - y, theta, command.v_max, command.w_max))
        action, _ = self.moving.select(goal, robot_node, spatial_edges, command, actuator, sigma=sigma)
        if np.allclose(copy(command)(action), copy(command)(proposed)):
            return proposed, False
        return action, True
