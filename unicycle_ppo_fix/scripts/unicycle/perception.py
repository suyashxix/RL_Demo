"""Simulated LiDAR person detection and tracking for the native-unicycle policy (simulation only).

Replaces the simulator's perfect pedestrian tracks with what a robot pipeline produces: a 2-D LiDAR
person detector feeding the constant-velocity Kalman tracker in ``waffle_pi/tracking.py``. The policy
observation is then rebuilt exactly as ``scripts/unicycle/deployment.py`` does on the robot (tracker
position plus velocity times 0.25-1.25 s), and the GST side channel receives tracker positions and IDs.

The detector is a geometric model, not a ray tracer, with parameters from the measured hardware
(about 228 beams per revolution, 10 Hz, useful person range about 3 m):

* a person is seen as a leg pair of reflective half-width ``leg_half_width``; the number of beams on it
  falls with range, and detection probability ramps from 0 to 1 between ``min_beams`` and ``full_beams``
  (with the defaults: certain to about 2 m, about 50 % at 2.9 m, none beyond ``range_max``);
* nearer people occlude farther ones by angular overlap of those leg pairs;
* the detected centre has Gaussian error growing with range;
* people closer together than ``merge_distance`` produce one detection at their midpoint;
* transient false positives appear at ``false_rate`` per scan, and each episode places a Poisson number
  (mean ``clutter_mean``) of persistent clutter points that look like standing people.

Every value is provisional until it is fitted to a walk-by recording from the robot.
"""
from dataclasses import asdict, dataclass
import json
import math

import numpy as np

from waffle_pi.tracking import Tracker


@dataclass
class LidarPersonModel:
    beams: int = 228
    scan_hz: float = 10.0
    range_max: float = 3.0
    range_min: float = 0.22
    leg_half_width: float = 0.12   # half of the two legs' reflective width (2 x ~0.12 m), gap excluded
    min_beams: float = 2.0
    full_beams: float = 4.0
    noise_base: float = 0.03
    noise_per_m: float = 0.02
    merge_distance: float = 0.45
    false_rate: float = 0.1
    clutter_mean: float = 1.0
    clutter_box: float = 3.5
    # tracker and observation
    tracks: int = 10
    confirm_hits: int = 2
    max_age: float = 0.5
    gate: float = 0.6
    expiry: float = 1.0
    measurement_std: float = 0.08
    process_std: float = 0.5
    visible_range: float = 4.55     # deployment.py: 4.0 + 0.25 + 0.30

    @classmethod
    def load(cls, path=None):
        if not path:
            return cls()
        with open(path) as handle:
            return cls(**json.load(handle))

    def as_dict(self):
        return asdict(self)

    def detect(self, robot_xy, people, clutter, rng):
        """One scan: world-frame detections for people [n, 3] (x, y, radius) and clutter [m, 2]."""
        resolution = 2 * math.pi / self.beams
        sources = [np.asarray(people, dtype=float).reshape(-1, 3)[:, :2],
                   np.asarray(clutter, dtype=float).reshape(-1, 2)]
        points = np.concatenate(sources) if any(len(s) for s in sources) else np.empty((0, 2))
        if not len(points):
            return self._false(robot_xy, rng)
        offset = points - robot_xy
        distance = np.linalg.norm(offset, axis=1)
        bearing = np.arctan2(offset[:, 1], offset[:, 0])
        half = np.arcsin(np.clip(self.leg_half_width / np.maximum(distance, 1e-6), 0., 1.))
        in_range = (distance >= self.range_min) & (distance <= self.range_max)
        order = np.argsort(distance)
        visible = np.zeros(len(points))
        covered = []          # angular intervals of nearer targets
        for i in order:
            if not in_range[i]:
                continue
            lo, hi = bearing[i] - half[i], bearing[i] + half[i]
            width = hi - lo
            blocked = 0.
            for a, b in covered:
                # overlap on the circle, allowing for wrap-around
                for shift in (-2 * math.pi, 0., 2 * math.pi):
                    blocked += max(0., min(hi, b + shift) - max(lo, a + shift))
            visible[i] = max(0., width - blocked) / width
            covered.append((lo, hi))
        beams_on = visible * 2 * half / resolution
        p = np.clip((beams_on - self.min_beams) / max(self.full_beams - self.min_beams, 1e-9), 0., 1.)
        seen = in_range & (rng.random(len(points)) < p)
        detections = points[seen]
        if len(detections):
            sigma = self.noise_base + self.noise_per_m * distance[seen]
            detections = detections + rng.normal(size=detections.shape) * sigma[:, None]
            detections = self._merge(detections)
        return np.concatenate((detections, self._false(robot_xy, rng)))

    def _merge(self, points):
        merged = [p for p in points]
        changed = True
        while changed and len(merged) > 1:
            changed = False
            for i in range(len(merged)):
                for j in range(i + 1, len(merged)):
                    if np.linalg.norm(merged[i] - merged[j]) < self.merge_distance:
                        merged[i] = (merged[i] + merged[j]) / 2
                        del merged[j]
                        changed = True
                        break
                if changed:
                    break
        return np.array(merged).reshape(-1, 2)

    def _false(self, robot_xy, rng):
        count = rng.poisson(self.false_rate)
        if not count:
            return np.empty((0, 2))
        radius = self.range_max * np.sqrt(rng.random(count))
        angle = rng.uniform(0, 2 * math.pi, count)
        return robot_xy + np.stack((radius * np.cos(angle), radius * np.sin(angle)), axis=1)


class ConfirmedTracker:
    """Kalman tracker plus confirmation and freshness rules; shared by the simulator and the robot runtime."""

    def __init__(self, model):
        m = self.model = model
        self.tracker = Tracker(m.tracks, gate=m.gate, expiry=m.expiry,
                               measurement_std=m.measurement_std, process_std=m.process_std)
        self.hits = np.zeros(m.tracks, int)

    def update(self, detections, stamp):
        """Associate one scan's world-frame detections; returns the slots re-assigned to new people."""
        reused = self.tracker.update(detections, stamp)
        self.hits[reused] = 0
        self.hits[self.tracker.seen] += 1
        return reused

    def tracks(self, now):
        """Confirmed, recently updated tracks: slot ids, positions and velocities extrapolated to now."""
        t = self.tracker
        age = now - t.last
        alive = (self.hits >= self.model.confirm_hits) & (age <= self.model.max_age)
        ids = np.flatnonzero(alive)
        position = t.state[ids, :2] + t.state[ids, 2:] * age[ids, None]
        return ids, position, t.state[ids, 2:].copy()


class LanePerception:
    """Detector and tracker state for one simulator lane, reset with each episode."""

    def __init__(self, model, on_scan=None):
        self.model = model
        self.tracker = None
        self.on_scan = on_scan        # optional callback(stamp, detections), e.g. a robot runtime under test

    def reset(self, env):
        m = self.model
        self.rng = np.random.default_rng([int(env.rand_seed), 7919])
        self.tracker = ConfirmedTracker(m)
        self.clutter = self.rng.uniform(-m.clutter_box, m.clutter_box, (self.rng.poisson(m.clutter_mean), 2))
        self.last = None              # (time, robot_xy, people) at the previous control tick
        self.next_scan = None

    def state(self, env):
        people = np.array([(h.px, h.py, h.radius) for h in env.humans], dtype=float).reshape(-1, 3)
        return float(env.global_time), np.array([env.robot.px, env.robot.py], dtype=float), people

    def advance(self, env):
        """Run every scan due since the previous control tick, interpolating motion linearly."""
        now, robot, people = self.state(env)
        if self.last is None:
            self.last, self.next_scan = (now, robot, people), now
        t0, robot0, people0 = self.last
        period = 1. / self.model.scan_hz
        self.reused = np.zeros(self.model.tracks, bool)
        while self.next_scan <= now + 1e-9:
            w = 0. if now <= t0 else (self.next_scan - t0) / (now - t0)
            detections = self.model.detect(robot0 + w * (robot - robot0), people0 + w * (people - people0),
                                           self.clutter, self.rng)
            self.reused |= self.tracker.update(detections, self.next_scan)
            if self.on_scan is not None:
                self.on_scan(self.next_scan, detections)
            self.next_scan += period
        self.last = (now, robot, people)
        return now

    def tracks(self, now):
        return self.tracker.tracks(now)


class SimulatedPerception:
    """Rebuilds the policy observation from simulated detections and tracks for every lane."""

    def __init__(self, model, num_envs, slots, predict_steps, prediction_dt):
        self.model = model
        self.lanes = [LanePerception(model) for _ in range(num_envs)]
        self.slots, self.predict_steps, self.prediction_dt = slots, predict_steps, prediction_dt
        self.identities = [None] * num_envs
        self.reused = [None] * num_envs        # tracker slots re-assigned to a new person this tick

    def reset_lane(self, i):
        self.lanes[i].tracker = None

    def observe(self, observation, envs):
        edges = observation['spatial_edges'].clone()
        counts = observation['detected_human_num'].clone()
        times = self.prediction_dt * np.arange(self.predict_steps + 1)
        for i, (lane, env) in enumerate(zip(self.lanes, envs)):
            if lane.tracker is None:
                lane.reset(env)
            now = lane.advance(env)
            ids, position, velocity = lane.tracks(now)
            robot = np.array([env.robot.px, env.robot.py])
            offset = position - robot
            distance = np.linalg.norm(offset, axis=1)
            order = np.argsort(distance, kind='stable')[:self.slots]
            order = order[distance[order] <= self.model.visible_range]
            rows = np.full((self.slots, 2 * (self.predict_steps + 1)), 15., dtype=np.float32)
            paths = offset[order, None] + times[None, :, None] * velocity[order, None]
            rows[:len(order)] = paths.reshape(len(order), rows.shape[1])
            edges[i] = edges.new_tensor(rows)
            counts[i] = max(1, len(order))
            identity = np.full(self.slots, -1)
            identity[:len(order)] = ids[order]
            self.identities[i] = identity
            self.reused[i] = lane.reused
        return {**observation, 'spatial_edges': edges, 'detected_human_num': counts}
