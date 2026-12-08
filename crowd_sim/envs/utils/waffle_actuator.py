"""TurtleBot3 Waffle Pi differential-drive model for the native-unicycle crowd_sim path.

Replaces the TurtleBot2 wheel model in ``CrowdSim.smooth_action`` (0.035 m wheels, 0.23 m track,
17.5 rad/s clip, ~1.8 rad/s per-wheel deadband and a test-only low-pass filter), which is the wrong
robot and makes in-place turning impossible.

Model (SI units, all parameters in :class:`WaffleDriveParams`):
  1. policy command (v_cmd, w_cmd) is clipped to the policy limits;
  2. converted to wheel rim speeds l/r = v -/+ w*track/2 and clipped per wheel to +-wheel_max,
     as the OpenCR firmware does (``constrain`` on each wheel, 0.2667 m/s ~ 337 Dynamixel units);
  3. delayed by ``delay_s`` (transport + controller latency) at substep resolution;
  4. passed through a first-order lag with time constant ``tau_s`` and an optional rim acceleration limit;
  5. the pose is integrated exactly (constant-curvature arc) for every substep of length dt/substeps.

The defaults (0.1 s delay, 0.15 s lag) reproduce the on-robot 0.6 s pulse tests, which moved only
55-63% of the ideal distance during the pulse (model: 59%) (see tests/test_unicycle_dynamics.py).
"""
from dataclasses import dataclass, field
import math


@dataclass
class WaffleDriveParams:
    track: float = 0.287           # wheel separation [m]
    wheel_max: float = 0.2667      # firmware per-wheel rim speed limit [m/s]
    v_max: float = 0.22            # policy linear speed limit [m/s] (hardware nominal 0.26)
    v_min: float = 0.0             # policy reverse limit [m/s] (0 = forward only)
    w_max: float = 1.82            # policy angular speed limit [rad/s] (hardware nominal 1.82)
    delay_s: float = 0.10          # command latency [s]
    tau_s: float = 0.15            # first-order velocity lag [s]
    accel_max: float = 0.0         # optional rim acceleration limit [m/s^2]; 0 disables
    substeps: int = 5              # integration substeps per control step

    def validate(self, dt):
        vals = [self.track, self.wheel_max, self.v_max, self.w_max, self.tau_s]
        if any((not math.isfinite(x)) or x <= 0 for x in vals):
            raise ValueError('Waffle drive parameters must be finite and positive')
        if self.v_min > 0 or self.v_min < -self.v_max or self.delay_s < 0 or self.accel_max < 0:
            raise ValueError('Invalid v_min, delay or acceleration limit')
        if self.substeps < 1 or dt <= 0:
            raise ValueError('Need at least one substep and a positive control period')
        h = dt / self.substeps
        steps = self.delay_s / h
        if abs(steps - round(steps)) > 1e-6:
            raise ValueError('delay_s must be an integer multiple of dt/substeps')


def arc_step(x, y, theta, v, w, h):
    """Exact unicycle integration for constant (v, w) over h seconds (handles w -> 0)."""
    half = 0.5 * w * h
    sinc = math.sin(half) / half if abs(half) > 1e-9 else 1.0
    d = v * h * sinc
    return x + d * math.cos(theta + half), y + d * math.sin(theta + half), theta + 2.0 * half


class WaffleActuator:
    """Stateful wheel dynamics; one instance per environment, reset at every episode start."""

    def __init__(self, params: WaffleDriveParams, dt: float):
        params.validate(dt)
        self.p = params
        self.dt = dt
        self.h = dt / params.substeps
        self.delay_steps = int(round(params.delay_s / self.h))
        self.alpha = -math.expm1(-self.h / params.tau_s)
        self.reset()

    def reset(self):
        self.wheels = [0.0, 0.0]
        self.queue = [(0.0, 0.0)] * self.delay_steps

    def clip_command(self, v_cmd, w_cmd):
        p = self.p
        v = min(max(float(v_cmd), p.v_min), p.v_max)
        w = min(max(float(w_cmd), -p.w_max), p.w_max)
        return v, w

    def wheel_targets(self, v, w):
        half = 0.5 * self.p.track * w
        lim = self.p.wheel_max
        l = min(max(v - half, -lim), lim)
        r = min(max(v + half, -lim), lim)
        return l, r

    @property
    def twist(self):
        l, r = self.wheels
        return 0.5 * (l + r), (r - l) / self.p.track

    def step(self, x, y, theta, v_cmd, w_cmd):
        """Advance one control period. Returns (x, y, theta, v_end, w_end, mean_v, dtheta)."""
        target = self.wheel_targets(*self.clip_command(v_cmd, w_cmd))
        theta0 = theta
        dist = 0.0
        bound = self.p.accel_max * self.h if self.p.accel_max > 0 else math.inf
        for _ in range(self.p.substeps):
            if self.delay_steps:
                self.queue.append(target)
                applied = self.queue.pop(0)
            else:
                applied = target
            new = []
            for cur, tgt in zip(self.wheels, applied):
                dw = self.alpha * (tgt - cur)
                new.append(cur + max(-bound, min(bound, dw)))
            # integrate with the average of start/end wheel speeds in the substep (second order)
            v0, w0 = self.twist
            self.wheels = new
            v1, w1 = self.twist
            v, w = 0.5 * (v0 + v1), 0.5 * (w0 + w1)
            x, y, theta = arc_step(x, y, theta, v, w, self.h)
            dist += v * self.h
        v_end, w_end = self.twist
        return x, y, theta, v_end, w_end, dist / self.dt, theta - theta0

    def rollout(self, theta, commands):
        """Predict relative poses at each substep for [candidate, tick, (v, w)] commands."""
        import numpy as np

        p = self.p
        speed = np.clip(commands[..., 0], p.v_min, p.v_max)
        half_track = np.clip(commands[..., 1], -p.w_max, p.w_max) * p.track / 2
        targets = np.clip(np.stack((speed - half_track, speed + half_track), axis=-1),
                          -p.wheel_max, p.wheel_max).repeat(p.substeps, axis=1)
        n, ticks, _ = targets.shape
        if self.delay_steps:
            history = np.broadcast_to(self.queue, (n, self.delay_steps, 2))
            targets = np.concatenate((history, targets), axis=1)[:, :ticks]
        wheel = np.empty((n, ticks + 1, 2), dtype=float)
        wheel[:, 0] = self.wheels
        bound = p.accel_max * self.h
        for step in range(ticks):
            change = self.alpha * (targets[:, step] - wheel[:, step])
            if bound:
                change = np.clip(change, -bound, bound)
            wheel[:, step + 1] = wheel[:, step] + change
        mid = (wheel[:, 1:] + wheel[:, :-1]) / 2
        angles = (mid[..., 1] - mid[..., 0]) * (self.h / p.track)
        heading = theta + np.cumsum(angles, axis=1)
        center = heading - angles / 2
        length = mid.mean(axis=-1) * self.h * np.sinc(angles / (2 * np.pi))
        return np.stack((np.cumsum(length * np.cos(center), axis=1),
                         np.cumsum(length * np.sin(center), axis=1), heading), axis=-1)


@dataclass
class UnicycleCommand:
    """Maps a normalised policy action in [-1, 1]^2 to a (v_cmd, w_cmd) command.

    mode='delta_v'  : a0 -> change of commanded speed (dv = a0*dv_max), a1 -> heading change this step
                      (dtheta = a1*w_max*dt, i.e. w_cmd = a1*w_max). This is the original crowd_sim
                      (delta v, delta theta) semantics with physically scaled limits.
    mode='absolute' : a0 -> commanded speed in [v_min, v_max], a1 -> commanded yaw rate in [-w_max, w_max].
    """
    mode: str = 'delta_v'
    v_min: float = 0.0
    v_max: float = 0.22
    w_max: float = 1.82
    dv_max: float = 0.11            # per control step (0.44 m/s^2 at dt=0.25)
    dt: float = 0.25
    v_cmd: float = field(default=0.0)
    w_cmd: float = field(default=0.0)

    def reset(self):
        self.v_cmd = 0.0
        self.w_cmd = 0.0

    def __call__(self, action):
        a0 = min(max(float(action[0]), -1.0), 1.0)
        a1 = min(max(float(action[1]), -1.0), 1.0)
        if not (math.isfinite(a0) and math.isfinite(a1)):
            raise ValueError('Non-finite policy action')
        if self.mode == 'legacy_raw':
            # ablation: the legacy SRNN.clip_action interface (physical units, clip dv to [-0.1, 0.087] and
            # dtheta to +-0.06 rad per step) applied to raw Gaussian samples (initial std 1)
            r0 = min(max(float(action[0]), -0.1), 0.087)
            r1 = min(max(float(action[1]), -0.06), 0.06)
            self.v_cmd = min(max(self.v_cmd + r0, self.v_min), self.v_max)
            self.w_cmd = r1 / self.dt
            return self.v_cmd, self.w_cmd
        if self.mode == 'delta_v':
            self.v_cmd = min(max(self.v_cmd + a0 * self.dv_max, self.v_min), self.v_max)
        elif self.mode == 'absolute':
            self.v_cmd = self.v_min + 0.5 * (a0 + 1.0) * (self.v_max - self.v_min)
        else:
            raise ValueError('Unknown unicycle action mode %r' % self.mode)
        self.w_cmd = a1 * self.w_max
        return self.v_cmd, self.w_cmd

    def to_action(self, v_des, w_des):
        """Inverse map used by classical baselines: normalised action that requests (v_des, w_des)."""
        if self.mode == 'legacy_raw':
            return [min(max(v_des - self.v_cmd, -0.1), 0.087), min(max(w_des * self.dt, -0.06), 0.06)]
        if self.mode == 'delta_v':
            a0 = (v_des - self.v_cmd) / self.dv_max
        else:
            a0 = 2.0 * (v_des - self.v_min) / max(self.v_max - self.v_min, 1e-9) - 1.0
        a1 = w_des / self.w_max
        return [min(max(a0, -1.0), 1.0), min(max(a1, -1.0), 1.0)]
