"""Offline observation and command adapter for a future ROS 2 integration."""

import math

import numpy as np

from crowd_sim.envs.utils.waffle_actuator import UnicycleCommand, WaffleActuator, WaffleDriveParams
from .controllers import DWAShield


class WafflePolicyIO:
    """Consume synchronized odometry and tracks already transformed into the odom frame.

    Track rows are (x, y, vx, vy). Odom twist is body-frame forward speed and yaw rate.
    Call observe, infer one PPO action, then select_command once per 0.25 s tick.
    Own one adapter per policy stream and reset it together with the recurrent state.
    """

    def __init__(self):
        self.command = UnicycleCommand()
        self.actuator = WaffleActuator(WaffleDriveParams(), self.command.dt)
        self.shield = DWAShield(0.35, self.command.dt)

    def reset(self):
        self.command.reset()
        self.actuator.reset()

    def observe(self, pose, goal, twist, tracks):
        x, y, yaw = pose
        v, w = twist
        tracks = np.asarray(tracks, dtype=np.float64).reshape(-1, 4)
        if not all(np.all(np.isfinite(data)) for data in (pose, goal, twist, tracks)):
            raise ValueError('Non-finite robot state or pedestrian track')
        offsets = tracks[:, :2] - [x, y]
        distances = np.linalg.norm(offsets, axis=1)
        nearest = np.argsort(distances, kind='stable')[:5]
        visible = nearest[distances[nearest] <= 4.0 + 0.25 + 0.30]
        times = np.arange(6) * self.command.dt
        paths = offsets[visible, None] + times[None, :, None] * tracks[visible, None, 2:]
        edges = np.full((5, 12), 15., dtype=np.float32)
        edges[:len(visible)] = paths.reshape(len(visible), 12)
        self.actuator.wheels = [v - w * self.actuator.p.track / 2, v + w * self.actuator.p.track / 2]
        return {
            'robot_node': np.asarray([[x, y, 0.25, *goal, self.command.v_max, yaw,
                                       self.command.v_cmd, self.command.w_cmd, w]], dtype=np.float32),
            'temporal_edges': np.asarray([[v * math.cos(yaw), v * math.sin(yaw)]], dtype=np.float32),
            'spatial_edges': edges,
            'detected_human_num': np.asarray([max(1, len(visible))], dtype=np.float32),
        }

    def select_command(self, action, observation, use_shield=True):
        if np.shape(action) != (2,) or not np.all(np.isfinite(action)):
            raise ValueError('Expected two finite policy controls')
        intervened = False
        if use_shield:
            action, intervened = self.shield.select(
                action, observation['robot_node'], observation['spatial_edges'], self.command, self.actuator)
        command = self.command(action)
        # Keep only the local command history for the next tick. observe supplies measured wheel speeds.
        self.actuator.step(0., 0., 0., *command)
        return command, intervened
