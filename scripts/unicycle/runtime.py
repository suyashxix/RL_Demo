"""Robot-side control loop for the native-unicycle PPO policy, independent of ROS.

One object owns everything the robot needs between perception and the velocity command:

* ``scan(stamp, detections)`` once per LiDAR scan, with person detections already in the odometry frame;
* ``control(stamp, pose, twist, goal)`` once per 0.25 s control tick, returning (v, w) in m/s and rad/s.

Tracking (``ConfirmedTracker``), the observation (``WafflePolicyIO``), the PPO checkpoint and the
optional shield or adaptive planner are the same objects used by ``evaluate.py --perception``, so
simulation results describe this code. ``reset()`` clears tracks, recurrent state and command history
and must be called whenever a new goal starts or control is interrupted.
"""
import importlib.util
import json
import os
import sys
import types

import numpy as np
import torch

from common import ROOT  # noqa: F401


def _robot_imports():
    """On a robot without the simulator's dependencies (rvo2, gym, pandas), import only the drive model.

    The runtime needs crowd_sim/envs/utils/waffle_actuator.py but never steps the simulator. Importing it
    normally runs crowd_sim/__init__.py and crowd_sim/envs/__init__.py, which load every simulator class.
    Where rvo2 is installed (development and evaluation machines) nothing changes.
    """
    if 'crowd_sim' in sys.modules or importlib.util.find_spec('rvo2') is not None:
        return
    for name in ('crowd_sim', 'crowd_sim.envs', 'crowd_sim.envs.utils'):
        package = types.ModuleType(name)
        package.__path__ = [os.path.join(ROOT, *name.split('.'))]
        sys.modules[name] = package


_robot_imports()
import runcfg  # noqa: E402
from scripts.unicycle.deployment import WafflePolicyIO  # package import: deployment uses relative imports
from perception import ConfirmedTracker, LidarPersonModel


class Box:
    """Shape-only stand-in for gym.spaces.Box; the policy reads only the class name and the shape."""

    def __init__(self, low, high, shape, dtype):
        self.low, self.high, self.shape, self.dtype = low, high, tuple(shape), dtype


def observation_spaces(slots=5, steps=5, node=10):
    try:
        from waffle_pi.spaces import spaces
        space = spaces.Box
    except ImportError:          # robot without gym or gymnasium
        space = Box

    def box(shape):
        return space(-np.inf, np.inf, shape=shape, dtype=np.float32)
    return ({'robot_node': box((1, node)), 'temporal_edges': box((1, 2)),
             'spatial_edges': box((slots, 2 * (steps + 1))), 'detected_human_num': box((1,))},
            space(-np.inf, np.inf, shape=(2,), dtype=np.float32))


class UnicycleRuntime:
    def __init__(self, run_dir, ckpt='best_val.pt', controller='shield', horizon=2.5, uncertainty=0.035,
                 tracking=None, device='cpu', max_v=None, max_w=None):
        # Optional output caps (for example the safety gate's commissioning limits). The policy's own
        # command integrator is not told about them, exactly as on the robot.
        self.max_v, self.max_w = max_v, max_w
        from rl.networks.model import Policy
        with open(os.path.join(run_dir, 'run.json')) as handle:
            meta = json.load(handle)
        if meta['cli']['variant'] != 'corrected' or meta['cli']['pred'] != 'const_vel':
            raise ValueError('The runtime supports native-unicycle checkpoints with constant-velocity inputs')
        cfg, args, _ = runcfg.build('corrected', meta['cli']['stage'], dict(meta.get('overrides', {})),
                                    'const_vel', dict(num_processes=1), meta['robot_frame_obs'], cuda=False)
        self.device = torch.device(device)
        obs_spaces, action_space = observation_spaces(cfg.sim.human_num, cfg.sim.predict_steps)
        self.model = Policy(obs_spaces, action_space, base_kwargs=args, base=cfg.robot.policy).to(self.device)
        state = torch.load(os.path.join(run_dir, 'checkpoints', ckpt), map_location=self.device, weights_only=True)
        self.model.load_state_dict(state, strict=True)
        self.model.eval()
        self.model.base.nenv = 1
        self.slots = cfg.sim.human_num
        self.rnn_sizes = (args.human_node_rnn_size, args.human_human_edge_rnn_size)
        self.io = WafflePolicyIO()
        # Command and drive models from the checkpoint's own configuration, built as the simulator builds them.
        from crowd_sim.envs.utils.waffle_actuator import UnicycleCommand, WaffleActuator, WaffleDriveParams
        uc = cfg.unicycle
        self.io.command = UnicycleCommand(mode=uc.action_mode, v_min=uc.v_min, v_max=uc.v_max, w_max=uc.w_max,
                                          dv_max=uc.dv_max, dt=cfg.env.time_step)
        self.io.actuator = WaffleActuator(WaffleDriveParams(
            track=uc.track, wheel_max=uc.wheel_max, v_max=uc.v_max, v_min=uc.v_min, w_max=uc.w_max,
            delay_s=uc.delay_s, tau_s=uc.tau_s, accel_max=uc.accel_max, substeps=uc.substeps), cfg.env.time_step)
        from scripts.unicycle.controllers import DWAShield
        self.io.shield = DWAShield(cfg.humans.radius_range[1], cfg.env.time_step)
        if controller == 'adaptive':
            from predictive import AdaptivePredictiveShield
            self.io.shield = AdaptivePredictiveShield(cfg.humans.radius_range[1], cfg.env.time_step,
                                                      horizon=horizon, uncertainty=uncertainty,
                                                      velocity_obstacle=False, sequences=True)
        elif controller not in ('shield', 'ppo'):
            raise ValueError('controller must be shield, adaptive or ppo')
        self.controller = controller
        self.tracking = tracking or LidarPersonModel()
        self.reset()

    def reset(self):
        self.io.reset()
        self.tracker = ConfirmedTracker(self.tracking)
        self.hidden = {'human_node_rnn': torch.zeros(1, 1, self.rnn_sizes[0], device=self.device),
                       'human_human_edge_rnn': torch.zeros(1, self.slots + 1, self.rnn_sizes[1], device=self.device)}
        self.masks = torch.zeros(1, 1, device=self.device)

    def scan(self, stamp, detections):
        self.tracker.update(np.asarray(detections, dtype=float).reshape(-1, 2), stamp)

    def tracks(self, stamp):
        _, position, velocity = self.tracker.tracks(stamp)
        return np.concatenate((position, velocity), axis=1)

    @torch.no_grad()
    def control(self, stamp, pose, twist, goal):
        """One control tick. pose (x, y, yaw), twist (forward m/s, yaw rate rad/s) and goal in the odom frame."""
        tracks = self.tracks(stamp)
        obs = self.io.observe(pose, goal, twist, tracks)
        inputs = {k: torch.as_tensor(v, device=self.device)[None] for k, v in obs.items()}
        _, action, _, self.hidden = self.model.act(inputs, self.hidden, self.masks, deterministic=True)
        self.masks.fill_(1.)
        proposed = action[0].cpu().numpy().astype(np.float32)
        selected, intervened = proposed, False
        if self.controller != 'ppo':
            selected, intervened = self.io.shield.select(proposed, obs['robot_node'], obs['spatial_edges'],
                                                         self.io.command, self.io.actuator)
        selected = np.asarray(selected, dtype=np.float32)
        v, w = self.io.command(selected)
        # Keep only the local command history; the next observe() supplies measured wheel speeds.
        self.io.actuator.step(0., 0., 0., v, w)
        command = (float(v), float(w))
        if self.max_v is not None:
            v = min(v, self.max_v)
        if self.max_w is not None:
            w = max(-self.max_w, min(w, self.max_w))
        return float(v), float(w), dict(action=selected, proposed=proposed, intervened=bool(intervened),
                                        tracks=len(tracks), command=command)
