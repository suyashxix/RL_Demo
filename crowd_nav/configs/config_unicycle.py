"""Corrected native-unicycle (TurtleBot3 Waffle Pi) configuration and curriculum for crowd_sim.

The holonomic configuration in config.py is unchanged; this module derives from it.

    cfg = UnicycleConfig(args, stage='A', overrides={'unicycle.w_max': 0.24})

Every field that differs from the holonomic/legacy-unicycle defaults is set in ``apply_defaults`` with
its justification. Stages (one factor - pedestrian count/motion - changes between stages):
    A  no pedestrians (one pedestrian parked far outside sensor range; observation format unchanged)
    B  one moving pedestrian
    C  three moving pedestrians
    D  five moving pedestrians
    E  five pedestrians, sampling either all moving or two standing per episode
Held-out evaluation uses the 'test' phase seeds (1000 + k), disjoint from training seeds (>= 2000).
"""
import copy
import json
import math

from crowd_nav.configs.config import BaseConfig, Config

STAGES = {
    'A': {'sim.human_num': 1, 'unicycle.parked_humans': True},
    'B': {'sim.human_num': 1},
    'C': {'sim.human_num': 3},
    'D': {'sim.human_num': 5},
    'E': {'sim.human_num': 5, 'robot.visible': True, 'unicycle.unaware_frac': 0.5,
          'unicycle.static_human_frac': 0.4, 'unicycle.moving_only_prob': 0.5},
}

STAGE_D_MIXED = {'robot.visible': True, 'unicycle.unaware_frac': 0.5,
                 'unicycle.static_human_frac': 0.0, 'unicycle.moving_only_prob': 0.0}

# Unseen evaluation scenarios (never used for training); applied on top of a stage.
SCENARIOS = {
    'nominal': {},
    'fast_humans': {'humans.v_pref_range': (0.6, 1.0)},
    'dense7': {'sim.human_num': 7},
    'static_obstacles': {'unicycle.static_human_frac': 0.4},
    'long_goals': {'unicycle.goal_dist': (6.0, 8.0), 'unicycle.goal_box': 4.0, 'unicycle.start_radius': 4.0,
                   'sim.circle_radius': 5.0},
    'reactive_humans': {'robot.visible': True, 'unicycle.unaware_frac': 0.0},
    'oblivious_humans': {'robot.visible': False},
    'mixed_awareness': {'robot.visible': True, 'unicycle.unaware_frac': 0.5},
    'slow_actuator': {'unicycle.delay_s': 0.15, 'unicycle.tau_s': 0.3},
}


class UnicycleConfig(Config):
    def __init__(self, args=None, stage='A', overrides=None):
        super().__init__(args)
        self.unicycle = BaseConfig()
        self.apply_defaults()
        self.stage = stage
        self.apply(STAGES[stage])
        if overrides:
            self.apply(overrides)
        self.validate()

    def apply_defaults(self):
        self.action_space.kinematics = 'unicycle'
        uc = self.unicycle
        uc.model = 'waffle'               # enables the corrected unicycle step in crowd_sim
        uc.drive = 'waffle'               # Waffle Pi wheels; 'tb2_legacy' = TurtleBot2 smooth_action (ablation)
        uc.reward_after_move = True       # False = legacy one-step-late reward/termination (ablation)
        uc.reset_command = True           # False = legacy velocity command carried across resets (ablation)
        uc.allow_infeasible = False       # True only for the legacy-arena ablation
        uc.action_mode = 'delta_v'        # (delta v, delta theta) as in the original code, rescaled
        uc.v_max = 0.22                   # [m/s] policy limit; hardware nominal 0.26
        uc.v_min = 0.0                    # forward-only (in-place rotation allowed)
        uc.w_max = 1.82                   # [rad/s] TurtleBot3 Waffle Pi nominal maximum
        uc.dv_max = 0.11                  # [m/s per 0.25 s step] = 0.44 m/s^2
        uc.track = 0.287                  # [m] Waffle Pi wheel separation
        uc.wheel_max = 0.2667             # [m/s] OpenCR per-wheel limit (337 Dynamixel units)
        uc.delay_s = 0.10                 # [s] measured ~0.1 s command latency
        uc.tau_s = 0.15                   # [s] lag; with 0.1 s delay reproduces 55-63 % pulse distance (59 %)
        uc.accel_max = 0.0                # no extra rim acceleration cap (lag already limits it)
        uc.substeps = 5                   # 0.05 s integration substeps
        uc.obs_extras = True              # append [v_cmd, w_cmd, w_actual] to robot_node
        uc.goal_radius = 0.3              # [m] (legacy unicycle 0.6 m)
        uc.progress_factor = 3.0          # same potential coefficient as legacy unicycle
        uc.spin_penalty = 1.0             # r_spin = -c * dtheta^2 ; legacy 4.5 calibrated for 0.06 rad steps
        uc.future_clearance_weight = 0.0  # optional penalty per second for low clearance along the current arc
        uc.back_penalty = 2.0             # unused while v_min = 0
        uc.start_radius = 3.0             # [m] robot starts on this circle
        uc.goal_box = 3.0                 # [m] goal uniform in [-goal_box, goal_box]^2
        uc.goal_dist = (2.0, 6.0)         # [m] start-goal distance range (<= 27 s at 0.22 m/s)
        uc.human_spawn_clearance = 1.0    # [m] min free gap between a new pedestrian and robot start/goal
        uc.spawn_noise = 1.0              # [m] symmetric spawn noise (legacy: one-sided +[0, 2] m)
        uc.static_human_frac = 0.0
        uc.moving_only_prob = 0.0
        uc.empty_episode_prob = 0.0
        uc.oblivious_episode_prob = 0.0  # conditional on a nonempty episode with no standing pedestrians
        uc.unaware_frac = 0.0             # with robot.visible: fraction of pedestrians that ignore the robot
        uc.parked_humans = False

        self.robot.v_pref = uc.v_max
        self.robot.radius = 0.25          # Waffle Pi footprint 0.281 x 0.306 m (+ margin)
        self.robot.sensor_range = 4.0     # [m] pedestrian detection range used for visibility
        self.robot.FOV = 2.               # 360 deg LiDAR
        self.robot.visible = False        # as upstream: pedestrians do not yield (conservative)
        self.robot.policy = 'selfAttn_merge_srnn'

        self.humans.v_pref = 0.55
        self.humans.v_pref_range = (0.3, 0.8)   # walk-by capture: 0.44-0.96 m/s, median 0.54 m/s
        self.humans.radius = 0.3
        self.humans.radius_range = (0.25, 0.35)
        self.env.randomize_attributes = True

        self.sim.circle_radius = 4.0      # pedestrian crossing circle (legacy 8.49 m)
        self.sim.arena_size = 4.0
        self.sim.human_num_range = 0
        self.sim.predict_method = 'const_vel'
        self.env.use_wrapper = False
        self.env.time_limit = 50
        self.env.time_step = 0.25

    def use_gst(self):
        self.sim.predict_method = 'inferred'
        self.env.use_wrapper = True

    def apply(self, overrides):
        for key, value in overrides.items():
            section, name = key.split('.', 1)
            obj = getattr(self, section)
            if not hasattr(obj, name):
                raise KeyError('Unknown config field %s' % key)
            if isinstance(getattr(obj, name), tuple) and isinstance(value, list):
                value = tuple(value)
            setattr(obj, name, value)
        if 'unicycle.v_max' in overrides:
            self.robot.v_pref = self.unicycle.v_max
        if 'sim.predict_method' in overrides:
            self.env.use_wrapper = self.sim.predict_method == 'inferred'

    def validate(self):
        uc = self.unicycle
        if not 0 <= uc.static_human_frac <= 1 or not 0 <= uc.moving_only_prob <= 1:
            raise ValueError('Static pedestrian fraction and moving-only probability must be in [0, 1]')
        if not 0 <= uc.empty_episode_prob <= 1:
            raise ValueError('Empty episode probability must be in [0, 1]')
        if not 0 <= uc.oblivious_episode_prob <= 1:
            raise ValueError('Non-yielding episode probability must be in [0, 1]')
        if not math.isfinite(uc.future_clearance_weight) or uc.future_clearance_weight < 0:
            raise ValueError('Future clearance weight must be finite and nonnegative')
        if uc.future_clearance_weight and self.sim.predict_method != 'const_vel':
            raise ValueError('Future clearance shaping requires constant-velocity predictions')
        if uc.action_mode not in ('delta_v', 'absolute', 'legacy_raw'):
            raise ValueError('Unknown action mode')
        usable = self.env.time_limit - 1.0
        worst = uc.goal_dist[1] / uc.v_max + math.pi / uc.w_max + uc.delay_s + 3 * uc.tau_s
        if worst > usable and not uc.allow_infeasible:
            raise ValueError('Infeasible episode: %.1f s needed, %.1f s available' % (worst, usable))
        if uc.goal_dist[0] <= uc.goal_radius:
            raise ValueError('Goal sampled inside the goal radius')
        if (self.sim.predict_method == 'inferred') != self.env.use_wrapper:
            raise ValueError('GST prediction requires the pretext wrapper and vice versa')

    def to_dict(self):
        out = {}
        for name in ('env', 'reward', 'sim', 'humans', 'robot', 'action_space', 'unicycle', 'orca', 'pred'):
            out[name] = {k: v for k, v in vars(getattr(self, name)).items()}
        out['stage'] = self.stage
        return json.loads(json.dumps(out, default=str))
