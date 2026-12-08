"""Shared helpers for the unicycle debugging scripts (no baselines/tensorflow dependency)."""
import os
import sys
import warnings

warnings.filterwarnings('ignore')
ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..', '..'))
if ROOT not in sys.path:
    sys.path.insert(0, ROOT)
os.chdir(ROOT)

import numpy as np  # noqa: E402


def legacy_config(v_pref=1.0, human_num=1, env_name='CrowdSimPred-v0', extra_args=()):
    """Configuration exactly as the committed code builds it for kinematics='unicycle'."""
    from arguments import get_args
    from crowd_nav.configs.config import Config
    args = get_args(['--env-name', env_name, '--no-cuda', *extra_args])
    cfg = Config(args)
    cfg.sim.predict_method = 'const_vel'
    cfg.env.use_wrapper = False
    cfg.action_space.kinematics = 'unicycle'
    cfg.robot.v_pref = v_pref
    cfg.sim.human_num = human_num
    return cfg


def make_env(cfg, seed=0, phase='train', nenv=1, env_cls=None):
    if env_cls is None:
        from crowd_sim.envs import CrowdSimPred as env_cls
    env = env_cls()
    env.configure(cfg)
    env.thisSeed = seed
    env.nenv = nenv
    env.phase = phase
    return env


def park_humans(env, where=60.0):
    """Move all pedestrians far away so that pure robot dynamics can be probed."""
    for i, h in enumerate(env.humans):
        h.set(where + 3 * i, where, where + 3 * i, where, 0, 0, 0)
