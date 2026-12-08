"""Build (config, algo args, env name) for a run; used identically by train.py and evaluate.py.

variant='corrected' : crowd_nav/configs/config_unicycle.UnicycleConfig (Waffle Pi model, curriculum stage)
variant='legacy'    : the committed code path (config.py + kinematics='unicycle'), i.e. TurtleBot2
                      smooth_action, clip(dv) in [-0.1, 0.087], clip(dtheta) in [-0.06, 0.06], world-frame
                      observations, upstream 6 m arena / 8.49 m crossing circle, 1..human_num humans.
"""
import json

from common import ROOT  # noqa: F401
from arguments import get_args

ALGO_DEFAULTS = dict(num_processes=16, num_steps=30, num_mini_batch=2, ppo_epoch=5, clip_param=0.2,
                     value_loss_coef=0.5, entropy_coef=0.0, lr=4e-5, eps=1e-5, max_grad_norm=0.5,
                     gamma=0.99, gae_lambda=0.95)  # = arguments.py defaults used by train.py


def parse_sets(items):
    out = {}
    for item in items or []:
        key, val = item.split('=', 1)
        try:
            val = json.loads(val)
        except json.JSONDecodeError:
            pass
        out[key] = val
    return out


def build(variant, stage, overrides=None, pred='const_vel', algo=None, robot_frame=None, cuda=True):
    algo = dict(ALGO_DEFAULTS, **(algo or {}))
    env_name = 'CrowdSimPredRealGST-v0' if pred == 'gst' else 'CrowdSimPred-v0'
    argv = ['--env-name', env_name]
    if not cuda:
        argv.append('--no-cuda')
    args = get_args(argv)
    for k, v in algo.items():
        setattr(args, k, v)
    args.seq_length = args.num_steps
    overrides = dict(overrides or {})
    if variant == 'corrected':
        from crowd_nav.configs.config_unicycle import UnicycleConfig
        if pred == 'gst':
            overrides['sim.predict_method'] = 'inferred'
        cfg = UnicycleConfig(args, stage=stage, overrides=overrides)
        args.robot_frame_obs = True if robot_frame is None else robot_frame
    elif variant == 'legacy':
        from crowd_nav.configs.config import Config
        cfg = Config(args)
        cfg.action_space.kinematics = 'unicycle'
        cfg.sim.predict_method = 'inferred' if pred == 'gst' else 'const_vel'
        cfg.env.use_wrapper = pred == 'gst'
        cfg.robot.v_pref = 0.22
        cfg.sim.human_num = {'A': 1, 'B': 1, 'C': 3, 'D': 5}[stage]
        for key, value in overrides.items():
            section, name = key.split('.', 1)
            setattr(getattr(cfg, section), name, value)
        cfg.stage = stage
        args.robot_frame_obs = False if robot_frame is None else robot_frame
    else:
        raise KeyError(variant)
    cfg.env.num_processes = args.num_processes
    cfg.training.device = 'cuda:0' if args.cuda else 'cpu'
    return cfg, args, env_name


def describe(cfg):
    if hasattr(cfg, 'to_dict'):
        return cfg.to_dict()
    out = {}
    for name in ('env', 'reward', 'sim', 'humans', 'robot', 'action_space'):
        out[name] = {k: v for k, v in vars(getattr(cfg, name)).items()}
    return json.loads(json.dumps(out, default=str))
