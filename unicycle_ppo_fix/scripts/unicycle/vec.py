"""In-process vectorised crowd_sim environments (replaces baselines' ShmemVecEnv/Monitor/VecPyTorch).

Semantics match rl/networks/envs.py: auto-reset on done, info['episode'] = {'r', 'l'} at episode end,
dict observations as torch tensors on ``device``, rewards as a [n, 1] float tensor; optionally wrapped
by the original GST VecPretextNormalize. Extra: info['bad_transition'] on Timeout (proper time limits).
"""
import numpy as np
import torch

from common import ROOT  # noqa: F401  (sys.path / cwd)
from rl.vec_env import VecEnv, VecEnvWrapper
from crowd_sim.envs.utils.info import Timeout


def env_class(env_name):
    from crowd_sim.envs import CrowdSimPred, CrowdSimPredRealGST, CrowdSimVarNum
    return {'CrowdSimPred-v0': CrowdSimPred, 'CrowdSimPredRealGST-v0': CrowdSimPredRealGST,
            'CrowdSimVarNum-v0': CrowdSimVarNum}[env_name]


class InProcessVecEnv(VecEnv):
    def __init__(self, env_name, config, num_envs, seed, phase):
        cls = env_class(env_name)
        self.envs = []
        for rank in range(num_envs):
            env = cls()
            env.configure(config)
            env.thisSeed = seed + rank
            env.nenv = num_envs
            env.phase = phase
            self.envs.append(env)
        e0 = self.envs[0]
        super().__init__(num_envs, e0.observation_space, e0.action_space)
        self.spaces = e0.observation_space.spaces
        self.ep_ret = np.zeros(num_envs)
        self.ep_len = np.zeros(num_envs, dtype=int)
        self.actions = None
        self.recorder = None  # optional callable(rank, env, info, done, action) before auto-reset

    def _stack(self, obs_list):
        out = {}
        for key, space in self.spaces.items():
            out[key] = np.stack([np.asarray(o[key], dtype=np.float32).reshape(space.shape) for o in obs_list])
        return out

    def reset(self):
        self.ep_ret[:] = 0
        self.ep_len[:] = 0
        return self._stack([e.reset() for e in self.envs])

    def step_async(self, actions):
        self.actions = np.asarray(actions, dtype=np.float64)

    def step_wait(self):
        obs, rews, dones, infos = [], np.zeros(self.num_envs, np.float32), np.zeros(self.num_envs, bool), []
        for i, env in enumerate(self.envs):
            ob, r, d, info = env.step(self.actions[i])
            self.ep_ret[i] += r
            self.ep_len[i] += 1
            info = dict(info)
            if self.recorder is not None:
                self.recorder(i, env, info, d, self.actions[i])
            if d:
                info['episode'] = {'r': float(self.ep_ret[i]), 'l': int(self.ep_len[i]),
                                   'outcome': type(info['info']).__name__, 'time': float(env.global_time)}
                if isinstance(info['info'], Timeout):
                    info['bad_transition'] = True
                self.ep_ret[i] = 0
                self.ep_len[i] = 0
                ob = env.reset()
            obs.append(ob)
            rews[i] = r
            dones[i] = d
            infos.append(info)
        return self._stack(obs), rews, dones, infos

    def close_extras(self):
        pass

    # used only for rendering GST predictions
    def talk2Env_async(self, data):
        self._talk = [env.talk2Env(d) for env, d in zip(self.envs, data)]

    def talk2Env_wait(self):
        return self._talk


class TorchVecEnv(VecEnvWrapper):
    def __init__(self, venv, device):
        super().__init__(venv)
        self.device = device

    def reset(self):
        return {k: torch.from_numpy(v).to(self.device) for k, v in self.venv.reset().items()}

    def step_async(self, actions):
        if torch.is_tensor(actions):
            actions = actions.detach().cpu().numpy()
        self.venv.step_async(actions)

    def step_wait(self):
        obs, rew, done, info = self.venv.step_wait()
        obs = {k: torch.from_numpy(v).to(self.device) for k, v in obs.items()}
        return obs, torch.from_numpy(rew).unsqueeze(1).float(), done, info

    def talk2Env_wait(self):
        return self.venv.talk2Env_wait()


def make_envs(env_name, config, num_envs, seed, phase, device):
    base = InProcessVecEnv(env_name, config, num_envs, seed, phase)
    envs = TorchVecEnv(base, device)
    if config.env.use_wrapper:
        from rl.vec_env.vec_pretext_normalize import VecPretextNormalize
        envs = VecPretextNormalize(envs, ob=False, ret=False, gamma=config.reward.gamma, config=config,
                                   test=phase == 'test')
    return envs, base
