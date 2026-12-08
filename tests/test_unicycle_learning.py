"""Regression tests for the learning side of the native-unicycle fix: egocentric features, policy shapes,
checkpoint compatibility, proper time-limit bootstrapping and PPO diagnostics."""
import math
import os
import sys
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')
try:
    import torch
except ImportError:
    torch = None
try:
    import gym  # noqa: F401
    import rvo2  # noqa: F401
    HAVE_SIM = True
except ImportError:
    HAVE_SIM = False

ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
HOLO_CKPT = os.path.join(ROOT, 'trained_models', 'GST_predictor_rand', 'checkpoints', '41665.pt')


def rot(v, a):
    c, s = math.cos(a), math.sin(a)
    return np.array([c * v[0] - s * v[1], s * v[0] + c * v[1]])


@unittest.skipIf(torch is None, 'PyTorch not installed')
class RobotFrameFeatures(unittest.TestCase):
    def build(self, a, offset):
        p, g, vel = np.array([1.0, -0.5]), np.array([3.0, 1.0]), np.array([0.15, 0.05])
        th = 0.4
        humans = [np.array([2.0, 0.3]), np.array([-1.0, 1.2])]
        P = lambda x: rot(x, a) + offset
        node = [*P(p), 0.25, *P(g), 0.22, th + a, 0.2, 0.5, 0.4]
        te = rot(vel, a)
        se = []
        for h in humans:
            pts = [rot(h + k * np.array([0.1, -0.05]) - p, a) for k in range(6)]
            se.append(np.concatenate(pts))
        se.append(np.full(12, 15.0))  # padded slot
        T = lambda x: torch.tensor(np.asarray(x, dtype=np.float32)).reshape(1, 1, 1, -1)
        return T(node), T(te), torch.tensor(np.array(se, dtype=np.float32)).reshape(1, 1, 3, 12)

    def test_invariant_to_world_rotation_and_translation(self):
        from rl.networks.selfAttn_srnn_temp_node import robot_frame_features
        f0, s0 = robot_frame_features(*self.build(0.0, np.zeros(2)))
        f1, s1 = robot_frame_features(*self.build(2.3, np.array([5.0, -7.0])))
        torch.testing.assert_close(f0, f1, atol=1e-5, rtol=1e-5)
        torch.testing.assert_close(s0, s1, atol=1e-5, rtol=1e-5)
        self.assertTrue(torch.all(s1[0, 0, 2] == 15.0))  # sentinel untouched
        self.assertEqual(f0.shape[-1], 12)

    def test_goal_ahead_is_positive_x(self):
        from rl.networks.selfAttn_srnn_temp_node import robot_frame_features
        node = torch.tensor([[[[0., 0., .25, 0., 2., .22, math.pi / 2]]]])
        f, _ = robot_frame_features(node, torch.zeros(1, 1, 1, 2), torch.full((1, 1, 1, 12), 15.))
        self.assertAlmostEqual(float(f[..., 0]), 2.0, places=5)   # goal straight ahead
        self.assertAlmostEqual(float(f[..., 1]), 0.0, places=5)


@unittest.skipUnless(torch is not None and HAVE_SIM, 'needs torch, gym and rvo2')
class PolicyAndCheckpoints(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        sys.path.insert(0, os.path.join(ROOT, 'scripts', 'unicycle'))

    def policy(self, variant, nproc=4, rf=None):
        import runcfg
        from vec import make_envs
        from rl.networks.model import Policy
        cfg, args, env_name = runcfg.build(variant, 'C', None, 'const_vel', dict(num_processes=nproc, num_steps=6),
                                           rf, cuda=False)
        envs, base = make_envs(env_name, cfg, nproc, 0, 'train', 'cpu')
        return Policy(envs.observation_space.spaces, envs.action_space, base_kwargs=args,
                      base=cfg.robot.policy), envs, args

    def test_corrected_policy_act_and_evaluate(self):
        from rl.networks.storage import RolloutStorage
        ac, envs, args = self.policy('corrected')
        st = RolloutStorage(6, 4, envs.observation_space.spaces, envs.action_space, 128, 256)
        obs = envs.reset()
        for k in st.obs:
            st.obs[k][0].copy_(obs[k])
        for t in range(6):
            o = {k: st.obs[k][t] for k in st.obs}
            h = {k: st.recurrent_hidden_states[k][t] for k in st.recurrent_hidden_states}
            v, a, lp, h2 = ac.act(o, h, st.masks[t])
            obs, r, d, info = envs.step(a)
            st.insert(obs, h2, a, lp, v, r, torch.ones(4, 1), torch.ones(4, 1))
        self.assertEqual(st.obs['robot_node'].shape[-1], 10)
        st.compute_returns(torch.zeros(4, 1), True, 0.99, 0.95, True)
        adv = st.returns[:-1] - st.value_preds[:-1]
        for sample in st.recurrent_generator(adv, 2):
            values, logp, ent, _ = ac.evaluate_actions(sample[0], sample[1], sample[5], sample[2])
            self.assertEqual(values.shape, (12, 1))
            self.assertTrue(torch.isfinite(logp).all())

    @unittest.skipUnless(os.path.exists(HOLO_CKPT), 'holonomic checkpoint not present')
    def test_holonomic_checkpoint_compatibility(self):
        state = torch.load(HOLO_CKPT, map_location='cpu', weights_only=True)
        # the corrected unicycle model must refuse holonomic weights (robot input layout differs)
        ac, _, _ = self.policy('corrected')
        with self.assertRaises(RuntimeError):
            ac.load_state_dict(state, strict=True)
        # hazard in the committed code: the legacy unicycle model has identical tensor shapes, so holonomic
        # weights load silently although the action head now means (dv, dtheta) instead of (vx, vy)
        legacy, _, _ = self.policy('legacy')
        legacy.load_state_dict(state, strict=True)
        self.assertEqual(legacy.dist.fc_mean.out_features, 2)

    def test_timeout_is_truncation(self):
        import runcfg
        from vec import InProcessVecEnv
        cfg, args, env_name = runcfg.build('corrected', 'A', {'env.time_limit': 30, 'unicycle.goal_dist': (2.0, 3.0)},
                                           'const_vel', dict(num_processes=1), None, cuda=False)
        venv = InProcessVecEnv(env_name, cfg, 1, 0, 'train')
        venv.reset()
        for t in range(200):
            venv.step_async(np.array([[venv.envs[0].unicycle_cmd.to_action(0., 0.)[0], 0.]]))
            _, _, d, info = venv.step_wait()
            if d[0]:
                self.assertEqual(info[0]['episode']['outcome'], 'Timeout')
                self.assertTrue(info[0].get('bad_transition'))
                return
        self.fail('no timeout')

    def test_proper_time_limit_zeroes_truncated_advantage(self):
        from rl.networks.storage import RolloutStorage
        from gym.spaces import Box, Dict
        sp = Dict({'robot_node': Box(-1, 1, (1, 7)), 'spatial_edges': Box(-1, 1, (2, 12))})
        st = RolloutStorage(3, 1, sp.spaces, Box(-1, 1, (2,)), 4, 4)
        st.rewards[:] = 1.0
        st.value_preds[:] = 5.0
        st.masks[2] = 0.0      # transition 1 ended the episode ...
        st.bad_masks[2] = 0.0  # ... by the time limit
        st.compute_returns(torch.tensor([[5.0]]), True, 0.99, 0.95, True)
        self.assertAlmostEqual(float(st.returns[1] - st.value_preds[1]), 0.0)
        st.bad_masks[2] = 1.0
        st.compute_returns(torch.tensor([[5.0]]), True, 0.99, 0.95, True)
        self.assertAlmostEqual(float(st.returns[1]), 1.0)  # terminal: reward only

    def test_ppo_update_diagnostics(self):
        from rl.networks.storage import RolloutStorage
        from rl.ppo.ppo import PPO
        ac, envs, args = self.policy('corrected', nproc=4)
        st = RolloutStorage(6, 4, envs.observation_space.spaces, envs.action_space, 128, 256)
        obs = envs.reset()
        for k in st.obs:
            st.obs[k][0].copy_(obs[k])
        for t in range(6):
            o = {k: st.obs[k][t] for k in st.obs}
            h = {k: st.recurrent_hidden_states[k][t] for k in st.recurrent_hidden_states}
            with torch.no_grad():
                v, a, lp, h2 = ac.act(o, h, st.masks[t])
            obs, r, d, info = envs.step(a)
            st.insert(obs, h2, a, lp, v, r, torch.ones(4, 1), torch.ones(4, 1))
        st.compute_returns(torch.zeros(4, 1), True, 0.99, 0.95, False)
        agent = PPO(ac, 0.2, 2, 2, 0.5, 0.0, lr=1e-4, eps=1e-5, max_grad_norm=0.5)
        vl, pl, ent = agent.update(st)
        self.assertTrue(all(map(math.isfinite, (vl, pl, ent, agent.last_kl, agent.last_grad_norm))))
        self.assertTrue(0.0 <= agent.last_clipfrac <= 1.0)


if __name__ == '__main__':
    unittest.main()


GST_DIR = os.path.join(ROOT, 'gst_updated', 'results',
                       '100-gumbel_social_transformer-faster_lstm-lr_0.001-init_temp_0.5-edge_head_0-ebd_64-snl_1-snh_8-seed_1000_rand', 'sj')


@unittest.skipUnless(torch is not None and HAVE_SIM and os.path.isdir(GST_DIR), 'needs torch, gym, rvo2, GST checkpoint')
class GSTWrapper(unittest.TestCase):
    def test_history_cleared_and_terminal_penalty_masked(self):
        sys.path.insert(0, os.path.join(ROOT, 'scripts', 'unicycle'))
        import runcfg
        from vec import make_envs
        cfg, args, env_name = runcfg.build('corrected', 'C', None, 'gst', dict(num_processes=2), None, cuda=False)
        envs, base = make_envs(env_name, cfg, 2, 0, 'train', 'cpu')
        self.assertTrue(envs.ring)
        envs.reset()
        for _ in range(4):
            envs.step(torch.zeros(2, 2))
        self.assertTrue(envs.valid[0].any())
        # force env 0 to finish: everything in its history must be cleared before the new observation
        e0 = base.envs[0]
        e0.robot.set(e0.robot.gx, e0.robot.gy, e0.robot.gx, e0.robot.gy, 0, 0, 0)
        obs, rew, done, info = envs.step(torch.zeros(2, 2))
        self.assertTrue(done[0])
        older = [i for i in range(envs.buffer_len) if i != (envs.cursor - 1) % envs.buffer_len]
        self.assertFalse(envs.valid[0][:, older].any())
        self.assertEqual(float(rew[0]), e0.success_reward)  # no predicted-collision term on terminal step
