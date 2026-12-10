"""Regression tests for the corrected native-unicycle crowd_sim environment (and the preserved legacy path)."""
import math
import unittest
import warnings

import numpy as np

warnings.filterwarnings('ignore')

try:
    import gym  # noqa: F401
    import rvo2  # noqa: F401
    HAVE_SIM = True
except ImportError:
    HAVE_SIM = False


def make(stage='A', overrides=None, phase='train', env='pred'):
    from arguments import get_args
    from crowd_nav.configs.config_unicycle import UnicycleConfig
    from crowd_sim.envs import CrowdSimPred, CrowdSimPredRealGST
    cfg = UnicycleConfig(get_args(['--env-name', 'CrowdSimPred-v0', '--no-cuda']), stage=stage, overrides=overrides)
    e = (CrowdSimPred if env == 'pred' else CrowdSimPredRealGST)()
    e.configure(cfg)
    e.thisSeed, e.nenv, e.phase = 0, 1, phase
    e.reset()
    return e


def park(env):
    for i, h in enumerate(env.humans):
        h.set(500. + 3 * i, 500., 500. + 3 * i, 900., 0, 0, 0)
        h.v_pref = 0.


@unittest.skipUnless(HAVE_SIM, 'gym/rvo2 not installed')
class CorrectedEnv(unittest.TestCase):
    def test_mixed_and_oblivious_configs_do_not_share_visibility(self):
        mixed = make(stage='E')
        oblivious = make(stage='D')
        mixed.reset()
        self.assertTrue(mixed.config.robot.visible)
        self.assertTrue(mixed.robot.visible)
        self.assertFalse(oblivious.config.robot.visible)

    def test_balanced_replay_samples_all_four_modes(self):
        e = make(stage='E', overrides={'unicycle.empty_episode_prob': 0.25,
                 'unicycle.moving_only_prob': 2 / 3, 'unicycle.oblivious_episode_prob': 0.5})
        seen = set()
        for _ in range(32):
            e.reset()
            seen.add((sum(h.v_pref == 0 for h in e.humans), e.robot.visible))
        self.assertEqual(seen, {(5, True), (2, True), (0, True), (0, False)})

    def test_future_clearance_uses_robot_motion_and_ignores_hidden_pedestrians(self):
        e = make(overrides={'unicycle.future_clearance_weight': 0.5})
        e.robot.set(0., 0., 5., 0., 0., 0., 0.)
        e.human_visibility = [True]
        e.last_human_states[0, -1] = 0.3
        e.human_future_traj = np.zeros((e.predict_steps + 1, 1, 4))
        e.human_future_traj[:, 0, 0] = e.robot.radius + 0.3 + e.discomfort_dist + 0.01
        self.assertEqual(e.future_clearance_penalty(0.5), 0.)
        e.robot.vx = 0.22
        self.assertLess(e.future_clearance_penalty(0.5), 0.)
        e.human_visibility = [False]
        self.assertEqual(e.future_clearance_penalty(0.5), 0.)

    def test_stage_e_samples_both_compositions_reproducibly(self):
        first, second = make(stage='E'), make(stage='E')
        counts = []
        for _ in range(24):
            obs_first, obs_second = first.reset(), second.reset()
            counts.append(sum(h.v_pref == 0 for h in first.humans))
            self.assertEqual(len(first.humans), 5)
            self.assertTrue(first.config.robot.visible)
            self.assertEqual(first.config.unicycle.unaware_frac, 0.5)
            np.testing.assert_array_equal(obs_first['spatial_edges'], obs_second['spatial_edges'])
        self.assertEqual(set(counts), {0, 2})
        for probability, expected in [(0.0, 2), (1.0, 0)]:
            env = make(stage='E', overrides={'unicycle.moving_only_prob': probability})
            self.assertEqual(sum(h.v_pref == 0 for h in env.humans), expected)

    def test_empty_replay_keeps_stage_e_observation_capacity(self):
        e = make(stage='E', overrides={'unicycle.empty_episode_prob': 1.0})
        obs = e.reset()
        self.assertEqual(obs['spatial_edges'].shape[0], 5)
        np.testing.assert_array_equal(obs['spatial_edges'], np.full((5, 12), 15.))

    def test_goal_terminates_on_arrival_step(self):
        e = make()
        park(e)
        e.robot.set(0., 0., 1.0, 0., 0., 0., 0.)
        e.potential = -1.0
        for k in range(60):
            ob, r, done, info = e.step(np.array([1.0, 0.0]))
            d = math.hypot(e.robot.px - 1.0, e.robot.py)
            if d < e.config.unicycle.goal_radius:
                self.assertTrue(done, 'goal reached at step %d but episode not terminated' % k)
                self.assertEqual(type(info['info']).__name__, 'ReachGoal')
                self.assertEqual(r, e.success_reward)
                return
            self.assertFalse(done)
        self.fail('goal never reached')

    def test_collision_terminates_on_contact_step(self):
        e = make()
        park(e)
        e.robot.set(0., 0., 5.0, 0., 0., 0., 0.)
        h = e.humans[0]
        h.set(1.0, 0., 1.0, 0., 0, 0, 0)  # standing pedestrian straight ahead
        h.v_pref = 0.
        for k in range(60):
            ob, r, done, info = e.step(np.array([1.0, 0.0]))
            gap = math.hypot(h.px - e.robot.px, h.py - e.robot.py) - h.radius - e.robot.radius
            if gap < 0:
                self.assertTrue(done)
                self.assertEqual(type(info['info']).__name__, 'Collision')
                self.assertEqual(r, e.collision_penalty)
                return
            self.assertFalse(done)
        self.fail('no contact')

    def test_reset_clears_command_and_wheels(self):
        e = make()
        for _ in range(12):
            e.step(np.array([1.0, 0.5]))
        self.assertGreater(e.unicycle_cmd.v_cmd, 0.1)
        e.reset()
        park(e)
        self.assertEqual((e.unicycle_cmd.v_cmd, e.unicycle_cmd.w_cmd), (0.0, 0.0))
        x0, y0, th0 = e.robot.px, e.robot.py, e.robot.theta
        e.step(e.unicycle_cmd.to_action(0.0, 0.0))
        self.assertAlmostEqual(math.hypot(e.robot.px - x0, e.robot.py - y0), 0.0, places=12)
        self.assertAlmostEqual(e.robot.theta, th0, places=12)

    def test_inplace_turn_and_straight_motion(self):
        e = make()
        park(e)
        e.robot.set(0., 0., 50., 0., 0., 0., 0.)
        turned = 0.0
        for _ in range(8):
            e.step(np.array([0.0, 1.0]))
            turned += e.last_executed.r
        self.assertLess(math.hypot(e.robot.px, e.robot.py), 1e-9)
        self.assertGreater(turned, 2.5)  # ~1.82 rad/s after the 0.1 s latency and 0.15 s lag
        e.reset()
        park(e)
        e.robot.set(0., 0., 50., 0., 0., 0., 0.)
        for _ in range(12):
            e.step(np.array([1.0, 0.0]))
        x = e.robot.px
        e.step(np.array([0.0, 0.0]))
        self.assertAlmostEqual(e.robot.px - x, 0.22 * 0.25, places=3)
        self.assertAlmostEqual(e.robot.py, 0.0, places=12)

    def test_observation_layout(self):
        e = make()
        park(e)
        e.robot.set(1., 2., 3., 4., 0., 0., 0.5)
        for _ in range(6):
            ob, *_ = e.step(np.array([1.0, 0.4]))
        node = np.asarray(ob['robot_node'])
        r = e.robot
        np.testing.assert_allclose(node[:7], [r.px, r.py, r.radius, r.gx, r.gy, r.v_pref, r.theta])
        np.testing.assert_allclose(node[7:9], [e.unicycle_cmd.v_cmd, e.unicycle_cmd.w_cmd])
        self.assertAlmostEqual(node[9], e.actuator.twist[1])
        v = e.actuator.twist[0]
        np.testing.assert_allclose(ob['temporal_edges'], [v * math.cos(r.theta), v * math.sin(r.theta)], atol=1e-12)
        self.assertEqual(e.observation_space.spaces['robot_node'].shape, (1, 10))

    def test_visibility_and_sentinel(self):
        e = make('C')
        e.robot.set(0., 0., 3., 0., 0., 0., 0.)
        hs = e.humans
        hs[0].set(1.5, 0., 1.5, 0., 0, 0, 0)               # visible
        hs[1].set(0., e.robot.sensor_range + 1.5, 0., 9., 0, 0, 0)  # beyond sensor range
        hs[2].set(-2.0, 0.5, -2.0, 0.5, 0, 0, 0)           # behind the robot: 360 deg LiDAR -> visible
        ob = e.generate_ob(reset=True)
        self.assertEqual(ob['detected_human_num'], 2)
        se = np.asarray(ob['spatial_edges'])
        self.assertTrue(np.allclose(se[-1], 15.0))            # sorted: invisible human last, sentinel
        np.testing.assert_allclose(se[0, :2], [1.5, 0.])
        np.testing.assert_allclose(se[1, :2], [-2.0, 0.5])

    def test_parked_humans_are_invisible(self):
        e = make('A')
        ob = e.generate_ob(reset=True)
        self.assertTrue(np.allclose(ob['spatial_edges'], 15.0))
        self.assertEqual(ob['detected_human_num'], 1)  # dummy slot keeps pack_padded_sequence valid

    def test_start_goal_feasible(self):
        e = make('D')
        uc = e.config.unicycle
        for k in range(200):
            e.reset()
            d = math.hypot(e.robot.gx - e.robot.px, e.robot.gy - e.robot.py)
            self.assertTrue(uc.goal_dist[0] - 1e-9 <= d <= uc.goal_dist[1] + 1e-9)
            t_min = d / uc.v_max + math.pi / uc.w_max
            self.assertLess(1.5 * t_min, e.time_limit - 1)
            for h in e.humans:
                gap = math.hypot(h.px - e.robot.px, h.py - e.robot.py) - h.radius - e.robot.radius
                self.assertGreaterEqual(gap, uc.human_spawn_clearance - 1e-9)

    def test_human_attribute_ranges_are_used(self):
        # legacy: humans.v_pref was silently overwritten by a hard-coded U(0.5, 1.5) when randomised
        e = make('D')
        lo, hi = e.config.humans.v_pref_range
        speeds = []
        for _ in range(40):
            e.reset()
            speeds += [h.v_pref for h in e.humans]
        self.assertGreaterEqual(min(speeds), lo)
        self.assertLessEqual(max(speeds), hi)

    def test_no_reward_for_stopping_or_spinning(self):
        e = make()
        park(e)
        e.robot.set(0., 0., 4., 0., 0., 0., 0.)
        e.potential = -4.0
        rs = [e.step(e.unicycle_cmd.to_action(0., 0.))[1] for _ in range(10)]
        self.assertAlmostEqual(sum(rs), 0.0, places=12)       # standing still earns nothing
        rs = [e.step(np.array([0.0, 1.0]))[1] for _ in range(10)]
        self.assertLess(sum(rs), 0.0)                          # spinning in place is penalised
        e.reset()
        park(e)
        e.robot.set(0., 0., -4., 0., 0., 0., 0.)               # goal behind
        e.potential = -4.0
        rs = [e.step(np.array([1.0, 0.0]))[1] for _ in range(10)]
        self.assertLess(sum(rs), 0.0)                          # driving away is penalised
        e.reset()
        park(e)
        e.robot.set(0., 0., 4., 0., 0., 0., 0.)
        e.potential = -4.0
        rs = [e.step(np.array([1.0, 0.0]))[1] for _ in range(10)]
        self.assertGreater(sum(rs), 0.0)                       # progress is rewarded

    def test_static_obstacles_do_not_move(self):
        e = make('D', {'unicycle.static_human_frac': 0.4})
        static = [h for h in e.humans if h.v_pref == 0]
        self.assertEqual(len(static), 2)
        pos = [(h.px, h.py) for h in static]
        for _ in range(20):
            e.step(np.array([0.0, 0.0]))
        for h, p in zip(static, pos):
            self.assertAlmostEqual(math.hypot(h.px - p[0], h.py - p[1]), 0.0, places=9)

    def test_gst_env_shapes(self):
        e = make('C', env='gst')
        ob = e.generate_ob(reset=True)
        self.assertEqual(np.shape(ob['spatial_edges']), (3, 12))
        self.assertEqual(len(ob['robot_node']), 10)
        self.assertEqual(e.future_penalty(), 0.0)


@unittest.skipUnless(HAVE_SIM, 'gym/rvo2 not installed')
class LegacyPathPreserved(unittest.TestCase):
    def legacy(self, kin, v_pref=0.22):
        from arguments import get_args
        from crowd_nav.configs.config import Config
        from crowd_sim.envs import CrowdSimPred
        cfg = Config(get_args(['--env-name', 'CrowdSimPred-v0', '--no-cuda']))
        cfg.sim.predict_method, cfg.env.use_wrapper = 'const_vel', False
        cfg.action_space.kinematics, cfg.robot.v_pref, cfg.sim.human_num = kin, v_pref, 1
        e = CrowdSimPred()
        e.configure(cfg)
        e.thisSeed, e.nenv, e.phase = 0, 1, 'train'
        e.reset()
        return e

    def test_holonomic_unchanged_interface(self):
        e = self.legacy('holonomic', v_pref=1.0)
        self.assertFalse(e.waffle_unicycle)
        self.assertEqual(e.observation_space.spaces['robot_node'].shape, (1, 7))
        x0 = e.robot.px
        e.step(np.array([0.5, 0.0]))
        self.assertAlmostEqual(e.robot.px - x0, 0.5 * 0.25, places=12)

    def test_legacy_unicycle_still_has_tb2_deadband(self):
        # documents the original failure: an in-place turn at the policy's largest dtheta does nothing
        e = self.legacy('unicycle')
        park(e)
        e.desiredVelocity = [0., 0.]
        th0 = e.robot.theta
        for _ in range(10):
            e.step(np.array([0.0, 10.0]))
        self.assertAlmostEqual(e.robot.theta, th0, places=12)


if __name__ == '__main__':
    unittest.main()


@unittest.skipUnless(HAVE_SIM, 'gym/rvo2 not installed')
class PedestrianAwareness(unittest.TestCase):
    def test_unaware_fraction_and_behaviour(self):
        e = make('D', {'robot.visible': True, 'unicycle.unaware_frac': 0.5})
        flags = []
        for _ in range(60):
            e.reset()
            flags += [h.robot_aware for h in e.humans]
        self.assertTrue(0.35 < np.mean(flags) < 0.65)
        # an unaware pedestrian walking straight at a stationary robot does not deviate; an aware one does
        lateral = {}
        for aware in (True, False):
            e = make('B', {'robot.visible': True, 'unicycle.unaware_frac': 0.5})
            e.robot.set(0., 0., 3., 3., 0., 0., 0.)
            h = e.humans[0]
            h.set(-2.5, 0.15, 2.5, 0.15, 0, 0, 0)  # slight offset breaks the ORCA head-on symmetry
            h.v_pref, h.robot_aware = 0.6, aware
            e.random_goal_changing = False
            ys, gaps = [], []
            for _ in range(16):
                e.step(e.unicycle_cmd.to_action(0., 0.))
                ys.append(abs(h.py - 0.15))
                gaps.append(math.hypot(h.px, h.py) - h.radius - e.robot.radius)
            lateral[aware] = (max(ys), min(gaps))
        self.assertGreater(lateral[True][0], 0.05)
        self.assertGreater(lateral[True][1], 0.0)   # the aware pedestrian keeps clear of the robot
        self.assertLess(lateral[False][0], 1e-6)    # the unaware one walks straight through its path
        self.assertLess(lateral[False][1], 0.0)

    def test_visible_robot_const_vel_predictor(self):
        # legacy crash: const_vel predictor broadcast (H+1 rows) and truth lookahead assert with a visible robot
        for phase in ('train', 'test'):
            e = make('C', {'robot.visible': True}, phase=phase)
            for _ in range(5):
                e.step(np.array([0.5, 0.1]))
