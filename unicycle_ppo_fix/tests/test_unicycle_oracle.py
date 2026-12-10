"""Ground-truth pedestrian forecasts (headroom reference) and the reverse maneuver bank."""
import unittest
import warnings

import numpy as np

from tests.test_unicycle_env import HAVE_SIM, make

warnings.filterwarnings('ignore')


@unittest.skipUnless(HAVE_SIM, 'gym/rvo2 not installed')
class OracleForecastTests(unittest.TestCase):
    def test_forecast_matches_realised_pedestrians_without_touching_rng(self):
        from scripts.unicycle.oracle import true_human_futures
        env = make(stage='D', phase='test')
        self.assertFalse(env.robot.visible)
        horizon, forecasts, realised, goals = 8, [], [], []
        actions = np.array([[0.6, 0.3], [1., -0.2], [0., 1.], [-1., 0.]])

        def record():
            realised.append(np.array([(h.px, h.py) for h in env.humans]))
            goals.append(np.array([(h.gx, h.gy) for h in env.humans]))

        for tick in range(60):
            before = np.random.get_state()
            forecasts.append(true_human_futures(env, horizon))
            after = np.random.get_state()
            self.assertEqual(before[1].tolist(), after[1].tolist())
            self.assertEqual(before[2], after[2])
            record()
            _, _, done, _ = env.step(actions[tick % len(actions)])
            if done:
                break
        record()
        checked = 0
        for start, forecast in enumerate(forecasts):
            for k in range(horizon + 1):
                if start + k >= len(realised):
                    break
                # A new goal is rejected near the robot's actual position, which the forecast cannot know;
                # exactness is required until the first goal change in the window.
                if not np.array_equal(goals[start], goals[start + k]):
                    break
                np.testing.assert_allclose(forecast[:, k], realised[start + k], atol=1e-9)
                checked += 1
        self.assertGreater(checked, 300)

    def test_refuses_robot_aware_pedestrians(self):
        from scripts.unicycle.oracle import true_human_futures
        env = make(stage='E', phase='test')
        env.robot.visible = True
        with self.assertRaises(ValueError):
            true_human_futures(env, 4)


class ForecastSpreadTests(unittest.TestCase):
    def test_spread_interpolates_extrapolates_and_ignores_padding(self):
        from scripts.unicycle.predictive import PredictiveShield
        edges = np.array([[1., 0.] * 6, [15.] * 12, [2., 0.] * 6])
        sigma = np.array([[.1, .2, .3, .4, .5], [9.] * 5, [np.nan] * 5])
        times = np.array([0., .125, .25, 1.25, 2.5])
        self.assertIsNone(PredictiveShield(.35, .25).spread(edges, sigma, times))
        self.assertIsNone(PredictiveShield(.35, .25, sigma_scale=2.).spread(edges, None, times))
        spread = PredictiveShield(.35, .25, sigma_scale=2.).spread(edges, sigma, times)
        self.assertEqual(spread.shape, (2, len(times)))       # the padded row is dropped
        np.testing.assert_allclose(spread[0], 2 * np.array([0., .05, .1, .5, 1.]))
        np.testing.assert_array_equal(spread[1], 0.)           # no learned forecast, no extra margin


class ManeuverBankTests(unittest.TestCase):
    def test_reverse_rows_only_when_drive_allows_reverse(self):
        from scripts.unicycle.predictive import maneuver_bank
        forward = maneuver_bank(10, 0.25, 0.22, 1.82, True)
        np.testing.assert_array_equal(forward, maneuver_bank(10, 0.25, 0.22, 1.82, True, 0.))
        self.assertGreaterEqual(forward[..., 0].min(), 0.)
        reverse = maneuver_bank(10, 0.25, 0.22, 1.82, True, -0.22)
        self.assertEqual(len(reverse), len(forward) + 18)
        self.assertAlmostEqual(reverse[..., 0].min(), -0.22)


if __name__ == '__main__':
    unittest.main()
