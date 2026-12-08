"""Regression tests for the native-unicycle drive model (TurtleBot3 Waffle Pi) and action mapping."""
import math
import unittest

import numpy as np

from crowd_sim.envs.utils.waffle_actuator import WaffleDriveParams, WaffleActuator, UnicycleCommand, arc_step

DT = 0.25


def settle(act, v, w, steps=12, pose=(0.0, 0.0, 0.0)):
    x, y, th = pose
    out = []
    for _ in range(steps):
        x, y, th, ve, we, vm, dth = act.step(x, y, th, v, w)
        out.append((x, y, th, ve, we, vm, dth))
    return out


class ArcIntegration(unittest.TestCase):
    def test_straight_line_moves_v_dt(self):
        # legacy bug: R = 0 for |dtheta| < 1e-4 gave zero displacement when driving straight
        x, y, th = arc_step(0.0, 0.0, 0.3, 0.2, 0.0, DT)
        self.assertAlmostEqual(math.hypot(x, y), 0.2 * DT, places=12)
        self.assertAlmostEqual(math.atan2(y, x), 0.3, places=12)
        x, y, th = arc_step(0.0, 0.0, 0.0, 0.2, 1e-7, DT)
        self.assertAlmostEqual(x, 0.05, places=9)

    def test_arc_matches_circle(self):
        v, w = 0.2, 1.0
        x, y, th = 0.0, 0.0, 0.0
        for _ in range(40):
            x, y, th = arc_step(x, y, th, v, w, 0.05)
        R = v / w
        self.assertAlmostEqual(math.hypot(x, y - R), R, places=9)
        self.assertAlmostEqual(th, 2.0, places=9)

    def test_agent_compute_position_straight(self):
        from types import SimpleNamespace
        from crowd_sim.envs.utils.agent import Agent
        from crowd_sim.envs.utils.action import ActionRot
        a = Agent.__new__(Agent)
        a.kinematics, a.px, a.py, a.theta = 'unicycle', 1.0, 2.0, math.pi / 2
        x, y = a.compute_position(ActionRot(0.2, 0.0), DT)
        self.assertAlmostEqual(x, 1.0, places=12)
        self.assertAlmostEqual(y, 2.05, places=12)


class WaffleActuatorTests(unittest.TestCase):
    def setUp(self):
        self.p = WaffleDriveParams()
        self.act = WaffleActuator(self.p, DT)

    def test_inplace_rotation(self):
        # legacy TurtleBot2 model: 0.00 rad/s for any in-place command (1.8 rad/s wheel deadband)
        out = settle(self.act, 0.0, 1.0, steps=12)
        x, y, th = out[-1][:3]
        self.assertLess(math.hypot(x, y), 1e-9)
        self.assertAlmostEqual(out[-1][4], 1.0, places=3)
        self.assertGreater(th, 0.8 * 1.0 * 12 * DT)

    def test_straight_steady_state(self):
        out = settle(self.act, 0.22, 0.0, steps=12)
        self.assertAlmostEqual(out[-1][3], 0.22, places=4)
        self.assertAlmostEqual(out[-1][5], 0.22, places=3)  # mean speed over the last step
        self.assertAlmostEqual(out[-1][1], 0.0, places=12)  # no drift

    def test_per_wheel_limit(self):
        # v = 0.22, w = 1.82 asks for 0.481 m/s on the right wheel; firmware clips each wheel to 0.2667
        out = settle(self.act, 0.22, 1.82, steps=20)
        v, w = out[-1][3], out[-1][4]
        l, r = v - w * self.p.track / 2, v + w * self.p.track / 2
        self.assertLessEqual(max(abs(l), abs(r)), self.p.wheel_max + 1e-9)
        self.assertAlmostEqual(r, self.p.wheel_max, places=4)
        self.assertAlmostEqual(l, 0.22 - 1.82 * self.p.track / 2, places=4)

    def test_policy_limits(self):
        out = settle(self.act, 5.0, -9.0, steps=20)
        v, w = out[-1][3], out[-1][4]
        self.assertLessEqual(v, self.p.v_max + 1e-9)
        self.assertGreaterEqual(w, -self.p.w_max - 1e-9)
        self.assertGreaterEqual(min(self.act.clip_command(-1.0, 0.0)), self.p.v_min - 1e-12)

    def test_latency_then_first_order_lag(self):
        h = DT / self.p.substeps
        p = WaffleDriveParams(substeps=25)  # 0.01 s resolution
        act = WaffleActuator(p, DT)
        x = 0.0
        speeds = []
        for _ in range(4):
            x, _, _, ve, _, _, _ = act.step(x, 0.0, 0.0, 0.2, 0.0)
            speeds.append(ve)
        # after 1 step (0.25 s): 0.1 s dead time + 0.15 s of lag -> 0.2 * (1 - exp(-0.75))
        self.assertAlmostEqual(speeds[0], 0.2 * (1 - math.exp(-0.15 / p.tau_s)), places=6)
        self.assertAlmostEqual(speeds[3], 0.2, places=3)
        self.assertGreater(h, 0)

    def test_pulse_matches_robot_measurement(self):
        # On-robot 0.6 s pulses moved 55-63 % of the ideal distance during the pulse.
        act = WaffleActuator(WaffleDriveParams(substeps=20), 0.2)  # 0.01 s substeps
        x = 0.0
        for _ in range(3):  # 0.6 s
            x, _, _, _, _, _, _ = act.step(x, 0.0, 0.0, 0.2, 0.0)
        frac = x / (0.2 * 0.6)
        self.assertTrue(0.55 <= frac <= 0.63, frac)

    def test_reset_clears_wheels_and_latency(self):
        settle(self.act, 0.22, 1.0, steps=6)
        self.act.reset()
        x, y, th, ve, we, vm, dth = self.act.step(0.0, 0.0, 0.0, 0.0, 0.0)
        self.assertEqual((x, y, th, ve, we), (0.0, 0.0, 0.0, 0.0, 0.0))

    def test_delay_must_be_substep_multiple(self):
        with self.assertRaises(ValueError):
            WaffleActuator(WaffleDriveParams(delay_s=0.07), DT)
        with self.assertRaises(ValueError):
            WaffleActuator(WaffleDriveParams(v_min=0.1), DT)


class CommandMapping(unittest.TestCase):
    def test_delta_v_scaling_and_clipping(self):
        c = UnicycleCommand(mode='delta_v', v_max=0.22, w_max=1.82, dv_max=0.11)
        self.assertEqual(c([1.0, 1.0]), (0.11, 1.82))
        self.assertEqual(c([5.0, -7.0]), (0.22, -1.82))      # out-of-range samples clipped to [-1, 1]
        self.assertEqual(c([-1.0, 0.0])[0], 0.11)
        self.assertEqual(c([-3.0, 0.0])[0], 0.0)             # forward-only
        c.reset()
        self.assertEqual((c.v_cmd, c.w_cmd), (0.0, 0.0))

    def test_delta_theta_semantics(self):
        # a1 is the heading change of this step in units of w_max * dt (original (dv, dtheta) semantics)
        c = UnicycleCommand(mode='delta_v', w_max=1.82)
        _, w = c([0.0, 0.5])
        self.assertAlmostEqual(w * DT, 0.5 * 1.82 * DT)

    def test_absolute_mode(self):
        c = UnicycleCommand(mode='absolute', v_min=0.0, v_max=0.22, w_max=1.82)
        self.assertEqual(c([-1.0, 0.0]), (0.0, 0.0))
        self.assertAlmostEqual(c([1.0, -1.0])[0], 0.22)

    def test_inverse_map_round_trip(self):
        for mode in ('delta_v', 'absolute'):
            c = UnicycleCommand(mode=mode)
            c([0.3, 0.0])
            a = c.to_action(0.1, -0.7)  # reachable within one dv_max step
            v, w = c(a)
            self.assertAlmostEqual(v, 0.1, places=9)
            self.assertAlmostEqual(w, -0.7, places=9)

    def test_unit_gaussian_saturation(self):
        # corrected interface: initial N(0, 1) samples fall inside [-1, 1] 68 % of the time;
        # legacy interface: inside [-0.06, 0.06] only 4.8 % of the time (bang-bang turning)
        rng = np.random.RandomState(0)
        s = rng.randn(200000)
        self.assertAlmostEqual(np.mean(np.abs(s) <= 1.0), 0.683, places=2)
        self.assertAlmostEqual(np.mean(np.abs(s) <= 0.06), 0.048, places=2)

    def test_non_finite_rejected(self):
        with self.assertRaises(ValueError):
            UnicycleCommand()([float('nan'), 0.0])


if __name__ == '__main__':
    unittest.main()
