"""Safety shield tests using synthetic observations and the Waffle actuator."""

import unittest
from copy import copy

import numpy as np

from crowd_sim.envs.utils.waffle_actuator import UnicycleCommand, WaffleActuator, WaffleDriveParams
from scripts.unicycle.controllers import DWAShield, pedestrian_paths


class ShieldTests(unittest.TestCase):
    def setUp(self):
        self.actuator = WaffleActuator(WaffleDriveParams(accel_max=1.0), 0.25)
        self.command = UnicycleCommand()
        for _ in range(5):
            self.actuator.step(0, 0, 0, *self.command([1, 0]))
        self.robot = [0, 0, 0.25, 3, 0, 0.22, 0]
        self.shield = DWAShield(pedestrian_radius=0.35, prediction_dt=0.25)

    def test_clear_proposal_is_unchanged(self):
        proposal = np.array([8.0, 0.1])
        for edges in (np.full((5, 12), 15.0), [np.tile([1.0, 1.0], 6)]):
            action, intervened = self.shield.select(proposal, self.robot, edges, self.command, self.actuator)
            self.assertIs(action, proposal)
            self.assertFalse(intervened)

    def test_obstacle_changes_action_without_mutating_drive_state(self):
        proposed = [1.0, 0.0]
        edges = [np.tile([0.85, 0.0], 6)]
        before = (self.command.v_cmd, self.command.w_cmd, self.actuator.wheels.copy(), self.actuator.queue.copy())
        action, intervened = self.shield.select(proposed, self.robot, edges, self.command, self.actuator)
        self.assertTrue(intervened)
        self.assertFalse(np.array_equal(action, proposed))
        self.assertTrue(np.all(np.abs(action) <= 1.0))
        v, w = copy(self.command)(action)
        self.assertLessEqual(abs(v - self.command.v_cmd), self.command.dv_max + 1e-9)
        self.assertLessEqual(abs(w), self.command.w_max)
        self.assertEqual(before, (self.command.v_cmd, self.command.w_cmd, self.actuator.wheels, self.actuator.queue))

    def test_tracks_interpolate_extrapolate_and_skip_padding(self):
        edges = [[1.0, 0.0, 0.75, 0.0], [15.0] * 4]
        paths = pedestrian_paths(edges, [0.0, 0.125, 0.5], 0.25)
        np.testing.assert_allclose(paths, [[[1.0, 0.0], [0.875, 0.0], [0.5, 0.0]]])
