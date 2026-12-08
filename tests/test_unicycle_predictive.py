import unittest
from collections import deque
from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import torch

from crowd_sim.envs.utils.waffle_actuator import UnicycleCommand, WaffleActuator, WaffleDriveParams
from scripts.unicycle.predictive import (
    AdaptivePredictiveShield, PredictiveShield, closest_approach, feasible_commands, perturb_tracks,
)
from scripts.unicycle.risk_student import RiskResidual
from rl.networks.selfAttn_srnn_temp_node import closing_risk_bias


class PredictiveTests(unittest.TestCase):
    def test_adaptive_uses_legacy_shield_for_observed_standing_track(self):
        planner = AdaptivePredictiveShield(0.35, 0.25)
        proposal = [0.7, 0.2]
        with patch.object(planner.local, 'select', return_value=(proposal, False)) as local:
            self.assertEqual(planner.select(proposal, [0.] * 7, [[1., 0.] * 6], None, None),
                             (proposal, False))
            local.assert_called_once()

    def test_risk_attention_ignores_padding_and_separating_tracks(self):
        edges = torch.tensor([[[[1., 0., 0.5, 0.], [1., 0., 1.5, 0.], [15., 15., 15., 15.]]]])
        risk = closing_risk_bias(edges, torch.zeros(1, 1, 1, 2), 1., torch.full((1, 1, 1), 0.25))
        self.assertGreater(risk[0, 0, 0].item(), 0.)
        self.assertEqual(risk[0, 0, 1:].tolist(), [0., 0.])

    def test_residual_never_changes_padded_or_standing_only_inputs(self):
        model = RiskResidual()
        with torch.no_grad():
            model.control[-1].bias.fill_(-1.)
        obs = {'robot_node': torch.zeros(1, 1, 10), 'temporal_edges': torch.zeros(1, 1, 2),
               'spatial_edges': torch.tensor([[[0.8, 0.] * 6, [15.] * 12]])}
        action = torch.tensor([[8., 0.4]])
        torch.testing.assert_close(model(obs, action), action)

    def test_batch_rollout_matches_scalar_with_queue_and_acceleration(self):
        model = WaffleActuator(WaffleDriveParams(accel_max=0.9), 0.25)
        model.step(0, 0, 0, 0.22, -1.7)
        commands = np.array([[[0.11, 1.5], [0.22, 0.0], [0., -0.5]],
                             [[0.0, -1.7], [0.11, 1.1], [0.22, 0.]]])
        before = (model.wheels.copy(), model.queue.copy())
        poses = model.rollout(-0.8, commands)[:, 4::5]
        for suite, batch in zip(commands, poses):
            scalar = deepcopy(model)
            pose = (0., 0., -0.8)
            for (speed, turn), expected in zip(suite, batch):
                pose = scalar.step(*pose, speed, turn)[:3]
                np.testing.assert_allclose(pose, expected, atol=1e-10)
        self.assertEqual(before, (model.wheels, model.queue))

    def test_linear_acceleration_limits_each_tick(self):
        c = UnicycleCommand(v_cmd=0.22)
        desired = np.array([[[0., 0.], [0., 1.], [0.22, -1.]]])
        np.testing.assert_allclose(feasible_commands(desired, c)[0, :, 0], [0.11, 0., 0.11])

    def test_closest_approach_distinguishes_closing_and_separating_tracks(self):
        t, gap = closest_approach(np.array([[1., .2], [1., .2]]), np.array([[-1., 0.], [1., 0.]]), 2.)
        np.testing.assert_allclose(t, [1., 0.])
        np.testing.assert_allclose(gap, [.2, np.hypot(1., .2)])

    def test_preserves_clear_ppo_and_redirects_hazard(self):
        c = UnicycleCommand(v_cmd=0.22)
        drive = WaffleActuator(WaffleDriveParams(), 0.25)
        drive.step(0., 0., 0., 0.22, 0.)
        planner = PredictiveShield(0.35, 0.25, horizon=2.5)
        proposal = [8., 0.]
        node = [0., 0., .25, 3., 0., .22, 0.]
        safe, changed = planner.select(proposal, node, np.full((5, 12), 15.), c, drive)
        self.assertIs(safe, proposal)
        self.assertFalse(changed)
        action, changed = planner.select(proposal, node, [np.tile([.85, 0.], 6)], c, drive)
        self.assertTrue(changed)
        self.assertTrue(np.all(np.abs(action) <= 1))

    def test_delay_rebases_stale_world_tracks_and_retains_padding(self):
        env = SimpleNamespace(rand_seed=42, step_counter=0)
        history = [deque(maxlen=2)]
        old = {'robot_node': torch.zeros(1, 1, 10), 'detected_human_num': torch.ones(1, 1),
               'spatial_edges': torch.tensor([[[1., 0., 1., 0.], [15., 15., 15., 15.]]])}
        perturb_tracks(old, [env], history, 0., 1)
        now = {**old, 'robot_node': old['robot_node'].clone(), 'spatial_edges': old['spatial_edges'].clone()}
        now['robot_node'][0, 0, 0] = 0.1
        now['spatial_edges'][0, 0, 0::2] = 2.
        delayed = perturb_tracks(now, [env], history, 0., 1)
        np.testing.assert_allclose(delayed['spatial_edges'][0].numpy(), [[.9, 0., .9, 0.], [15., 15., 15., 15.]])
        self.assertEqual(now['spatial_edges'][0, 0, 0].item(), 2.)
