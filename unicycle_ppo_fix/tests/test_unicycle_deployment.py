import math
import unittest

import numpy as np

from scripts.unicycle.deployment import WafflePolicyIO
from tests.test_unicycle_env import HAVE_SIM, make


class DeploymentTests(unittest.TestCase):
    @unittest.skipUnless(HAVE_SIM, 'gym/rvo2 not installed')
    def test_simulator_empty_observation_parity(self):
        env = make(stage='D', overrides={'unicycle.parked_humans': True})
        sim = env.reset()
        r = env.robot
        obs = WafflePolicyIO().observe((r.px, r.py, r.theta), (r.gx, r.gy), (0., 0.), [])
        for name, sample in obs.items():
            np.testing.assert_allclose(sample, np.asarray(sim[name]).reshape(sample.shape), atol=1e-6)

    def test_world_axes_prediction_and_body_velocity(self):
        adapter = WafflePolicyIO()
        obs = adapter.observe((1., 2., math.pi / 2), (2., 3.), (0.2, 0.3), [(1., 3., 0.4, 0.)])
        np.testing.assert_allclose(obs['temporal_edges'], [[0., 0.2]], atol=1e-6)
        np.testing.assert_allclose(obs['spatial_edges'][0, :4], [0., 1., 0.1, 1.])
        np.testing.assert_array_equal(obs['spatial_edges'][1:], np.full((4, 12), 15.))
        self.assertEqual(obs['detected_human_num'].item(), 1)

    def test_command_units_and_reset(self):
        adapter = WafflePolicyIO()
        obs = adapter.observe((0., 0., 0.), (2., 0.), (0., 0.), [])
        command, intervened = adapter.select_command([7., -0.5], obs)
        np.testing.assert_allclose(command, [0.11, -0.91])
        self.assertFalse(intervened)
        adapter.reset()
        self.assertEqual(adapter.command.v_cmd, 0.)
        self.assertTrue(all(pair == (0., 0.) for pair in adapter.actuator.queue))
