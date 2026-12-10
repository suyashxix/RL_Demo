"""Simulated LiDAR person detection and tracking used to stress the native-unicycle controllers."""
import unittest
from types import SimpleNamespace

import numpy as np

from scripts.unicycle.perception import LanePerception, LidarPersonModel


def quiet(**overrides):
    """Deterministic detector: certain detection in range, no noise, no false positives or clutter."""
    params = dict(noise_base=0., noise_per_m=0., false_rate=0., clutter_mean=0., min_beams=0., full_beams=1e-9)
    params.update(overrides)
    return LidarPersonModel(**params)


def scene(people, time=0., seed=1):
    humans = [SimpleNamespace(px=x, py=y, radius=0.3) for x, y in people]
    return SimpleNamespace(humans=humans, robot=SimpleNamespace(px=0., py=0.), global_time=time, rand_seed=seed)


class DetectorTests(unittest.TestCase):
    def test_range_limits(self):
        model, rng = quiet(), np.random.default_rng(0)
        people = np.array([[1., 0., .3], [0., -3.5, .3], [0.1, 0.1, .3]])   # in range, too far, inside range_min
        np.testing.assert_allclose(model.detect(np.zeros(2), people, np.empty((0, 2)), rng), [[1., 0.]])

    def test_nearer_person_occludes_one_directly_behind(self):
        model, rng = quiet(min_beams=1.), np.random.default_rng(0)
        people = np.array([[1., 0., .3], [2.5, 0., .3]])
        np.testing.assert_allclose(model.detect(np.zeros(2), people, np.empty((0, 2)), rng), [[1., 0.]])
        people[1] = [0., 2.5, .3]                                           # moved out of the shadow
        self.assertEqual(len(model.detect(np.zeros(2), people, np.empty((0, 2)), rng)), 2)

    def test_side_by_side_people_merge(self):
        model, rng = quiet(min_beams=0.), np.random.default_rng(0)
        detections = model.detect(np.zeros(2), np.array([[1.5, .2, .3], [1.5, -.2, .3]]), np.empty((0, 2)), rng)
        np.testing.assert_allclose(detections, [[1.5, 0.]], atol=1e-9)

    def test_detection_probability_falls_with_range(self):
        model = LidarPersonModel(false_rate=0., clutter_mean=0.)
        rng = np.random.default_rng(3)
        rate = {d: np.mean([len(model.detect(np.zeros(2), np.array([[d, 0., .3]]), np.empty((0, 2)), rng)) > 0
                            for _ in range(400)]) for d in (1., 2.5, 2.9)}
        self.assertEqual(rate[1.], 1.)
        self.assertLess(rate[2.9], rate[2.5])
        self.assertGreater(rate[2.9], 0.)


class TrackingTests(unittest.TestCase):
    def run_track(self, velocity, model=None, seconds=3.):
        lane = LanePerception(model or LidarPersonModel(false_rate=0., clutter_mean=0.))
        env = scene([(1.2, -0.6)], seed=4)
        lane.reset(env)
        for k in range(int(seconds / .25) + 1):
            env.global_time = k * .25
            env.humans[0].px, env.humans[0].py = 1.2 + velocity[0] * k * .25, -0.6 + velocity[1] * k * .25
            now = lane.advance(env)
        return lane.tracks(now), env

    def test_walking_person_velocity_and_standing_person_stillness(self):
        (ids, position, velocity), env = self.run_track((0., 0.5))
        self.assertEqual(len(ids), 1)
        np.testing.assert_allclose(velocity[0], [0., .5], atol=.15)
        np.testing.assert_allclose(position[0], [env.humans[0].px, env.humans[0].py], atol=.15)
        (_, _, still), _ = self.run_track((0., 0.))
        self.assertLess(np.linalg.norm(still[0]), .15)

    def test_reproducible_per_episode_seed(self):
        first, _ = self.run_track((.3, .1))
        second, _ = self.run_track((.3, .1))
        for a, b in zip(first, second):
            np.testing.assert_array_equal(a, b)

    def test_single_detection_is_not_confirmed(self):
        lane = LanePerception(LidarPersonModel(false_rate=0., clutter_mean=0.))
        env = scene([(1., 0.)])
        lane.reset(env)
        ids, _, _ = lane.tracks(lane.advance(env))
        self.assertEqual(len(ids), 0)


if __name__ == '__main__':
    unittest.main()
