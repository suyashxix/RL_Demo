"""Geometric leg detector on synthetic scans with the Waffle Pi's measured beam geometry."""
import math
import unittest

import numpy as np

from waffle_pi.leg_detector import LegDetectorParams, detect_people, person_legs, raycast


def detect(circles=(), segments=(), angle_min=0., **params):
    ranges, a0, inc = raycast(circles, segments, angle_min=angle_min)
    return detect_people(ranges, a0, inc, LegDetectorParams(**params))


class LegDetectorTests(unittest.TestCase):
    def test_single_person_at_several_ranges_and_bearings(self):
        for distance in (0.8, 1.5, 2.2, 2.8):
            for bearing in (0.3, 2.0, -2.5):
                x, y = distance * math.cos(bearing), distance * math.sin(bearing)
                found = detect(person_legs(x, y, heading=bearing + 1.2))
                self.assertEqual(len(found), 1, (distance, bearing))
                self.assertLess(np.linalg.norm(found[0] - [x, y]), 0.12, (distance, bearing))

    def test_two_separate_people(self):
        found = detect(person_legs(1.5, 0.6) + person_legs(1.5, -0.6))
        self.assertEqual(len(found), 2)

    def test_walls_and_chair_legs_are_rejected(self):
        wall = [((2.0, -1.5), (2.0, 1.5)), ((-1.0, 1.8), (1.5, 1.8))]
        chair = [(1.0, -0.8, 0.012), (1.0, -0.4, 0.012), (-0.9, 0.3, 0.015)]
        self.assertEqual(len(detect(chair, wall)), 0)
        self.assertEqual(len(detect(person_legs(1.0, -1.0) + chair, wall)), 1)

    def test_beyond_range_and_wrap_around(self):
        self.assertEqual(len(detect(person_legs(3.4, 0.))), 0)
        # A person straddling the first and last beam of the revolution is found once.
        found = detect(person_legs(1.2, 0.), angle_min=-0.01)
        self.assertEqual(len(found), 1)
        self.assertLess(np.linalg.norm(found[0] - [1.2, 0.]), 0.12)

    def test_empty_scan(self):
        self.assertEqual(detect_people(np.full(228, np.inf), 0., 2 * math.pi / 228).shape, (0, 2))


if __name__ == '__main__':
    unittest.main()
