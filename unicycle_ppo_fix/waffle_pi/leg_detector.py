"""Geometric 2-D LiDAR person detector for sparse 360-degree scans, independent of ROS.

Designed for the TurtleBot3 Waffle Pi scanner mounted at shin height (about 228 beams per revolution,
1.6 degrees apart), where a learned detector such as DR-SPAAM, trained on much denser scans, is not a
good fit. The method is deliberately simple and every threshold is a parameter to fit on a recording:

1. keep returns within [range_min, range_max] and convert them to points in the scan frame;
2. split the ordered points into clusters wherever neighbouring points jump apart by more than
   ``jump_base + jump_per_m * range`` (or a beam is missing), joining the two ends of a full revolution;
3. a cluster whose width (plus one beam footprint) lies in ``leg_width`` is a leg, one in ``pair_width``
   is two legs seen together; anything wider (walls, furniture) or narrower (chair legs, noise) is dropped;
4. legs closer than ``pair_distance`` are paired into one person at their midpoint, and an unpaired leg is
   a person when ``single_leg`` is set (one leg is often hidden at this resolution);
5. each centre is pushed ``surface_offset`` away from the sensor, since the scan sees the front surface.

Output detections are (x, y) in the scan frame. This is not a certified safety sensor.
"""
from dataclasses import asdict, dataclass
import math

import numpy as np


@dataclass
class LegDetectorParams:
    range_min: float = 0.15
    range_max: float = 3.0
    jump_base: float = 0.10
    jump_per_m: float = 0.03
    leg_width: tuple = (0.07, 0.30)
    pair_width: tuple = (0.30, 0.60)
    pair_distance: float = 0.50
    single_leg: bool = True
    surface_offset: float = 0.05

    def as_dict(self):
        return asdict(self)


def detect_people(ranges, angle_min, angle_increment, params=None, sensor_range=(0., math.inf)):
    """Person centres [n, 2] in the scan frame from one LaserScan's ranges."""
    p = params or LegDetectorParams()
    ranges = np.asarray(ranges, dtype=float)
    angles = angle_min + angle_increment * np.arange(len(ranges))
    lo, hi = max(p.range_min, sensor_range[0]), min(p.range_max, sensor_range[1])
    valid = np.isfinite(ranges) & (ranges >= lo) & (ranges <= hi)
    if not valid.any():
        return np.empty((0, 2))
    finite = np.where(valid, ranges, 0.)
    points = np.stack((finite * np.cos(angles), finite * np.sin(angles)), axis=1)
    full_turn = abs(abs(angle_increment) * len(ranges) - 2 * math.pi) <= 1.5 * abs(angle_increment)

    clusters, current = [], []
    for i in range(len(ranges)):
        if not valid[i]:
            if current:
                clusters.append(current)
            current = []
            continue
        if current and np.linalg.norm(points[i] - points[current[-1]]) > p.jump_base + p.jump_per_m * ranges[i]:
            clusters.append(current)
            current = []
        current.append(i)
    if current:
        clusters.append(current)
    if full_turn and len(clusters) > 1 and clusters[0][0] == 0 and clusters[-1][-1] == len(ranges) - 1:
        first, last = clusters[0][0], clusters[-1][-1]
        if np.linalg.norm(points[first] - points[last]) <= p.jump_base + p.jump_per_m * ranges[first]:
            clusters[0] = clusters.pop() + clusters[0]

    legs, people = [], []
    for c in clusters:
        pts = points[c]
        footprint = float(np.mean(ranges[c])) * abs(angle_increment)
        width = float(np.linalg.norm(pts[-1] - pts[0])) + footprint
        centre = pts.mean(axis=0)
        if p.leg_width[0] <= width < p.leg_width[1]:
            legs.append(centre)
        elif p.pair_width[0] <= width <= p.pair_width[1]:
            people.append(centre)

    used = set()
    for i in range(len(legs)):
        if i in used:
            continue
        best, best_distance = None, p.pair_distance
        for j in range(i + 1, len(legs)):
            if j not in used:
                distance = np.linalg.norm(legs[i] - legs[j])
                if distance <= best_distance:
                    best, best_distance = j, distance
        if best is not None:
            used.update((i, best))
            people.append((legs[i] + legs[best]) / 2)
        elif p.single_leg:
            used.add(i)
            people.append(legs[i])

    if not people:
        return np.empty((0, 2))
    people = np.asarray(people, dtype=float)
    distance = np.linalg.norm(people, axis=1, keepdims=True)
    return people + p.surface_offset * people / np.maximum(distance, 1e-9)


def scan_points(ranges, angle_min, angle_increment, range_min=0., range_max=math.inf):
    """All valid returns of a scan as points [n, 2] in the scan frame."""
    ranges = np.asarray(ranges, dtype=float)
    angles = angle_min + angle_increment * np.arange(len(ranges))
    valid = np.isfinite(ranges) & (ranges > range_min) & (ranges <= range_max)
    return np.stack((ranges[valid] * np.cos(angles[valid]), ranges[valid] * np.sin(angles[valid])), axis=1)


class BackgroundMap:
    """Static surfaces of a room, learned while it is empty; detections near them are ignored.

    Points are stored on a ``cell`` grid in a fixed frame (odometry). ``near`` reports whether a point lies
    within ``radius`` of any stored point. Learn it with nobody in the area: a person standing there while
    it is learned becomes background.
    """

    def __init__(self, cell=0.05, radius=0.25):
        self.cell, self.radius = cell, radius
        self.cells = set()

    def add(self, points):
        for x, y in np.asarray(points, dtype=float).reshape(-1, 2):
            self.cells.add((int(math.floor(x / self.cell)), int(math.floor(y / self.cell))))

    def near(self, points):
        points = np.asarray(points, dtype=float).reshape(-1, 2)
        reach = int(math.ceil(self.radius / self.cell))
        out = np.zeros(len(points), bool)
        for k, (x, y) in enumerate(points):
            cx, cy = int(math.floor(x / self.cell)), int(math.floor(y / self.cell))
            out[k] = any((cx + i, cy + j) in self.cells
                         and math.hypot((cx + i + 0.5) * self.cell - x, (cy + j + 0.5) * self.cell - y)
                         <= self.radius + self.cell
                         for i in range(-reach, reach + 1) for j in range(-reach, reach + 1))
        return out

    def save(self, path):
        import json
        with open(path, 'w') as handle:
            json.dump({'cell': self.cell, 'radius': self.radius, 'cells': sorted(self.cells)}, handle)

    @classmethod
    def load(cls, path):
        import json
        with open(path) as handle:
            data = json.load(handle)
        background = cls(data['cell'], data['radius'])
        background.cells = {tuple(c) for c in data['cells']}
        return background


def raycast(circles=(), segments=(), beams=228, angle_min=0., range_max=3.5):
    """Synthetic scan for tests: circles (x, y, r) and segments ((x1, y1), (x2, y2)); inf where nothing is hit."""
    angles = angle_min + 2 * math.pi / beams * np.arange(beams)
    ranges = np.full(beams, np.inf)
    for k, a in enumerate(angles):
        d = np.array([math.cos(a), math.sin(a)])
        for x, y, r in circles:
            c = np.array([x, y])
            b = d @ c
            disc = b * b - (c @ c - r * r)
            if disc >= 0 and b - math.sqrt(disc) > 0:
                ranges[k] = min(ranges[k], b - math.sqrt(disc))
        for (x1, y1), (x2, y2) in segments:
            e = np.array([x2 - x1, y2 - y1])
            m = np.array([[d[0], -e[0]], [d[1], -e[1]]])
            if abs(np.linalg.det(m)) < 1e-12:
                continue
            t, s = np.linalg.solve(m, [x1, y1])
            if t > 0 and 0 <= s <= 1:
                ranges[k] = min(ranges[k], t)
    ranges[ranges > range_max] = np.inf
    return ranges, angle_min, 2 * math.pi / beams


def person_legs(x, y, heading=0., spread=0.20, radius=0.06):
    """Two leg circles for a person centred at (x, y), legs side by side across the heading."""
    nx, ny = -math.sin(heading), math.cos(heading)
    h = spread / 2
    return [(x + h * nx, y + h * ny, radius), (x - h * nx, y - h * ny, radius)]
