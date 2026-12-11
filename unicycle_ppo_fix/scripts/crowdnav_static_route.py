"""LiDAR-only grid route planning for the CrowdNav static-obstacle demo mode.

This module plans in the robot's local goal-aligned frame and returns odom-frame
waypoints. It does not send commands or alter any robot-side safety limits.
"""
from __future__ import annotations

import heapq
import math

import numpy as np

from pv_hardware_guard import CLEARANCE


class StaticRoutePlanner:
    GRID_RESOLUTION = 0.10
    LATERAL_LIMIT = 1.80
    END_MARGIN = 0.30
    # Keep a modest planning margin above the relay's hard stop line. This
    # reduces nuisance disarms from a route grazing the exact guard edge; the
    # robot-side clearance gate remains authoritative and unchanged.
    PATH_CLEARANCE = CLEARANCE + 0.10
    PLANNING_CLEARANCE = CLEARANCE + 0.10

    def __init__(self, goal):
        self.goal = np.asarray(goal, dtype=float)
        self.waypoints = None
        self.index = 0
        self.min_clearance = None

    def plan(self, pose, scan, laser_yaw):
        origin = np.asarray(pose[:2], dtype=float)
        direction = self.goal - origin
        length = float(np.linalg.norm(direction))
        if not math.isfinite(length) or length <= 0.08:
            raise ValueError("static_route_goal_too_close")
        forward = direction / length
        left = np.array([-forward[1], forward[0]])
        basis = np.column_stack((forward, left))

        ranges = np.asarray(scan.get("ranges", []), dtype=float)
        if ranges.ndim != 1 or len(ranges) < 24:
            raise ValueError("static_route_scan_too_short")
        increment = float(scan["increment"])
        angle_min = float(scan["angle_min"])
        if increment <= 0 or not all(map(math.isfinite, (increment, angle_min, laser_yaw))):
            raise ValueError("static_route_scan_geometry_invalid")
        angles = pose[2] + laser_yaw + angle_min + np.arange(len(ranges)) * increment
        valid = (np.isfinite(ranges) & (ranges >= max(0.08, float(scan["range_min"])))
                 & (ranges <= min(float(scan["range_max"]), length + self.LATERAL_LIMIT)))
        if not np.any(valid):
            raise ValueError("static_route_no_valid_returns")

        sensor_offset = -0.064 * np.array([math.cos(pose[2]), math.sin(pose[2])])
        local_points = (np.column_stack((np.cos(angles[valid]), np.sin(angles[valid])))
                        * ranges[valid, None] + sensor_offset)
        points = local_points @ basis
        relevant = ((points[:, 0] >= -self.END_MARGIN - self.PATH_CLEARANCE)
                    & (points[:, 0] <= length + self.END_MARGIN + self.PATH_CLEARANCE)
                    & (np.abs(points[:, 1]) <= self.LATERAL_LIMIT + self.PATH_CLEARANCE))
        points = points[relevant]

        resolution = self.GRID_RESOLUTION
        u_min, u_max = -self.END_MARGIN, length + self.END_MARGIN
        v_min, v_max = -self.LATERAL_LIMIT, self.LATERAL_LIMIT
        u_values = np.arange(u_min, u_max + resolution * 0.5, resolution)
        v_values = np.arange(v_min, v_max + resolution * 0.5, resolution)
        grid_u, grid_v = np.meshgrid(u_values, v_values, indexing="ij")
        occupied = np.zeros(grid_u.shape, dtype=bool)
        inflation_sq = self.PLANNING_CLEARANCE ** 2
        for point in points:
            occupied |= ((grid_u - point[0]) ** 2 + (grid_v - point[1]) ** 2 <= inflation_sq)

        start = (int(round((0.0 - u_min) / resolution)),
                 int(round((0.0 - v_min) / resolution)))
        goal = (int(round((length - u_min) / resolution)),
                int(round((0.0 - v_min) / resolution)))
        if occupied[start]:
            raise ValueError("static_route_start_inside_clearance")
        if occupied[goal]:
            raise ValueError("static_route_goal_inside_clearance")

        cells = self._astar(occupied, start, goal, resolution)
        local_path = [np.array([u_values[i], v_values[j]]) for i, j in cells]
        local_path[0] = np.array([0.0, 0.0])
        local_path[-1] = np.array([length, 0.0])
        local_path = self._smooth(local_path, points, self.PLANNING_CLEARANCE)
        self.waypoints = np.asarray([origin + point @ basis.T for point in local_path[1:]])
        self.index = 0
        clearances = [self._segment_clearance(points, a, b)
                      for a, b in zip(local_path, local_path[1:])]
        self.min_clearance = min(clearances) if clearances else math.inf

    def target(self, pose, waypoint_radius):
        if self.waypoints is None:
            raise RuntimeError("static_route_not_planned")
        advanced = False
        while (self.index < len(self.waypoints) - 1
               and np.linalg.norm(self.waypoints[self.index] - np.asarray(pose[:2])) <= waypoint_radius):
            self.index += 1
            advanced = True
        target = self.waypoints[self.index]
        return target.tolist(), self.index >= len(self.waypoints) - 1, advanced

    @staticmethod
    def _astar(occupied, start, goal, resolution):
        directions = ((1, 0), (0, 1), (-1, 0), (0, -1),
                      (1, 1), (-1, 1), (-1, -1), (1, -1))
        frontier = [(0.0, start)]
        cost = {start: 0.0}
        parent = {}
        while frontier:
            _, current = heapq.heappop(frontier)
            if current == goal:
                break
            for di, dj in directions:
                nxt = (current[0] + di, current[1] + dj)
                if (nxt[0] < 0 or nxt[1] < 0 or nxt[0] >= occupied.shape[0]
                        or nxt[1] >= occupied.shape[1] or occupied[nxt]):
                    continue
                if di and dj and (occupied[current[0] + di, current[1]]
                                  or occupied[current[0], current[1] + dj]):
                    continue
                step = resolution * (math.sqrt(2.0) if di and dj else 1.0)
                new_cost = cost[current] + step
                if new_cost >= cost.get(nxt, math.inf):
                    continue
                cost[nxt] = new_cost
                parent[nxt] = current
                heuristic = resolution * math.hypot(goal[0] - nxt[0], goal[1] - nxt[1])
                heapq.heappush(frontier, (new_cost + heuristic, nxt))
        if goal not in cost:
            raise ValueError("static_route_no_clear_path")
        path = [goal]
        while path[-1] != start:
            path.append(parent[path[-1]])
        return list(reversed(path))

    @staticmethod
    def _segment_clearance(points, start, end):
        segment = end - start
        length_sq = float(segment @ segment)
        if length_sq <= 1e-12:
            return float(np.linalg.norm(points - start, axis=1).min()) if len(points) else math.inf
        fraction = np.clip((points - start) @ segment / length_sq, 0.0, 1.0)
        nearest = start + fraction[:, None] * segment
        return float(np.linalg.norm(points - nearest, axis=1).min()) if len(points) else math.inf

    @classmethod
    def _smooth(cls, path, points, clearance):
        if len(path) <= 2:
            return path
        result = [path[0]]
        index = 0
        while index < len(path) - 1:
            selected = None
            for candidate in range(len(path) - 1, index, -1):
                if cls._segment_clearance(points, path[index], path[candidate]) >= clearance:
                    selected = candidate
                    break
            if selected is None:
                raise ValueError("static_route_smoothing_blocked")
            result.append(path[selected])
            index = selected
        return result
