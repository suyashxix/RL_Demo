"""Offline kinematic replay of CrowdNav PPO with ray-cast static circles.

This simulator has no relay socket or robot command path. It runs the original
PPO/tracker/shield adapter against generated 360-degree scans, integrates the
capped unicycle command, and applies the existing raw-scan clearance gate.
Obstacle circles are rough scene geometry, not a substitute for measured maps.
"""
from __future__ import annotations

import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np

from crowdnav_unicycle_shadow import (
    CHECKPOINT_REL,
    ORIGINAL_DEFAULT,
    LASER_X_IN_BASE,
    OriginalRuntime,
    StaticRoutePlanner,
    clearance_issue,
    quaternion_yaw,
    write_trajectory_svg,
)


def ray_circle_range(ox, oy, dx, dy, circle):
    cx, cy, radius = circle
    qx, qy = cx - ox, cy - oy
    along = qx * dx + qy * dy
    discriminant = along * along - (qx * qx + qy * qy - radius * radius)
    if discriminant < 0.0:
        return None
    distance = along - math.sqrt(discriminant)
    if distance < 0.0:
        distance = along + math.sqrt(discriminant)
    return distance if distance >= 0.0 else None


def circle_collision(x, y, circle, robot_radius):
    return math.hypot(x - circle[0], y - circle[1]) <= robot_radius + circle[2]


def load_first_snapshot(path):
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("kind") == "sample" and isinstance(row.get("snapshot"), dict):
            snap = row["snapshot"]
            if isinstance(snap.get("scan"), dict) and isinstance(snap.get("odom"), dict):
                return snap
    raise ValueError(f"no sample scan/odometry snapshot found in {path}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input-log", type=Path, required=True,
                        help="source JSONL containing sample rows with scan and odometry")
    parser.add_argument("--original-root", type=Path, default=ORIGINAL_DEFAULT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--obstacle", type=float, nargs=3, action="append", default=[],
                        metavar=("X", "Y", "RADIUS"),
                        help="static circle center/radius in odom; repeat for multiple circles")
    parser.add_argument("--frames", nargs=3, default=("base_scan", "odom", "base_footprint"),
                        metavar=("SCAN", "ODOM", "BASE"))
    parser.add_argument("--laser-yaw", type=float, default=0.0)
    parser.add_argument("--seconds", type=float, default=120.0)
    parser.add_argument("--goal-radius", type=float, default=0.10)
    parser.add_argument("--robot-radius", type=float, default=0.25)
    parser.add_argument("--background-range", type=float, default=9.0)
    parser.add_argument("--static-detour", action="store_true",
                        help="plan and follow a route from each generated LiDAR scene")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()

    if not args.input_log.is_file():
        parser.error(f"input log not found: {args.input_log}")
    scalars = [*args.goal, args.laser_yaw, args.seconds, args.goal_radius,
               args.robot_radius, args.background_range]
    if not all(math.isfinite(float(v)) for v in scalars):
        parser.error("goal, geometry, and duration values must be finite")
    if args.seconds <= 0 or args.goal_radius <= 0 or args.robot_radius <= 0:
        parser.error("seconds, goal radius, and robot radius must be positive")
    if args.background_range <= 0:
        parser.error("background range must be positive")
    circles = [tuple(map(float, circle)) for circle in args.obstacle]
    if any(not all(math.isfinite(v) for v in circle) or circle[2] <= 0 for circle in circles):
        parser.error("each obstacle needs finite x/y and a positive radius")

    snapshot = load_first_snapshot(args.input_log)
    scan0, odom0 = snapshot["scan"], snapshot["odom"]
    if [scan0.get("frame"), odom0.get("frame"), odom0.get("child")] != list(args.frames):
        parser.error("source snapshot frames do not match --frames")
    ranges0 = scan0.get("ranges", [])
    if len(ranges0) < 24:
        parser.error("source scan has too few rays")
    angle_min, increment = float(scan0["angle_min"]), float(scan0["increment"])
    if increment <= 0 or not all(map(math.isfinite, (angle_min, increment))):
        parser.error("invalid source scan angle geometry")

    checkpoint = args.checkpoint or (args.original_root / CHECKPOINT_REL)
    runtime = OriginalRuntime(args.original_root, checkpoint)
    x, y = map(float, odom0["xy"])
    yaw = quaternion_yaw(odom0["q"])
    v = w = 0.0
    goal = tuple(map(float, args.goal))
    dt = float(runtime.io.command.dt)
    timestamp = int(scan0["stamp_ns"])
    steps = max(1, int(math.ceil(args.seconds / dt)))
    trajectory = [[x, y]]
    rows = []
    distances = []
    inference_times = []
    min_range = math.inf
    shield_count = cap_count = collision_count = 0
    issue = None
    reason = "duration_elapsed"
    start_distance = math.dist((x, y), goal)
    route_planner = StaticRoutePlanner(goal) if args.static_detour else None
    route_waypoints = None
    route_index = 0
    start = time.perf_counter()

    args.log.parent.mkdir(parents=True, exist_ok=True)
    if args.log.exists():
        parser.error(f"output log already exists: {args.log}")

    with args.log.open("x", encoding="utf-8") as output:
        output.write(json.dumps({
            "kind": "start", "mode": "offline_kinematic_circle_ray_cast_no_robot_io",
            "input_log": str(args.input_log), "checkpoint": str(checkpoint),
            "checkpoint_sha256": runtime.digest, "goal": goal,
            "obstacles_center_radius_xy_m": circles, "robot_radius_m": args.robot_radius,
            "laser_x_in_base_m": LASER_X_IN_BASE, "laser_yaw_rad": args.laser_yaw,
            "background_range_m": args.background_range, "dt_s": dt,
            "limits": [0.05, 0.30], "guard": "existing clearance_issue",
            "static_detour": args.static_detour,
        }) + "\n")
        print(f"STRICT_LOAD_OK {runtime.digest}", flush=True)

        for step in range(steps):
            sensor_x = x + math.cos(yaw) * LASER_X_IN_BASE
            sensor_y = y + math.sin(yaw) * LASER_X_IN_BASE
            ranges = []
            for index in range(len(ranges0)):
                angle = yaw + angle_min + index * increment + args.laser_yaw
                candidates = [ray_circle_range(sensor_x, sensor_y, math.cos(angle),
                                               math.sin(angle), circle) for circle in circles]
                candidates = [distance for distance in candidates if distance is not None]
                distance = min([args.background_range, *candidates])
                ranges.append(distance)
                min_range = min(min_range, distance)

            issue = clearance_issue(ranges, scan0["range_min"], scan0["range_max"],
                                    increment, angle_min,
                                    angle_max=scan0.get("angle_max"))
            if issue:
                reason = f"scan_guard_stop:{issue}"
                break

            timestamp += int(dt * 1e9)
            scan = dict(scan0, ranges=ranges, stamp_ns=timestamp)
            if route_planner is not None and route_waypoints is None:
                route_planner.plan((x, y, yaw), scan, args.laser_yaw)
                route_waypoints = route_planner.waypoints.tolist()
                output.write(json.dumps({
                    "kind": "planned_route", "waypoints_xy": route_waypoints,
                    "minimum_lidar_clearance_m": route_planner.min_clearance,
                }, allow_nan=False) + "\n")
            if route_waypoints is not None:
                if (route_index < len(route_waypoints) - 1
                        and math.dist((x, y), route_waypoints[route_index]) <= 0.12):
                    route_index += 1
                    runtime.reset_policy_state()
                active_goal = tuple(route_waypoints[route_index])
            else:
                active_goal = goal
            odom = {
                "stamp_ns": timestamp, "frame": args.frames[1], "child": args.frames[2],
                "xy": [x, y],
                "q": [0.0, 0.0, math.sin(yaw / 2.0), math.cos(yaw / 2.0)],
                "velocity": [v, w], "age": 0.0, "header_age_at_receive": 0.0,
            }
            tick = time.perf_counter()
            prediction = runtime.predict(scan, odom, active_goal, args.laser_yaw,
                                         route_follow=bool(args.static_detour),
                                         static_obstacles_planned=bool(args.static_detour))
            infer_s = time.perf_counter() - tick
            inference_times.append(infer_s)
            distance_to_goal = float(prediction["goal_distance_m"])
            distances.append(distance_to_goal)
            shield_count += int(prediction["shield_intervened"])
            cap_count += int(prediction["hardware_clamp_applied"])
            row = {
                "step": step, "time_s": step * dt, "pose": prediction["pose"],
                "goal_distance_m": distance_to_goal,
                "goal_heading_rad": prediction["goal_heading_rad"],
                "active_target_xy": active_goal,
                "route_waypoint_index": route_index if route_waypoints is not None else None,
                "detections": len(prediction["detections_odom"]),
                "tracks": len(prediction["tracks_odom_vxy"]),
                "raw_action": prediction["action_normalized_delta_v_yaw"],
                "proposed_twist": prediction["proposed_twist"],
                "shield_intervened": prediction["shield_intervened"],
                "inference_s": infer_s,
            }
            rows.append(row)
            output.write(json.dumps(row, allow_nan=False) + "\n")

            if any(circle_collision(x, y, circle, args.robot_radius) for circle in circles):
                reason = "collision_at_start"
                collision_count += 1
                break
            next_v, next_w = map(float, prediction["proposed_twist"])
            mid_yaw = yaw + next_w * dt / 2.0
            nx = x + next_v * math.cos(mid_yaw) * dt
            ny = y + next_v * math.sin(mid_yaw) * dt
            nyaw = math.remainder(yaw + next_w * dt, math.tau)
            if any(circle_collision(nx, ny, circle, args.robot_radius) for circle in circles):
                collision_count += 1
                reason = "collision_during_step"
                x, y, yaw = nx, ny, nyaw
                trajectory.append([x, y])
                break
            x, y, yaw = nx, ny, nyaw
            v, w = next_v, next_w
            trajectory.append([x, y])
            if math.dist((x, y), goal) <= args.goal_radius:
                reason = "goal_radius"
                break

        plot = write_trajectory_svg(args.log.with_suffix(".trajectory.svg"), trajectory, goal)
        path_length = sum(math.dist(a, b) for a, b in zip(trajectory, trajectory[1:]))
        final_distance = math.dist((x, y), goal)
        summary = {
            "kind": "end", "reason": reason, "accepted": len(rows),
            "issues": ({issue: 1} if issue else {}),
            "goal_reached": reason == "goal_radius",
            "goal_distance_start_m": start_distance,
            "goal_distance_end_m": final_distance,
            "goal_progress_m": start_distance - final_distance,
            "path_length_m": path_length, "minimum_lidar_range_m": min_range if math.isfinite(min_range) else None,
            "collision_count": collision_count, "shield_interventions": shield_count,
            "hardware_cap_events": cap_count,
            "route_waypoints": route_waypoints,
            "route_min_clearance_m": route_planner.min_clearance if route_planner else None,
            "inference_p95_s": float(np.percentile(inference_times, 95)) if inference_times else None,
            "final_pose": [x, y, yaw], "trajectory_plot": str(plot),
            "compute_wall_s": time.perf_counter() - start,
        }
        output.write(json.dumps(summary, allow_nan=False) + "\n")
        output.flush()
    print(json.dumps(summary, allow_nan=False), flush=True)
    return 0 if rows else 1


if __name__ == "__main__":
    raise SystemExit(main())
