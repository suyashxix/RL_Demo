"""Replay recorded Meridian scan/odometry samples through original CrowdNav PPO offline.

This tool has no relay socket or command path. It is useful while the robot tunnel is
unavailable and for reviewing policy/tracker behavior before an approved movement test.
"""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
import statistics
import time

import numpy as np

from crowdnav_unicycle_shadow import (
    CHECKPOINT_REL, ORIGINAL_DEFAULT, OriginalRuntime, clearance_issue,
    snapshot_issue, write_trajectory_svg,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="JSONL containing sample rows with scan and odom snapshots")
    parser.add_argument("--original-root", type=Path, default=ORIGINAL_DEFAULT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--goal", type=float, nargs=2, metavar=("X", "Y"),
                        help="absolute odom-frame goal; defaults to the source log's goal")
    parser.add_argument("--via", type=float, nargs=2, action="append", metavar=("X", "Y"),
                        help="optional detour waypoint; repeat for a multi-point route")
    parser.add_argument("--via-radius", type=float, default=0.30,
                        help="distance at which each detour waypoint is considered reached")
    parser.add_argument("--frames", nargs=3, default=("base_scan", "odom", "base_footprint"),
                        metavar=("SCAN", "ODOM", "BASE"))
    parser.add_argument("--laser-yaw", type=float, default=0.0)
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    if not args.input.is_file():
        parser.error(f"input log not found: {args.input}")
    source_rows = [json.loads(line) for line in args.input.read_text(encoding="utf-8").splitlines() if line.strip()]
    goal = args.goal
    if goal is None:
        start = next((row for row in source_rows if row.get("kind") == "start" and row.get("goal")), None)
        if start is None:
            parser.error("source log has no goal; pass --goal X Y")
        goal = start["goal"]
    if (not all(math.isfinite(float(v)) for v in (*goal, args.laser_yaw)) or
            not math.isfinite(args.via_radius) or args.via_radius <= 0 or
            (args.via and any(not math.isfinite(float(v)) for point in args.via for v in point))):
        parser.error("goal, waypoints and laser yaw must be finite; via-radius must be positive")

    checkpoint = args.checkpoint or (args.original_root / CHECKPOINT_REL)
    runtime = OriginalRuntime(args.original_root, checkpoint)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if args.log.exists():
        parser.error(f"output log already exists: {args.log}")
    trajectory, distances, raw_minima, latencies = [], [], [], []
    via_index = 0
    shield_count = clamp_count = accepted = 0
    issues = Counter()
    last_scan = last_odom = -1
    t0 = time.monotonic()
    with args.log.open("x", encoding="utf-8") as output:
        def record(row):
            row["unix_time"] = time.time()
            output.write(json.dumps(row, allow_nan=False) + "\n")
            output.flush()
        record({"kind": "start", "mode": "offline_replay_no_relay_or_motion",
                "source": str(args.input), "checkpoint": str(checkpoint),
                "checkpoint_sha256": runtime.digest, "goal": goal, "via": args.via,
                "via_radius_m": args.via_radius if args.via else None, "frames": args.frames,
                "laser_yaw": args.laser_yaw, "period_s": 0.25,
                "max_linear_m_s": 0.05, "max_angular_rad_s": 0.30})
        print(f"STRICT_LOAD_OK {runtime.digest}", flush=True)
        for source in source_rows:
            if source.get("kind") != "sample" or not isinstance(source.get("snapshot"), dict):
                continue
            row = {"kind": "sample", "source_unix_time": source.get("unix_time"),
                   "round_trip_s": source.get("round_trip_s"), "snapshot": source["snapshot"],
                   "relay_motion_ready": source.get("relay_motion_ready")}
            snap = source["snapshot"]
            rtt = source.get("round_trip_s", 0.0)
            issue = snapshot_issue(snap, float(rtt or 0.0), last_scan, last_odom)
            if not issue:
                scan, odom = snap["scan"], snap["odom"]
                last_scan, last_odom = int(scan["stamp_ns"]), int(odom["stamp_ns"])
                if [scan.get("frame"), odom.get("frame"), odom.get("child")] != list(args.frames):
                    issue = "frame_mismatch"
                else:
                    values = [math.nan if v is None else float(v) for v in scan.get("ranges", [])]
                    issue = clearance_issue(values, scan.get("range_min", math.nan),
                                            scan.get("range_max", math.nan), scan.get("increment", math.nan),
                                            scan.get("angle_min", math.nan),
                                            angle_max=scan.get("angle_max", math.nan))
                if not issue:
                    begin = time.perf_counter()
                    try:
                        if args.via and via_index < len(args.via):
                            if math.dist(odom["xy"], args.via[via_index]) <= args.via_radius:
                                via_index += 1
                                runtime.reset_policy_state()
                                row["waypoint_reached_index"] = via_index
                        route_complete = via_index >= len(args.via or [])
                        active_goal = tuple(goal if route_complete else args.via[via_index])
                        prediction = runtime.predict(scan, odom, active_goal, args.laser_yaw)
                        row.update(prediction)
                        row["active_target_xy"] = list(active_goal)
                        row["waypoint_stage"] = "final_goal" if route_complete else "detour_waypoint"
                        row["waypoints_reached"] = via_index
                        row["distance_to_final_goal_m"] = math.dist(odom["xy"], goal)
                        row["inference_s"] = time.perf_counter() - begin
                        latencies.append(row["inference_s"])
                        trajectory.append(prediction["pose"])
                        distances.append(row["distance_to_final_goal_m"])
                        if prediction["shield_intervened"]:
                            shield_count += 1
                        if prediction["hardware_clamp_applied"]:
                            clamp_count += 1
                        valid = [float(v) for v in scan["ranges"] if v is not None
                                 and math.isfinite(float(v))
                                 and scan["range_min"] <= float(v) <= scan["range_max"]]
                        if valid:
                            raw_minima.append(min(valid))
                        accepted += 1
                    except (TypeError, ValueError, RuntimeError) as exc:
                        issue = f"inference_error:{exc}"
                        runtime.reset()
            if issue:
                issues[issue] += 1
                if not issue.startswith("duplicate"):
                    runtime.reset()
            row["issue"] = issue
            row["executed_twist"] = None
            record(row)
        plot = write_trajectory_svg(args.log.with_suffix(".trajectory.svg"), trajectory, goal)
        path_length = sum(math.dist(a[:2], b[:2]) for a, b in zip(trajectory, trajectory[1:]))
        end = {"kind": "end", "reason": "replay_complete", "accepted": accepted,
               "issues": dict(issues), "inference_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
               "goal_distance_start_m": distances[0] if distances else None,
               "goal_distance_end_m": distances[-1] if distances else None,
               "goal_progress_m": distances[0] - distances[-1] if distances else None,
               "waypoints_reached": via_index, "all_waypoints_reached": via_index >= len(args.via or []),
               "odometry_path_length_m": path_length if trajectory else None,
               "minimum_raw_lidar_range_m": min(raw_minima) if raw_minima else None,
               "shield_interventions": shield_count, "hardware_cap_events": clamp_count,
               "collision_count": None, "collision_observability": "not exposed by source relay",
               "trajectory_plot": plot, "replay_wall_time_s": time.monotonic() - t0}
        record(end)
        print(json.dumps(end, allow_nan=False), flush=True)
    return 0 if accepted else 1


if __name__ == "__main__":
    raise SystemExit(main())
