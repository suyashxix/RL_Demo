"""Run the original native-unicycle CrowdNav PPO against the Meridian laptop relay.

Default mode is shadow-only: it reads relay snapshots and writes proposed commands to
JSONL, without sending any motion command. ``--execute`` routes capped commands through
the existing Meridian relay and is reserved for separately approved supervised trials.
"""
from __future__ import annotations

import argparse
import copy
import hashlib
import importlib.util
import json
import math
from pathlib import Path
import socket
import sys
import threading
import time
import types

import numpy as np
import torch

WORKSPACE = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(WORKSPACE / "scripts"))
from pv_hardware_guard import clearance_issue
from crowdnav_static_route import StaticRoutePlanner

ORIGINAL_DEFAULT = Path(__file__).resolve().parents[1]
CHECKPOINT_REL = Path("unicycle_runs/demo_capped_v010_w05_s12/checkpoints/best_val.pt")
PERIOD_S = 0.25  # Native PPO/control tick from the checkpoint configuration.
MAX_AGE_S = 0.30
HW_MAX_LINEAR = 0.05
HW_MAX_ANGULAR = 0.30
LASER_X_IN_BASE = -0.064
CLUSTER_RANGE = 4.0
CLUSTER_MIN_POINTS = 3
TRACK_TTL_S = 1.0


def quaternion_yaw(q):
    x, y, z, w = map(float, q)
    norm = math.sqrt(x*x + y*y + z*z + w*w)
    if not math.isfinite(norm) or abs(norm - 1.0) > 0.01:
        raise ValueError("invalid odometry quaternion")
    x, y, z, w = (v / norm for v in (x, y, z, w))
    return math.atan2(2.0 * (w*z + x*y), 1.0 - 2.0 * (y*y + z*z))


def _linear_assignment(cost):
    """O(n^3) rectangular Hungarian fallback, used only if SciPy is unavailable."""
    a = np.asarray(cost, dtype=float)
    transposed = a.shape[0] > a.shape[1]
    if transposed:
        a = a.T
    n, m = a.shape
    u, v = np.zeros(n + 1), np.zeros(m + 1)
    p, way = np.zeros(m + 1, dtype=int), np.zeros(m + 1, dtype=int)
    for i in range(1, n + 1):
        p[0] = i
        j0 = 0
        minv = np.full(m + 1, np.inf)
        used = np.zeros(m + 1, dtype=bool)
        while True:
            used[j0] = True
            i0, delta, j1 = p[j0], np.inf, 0
            for j in range(1, m + 1):
                if not used[j]:
                    cur = a[i0 - 1, j - 1] - u[i0] - v[j]
                    if cur < minv[j]:
                        minv[j], way[j] = cur, j0
                    if minv[j] < delta:
                        delta, j1 = minv[j], j
            for j in range(m + 1):
                if used[j]:
                    u[p[j]] += delta
                    v[j] -= delta
                else:
                    minv[j] -= delta
            j0 = j1
            if p[j0] == 0:
                break
        while True:
            j1 = way[j0]
            p[j0] = p[j1]
            j0 = j1
            if j0 == 0:
                break
    rows, cols = [], []
    for j in range(1, m + 1):
        if p[j]:
            rows.append(p[j] - 1)
            cols.append(j - 1)
    if transposed:
        return np.asarray(cols), np.asarray(rows)
    return np.asarray(rows), np.asarray(cols)


def import_tracker(original_root):
    try:
        spec = importlib.util.spec_from_file_location("crowdnav_hardware_tracker", original_root / "waffle_pi/tracking.py")
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        return module.Tracker, "scipy"
    except ModuleNotFoundError as exc:
        if exc.name != "scipy":
            raise
    scipy = types.ModuleType("scipy")
    optimize = types.ModuleType("scipy.optimize")
    optimize.linear_sum_assignment = _linear_assignment
    scipy.optimize = optimize
    sys.modules.setdefault("scipy", scipy)
    sys.modules.setdefault("scipy.optimize", optimize)
    spec = importlib.util.spec_from_file_location("crowdnav_hardware_tracker", original_root / "waffle_pi/tracking.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.Tracker, "bundled_hungarian_fallback"


def scan_clusters(scan, pose, laser_yaw, max_range=CLUSTER_RANGE):
    """Return all short contiguous lidar clusters in odom coordinates; no background subtraction."""
    ranges = scan.get("ranges", [])
    amin, inc = float(scan["angle_min"]), float(scan["increment"])
    rmin, rmax = float(scan["range_min"]), min(float(scan["range_max"]), max_range)
    if len(ranges) < 24 or inc <= 0 or not all(map(math.isfinite, (amin, inc, rmin, rmax))):
        raise ValueError("invalid scan geometry for clustering")
    valid = [i for i, r in enumerate(ranges)
             if r is not None and math.isfinite(float(r)) and max(rmin, 0.08) <= float(r) <= rmax]
    if len(valid) < CLUSTER_MIN_POINTS:
        return []
    yaw = pose[2]
    c, s = math.cos(yaw), math.sin(yaw)
    points = {}
    for i in valid:
        r = float(ranges[i])
        a = amin + i * inc + laser_yaw
        bx, by = LASER_X_IN_BASE + r * math.cos(a), r * math.sin(a)
        points[i] = (pose[0] + c*bx - s*by, pose[1] + s*bx + c*by)

    groups, current, previous = [], [], None
    for i in valid:
        if previous is not None:
            p0, p1 = points[previous], points[i]
            gap = math.dist(p0, p1)
            expected = 2.0 * min(float(ranges[previous]), float(ranges[i])) * math.sin(inc / 2)
            if i != previous + 1 or gap > max(0.12, expected * 2.2):
                if len(current) >= CLUSTER_MIN_POINTS:
                    groups.append(current)
                current = []
        current.append(i)
        previous = i
    if len(current) >= CLUSTER_MIN_POINTS:
        groups.append(current)
    # Join the wrap-around cluster only when the measured endpoints are adjacent in space.
    if len(groups) > 1 and groups[0][0] == valid[0] and groups[-1][-1] == valid[-1]:
        p0, p1 = points[groups[-1][-1]], points[groups[0][0]]
        if math.dist(p0, p1) <= 0.25:
            groups[0] = groups[-1] + groups[0]
            groups.pop()

    detections = []
    for group in groups:
        xy = np.asarray([points[i] for i in group], dtype=float)
        # Large, long wall runs are not useful as agent slots; retain compact objects.
        extent = np.linalg.norm(xy.max(axis=0) - xy.min(axis=0))
        if len(group) > 32 or extent > 1.25:
            continue
        detections.append(xy.mean(axis=0))
    detections.sort(key=lambda p: math.hypot(p[0] - pose[0], p[1] - pose[1]))
    return [tuple(map(float, p)) for p in detections]


class OriginalRuntime:
    def __init__(self, original_root, checkpoint):
        original_root = Path(original_root).resolve()
        if not (original_root / "rl/networks/model.py").is_file():
            raise FileNotFoundError(f"not an original CrowdNav checkout: {original_root}")
        sys.path.insert(0, str(original_root))
        sys.path.insert(0, str(original_root / "scripts"))
        from arguments import get_args
        from crowd_nav.configs.config_unicycle import UnicycleConfig
        from rl.networks.model import Policy
        # Import the exact source deployment adapter and actuator without executing
        # crowd_sim/__init__.py, which registers Gym environments and is not needed
        # for inference-only use on the laptop.
        pkg_paths = {
            "crowd_sim": original_root / "crowd_sim",
            "crowd_sim.envs": original_root / "crowd_sim/envs",
            "crowd_sim.envs.utils": original_root / "crowd_sim/envs/utils",
        }
        for name, path in pkg_paths.items():
            if name not in sys.modules:
                module = types.ModuleType(name)
                module.__path__ = [str(path)]
                sys.modules[name] = module
        actuator_name = "crowd_sim.envs.utils.waffle_actuator"
        if actuator_name not in sys.modules:
            actuator_spec = importlib.util.spec_from_file_location(
                actuator_name, original_root / "crowd_sim/envs/utils/waffle_actuator.py")
            actuator_module = importlib.util.module_from_spec(actuator_spec)
            sys.modules[actuator_name] = actuator_module
            actuator_spec.loader.exec_module(actuator_module)
        from unicycle.deployment import WafflePolicyIO

        meta_path = checkpoint.parent.parent / "run.json"
        if not meta_path.is_file():
            raise FileNotFoundError(f"checkpoint run.json not found beside {checkpoint}")
        meta = json.loads(meta_path.read_text(encoding="utf-8"))
        cfg_data = meta["config"]
        overrides = {f"{section}.{key}": value
                     for section in ("env", "sim", "robot", "unicycle")
                     for key, value in cfg_data.get(section, {}).items()}
        args = get_args(["--env-name", meta.get("env_name", "CrowdSimPred-v0"), "--no-cuda"])
        for key, value in meta.get("algo", {}).items():
            setattr(args, key, value)
        args.seq_length = int(meta.get("cli", {}).get("num_steps", 30))
        args.num_processes = 1
        args.num_mini_batch = 1
        args.robot_frame_obs = bool(meta.get("robot_frame_obs", True))
        args.sort_humans = True
        args.cuda = False
        cfg = UnicycleConfig(args, stage=cfg_data.get("stage", "E"), overrides=overrides)

        class Box:
            def __init__(self, shape):
                self.shape = tuple(shape)

        obs_spaces = {
            "robot_node": Box((1, 10)),
            "temporal_edges": Box((1, 2)),
            "spatial_edges": Box((5, 12)),
        }
        model = Policy(obs_spaces, Box((2,)), base_kwargs=args, base=cfg.robot.policy).cpu().eval()
        state = torch.load(checkpoint, map_location="cpu", weights_only=True)
        model.load_state_dict(state, strict=True)
        model.base.nenv = 1
        model.base.risk_attention_weight = 0.0
        self.model = model
        self.meta = meta
        self.digest = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        self.io = WafflePolicyIO()
        # Copy checkpoint command semantics and rollout period into the existing adapter.
        uc = cfg.unicycle
        self.io.command.mode = uc.action_mode
        self.io.command.v_min = uc.v_min
        self.io.command.v_max = uc.v_max
        self.io.command.w_max = uc.w_max
        self.io.command.dv_max = uc.dv_max
        self.io.command.dt = cfg.env.time_step
        self.io.actuator.__init__(self.io.actuator.p, cfg.env.time_step)
        self.io.shield.prediction_dt = cfg.env.time_step
        self.hidden = {
            "human_node_rnn": torch.zeros(1, 1, model.base.human_node_rnn_size),
            "human_human_edge_rnn": torch.zeros(1, 6, model.base.human_human_edge_rnn_size),
        }
        self.mask = torch.zeros(1, 1)
        self.tracker_cls, self.assignment_impl = import_tracker(original_root)
        self.tracker = self.tracker_cls(5, gate=0.6, expiry=TRACK_TTL_S, measurement_std=0.08, process_std=0.5)

    def reset(self):
        self.hidden = {k: torch.zeros_like(v) for k, v in self.hidden.items()}
        self.mask.zero_()
        self.io.reset()
        self.tracker = self.tracker_cls(5, gate=0.6, expiry=TRACK_TTL_S, measurement_std=0.08, process_std=0.5)

    def reset_policy_state(self):
        """Start a fresh recurrent policy segment while retaining sensor tracking."""
        self.hidden = {k: torch.zeros_like(v) for k, v in self.hidden.items()}
        self.mask.zero_()

    @torch.inference_mode()
    def predict(self, scan, odom, goal, laser_yaw,
                static_obstacles_planned=False):
        x, y = map(float, odom["xy"])
        yaw = quaternion_yaw(odom["q"])
        v, w = map(float, odom["velocity"])
        pose = (x, y, yaw)
        stamp = int(scan["stamp_ns"]) / 1e9
        detections = scan_clusters(scan, pose, laser_yaw)
        self.tracker.update(detections, stamp)
        active = np.flatnonzero((stamp - self.tracker.last <= TRACK_TTL_S) & (self.tracker.last > -math.inf))
        # The source tracker estimates small apparent motion from range noise. Static-cluster
        # velocities below 0.10 m/s are treated as zero for CV rollout, not removed as background.
        tracks = []
        for i in active:
            px, py, vx, vy = self.tracker.state[i]
            speed = math.hypot(vx, vy)
            if speed < 0.10:
                vx = vy = 0.0
            tracks.append((px, py, vx, vy))
        tracks.sort(key=lambda q: math.hypot(q[0] - x, q[1] - y))
        tracks = np.asarray(tracks[:5], dtype=np.float64).reshape(-1, 4)
        obs = self.io.observe(pose, goal, (v, w), tracks)
        tensors = {key: torch.as_tensor(value, dtype=torch.float32).unsqueeze(0)
                   for key, value in obs.items()}
        if "detected_human_num" in tensors and tensors["detected_human_num"].ndim == 1:
            tensors["detected_human_num"] = tensors["detected_human_num"].unsqueeze(-1)
        _, action, _, self.hidden = self.model.act(tensors, self.hidden, self.mask, deterministic=True)
        self.mask.fill_(1.0)
        raw_action = action[0].cpu().numpy()
        nominal_command = copy.copy(self.io.command)(raw_action)
        selected_action = raw_action
        route_heading_error = math.remainder(math.atan2(goal[1]-y, goal[0]-x)-yaw, math.tau)
        shield_observation = obs
        if static_obstacles_planned:
            # The LiDAR route planner handles stationary geometry with a
            # measured-return clearance envelope. Keep the DWA shield focused
            # on moving tracks so a box's front-face return is not mistaken
            # for a human center and used to veto every safe detour command.
            # Stationary detections remain in the PPO observation.
            shield_observation = dict(obs)
            dynamic_edges = np.full_like(obs["spatial_edges"], 15.0)
            for index, track in enumerate(tracks[:len(dynamic_edges)]):
                if math.hypot(float(track[2]), float(track[3])) >= 0.25:
                    dynamic_edges[index] = obs["spatial_edges"][index]
            shield_observation["spatial_edges"] = dynamic_edges
        native_twist, shielded = self.io.select_command(selected_action, shield_observation,
                                                         use_shield=True)
        # Physical relay clamps remain the final laptop-side cap; Meridian's robot-side
        # guard applies the same independent limits and all existing interlocks.
        executed_request = [min(HW_MAX_LINEAR, max(0.0, float(native_twist[0]))),
                            min(HW_MAX_ANGULAR, max(-HW_MAX_ANGULAR, float(native_twist[1])))]
        self.io.command.v_cmd, self.io.command.w_cmd = executed_request
        if self.io.actuator.delay_steps:
            actual_wheels = self.io.actuator.wheel_targets(*executed_request)
            self.io.actuator.queue = [actual_wheels] * self.io.actuator.delay_steps
        return {
            "pose": [x, y, yaw], "goal_distance_m": math.dist((x, y), goal),
            "goal_heading_rad": math.remainder(math.atan2(goal[1]-y, goal[0]-x)-yaw, math.tau),
            "detections_odom": [list(p) for p in detections],
            "tracks_odom_vxy": tracks.tolist(), "tracker_overflow": self.tracker.overflow,
            "policy_observation": {k: np.asarray(vv).tolist() for k, vv in obs.items()},
            "action_normalized_delta_v_yaw": raw_action.tolist(),
            "action_clipped_to_training_domain": np.clip(raw_action, -1.0, 1.0).tolist(),
            # The PPO action is never replaced by a route-heading command.
            "route_supervisor_override": False,
            "route_heading_error_rad": route_heading_error,
            "shield_dynamic_tracks_only": bool(static_obstacles_planned),
            "policy_twist_nominal_m_s_rad_s": list(map(float, nominal_command)),
            "policy_twist_native_m_s_rad_s": list(map(float, native_twist)),
            "shield_intervened": bool(shielded), "proposed_twist": executed_request,
            "hardware_clamp_applied": bool(not np.allclose(native_twist, executed_request)),
            "assignment_impl": self.assignment_impl,
        }


def snapshot_issue(snapshot, rtt, last_scan, last_odom):
    if rtt > MAX_AGE_S:
        return "transport_timeout"
    for key in ("scan", "odom"):
        data = snapshot.get(key)
        if data is None:
            return f"missing_{key}"
        age, header_age = float(data.get("age", math.inf)), float(data.get("header_age_at_receive", math.inf))
        if header_age < -0.05 or age + rtt + max(0.0, header_age) > MAX_AGE_S:
            return f"stale_{key}"
        if int(data.get("stamp_ns", 0)) <= 0:
            return f"invalid_{key}_stamp"
    scan, odom = snapshot["scan"], snapshot["odom"]
    if abs(int(scan["stamp_ns"]) - int(odom["stamp_ns"])) > 200_000_000:
        return "scan_odom_skew"
    if scan["stamp_ns"] <= last_scan or odom["stamp_ns"] < last_odom:
        return "duplicate_or_regressed_sensor_stamp"
    return None


def relay_exchange(connection, request):
    start = time.monotonic()
    connection.sendall(json.dumps(request, allow_nan=False).encode("utf-8") + b"\n")
    with connection.makefile("rb", buffering=0) as reader:
        raw = reader.readline(65537)
    if not raw.endswith(b"\n") or len(raw) > 65536:
        raise ValueError("relay response missing newline or oversized")
    return json.loads(raw), time.monotonic() - start


def wait_until(deadline, spin_window_s=0.002):
    """Wait for a monotonic deadline while avoiding coarse final timer sleeps."""
    while True:
        remaining = deadline - time.monotonic()
        if remaining <= 0.0:
            return time.monotonic() - deadline
        if remaining > spin_window_s:
            time.sleep(remaining - spin_window_s)


class RelaySamplePoller:
    """Keep sensor RPC latency off the policy-to-command timing path."""
    def __init__(self, host, port):
        self.host = host
        self.port = port
        self._stop = threading.Event()
        self._lock = threading.Lock()
        self._latest = None
        self._thread = threading.Thread(target=self._run, name="relay-sample-poller", daemon=True)

    def start(self):
        self._thread.start()

    def latest(self):
        with self._lock:
            return self._latest

    def wait_ready(self, timeout_s):
        deadline = time.monotonic() + timeout_s
        while time.monotonic() < deadline:
            entry = self.latest()
            if entry is not None and entry[0].get("ok") is True:
                return True
            time.sleep(0.002)
        return False

    def close(self):
        self._stop.set()
        if self._thread.is_alive():
            self._thread.join(timeout=0.5)

    def _run(self):
        connection = None
        while not self._stop.is_set():
            try:
                if connection is None:
                    connection = socket.create_connection((self.host, self.port), timeout=MAX_AGE_S)
                    connection.settimeout(MAX_AGE_S)
                envelope, rtt = relay_exchange(connection, {"op": "sample"})
                received_at = time.monotonic()
                if envelope.get("ok") is True and isinstance(envelope.get("snapshot"), dict):
                    with self._lock:
                        self._latest = (envelope, rtt, received_at)
            except (OSError, ValueError, TypeError) as exc:
                with self._lock:
                    self._latest = ({"ok": False, "issue": f"sample_transport:{exc}"}, None,
                                    time.monotonic())
                if connection is not None:
                    try:
                        connection.close()
                    except OSError:
                        pass
                    connection = None
            self._stop.wait(0.005)
        if connection is not None:
            try:
                connection.close()
            except OSError:
                pass


def write_trajectory_svg(path, trajectory, goal):
    """Create a small dependency-free XY plot beside each run log."""
    if not trajectory:
        return None
    xs = [p[0] for p in trajectory] + [goal[0]]
    ys = [p[1] for p in trajectory] + [goal[1]]
    lo_x, hi_x = min(xs), max(xs)
    lo_y, hi_y = min(ys), max(ys)
    span = max(hi_x-lo_x, hi_y-lo_y, 0.5)
    width, height, margin = 720, 560, 42
    scale = min((width-2*margin)/span, (height-2*margin)/span)
    def xy(point):
        return (margin+(point[0]-lo_x)*scale,
                height-margin-(point[1]-lo_y)*scale)
    line = " ".join(f"{xy(p)[0]:.1f},{xy(p)[1]:.1f}" for p in trajectory)
    sx, sy = xy(trajectory[0]); ex, ey = xy(trajectory[-1]); gx, gy = xy(goal)
    svg = (f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">'
           '<rect width="100%" height="100%" fill="white"/>'
           '<text x="20" y="24" font-family="sans-serif" font-size="16">CrowdNav PPO odometry trajectory (m)</text>'
           f'<polyline points="{line}" fill="none" stroke="#2563eb" stroke-width="3"/>'
           f'<circle cx="{sx:.1f}" cy="{sy:.1f}" r="6" fill="#16a34a"/><text x="{sx+8:.1f}" y="{sy-8:.1f}" font-size="12">start</text>'
           f'<circle cx="{ex:.1f}" cy="{ey:.1f}" r="6" fill="#2563eb"/><text x="{ex+8:.1f}" y="{ey-8:.1f}" font-size="12">end</text>'
           f'<path d="M {gx-7:.1f} {gy-7:.1f} L {gx+7:.1f} {gy+7:.1f} M {gx-7:.1f} {gy+7:.1f} L {gx+7:.1f} {gy-7:.1f}" stroke="#dc2626" stroke-width="3"/>'
           '<text x="20" y="545" font-family="sans-serif" font-size="12">Green=start, blue=end, red=goal; path is odometry, not ground truth.</text></svg>')
    path.write_text(svg, encoding="utf-8")
    return str(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--original-root", type=Path, default=ORIGINAL_DEFAULT)
    parser.add_argument("--checkpoint", type=Path)
    parser.add_argument("--host", default="::1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--goal", type=float, nargs=2, required=True, metavar=("X", "Y"))
    parser.add_argument("--via", type=float, nargs=2, action="append", metavar=("X", "Y"),
                        help="optional supervised detour waypoint; repeat for a multi-point route")
    parser.add_argument("--via-radius", type=float, default=0.30,
                        help="distance at which the detour waypoint is considered reached")
    parser.add_argument("--static-detour", action="store_true",
                        help="plan a LiDAR-based route around currently visible static obstacles")
    parser.add_argument("--frames", nargs=3, required=True, metavar=("SCAN", "ODOM", "BASE"))
    parser.add_argument("--laser-yaw", type=float, required=True)
    parser.add_argument("--seconds", type=float, default=10)
    parser.add_argument("--goal-radius", type=float, default=0.10)
    parser.add_argument("--execute", action="store_true", help="send commands through Meridian relay; requires separately approved supervised trial")
    parser.add_argument("--keep-armed-on-goal", action="store_true",
                        help="on successful goal completion, send zero velocity without Meridian's disarming stop operation")
    parser.add_argument("--log", type=Path, required=True)
    args = parser.parse_args()
    checkpoint = args.checkpoint or (args.original_root / CHECKPOINT_REL)
    if (not math.isfinite(args.seconds) or args.seconds <= 0 or
            not math.isfinite(args.goal_radius) or args.goal_radius <= 0 or
            not math.isfinite(args.via_radius) or args.via_radius <= 0):
        parser.error("seconds, goal-radius and via-radius must be positive finite values")
    if args.via and any(not math.isfinite(float(v)) for point in args.via for v in point):
        parser.error("waypoint coordinates must be finite")
    if args.static_detour and args.via:
        parser.error("use either --static-detour or --via, not both")
    if args.execute and (args.static_detour or args.via):
        parser.error("physical execution requires PPO-only goal control; --static-detour and --via are shadow-only")
    if args.keep_armed_on_goal and not args.execute:
        parser.error("--keep-armed-on-goal requires --execute")
    runtime = OriginalRuntime(args.original_root, checkpoint)
    args.log.parent.mkdir(parents=True, exist_ok=True)
    if args.log.exists():
        parser.error(f"log already exists: {args.log}")
    started = time.monotonic()
    last_scan = last_odom = -1
    counts, rtts, latencies = {}, [], []
    trajectory, goal_distances, raw_minima = [], [], []
    via_index = 0
    route_planner = StaticRoutePlanner(args.goal) if args.static_detour else None
    route_waypoints = None
    route_index = 0
    shield_interventions = hardware_clamps = commands_sent = 0
    reason = "duration_elapsed"
    sampler = None
    with args.log.open("x", encoding="utf-8") as log:
        def record(row):
            row.setdefault("executed_twist", None)
            row["unix_time"] = time.time()
            log.write(json.dumps(row, allow_nan=False) + "\n")
            log.flush()
        record({"kind": "start", "controller": "original_crowdnav_native_unicycle_ppo",
                "checkpoint": str(checkpoint), "checkpoint_sha256": runtime.digest,
                "configuration": runtime.meta.get("config", {}).get("unicycle"),
                "robot_frame_obs": runtime.meta.get("robot_frame_obs"), "goal": args.goal,
                "via": args.via, "via_radius_m": args.via_radius if args.via else None,
                "static_detour": args.static_detour,
                "frames": args.frames, "laser_yaw": args.laser_yaw,
                "execution": bool(args.execute), "max_linear_m_s": HW_MAX_LINEAR,
                "max_angular_rad_s": HW_MAX_ANGULAR, "period_s": PERIOD_S,
                "cluster_detector": "raw_lidar_euclidean_contiguity_no_background_subtraction"})
        print(f"STRICT_LOAD_OK {runtime.digest}", flush=True)
        try:
            with socket.create_connection((args.host, args.port), timeout=MAX_AGE_S) as conn:
                conn.settimeout(MAX_AGE_S)
                sampler = RelaySamplePoller(args.host, args.port)
                sampler.start()
                if not sampler.wait_ready(MAX_AGE_S):
                    raise ValueError("relay sample poller did not become ready")
                end = started + args.seconds
                goal_stop = False
                sample_index = 0
                previous_cycle_start = None
                previous_command_dispatch = None
                previous_wait_lateness = None
                while time.monotonic() < end:
                    sample_index += 1
                    cycle = time.monotonic()
                    row_loop_start_gap = (None if previous_cycle_start is None
                                          else cycle - previous_cycle_start)
                    previous_cycle_start = cycle
                    sample_entry = sampler.latest()
                    if sample_entry is None:
                        envelope, rtt, received_at = {"ok": False, "issue": "no_relay_snapshot"}, None, cycle
                    else:
                        envelope, rtt, received_at = sample_entry
                    delivery_age = max(0.0, time.monotonic() - received_at)
                    source_snapshot = envelope.get("snapshot", {})
                    snap = {key: dict(value) for key, value in source_snapshot.items()
                            if isinstance(value, dict)}
                    for key in ("scan", "odom"):
                        if key in snap and isinstance(snap[key].get("age"), (int, float)):
                            snap[key]["age"] += delivery_age
                    issue = (None if envelope.get("ok") is True
                             else envelope.get("issue", "relay_sample_unavailable"))
                    if not issue:
                        issue = snapshot_issue(snap, rtt, last_scan, last_odom)
                    row = {"kind": "sample", "snapshot": snap, "round_trip_s": rtt,
                           "relay_motion_ready": envelope.get("motion_ready"),
                           "relay_guard_sha256": envelope.get("guard_sha256"),
                           "snapshot_delivery_age_s": delivery_age,
                           "loop_start_gap_s": row_loop_start_gap,
                           "previous_deadline_wait_lateness_s": previous_wait_lateness}
                    if not issue:
                        scan, odom = snap["scan"], snap["odom"]
                        last_scan, last_odom = int(scan["stamp_ns"]), int(odom["stamp_ns"])
                        actual_frames = [scan.get("frame"), odom.get("frame"), odom.get("child")]
                        if actual_frames != args.frames:
                            issue = "frame_mismatch"
                        else:
                            issue = clearance_issue(
                                [math.nan if value is None else float(value)
                                 for value in scan.get("ranges", [])], scan.get("range_min", math.nan),
                                scan.get("range_max", math.nan), scan.get("increment", math.nan),
                                scan.get("angle_min", math.nan),
                                angle_max=scan.get("angle_max", math.nan))
                        if not issue:
                            begin = time.monotonic()
                            try:
                                if route_planner is not None and route_waypoints is None:
                                    pose_now = (float(odom["xy"][0]), float(odom["xy"][1]),
                                                quaternion_yaw(odom["q"]))
                                    route_planner.plan(pose_now, scan, args.laser_yaw)
                                    route_waypoints = route_planner.waypoints.tolist()
                                    row["planned_route_xy"] = route_waypoints
                                    row["planned_route_min_clearance_m"] = route_planner.min_clearance
                                if route_waypoints is not None and route_index < len(route_waypoints):
                                    if (route_index < len(route_waypoints) - 1
                                            and math.dist(odom["xy"], route_waypoints[route_index]) <= args.via_radius):
                                        route_index += 1
                                        runtime.reset_policy_state()
                                        row["waypoint_reached_index"] = route_index
                                    route_complete = (route_index == len(route_waypoints) - 1)
                                    active_goal = tuple(route_waypoints[route_index])
                                elif args.via is not None and via_index < len(args.via):
                                    via_distance = math.dist(odom["xy"], args.via[via_index])
                                    if via_distance <= args.via_radius:
                                        via_index += 1
                                        runtime.reset_policy_state()
                                        row["waypoint_reached_index"] = via_index
                                if route_waypoints is None:
                                    route_complete = via_index >= len(args.via or [])
                                    active_goal = tuple(args.goal if route_complete else args.via[via_index])
                                prediction = runtime.predict(scan, odom, active_goal, args.laser_yaw,
                                                             static_obstacles_planned=bool(args.static_detour))
                                row.update(prediction)
                                row["active_target_xy"] = list(active_goal)
                                row["waypoint_stage"] = "final_goal" if route_complete else "detour_waypoint"
                                row["waypoints_reached"] = route_index if route_waypoints is not None else via_index
                                row["distance_to_final_goal_m"] = math.dist(odom["xy"], args.goal)
                                trajectory.append(prediction["pose"])
                                goal_distances.append(row["distance_to_final_goal_m"])
                                valid_ranges = [float(z) for z in scan["ranges"] if z is not None
                                                and math.isfinite(float(z))
                                                and scan["range_min"] <= float(z) <= scan["range_max"]]
                                if valid_ranges:
                                    raw_minima.append(min(valid_ranges))
                                shield_interventions += int(prediction["shield_intervened"])
                                hardware_clamps += int(prediction["hardware_clamp_applied"])
                                if args.execute and route_complete and row["distance_to_final_goal_m"] <= args.goal_radius:
                                    command_dispatch = time.monotonic()
                                    row["command_dispatch_gap_s"] = (
                                        None if previous_command_dispatch is None
                                        else command_dispatch - previous_command_dispatch)
                                    previous_command_dispatch = command_dispatch
                                    if args.keep_armed_on_goal:
                                        ack, command_rtt = relay_exchange(conn, {
                                            "op": "command", "linear_x": 0.0, "angular_z": 0.0})
                                    else:
                                        ack, command_rtt = relay_exchange(conn, {"op": "stop"})
                                    row["relay_ack"] = ack
                                    row["command_round_trip_s"] = command_rtt
                                    row["executed_twist"] = [0.0, 0.0] if ack.get("ok") is True else None
                                    if ack.get("ok") is True:
                                        reason = "goal_reached"
                                        goal_stop = True
                                    else:
                                        issue = ack.get("issue", ack.get("error", "goal_stop_rejected"))
                                elif args.execute:
                                    command_dispatch = time.monotonic()
                                    row["command_dispatch_gap_s"] = (
                                        None if previous_command_dispatch is None
                                        else command_dispatch - previous_command_dispatch)
                                    previous_command_dispatch = command_dispatch
                                    ack, command_rtt = relay_exchange(conn, {
                                        "op": "command", "linear_x": prediction["proposed_twist"][0],
                                        "angular_z": prediction["proposed_twist"][1]})
                                    row["relay_ack"] = ack
                                    row["executed_twist"] = ([ack["linear_x"], ack["angular_z"]]
                                                              if ack.get("ok") is True else None)
                                    row["command_round_trip_s"] = command_rtt
                                    if ack.get("ok") is not True:
                                        issue = ack.get("issue", ack.get("error", "relay_command_rejected"))
                                    else:
                                        commands_sent += 1
                                row["inference_s"] = time.monotonic() - begin
                            except (TypeError, ValueError, RuntimeError) as exc:
                                issue = f"inference_error:{exc}"
                                runtime.reset()
                    if issue:
                        counts[issue] = counts.get(issue, 0) + 1
                        if not issue.startswith("duplicate"):
                            runtime.reset()
                        if args.execute and not issue.startswith("duplicate"):
                            try:
                                ack, _ = relay_exchange(conn, {"op": "stop"})
                                row["fault_stop_ack"] = ack
                            except OSError as exc:
                                row["fault_stop_error"] = str(exc)
                    else:
                        rtts.append(rtt)
                        latencies.append(row["inference_s"])
                    row["issue"] = issue
                    row["cycle_duration_s"] = time.monotonic() - cycle
                    record(row)
                    if issue or sample_index % 4 == 0:
                        print(json.dumps({"kind": "live", "goal_distance_m": row.get("goal_distance_m"),
                                          "goal_heading_rad": row.get("goal_heading_rad"),
                                          "detections": len(row.get("detections_odom", [])),
                                          "tracks": len(row.get("tracks_odom_vxy", [])),
                                          "action": row.get("action_normalized_delta_v_yaw"),
                                          "native_twist": row.get("policy_twist_native_m_s_rad_s"),
                                          "proposed_twist": row.get("proposed_twist"),
                                          "executed_twist": row.get("executed_twist"), "issue": issue},
                                         allow_nan=False), flush=True)
                    if goal_stop:
                        break
                    previous_wait_lateness = wait_until(cycle + PERIOD_S)
                if args.execute and not goal_stop:
                    ack, _ = relay_exchange(conn, {"op": "stop"})
                    record({"kind": "shutdown_stop", "relay_ack": ack,
                            "executed_twist": [0.0, 0.0] if ack.get("ok") is True else None})
        except KeyboardInterrupt:
            if sampler is not None:
                sampler.close()
            reason = "operator_interrupt"
            if args.execute:
                try:
                    with socket.create_connection((args.host, args.port), timeout=MAX_AGE_S) as conn:
                        conn.settimeout(MAX_AGE_S)
                        ack, _ = relay_exchange(conn, {"op": "stop"})
                    record({"kind": "interrupt_stop", "relay_ack": ack,
                            "executed_twist": [0.0, 0.0] if ack.get("ok") is True else None})
                except OSError as exc:
                    record({"kind": "interrupt_stop", "issue": str(exc)})
        except (OSError, ValueError) as exc:
            if sampler is not None:
                sampler.close()
            reason = f"transport_error:{exc}"
            if args.execute:
                try:
                    with socket.create_connection((args.host, args.port), timeout=MAX_AGE_S) as conn:
                        conn.settimeout(MAX_AGE_S)
                        ack, _ = relay_exchange(conn, {"op": "stop"})
                    record({"kind": "transport_stop", "relay_ack": ack,
                            "executed_twist": [0.0, 0.0] if ack.get("ok") is True else None})
                except OSError as stop_exc:
                    record({"kind": "transport_stop", "issue": str(stop_exc)})
        finally:
            if sampler is not None:
                sampler.close()
            trajectory_plot = write_trajectory_svg(args.log.with_suffix(".trajectory.svg"), trajectory, args.goal)
            path_length = sum(math.dist(a[:2], b[:2]) for a, b in zip(trajectory, trajectory[1:]))
            summary = {"kind": "end", "reason": reason, "issues": counts,
                       "rtt_p95_s": float(np.percentile(rtts, 95)) if rtts else None,
                       "inference_p95_s": float(np.percentile(latencies, 95)) if latencies else None,
                       "accepted": len(rtts), "commands_sent": commands_sent,
                       "goal_distance_start_m": goal_distances[0] if goal_distances else None,
                       "goal_distance_end_m": goal_distances[-1] if goal_distances else None,
                       "goal_progress_m": (goal_distances[0]-goal_distances[-1]) if goal_distances else None,
                       "via": args.via, "waypoints_reached": route_index if route_waypoints is not None else via_index,
                       "all_waypoints_reached": (route_index >= len(route_waypoints or []) - 1
                                                 if route_waypoints is not None
                                                 else via_index >= len(args.via or [])),
                       "odometry_path_length_m": path_length if trajectory else None,
                       "minimum_raw_lidar_range_m": min(raw_minima) if raw_minima else None,
                       "shield_interventions": shield_interventions,
                       "hardware_cap_events": hardware_clamps,
                       "navigation_time_s": time.monotonic()-started if reason == "goal_reached" else None,
                       "collision_count": None, "collision_observability": "not exposed by the scan/odom relay",
                       "trajectory_plot": trajectory_plot}
            record(summary)
            print(json.dumps(summary), flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())

