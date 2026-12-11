"""Temporary loopback relay into Meridian's existing guarded movement socket."""
import argparse
import hashlib
import json
import math
from pathlib import Path
import socket
import socketserver
import threading
import time
import traceback

from pv_hardware_guard import (
    CLEARANCE, COMMAND_TIMEOUT, MAX_ANGULAR, MAX_INVALID_CLUSTER, MAX_LINEAR,
    MIN_VALID_FRACTION, SENSOR_TIMEOUT, SUPERVISED_MAX_INVALID_CLUSTER,
    SUPERVISED_MIN_VALID_FRACTION, __file__ as guard_source, clearance_issue,
)

GUARD_SHA256 = hashlib.sha256(Path(guard_source).read_bytes()).hexdigest()


class State:
    def __init__(self):
        self.lock = threading.Lock()
        self.samples = {}
        self.last_command_at = 0.0
        self.last_command = (0.0, 0.0)
        self.issue = "disarmed"

    def update(self, kind, data):
        with self.lock:
            self.samples[kind] = (time.monotonic(), data)

    def sample(self):
        with self.lock:
            now = time.monotonic()
            return {key: dict(value, age=now - received)
                    for key, (received, value) in self.samples.items()}

    def fault(self, reason):
        with self.lock:
            self.last_command = (0.0, 0.0)
            self.last_command_at = 0.0
            self.issue = reason

    def accepted(self, linear, angular):
        with self.lock:
            self.last_command = (linear, angular)
            self.last_command_at = time.monotonic()
            self.issue = "command"

    def watchdog(self, movement_path, status_path,
                 min_valid_fraction=MIN_VALID_FRACTION,
                 max_invalid_cluster=MAX_INVALID_CLUSTER):
        with self.lock:
            if not self.last_command_at:
                return
            expired = time.monotonic() - self.last_command_at >= COMMAND_TIMEOUT
            moving = self.last_command != (0.0, 0.0)
        issue = "command_watchdog" if expired else (
            health_issue(self.sample(), min_valid_fraction, max_invalid_cluster) if moving else None
        )
        if not issue and moving and not motion_ready(status_path):
            issue = "meridian_disarmed"
        if issue:
            self.fault(issue)
            try:
                meridian_request(movement_path, "robot.twist",
                                 {"linear_x": 0.0, "angular_z": 0.0})
                meridian_request(movement_path, "robot.arm", {"active": False})
            except (OSError, ValueError, TimeoutError):
                pass


def recv_line(sock):
    data = bytearray()
    while b"\n" not in data:
        chunk = sock.recv(4096)
        if not chunk:
            break
        data.extend(chunk)
        if len(data) > 65536:
            raise ValueError("message too large")
    if not data:
        raise ConnectionError("empty response")
    return json.loads(bytes(data).split(b"\n", 1)[0])


def meridian_request(path, kind, payload):
    with socket.socket(socket.AF_UNIX, socket.SOCK_STREAM) as client:
        client.settimeout(0.5)
        client.connect(str(path))
        data = json.dumps({"v": 1, "type": kind, "payload": payload},
                          separators=(",", ":"), allow_nan=False).encode() + b"\n"
        client.sendall(data)
        response = recv_line(client)
    return response.get("payload", {})


def health_issue(snapshot, min_valid_fraction=MIN_VALID_FRACTION,
                 max_invalid_cluster=MAX_INVALID_CLUSTER):
    for key in ("scan", "odom"):
        sample = snapshot.get(key)
        if sample is None or sample["age"] >= SENSOR_TIMEOUT:
            return "stale_" + key
    scan = snapshot["scan"]
    ranges = [math.nan if value is None else value for value in scan["ranges"]]
    return clearance_issue(ranges, scan["range_min"], scan["range_max"],
                           scan["increment"], scan["angle_min"],
                           min_valid_fraction, max_invalid_cluster,
                           angle_max=scan.get("angle_max"))


def motion_ready(status_path):
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
        return bool(data["robot"]["motion_ready"])
    except (OSError, ValueError, KeyError, TypeError):
        return False


def clamp_command(linear, angular):
    if not all(map(math.isfinite, (linear, angular))):
        raise ValueError("nonfinite command")
    return min(MAX_LINEAR, max(0.0, linear)), min(MAX_ANGULAR, max(-MAX_ANGULAR, angular))


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        self.request.settimeout(0.5)
        try:
            while True:
                raw = self.rfile.readline(65537)
                if not raw:
                    return
                if len(raw) > 65536:
                    raise ValueError("request too large")
                request = json.loads(raw)
                operation = request.get("op")
                if operation == "sample":
                    response = {"ok": True, "snapshot": self.server.state.sample(),
                                "motion_ready": motion_ready(self.server.status_path),
                                "guard_sha256": GUARD_SHA256}
                elif operation == "command":
                    linear = float(request["linear_x"])
                    angular = float(request["angular_z"])
                    linear, angular = clamp_command(linear, angular)
                    if not motion_ready(self.server.status_path):
                        self.server.state.fault("meridian_disarmed")
                        response = {"ok": False, "issue": "meridian_disarmed"}
                    else:
                        issue = health_issue(self.server.state.sample(),
                                             self.server.min_valid_fraction,
                                             self.server.max_invalid_cluster)
                        if issue:
                            self.server.state.fault(issue)
                            meridian_request(self.server.movement_path, "robot.twist",
                                             {"linear_x": 0.0, "angular_z": 0.0})
                            meridian_request(self.server.movement_path, "robot.arm",
                                             {"active": False})
                            response = {"ok": False, "issue": issue}
                        else:
                            ack = meridian_request(
                                self.server.movement_path, "robot.twist",
                                {"linear_x": linear, "angular_z": angular})
                            if ack.get("ok") is True:
                                self.server.state.accepted(linear, angular)
                            else:
                                self.server.state.fault(ack.get("error", "meridian_rejected"))
                            response = dict(ack, linear_x=linear, angular_z=angular)
                elif operation == "estop":
                    response = meridian_request(self.server.movement_path, "robot.estop",
                                                {"active": True})
                    self.server.state.fault("emergency_stop")
                elif operation == "stop":
                    self.server.state.fault("operator_stop")
                    meridian_request(self.server.movement_path, "robot.twist",
                                     {"linear_x": 0.0, "angular_z": 0.0})
                    response = meridian_request(self.server.movement_path, "robot.arm",
                                                {"active": False})
                else:
                    response = {"ok": False, "issue": "unsupported_operation"}
                self.wfile.write(json.dumps(response, allow_nan=False).encode() + b"\n")
        except (OSError, ValueError, KeyError, TypeError, TimeoutError) as exc:
            print(f"PV_RELAY_CLIENT_ERROR {type(exc).__name__}: {exc}", flush=True)
            try:
                self.wfile.write(json.dumps({"ok": False, "issue": str(exc)}).encode() + b"\n")
            except OSError:
                pass
            return


class Server(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True


def main():
    import rclpy
    from nav_msgs.msg import Odometry
    from rclpy.node import Node
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import LaserScan

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=18766)
    parser.add_argument("--runtime", type=Path, default=Path("/run/meridian/robot"))
    parser.add_argument(
        "--supervised-floor-test", action="store_true",
        help="legacy compatibility flag; the 87%/7-ray scan tolerance is now the default",
    )
    args = parser.parse_args()
    state = State()
    min_valid_fraction = (SUPERVISED_MIN_VALID_FRACTION if args.supervised_floor_test
                          else MIN_VALID_FRACTION)
    max_invalid_cluster = (SUPERVISED_MAX_INVALID_CLUSTER if args.supervised_floor_test
                           else MAX_INVALID_CLUSTER)
    rclpy.init()
    node = Node("pv_hardware_safety_relay")

    def scan_cb(msg):
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        state.update("scan", {
            "stamp_ns": stamp,
            "header_age_at_receive": (node.get_clock().now().nanoseconds - stamp) / 1e9,
            "frame": msg.header.frame_id, "angle_min": msg.angle_min,
            "angle_max": msg.angle_max, "increment": msg.angle_increment,
            "range_min": msg.range_min, "range_max": msg.range_max,
            "scan_time": msg.scan_time,
            "ranges": [value if math.isfinite(value) else None for value in msg.ranges],
        })

    def odom_cb(msg):
        p, q, t = msg.pose.pose.position, msg.pose.pose.orientation, msg.twist.twist
        stamp = msg.header.stamp.sec * 1_000_000_000 + msg.header.stamp.nanosec
        state.update("odom", {
            "stamp_ns": stamp,
            "header_age_at_receive": (node.get_clock().now().nanoseconds - stamp) / 1e9,
            "frame": msg.header.frame_id, "child": msg.child_frame_id,
            "xy": [p.x, p.y], "q": [q.x, q.y, q.z, q.w],
            "velocity": [t.linear.x, t.angular.z],
        })

    node.create_subscription(LaserScan, "/scan", scan_cb, qos_profile_sensor_data)
    node.create_subscription(Odometry, "/odom", odom_cb, qos_profile_sensor_data)
    try:
        with Server((args.host, args.port), Handler) as server:
            server.state = state
            server.movement_path = args.runtime / "movement.sock"
            server.status_path = args.runtime / "status.json"
            server.min_valid_fraction = min_valid_fraction
            server.max_invalid_cluster = max_invalid_cluster
            node.create_timer(
                0.01,
                lambda: state.watchdog(server.movement_path, server.status_path,
                                       min_valid_fraction, max_invalid_cluster),
            )
            server_thread = threading.Thread(target=server.serve_forever, daemon=True)
            server_thread.start()
            gate = (f"supervised-floor-test:{min_valid_fraction:.0%},{max_invalid_cluster} beams"
                    if args.supervised_floor_test else
                    f"standard:{min_valid_fraction:.0%},{max_invalid_cluster} beams")
            print(f"PV_RELAY_READY {args.host}:{args.port} caps={MAX_LINEAR},{MAX_ANGULAR} clearance={CLEARANCE} scan_gate={gate}", flush=True)
            try:
                rclpy.spin(node)
            finally:
                server.shutdown()
                server_thread.join()
    except (KeyboardInterrupt, rclpy.executors.ExternalShutdownException):
        pass
    finally:
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
