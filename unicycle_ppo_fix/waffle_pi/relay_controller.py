"""Laptop-side controller: the native-unicycle runtime driven through Suyash's PV relay into Meridian.

Meridian owns /cmd_vel on the lab robot. Its laptop-facing relay (pv_robot_safety_relay.py, default port
18766 through an SSH tunnel) speaks one JSON object per line over TCP:

    {"op": "sample"}                                   -> {"ok", "motion_ready", "snapshot": {"scan", "odom"}}
    {"op": "command", "linear_x": v, "angular_z": w}   -> Meridian's acknowledgement plus the accepted command
    {"op": "stop"}                                     -> zero velocity and disarm

This program polls samples, runs the geometric leg detector on every new scan (placed in the odometry
frame with the odometry nearest the scan's stamp and the laser's mounting offset), feeds
scripts/unicycle/runtime.py every 0.25 s, and logs every decision. By default it is sensor-only and never
sends a command. With --drive it sends commands only while Meridian reports motion_ready, repeats the
latest command every --keepalive seconds (the relay stops the robot after 0.22 s without one), and sends
"stop" when the goal is reached, on stale data, on any error and on exit. The relay clamps speeds again.

    python -m waffle_pi.relay_controller --goal-forward 2.5 --log shadow.jsonl            # sensor-only
    python -m waffle_pi.relay_controller --goal-forward 2.5 --drive --log run01.jsonl     # approved trials only
"""
import argparse
from collections import deque
import json
import math
from pathlib import Path
import socket
import sys
import time

import numpy as np

from .leg_detector import BackgroundMap, LegDetectorParams, detect_people, scan_points

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'unicycle'))


class RelayClient:
    """One persistent connection; one request line, one response line."""

    def __init__(self, host, port, timeout=0.5):
        self.sock = socket.create_connection((host, port), timeout=timeout)
        self.file = self.sock.makefile('rwb')

    def request(self, payload):
        self.file.write(json.dumps(payload, allow_nan=False).encode() + b'\n')
        self.file.flush()
        line = self.file.readline(65537)
        if not line:
            raise ConnectionError('relay closed the connection')
        return json.loads(line)

    def sample(self):
        return self.request({'op': 'sample'})

    def command(self, v, w):
        return self.request({'op': 'command', 'linear_x': float(v), 'angular_z': float(w)})

    def stop(self):
        return self.request({'op': 'stop'})

    def close(self):
        try:
            self.file.close()
        finally:
            self.sock.close()


def yaw_of(q):
    x, y, z, w = q
    return math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))


class RelayController:
    def __init__(self, client, runtime, goal_offset, detector=None, laser_offset=(-0.064, 0.0),
                 drive=False, keepalive=0.1, period=0.25, stale=0.5, goal_radius=0.3, log=None,
                 clock=time.monotonic, background=None, learn_seconds=0., background_range=3.5):
        # Static-room filter: learned for learn_seconds before any control (room empty), or preloaded.
        self.background, self.learn_seconds, self.background_range = background, learn_seconds, background_range
        self.learning_until = None
        self.client, self.runtime = client, runtime
        self.goal_offset = np.asarray(goal_offset, dtype=float)
        self.detector = detector or LegDetectorParams()
        self.laser_offset = np.asarray(laser_offset, dtype=float)
        self.drive, self.keepalive, self.period = drive, keepalive, period
        self.stale, self.goal_radius, self.log, self.clock = stale, goal_radius, log, clock
        self.goal = None
        self.odom_history = deque(maxlen=40)
        self.last_scan_stamp = None
        self.next_tick = None
        self.command = (0., 0.)
        self.last_sent = -math.inf
        self.commanding = False
        self.done = False
        self.events = []

    # --- sensors ---------------------------------------------------------------------------------------
    def odom_pose(self, odom):
        return float(odom['xy'][0]), float(odom['xy'][1]), yaw_of(odom['q'])

    def pose_at(self, stamp_ns):
        """Odometry pose nearest a stamp (odometry runs at about twice the scan rate)."""
        return min(self.odom_history, key=lambda item: abs(item[0] - stamp_ns))[1]

    def to_odom(self, points, stamp_ns):
        x, y, yaw = self.pose_at(stamp_ns)
        c, s = math.cos(yaw), math.sin(yaw)
        body = np.asarray(points, dtype=float).reshape(-1, 2) + self.laser_offset   # scan -> base_footprint
        return body @ np.array([[c, s], [-s, c]]) + [x, y]                        # base_footprint -> odom

    @property
    def learning(self):
        return self.learning_until is not None and self.clock() < self.learning_until

    def on_scan(self, scan):
        ranges = [math.nan if r is None else float(r) for r in scan['ranges']]
        if self.learning:
            self.background.add(self.to_odom(scan_points(ranges, scan['angle_min'], scan['increment'],
                                                         scan['range_min'], self.background_range), scan['stamp_ns']))
            return np.empty((0, 2))
        people = detect_people(ranges, scan['angle_min'], scan['increment'], self.detector,
                               sensor_range=(scan['range_min'], scan['range_max']))
        world = self.to_odom(people, scan['stamp_ns'])
        if self.background is not None and len(world):
            world = world[~self.background.near(world)]
        self.runtime.scan(scan['stamp_ns'] / 1e9, world)
        return world

    # --- commands --------------------------------------------------------------------------------------
    def send(self, v, w, now):
        reply = self.client.command(v, w)
        self.last_sent = now
        if reply.get('ok') is not True:
            raise RuntimeError('relay refused command: ' + str(reply.get('issue') or reply.get('error') or reply))
        return reply

    def halt(self, reason):
        """Zero and disarm through the relay (only if this controller has been commanding)."""
        self.events.append(reason)
        self.runtime.reset()
        self.command, self.next_tick = (0., 0.), None
        if self.drive and self.commanding:
            ack = self.client.stop()
            self.commanding = False
            return ack
        return None

    # --- loop ------------------------------------------------------------------------------------------
    def step(self):
        """One poll: ingest new data, run a control tick when due, keep the command alive."""
        now = self.clock()
        reply = self.client.sample()
        snap = reply.get('snapshot') or {}
        odom, scan = snap.get('odom'), snap.get('scan')
        if (not reply.get('ok') or odom is None or scan is None
                or odom['age'] > self.stale or scan['age'] > self.stale):
            self.halt('stale or missing sensors')
            return
        if not self.odom_history or self.odom_history[-1][0] != odom['stamp_ns']:
            self.odom_history.append((odom['stamp_ns'], self.odom_pose(odom)))
        if self.learning_until is None and self.learn_seconds > 0:
            self.background = self.background or BackgroundMap()
            self.learning_until = now + self.learn_seconds
        if self.goal is None:
            x, y, yaw = self.odom_pose(odom)
            c, s = math.cos(yaw), math.sin(yaw)
            self.goal = np.array([x + c * self.goal_offset[0] - s * self.goal_offset[1],
                                  y + s * self.goal_offset[0] + c * self.goal_offset[1]])
        if scan['stamp_ns'] != self.last_scan_stamp:
            self.last_scan_stamp = scan['stamp_ns']
            self.on_scan(scan)
        if self.learning:
            return                         # no decisions and no commands while the room is learned
        ready = bool(reply.get('motion_ready'))
        if self.drive and not ready and self.commanding:
            self.halt('meridian not motion_ready')
        if self.next_tick is None or now >= self.next_tick:
            self.next_tick = (now if self.next_tick is None else self.next_tick) + self.period
            self.tick(odom, ready, now)
        elif self.drive and self.commanding and now - self.last_sent >= self.keepalive:
            self.send(*self.command, now)

    def tick(self, odom, ready, now):
        x, y, yaw = self.odom_pose(odom)
        robot_time = odom['stamp_ns'] / 1e9 + odom['age']
        distance = math.hypot(self.goal[0] - x, self.goal[1] - y)
        record = dict(t=robot_time, pose=[x, y, yaw], twist=list(map(float, odom['velocity'])),
                      goal=self.goal.tolist(), distance=distance, ready=ready, drive=self.drive)
        if distance < self.goal_radius:
            record['event'] = 'goal reached'
            self.halt('goal reached')
            self.done = True
        else:
            v, w, info = self.runtime.control(robot_time, (x, y, yaw), tuple(odom['velocity']), self.goal)
            self.command = (v, w)
            record.update(command=[v, w], proposed=np.asarray(info['proposed']).tolist(),
                          intervened=info['intervened'], tracks=self.runtime.tracks(robot_time).tolist())
            if self.drive and ready:
                record['ack'] = self.send(v, w, now)
                self.commanding = True
        record['compute_ms'] = 1e3 * (self.clock() - now)
        if self.log:
            self.log.write(json.dumps(record) + '\n')
            self.log.flush()

    def run(self, duration=math.inf, poll=0.05):
        start = self.clock()
        try:
            while not self.done and self.clock() - start < duration:
                self.step()
                time.sleep(poll)
        except BaseException:
            self.halt('error or interrupt')
            raise
        finally:
            if self.drive:
                ack = self.client.stop()
                self.events.append('final stop: ' + json.dumps(ack))


def main():
    from runtime import UnicycleRuntime
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument('--host', default='::1')
    parser.add_argument('--port', type=int, default=18766)
    parser.add_argument('--run', default='unicycle_runs/takeover_20261130_empty_replay_s11')
    parser.add_argument('--controller', choices=('shield', 'adaptive', 'ppo'), default='shield')
    parser.add_argument('--goal-forward', type=float, required=True, help='goal ahead of the start pose [m]')
    parser.add_argument('--goal-left', type=float, default=0.)
    parser.add_argument('--max-v', type=float, default=0.05, help='matches the relay cap')
    parser.add_argument('--max-w', type=float, default=0.30, help='matches the relay cap')
    parser.add_argument('--laser-offset', type=float, nargs=2, default=(-0.064, 0.), help='base_scan in base_footprint [m]')
    parser.add_argument('--duration', type=float, default=180.)
    parser.add_argument('--learn-background', type=float, default=10.,
                        help='seconds to learn the empty room before control (0 disables the filter)')
    parser.add_argument('--background-file', help='load this background map if it exists, else save the learned one')
    parser.add_argument('--drive', action='store_true', help='send commands (approved, supervised trials only)')
    parser.add_argument('--log')
    a = parser.parse_args()
    if not 0 < a.max_v <= 0.22 or not 0 < a.max_w <= 1.82 or math.hypot(a.goal_forward, a.goal_left) > 6:
        parser.error('caps must be within the trained limits and the goal within 6 m')
    runtime = UnicycleRuntime(a.run, controller=a.controller, max_v=a.max_v, max_w=a.max_w)
    client = RelayClient(a.host, a.port)
    log = open(a.log, 'a') if a.log else None
    background, learn = None, a.learn_background
    if a.background_file and Path(a.background_file).exists():
        background, learn = BackgroundMap.load(a.background_file), 0.
        print(f'Loaded background map {a.background_file} ({len(background.cells)} cells)', flush=True)
    elif learn > 0:
        print(f'Learning the room for {learn:.0f} s: keep everyone out of the area', flush=True)
    controller = RelayController(client, runtime, (a.goal_forward, a.goal_left),
                                 laser_offset=a.laser_offset, drive=a.drive, log=log,
                                 background=background, learn_seconds=learn)
    print(('DRIVING' if a.drive else 'SENSOR-ONLY (no commands)') + f' via {a.host}:{a.port}', flush=True)
    try:
        controller.run(a.duration)
    finally:
        if a.background_file and learn > 0 and controller.background is not None:
            controller.background.save(a.background_file)
            print(f'Saved background map {a.background_file}', flush=True)
        print('events:', controller.events, flush=True)
        client.close()
        if log:
            log.close()


if __name__ == '__main__':
    main()
