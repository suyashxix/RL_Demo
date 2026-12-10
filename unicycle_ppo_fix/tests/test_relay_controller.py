"""Laptop relay controller against a fake PV relay speaking the same line-delimited JSON protocol."""
import json
import math
import socketserver
import sys
import threading
import time
import unittest

import numpy as np

from waffle_pi.leg_detector import person_legs, raycast
from waffle_pi.relay_controller import RelayClient, RelayController

sys.path.insert(0, 'scripts/unicycle')

RUN = 'unicycle_runs/takeover_20261130_empty_replay_s11'


class FakeRelay(socketserver.ThreadingTCPServer):
    allow_reuse_address = True
    daemon_threads = True

    def __init__(self, pose=(0., 0., 0.), person_body=(1.5, 0.3), ready=True, age=0.02,
                 clutter_body=None, person_after=0.):
        super().__init__(('127.0.0.1', 0), Handler)
        self.pose, self.person_body, self.ready, self.age = pose, person_body, ready, age
        # The scene clock starts at the first request, not at construction: loading the policy can
        # take longer than person_after on a cold start.
        self.clutter_body, self.person_after, self.start = clutter_body, person_after, None
        self.ops = []                                   # (time, request)
        self.lock = threading.Lock()

    def snapshot(self):
        now = time.time()
        x, y, yaw = self.pose
        # Objects are fixed in the robot frame; the laser sits 0.064 m behind base_footprint.
        circles = []
        if self.start is None:
            self.start = time.monotonic()
        if time.monotonic() - self.start >= self.person_after:
            circles += person_legs(self.person_body[0] + 0.064, self.person_body[1])
        if self.clutter_body is not None:
            circles += person_legs(self.clutter_body[0] + 0.064, self.clutter_body[1])
        ranges, a0, inc = raycast(circles)
        scan = dict(stamp_ns=int(math.floor(now * 10) / 10 * 1e9), age=self.age, frame='base_scan',
                    angle_min=a0, angle_max=a0 + inc * (len(ranges) - 1), increment=inc,
                    range_min=0.16, range_max=8.0, scan_time=0.1,
                    ranges=[None if not math.isfinite(r) else float(r) for r in ranges])
        q = [0., 0., math.sin(yaw / 2), math.cos(yaw / 2)]
        odom = dict(stamp_ns=int(math.floor(now * 20) / 20 * 1e9), age=self.age, frame='odom',
                    child='base_footprint', xy=[x, y], q=q, velocity=[0., 0.])
        return {'scan': scan, 'odom': odom}


class Handler(socketserver.StreamRequestHandler):
    def handle(self):
        while True:
            line = self.rfile.readline()
            if not line:
                return
            request = json.loads(line)
            with self.server.lock:
                self.server.ops.append((time.monotonic(), request))
            op = request['op']
            if op == 'sample':
                response = {'ok': True, 'motion_ready': self.server.ready, 'snapshot': self.server.snapshot()}
            elif op == 'command':
                response = {'ok': True, 'linear_x': min(0.05, request['linear_x']),
                            'angular_z': max(-0.3, min(0.3, request['angular_z']))}
            else:
                response = {'ok': True}
            self.wfile.write(json.dumps(response).encode() + b'\n')


class RelayControllerTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        import runtime
        cls.make_runtime = lambda self: runtime.UnicycleRuntime(RUN, controller='shield', max_v=0.05, max_w=0.30)

    def run_controller(self, relay, drive, seconds=1.6, goal=(2.5, 0.), learn=0.):
        thread = threading.Thread(target=relay.serve_forever, daemon=True)
        thread.start()
        client = RelayClient('127.0.0.1', relay.server_address[1])
        controller = RelayController(client, self.make_runtime(), goal, drive=drive, learn_seconds=learn)
        try:
            controller.run(seconds)
        finally:
            client.close()
            relay.shutdown()
            relay.server_close()
        return controller, [op for _, op in relay.ops], [t for t, op in relay.ops if op['op'] == 'command']

    def test_sensor_only_never_commands_and_tracks_the_person_in_odom(self):
        relay = FakeRelay(pose=(1.0, 2.0, math.pi / 2), person_body=(1.5, 0.3))
        controller, ops, _ = self.run_controller(relay, drive=False)
        self.assertEqual({op['op'] for op in ops}, {'sample'})
        tracks = controller.runtime.tracks(controller.last_scan_stamp / 1e9)
        self.assertEqual(len(tracks), 1)
        # body (1.5, 0.3) at pose (1, 2, +90 deg) -> world (1 - 0.3, 2 + 1.5)
        np.testing.assert_allclose(tracks[0, :2], [0.7, 3.5], atol=0.12)
        np.testing.assert_allclose(controller.goal, [1.0, 4.5], atol=1e-9)

    def test_drive_keeps_commands_alive_within_caps_and_stops_on_exit(self):
        relay = FakeRelay()
        _, ops, times = self.run_controller(relay, drive=True)
        commands = [op for op in ops if op['op'] == 'command']
        self.assertGreater(len(commands), 8)
        self.assertLess(max(np.diff(times)), 0.2)                     # relay watchdog trips at 0.22 s
        self.assertTrue(all(0. <= c['linear_x'] <= 0.05 and abs(c['angular_z']) <= 0.30 for c in commands))
        self.assertEqual(ops[-1]['op'], 'stop')

    def test_drive_sends_nothing_until_meridian_is_ready(self):
        _, ops, _ = self.run_controller(FakeRelay(ready=False), drive=True, seconds=1.0)
        self.assertNotIn('command', {op['op'] for op in ops})
        self.assertEqual(ops[-1]['op'], 'stop')

    def test_background_hides_static_clutter_but_not_a_person_who_arrives_later(self):
        relay = FakeRelay(person_body=(1.5, 0.6), clutter_body=(1.2, -0.8), person_after=1.0)
        controller, ops, times = self.run_controller(relay, drive=True, seconds=2.4, learn=0.8)
        tracks = controller.runtime.tracks(controller.last_scan_stamp / 1e9)
        self.assertEqual(len(tracks), 1)
        np.testing.assert_allclose(tracks[0, :2], [1.5, 0.6], atol=0.12)
        # Nothing is commanded while the room is being learned.
        first_command = min(times) if times else None
        start = relay.ops[0][0]
        self.assertIsNotNone(first_command)
        self.assertGreaterEqual(first_command - start, 0.75)

    def test_stale_sensors_halt_without_commands(self):
        controller, ops, _ = self.run_controller(FakeRelay(age=0.8), drive=True, seconds=0.8)
        self.assertNotIn('command', {op['op'] for op in ops})
        self.assertIn('stale or missing sensors', controller.events)


if __name__ == '__main__':
    unittest.main()
