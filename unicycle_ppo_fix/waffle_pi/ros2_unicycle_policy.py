"""ROS 2 node: native-unicycle PPO with the DWA shield or adaptive planner (scripts/unicycle/runtime.py).

Never publishes to /cmd_vel. Default output is /crowdnav/cmd_vel_shadow (watch only). With
--enable-requests it publishes /crowdnav/cmd_vel_requested, which only the onboard safety gate
(waffle_pi/ros2_safety_gate.py) may turn into motor commands.

Inputs: /odom (nav_msgs/Odometry, frame odom), person detections (geometry_msgs/PoseArray, any frame with
a TF path to odom), goal /crowdnav/goal (geometry_msgs/PoseStamped in odom or map). The robot stops and
the controller resets when inputs are stale, a goal is reached or replaced, or inference misses its
deadline. Every tick is logged as JSON lines when --log is given.

    python -m waffle_pi.ros2_unicycle_policy --controller shield [--enable-requests] [--log run.jsonl]
"""
import argparse
import json
import math
from pathlib import Path
import sys
import time

import numpy as np
import rclpy
from geometry_msgs.msg import Pose, PoseArray, PoseStamped, TwistStamped
from nav_msgs.msg import Odometry
from rclpy.duration import Duration
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from rclpy.time import Time
from tf2_ros import Buffer, TransformListener

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'scripts' / 'unicycle'))
from runtime import UnicycleRuntime  # noqa: E402

from .native import COMMISSION_V, COMMISSION_W  # noqa: E402


def yaw_of(q):
    return math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z))


def to_odom(tf, points):
    """Apply a geometry_msgs Transform (planar part) to [n, 2] points."""
    yaw = yaw_of(tf.rotation)
    c, s = math.cos(yaw), math.sin(yaw)
    rot = np.array([[c, -s], [s, c]])
    return points @ rot.T + [tf.translation.x, tf.translation.y]


class UnicyclePolicyNode(Node):
    def __init__(self, opts):
        super().__init__('crowdnav_unicycle_policy')
        self.opts = opts
        self.runtime = UnicycleRuntime(opts.run, opts.ckpt, opts.controller, horizon=opts.horizon,
                                       max_v=opts.max_v, max_w=opts.max_w)
        self.odom = self.goal = None
        self.odom_at = self.scan_at = -math.inf
        self.last_scan = -math.inf
        self.active = False
        self.log = open(opts.log, 'a') if opts.log else None
        self.tf = Buffer()
        self.listener = TransformListener(self.tf, self)
        self.create_subscription(Odometry, '/odom', self.on_odom, qos_profile_sensor_data)
        self.create_subscription(PoseArray, opts.detection_topic, self.on_detections, qos_profile_sensor_data)
        self.create_subscription(PoseStamped, '/crowdnav/goal', self.on_goal, 1)
        topic = '/crowdnav/cmd_vel_requested' if opts.enable_requests else '/crowdnav/cmd_vel_shadow'
        self.pub = self.create_publisher(TwistStamped, topic, 1)
        self.tracks_pub = self.create_publisher(PoseArray, '/crowdnav/tracks', 1)
        self.create_timer(self.runtime.io.command.dt, self.tick)
        mode = 'REQUESTS to the safety gate' if opts.enable_requests else 'SHADOW (no motor requests)'
        self.get_logger().warning(f'{mode}; controller={opts.controller}; speed cap v={opts.max_v} w={opts.max_w}')

    def seconds(self, stamp=None):
        if stamp is None:
            return self.get_clock().now().nanoseconds / 1e9
        return stamp.sec + stamp.nanosec / 1e9

    def fresh(self, header, limit=0.5):
        age = self.seconds() - self.seconds(header.stamp)
        return self.seconds(header.stamp) > 0 and -0.05 <= age <= limit

    def on_odom(self, msg):
        self.odom, self.odom_at = msg, time.monotonic()

    def on_goal(self, msg):
        if msg.header.frame_id not in ('odom', 'map'):
            self.get_logger().error('Goal must be in odom or map')
            return
        self.goal = msg
        self.stop('new goal')

    def on_detections(self, msg):
        try:
            stamp = self.seconds(msg.header.stamp)
            if not self.fresh(msg.header) or stamp <= self.last_scan:
                return
            points = np.array([[p.position.x, p.position.y] for p in msg.poses], dtype=float).reshape(-1, 2)
            if msg.header.frame_id != 'odom' and len(points):
                tf = self.tf.lookup_transform('odom', msg.header.frame_id, Time.from_msg(msg.header.stamp),
                                              timeout=Duration(seconds=0.05)).transform
                points = to_odom(tf, points)
            if not np.isfinite(points).all():
                raise ValueError('Non-finite detection')
            self.runtime.scan(stamp, points)
            self.last_scan, self.scan_at = stamp, time.monotonic()
        except Exception as exc:
            self.get_logger().warning('Detections dropped: ' + str(exc), throttle_duration_sec=2.)

    def goal_xy(self):
        p = self.goal.pose.position
        goal = np.array([p.x, p.y])
        if self.goal.header.frame_id == 'map':
            tf = self.tf.lookup_transform('odom', 'map', Time(), timeout=Duration(seconds=0.)).transform
            goal = to_odom(tf, goal[None])[0]
        return goal

    def publish(self, v, w):
        msg = TwistStamped()
        msg.header.stamp = self.get_clock().now().to_msg()
        msg.header.frame_id = 'base_link'
        msg.twist.linear.x, msg.twist.angular.z = float(v), float(w)
        self.pub.publish(msg)

    def stop(self, reason):
        if self.active:
            self.get_logger().info('Stopping: ' + reason)
        self.active = False
        self.runtime.reset()   # tracks, recurrent state and command history start again
        self.last_scan = -math.inf
        self.publish(0., 0.)

    def tick(self):
        start = time.monotonic()
        try:
            if self.goal is None:
                return self.publish(0., 0.)
            if (self.odom is None or start - self.odom_at > 0.5 or start - self.scan_at > 0.5
                    or self.odom.header.frame_id != 'odom' or not self.fresh(self.odom.header)):
                return self.stop('stale odometry or detections')
            o = self.odom.pose.pose
            pose = (o.position.x, o.position.y, yaw_of(o.orientation))
            twist = (self.odom.twist.twist.linear.x, self.odom.twist.twist.angular.z)
            goal = self.goal_xy()
            distance = math.hypot(goal[0] - pose[0], goal[1] - pose[1])
            if distance < self.opts.goal_radius:
                self.goal = None
                return self.stop(f'goal reached ({distance:.2f} m)')
            now = self.seconds()
            v, w, info = self.runtime.control(now, pose, twist, goal)
            if time.monotonic() - start > self.opts.deadline:
                raise RuntimeError('Control deadline exceeded')
            self.active = True
            v_out, w_out = v, w          # already capped by the runtime
            self.publish(v_out, w_out)
            tracks = self.runtime.tracks(now)
            msg = PoseArray()
            msg.header.stamp, msg.header.frame_id = self.get_clock().now().to_msg(), 'odom'
            for x, y, *_ in tracks:
                p = Pose()
                p.position.x, p.position.y, p.orientation.w = float(x), float(y), 1.
                msg.poses.append(p)
            self.tracks_pub.publish(msg)
            if self.log:
                self.log.write(json.dumps(dict(
                    t=now, pose=pose, twist=twist, goal=goal.tolist(), tracks=tracks.tolist(),
                    proposed=np.asarray(info['proposed']).tolist(), action=np.asarray(info['action']).tolist(),
                    command=list(info['command']), published=[v_out, w_out], intervened=info['intervened'],
                    compute_ms=1e3 * (time.monotonic() - start))) + '\n')
                self.log.flush()
        except Exception as exc:
            self.get_logger().error('Policy unavailable: ' + str(exc))
            self.stop('error')


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--run', default='unicycle_runs/takeover_20261130_empty_replay_s11')
    parser.add_argument('--ckpt', default='best_val.pt')
    parser.add_argument('--controller', choices=('shield', 'adaptive', 'ppo'), default='shield')
    parser.add_argument('--horizon', type=float, default=2.5, help='adaptive planner horizon [s]')
    parser.add_argument('--detection-topic', default='/crowdnav/person_detections')
    parser.add_argument('--goal-radius', type=float, default=0.3)
    parser.add_argument('--deadline', type=float, default=0.2)
    parser.add_argument('--max-v', type=float, default=COMMISSION_V,
                        help='published speed cap; the policy was trained at 0.22 m/s')
    parser.add_argument('--max-w', type=float, default=COMMISSION_W)
    parser.add_argument('--enable-requests', action='store_true')
    parser.add_argument('--log')
    opts, ros_args = parser.parse_known_args()
    if not 0 < opts.max_v <= 0.22 or not 0 < opts.max_w <= 1.82:
        parser.error('Speed caps must be within the trained limits (0.22 m/s, 1.82 rad/s)')
    rclpy.init(args=ros_args)
    node = UnicyclePolicyNode(opts)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.publish(0., 0.)
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
