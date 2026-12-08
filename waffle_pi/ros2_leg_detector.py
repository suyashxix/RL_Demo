"""ROS 2 node: geometric LiDAR person detector (waffle_pi/leg_detector.py) -> PoseArray.

Perception only; never publishes motor commands. Detections keep the scan's header (frame and stamp);
the policy node transforms them into the odometry frame with TF.

    python -m waffle_pi.ros2_leg_detector [--params detector.json] [--input-topic /scan]
"""
import argparse
import json
import math
import time

import rclpy
from geometry_msgs.msg import Pose, PoseArray
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import LaserScan

from .leg_detector import LegDetectorParams, detect_people


class LegDetectorNode(Node):
    def __init__(self, args):
        super().__init__('crowdnav_leg_detector')
        self.args = args
        self.params = LegDetectorParams(**args.params) if args.params else LegDetectorParams()
        self.last_stamp = None
        self.pub = self.create_publisher(PoseArray, args.output_topic, qos_profile_sensor_data)
        self.create_subscription(LaserScan, args.input_topic, self.on_scan, qos_profile_sensor_data)
        self.get_logger().info(f'Leg detector on {args.input_topic} -> {args.output_topic}: {self.params.as_dict()}')

    def on_scan(self, msg):
        try:
            start = time.monotonic()
            stamp = msg.header.stamp.sec + msg.header.stamp.nanosec / 1e9
            now = self.get_clock().now().nanoseconds / 1e9
            if not msg.header.frame_id or stamp <= 0 or not -0.05 <= now - stamp <= self.args.max_age:
                raise ValueError('Stale or invalid scan header')
            if self.last_stamp is not None and stamp <= self.last_stamp:
                raise ValueError('Repeated or out-of-order scan')
            self.last_stamp = stamp
            people = detect_people(msg.ranges, msg.angle_min, msg.angle_increment, self.params,
                                   sensor_range=(msg.range_min, msg.range_max))
            if time.monotonic() - start > self.args.deadline:
                raise RuntimeError('Detector exceeded its deadline')
            out = PoseArray()
            out.header = msg.header
            for x, y in people:
                pose = Pose()
                pose.position.x, pose.position.y = float(x), float(y)
                pose.orientation.w = 1.
                out.poses.append(pose)
            self.pub.publish(out)
        except Exception as exc:
            # Never publish a false empty crowd when detection failed.
            self.get_logger().warning('Person detections unavailable: ' + str(exc), throttle_duration_sec=2.)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--params', help='JSON file with LegDetectorParams overrides')
    parser.add_argument('--input-topic', default='/scan')
    parser.add_argument('--output-topic', default='/crowdnav/person_detections')
    parser.add_argument('--max-age', type=float, default=0.5)
    parser.add_argument('--deadline', type=float, default=0.05)
    args, ros_args = parser.parse_known_args()
    if args.params:
        with open(args.params) as handle:
            args.params = json.load(handle)
        for key in ('leg_width', 'pair_width'):
            if key in args.params:
                args.params[key] = tuple(args.params[key])
    if not all(math.isfinite(v) and v > 0 for v in (args.max_age, args.deadline)):
        parser.error('max-age and deadline must be positive')
    rclpy.init(args=ros_args)
    node = LegDetectorNode(args)
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == '__main__':
    main()
