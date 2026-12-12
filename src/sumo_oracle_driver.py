#!/usr/bin/env python3
"""sumo_oracle_driver.py - sparring partner for the sim: same driving rules as sumo_driver_node.py,
but instead of a camera net it gets PERFECT perception from the true sim poses (/sumo/poses):
exactly the values a flawless net would output (same 160 deg field of view, same distances).

Use it to train against a strong opponent, e.g. the Manta:
    ros2 launch jetbot_digitaltwin sumo.launch.py bot2:=jetbot_mod_manta
    ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true -p use_sim_time:=true
    ros2 run jetbot_digitaltwin sumo_oracle_driver.py --ros-args -p robot:=jetbot_2 -p opponent:=jetbot_1 -p use_sim_time:=true

Driving parameters: same names and defaults as sumo_driver_node.py (only the camera ones are missing).
"""
import math
import os
import sys

import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_dataset_collector import labels  # noqa: E402
from sumo_driver_node import decide  # noqa: E402

PARAMS = dict(max_speed=0.35, cruise_speed=0.35, kp=2.5, push_dist=0.35, edge_stop=0.12, search_w=3.5,
              back_time=0.5, stuck_time=1.5, contact_dist=0.16, wiggle_w=3.0, wiggle_period=0.6)


class Oracle(Node):
    def __init__(self):
        super().__init__('sumo_oracle_driver')
        self.me = self.declare_parameter('robot', 'jetbot_2').value
        self.opp = self.declare_parameter('opponent', 'jetbot_1').value
        for k, v in PARAMS.items():
            setattr(self, 'cruise' if k == 'cruise_speed' else k, float(self.declare_parameter(k, v).value))
        self.dodge = False                                   # decide() state, see sumo_driver_node.py
        self.dodge_until = self.dodge_next = self.back_until = 0.0
        self.dodge_dir, self.last_side, self.ram_since = 1.0, 1.0, None
        self.poses = {}
        self.pub = self.create_publisher(Twist, '/%s/cmd_vel' % self.me, 1)
        self.create_subscription(TFMessage, '/sumo/poses', self.on_poses, 10)
        self.create_timer(1.0 / 15, self.step)               # same rate as the camera

    def on_poses(self, msg):
        for t in msg.transforms:
            q = t.transform.rotation
            self.poses[t.child_frame_id] = (t.transform.translation.x, t.transform.translation.y,
                                            math.atan2(2 * (q.w * q.z + q.x * q.y), 1 - 2 * (q.y * q.y + q.z * q.z)))

    def step(self):
        if self.me not in self.poses or self.opp not in self.poses:
            return
        sx, sy, syaw = self.poses[self.me]
        ox, oy, _ = self.poses[self.opp]
        vis, x, d, e = labels(sx, sy, syaw, ox, oy)
        v, w = decide(self, bool(vis), x, d, e, self.get_clock().now().nanoseconds * 1e-9)
        t = Twist()
        t.linear.x, t.angular.z = v, w
        self.pub.publish(t)


def main():
    rclpy.init()
    node = Oracle()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
