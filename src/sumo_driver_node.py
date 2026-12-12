#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sumo_driver_node.py - camera-only sumo behaviour for the JetBot.

    camera/image_raw (Image) --> sumo_net.onnx (cv2.dnn, CPU) --> cmd_vel (Twist)

No odometry, no poses: only the camera image. Python 3.6 compatible, needs only
rclpy + numpy + OpenCV (no torch), so it runs inside the Jazzy container on the Nano.
Copy sumo_driver_node.py, sumo_train.py (for prep()) and sumo_net.onnx to the bot.

Real bot (next to jetbot_camera_node.py + jetbot_motor_driver.py):
    python3 sumo_driver_node.py --ros-args -p model:=/jetbot/sumo_net.onnx
Sim (one per robot):
    ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true

Behaviour, in priority order:
  1. opponent close in front    -> ram at full speed (edge ahead doesn't matter, it's behind them)
  2. ring edge close ahead       -> back off and turn
  3. opponent visible            -> drive at it, steer to keep it centred
  4. nothing                     -> turn on the spot (towards where it was last seen)
"""
import math
import os
import sys
import time

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from sensor_msgs.msg import Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_train import SCALE, prep, sim_to_fisheye  # noqa: E402


def default_model():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('jetbot_digitaltwin'), 'models', 'sumo_net.onnx')
    except Exception:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), 'sumo_net.onnx')


class SumoDriver(Node):
    def __init__(self):
        super().__init__('sumo_driver')
        p = self.declare_parameter
        self.net = cv2.dnn.readNetFromONNX(p('model', default_model()).value)
        self.max_speed = float(p('max_speed', 0.35).value)    # m/s, real motor driver: max_wheel_speed 0.4
        self.cruise = float(p('cruise_speed', 0.25).value)
        self.kp = float(p('kp', 2.5).value)                   # rad/s per unit image offset
        self.push_dist = float(p('push_dist', 0.35).value)    # m: closer -> ram
        self.edge_stop = float(p('edge_stop', 0.12).value)    # m: closer -> back off
        self.search_w = float(p('search_w', 2.0).value)
        self.vis_thresh = float(p('vis_thresh', 0.5).value)
        self.back_time = float(p('back_time', 0.5).value)     # s of backing off after seeing the edge
        self.stuck_time = float(p('stuck_time', 1.5).value)   # s of pushing in contact before wiggling (0 = never)
        self.contact_dist = float(p('contact_dist', 0.16).value)  # m camera -> opponent centre when touching
        self.wiggle_w = float(p('wiggle_w', 3.0).value)       # rad/s turn while wiggling
        self.wiggle_period = float(p('wiggle_period', 0.6).value)
        self.sim = bool(p('sim', False).value)                # Gazebo pinhole -> fisheye like the collector
        self.last_side = 1.0
        self.back_until = 0.0
        self.ram_since = None
        self.last_log = 0.0
        self.pub = self.create_publisher(Twist, 'cmd_vel', 1)
        self.create_subscription(Image, 'camera/image_raw', self.on_image, 1)
        self.get_logger().info('sumo driver ready')

    def infer(self, msg):
        img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
        if msg.encoding == 'rgb8':
            img = img[:, :, ::-1]
        if self.sim:
            img = sim_to_fisheye(img)
        x = prep(img).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        self.net.setInput(np.ascontiguousarray(x))
        o = self.net.forward()[0]
        vis = 1.0 / (1.0 + math.exp(-float(o[0])))
        return vis > self.vis_thresh, float(np.clip(o[1], -1, 1)), float(o[2]) * SCALE, float(o[3]) * SCALE

    def on_image(self, msg):
        vis, ox, dist, edge = self.infer(msg)
        v, w = decide(self, vis, ox, dist, edge, time.monotonic())
        t = Twist()
        t.linear.x, t.angular.z = v, w
        self.pub.publish(t)
        if time.monotonic() - self.last_log > 1.0:
            self.last_log = time.monotonic()
            self.get_logger().info('opp %s x=%+.2f d=%.2fm  edge=%.2fm  ->  v=%+.2f w=%+.2f'
                                   % ('YES' if vis else 'no ', ox, dist, edge, v, w))


def decide(s, vis, ox, dist, edge, now):
    """Pure policy (s = parameters + small state). Returns (v, w)."""
    if vis:
        s.last_side = -1.0 if ox > 0 else 1.0
    if vis and dist < s.push_dist:
        # head-on pushes between equal robots stall (same weight, same grip). If ramming
        # takes longer than stuck_time, wiggle: shift the contact point to twist them loose.
        if dist > s.contact_dist:
            s.ram_since = None
        elif s.ram_since is None:
            s.ram_since = now
        t = now - s.ram_since if s.ram_since is not None else 0.0
        if s.stuck_time > 0 and t > s.stuck_time:
            phase = int((t - s.stuck_time) / (s.wiggle_period / 2)) % 2
            return s.max_speed, s.wiggle_w * (1 if phase else -1)
        return s.max_speed, -s.kp * ox
    s.ram_since = None
    if now < s.back_until:
        return -0.15, s.search_w * s.last_side
    if edge < s.edge_stop:
        s.back_until = now + s.back_time
        return -0.15, s.search_w * s.last_side
    if vis:
        return s.cruise + (s.max_speed - s.cruise) * (1 - abs(ox)), -s.kp * ox
    return 0.0, s.search_w * s.last_side


def selftest():
    class S(object):
        max_speed, cruise, kp, push_dist, edge_stop, search_w, back_time = 0.35, 0.25, 2.5, 0.35, 0.12, 2.0, 0.5
        last_side, back_until, ram_since = 1.0, 0.0, None
        stuck_time, wiggle_w, wiggle_period, contact_dist = 1.5, 3.0, 0.6, 0.16
    s = S()
    assert decide(s, True, 0.0, 0.2, 0.05, 0.0) == (0.35, 0.0)        # close opponent: ram, even at the edge
    assert decide(s, True, 0.0, 0.25, 0.5, 5.0) == (0.35, 0.0)        # not touching yet: never wiggle
    assert decide(s, True, 0.0, 0.1, 0.5, 6.0) == (0.35, 0.0)         # contact, still ramming
    assert decide(s, True, 0.0, 0.1, 0.5, 7.6)[1] == -3.0             # stuck -> wiggle ...
    assert decide(s, True, 0.0, 0.1, 0.5, 7.9)[1] == 3.0              # ... the other way
    s.ram_since = None
    v, w = decide(s, True, 0.5, 0.8, 1.0, 0.0)
    assert v > 0 and w < 0                                             # opponent right -> turn right (w < 0)
    v, w = decide(s, False, 0.0, 0.0, 0.05, 1.0)
    assert v < 0 and w < 0                                             # edge -> back off, turn to last seen side
    assert decide(s, False, 0.0, 0.0, 1.0, 1.2)[0] < 0                 # still backing off
    assert decide(s, False, 0.0, 0.0, 1.0, 2.0) == (0.0, -2.0)         # then search towards last side
    print('selftest ok')


def main():
    if '--selftest' in sys.argv:
        return selftest()
    rclpy.init()
    node = SumoDriver()
    try:
        rclpy.spin(node)
    except KeyboardInterrupt:
        pass
    finally:
        if rclpy.ok():
            node.pub.publish(Twist())                         # stop (the motor watchdog would too)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
