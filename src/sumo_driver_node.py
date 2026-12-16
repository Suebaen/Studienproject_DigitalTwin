#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sumo_driver_node.py - camera-only sumo behaviour for the JetBot.

    camera/image_raw (Image) --> sumo_net.onnx (cv2.dnn, CPU) --> cmd_vel (Twist)

No odometry, no poses: only the camera image. Python 3.6 compatible, needs only
rclpy + numpy + OpenCV (no torch), so it runs inside the Jazzy container on the Nano.
Copy sumo_driver_node.py, sumo_train.py (for prep()) and sumo_net.onnx to the bot.

Real bot, run in the VM (ROS_DOMAIN_ID=42, bot runs start_all.sh). DRY by default on the real bot:
only prints what it would do, publishes nothing. dry:=false really drives (bot jacked up first!):
    python3 src/sumo_driver_node.py --ros-args -p topic:=/camera/image_raw/compressed
    python3 src/sumo_driver_node.py --ros-args -p topic:=/camera/image_raw/compressed -p dry:=false
Sim (one per robot):
    ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true -p use_sim_time:=true

Behaviour, in priority order:
  0. (v2 model + dodge:=true only) opponent close and charging straight at us -> matador:
     dodge sideways, then hit its flank. Off by default: it lost 27:60 against v1 in the sim
  1. opponent close in front    -> ram at full speed (edge ahead doesn't matter, it's behind them);
                                   stuck in contact for stuck_time -> wiggle while pushing
  2. ring edge close ahead       -> back off and turn
  3. opponent visible            -> drive at it, steer to keep it centred
  4. nothing                     -> turn on the spot (towards where it was last seen)
The model file decides v1/v2: v2 has 6 outputs (+ opponent heading), see sumo_train.py --heading.
"""
import math
import os
import sys
import threading

import cv2
import numpy as np
import rclpy
from geometry_msgs.msg import Twist
from rclpy.node import Node
from rclpy.qos import qos_profile_sensor_data
from sensor_msgs.msg import CompressedImage, Image

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_train import SCALE, msg_to_bgr, prep, real_px, sim_to_fisheye, sim_to_real  # noqa: E402


def default_model():
    here = os.path.dirname(os.path.realpath(__file__))
    cands = [os.path.join(here, 'sumo_net.onnx'), os.path.join(here, '..', 'models', 'sumo_net.onnx')]
    try:
        from ament_index_python.packages import get_package_share_directory
        cands.append(os.path.join(get_package_share_directory('jetbot_digitaltwin'), 'models', 'sumo_net.onnx'))
    except Exception:
        pass
    return next((c for c in cands if os.path.exists(c)), cands[-1])


class SumoDriver(Node):
    def __init__(self):
        super().__init__('sumo_driver')
        p = self.declare_parameter
        self.net = cv2.dnn.readNetFromONNX(p('model', default_model()).value)
        self.max_speed = float(p('max_speed', 0.35).value)    # m/s, real motor driver: max_wheel_speed 0.4
        self.cruise = float(p('cruise_speed', 0.35).value)    # v2 duel: faster approach wins
        self.kp = float(p('kp', 2.5).value)                   # rad/s per unit image offset
        self.push_dist = float(p('push_dist', 0.35).value)    # m: closer -> ram
        self.edge_stop = float(p('edge_stop', 0.12).value)    # m: closer -> back off
        self.search_w = float(p('search_w', 3.5).value)       # rad/s turning while searching
        self.vis_thresh = float(p('vis_thresh', 0.5).value)
        self.back_time = float(p('back_time', 0.5).value)     # s of backing off after seeing the edge
        self.stuck_time = float(p('stuck_time', 1.5).value)   # s of pushing in contact before wiggling (0 = never)
        self.contact_dist = float(p('contact_dist', 0.16).value)  # m camera -> opponent centre when touching
        self.wiggle_w = float(p('wiggle_w', 3.0).value)       # rad/s turn while wiggling
        self.wiggle_period = float(p('wiggle_period', 0.6).value)
        self.sim = bool(p('sim', False).value)                # Gazebo pinhole -> real camera like the training
        self.fisheye = bool(p('fisheye', False).value)        # sim only: v1..v3m saw the round sim fisheye
        self.show = bool(p('show', False).value)              # window: camera + what the net sees
        # real bot: wait for 'go' + Enter in the terminal, 'stop' pauses again (sim: drives at once)
        self.armed = self.sim or not bool(p('wait_go', True).value)
        self.dry = bool(p('dry', not self.sim).value)         # real bot: only print, never drive unless dry:=false
        topic = p('topic', 'camera/image_raw').value          # real bot over the network: .../compressed
        # matador (v2 model only): dodge an opponent that charges straight at us
        self.dodge = bool(p('dodge', False).value)            # off: lost 27:60 in the sim duel
        self.dodge_dist = float(p('dodge_dist', 0.45).value)  # m: start dodging when it is closer
        self.dodge_cos = float(p('dodge_cos', 0.7).value)     # how straight it must face us (1 = exactly)
        self.dodge_time = float(p('dodge_time', 0.6).value)
        self.dodge_w = float(p('dodge_w', 3.0).value)
        self.dodge_v = float(p('dodge_v', 0.3).value)
        self.dodge_cooldown = float(p('dodge_cooldown', 2.0).value)
        self.dodge_until = 0.0
        self.dodge_dir = 1.0
        self.dodge_next = 0.0
        self.last_side = 1.0
        self.back_until = 0.0
        self.ram_since = None
        self.last_log = 0.0
        self.mode = self.last_mode = ''
        self.pub = None if self.dry else self.create_publisher(Twist, 'cmd_vel', 1)
        self.jpeg = topic.endswith('compressed')
        self.create_subscription(CompressedImage if self.jpeg else Image, topic, self.on_image,
                                 qos_profile_sensor_data if self.jpeg else 1)
        self.get_logger().info('sumo driver ready on %s - %s' % (
            topic, 'DRY: prints only, publishes nothing' if self.dry else 'DRIVING on cmd_vel'))
        if self.pub and not self.armed:
            self.get_logger().warn("standing still - type 'go' + Enter to drive, 'stop' + Enter to pause")
            threading.Thread(target=self.read_keys, daemon=True).start()

    def read_keys(self):
        for line in sys.stdin:
            cmd = line.strip().lower()
            if cmd in ('go', 'stop'):
                self.armed = cmd == 'go'
                self.get_logger().warn('GO - driving' if self.armed else "STOP - standing still, 'go' to continue")

    def infer(self, msg):
        img = cv2.imdecode(np.frombuffer(msg.data, np.uint8), cv2.IMREAD_COLOR) if self.jpeg else msg_to_bgr(msg)
        if self.sim:
            img = sim_to_fisheye(img) if self.fisheye else sim_to_real(sim_to_fisheye(img))
        x = prep(img).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
        self.net.setInput(np.ascontiguousarray(x))
        o = self.net.forward()[0]
        vis = 1.0 / (1.0 + math.exp(-float(o[0])))
        facing = None
        if len(o) >= 6:                                        # v2: opponent heading
            facing = float(o[4]) / max(1e-6, math.hypot(float(o[4]), float(o[5])))
        self.last_img = img
        return (vis > self.vis_thresh, float(np.clip(o[1], -1, 1)), float(o[2]) * SCALE,
                float(o[3]) * SCALE, facing)

    def on_image(self, msg):
        vis, ox, dist, edge, facing = self.infer(msg)
        now = self.get_clock().now().nanoseconds * 1e-9        # sim time with use_sim_time:=true
        v, w = decide(self, vis, ox, dist, edge, now, facing)
        if self.pub:
            t = Twist()
            if self.armed:
                t.linear.x, t.angular.z = v, w
            else:                                              # waiting for 'go': keep the motors stopped
                self.mode = 'WAIT/' + self.mode
            self.pub.publish(t)
        if abs(now - self.last_log) > (0.25 if self.dry else 1.0) or self.mode != self.last_mode:
            self.last_log, self.last_mode = now, self.mode
            self.get_logger().info('%-8s opp %s x=%+.2f d=%.2fm facing=%s  edge=%.2fm  ->  v=%+.2f w=%+.2f  (%s)'
                                   % (self.mode, 'YES' if vis else 'no ', ox, dist,
                                      '-' if facing is None else '%+.1f' % facing, edge, v, w, motion(v, w)))
        if self.show:
            self.draw(vis, ox, dist, edge, v, w)

    def draw(self, vis, ox, dist, edge, v, w):
        img = cv2.resize(self.last_img, (640, 480))
        if vis:                                                # where the net thinks the opponent is
            x = int(round(real_px(ox, 640)))
            cv2.line(img, (x, 0), (x, 479), (0, 0, 255), 2)
            cv2.putText(img, '%.2f m' % dist, (min(x + 5, 560), 470), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 255), 2)
        cv2.rectangle(img, (0, 0), (640, 30), (0, 0, 0), -1)
        cv2.putText(img, '%s  opp %s  edge %.2f m  v %+.2f w %+.2f' % (self.mode, 'YES' if vis else 'no', edge, v, w),
                    (6, 21), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 255, 0) if vis else (200, 200, 200), 2)
        cv2.imshow('sumo_driver', img)
        cv2.waitKey(1)


def motion(v, w):
    """(v, w) in words for the dry-run log."""
    a = 'forward' if v > 0.02 else 'backward' if v < -0.02 else 'on the spot'
    b = 'straight' if abs(w) < 0.3 else ('left' if w > 0 else 'right') + (' hard' if abs(w) > 2 else '')
    return a + ', ' + b


def decide(s, vis, ox, dist, edge, now, facing=None):
    """Pure policy (s = parameters + small state). Returns (v, w). facing: None (v1 model)
    or cos of the opponent heading towards us (+1 = it charges straight at us)."""
    if vis:
        s.last_side = -1.0 if ox > 0 else 1.0
    if now < s.dodge_until:
        if edge >= s.edge_stop:
            s.mode = 'DODGE'
            return s.dodge_v, s.dodge_dir * s.dodge_w
        s.dodge_until = 0.0                                   # edge ahead: stop dodging
    if (facing is not None and s.dodge and vis and facing > s.dodge_cos and now >= s.dodge_next
            and s.contact_dist < dist < s.dodge_dist and edge > 2 * s.edge_stop):
        s.dodge_dir = 1.0 if ox >= 0 else -1.0                # opponent right -> swerve left
        s.dodge_until, s.dodge_next = now + s.dodge_time, now + s.dodge_time + s.dodge_cooldown
        s.last_side = -s.dodge_dir                            # afterwards search back towards it
        s.mode = 'DODGE'
        return s.dodge_v, s.dodge_dir * s.dodge_w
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
            s.mode = 'WIGGLE'
            return s.max_speed, s.wiggle_w * (1 if phase else -1)
        s.mode = 'RAM'
        return s.max_speed, -s.kp * ox
    s.ram_since = None
    if now < s.back_until:
        s.mode = 'EDGE'
        return -0.15, s.search_w * s.last_side
    if edge < s.edge_stop:
        s.back_until = now + s.back_time
        s.mode = 'EDGE'
        return -0.15, s.search_w * s.last_side
    if vis:
        s.mode = 'CHASE'
        return s.cruise + (s.max_speed - s.cruise) * (1 - abs(ox)), -s.kp * ox
    s.mode = 'SEARCH'
    return 0.0, s.search_w * s.last_side


def selftest():
    class S(object):
        max_speed, cruise, kp, push_dist, edge_stop, search_w, back_time = 0.35, 0.25, 2.5, 0.35, 0.12, 2.0, 0.5
        last_side, back_until, ram_since = 1.0, 0.0, None
        stuck_time, wiggle_w, wiggle_period, contact_dist = 1.5, 3.0, 0.6, 0.16
        dodge, dodge_dist, dodge_cos, dodge_time, dodge_w, dodge_v, dodge_cooldown = True, 0.45, 0.7, 0.6, 3.0, 0.3, 2.0
        dodge_until, dodge_dir, dodge_next = 0.0, 1.0, 0.0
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
    # v2: charging opponent slightly right -> swerve left, then search back to the right
    assert decide(s, True, 0.1, 0.3, 1.0, 10.0, facing=0.9) == (0.3, 3.0)
    assert decide(s, False, 0.0, 0.0, 1.0, 10.3, facing=None) == (0.3, 3.0)   # still dodging
    assert decide(s, False, 0.0, 0.0, 1.0, 10.7) == (0.0, -2.0)              # search right
    assert decide(s, True, 0.1, 0.3, 1.0, 11.0, facing=0.9)[1] != 3.0        # cooldown: no new dodge
    assert decide(s, True, 0.1, 0.3, 1.0, 20.0, facing=0.2)[0] == 0.35       # shows its side: attack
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
        if rclpy.ok() and node.pub:
            node.pub.publish(Twist())                         # stop (the motor watchdog would too)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == '__main__':
    main()
