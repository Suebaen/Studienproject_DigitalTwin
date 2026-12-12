#!/usr/bin/env python3
"""Sim referee: plays sumo rounds and counts who pushes whom out of the ring.

The referee uses true poses (it is the judge, not a robot). The robots are driven
by whatever runs on /jetbot_N/cmd_vel, e.g. sumo_driver_node.py per robot.

    ros2 launch jetbot_digitaltwin sumo.launch.py
    ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_1 -p sim:=true
    ros2 run jetbot_digitaltwin sumo_driver_node.py --ros-args -r __ns:=/jetbot_2 -p sim:=true   # optional
    ros2 run jetbot_digitaltwin sumo_referee.py --ros-args -p rounds:=20 -p opponent:=jetbot_2 -p use_sim_time:=true

With use_sim_time:=true (drivers too) all timing is sim time: results do not depend on PC load.

Rounds start like real sumo: robots 0.6 m apart, random facing (so they must search).
A robot loses when its centre leaves the ring. Round timeout = draw.
"""
import math
import os
import random
import sys

import rclpy
from rclpy.node import Node
from tf2_msgs.msg import TFMessage

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_dataset_collector import PARK, RING_C, RING_R, SELF, Z_RING, pose_txt, set_poses  # noqa: E402


def main():
    rclpy.init()
    node = Node('sumo_referee')
    rounds = node.declare_parameter('rounds', 20).value
    opp = node.declare_parameter('opponent', 'jetbot_2').value     # any name from PARK
    timeout = node.declare_parameter('timeout', 30.0).value
    random.seed(node.declare_parameter('seed', 1).value)            # same start positions -> fair A/B tests
    poses = {}

    def on_pose(msg):
        for t in msg.transforms:
            poses[t.child_frame_id] = (t.transform.translation.x, t.transform.translation.y)
    node.create_subscription(TFMessage, '/sumo/poses', on_pose, 10)

    # out = touches the floor outside the white circle: centre closer than half the wheel track to the edge
    out_margin = float(node.declare_parameter('out_margin', 0.06).value)
    first_to = int(node.declare_parameter('first_to', 0).value)    # >0: match ends when one bot has that many wins
    score = {SELF: 0, opp: 0, 'draw': 0}
    while node.get_clock().now().nanoseconds == 0:             # use_sim_time: wait for the first /clock
        rclpy.spin_once(node, timeout_sec=0.1)
    for r in range(rounds):
        a = random.uniform(-math.pi, math.pi)                  # start line orientation
        p1 = (RING_C[0] - 0.3 * math.cos(a), RING_C[1] - 0.3 * math.sin(a))
        p2 = (RING_C[0] + 0.3 * math.cos(a), RING_C[1] + 0.3 * math.sin(a))
        req = [pose_txt(SELF, p1[0], p1[1], Z_RING, random.uniform(-math.pi, math.pi)),
               pose_txt(opp, p2[0], p2[1], Z_RING, random.uniform(-math.pi, math.pi))]
        req += [pose_txt(n, p[0], p[1], p[2], 0.0) for n, p in PARK.items() if n != opp]
        set_poses(req, node)
        poses.clear()

        def now():
            return node.get_clock().now().nanoseconds * 1e-9
        t0 = now()
        winner = 'draw'
        start = {}
        while now() - t0 < timeout:
            rclpy.spin_once(node, timeout_sec=0.05)
            if now() - t0 < 0.5 or SELF not in poses or opp not in poses:
                continue                                      # let the teleport settle
            start = start or dict(poses)
            out = [n for n in (SELF, opp)
                   if math.hypot(poses[n][0] - RING_C[0], poses[n][1] - RING_C[1]) > RING_R - out_margin]
            if out:
                winner = 'draw' if len(out) == 2 else (opp if out[0] == SELF else SELF)
                break
        moved = max(math.hypot(poses[n][0] - start[n][0], poses[n][1] - start[n][1]) for n in start) if start else 0
        if winner == 'draw' and now() - t0 >= timeout and moved < 0.02:
            # nobody moved a whole round: drivers not running or a lost ign-transport connection
            # (cmd_vel never reaches DiffDrive under heavy load). Don't count it as a draw.
            node.get_logger().error('round %d: no robot moved - drivers running? restart the sim' % (r + 1))
            print('ABORTED', score)
            rclpy.shutdown()
            sys.exit(1)
        score[winner] += 1
        node.get_logger().info('round %d: %s (%.1f s)  score %s' % (r + 1, winner, now() - t0, score))
        if first_to and max(score[SELF], score[opp]) >= first_to:
            break
    print('FINAL', score)
    rclpy.shutdown()


if __name__ == '__main__':
    main()
