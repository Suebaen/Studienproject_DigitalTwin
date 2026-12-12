#!/usr/bin/env python3
"""Generate a labelled camera dataset for JetBot sumo in Gazebo.

Needs the sim running:  ros2 launch jetbot_digitaltwin sumo.launch.py

Loop: teleport jetbot_1 (camera) and one random opponent (plain JetBot or an
armored variant) to random poses, wait for a fresh camera frame, save it and
label it from the known poses. The robot itself later only sees the image.

    ros2 run jetbot_digitaltwin sumo_dataset_collector.py --ros-args -p samples:=20000 -p out_dir:=$HOME/sumo_dataset

Labels (labels.csv), all from jetbot_1's point of view:
  opp_visible  1 if the opponent is inside the ring AND inside the camera FOV
  opp_x        opponent bearing in the image, -1 = left edge .. +1 = right edge (0 if not visible)
  opp_dist     camera -> opponent centre in m
  edge_dist    m from the front bumper to the ring edge straight ahead (capped at EDGE_MAX)

Self-check of the label geometry (no ROS needed):  python3 sumo_dataset_collector.py --selftest
"""
import csv
import math
import re
import os
import random
import shutil
import subprocess
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_train import HALF_FOV, sim_to_fisheye  # noqa: E402

# Must match gazebo/worlds/jetbot_labor.sdf and gazebo/models/jetbot/model.sdf
WORLD = 'jetbot_labor'
RING_C = (-2.2, 0.5)
RING_R = 0.75
PLAY_R = 0.66                      # robot centre radius that keeps the wheels on the ring
CAM_X = 0.078                      # camera ahead of the wheel axis
FRONT = 0.07                       # front bumper ahead of the wheel axis
MIN_SEP = 0.17                     # closer than this the robots overlap
EDGE_MAX = 1.5
Z_RING, Z_FLOOR = 0.012, 0.002

SELF = 'jetbot_1'


def _world_file():
    try:
        from ament_index_python.packages import get_package_share_directory
        return os.path.join(get_package_share_directory('jetbot_digitaltwin'), 'gazebo', 'worlds', 'jetbot_labor.sdf')
    except Exception:
        return os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'gazebo', 'worlds', 'jetbot_labor.sdf')


def _garage():
    """opponent name -> parking pose under the floor, read from the world file (make_variants.py writes it)."""
    import re
    park = {'jetbot_2': (-0.9, -3.0, -1.99)}   # garage platform: x -5.35..-0.55, y -3.8..-2.2
    for name, pose in re.findall(r'<name>(opp_\w+)</name>\s*<pose>([^<]+)</pose>', open(_world_file()).read()):
        park[name] = tuple(float(q) for q in pose.split()[:3])
    return park


PARK = _garage()


def wrap(a):
    return math.atan2(math.sin(a), math.cos(a))


def labels(sx, sy, syaw, ox, oy):
    cx, cy = sx + CAM_X * math.cos(syaw), sy + CAM_X * math.sin(syaw)
    dist = math.hypot(ox - cx, oy - cy)
    bearing = wrap(math.atan2(oy - cy, ox - cx) - syaw)          # + = left
    in_ring = math.hypot(ox - RING_C[0], oy - RING_C[1]) < RING_R
    visible = in_ring and abs(bearing) < HALF_FOV * 0.95
    opp_x = max(-1.0, min(1.0, -bearing / HALF_FOV)) if visible else 0.0
    # ray from robot centre along heading -> ring circle (robot is inside, take + root)
    px, py = sx - RING_C[0], sy - RING_C[1]
    dx, dy = math.cos(syaw), math.sin(syaw)
    pd = px * dx + py * dy
    t = -pd + math.sqrt(max(0.0, pd * pd - (px * px + py * py - RING_R * RING_R)))
    edge = max(0.0, min(EDGE_MAX, t - FRONT))
    return int(visible), opp_x, dist, edge


def facing(sx, sy, ox, oy, oyaw):
    """Opponent heading relative to the line opponent -> us: (cos, sin).
    cos = +1 it drives straight at us, -1 it shows us its back, sin = +-1 we see its side."""
    phi = wrap(oyaw - math.atan2(sy - oy, sx - ox))
    return math.cos(phi), math.sin(phi)


def in_ring_point(rmax, rmin=0.0):
    r = math.sqrt(random.uniform(rmin ** 2, rmax ** 2))
    a = random.uniform(-math.pi, math.pi)
    return RING_C[0] + r * math.cos(a), RING_C[1] + r * math.sin(a), a


def sample_scene(min_sep=MIN_SEP):
    """Return (sx, sy, syaw, ox, oy, oyaw, oz). min_sep: centre distance, larger with wedge mods
    (teleporting bodies into each other makes Gazebo push them apart -> wrong labels)."""
    while True:
        if random.random() < 0.2:                 # near the edge, facing outwards
            sx, sy, a = in_ring_point(PLAY_R, 0.45)
            syaw = a + random.uniform(-1.0, 1.0)
        else:
            sx, sy, _ = in_ring_point(PLAY_R)
            syaw = random.uniform(-math.pi, math.pi)
        mode, oz = random.random(), Z_RING
        if mode < 0.55:                           # opponent somewhere in view (1/4 of it close: hard case)
            near = random.random() < 0.25
            b, d = random.uniform(-HALF_FOV, HALF_FOV), random.uniform(min_sep, 0.45 if near else 1.4)
            ox, oy = sx + d * math.cos(syaw + b), sy + d * math.sin(syaw + b)
            if math.hypot(ox - RING_C[0], oy - RING_C[1]) > PLAY_R:
                continue
        elif mode < 0.9:                          # anywhere in the ring
            ox, oy, _ = in_ring_point(PLAY_R)
        else:                                     # already pushed out (= won, stop chasing)
            ox, oy, _ = in_ring_point(1.4, 0.85)
            oz = Z_FLOOR
        if math.hypot(ox - sx, oy - sy) >= min_sep:
            return sx, sy, syaw, ox, oy, random.uniform(-math.pi, math.pi), oz


def pose_txt(name, x, y, z, yaw):
    return ('pose {name: "%s" position {x: %f y: %f z: %f} orientation {z: %f w: %f}}'
            % (name, x, y, z, math.sin(yaw / 2), math.cos(yaw / 2)))


def _set_poses_ros(poses, node):
    """Teleport through the bridge's set_pose service (sumo.launch.py). False = not available."""
    from ros_gz_interfaces.srv import SetEntityPose
    if not hasattr(node, '_set_pose_cli'):
        node._set_pose_cli = node.create_client(SetEntityPose, '/world/%s/set_pose' % WORLD)
        node._set_pose_ok = node._set_pose_cli.wait_for_service(timeout_sec=5.0)
    if not node._set_pose_ok:
        return False
    import rclpy
    for txt in poses:
        m = re.match(r'pose \{name: "(\w+)" position \{x: (\S+) y: (\S+) z: (\S+)\} orientation \{z: (\S+) w: (\S+)\}\}', txt)
        r = SetEntityPose.Request()
        r.entity.name, r.entity.type = m.group(1), 2                       # 2 = MODEL
        r.pose.position.x, r.pose.position.y, r.pose.position.z = (float(v) for v in m.group(2, 3, 4))
        r.pose.orientation.z, r.pose.orientation.w = float(m.group(5)), float(m.group(6))
        for _ in range(10):
            f = node._set_pose_cli.call_async(r)
            rclpy.spin_until_future_complete(node, f, timeout_sec=2.0)
            if f.done() and f.result() is not None and f.result().success:
                break
        else:
            raise RuntimeError('set_pose failed for ' + m.group(1))
    return True


def set_poses(poses, node=None):
    """poses: list of pose_txt(). With a node: ROS service if the bridge offers it, else the CLI."""
    if node is not None and _set_poses_ros(poses, node):
        return
    # Fortress (Humble) ships "ign", Harmonic (Jazzy) ships "gz"
    tool, pkg = ('ign', 'ignition') if shutil.which('ign') else ('gz', 'gz')
    cmd = [tool, 'service', '-s', '/world/%s/set_pose_vector' % WORLD,
           '--reqtype', pkg + '.msgs.Pose_V', '--reptype', pkg + '.msgs.Boolean',
           '--timeout', '1000', '--req', ' '.join(poses)]
    # With many sims, replies sometimes get lost (call hangs until timeout) -> short timeout +
    # retry. Safe: the server handles requests in order, so once a retry answers 'true' the
    # identical earlier request has been applied too, and the frame we label is fresh.
    out = ''
    for _ in range(15):
        try:    # the CLI itself sometimes hangs forever despite --timeout -> hard timeout
            out = subprocess.run(cmd, stdout=subprocess.PIPE, stderr=subprocess.STDOUT,
                                 universal_newlines=True, timeout=10).stdout
        except subprocess.TimeoutExpired:
            out = 'hung, killed'
            continue
        if 'data: true' in out:
            return
    raise RuntimeError('set_pose_vector failed: ' + out.strip())


def selftest():
    c = RING_C
    # robot in centre looking +x, opponent 0.5 m straight ahead
    v, x, d, e = labels(c[0], c[1], 0.0, c[0] + 0.5, c[1])
    assert v == 1 and abs(x) < 1e-9 and abs(d - (0.5 - CAM_X)) < 1e-9
    assert abs(e - (RING_R - FRONT)) < 1e-9
    # opponent to the left (+y) -> negative image x
    assert labels(c[0], c[1], 0.0, c[0] + 0.3, c[1] + 0.2)[1] < 0
    # opponent behind -> not visible
    assert labels(c[0], c[1], 0.0, c[0] - 0.4, c[1])[0] == 0
    # opponent outside the ring -> not visible even if in front
    assert labels(c[0], c[1], 0.0, c[0] + 0.9, c[1])[0] == 0
    # facing the edge from 0.6 m out
    assert abs(labels(c[0] + 0.6, c[1], 0.0, c[0], c[1] + 0.5)[3] - (0.15 - FRONT)) < 1e-9
    for _ in range(1000):
        s = sample_scene()
        assert math.hypot(s[0] - c[0], s[1] - c[1]) <= PLAY_R + 1e-9
        assert math.hypot(s[3] - s[0], s[4] - s[1]) >= MIN_SEP
    # opponent straight ahead, facing us -> cos 1; turned 90 deg left -> we see its side
    assert abs(facing(c[0], c[1], c[0] + 0.5, c[1], math.pi)[0] - 1) < 1e-9
    assert abs(facing(c[0], c[1], c[0] + 0.5, c[1], math.pi / 2)[1] + 1) < 1e-9
    print('selftest ok')


def main():
    import cv2
    import numpy as np
    import rclpy
    from rclpy.node import Node
    from sensor_msgs.msg import Image

    rclpy.init()
    node = Node('sumo_dataset_collector')
    out = os.path.expanduser(node.declare_parameter('out_dir', '~/sumo_dataset').value)
    n_total = node.declare_parameter('samples', 20000).value
    settle = node.declare_parameter('settle', 0.3).value     # sim seconds after teleport
    min_sep = float(node.declare_parameter('min_sep', MIN_SEP).value)   # 0.26 if our bot has a wedge
    only = node.declare_parameter('opponents', '').value     # e.g. 'opp_manta': only these (name prefix)
    choices = [n for n in PARK if n.startswith(only)] if only else list(PARK)
    os.makedirs(os.path.join(out, 'images'), exist_ok=True)
    csv_path = os.path.join(out, 'labels.csv')
    new_file = not os.path.exists(csv_path)
    f = open(csv_path, 'a', newline='')
    w = csv.writer(f)
    if new_file:
        w.writerow(['image', 'opp_visible', 'opp_x', 'opp_dist', 'edge_dist', 'opponent',
                    'opp_cos', 'opp_sin', 'sx', 'sy', 'syaw', 'ox', 'oy', 'oyaw'])
    start = len(os.listdir(os.path.join(out, 'images')))       # resume

    last = {}

    def on_img(msg):
        last['msg'] = msg
    node.create_subscription(Image, '/%s/camera/image_raw' % SELF, on_img, 1)

    def stamp(m):
        return m.header.stamp.sec + m.header.stamp.nanosec * 1e-9

    def frame_after(t, timeout=5.0):
        end = time.time() + timeout
        while time.time() < end:
            rclpy.spin_once(node, timeout_sec=0.05)
            m = last.get('msg')
            if m is not None and stamp(m) > t:
                return m
        raise RuntimeError('no camera frame - is sumo.launch.py running?')

    t0 = time.time()
    for i in range(start, start + n_total):
        sx, sy, syaw, ox, oy, oyaw, oz = sample_scene(min_sep)
        opp = random.choice(choices)
        poses = [pose_txt(SELF, sx, sy, Z_RING, syaw), pose_txt(opp, ox, oy, oz, oyaw)]
        poses += [pose_txt(n, p[0], p[1], p[2], 0.0) for n, p in PARK.items() if n != opp]
        before = stamp(frame_after(-1.0))
        set_poses(poses, node)
        m = frame_after(before + settle)
        img = np.frombuffer(m.data, np.uint8).reshape(m.height, m.width, 3)
        if m.encoding == 'rgb8':
            img = img[:, :, ::-1]
        name = '%07d.png' % i
        cv2.imwrite(os.path.join(out, 'images', name), sim_to_fisheye(img))
        v, x, d, e = labels(sx, sy, syaw, ox, oy)
        fc, fs = facing(sx, sy, ox, oy, oyaw)
        w.writerow([name, v, '%.4f' % x, '%.4f' % d, '%.4f' % e, opp, '%.4f' % fc, '%.4f' % fs]
                   + ['%.4f' % q for q in (sx, sy, syaw, ox, oy, oyaw)])      # raw poses: new labels later
        if i % 100 == 0:
            f.flush()
            node.get_logger().info('%d/%d  %.1f img/s' % (
                i - start, n_total, (i - start + 1) / (time.time() - t0)))
    f.close()
    rclpy.shutdown()


if __name__ == '__main__':
    if '--selftest' in sys.argv:
        selftest()
    else:
        main()
