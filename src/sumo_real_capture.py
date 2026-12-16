#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""sumo_real_capture.py - real camera images from the JetBot, labelled by hand-placing the opponent.

Runs on any ROS 2 machine that sees the bot's camera (e.g. the VM, ROS_DOMAIN_ID=42); default topic
/camera/image_raw/compressed. Nothing may drive meanwhile (no sumo_driver_node, no teleop).
Needs sumo_train.py next to it; the model is taken from ../models/sumo_net.onnx (or --model).
infer_ms is measured on THIS computer - for Nano timing run it on the bot itself.

    python3 sumo_real_capture.py                 # guided session -> ~/sumo_real/<date_time>/
    python3 sumo_real_capture.py --free          # just record 2 images/s (e.g. a real fight), Ctrl-C ends
    python3 sumo_real_capture.py --report DIR --model other.onnx   # re-test a session with another net (PC)

Guided session, per "round":
  1. our bot stands somewhere in the ring; you measure front bumper -> white edge straight ahead
  2. you choose how the Manta stands: shovel towards us / its back / its side
  3. the script names positions "A cm ahead, L cm left" (measured from below our camera to the
     MIDDLE of the Manta); you place it, press Enter, it takes --frames images
  4. at the end of the round: Manta out of view -> images "no opponent"
Output: images/*.png (raw 640x480) + labels.csv in the sim collector format, so
sumo_train.py --data DIR uses it directly. Extra pred_* columns = what the net said.
At the end: report = how well the net works on REAL images + inference time on this computer.
"""
import argparse
import csv
import math
import os
import sys
import threading
import time

import cv2
import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from sumo_train import HALF_FOV, SCALE, msg_to_bgr, prep  # noqa: E402

COLS = ['image', 'opp_visible', 'opp_x', 'opp_dist', 'edge_dist', 'opponent', 'opp_cos', 'opp_sin',
        'pred_vis', 'pred_x', 'pred_dist', 'pred_edge', 'infer_ms']
FACING = {'f': (1.0, 0.0, 'shovel towards us'), 'b': (-1.0, 0.0, 'back towards us'),
          'r': (0.0, 1.0, 'side, its shovel points to OUR right'),
          'l': (0.0, -1.0, 'side, its shovel points to OUR left')}   # cos/sin like collector.facing()


def plan():
    """(ahead, left) in cm. Lateral ~ +-30 deg, plus two wide ones (~60 deg) that show the real lens FOV."""
    out = []
    for a in (25, 40, 60, 90, 120):
        lat = int(round(a * 0.6 / 5.0)) * 5
        out += [(a, 0), (a, lat), (a, -lat)]
    return out + [(30, 50), (30, -50)]


def label(ahead_cm, left_cm):
    """Placement -> (opp_x, opp_dist m), same convention as the collector: x = -bearing/HALF_FOV, + = right."""
    bearing = math.atan2(left_cm, ahead_cm)
    return max(-1.0, min(1.0, -bearing / HALF_FOV)), math.hypot(ahead_cm, left_cm) / 100.0


def predict(net, bgr):
    x = prep(bgr).astype(np.float32).transpose(2, 0, 1)[None] / 255.0
    t = time.perf_counter()
    net.setInput(np.ascontiguousarray(x))
    o = net.forward()[0]
    ms = (time.perf_counter() - t) * 1000.0
    return 1.0 / (1.0 + math.exp(-float(o[0]))), float(np.clip(o[1], -1, 1)), float(o[2]) * SCALE, float(o[3]) * SCALE, ms


def report(rows):
    """Text summary: detection, position/distance/edge errors, lens FOV estimate, inference time."""
    f = lambda r, k: float(r[k])  # noqa: E731
    lab = [r for r in rows if r.get('opp_visible') not in (None, '')]
    out = []
    if lab:
        seen = [r for r in lab if f(r, 'opp_visible') > 0.5]
        none = [r for r in lab if f(r, 'opp_visible') < 0.5]
        hit = lambda rs, v: np.mean([(f(r, 'pred_vis') > 0.5) == v for r in rs]) if rs else float('nan')  # noqa: E731
        out.append('%d labelled images: opponent found %.1f %% of %d, "nothing" correct %.1f %% of %d'
                   % (len(lab), 100 * hit(seen, True), len(seen), 100 * hit(none, False), len(none)))
        if seen:
            out.append('  x error %.3f (sim: ~0.014)   distance error %.1f cm (sim: ~2.6)'
                       % (np.mean([abs(f(r, 'pred_x') - f(r, 'opp_x')) for r in seen]),
                          100 * np.mean([abs(f(r, 'pred_dist') - min(f(r, 'opp_dist'), SCALE)) for r in seen])))
            wide = [f(r, 'pred_x') / f(r, 'opp_x') for r in seen if abs(f(r, 'opp_x')) > 0.2]
            if wide:   # net reads image position like the sim lens: x too big -> real lens is narrower
                k = float(np.median(wide))
                out.append('  pred_x / true_x = %.2f -> ' % k + (
                    'real horizontal FOV ~ %.0f deg (sim: %.0f)' % (math.degrees(2 * HALF_FOV / k), math.degrees(2 * HALF_FOV))
                    if 0.4 < k < 2.5 else 'x does not fit at all: check the images by eye'))
        out.append('  edge error %.1f cm (sim: ~1)' % (100 * np.mean(
            [abs(f(r, 'pred_edge') - min(f(r, 'edge_dist'), SCALE)) for r in lab])))
    ms = [f(r, 'infer_ms') for r in rows if r.get('infer_ms')]
    if ms:
        out.append('net: %.1f ms per image (median, max %.1f) -> max %.0f images/s'
                   % (np.median(ms), max(ms), 1000.0 / np.median(ms)))
    return '\n'.join(out)


def ask(prompt):
    try:
        return input(prompt).strip().lower()
    except EOFError:
        return 'q'


def main():
    ap = argparse.ArgumentParser()
    here = os.path.dirname(os.path.abspath(__file__))            # on the bot: model next to the script
    model = os.path.join(here, 'sumo_net.onnx')
    if not os.path.exists(model):                                  # in the repo: models/
        model = os.path.join(os.path.dirname(os.path.realpath(__file__)), '..', 'models', 'sumo_net.onnx')
    ap.add_argument('--model', default=model)
    ap.add_argument('--out', default=os.path.expanduser(time.strftime('~/sumo_real/%Y%m%d_%H%M%S')))
    ap.add_argument('--topic', default='/camera/image_raw/compressed', help='.../compressed (jpeg) or a raw Image topic')
    ap.add_argument('--frames', type=int, default=5, help='images per position')
    ap.add_argument('--opponent', default='real_manta', help='name in labels.csv')
    ap.add_argument('--free', action='store_true', help='record 2 images/s without labels until Ctrl-C')
    ap.add_argument('--report', metavar='DIR', help='re-run --model on a saved session and print the report')
    ap.add_argument('--selftest', action='store_true')
    a = ap.parse_args()
    if a.selftest:
        return selftest()
    net = cv2.dnn.readNetFromONNX(a.model)

    if a.report:
        rows = list(csv.DictReader(open(os.path.join(a.report, 'labels.csv'))))
        for r in rows:
            v, x, d, e, ms = predict(net, cv2.imread(os.path.join(a.report, 'images', r['image'])))
            r.update(pred_vis=v, pred_x=x, pred_dist=d, pred_edge=e, infer_ms=ms)
        print('%s on %s\n%s' % (os.path.basename(a.model), a.report, report(rows)))
        return

    import rclpy
    import rclpy.executors
    from rclpy.qos import qos_profile_sensor_data
    from sensor_msgs.msg import CompressedImage, Image
    try:                                   # Ctrl-C is ours (ends the session), not rclpy's
        from rclpy.signals import SignalHandlerOptions
        rclpy.init(signal_handler_options=SignalHandlerOptions.NO)
    except ImportError:
        rclpy.init()
    node = rclpy.create_node('sumo_real_capture')
    last = {'n': 0}

    def on_img(m):
        last['msg'], last['n'] = m, last['n'] + 1
    jpeg = a.topic.endswith('compressed')                         # best effort QoS: matches any publisher
    node.create_subscription(CompressedImage if jpeg else Image, a.topic, on_img, qos_profile_sensor_data)
    ex = rclpy.executors.SingleThreadedExecutor()
    ex.add_node(node)
    def spin_quiet():
        try:
            ex.spin()
        except Exception:                  # ExternalShutdownException at the end - expected
            pass
    spin = threading.Thread(target=spin_quiet, daemon=True)
    spin.start()

    def grab(gap=0.2):
        """Next new frame, at least gap seconds after the previous grab."""
        time.sleep(gap)
        n0, end = last['n'], time.time() + 3.0
        while last['n'] == n0:
            if time.time() > end:
                sys.exit('no image on %s - is the camera running? same ROS_DOMAIN_ID?' % a.topic)
            time.sleep(0.01)
        m = last['msg']
        return cv2.imdecode(np.frombuffer(m.data, np.uint8), cv2.IMREAD_COLOR) if jpeg else msg_to_bgr(m).copy()

    img = grab(0)
    print('camera ok: %dx%d on %s' % (img.shape[1], img.shape[0], a.topic))
    os.makedirs(os.path.join(a.out, 'images'), exist_ok=True)
    path = os.path.join(a.out, 'free.csv' if a.free else 'labels.csv')
    fh = open(path, 'a', newline='')
    w = csv.DictWriter(fh, COLS)
    if fh.tell() == 0:
        w.writeheader()
    rows = []
    first = len(os.listdir(os.path.join(a.out, 'images')))      # same --out again: append, don't overwrite

    def save(bgr, **lab):
        v, x, d, e, ms = predict(net, bgr)
        name = '%s%05d.png' % ('free_' if a.free else '', first + len(rows))
        cv2.imwrite(os.path.join(a.out, 'images', name), bgr)
        r = dict(lab, image=name, pred_vis='%.3f' % v, pred_x='%.3f' % x, pred_dist='%.3f' % d,
                 pred_edge='%.3f' % e, infer_ms='%.2f' % ms)
        w.writerow(r)
        fh.flush()
        rows.append(r)
        return v, x, d

    t0, n0 = time.time(), last['n']
    try:
        if a.free:
            print('recording to %s, Ctrl-C ends' % a.out)
            while True:
                v, x, d = save(grab(0.5))
                print('\r%d images   net: opponent %s x=%+.2f d=%.2fm ' % (len(rows), 'YES' if v > 0.5 else 'no ', x, d), end='')
        rnd = 0
        while True:
            rnd += 1
            print('\n=== Round %d === (q = end session)' % rnd)
            s = ask('Place our bot in the ring. Front bumper -> white edge straight ahead, in cm: ')
            if s == 'q':
                break
            try:
                edge = min(float(s) / 100.0, SCALE)
            except ValueError:
                print('please a number'); rnd -= 1; continue  # noqa: E702
            print('How does the Manta stand?  ' + '  '.join('%s = %s' % (k, v[2]) for k, v in FACING.items()))
            fc = FACING.get(ask('> '), FACING['f'])
            for ahead, left in plan():
                side = '%d cm %s' % (abs(left), 'left' if left > 0 else 'right') if left else 'straight'
                s = ask('Manta middle: %3d cm ahead, %s  -> Enter (s = skip, n = next round): ' % (ahead, side))
                if s == 'n':
                    break
                if s == 's':
                    continue
                ox, od = label(ahead, left)
                for _ in range(a.frames):
                    v, x, d = save(grab(), opp_visible=1, opp_x='%.4f' % ox, opp_dist='%.4f' % od,
                                   edge_dist='%.4f' % edge, opponent=a.opponent, opp_cos=fc[0], opp_sin=fc[1])
                print('    net: %s  x=%+.2f (true %+.2f)  d=%.2f m (true %.2f)' % (
                    'found' if v > 0.5 else 'NOT FOUND', x, ox, d, od))
            if ask('Now take the Manta out of view / out of the ring -> Enter (s = skip): ') != 's':
                for _ in range(a.frames * 2):
                    v, _, _ = save(grab(), opp_visible=0, opp_x=0, opp_dist=0, edge_dist='%.4f' % edge,
                                   opponent='real_none', opp_cos='', opp_sin='')
                print('    net: %s' % ('sees something (wrong)' if v > 0.5 else 'nothing (right)'))
    except KeyboardInterrupt:
        pass
    fh.close()
    fps = (last['n'] - n0) / max(1e-6, time.time() - t0)
    text = '%d images in %s\ncamera: %.1f images/s\n%s' % (len(rows), a.out, fps, report(rows))
    print('\n' + text)
    open(os.path.join(a.out, 'report_%s.txt' % ('free' if a.free else 'labels')), 'a').write(text + '\n')
    rclpy.try_shutdown()                   # ends ex.spin() ...
    spin.join(2.0)                         # ... wait for it, else the C++ side aborts at exit


def selftest():
    x, d = label(100, 0)
    assert x == 0 and abs(d - 1.0) < 1e-9
    x, _ = label(30, 30)                      # 45 deg to the LEFT -> negative x (collector: + = right)
    assert abs(x + math.radians(45) / HALF_FOV) < 1e-9
    assert all(abs(math.atan2(l, a)) < HALF_FOV * 0.95 for a, l in plan())   # all inside the view
    # real lens half as wide as assumed -> net reads x twice as far out -> report says ~half the FOV
    rows = [dict(opp_visible='1', opp_x='%.3f' % (s * 0.3), opp_dist='0.5', edge_dist='0.5', pred_vis='0.9',
                 pred_x='%.3f' % (s * 0.6), pred_dist='0.5', pred_edge='0.5', infer_ms='2') for s in (1, -1)]
    assert 'FOV ~ %.0f deg' % math.degrees(HALF_FOV) in report(rows), report(rows)
    print('selftest ok')


if __name__ == '__main__':
    main()
