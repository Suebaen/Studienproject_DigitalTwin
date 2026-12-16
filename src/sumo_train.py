#!/usr/bin/env python3
"""Train the camera-only sumo net on a dataset from sumo_dataset_collector.py
and export it to ONNX for the Jetson (runs there with plain OpenCV, no torch).

    python3 sumo_train.py --data ~/sumo_dataset/w* --out models/sumo_net.onnx

Net: small CNN, 128x96 RGB in (0..1, 4:3 like the real camera's 640x480), outputs:
  v1: [opp_visible logit, opp_x (-1..1), opp_dist / 1.5, edge_dist / 1.5]
  v2 (--heading): + [opp_cos, opp_sin] = which way the opponent faces (cos 1 = towards us)
Small on purpose: 0.39 M params, 15 M multiply-adds (ResNet-18: 1.8 G), a few ms on the Nano CPU.
"""
import argparse
import csv
import math
import os

import cv2
import numpy as np

W, H = 128, 96       # model input, 4:3 like camera_host.py's 640x480
MASK_BOTTOM = 0.80   # rows below are blacked out (>~33 deg below the axis): own mod/wedge must not look like the ring edge
SCALE = 1.5          # dist / edge normalisation (= EDGE_MAX in the collector)


HALF_FOV = 2.7925268 / 2   # camera horizontal_fov / 2 (model.sdf)
FISHEYE = 224
_maps = {}


def sim_to_fisheye(img, half_fov=HALF_FOV, out=FISHEYE):
    """Gazebo pinhole (square, horizontal_fov = 2*half_fov) -> equidistant fisheye with the
    same horizontal FOV, like the real wide-angle lens: pixel offset ~ angle, not tan(angle).
    Outside the pinhole's view (> ~80 deg) stays black, like a fisheye's corners."""
    h, w = img.shape[:2]
    key = (h, w, half_fov, out)
    if key not in _maps:
        c = (out - 1) / 2.0
        u, v = np.meshgrid(np.arange(out) - c, np.arange(out) - c)
        theta = np.hypot(u, v) / (out / 2.0) * half_fov          # equidistant: r = f * theta
        rs = (w / 2.0) / math.tan(half_fov) * np.tan(np.minimum(theta, 1.55))
        phi = np.arctan2(v, u)
        mx = (w - 1) / 2.0 + rs * np.cos(phi)
        my = (h - 1) / 2.0 + rs * np.sin(phi)
        bad = theta >= 1.55
        mx[bad], my[bad] = -1, -1
        _maps[key] = (mx.astype(np.float32), my.astype(np.float32))
    mx, my = _maps[key]
    return cv2.remap(img, mx, my, cv2.INTER_AREA if w > out * 2 else cv2.INTER_LINEAR,
                     borderMode=cv2.BORDER_CONSTANT)


# Real JetBot camera, measured on real images (Manta at known spots + the ring line, 2026-12-16):
# equidistant fisheye filling the whole 640x480 frame, ~297 px per rad (124 deg horizontal),
# horizon at row ~287 of 480 = optical axis ~9 deg ABOVE level; height 10 cm like the sim.
# ponytail: principal point assumed in the image centre (fit said x~300 of 640, within label noise)
# so mirroring stays exact; refit CAM_* if the camera mount changes.
CAM_F = 297.0 / 640       # focal length in image widths per rad
CAM_PITCH_UP = 0.158      # rad, real optical axis above level
SIM_PITCH_DOWN = 0.20     # rad, Gazebo camera pose pitch in model.sdf (looks down)
REAL_W, REAL_H = 256, 192  # intermediate size of sim_to_real (prep() resizes to W x H)


def sim_to_real(fish, out_w=REAL_W, out_h=REAL_H):
    """Stored sim fisheye (square, equidistant, HALF_FOV at the circle edge, optical axis
    SIM_PITCH_DOWN below level) -> what the REAL camera sees from the same spot: full 4:3
    frame, CAM_F, axis CAM_PITCH_UP above level. Rays the sim never rendered (top corners,
    > HALF_FOV from the sim axis) are clamped to the circle rim instead of black."""
    n = fish.shape[0]
    key = ('real', n, out_w, out_h)
    if key not in _maps:
        f = CAM_F * out_w
        u, v = np.meshgrid(np.arange(out_w) - (out_w - 1) / 2.0, np.arange(out_h) - (out_h - 1) / 2.0)
        r = np.maximum(np.hypot(u, v), 1e-9)
        th = r / f
        fwd, left, up = np.cos(th), -np.sin(th) * u / r, -np.sin(th) * v / r   # real camera frame
        d = CAM_PITCH_UP + SIM_PITCH_DOWN                                   # rotate into the sim camera
        fwd, up = fwd * np.cos(d) - up * np.sin(d), fwd * np.sin(d) + up * np.cos(d)
        ths = np.arccos(np.clip(fwd, -1, 1))
        rs = np.minimum(ths / HALF_FOV, 0.985) * (n / 2.0)
        q = np.maximum(np.hypot(left, up), 1e-9)
        c = (n - 1) / 2.0
        _maps[key] = ((c + rs * -left / q).astype(np.float32), (c + rs * -up / q).astype(np.float32))
    mx, my = _maps[key]
    return cv2.remap(fish, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)


def real_px(ox, w=W):
    """opp_x (angle / HALF_FOV, + = right) -> column in a w-wide real-camera image."""
    return (w - 1) / 2.0 + ox * HALF_FOV * CAM_F * w


def msg_to_bgr(msg):
    """sensor_msgs/Image (bgr8 or rgb8, row padding allowed) -> BGR numpy image."""
    img = np.frombuffer(msg.data, np.uint8).reshape(msg.height, msg.step // 3, 3)[:, :msg.width]
    return img[:, :, ::-1] if msg.encoding == 'rgb8' else img


def prep(img_bgr):
    """Centre 4:3 crop + resize to WxH -> uint8 RGB. Same for sim (square fisheye: crops
    top/bottom, keeps the full horizontal FOV) and the real 640x480 camera (no crop)."""
    h, w = img_bgr.shape[:2]
    ch, cw = min(h, w * 3 // 4), min(w, h * 4 // 3)
    y, x = (h - ch) // 2, (w - cw) // 2
    img = cv2.resize(img_bgr[y:y + ch, x:x + cw], (W, H), interpolation=cv2.INTER_AREA)[:, :, ::-1].copy()
    img[int(H * MASK_BOTTOM):] = 0     # own front (wedge/bumper of a mod) must not look like the ring edge
    return img


def build_model(n_out=4, width=1.0, extra=0):
    """width: channel multiplier, extra: additional stride-1 3x3 blocks at the 8x6 level
    (v1/v2: width 1, extra 0 = 0.39 M params, 15 M multiply-adds per image)."""
    import torch.nn as nn
    c = [int(round(k * width / 8)) * 8 for k in (16, 32, 64, 96, 128)]

    def block(i, o, k):
        return [nn.Conv2d(i, o, k, 2, k // 2, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True)]

    class Net(nn.Module):
        def __init__(self):
            super().__init__()
            mid = [m for _ in range(extra) for m in (nn.Conv2d(c[3], c[3], 3, 1, 1, bias=False),
                                                     nn.BatchNorm2d(c[3]), nn.ReLU(inplace=True))]
            self.f = nn.Sequential(*block(3, c[0], 5), *block(c[0], c[1], 3), *block(c[1], c[2], 3),
                                   *block(c[2], c[3], 3), *mid, *block(c[3], c[4], 3))  # 128x96 -> 4x3
            self.head = nn.Sequential(nn.Flatten(), nn.Dropout(0.3), nn.Linear(c[4] * 12, 128),
                                      nn.ReLU(inplace=True), nn.Linear(128, n_out))

        def forward(self, x):                      # x: N,3,96,128 RGB in 0..1
            return self.head(self.f((x - 0.5) * 2.0))
    return Net()


def macs(model, torch):
    """Multiply-adds per image (conv + linear), in millions."""
    total = []

    def hook(m, i, o):
        if isinstance(m, torch.nn.Conv2d):
            total.append(o.numel() * m.in_channels * m.kernel_size[0] * m.kernel_size[1] // m.groups)
        elif isinstance(m, torch.nn.Linear):
            total.append(m.in_features * m.out_features)
    hs = [m.register_forward_hook(hook) for m in model.modules() if isinstance(m, (torch.nn.Conv2d, torch.nn.Linear))]
    was = model.training
    model.eval()
    with torch.no_grad():
        model(torch.zeros(1, 3, H, W, device=next(model.parameters()).device))
    model.train(was)
    for h in hs:
        h.remove()
    return sum(total) / 1e6


def load(data):
    """Decode all images once into a uint8 cache (N,H,W,3) next to the dataset."""
    rows = [r for r in csv.DictReader(open(os.path.join(data, 'labels.csv')))
            if r.get('opponent')]      # skip a half-written last line while the collector runs
    first = cv2.imread(os.path.join(data, 'images', rows[0]['image']))
    sim = first.shape[0] == first.shape[1]          # square = sim fisheye, 640x480 = real camera
    cache = os.path.join(data, 'cache_%s%dx%d_%d.npy' % ('realcam_' if sim else '', W, H, len(rows)))
    if os.path.exists(cache):
        imgs = np.load(cache, mmap_mode='r')
    else:
        imgs = np.lib.format.open_memmap(cache, 'w+', np.uint8, (len(rows), H, W, 3))
        for i, r in enumerate(rows):
            img = cv2.imread(os.path.join(data, 'images', r['image']))
            imgs[i] = prep(sim_to_real(img) if sim else img)
            if i % 5000 == 0:
                print('caching', data, i, '/', len(rows))
        imgs.flush()
    # columns: visible, x, dist, edge, heading cos, heading sin, has_heading (older data: no poses)
    y = np.array([[float(r['opp_visible']), float(r['opp_x']),
                   float(r['opp_dist']) / SCALE, float(r['edge_dist']) / SCALE,
                   float(r.get('opp_cos') or 0), float(r.get('opp_sin') or 0), 1.0 if r.get('opp_cos') else 0.0]
                  for r in rows], np.float32)
    y[:, 2] = np.minimum(y[:, 2], 1.0)
    if sim:                                         # the real lens sees less than the sim's 160 deg
        px = real_px(y[:, 1])
        out = (px < 0) | (px > W - 1)
        y[out, 0], y[out, 1] = 0.0, 0.0
    return imgs, y, np.array([r['opponent'] for r in rows])


def augment(x, y, torch):
    """Sim -> real robustness: zoom (= unknown lens FOV), colour, brightness, blur, noise,
    mirror. x: N,3,H,W float 0..1. Labels are adjusted where the image change moves them."""
    n = x.shape[0]
    dev = x.device
    y = y.clone()
    if torch.rand(1).item() < 0.5:
        # centre crop + resize = slightly narrower lens (the real one is measured, so only a
        # little). Equidistant fisheye: image x stays linear in angle -> opp_x maps exactly.
        s = float(torch.empty(1).uniform_(0.9, 1.0))
        hh, ww = int(round(x.shape[2] * s)), int(round(x.shape[3] * s))
        y0, x0 = (x.shape[2] - hh) // 2, (x.shape[3] - ww) // 2
        x = torch.nn.functional.interpolate(x[:, :, y0:y0 + hh, x0:x0 + ww], size=x.shape[2:],
                                            mode='bilinear', align_corners=False)
        wd = x.shape[3]
        px = real_px(y[:, 1], wd)                     # exact pixel mapping of crop + resize
        px = (px - x0 + 0.5) * wd / ww - 0.5
        y[:, 1] = (px - (wd - 1) / 2.0) / (HALF_FOV * CAM_F * wd)
        y[:, 2] = y[:, 2] * ww / wd                   # looks bigger -> keep the size cue consistent
        gone = (px < 0) | (px > wd - 1)
        y[gone, 0] = 0.0
        y[gone, 1] = 0.0
    # hue rotation + saturation in YIQ space: grey/black/white (ring, lab) stay, coloured things
    # (= mostly the opponent) change colour -> 'a robot' must not mean 'a green robot'
    T = torch.tensor([[0.299, 0.587, 0.114], [0.596, -0.274, -0.322], [0.211, -0.523, 0.312]], device=dev)
    th = torch.empty(n, device=dev).uniform_(-math.pi, math.pi) * (torch.rand(n, device=dev) < 0.7)
    sat = torch.empty(n, device=dev).uniform_(0.6, 1.4)
    R = torch.zeros(n, 3, 3, device=dev)
    R[:, 0, 0] = 1
    R[:, 1, 1], R[:, 1, 2] = sat * torch.cos(th), -sat * torch.sin(th)
    R[:, 2, 1], R[:, 2, 2] = sat * torch.sin(th), sat * torch.cos(th)
    Ti = torch.linalg.inv(T.cpu().double()).float().to(dev)                    # constant; GPU inverse can fail (cusolver)
    x = torch.einsum('nij,njhw->nihw', Ti @ R @ T, x)
    x = x * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.5, 1.5)              # brightness
    x = x * torch.empty(n, 3, 1, 1, device=dev).uniform_(0.8, 1.2)              # white balance
    m = x.mean((1, 2, 3), keepdim=True)
    x = (x - m) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0.6, 1.4) + m    # contrast
    blur = torch.rand(n, device=dev) < 0.3
    if blur.any():
        x[blur] = torch.nn.functional.avg_pool2d(x[blur], 3, 1, 1)
    x = x + torch.randn_like(x) * torch.empty(n, 1, 1, 1, device=dev).uniform_(0, 0.05)
    flip = torch.rand(n, device=dev) < 0.5                                       # mirror -> opp_x flips
    x[flip] = x[flip].flip(3)
    y[flip, 1] = -y[flip, 1]
    y[flip, 5] = -y[flip, 5]                                                     # mirrored heading
    x[:, :, int(x.shape[2] * MASK_BOTTOM):] = 0                                  # same mask as prep()
    return x.clamp(0, 1), y


def loss_fn(out, y, torch):
    F = torch.nn.functional
    vis = y[:, 0]
    l_vis = F.binary_cross_entropy_with_logits(out[:, 0], vis)
    l_x = (F.smooth_l1_loss(out[:, 1], y[:, 1], reduction='none', beta=0.1) * vis).sum() / vis.sum().clamp(min=1)
    l_d = (F.l1_loss(out[:, 2], y[:, 2], reduction='none') * vis).sum() / vis.sum().clamp(min=1)
    known = (y[:, 3] >= 0).float()                           # edge_dist < 0: not measured (e.g. other team's photos)
    l_e = (F.l1_loss(out[:, 3], y[:, 3], reduction='none') * known).sum() / known.sum().clamp(min=1)
    loss = l_vis + 2 * l_x + l_d + l_e
    if out.shape[1] > 4:                                     # v2: heading, only where known and visible
        m = vis * y[:, 6]
        l_h = ((F.smooth_l1_loss(out[:, 4], y[:, 4], reduction='none', beta=0.1)
                + F.smooth_l1_loss(out[:, 5], y[:, 5], reduction='none', beta=0.1)) * m).sum() / m.sum().clamp(min=1)
        loss = loss + 0.5 * l_h
    return loss


def selftest():
    """Augmentation must move opp_x exactly as far as it moves the image content."""
    import torch
    torch.manual_seed(0)
    for _ in range(200):
        ox = float(torch.empty(1).uniform_(-0.7, 0.7))
        x = torch.zeros(1, 3, H, W)
        col = int(round(real_px(ox)))
        x[:, :, :, col] = 1.0
        xa, ya = augment(x, torch.tensor([[1.0, ox, 0.5, 0.5, 0.0, 0.5, 1.0]]), torch)
        if ya[0, 0] == 0:
            continue                                   # zoomed out of view
        seen = xa[0].sum((0, 1)).argmax().item()
        want = real_px(ya[0, 1].item())
        assert abs(seen - want) <= 1.5, (ox, seen, want)
        assert (ya[0, 5] > 0) == (ya[0, 1] * ox > 0)       # mirrored image -> mirrored heading
    print('selftest ok')


def main():
    import torch
    import sys
    if '--selftest' in sys.argv:
        return selftest()

    ap = argparse.ArgumentParser()
    ap.add_argument('--data', nargs='+', default=[os.path.expanduser('~/sumo_dataset')],
                    help='one or more collector out_dirs (e.g. one per parallel sim)')
    ap.add_argument('--out', default='sumo_net.onnx')
    ap.add_argument('--epochs', type=int, default=40)
    ap.add_argument('--batch', type=int, default=256)
    ap.add_argument('--heading', action='store_true', help='v2: also predict opponent heading')
    ap.add_argument('--width', type=float, default=1.0, help='channel multiplier (v3: see README)')
    ap.add_argument('--extra', type=int, default=0, help='extra 3x3 blocks at 8x6 resolution')
    ap.add_argument('--holdout', default='',
                    help='opponent never trained on (e.g. opp_mast), tested at the end: '
                         'does the net recognise a robot modification it has never seen?')
    ap.add_argument('--real', nargs='*', default=[],
                    help='sumo_real_capture.py sessions to train on (oversampled, see --real-frac)')
    ap.add_argument('--real-frac', type=float, default=0.1, help='share of real images per epoch')
    ap.add_argument('--real-test', nargs='*', default=[],
                    help='real sessions never trained on: printed every epoch and at the end')
    a = ap.parse_args()

    dev = 'cuda' if torch.cuda.is_available() else 'cpu'
    nsim = len(a.data)
    parts = [load(d) for d in a.data + a.real + a.real_test]
    src = np.concatenate([np.full(len(p[1]), k) for k, p in enumerate(parts)])   # which --data/--real dir
    imgs = np.concatenate([p[0] for p in parts])
    y = np.concatenate([p[1] for p in parts])
    opp = np.concatenate([p[2] for p in parts])
    real_tr = np.where((src >= nsim) & (src < nsim + len(a.real)))[0]
    real_te = np.where(src >= nsim + len(a.real))[0]
    idx = np.random.RandomState(0).permutation(np.where(src < nsim)[0])
    held = idx[opp[idx] == a.holdout]
    idx = idx[opp[idx] != a.holdout]
    val, tr = idx[:len(idx) // 10], idx[len(idx) // 10:]
    if len(real_tr):                    # few real images: repeat them to real_frac of an epoch
        rep = max(1, int(round(a.real_frac * len(tr) / (1 - a.real_frac) / len(real_tr))))
        tr = np.concatenate([tr, np.tile(real_tr, rep)])
        print('real: %d images x %d per epoch' % (len(real_tr), rep))
    print('train %d  val %d  holdout %d (%s)  real test %d' % (len(tr), len(val), len(held), a.holdout or '-', len(real_te)))
    X = torch.from_numpy(imgs)           # uint8, ~3.7 GB per 100k images: on the GPU if it fits
    if dev == 'cuda' and X.nbytes < 0.6 * torch.cuda.mem_get_info()[0]:
        X = X.to(dev)
    Y = torch.from_numpy(y).to(dev)

    def batch(ids):
        return X[ids.to(X.device)].to(dev, non_blocking=True).permute(0, 3, 1, 2).float() / 255.0, Y[ids]

    def evaluate(model, ids):
        model.eval()
        outs, vl = [], 0.0
        with torch.no_grad():
            for i in range(0, len(ids), 1024):
                xb, yb = batch(torch.from_numpy(ids[i:i + 1024]).to(dev))
                o = model(xb)
                vl += loss_fn(o, yb, torch).item() * len(yb)
                outs.append(o)
        o, yv = torch.cat(outs), Y[torch.from_numpy(ids).to(dev)]
        vis = yv[:, 0] > 0.5
        hit = ((o[:, 0] > 0) == vis).float()
        txt = 'vis_acc %.3f (seen %.3f, not seen %.3f)  x_err %.3f  dist_err %.3fm  edge_err %.3fm' % (
            hit.mean().item(), hit[vis].mean().item(), hit[~vis].mean().item(),
            (o[vis, 1] - yv[vis, 1]).abs().mean().item(),
            ((o[vis, 2] - yv[vis, 2]).abs().mean() * SCALE).item(),
            ((o[yv[:, 3] >= 0, 3] - yv[yv[:, 3] >= 0, 3]).abs().mean() * SCALE).item())
        h = vis & (yv[:, 6] > 0)
        if o.shape[1] > 4 and h.any():
            err = torch.atan2(o[h, 5], o[h, 4]) - torch.atan2(yv[h, 5], yv[h, 4])
            txt += '  heading_err %.0f deg' % torch.rad2deg(torch.atan2(torch.sin(err), torch.cos(err)).abs().mean()).item()
        return vl / len(ids), txt

    model = build_model(6 if a.heading else 4, a.width, a.extra).to(dev)
    print('params %.2f M, multiply-adds %.1f M' % (sum(p.numel() for p in model.parameters()) / 1e6, macs(model, torch)))
    opt = torch.optim.AdamW(model.parameters(), 2e-3, weight_decay=1e-4)
    steps = a.epochs * (len(tr) // a.batch)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps)
    best = 1e9
    pth = os.path.splitext(a.out)[0] + '.pth'
    os.makedirs(os.path.dirname(os.path.abspath(a.out)), exist_ok=True)
    for ep in range(a.epochs):
        model.train()
        perm = torch.from_numpy(np.random.permutation(tr)).to(dev)
        for i in range(len(tr) // a.batch):
            xb, yb = augment(*batch(perm[i * a.batch:(i + 1) * a.batch]), torch)
            loss = loss_fn(model(xb), yb, torch)
            opt.zero_grad()
            loss.backward()
            opt.step()
            sched.step()
        vl, txt = evaluate(model, val)
        print('ep %2d  loss %.4f  %s' % (ep, vl, txt), flush=True)
        if len(real_te):
            print('       REAL test %s' % evaluate(model, real_te)[1], flush=True)
        if vl < best:
            best = vl
            torch.save(model.state_dict(), pth)

    model.load_state_dict(torch.load(pth))
    print('--- best model, per opponent (validation) ---')
    for name in sorted(set(opp[val])):
        print('%-10s %s' % (name, evaluate(model, val[opp[val] == name])[1]))
    if len(held):
        print('--- HOLDOUT %s (never seen in training) ---' % a.holdout)
        print('%-10s %s' % (a.holdout, evaluate(model, held)[1]))
    for k, d in enumerate(a.real_test):
        print('--- REAL test %s ---\n%s' % (d, evaluate(model, np.where(src == nsim + len(a.real) + k)[0])[1]))
    model.eval().cpu()
    torch.onnx.export(model, torch.zeros(1, 3, H, W), a.out, opset_version=11,
                      input_names=['image'], output_names=['out'], dynamo=False)
    # parity check: the Jetson runs this file with cv2.dnn, so check cv2.dnn == torch
    net = cv2.dnn.readNetFromONNX(a.out)
    xb = torch.from_numpy(np.ascontiguousarray(imgs[val[:16]])).permute(0, 3, 1, 2).float() / 255.0
    with torch.no_grad():
        ref = model(xb).numpy()
    net.setInput(xb.numpy())
    assert np.allclose(net.forward(), ref, atol=1e-3), 'cv2.dnn output differs from torch'
    print('exported', a.out, '(cv2.dnn parity ok), best val loss %.4f' % best)


if __name__ == '__main__':
    main()
