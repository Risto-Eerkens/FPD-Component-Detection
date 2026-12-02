"""Convert a RealSense Viewer .ply point cloud plus its colour photo into a depth map aligned to the photo (upload convenience, no camera needed)"""
import re

import cv2
import numpy as np
from PIL import ImageFilter


def read_ply(raw):
    """RealSense Viewer binary PLY (bytes): x y z float32, red green blue uchar. The Viewer export has y up and z towards the viewer: flipped here."""
    m = re.search(rb"end_header\r?\n", raw)
    if m is None:
        raise ValueError("not a valid PLY file (no header)")
    header = raw[:m.start()].decode("ascii", "ignore")
    mm = re.search(r"element vertex (\d+)", header)
    if mm is None or "binary_little_endian" not in header:
        raise ValueError("only binary little-endian PLY with vertices is supported")
    n = int(mm.group(1))
    dt = np.dtype([("x", "<f4"), ("y", "<f4"), ("z", "<f4"), ("r", "u1"), ("g", "u1"), ("b", "u1")])
    if len(raw) - m.end() < n * dt.itemsize:
        raise ValueError("PLY file is truncated")
    v = np.frombuffer(raw[m.end():m.end() + n * dt.itemsize], dtype=dt)
    xyz = np.stack([v["x"], v["y"], v["z"]], 1).astype(np.float64)
    return np.stack([xyz[:, 0], -xyz[:, 1], -xyz[:, 2]], 1), np.stack([v["r"], v["g"], v["b"]], 1)


def project(cam, p):
    f, cx, cy, tx, ty = p
    z = cam[:, 2]
    with np.errstate(divide="ignore", invalid="ignore"):
        return f * (cam[:, 0] + tx) / z + cx, f * (cam[:, 1] + ty) / z + cy


def default_start(W, H):
    """Start values found on real captures: 1280x720 (16:9) and 640x480 (4:3)."""
    if W / H < 1.5:
        k = W / 640.0
        return [620 * k, W / 2 + 30 * k, H / 2 + 40 * k, 0.011, 0.021]
    k = W / 1280.0
    return [924 * k, W / 2, H / 2 + 40 * k, 0.011, 0.021]


def fit_projection(cam, rgb, image, start=None, sample=40000, seed=0, good=12.0):
    blur = np.asarray(image.filter(ImageFilter.GaussianBlur(3))).astype(np.float32)
    H, W = blur.shape[:2]
    k = W / 1280.0
    rng = np.random.default_rng(seed)
    idx = rng.choice(len(cam), min(sample, len(cam)), replace=False)
    P, C = cam[idx], rgb[idx].astype(np.float32)
    small = rng.choice(len(P), min(6000, len(P)), replace=False)

    def score(p, sel=None):
        Q, D = (P, C) if sel is None else (P[sel], C[sel])
        u, v = project(Q, p)
        m = (Q[:, 2] > 0.1) & (u >= 0) & (u < W - 1) & (v >= 0) & (v < H - 1)
        if m.sum() < 0.2 * len(Q):
            return 1e9
        return float(np.abs(blur[v[m].astype(int), u[m].astype(int)] - D[m]).mean())

    def refine(p0):
        p = np.array(p0, dtype=float)
        step = np.array([40.0 * k, 30.0 * k, 30.0 * k, 0.01, 0.01])
        s = score(p)
        for _ in range(100):
            improved = False
            for i in range(5):
                for d in (-1, 1):
                    q = p.copy(); q[i] += d * step[i]
                    sq = score(q)
                    if sq < s:
                        p, s, improved = q, sq, True
            if not improved:
                step /= 2
            if step[0] < 0.5:
                break
        return p, s

    base = default_start(W, H) if start is None else list(start)
    best = refine(base)
    if best[1] > good:   # global grid search over (f, cx, cy), best candidates refined
        grid = [(score([f, cx, cy, base[3], base[4]], small), f, cx, cy)
                for f in np.linspace(0.45 * W, 1.2 * W, 16) for cx in np.linspace(0.25 * W, 0.75 * W, 11) for cy in np.linspace(0.25 * H, 0.85 * H, 9)]
        for _, f, cx, cy in sorted(grid)[:3]:
            cand = refine([f, cx, cy, base[3], base[4]])
            if cand[1] < best[1]:
                best = cand
    return best


def cloud_to_depth(raw_ply, image, fixed=None):
    """Returns (depth in millimetres uint16 H x W, (fx, fy, cx, cy), colour_error)"""
    cam, rgb = read_ply(raw_ply)
    W, H = image.size
    p, qc = (np.array(fixed, dtype=float), float("nan")) if fixed is not None else fit_projection(cam, rgb, image)   # fixed = (f, cx, cy, tx, ty)
    u, v = project(cam, p)
    ok = (cam[:, 2] > 0.1) & (u >= 0) & (u < W) & (v >= 0) & (v < H)
    d = np.full((H, W), np.inf)
    np.minimum.at(d, (v[ok].astype(int), u[ok].astype(int)), cam[ok, 2])
    out = np.where(np.isfinite(d), np.round(d * 1000), 0).clip(0, 65535).astype(np.uint16)
    for _ in range(3):
        big = np.where(out == 0, 65535, out).astype(np.uint16)
        low = cv2.erode(big, np.ones((5, 5), np.uint8))
        out = np.where((out == 0) & (low < 65535), low, out).astype(np.uint16)
    return out, (float(p[0]), float(p[0]), float(p[1]), float(p[2])), float(qc)
