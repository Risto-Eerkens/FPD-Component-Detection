"""Pose of a detected object from its mask and an aligned depth map (API_design_decisions_A1, D2)"""
import cv2
import numpy as np


def rasterize(polygon, h, w):
    """Polygon [[x, y], ...] (pixels) -> bool mask h x w. Even-odd filling, so a ring (frame) drawn as outer + inner contour keeps its hole."""
    m = np.zeros((h, w), np.uint8)
    cv2.fillPoly(m, [np.asarray(polygon, np.int32)], 1)
    return m.astype(bool)


def object_pose(mask, depth_m, fx, fy, cx, cy, cfg):
    """mask: bool h x w; depth_m: float h x w in metres (0 = no measurement). Returns the D2 pose dict."""
    eroded = cv2.erode(mask.astype(np.uint8), np.ones((3, 3), np.uint8), iterations=cfg.erode_px).astype(bool)
    for m in (eroded, mask):          # a thin object (cable, lamp strip) can vanish when eroded: then use the original mask
        v, u = np.nonzero(m & (depth_m >= cfg.min_depth_m) & (depth_m <= cfg.max_depth_m))
        if len(v) >= cfg.min_points or m is mask:
            break
    if len(v) < 10:
        return {"valid_points": int(len(v)), "quality": "no_depth"}
    z = depth_m[v, u].astype(np.float64)
    med = np.median(z); mad = 1.4826 * np.median(np.abs(z - med))
    keep = np.abs(z - med) <= max(cfg.trim_m, 3 * mad)
    u, v, z = u[keep], v[keep], z[keep]
    pts = np.stack([(u - cx) * z / fx, (v - cy) * z / fy, z], 1)
    n = len(pts)
    c = pts.mean(0)
    w, V = np.linalg.eigh(np.cov((pts - c).T))          # ascending
    order = np.argsort(w)[::-1]; w, V = w[order], V[:, order]
    zax = V[:, 2] if V[2, 2] < 0 else -V[:, 2]          # normal towards the camera
    xax = V[:, 0] if V[0, 0] >= 0 else -V[:, 0]
    yax = np.cross(zax, xax); yax /= np.linalg.norm(yax)
    xax = np.cross(yax, zax)                             # re-orthogonalise: x, y, z right-handed
    R = np.stack([xax, yax, zax])
    ext = (pts - c) @ R.T
    size = ext.max(0) - ext.min(0)
    quality = "ok"
    if n < cfg.min_points:
        quality = "low_points"
    elif size[0] / max(size[1], 1e-9) < cfg.axis_ratio_min or size[1] < cfg.min_mid_extent_m:
        quality = "unstable_axes"
    r = lambda a, k: np.round(a, k).tolist()
    return {"centroid_m": r(c, 4), "axes": r(R, 4), "size_m": r(size, 4), "valid_points": int(n), "quality": quality}


def box_on_plane(box, pose, fx, fy, cx, cy):
    """The 4 pixel corners of a box on the plane of the part (through its centroid, normal = its z axis), in metres in the camera
    frame; None without a pose or when the plane is seen almost edge-on. Corners are taken from the plane and not from the depth
    image because at a corner the camera often sees the table behind the part."""
    if not pose.get("centroid_m") or not pose.get("axes"):
        return None
    c, n = np.array(pose["centroid_m"], float), np.array(pose["axes"][2], float)
    out = []
    for u, v in box:
        ray = np.array([(u - cx) / fx, (v - cy) / fy, 1.0])
        den = float(n @ ray) / float(np.linalg.norm(ray))
        if abs(den) < 0.2:
            return None
        out.append([round(float(x), 4) for x in ray * (float(n @ c) / float(n @ ray))])
    return out
