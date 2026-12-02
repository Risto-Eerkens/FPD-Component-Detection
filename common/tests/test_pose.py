"""Run from the repository root: python common/tests/test_pose.py   (synthetic scenes, no data files, no models)"""
import sys
from pathlib import Path

import numpy as np

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common.settings import load_settings
from fada_common.core.pose import object_pose, rasterize

FX = FY = 600.0; CX, CY = 320.0, 240.0; H, W = 480, 640
cfg = load_settings().pose


def rect(w_px, h_px):
    x0, y0 = CX - w_px / 2, CY - h_px / 2
    return [[x0, y0], [x0 + w_px, y0], [x0 + w_px, y0 + h_px], [x0, y0 + h_px]]


def test_flat_rectangle():
    d = np.full((H, W), 0.5)                      # plane facing the camera at 0.5 m
    p = object_pose(rasterize(rect(240, 120), H, W), d, FX, FY, CX, CY, cfg)   # 0.20 m x 0.10 m
    assert p["quality"] == "ok", p
    assert np.allclose(p["centroid_m"], [0, 0, 0.5], atol=0.003), p
    assert abs(p["size_m"][0] - 0.19) < 0.008 and abs(p["size_m"][1] - 0.09) < 0.008 and p["size_m"][2] < 0.001, p   # eroded by 3 px on each side
    R = np.array(p["axes"])
    assert np.allclose(R, [[1, 0, 0], [0, -1, 0], [0, 0, -1]], atol=0.02), R   # z towards the camera
    assert np.allclose(np.cross(R[0], R[1]), R[2], atol=1e-3) and np.allclose(R @ R.T, np.eye(3), atol=1e-3)


def test_rotated_in_plane():
    th = np.deg2rad(30)
    c, s = np.cos(th), np.sin(th)
    pts = np.array([[-120, -60], [120, -60], [120, 60], [-120, 60]]) @ np.array([[c, -s], [s, c]]).T + [CX, CY]
    d = np.full((H, W), 0.5)
    p = object_pose(rasterize(pts.tolist(), H, W), d, FX, FY, CX, CY, cfg)
    assert p["quality"] == "ok" and np.allclose(p["axes"][0], [c, s, 0], atol=0.03), p   # major axis follows the rotation (image y points down)


def test_tilted_plane_normal():
    v, u = np.mgrid[0:H, 0:W]
    X = (u - CX) * 0.5 / FX
    d = 0.5 + 0.3 * X                              # z = 0.5 + 0.3 x -> normal (-0.3, 0, 1) / norm, flipped towards the camera
    p = object_pose(rasterize(rect(240, 120), H, W), d, FX, FY, CX, CY, cfg)
    n = np.array([0.3, 0, -1]) / np.hypot(0.3, 1)
    assert np.allclose(p["axes"][2], n, atol=0.03), p


def test_quality_flags():
    d = np.full((H, W), 0.5)
    assert object_pose(rasterize(rect(120, 120), H, W), d, FX, FY, CX, CY, cfg)["quality"] == "unstable_axes"   # square
    assert object_pose(rasterize(rect(8, 8), H, W), d, FX, FY, CX, CY, cfg)["quality"] == "low_points"        # tiny
    assert object_pose(rasterize(rect(240, 120), H, W), np.zeros((H, W)), FX, FY, CX, CY, cfg) == {"valid_points": 0, "quality": "no_depth"}


def test_thin_strip_is_not_ok():
    d = np.full((H, W), 0.5)
    assert object_pose(rasterize(rect(240, 14), H, W), d, FX, FY, CX, CY, cfg)["quality"] == "unstable_axes"   # a 0.2 m x 0.012 m strip


def test_ring_keeps_its_hole():
    outer, inner = rect(240, 240), rect(120, 120)
    ring = outer + [outer[0]] + inner[::-1] + [inner[-1]] + [outer[0]]     # outer + bridge + inner contour, as a frame comes out of the API
    m = rasterize(ring, H, W)
    assert m[240, 320] == False and m[240, 220] == True, "the hole must stay empty"   # centre empty, frame filled


def test_background_depth_at_edges_is_dropped():
    d = np.full((H, W), 1.0)                       # far background
    d[180:300, 200:440] = 0.5                      # the part
    p = object_pose(rasterize(rect(246, 126), H, W), d, FX, FY, CX, CY, cfg)   # mask 3 px bigger than the part on each side
    assert abs(p["centroid_m"][2] - 0.5) < 0.005, p


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("ok", k)
