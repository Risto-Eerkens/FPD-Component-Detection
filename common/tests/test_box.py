"""Rotated box of the rectangular parts: corner order, rotation, and the 3D corners on the plane of the part: python common/tests/test_box.py"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / "common")]

import numpy as np

from fada_common.core.detector import rotated_box
from fada_common.core.pose import box_on_plane


def main():
    assert rotated_box([[10, 20], [110, 20], [110, 70], [60, 45], [10, 70]]) == [[10, 20], [110, 20], [110, 70], [10, 70]]
    a = np.radians(30); R = np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    true = np.array([[-100, -40], [100, -40], [100, 40], [-100, 40]]) @ R.T + [320, 240]
    got = np.array(rotated_box(true))
    assert np.abs(got - true).max() <= 1.5, got   # a tilted part keeps a tilted box, same corner order
    fx = fy = 600.0
    flat = {"centroid_m": [0, 0, 0.6], "axes": [[1, 0, 0], [0, -1, 0], [0, 0, -1]]}
    c = box_on_plane([[220, 190], [420, 190], [420, 290], [220, 290]], flat, fx, fy, 320, 240)
    assert np.allclose(c, [[-0.1, -0.05, 0.6], [0.1, -0.05, 0.6], [0.1, 0.05, 0.6], [-0.1, 0.05, 0.6]]), c
    n = np.array([0.0, np.sin(a), -np.cos(a)])   # a tilted plane: every corner must lie on it
    tilted = box_on_plane([[220, 190], [420, 190], [420, 290], [220, 290]], {"centroid_m": [0, 0, 0.6], "axes": [[1, 0, 0], [0, -1, 0], n.tolist()]}, fx, fy, 320, 240)
    assert all(abs(n @ (np.array(p) - [0, 0, 0.6])) < 1e-3 for p in tilted), tilted
    assert box_on_plane([[0, 0]] * 4, {"quality": "no_depth"}, fx, fy, 320, 240) is None
    print("ok: rotated box")


if __name__ == "__main__":
    main()
