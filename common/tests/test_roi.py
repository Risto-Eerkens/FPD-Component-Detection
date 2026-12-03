"""Tests of the work area (core/roi.py): fixed rectangle and ArUco markers, with synthetic images"""
import sys
from pathlib import Path

import cv2
import numpy as np
from PIL import Image

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common.core.roi import WHITE, inside_area, prepare_with_area, prepare_for_model, GREY, WorkArea, apply_work_area, find_marker_area, mask_outside_roi, parse_roi, parse_work_area

DICT = cv2.aruco.getPredefinedDictionary(cv2.aruco.DICT_4X4_50)


def marker(i, side=60, margin=12):
    m = cv2.aruco.generateImageMarker(DICT, i, side)
    return cv2.copyMakeBorder(m, margin, margin, margin, margin, cv2.BORDER_CONSTANT, value=255)


def scene(positions, ids=(0, 1, 2, 3), size=(480, 640), warp=None):
    """Grey table with the markers pasted at the given top-left positions (x, y); optional 3x3 perspective matrix applied to the whole scene."""
    img = np.full((*size, 3), 90, np.uint8)
    for (x, y), i in zip(positions, ids):
        mk = marker(i)
        img[y:y + mk.shape[0], x:x + mk.shape[1]] = mk[..., None]
    if warp is not None:
        img = cv2.warpPerspective(img, warp, (size[1], size[0]), borderValue=(90, 90, 90))
    return Image.fromarray(img)


def main():
    # parsing
    assert parse_roi(None) is None and parse_roi([0.3, 0, 0.92, 0.92]) == (0.3, 0.0, 0.92, 0.92)
    for bad in ([0.5, 0, 0.5, 1], [0, 0.6, 1, 0.4], [0, 0, 1.2, 1], [0, 0, 1], [-0.1, 0, 1, 1]):
        try:
            parse_roi(bad)
        except ValueError:
            continue
        raise AssertionError(f"roi {bad} should be refused")
    assert parse_work_area(None) == WorkArea() and parse_work_area({"mode": "markers"}).marker_ids == (0, 1, 2, 3)
    for bad in ({"mode": "roi"}, {"mode": "nothing"}, {"mode": "markers", "marker_ids": [0, 1, 2]}, {"mode": "markers", "marker_ids": [0, 0, 1, 2]}, {"mode": "markers", "dictionary": "DICT_NOPE"}):
        try:
            parse_work_area(bad)
        except ValueError:
            continue
        raise AssertionError(f"work_area {bad} should be refused")

    # fixed rectangle
    img = Image.fromarray(np.full((100, 200, 3), 50, np.uint8))
    assert mask_outside_roi(img, None) is img   # no ROI: untouched
    out = np.array(mask_outside_roi(img, (0.25, 0.1, 0.75, 0.9)))
    assert out.shape == (100, 200, 3)   # same size: polygons and depth stay aligned
    assert (out[10:90, 50:150] == 50).all()   # inside: unchanged
    assert (out[:10] == GREY).all() and (out[90:] == GREY).all() and (out[:, :50] == GREY).all() and (out[:, 150:] == GREY).all()
    assert (np.array(img) == 50).all()   # the input is not modified
    assert apply_work_area(img, WorkArea())[1] == "none" and apply_work_area(img, WorkArea("roi", (0, 0, 0.5, 0.5)))[1] == "roi"

    pos = [(30, 30), (526, 30), (526, 366), (30, 366)]   # top-left of each marker with its 12 px white margin
    im = scene(pos)
    inner = find_marker_area(im)
    expect = np.array([[102, 102], [538, 102], [538, 378], [102, 378]], float)   # inner corner of each 60 px black square
    got = inner[np.lexsort((inner[:, 0], inner[:, 1]))]
    exp = expect[np.lexsort((expect[:, 0], expect[:, 1]))]
    assert inner is not None and np.abs(got - exp).max() < 2.5, (got, exp)
    masked, status = apply_work_area(im, WorkArea("markers"))
    m = np.array(masked)
    assert status == "markers" and m.shape == (480, 640, 3)
    assert (m[200, 300] == 90).all()    # inside the area: unchanged
    assert (m[20, 300] == GREY).all() and (m[450, 300] == GREY).all() and (m[250, 20] == GREY).all()   # outside: grey
    assert (m[50, 50] == GREY).all()    # the marker itself is outside the area
    crop, (ox, oy), st = prepare_for_model(im, WorkArea("markers"))   # V3 preparation: crop to the area, white outside it
    c = np.array(crop)
    print(st, ox, oy, c.shape); assert st == "markers" and abs(ox - 102) <= 2 and abs(oy - 102) <= 2 and abs(c.shape[1] - 436) <= 4 and abs(c.shape[0] - 276) <= 4 and (c[200 - oy, 300 - ox] == 90).all()
    assert (np.array(prepare_for_model(img, WorkArea("roi", (0.25, 0.1, 0.75, 0.9)))[0]).shape == (80, 100, 3))
    whole, off, st = prepare_for_model(Image.fromarray(np.full((480, 640, 3), 90, np.uint8)), WorkArea("markers"))
    assert st == "not_found" and off == (0, 0) and whole.size == (640, 480)
    ids_other = scene(pos, ids=(7, 8, 9, 10))
    assert find_marker_area(ids_other) is None   # other markers on the table do not count
    # same markers, camera tilted and rotated a bit
    M = cv2.getRotationMatrix2D((320, 240), 7, 0.9)
    warp = np.vstack([M, [0, 0, 1]]) @ np.array([[1, 0, 0], [0.0005, 1, 0], [0.0004, 0, 1]])
    assert find_marker_area(scene(pos, warp=warp)) is not None
    # one marker missing, one hidden, same id twice, plain image
    for bad in (scene(pos[:3], ids=(0, 1, 2)), scene(pos, ids=(0, 1, 2, 2)), Image.fromarray(np.full((480, 640, 3), 90, np.uint8))):
        out_img, st = apply_work_area(bad, WorkArea("markers"))
        assert st == "not_found" and out_img is bad
    # only objects inside the work area count: the centre of the polygon must lie inside it
    _, off, st, area = prepare_with_area(Image.new("RGB", (200, 100)), WorkArea("roi", (0.25, 0.1, 0.75, 0.9)))
    assert st == "roi" and off == (50, 10) and area.tolist() == [[50, 10], [150, 10], [150, 90], [50, 90]]
    assert inside_area([[60, 20], [100, 20], [100, 60]], area) and not inside_area([[0, 0], [20, 0], [20, 20]], area)
    assert inside_area([[0, 0], [5, 5]], None)   # no work area: everything counts
    assert prepare_with_area(Image.new("RGB", (200, 100)), WorkArea("none"))[3] is None
    print("ok: roi and markers")


if __name__ == "__main__":
    main()
