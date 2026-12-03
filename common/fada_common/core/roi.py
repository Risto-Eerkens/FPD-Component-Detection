"""Work area (D13, D15)"""
from dataclasses import dataclass

import cv2
import numpy as np
from PIL import Image

GREY = 114   # the grey used by YOLO letterbox padding
WHITE = 255  # fill used by the V3 models
MODES = ("none", "roi", "markers")


@dataclass(frozen=True)
class WorkArea:
    mode: str = "none"
    roi: tuple = None                  # (left, top, right, bottom) as fractions, mode roi
    marker_ids: tuple = (0, 1, 2, 3)   # mode markers: all of them must be seen
    dictionary: str = "DICT_4X4_50"


def parse_roi(value):
    """None (no crop) or (left, top, right, bottom) as fractions of the image, left < right and top < bottom."""
    if value is None:
        return None
    if len(value) != 4:
        raise ValueError(f"roi needs 4 numbers [left, top, right, bottom], got {value!r}")
    left, top, right, bottom = (float(v) for v in value)
    if not (0 <= left < right <= 1 and 0 <= top < bottom <= 1):
        raise ValueError(f"roi must be fractions between 0 and 1 with left < right and top < bottom, got {value!r}")
    return left, top, right, bottom


def parse_work_area(d):
    d = d or {}
    mode = str(d.get("mode", "none"))
    if mode not in MODES:
        raise ValueError(f"work_area.mode must be one of {MODES}, got {mode!r}")
    roi = parse_roi(d.get("roi"))
    if mode == "roi" and roi is None:
        raise ValueError("work_area.mode is roi but work_area.roi is not set")
    ids = tuple(int(i) for i in d.get("marker_ids", (0, 1, 2, 3)))
    if len(ids) != 4 or len(set(ids)) != 4:
        raise ValueError(f"work_area.marker_ids needs 4 different ids, got {ids}")
    dictionary = str(d.get("dictionary", "DICT_4X4_50"))
    if not hasattr(cv2.aruco, dictionary):
        raise ValueError(f"unknown ArUco dictionary {dictionary!r}")
    return WorkArea(mode, roi, ids, dictionary)


def mask_outside_roi(img, roi, fill=GREY):
    if roi is None:
        return img
    arr = np.array(img.convert("RGB"))
    h, w = arr.shape[:2]
    y0, y1, x0, x1 = int(roi[1] * h), int(roi[3] * h), int(roi[0] * w), int(roi[2] * w)
    keep = arr[y0:y1, x0:x1].copy()
    arr[:] = fill
    arr[y0:y1, x0:x1] = keep
    return Image.fromarray(arr)


def find_marker_area(img, ids=(0, 1, 2, 3), dictionary="DICT_4X4_50"):
    """Return the 4 inner corners (float array 4x2, in image pixels, convex order) or None if the markers are not all seen or the shape is wrong."""
    gray = cv2.cvtColor(np.array(img.convert("RGB")), cv2.COLOR_RGB2GRAY)
    detector = cv2.aruco.ArucoDetector(cv2.aruco.getPredefinedDictionary(getattr(cv2.aruco, dictionary)))
    corners, found, _ = detector.detectMarkers(gray)
    if found is None:
        return None
    found = found.ravel().tolist()
    if any(found.count(i) != 1 for i in ids):   # a missing marker, or the same id seen twice
        return None
    quads = {i: corners[found.index(i)].reshape(4, 2) for i in ids}
    centre = np.mean([q.mean(axis=0) for q in quads.values()], axis=0)
    inner = np.array([q[np.argmin(np.linalg.norm(q - centre, axis=1))] for q in quads.values()], dtype=np.float32)
    inner = inner[np.argsort(np.arctan2(inner[:, 1] - centre[1], inner[:, 0] - centre[0]))]   # clockwise in image coordinates
    area = cv2.contourArea(inner)
    if not cv2.isContourConvex(inner) or area < 0.02 * gray.shape[0] * gray.shape[1]:   # swapped or wrongly read markers
        return None
    return inner


def mask_outside_polygon(img, poly, fill=GREY):
    arr = np.array(img.convert("RGB"))
    inside = np.zeros(arr.shape[:2], np.uint8)
    cv2.fillPoly(inside, [np.round(poly).astype(np.int32)], 1)
    arr[inside == 0] = fill
    return Image.fromarray(arr)


def apply_work_area(img, wa):
    """Return (image with the outside greyed out, status). status: none | roi | markers | not_found"""
    if wa.mode == "roi":
        return mask_outside_roi(img, wa.roi), "roi"
    if wa.mode == "markers":
        poly = find_marker_area(img, wa.marker_ids, wa.dictionary)
        return (mask_outside_polygon(img, poly), "markers") if poly is not None else (img, "not_found")
    return img, "none"


def prepare_for_model(img, wa, fill=WHITE):
    """Same preparation as the V3 training data: crop to the bounding box of the work area and paint everything outside the area `fill`.
    Returns (image for the model, (x0, y0) offset of the crop in the original image, status). Add the offset to the polygons to get
    pixels of the image that was sent. status as in apply_work_area; if not_found or none the image is returned whole, offset (0, 0)."""
    return prepare_with_area(img, wa, fill)[:3]


def prepare_with_area(img, wa, fill=WHITE):
    """prepare_for_model plus the work area itself: a polygon (N x 2, pixels of the image that was sent), or None when there is no work area."""
    if wa.mode == "roi":
        l, t, r, b = wa.roi
        w, h = img.size
        box = (int(l * w), int(t * h), int(r * w), int(b * h))
        poly = np.array([[box[0], box[1]], [box[2], box[1]], [box[2], box[3]], [box[0], box[3]]], np.float32)
        return img.convert("RGB").crop(box), (box[0], box[1]), "roi", poly
    if wa.mode == "markers":
        poly = find_marker_area(img, wa.marker_ids, wa.dictionary)
        if poly is None:
            return img, (0, 0), "not_found", None
        w, h = img.size
        x0, y0 = max(0, int(np.floor(poly[:, 0].min()))), max(0, int(np.floor(poly[:, 1].min())))
        x1, y1 = min(w, int(np.ceil(poly[:, 0].max()))), min(h, int(np.ceil(poly[:, 1].max())))
        filled = mask_outside_polygon(img, poly, fill)
        return filled.crop((x0, y0, x1, y1)), (x0, y0), "markers", np.asarray(poly, np.float32)
    return img, (0, 0), "none", None


def inside_area(polygon, area):
    """True when the centre of an object polygon ([[x, y], ...], pixels of the image sent) lies inside the work area (or on its edge)."""
    pts = np.asarray(polygon, np.float32)
    if area is None or len(pts) == 0:
        return True
    cx, cy = float(pts[:, 0].mean()), float(pts[:, 1].mean())
    return cv2.pointPolygonTest(np.asarray(area, np.float32).reshape(-1, 1, 2), (cx, cy), False) >= 0
