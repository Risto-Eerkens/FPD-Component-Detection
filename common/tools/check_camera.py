"""Checks a camera adapter before it is used. Run from the repository root:
    python common/tools/check_camera.py                                   # the camera of client/config.yaml
    python common/tools/check_camera.py --module orbbec --class MyCamera  # an adapter in common/fada_common/cameras/ (options: --options '{"width": 1280}')
    python common/tools/check_camera.py --type realsense                  # a built-in type
It grabs --frames frames and checks what usually goes wrong (D4: aligned pair, millimetres, intrinsics). Saves colour.png and depth.png (colour map) in --out so you can LOOK at them:
colour channel order (BGR instead of RGB) cannot be detected by a program. Exit code 0 = no failure (warnings may remain), 1 = failure.
Add --model "Camera name" after a test on the real hardware to get the line for the D5 table (tested); without it the line says 'expected'."""
import argparse
import json
import sys
import time
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
import cv2
import numpy as np
import yaml
from PIL import Image

from fada_common.core.camera import CameraError, make_camera, validate_frame

OK, WARN, FAIL = "OK  ", "WARN", "FAIL"


def edge_map(a):
    a = a.astype(np.float32)
    g = np.hypot(cv2.Sobel(a, cv2.CV_32F, 1, 0, ksize=3), cv2.Sobel(a, cv2.CV_32F, 0, 1, ksize=3))
    return cv2.GaussianBlur(g, (0, 0), 2)


def alignment_shift(color, depth):
    """Horizontal/vertical shift (pixels) of the depth edges against the colour edges that matches best, and the correlation there. 0 0 = aligned."""
    gray = np.array(color.convert("L"))
    valid = depth > 0
    d = np.where(valid, depth, np.median(depth[valid]) if valid.any() else 0).astype(np.float32)
    ec, ed = edge_map(gray), edge_map(d)
    h, w = ec.shape
    best = (-2, 0, 0)
    for dy in range(-12, 13, 3):
        for dx in range(-12, 13, 3):
            a = ec[max(0, dy):h + min(0, dy), max(0, dx):w + min(0, dx)]
            b = ed[max(0, -dy):h + min(0, -dy), max(0, -dx):w + min(0, -dx)]
            c = float(np.corrcoef(a.ravel(), b.ravel())[0, 1]) if a.std() > 0 and b.std() > 0 else -1
            if c > best[0]:
                best = (c, dx, dy)
    return best[1], best[2], best[0]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--type"); ap.add_argument("--module"); ap.add_argument("--class", dest="cls"); ap.add_argument("--options", help="JSON, for custom adapters")
    ap.add_argument("--frames", type=int, default=10); ap.add_argument("--out", default="camera_check"); ap.add_argument("--model", help="camera name, after a test on the real hardware")
    a = ap.parse_args()
    if a.module or a.cls:
        cfg = {"type": "custom", "module": a.module, "class": a.cls, "options": json.loads(a.options or "{}")}
    elif a.type:
        cfg = {"type": a.type, **json.loads(a.options or "{}")}   # e.g. --type realsense --options '{"width"
    else:
        cfg = yaml.safe_load(open(Path(__file__).resolve().parent.parent / "config.yaml")).get("camera") or {}
        if cfg.get("folder"):
            cfg["folder"] = str((Path(__file__).resolve().parent.parent / cfg["folder"]).resolve())
    rows, bad = [], 0

    def rep(level, text):
        nonlocal bad
        bad += level == FAIL
        rows.append((level, text)); print(f"[{level}] {text}")

    try:
        cam = make_camera(cfg)
    except Exception as e:
        rep(FAIL, f"could not load the adapter: {type(e).__name__}: {e}"); sys.exit(1)
    print(f"camera: {cam.name} ({cfg.get('type', 'realsense')})")
    present, reason = cam.status()
    rep(OK if present else FAIL, f"status(): present={present}, '{reason}'")
    if not present:
        sys.exit(1)
    frames, times = [], []
    try:
        for i in range(a.frames):
            t = time.perf_counter()
            f = validate_frame(cam.capture())   # the same check the API makes for every frame
            times.append(time.perf_counter() - t)
            frames.append(f)
    except CameraError as e:
        rep(FAIL, f"capture() {len(frames) + 1} of {a.frames}: {e}")
    except Exception as e:
        rep(FAIL, f"capture() {len(frames) + 1} of {a.frames} crashed: {type(e).__name__}: {e}")
    finally:
        cam.close()
    if not frames:
        sys.exit(1)
    f = frames[-1]
    w, h = f.color.size
    rep(OK, f"{len(frames)} frames, colour RGB {w}x{h}")
    ms = np.median(times) * 1000
    rep(OK if ms < 1000 else WARN, f"capture time: median {ms:.0f} ms (about {1000 / max(ms, 1e-6):.1f} per second)" + ("" if ms < 1000 else ": slow, the live view will stutter"))
    if len(frames) > 1 and all(np.array_equal(np.array(frames[0].color), np.array(g.color)) for g in frames[1:]):
        rep(WARN, "all colour frames are identical: the adapter may return a stale or cached frame (ignore if the scene is a still image)")
    if f.depth_mm is None:
        rep(WARN, "no depth: the adapter delivers colour only, so the API works in 2D (no pose, robot commands disabled)")
    else:
        d = f.depth_mm
        rep(OK, f"depth uint16 {d.shape[1]}x{d.shape[0]} (same size as the colour), K = " + ", ".join(f"{v:.1f}" for v in f.K))
        nz = d[d > 0]
        frac = nz.size / d.size
        rep(OK if frac >= 0.3 else WARN, f"valid depth pixels: {frac * 100:.0f}%" + ("" if frac >= 0.3 else " (few: dark/reflective surfaces, wrong range or the camera sees nothing close)"))
        if nz.size:
            lo, med, hi = np.percentile(nz, [2, 50, 98])
            rep(OK if 100 <= med <= 5000 else FAIL, f"depth range: 2% {lo:.0f}, median {med:.0f}, 98% {hi:.0f} mm" + ("" if 100 <= med <= 5000 else
                ": median outside 0.1 to 5 m. Values this small usually mean METRES instead of millimetres; very large ones, raw depth units"))
            fov = 2 * np.degrees(np.arctan(w / (2 * f.K[0])))
            rep(OK if 30 <= fov <= 130 else WARN, f"horizontal field of view from fx: {fov:.0f} degrees" + ("" if 30 <= fov <= 130 else " (unusual: are the intrinsics those of the colour image at this resolution?)"))
            dx, dy, c = alignment_shift(f.color, d)
            if c < 0.05:
                rep(WARN, f"colour and depth edges barely correlate ({c:.2f}): too little structure in the scene, or not aligned. Point the camera at a table with parts and run again")
            else:
                rep(OK if max(abs(dx), abs(dy)) <= 3 else FAIL, f"alignment: best match at shift ({dx}, {dy}) px, correlation {c:.2f}" + ("" if max(abs(dx), abs(dy)) <= 3 else
                    ": depth is NOT aligned to the colour image (use the SDK's align-to-colour function)"))
    out = Path(a.out); out.mkdir(parents=True, exist_ok=True)
    f.color.save(out / "colour.png")
    if f.depth_mm is not None:
        v = f.depth_mm.astype(np.float32); m = v > 0
        norm = np.zeros(v.shape, np.uint8)
        if m.any():
            lo, hi = np.percentile(v[m], [2, 98]); norm[m] = np.clip((v[m] - lo) / max(hi - lo, 1) * 255, 0, 255)
        cm = cv2.applyColorMap(norm, cv2.COLORMAP_TURBO); cm[~m] = 0
        cv2.imwrite(str(out / "depth.png"), cm)
    print(f"\nsaved {out}/colour.png" + (f" and {out}/depth.png (black = no measurement)" if f.depth_mm is not None else "") + ": look at them (skin and sky must not look blue/orange; the depth shapes must follow the objects)")
    nfail, nwarn = sum(r[0] == FAIL for r in rows), sum(r[0] == WARN for r in rows)
    print(f"\nresult: {nfail} failure(s), {nwarn} warning(s)")
    status = "tested on the hardware" if a.model and nfail == 0 else "expected (not tested on the hardware)"
    print(f"D5 table line: | {a.model or cam.name} | {status} | {'colour + depth' if f.depth_mm is not None else 'colour only (2D)'} | {w}x{h} | {ms:.0f} ms per frame |")
    sys.exit(1 if nfail else 0)


if __name__ == "__main__":
    main()
