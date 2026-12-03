"""What the RealSense on this PC offers, and whether a requested mode can be used"""
import argparse
import os
import sys
from pathlib import Path

import yaml

cfg = yaml.safe_load((Path(__file__).resolve().parent.parent / "config.yaml").read_text()).get("camera", {}) or {}
sdk = cfg.get("sdk_path")
if sdk:
    sys.path.insert(0, os.path.expanduser(sdk))
try:
    __import__("os").environ.setdefault("RS2_RUM_CLOUD_ENABLED", "0")   # no usage data sent to the maker
    import pyrealsense2 as rs
except ImportError:
    sys.exit("pyrealsense2 not found: set camera.sdk_path in client/config.yaml (the folder with pyrealsense2*.so).")

ap = argparse.ArgumentParser()
ap.add_argument("--try", dest="try_", nargs=4, metavar=("STREAM", "W", "H", "FPS"), help="stream is color or depth")
a = ap.parse_args()
devs = rs.context().query_devices()
if not len(devs):
    sys.exit("No RealSense found (check: lsusb | grep -i realsense).")
d = devs[0]
info = lambda i: d.get_info(i) if d.supports(i) else "-"
print(f"{info(rs.camera_info.name)} | serial {info(rs.camera_info.serial_number)} | firmware {info(rs.camera_info.firmware_version)} | USB {info(rs.camera_info.usb_type_descriptor)}")
if a.try_:
    st, w, h, f = a.try_[0], int(a.try_[1]), int(a.try_[2]), int(a.try_[3])
    stream = {"color": rs.stream.color, "depth": rs.stream.depth}[st]
    fmts = (rs.format.rgb8, rs.format.bgr8) if st == "color" else (rs.format.z16,)
    wrap = rs.pipeline_wrapper(rs.pipeline())
    ok = False
    for fm in fmts:
        c = rs.config(); c.enable_stream(stream, w, h, fm, f); ok = ok or c.can_resolve(wrap)
    print(f"{st} {w}x{h} at {f} fps: {'YES, the camera can do it' if ok else 'NO, the camera does not offer it on this USB link'}")
else:
    for s in d.query_sensors():
        modes = {}
        for p in s.get_stream_profiles():
            if p.is_video_stream_profile():
                v = p.as_video_stream_profile(); modes.setdefault((p.stream_name(), v.width(), v.height()), set()).add(p.fps())
        print("sensor:", s.get_info(rs.camera_info.name))
        for (n, w, h), fps in sorted(modes.items(), key=lambda x: (x[0][0], -x[0][1])):
            print(f"   {n:10s} {w}x{h}  fps {sorted(fps)}")
