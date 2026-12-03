"""Try the hand detector in the live view of the test page, without the part models"""
import argparse
import dataclasses
import sys
import tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
import uvicorn

from fada_common.auth import add_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from try_errors import FakeDetector

ap = argparse.ArgumentParser()
ap.add_argument("--hand-weights", default="hands/runs/nano_gloves/weights/best.pt")
ap.add_argument("--camera", default="HP TrueVision")
ap.add_argument("--port", type=int, default=8002)
ap.add_argument("--realsense", action="store_true", help="use the camera of config.yaml (RealSense) instead of a webcam; only ONE process can hold the RealSense: stop the API on 8000 first")
a = ap.parse_args()
s = load_settings()
d = Path(tempfile.mkdtemp())
hands = {**(s.hands or {}), "enabled": True, "weights": str(Path(a.hand_weights).resolve())}
cam = dict(s.camera or {}) if a.realsense else {"type": "webcam", "device": a.camera}
if a.realsense:
    cam["type"] = "realsense"   # same sizes and sdk_path as config.yaml
s = dataclasses.replace(s, data_dir=d, stations_file=d / "stations.yaml", hands=hands, camera=cam)
tok = add_station(s.stations_file, "posto-maos")
print(f"hand weights: {hands['weights']}\ncamera: {cam.get('type')} {a.camera if not a.realsense else ''}\nconf {hands.get('conf')}, check every {hands.get('live_interval_s')} s\nopen http://127.0.0.1:{a.port}/test\ntoken: {tok}\ntemporary data: {d}", flush=True)
uvicorn.run(create_app(s, FakeDetector()), host="127.0.0.1", port=a.port, log_level="warning")
