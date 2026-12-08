"""Station: a model file chosen in Settings > Models (POST /v1/station/models/{size}). python common/tests/test_model_file.py"""
import json
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_common.auth import add_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from try_errors import FakeDetector


class Det(FakeDetector):
    """a detector that accepts a file only if it starts with b'GOOD'"""
    def __init__(self):
        super().__init__(); self.models = {}; self.replaced = []
    def load_candidate(self, path):
        if not Path(path).read_bytes().startswith(b"GOOD"):
            raise ValueError("not a model")
        return object(), 0.5
    def replace(self, size, mc, model, est):
        self.replaced.append((size, mc.version)); self.models[size] = model


def main():
    d = Path(tempfile.mkdtemp())
    s = replace(load_settings(), camera={"type": "none"}, hands={"enabled": False}, data_dir=d, stations_file=d / "stations.yaml", admin={"enabled": False})
    token = add_station(d / "stations.yaml", "posto-1"); H = {"Authorization": "Bearer " + token, "Content-Type": "application/octet-stream"}
    det = Det()
    c = TestClient(create_app(s, det))
    url = "/v1/station/models/"
    assert c.post(url + "s", content=b"GOOD" * 10, headers=H).status_code == 400   # too small
    assert c.post(url + "s", content=b"GOOD" * 10, headers={"Content-Type": "x"}).status_code == 401   # no token
    assert c.post(url + "q", content=b"GOOD" * 400_000, headers=H).status_code == 400   # wrong size name
    r = c.post(url + "s", content=b"BAD!" * 400_000, headers=H); assert r.status_code == 400 and r.json()["error"] == "INVALID_INPUT", r.text
    assert det.replaced == [] and not list((d / "models").glob("s-*.pt"))        # nothing changed
    r = c.post(url + "s", content=b"GOOD" * 400_000, headers=H); assert r.status_code == 200, r.text
    assert r.json()["size"] == "s" and det.replaced[0][0] == "s"
    state = json.loads((d / "models.json").read_text())["models"]["s"]
    assert (d / "models" / state["file"]).is_file() and state["version"].startswith("local-")
    assert not (d / "models" / ".incoming-s.pt").exists()
    print("ok: model file from the operator")


main()


def warning_check():
    """auto with only x loaded: x is used and the recommended model s is reported as missing"""
    from fada_common.core.detector import Detector
    class R:   # a result without detections
        boxes = []; masks = None
    class M:
        def predict(self, *a, **k): return [R()]
    det = object.__new__(Detector)
    det.cfg = replace(load_settings(), camera={"type": "none"}); det.device = "cpu"; det.models = {"x": M()}; det.est_s = {"x": 1.0}; det.warnings = []
    import collections, time
    det.recent = {"s": collections.deque(maxlen=5), "x": collections.deque(maxlen=5)}; det.blocked = {}; det.unavailable = {}; det.last_used = 0.0
    from PIL import Image
    lim = det.cfg.limits.auto_max_seconds
    def run(models, est, unavailable):   # which warnings does auto give for this set of loaded models and speeds?
        det.models = {k: M() for k in models}; det.est_s = est; det.unavailable = unavailable; det.recent["s"].clear(); det.recent["x"].clear()
        r = det.detect(Image.new("RGB", (64, 64)), "auto"); return r["model"]["size"], [w for w in r["warnings"] if w in ("only_small_model_available", "recommended_model_unavailable")]
    assert run(["x"], {"x": 1.0}, {"s": "weights not found"}) == ("x", [])                                   # fast PC, only x: x is the recommended one, no warning
    assert run(["x"], {"x": lim + 1}, {"s": "weights not found"}) == ("x", ["recommended_model_unavailable"])   # slow PC, only x: s is recommended
    assert run(["s"], {"s": 0.3}, {"x": "weights not found"}) == ("s", ["only_small_model_available"])          # fast PC, only s: x (0.3 x 6.4 = 1.9 s) is recommended
    assert run(["s"], {"s": 0.8}, {"x": "weights not found"}) == ("s", [])                                      # weak PC, only s: s is the recommended one (0.8 x 6.4 > limit)
    assert run(["s"], {"s": 0.3}, {"x": "estimated 9.0 s per photo, above the 5.5 s limit"}) == ("s", [])    # x blocked for speed: no warning, as before
    print("ok: warning when s is missing")


warning_check()
