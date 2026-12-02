"""Provoke every API error once and show what the client receives: python common/tools/try_errors.py (run from the repository root)"""
import io
import sqlite3
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fastapi.testclient import TestClient
from PIL import Image

from fada_common.auth import add_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from fada_common.core.camera import CameraSource, Frame
from fada_common.core.detector import ModelUnavailable
from fada_common.core.roi import WorkArea


class FakeDetector:
    """Answers like Detector, without models. model x is 'blocked'; a request with sleep=True takes longer than any timeout used here."""
    blocked = {}
    last_used = 0.0

    def __init__(self, sleep_s=0.0):
        self.sleep_s = sleep_s

    def health(self):
        m = {"available": True, "version": "fake", "estimated_s_per_photo": 0.1, "recent_s_per_photo": None, "reason": None}
        return {"hardware": {}, "warnings": [], "models": {"s": m, "x": dict(m, available=False, reason="estimated 6.9 s per photo, above the 5.5 s limit")}}

    def detect(self, image, model="auto", conf=None):
        if model == "x":
            raise ModelUnavailable("model x unavailable: estimated 6.9 s per photo, above the 5.5 s limit")
        time.sleep(self.sleep_s)
        return {"model": {"name": "fake", "version": "fake", "size": "s"}, "timing_ms": {"inference": 1.0, "total": 1.0},
                "hazard": {"present": False, "classes": [], "count": 0, "message": ""}, "warnings": [], "objects": []}


class BlankCamera(CameraSource):   # a working camera that sees an empty grey table: no markers anywhere
    name = "blank"

    def status(self):
        return True, None

    def capture(self):
        return Frame(Image.new("RGB", (640, 480), (128, 128, 128)), None, None)


def photo():
    buf = io.BytesIO(); Image.new("RGB", (640, 480), (200, 200, 200)).save(buf, "JPEG")
    return buf.getvalue()


def build(settings=None, **kw):
    """A fresh API with its own temporary data. Returns (client, headers of station A, headers of station B, data dir)."""
    s = settings or load_settings()
    d = Path(tempfile.mkdtemp())
    stations = d / "stations.yaml"
    ta, tb = add_station(stations, "posto-A"), add_station(stations, "posto-B")
    s = replace(s, stations_file=stations, data_dir=d / "data")
    kw.setdefault("detector", FakeDetector())
    kw.setdefault("camera", CameraSource())
    return TestClient(create_app(s, **kw), raise_server_exceptions=False), {"Authorization": f"Bearer {ta}"}, {"Authorization": f"Bearer {tb}"}, d / "data", s


def main():
    rows = []   # (what we do, expected status, expected error name, (status, body))

    def case(what, status, name, resp):
        body = resp.json()
        ok = resp.status_code == status and body.get("error") == name
        rows.append((ok, what, status, name, resp.status_code, body.get("error"), body.get("message", "")))

    img = {"image": ("p.jpg", photo(), "image/jpeg")}
    c, A, B, data, s = build()
    case("400  model=zzz", 400, "INVALID_INPUT", c.post("/v1/detect", headers=A, files=img, data={"model": "zzz"}))
    case("400  no image", 400, "INVALID_INPUT", c.post("/v1/detect", headers=A, data={"model": "auto"}))
    case("400  conf=5", 400, "INVALID_INPUT", c.post("/v1/detect", headers=A, files=img, data={"conf": "5"}))
    case("400  a file that is not an image", 400, "INVALID_INPUT", c.post("/v1/detect", headers=A, files={"image": ("p.jpg", b"not an image", "image/jpeg")}))
    case("400  route that does not exist", 400, "INVALID_INPUT", c.get("/v1/nothing", headers=A))
    case("401  no token", 401, "UNAUTHORIZED", c.get("/v1/health"))
    case("401  wrong token", 401, "UNAUTHORIZED", c.get("/v1/health", headers={"Authorization": "Bearer wrong"}))
    ok = c.post("/v1/detect", headers=A, files=img)
    assert ok.status_code == 200, ok.text   # the fake detector works: the request is recorded for station A
    case("403  station B answers a request of station A", 403, "UNAUTHORIZED",
         c.post("/v1/report", headers=B, json={"request_id": ok.json()["request_id"], "type": "other"}))
    case("409  model=x while x is blocked", 409, "MODEL_UNAVAILABLE", c.post("/v1/detect", headers=A, files=img, data={"model": "x"}))
    case("503  source=camera without camera", 503, "CAMERA_UNAVAILABLE", c.post("/v1/detect", headers=A, data={"source": "camera"}))
    case("503  live view without camera", 503, "CAMERA_UNAVAILABLE", c.get("/v1/camera/frame", headers=A))

    c, A, B, data, s = build(camera=BlankCamera())   # markers mode needs a settings change: a second app
    c2, A2, _, _, _ = build(replace(s, work_area=WorkArea(mode="markers")), camera=BlankCamera())
    case("422  source=camera, markers mode, no markers in view", 422, "LIMITS_NOT_DETECTED", c2.post("/v1/detect", headers=A2, data={"source": "camera"}))

    c, A, B, data, s = build(detector=FakeDetector(sleep_s=1.5), timeout_s=0.3)
    case("504  detection slower than the timeout (0.3 s here)", 504, "TIMEOUT", c.post("/v1/detect", headers=A, files=img, data={"model": "s"}))

    c, A, B, data, s = build()
    con = sqlite3.connect(data / "trace.db"); con.execute("DROP TABLE requests"); con.commit(); con.close()
    case("500  trace record cannot be written (D19: no record, no answer)", 500, "INTERNAL_ERROR", c.post("/v1/detect", headers=A, files=img))

    print(f"{'':2}{'what we do':62}{'expected':32}{'got'}")
    for ok, what, st, name, got_st, got_name, msg in rows:
        print(f"{'OK' if ok else '!!'} {what:62}{st} {name:28}{got_st} {got_name}")
        print(f"   message: {msg}")
    bad = [r for r in rows if not r[0]]
    print(f"\n{len(rows) - len(bad)} of {len(rows)} as expected" + ("" if not bad else f", {len(bad)} DIFFERENT"))
    return 1 if bad else 0


if __name__ == "__main__":
    sys.exit(main())
