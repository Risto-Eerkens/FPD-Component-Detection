"""Run from the repository root: python common/tests/test_camera.py source=camera with the folder test adapter (no hardware)"""
import io
import subprocess
import sys
import tempfile
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
import numpy as np
from fastapi.testclient import TestClient
from PIL import Image

from fada_common.auth import add_station
from fada_common.main import create_app
from need import need
from fada_common.settings import load_settings
from fada_common.core.camera import CameraError, CameraSource, FolderCamera, make_camera
from fada_common.core.detector import Detector
from fada_common.core.hands import NoHands
from fada_common.core.roi import WorkArea


def main():
    need("folds/D1/val.txt", "../Dataset_Final/images/train/60_Color.png", "../Dataset_3D/ply/60.ply")
    s = load_settings()
    tmp = Path(tempfile.mkdtemp()) / "stations.yaml"
    s = replace(s, stations_file=tmp, data_dir=Path(tempfile.mkdtemp()))
    token = add_station(tmp, "posto-test")
    H = {"Authorization": f"Bearer {token}"}
    det = Detector(s)
    post = lambda c, **d: c.post("/v1/detect", headers=H, data={"source": "camera", "model": "s", **d})

    # no camera configured (central server): health says so, source=camera = 503
    c0 = TestClient(create_app(s, det, camera=CameraSource()))
    h = c0.get("/v1/health", headers=H).json()
    assert h["camera"]["present"] is False and not any(m.startswith("camera") for m in h["modes"]), h
    r = post(c0); assert r.status_code == 503 and r.json()["error"] == "CAMERA_UNAVAILABLE", r.text

    # folder camera with photo 60 + its depth map (3D) and one plain D1 validation photo (2D)
    folder = Path(tempfile.mkdtemp())
    p60 = Path("../Dataset_Final/images/train/60_Color.png")
    Image.open(p60).convert("RGB").save(folder / "a_60.png")
    subprocess.run([sys.executable, "common/tools/ply_to_depth.py", str(p60), "../Dataset_3D/ply/60.ply", str(folder / "a_60_depth.png")], check=True, capture_output=True)
    photo = Path("folds/D1/val.txt").read_text().splitlines()[0]
    assert "D3" not in photo
    Image.open(photo).convert("RGB").save(folder / "b_2d.jpg")
    cam = FolderCamera(folder, (615.0, 615.0, 320.0, 265.0))
    c = TestClient(create_app(replace(s, work_area=WorkArea("roi", (0.25, 0.06, 1.0, 0.8))), det, camera=cam))   # the table of photo 60
    h = c.get("/v1/health", headers=H).json()
    assert h["camera"]["present"] is True and h["camera"]["type"] == "folder" and h["modes"][-2:] == ["camera_2d", "camera_3d"], h

    # operator's live view: one JPEG, no detection, nothing stored, does not advance the folder
    g = c.get("/v1/camera/frame", headers=H); assert g.status_code == 200 and g.headers["content-type"] == "image/jpeg" and Image.open(io.BytesIO(g.content)).size == (640, 480), g.text[:200]
    assert c.get("/v1/camera/frame").status_code == 401
    # hand gate (D24): header says true / false / unknown per frame
    class FakeHands:
        available, value = True, True
        def present(self, img, wa): return self.value
    fh = FakeHands()
    ch = TestClient(create_app(replace(s, hands={**s.hands, "live_interval_s": 0}), det, camera=cam, hands=fh))   # interval 0: the hand detector runs on every frame
    for val, want in ((True, "true"), (False, "false"), (None, "unknown")):
        fh.value = val
        g = ch.get("/v1/camera/frame", headers=H); assert g.status_code == 200 and g.headers["x-hands-present"] == want, (val, g.headers)
    class CountHands(FakeHands):
        calls = 0
        def present(self, img, wa): CountHands.calls += 1; return self.value
    cnt = CountHands()
    cc = TestClient(create_app(replace(s, hands={**s.hands, "live_interval_s": 60}), det, camera=cam, hands=cnt))
    cnt.value = True; assert cc.get("/v1/camera/frame", headers=H).headers["x-hands-present"] == "true"
    cnt.value = False; assert cc.get("/v1/camera/frame", headers=H).headers["x-hands-present"] == "true" and CountHands.calls == 1   # reused, not run again
    assert cc.get("/v1/camera/frame?hands_every_s=0", headers=H).headers["x-hands-present"] == "false" and CountHands.calls == 2          # the client may ask for another interval for this request (0 = now)
    assert cc.get("/v1/camera/frame?hands_every_s=99", headers=H).status_code == 400 and cc.get("/v1/camera/frame?hands_every_s=-1", headers=H).status_code == 400   # limits 0 to 5 s
    hh = ch.get("/v1/health", headers=H).json()["camera"]; assert hh["hands_detector"] is True and set(hh["auto_capture"]) >= {"no_hands_s", "warn_hands_s", "still_diff"}, hh
    assert c.get("/v1/camera/frame", headers=H).headers["x-hands-present"] in ("true", "false", "unknown")   # the real hand model of config.yaml
    g = c0.get("/v1/camera/frame", headers=H); assert g.status_code == 503 and g.json()["error"] == "CAMERA_UNAVAILABLE", g.text
    assert c.get("/openapi.json").json()["paths"]["/v1/camera/frame"]["get"]["responses"].keys() >= {"200", "401", "503"}
    r = post(c); j = r.json()   # first frame (still the 3D one: the preview did not advance the folder): a_60 with depth
    assert r.status_code == 200 and j["mode"] == "camera_3d" and "default_intrinsics" not in j["warnings"] and "pose" in j["timing_ms"], r.text
    assert j["objects"] and all("pose" in o for o in j["objects"]), j
    assert all(abs(o["pose"]["centroid_m"][2] - 1.07) < 0.06 for o in j["objects"]), j
    r = post(c); j2 = r.json()  # second frame: no depth map -> 2D
    assert r.status_code == 200 and j2["mode"] == "camera_2d" and all("pose" not in o for o in j2["objects"]), r.text
    r = post(c); j3 = r.json(); assert j3["mode"] == "camera_3d"   # the folder starts again
    # the test page fetches what the server captured: only the station that asked can read it
    g = c.get(f"/test/trace/{j3['request_id']}/image", headers=H); assert g.status_code == 200 and Image.open(io.BytesIO(g.content)).size == Image.open(p60).size
    g = c.get(f"/test/trace/{j3['request_id']}/depth", headers=H); assert g.status_code == 200 and Image.open(io.BytesIO(g.content)).mode in ("I;16", "I")
    assert c.get(f"/test/trace/{j2['request_id']}/depth", headers=H).status_code == 400   # 2D capture: no depth stored
    assert c.get(f"/test/trace/{j3['request_id']}/image").status_code == 401
    assert "/test/trace/{request_id}/{kind}" not in c.get("/openapi.json").json()["paths"]
    # add to dataset from a camera capture (what the test page does), with the request_id
    img = c.get(f"/test/trace/{j3['request_id']}/image", headers=H).content
    dep = c.get(f"/test/trace/{j3['request_id']}/depth", headers=H).content
    import json as _j
    lab = _j.dumps([{"class": o["class"], "polygon": o["polygon"]} for o in j3["objects"]])
    r = c.post("/v1/dataset/add", headers=H, files={"image": ("p.png", img, "image/png"), "depth": ("d.png", dep, "image/png")}, data={"labels": lab, "request_id": j3["request_id"]})
    assert r.status_code == 200 and r.json()["saved"] and r.json()["polygons"] == len(j3["objects"]), r.text

    # sending an image together with source=camera is refused
    r = c.post("/v1/detect", headers=H, data={"source": "camera"}, files={"image": ("x.png", open(folder / "a_60.png", "rb"), "image/png")})
    assert r.status_code == 400 and r.json()["error"] == "INVALID_INPUT", r.text

    # live camera needs the table markers when work_area is markers
    cm = TestClient(create_app(replace(s, work_area=WorkArea("markers")), det, camera=FolderCamera(folder, (615.0, 615.0, 320.0, 265.0))))
    r = post(cm); assert r.status_code == 422 and r.json()["error"] == "LIMITS_NOT_DETECTED", r.text

    # camera that fails -> 503
    class Broken(FolderCamera):
        def capture(self):
            raise CameraError("unplugged")
    r = post(TestClient(create_app(s, det, camera=Broken(folder)))); assert r.status_code == 503 and "unplugged" in r.json()["message"], r.text

    # config parsing
    assert make_camera({}).status()[0] is False and make_camera({"type": "folder", "folder": str(folder)}).status()[0] is True
    try:
        make_camera({"type": "usb"}); raise SystemExit("bad type accepted")
    except ValueError:
        pass
    # depth map without intrinsics is refused by the adapter (503), not guessed
    r = post(TestClient(create_app(s, det, camera=FolderCamera(folder)))); assert r.status_code == 503, r.text
    print("ok: camera")


if __name__ == "__main__":
    main()
