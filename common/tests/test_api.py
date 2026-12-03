"""Run from the repository root: python common/tests/test_api.py Uses ONE validation photo of fold D1 and photo 60 (display D5, for the 3D part)"""
import io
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
from need import need
from fada_common.settings import load_settings
from fada_common.core.camera import CameraSource
from fada_common.core.detector import Detector
from fada_common.core.roi import WorkArea


def main():
    need("folds/D1/val.txt", "../Dataset_Final/images/train/60_Color.png", "../Dataset_3D/ply/60.ply")
    s = load_settings()
    tmp = Path(tempfile.mkdtemp()) / "stations.yaml"
    s = replace(s, stations_file=tmp, data_dir=Path(tempfile.mkdtemp()))   # a temporary trace store: the real one is untouched
    token = add_station(tmp, "posto-test")
    det = Detector(s)
    c = TestClient(create_app(s, det, camera=CameraSource()))
    H = {"Authorization": f"Bearer {token}"}
    photo = Path("folds/D1/val.txt").read_text().splitlines()[0]
    assert "D3" not in photo
    jpg = open(photo, "rb").read()

    # test page: served without a token
    r = c.get("/test")
    assert r.status_code == 200 and "text/html" in r.headers["content-type"] and "/v1/detect" in r.text and "/v1/hazard/confirm" in r.text
    paths = c.get("/openapi.json").json()["paths"]
    assert "/test" not in paths
    codes = lambda path, m: {k for k in paths[path][m]["responses"] if k != "200"}   # only the errors a route can really answer
    assert codes("/v1/health", "get") == {"401", "500"} and codes("/v1/report", "post") == {"400", "401", "403", "500"}
    assert codes("/v1/hazard/confirm", "post") == {"400", "401", "403", "500"} and "403" in codes("/v1/dataset/add", "post")
    assert codes("/v1/detect", "post") == {"400", "401", "409", "422", "503", "504", "500"}

    # auth: no token / wrong token -> 401 UNAUTHORIZED (D17, D25)
    for hdr in ({}, {"Authorization": "Bearer wrong"}):
        r = c.get("/v1/health", headers=hdr)
        assert r.status_code == 401 and r.json()["error"] == "UNAUTHORIZED", r.text
    # health
    r = c.get("/v1/health", headers=H); j = r.json()
    assert r.status_code == 200 and j["status"] == "ok" and j["modes"] == ["upload_2d", "upload_3d"] and j["models"]["s"]["available"], r.text
    # detect: structure of D18
    r = c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s", "conf": "0.25"})
    j = r.json(); assert r.status_code == 200, r.text
    assert list(j)[:9] == ["request_id", "timestamp", "station_id", "mode", "model", "timing_ms", "hazard", "warnings", "objects"], list(j)
    assert j["station_id"] == "posto-test" and j["mode"] == "upload_2d" and j["model"]["size"] == "s" and j["timing_ms"]["total"] >= j["timing_ms"]["inference"]
    assert set(j["hazard"]) == {"present", "classes", "count", "message"}
    assert j["objects"] and all("class" in o and "pose" not in o and len(o["polygon"]) >= 3 for o in j["objects"])
    # default conf is 0.5: fewer or equal objects than at 0.25 (non-hazard)
    r2 = c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s"})
    assert r2.status_code == 200 and len(r2.json()["objects"]) <= len(j["objects"])
    # errors: D17 codes
    def err(resp, status, name):
        assert resp.status_code == status and resp.json()["error"] == name and resp.json()["message"], (resp.status_code, resp.text)
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", b"not an image", "image/jpeg")}), 400, "INVALID_INPUT")
    err(c.post("/v1/detect", headers=H), 400, "INVALID_INPUT")                                                   # no image
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"conf": "0"}), 400, "INVALID_INPUT")
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"conf": "abc"}), 400, "INVALID_INPUT")
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "z"}), 400, "INVALID_INPUT")
    err(c.post("/v1/detect", headers=H, data={"source": "camera"}), 503, "CAMERA_UNAVAILABLE")
    err(c.post("/v1/detect", files={"image": ("a.jpg", jpg, "image/jpeg")}), 401, "UNAUTHORIZED")
    err(c.get("/v1/nothing", headers=H), 400, "INVALID_INPUT")
    # model unavailable (409): pretend x is not loaded
    x = det.models.pop("x", None)
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "x"}), 409, "MODEL_UNAVAILABLE")
    if x is not None:
        det.models["x"] = x
    # timeout (504): slow detector, 0.3 s limit
    slow = det.detect
    det.detect = lambda *a, **k: (time.sleep(1.5), slow(*a, **k))[1]
    c2 = TestClient(create_app(s, det, timeout_s=0.3))
    err(c2.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s"}), 504, "TIMEOUT")
    det.detect = slow
    # 3D: photo 60 (display D5, has a .ply) + depth map made from that cloud
    import subprocess
    d60 = Path(tempfile.mkdtemp()) / "60_depth.png"
    subprocess.run([sys.executable, "common/tools/ply_to_depth.py", "../Dataset_Final/images/train/60_Color.png", "../Dataset_3D/ply/60.ply", str(d60)], check=True, capture_output=True)
    p60 = open("../Dataset_Final/images/train/60_Color.png", "rb").read()
    K = {"fx": "615", "fy": "615", "cx": "320", "cy": "265"}
    TABLE = WorkArea("roi", (0.25, 0.06, 1.0, 0.8))   # the table of photo 60: the models see the work area only
    c_tab = TestClient(create_app(replace(s, work_area=TABLE), det, camera=CameraSource()))
    r = c_tab.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("d.png", open(d60, "rb").read(), "image/png")}, data={"model": "s", **K})
    j3 = r.json(); assert r.status_code == 200 and j3["mode"] == "upload_3d" and "pose" in j3["timing_ms"], r.text
    assert j3["objects"]
    for o in j3["objects"]:
        po = o["pose"]; assert set(po) == {"centroid_m", "axes", "size_m", "valid_points", "quality"} and po["quality"] in ("ok", "unstable_axes", "low_points"), po
        assert abs(po["centroid_m"][2] - 1.07) < 0.06 and po["valid_points"] > 0, po   # the panel is about 1.07 m away
        if po["quality"] == "ok":
            assert po["axes"][2][2] < -0.7, po   # normal towards the camera within about 45 degrees (a reliable pose only)
    # 3D errors
    rp = c_tab.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("60.ply", open("../Dataset_3D/ply/60.ply", "rb").read(), "application/octet-stream")}, data={"model": "s"})
    jp = rp.json(); assert rp.status_code == 200 and jp["mode"] == "upload_3d" and "ply_converted" in jp["warnings"], rp.text   # the API converts the .ply itself
    assert jp["objects"] and all(abs(o["pose"]["centroid_m"][2] - 1.07) < 0.06 for o in jp["objects"]), jp
    err(c.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("bad.ply", b"ply\nnot a real file\n", "application/octet-stream")}), 400, "INVALID_INPUT")   # broken .ply
    r = c_tab.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("d.png", open(d60, "rb").read(), "image/png")}, data={"model": "s"})   # no intrinsics: default for 640x480
    jd = r.json(); assert r.status_code == 200 and "default_intrinsics" in jd["warnings"] and jd["mode"] == "upload_3d", r.text
    assert all(abs(o["pose"]["centroid_m"][2] - 1.07) < 0.06 for o in jd["objects"])
    assert "default_intrinsics" not in j3["warnings"]   # explicit intrinsics: no warning
    half = io.BytesIO(); Image.open(io.BytesIO(p60)).convert("RGB").resize((320, 240)).save(half, "PNG")
    small0 = io.BytesIO(); Image.new("I;16", (320, 240)).save(small0, "PNG")
    err(c.post("/v1/detect", headers=H, files={"image": ("h.png", half.getvalue(), "image/png"), "depth": ("d.png", small0.getvalue(), "image/png")}), 400, "INVALID_INPUT")   # no default for 320x240
    err(c.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("d.png", open(d60, "rb").read(), "image/png")}, data={"fx": "615"}), 400, "INVALID_INPUT")   # only some intrinsics
    err(c.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("d.png", p60, "image/png")}, data=K), 400, "INVALID_INPUT")                       # depth is not 16-bit
    small = io.BytesIO(); Image.new("I;16", (320, 240)).save(small, "PNG")
    err(c.post("/v1/detect", headers=H, files={"image": ("60.png", p60, "image/png"), "depth": ("d.png", small.getvalue(), "image/png")}, data=K), 400, "INVALID_INPUT")        # size differs
    # trace, hazard decision and report (D19, D22, D26)
    from fada_common.trace import TraceStore
    ts = TraceStore(s.data_dir, 14); row = ts.get_request(j3["request_id"])
    assert row is not None and row["station_id"] == "posto-test" and (s.data_dir / row["image_path"]).exists()   # every answer was recorded with its image
    import json as _json; assert _json.loads(row["response_json"])["request_id"] == j3["request_id"]
    rq = j3["request_id"]
    okc = c.post("/v1/hazard/confirm", headers=H, json={"request_id": rq, "decision": "confirmed_not_accessible", "note": "under the plastic"})
    assert okc.status_code == 200 and okc.json()["recorded"] is True, okc.text
    err(c.post("/v1/hazard/confirm", headers=H, json={"request_id": rq, "decision": "maybe"}), 400, "INVALID_INPUT")
    err(c.post("/v1/hazard/confirm", headers=H, json={"request_id": "nope", "decision": "confirmed"}), 400, "INVALID_INPUT")
    err(c.post("/v1/hazard/confirm", headers=H, json={"decision": "confirmed"}), 400, "INVALID_INPUT")
    err(c.post("/v1/hazard/confirm", json={"request_id": rq, "decision": "confirmed"}), 401, "UNAUTHORIZED")
    other = add_station(tmp, "posto-outro"); HO = {"Authorization": f"Bearer {other}"}
    err(c.post("/v1/hazard/confirm", headers=HO, json={"request_id": rq, "decision": "confirmed"}), 403, "UNAUTHORIZED")   # another station's request
    rp = c.post("/v1/report", headers=H, json={"request_id": rq, "type": "lamp_not_detected", "note": "second lamp missed"})
    assert rp.status_code == 200 and rp.json()["engineer_notified"] is True, rp.text
    assert c.post("/v1/report", headers=H, json={"request_id": rq, "type": "wrong_class"}).json()["engineer_notified"] is False
    err(c.post("/v1/report", headers=H, json={"request_id": rq, "type": "nothing"}), 400, "INVALID_INPUT")
    assert (s.data_dir / "review" / rq / "response.json").exists()   # kept for the engineer, outside the retention period
    # D19: if the trace cannot be written there is no answer (the arm must not act)
    import shutil
    imgdir = s.data_dir / "trace" / "images"; shutil.rmtree(imgdir); imgdir.write_text("blocked")
    err(c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s"}), 500, "INTERNAL_ERROR")
    imgdir.unlink(); imgdir.mkdir()
    assert c.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s"}).status_code == 200   # works again
    c_roi = TestClient(create_app(replace(s, work_area=WorkArea('roi', (0.0, 0.0, 0.02, 0.02))), det))
    r_roi = c_roi.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s", "conf": "0.25"})
    assert r_roi.status_code == 200 and len(r_roi.json()["objects"]) < len(j["objects"]) and not r_roi.json()["hazard"]["present"], r_roi.text
    # markers mode on a photo without markers: upload modes still work (D15), with the warning
    c_mk = TestClient(create_app(replace(s, work_area=WorkArea("markers")), det))
    r_mk = c_mk.post("/v1/detect", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"model": "s", "conf": "0.25"})
    assert r_mk.status_code == 200 and "work_area_not_found" in r_mk.json()["warnings"] and len(r_mk.json()["objects"]) == len(j["objects"]), r_mk.text
    # POST /v1/dataset/add (D9): original photo + YOLO labels + metadata.csv row, pending review
    lab = '[{"class": "main_board", "polygon": [[10, 10], [200, 10], [200, 150], [10, 150]]}]'
    RQ = j["request_id"]
    ds = s.data_dir / "dataset_log"
    r = c.post("/v1/dataset/add", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"labels": lab, "request_id": RQ})
    assert r.status_code == 200 and r.json()["saved"] and r.json()["polygons"] == 1 and r.json()["pending_samples"] == 1 and r.json()["warnings"] == [], r.text
    sid = r.json()["sample_id"]
    assert (ds / "images" / (sid + ".jpg")).read_bytes() == jpg   # the original, unchanged
    parts = (ds / "labels" / (sid + ".txt")).read_text().split()
    assert parts[0] == str(s.classes.index("main_board")) and len(parts) == 9 and all(0 <= float(v) <= 1 for v in parts[1:])
    rows = (ds / "metadata.csv").read_text().splitlines()
    assert rows[0].startswith("image,source,capture_datetime,display_id") and len(rows) == 2 and ",api," in rows[1] and rows[1].endswith(",pending"), rows
    assert ",model,model_version,hazard_decision," in rows[0] and f",{RQ},{j['model']['size']},{j['model']['version']},," in rows[1], rows   # no hazard decision yet
    r = c.post("/v1/dataset/add", headers=H, files={"image": ("a.jpg", jpg, "image/jpeg")}, data={"request_id": RQ})   # no labels: a negative sample
    assert r.status_code == 200 and r.json()["warnings"] == ["no_labels"] and r.json()["pending_samples"] == 2, r.text
    assert (ds / "labels" / (r.json()["sample_id"] + ".txt")).read_text() == ""
    jj = {"image": ("a.jpg", jpg, "image/jpeg")}
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": RQ, "labels": '[{"class": "nothing", "polygon": [[1,1],[2,2],[3,1]]}]'}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": RQ, "labels": '[{"class": "cable", "polygon": [[1,1],[2,2]]}]'}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": RQ, "labels": '[{"class": "cable", "polygon": [[1,1],[99999,2],[3,1]]}]'}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": RQ, "labels": "not json"}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files={"image": ("a.jpg", b"junk", "image/jpeg")}, data={"request_id": RQ}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": "unknown"}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers=H, files=jj, data={}), 400, "INVALID_INPUT")   # request_id is required (D9)
    err(c.post("/v1/dataset/add", headers=H, files={**jj, "depth": ("d.png", b"junk", "image/png")}, data={"request_id": RQ}), 400, "INVALID_INPUT")
    err(c.post("/v1/dataset/add", headers={"Authorization": "Bearer wrong"}, files=jj, data={"request_id": RQ}), 401, "UNAUTHORIZED")
    assert len((ds / "metadata.csv").read_text().splitlines()) == 3   # the refused requests wrote nothing
    # privacy filter (D23): a photo with a hand is NOT saved
    class FakeHands:
        available = True
        def __init__(self, v): self.v = v
        def present(self, img, wa): return self.v
    for v, status in ((True, 400), (False, 200), (None, 200)):
        ch = TestClient(create_app(s, det, camera=CameraSource(), hands=FakeHands(v)))
        r = ch.post("/v1/dataset/add", headers=H, files=jj, data={"request_id": RQ})
        assert r.status_code == status, (v, r.text)
        if status == 400:
            assert r.json()["error"] == "INVALID_INPUT" and "hand was detected" in r.json()["message"] and "NOT saved" in r.json()["message"]
        else:
            assert r.json()["warnings"] == (["no_labels", "hands_check_unavailable"] if v is None else ["no_labels"]), r.text
    rows = (ds / "metadata.csv").read_text().splitlines()
    assert len(rows) == 5 and rows[3].split(",")[11] == "no_hands" and rows[4].split(",")[11] == "not_checked", rows   # the refused photo wrote nothing
    print(f"ok 3D: {len(j3['objects'])} objects with pose, pose {j3['timing_ms']['pose']} ms")
    print(f"ok: {len(j['objects'])} objects, total {j['timing_ms']['total']} ms")


if __name__ == "__main__":
    main()
