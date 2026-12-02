"""Samples from a station to the central server. python common/tests/test_sample_upload.py"""
import csv
import io
import json
import socket
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import httpx
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from fada_common.auth import add_station, register_station_token
from fada_common.settings import load_settings
from fada_server.central import create_app
from try_errors import FakeDetector


def rows(d):
    f = d / "dataset_log" / "metadata.csv"
    return list(csv.DictReader(open(f))) if f.exists() else []


def main():
    base = replace(load_settings(), camera={"type": "none"}, hands={"enabled": False})
    dc, ds = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    central = create_app(replace(base, data_dir=dc, stations_file=dc / "stations.yaml", admin={"enabled": True}), FakeDetector())
    token = add_station(dc / "stations.yaml", "posto-1")

    def serve():
        srv = uvicorn.Server(uvicorn.Config(central, host="127.0.0.1", port=port, log_level="error"))
        th = threading.Thread(target=srv.run, daemon=True); th.start()
        for _ in range(100):
            if srv.started:
                return srv, th
            time.sleep(0.1)
        raise AssertionError("the central server did not start")

    register_station_token(ds / "stations.yaml", "posto-1", token)
    app = create_app(replace(base, data_dir=ds, stations_file=ds / "stations.yaml", admin={"enabled": False}, central={"url": f"http://127.0.0.1:{port}"}), FakeDetector())
    sta = TestClient(app); H = {"Authorization": "Bearer " + token}
    b = io.BytesIO(); Image.new("RGB", (320, 240), (90, 90, 90)).save(b, "JPEG"); photo = b.getvalue()

    def add():
        d = sta.post("/v1/detect", headers=H, files={"image": ("p.jpg", photo)}); assert d.status_code == 200, d.text
        r = sta.post("/v1/dataset/add", headers=H, files={"image": ("p.jpg", photo)}, data={"request_id": d.json()["request_id"],
                     "labels": json.dumps([{"class": "main_board", "polygon": [[10, 10], [100, 10], [100, 90]]}])})
        assert r.status_code == 200, r.text
        return r.json()

    finish = lambda: sta.post("/v1/display/complete", headers=H, json={})
    up = app.state.uploader
    up.stopped = True; up.wake.set(); time.sleep(0.3)                                    # the test drives the sending itself
    first = add()                                                                       # a photo waits until its display is finished
    assert first["server"] == "waiting" and "finished" in first["server_message"] and rows(ds)[0]["display_id"] == "" and up.pending() == [], first
    add()
    srv, th = serve()
    assert up.flush() == {} and rows(dc) == []                                           # server running, display still open: nothing is sent
    assert finish().status_code == 200
    group = {r["display_id"] for r in rows(ds)}; assert len(group) == 1 and group.pop().startswith("G"), rows(ds)
    assert {v[0] for v in up.flush().values()} == {"sent"}
    got = rows(dc)
    assert [r["station_id"] for r in got] == ["posto-1"] * 2 and {r["display_id"] for r in got} == {"D10"} and {r["status"] for r in got} == {"pending"}, got   # one number per display
    for r in got:
        stem = Path(r["image"]).stem
        assert (dc / "dataset_log" / "images" / r["image"]).read_bytes() == photo and (dc / "dataset_log" / "labels" / (stem + ".txt")).read_text().startswith(str(base.classes.index("main_board")) + " ")
    assert up.flush() == {} and up.pending() == []                                      # nothing is sent twice by the station...
    (ds / "dataset_log" / "sent.json").write_text("{}")
    assert {v[0] for v in up.flush().values()} == {"sent"} and len(rows(dc)) == 2       # ...and the server keeps one copy if it is
    assert finish().status_code == 200 and finish().status_code == 200                   # nothing open: no number is used
    add(); finish(); up.flush()
    assert [r["display_id"] for r in rows(dc)] == ["D10", "D10", "D11"], rows(dc)        # the next display, the next number
    old = dict(got[0], image=got[0]["image"].replace(".jpg", "o.jpg"), display_id="D30") # an older station that sends its own number is still accepted
    url = f"http://127.0.0.1:{port}/v1/station/sample"
    meta = dict(got[0], image=got[0]["image"].replace(".jpg", "x.jpg"))
    post = lambda m, labels="0 0.1 0.1 0.2 0.1 0.2 0.2\n", tok=token: httpx.post(url, data={"meta": json.dumps(m), "labels": labels}, files={"image": ("a.jpg", photo)}, headers={"Authorization": "Bearer " + tok})
    assert post(meta, tok="wrong-token-wrong").status_code == 401
    assert post(old).status_code == 200 and rows(dc)[-1]["display_id"] == "D30"
    new = dict(meta, image=got[0]["image"].replace(".jpg", "n.jpg"), display_id="G20260101000000-ABCDEF")
    assert post(new).status_code == 200 and rows(dc)[-1]["display_id"] == "D31"           # never a number already in use
    for bad in (dict(meta, image="../../x.jpg"), dict(meta, image="20260101_000000_other_abc.jpg"), dict(meta, display_id="D7"), dict(meta, classes_version="999")):
        r = post(bad); assert r.status_code == 400 and r.json()["message"].startswith("sample:"), (bad, r.text)
    assert post(meta, labels="99 0.1 0.1 0.2 0.1 0.2 0.2").status_code == 400 and post(meta, labels="0 5 5 5 5 5 5").status_code == 400 and len(rows(dc)) == 5
    assert sta.post("/v1/station/sample").status_code != 200                            # a station does not receive samples
    srv.should_exit = True; th.join(timeout=10); up.stopped = True
    print("ok: sample upload")


if __name__ == "__main__":
    main()
