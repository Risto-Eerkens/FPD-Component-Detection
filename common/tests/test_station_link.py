"""Link of a station to the central server: alive signal, records, offline queue, revocation, admin pages. python common/tests/test_station_link.py"""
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

from fada_common.auth import add_station, register_station_token, revoke_station
from fada_common.settings import load_settings
from fada_server import dashboard, hazard_page
from fada_server.central import create_app
from try_errors import FakeDetector

TABLES = ("requests", "hazard_decisions", "reports", "display_events")


def count(app_dir):
    import sqlite3
    c = sqlite3.connect(app_dir / "trace.db")
    return [c.execute(f"SELECT COUNT(*) FROM {t}").fetchone()[0] for t in TABLES]


def main():
    base = replace(load_settings(), camera={"type": "none"}, hands={"enabled": False})
    dc, ds = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cset = replace(base, data_dir=dc, stations_file=dc / "stations.yaml", admin={**(base.admin or {}), "enabled": True})
    central = create_app(cset, FakeDetector())
    token = add_station(dc / "stations.yaml", "posto-1")
    other = add_station(dc / "stations.yaml", "posto-2")

    def serve():
        srv = uvicorn.Server(uvicorn.Config(central, host="127.0.0.1", port=port, log_level="error"))
        th = threading.Thread(target=srv.run, daemon=True); th.start()
        for _ in range(100):
            if srv.started:
                return srv, th
            time.sleep(0.1)
        raise AssertionError("the central server did not start")

    url = f"http://127.0.0.1:{port}"
    register_station_token(ds / "stations.yaml", "posto-1", token)
    app = create_app(replace(base, data_dir=ds, stations_file=ds / "stations.yaml", admin={"enabled": False}, central={"url": url}), FakeDetector())
    link = app.state.uploader; link.stopped = True; link.wake.set(); time.sleep(0.3)   # the test drives the cycles itself
    sta = TestClient(app); H = {"Authorization": "Bearer " + token}
    b = io.BytesIO(); Image.new("RGB", (320, 240), (90, 90, 90)).save(b, "JPEG"); photo = b.getvalue()
    d = sta.post("/v1/detect", headers=H, files={"image": ("p.jpg", photo)}); assert d.status_code == 200, d.text
    rid = d.json()["request_id"]
    assert sta.post("/v1/hazard/confirm", headers=H, json={"request_id": rid, "decision": "false_alarm", "note": "x"}).status_code == 200
    assert sta.post("/v1/report", headers=H, json={"request_id": rid, "type": "lamp_not_detected", "note": "<b>n</b>"}).status_code == 200
    assert sta.post("/v1/display/complete", headers=H, json={"display_id": "D11"}).status_code == 200

    assert link.cycle() == "unreachable"                                                       # server down: everything waits
    st = sta.get("/v1/station/link", headers=H).json(); assert st["state"] == "unreachable" and st["waiting"] == 4, st
    srv, th = serve()
    assert link.cycle() == "connected" and count(dc) == [1, 1, 1, 1], (link.message, count(dc))
    assert sta.get("/v1/station/link", headers=H).json()["waiting"] == 0
    assert (dc / "review" / rid / (rid + ".jpg")).read_bytes() == photo                         # the photo of the alert / report arrived
    assert link.cycle() == "connected" and count(dc) == [1, 1, 1, 1]
    link.link_file.write_text(json.dumps({"accepted": json.loads(link.link_file.read_text())["accepted"], "cursor": {}}))
    assert link.cycle() == "connected" and count(dc) == [1, 1, 1, 1]                            # sent twice, stored once
    # the admin pages see it
    stations = {x["station"]: x for x in dashboard.stations_status(cset)["stations"]}
    assert stations["posto-1"]["online"] and not stations["posto-2"]["online"], stations
    assert dashboard.errors(cset, "24h")["total"] == 1 and hazard_page.image_file(dc, rid) is not None
    assert hazard_page.photo_detail(cset, rid)["station"] == "posto-1"
    # the server checks what it gets
    post = lambda kind, meta, tok=token: httpx.post(url + "/v1/station/event", data={"kind": kind, "meta": json.dumps(meta)}, headers={"Authorization": "Bearer " + tok})
    now = "2026-11-27T20:00:00Z"
    assert post("display", {"ts": now, "origin_id": 9}, "wrong-token-wrong").status_code == 401
    for kind, meta, tok in (("report", {"ts": now, "request_id": "abcd1234", "type": "other"}, token), ("report", {"ts": now, "request_id": rid, "type": "other"}, other),
                            ("decision", {"ts": now, "request_id": rid, "decision": "yes"}, token), ("display", {"ts": "yesterday"}, token), ("request", {"ts": now, "request_id": "../x"}, token)):
        r = post(kind, meta, tok); assert r.status_code == 400 and r.json()["message"].startswith("event:"), (kind, meta, r.text)
    assert count(dc) == [1, 1, 1, 1]
    # revoked on the server: the station stops accepting the token
    revoke_station(dc / "stations.yaml", "posto-1")
    assert link.cycle() == "revoked" and sta.get("/v1/health", headers=H).status_code == 401
    new = add_station(dc / "stations.yaml", "posto-1")                                          # a new token lifts it
    assert sta.post("/v1/station/enroll", json={"token": new}).status_code == 200
    assert sta.get("/v1/health", headers={"Authorization": "Bearer " + new}).status_code == 200 and link.cycle() == "connected"
    # a token the server never knew is not revoked on the station
    local = add_station(ds / "stations.yaml", "local-1"); link.see(local)
    assert link.cycle() == "refused" and sta.get("/v1/health", headers={"Authorization": "Bearer " + local}).status_code == 200
    srv.should_exit = True; th.join(timeout=10)
    print("ok: station link")


if __name__ == "__main__":
    main()
