"""HTTPS between a station and the central server: the certificate travels in the token file and the station trusts only that one"""
import os
import io
import json
import socket
import ssl
import sys
import tempfile
import threading
import time
import urllib.request
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tests", "common/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import httpx
import uvicorn
from fastapi.testclient import TestClient
from PIL import Image

from fada_common import central_link, station_files, tls
from fada_common.auth import add_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from fada_server.central import create_app as create_central
from try_errors import FakeDetector


def serve(app, data_dir, log):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cert, key = tls.server_files(data_dir, ["192.168.1.9"])

    async def counted(scope, receive, send):
        if scope["type"] == "http":
            log.append(scope["path"])
        await app(scope, receive, send)
    srv = uvicorn.Server(uvicorn.Config(counted, host="127.0.0.1", port=port, log_level="critical", ssl_certfile=str(cert), ssl_keyfile=str(key), lifespan="off"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    for _ in range(100):
        if srv.started:
            break
        time.sleep(0.1)
    return srv, th, port, cert.read_text()


def main():
    base = replace(load_settings(), camera={"type": "none"}, hands={"enabled": False})
    dc, dx, ds = (Path(tempfile.mkdtemp()) for _ in range(3))
    cf = dc / "stations.yaml"
    central = create_central(replace(base, data_dir=dc, stations_file=cf, admin={"enabled": True}), FakeDetector())
    other = create_central(replace(base, data_dir=dx, stations_file=dx / "stations.yaml", admin={"enabled": True}), FakeDetector())
    got, got_other = [], []
    a, ta, port, pem = serve(central, dc, got)
    b, tb, port_other, pem_other = serve(other, dx, got_other)
    url = f"https://127.0.0.1:{port}"

    assert (os.name != "posix" or (dc / "tls" / "key.pem").stat().st_mode & 0o777 == 0o600) and pem != pem_other
    assert tls.server_files(dc)[0].read_text() == pem                                        # made once
    try:
        httpx.get(f"http://127.0.0.1:{port}/v1/station/whoami", timeout=3); raise AssertionError("plain HTTP answered")
    except httpx.HTTPError:
        pass
    assert httpx.get(url + "/v1/station/whoami", verify=tls.trust_only(pem)).status_code == 401
    for ctx in (tls.trust_only(pem_other), ssl.create_default_context()):                    # another certificate, or the system authorities: refused
        try:
            urllib.request.urlopen(url + "/v1/station/whoami", context=ctx, timeout=3); raise AssertionError("trusted")
        except urllib.error.URLError as e:
            assert "CERTIFICATE_VERIFY_FAILED" in str(e), e

    settings = replace(base, data_dir=ds, stations_file=ds / "stations.yaml", admin={"enabled": False}, central={"url": ""})
    app = create_app(settings, FakeDetector()); app.state.uploader.stopped = True
    sta = TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1")
    r = sta.post("/v1/station/central", json={"url": f"127.0.0.1:{port}"}); assert r.status_code == 200 and r.json()["url"] == url, r.text   # a typed address is HTTPS
    assert sta.post("/v1/station/token-request", json={"pc": "p"}).json() == {"status": "requested"}   # before any certificate

    add_station(cf, "posto-1")
    text = station_files.new_station_file(cf, "posto-1", url, pem); f = json.loads(text)
    assert f["version"] == 2 and f["certificate"] == pem and "PRIVATE" not in text and len(text.encode()) < 4000, len(text)
    got.clear()
    r = sta.post("/v1/station/import", json={**f, "certificate": pem_other}); assert r.status_code == 401 and "does not match" in r.json()["message"], r.text
    assert "/v1/station/activate" not in got and not tls.has_pinned(ds)                      # the code was not sent
    assert sta.post("/v1/station/import", json={**f, "certificate": "x"}).status_code == 400
    assert sta.post("/v1/station/import", json={**f, "server": url.replace("https", "http")}).status_code == 400   # a certificate needs HTTPS
    r = sta.post("/v1/station/import", json=f); assert r.status_code == 200, r.text
    token = r.json()["token"]
    assert (ds / "server_cert.pem").read_text() == pem and json.loads((ds / "central.json").read_text())["url"] == url

    H = {"Authorization": "Bearer " + token}
    buf = io.BytesIO(); Image.new("RGB", (320, 240), (90, 90, 90)).save(buf, "JPEG"); photo = buf.getvalue()
    full = create_app(settings, FakeDetector()); full.state.uploader.stopped = True; up = full.state.uploader
    up.wake.set(); time.sleep(0.3)
    use = TestClient(full)
    d = use.post("/v1/detect", headers=H, files={"image": ("p.jpg", photo)}); assert d.status_code == 200, d.text
    assert use.post("/v1/dataset/add", headers=H, files={"image": ("p.jpg", photo)}, data={"request_id": d.json()["request_id"], "labels": "[]"}).status_code == 200
    assert use.post("/v1/display/complete", headers=H, json={}).status_code == 200

    # the server is replaced by another one at the saved address: nothing secret reaches it
    (ds / "central.json").write_text(json.dumps({"url": f"https://127.0.0.1:{port_other}"})); got_other.clear()
    assert up.cycle() == "unreachable" and {v[0] for v in up.flush().values()} == {"waiting"} and got_other == [], got_other
    (ds / "central.json").write_text(json.dumps({"url": url.replace("https", "http")}))      # an address saved before HTTPS is used as HTTPS
    assert central_link.current_url(settings) == (url, "saved")
    assert up.cycle() == "connected" and up.pending() == [] and len(list((dc / "dataset_log" / "images").iterdir())) == 1, up.message
    assert "/v1/station/ready" in got and "/v1/station/sample" in got and "/v1/station/event" in got, got

    conf = replace(settings, central={"url": url.replace("https", "http")})                  # .env written before HTTPS
    old = create_app(conf, FakeDetector()); old.state.uploader.stopped = True
    again = station_files.new_station_file(cf, "posto-1", url, pem)
    r = TestClient(old, client=("127.0.0.1", 5000), base_url="http://127.0.0.1").post("/v1/station/import", json=json.loads(again)); assert r.status_code == 200, r.text
    assert central_link.current_url(conf) == (url, "config")

    for s, t in ((a, ta), (b, tb)):
        s.should_exit = True; t.join(timeout=10)
    print("ok: https between station and server")


if __name__ == "__main__":
    main()
