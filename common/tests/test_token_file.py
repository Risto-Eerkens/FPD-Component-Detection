"""Token files: one-time activation code on the central server, /v1/station/import on the station."""
import json
import socket
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tests")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
import httpx
import uvicorn
from fastapi.testclient import TestClient

from fada_common import station_files
from fada_common.auth import add_station, load_stations, revoke_station
from fada_common.main import create_app
from fada_common.settings import load_settings
from test_sample_upload import FakeDetector


def main():
    base = replace(load_settings(), camera={"type": "none"}, hands={"enabled": False})
    dc, ds = Path(tempfile.mkdtemp()), Path(tempfile.mkdtemp())
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    url = f"http://127.0.0.1:{port}"
    cf = dc / "stations.yaml"
    central = create_app(replace(base, data_dir=dc, stations_file=cf, admin={"enabled": True}), FakeDetector())
    old_token = add_station(cf, "posto-1")
    srv = uvicorn.Server(uvicorn.Config(central, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    while not srv.started:
        time.sleep(0.1)
    whoami = lambda t: httpx.get(url + "/v1/station/whoami", headers={"Authorization": "Bearer " + t})
    app = create_app(replace(base, data_dir=ds, stations_file=ds / "stations.yaml", admin={"enabled": False}, central={"url": ""}), FakeDetector())
    app.state.uploader.stopped = True
    sta = TestClient(app, client=("127.0.0.1", 5000), base_url="http://127.0.0.1")
    send = lambda d: sta.post("/v1/station/import", json=d)

    text = station_files.new_station_file(cf, "posto-1", url); f = json.loads(text)
    assert f["server"] == url and f["station"] == "posto-1" and old_token not in text
    assert f["code"] not in (dc / "station_codes.json").read_text()                      # only the hash is stored
    other = TestClient(app, client=("192.168.1.50", 5000), base_url="http://127.0.0.1")
    assert other.post("/v1/station/import", json=f).status_code == 401                   # only the station itself
    assert send({"format": "x"}).status_code == 400 and send({**f, "server": "not an address!"}).status_code == 400
    r = send(f); assert r.status_code == 200, r.text
    tok = r.json()["token"]
    assert r.json()["station_id"] == "posto-1" and whoami(tok).json() == {"station_id": "posto-1"} and whoami(old_token).status_code == 401
    assert sta.get("/v1/health", headers={"Authorization": "Bearer " + tok}).status_code == 200      # the station accepts it, offline too
    assert json.loads((ds / "central.json").read_text())["url"] == url
    r = send(f); assert r.status_code == 401 and "no longer valid" in r.json()["message"], r.text    # works once
    conf = create_app(replace(base, data_dir=ds, stations_file=ds / "stations.yaml", admin={"enabled": False}, central={"url": "http://10.9.9.9:8000"}), FakeDetector())
    conf.state.uploader.stopped = True
    r = TestClient(conf, client=("127.0.0.1", 5000), base_url="http://127.0.0.1").post("/v1/station/import", json=f)
    assert r.status_code == 400 and "set another server" in r.json()["message"], r.text

    def refused(code):   # a fresh rate-limit window is not needed: redeem() is the check behind the route
        return station_files.redeem(cf, code) is None
    a = json.loads(station_files.new_station_file(cf, "posto-1", url))["code"]
    b = json.loads(station_files.new_station_file(cf, "posto-1", url))["code"]
    assert refused(a) and refused("x" * 43)                                              # replaced by a newer file; wrong code
    revoke_station(cf, "posto-1"); assert refused(b) and load_stations(cf)["posto-1"]["revoked"]
    c = json.loads(station_files.new_station_file(cf, "posto-1", url))["code"]; assert refused(c)      # a revoked station gets nothing back
    t2 = add_station(cf, "posto-2")
    d = json.loads(station_files.new_station_file(cf, "posto-2", url))["code"]
    codes = json.loads((dc / "station_codes.json").read_text()); (dc / "station_codes.json").write_text(json.dumps({k: {**v, "expires": 0} for k, v in codes.items()}))
    assert refused(d)                                                                    # expired
    e = json.loads(station_files.new_station_file(cf, "posto-2", url))["code"]
    assert whoami(t2).status_code == 200 and refused(e)                                  # the token was pasted: its file stops working
    got = [httpx.post(url + "/v1/station/activate", json={"code": "y" * 43}).status_code for _ in range(7)]
    assert 401 in got and got[-1] == 400, got                                            # limited tries
    srv.should_exit = True; th.join(timeout=10)
    # a server without the route: the station says so
    old = __import__("fastapi").FastAPI()
    from fada_common.central_link import activate_code
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); p2 = s.getsockname()[1]
    srv = uvicorn.Server(uvicorn.Config(old, host="127.0.0.1", port=p2, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    while not srv.started:
        time.sleep(0.1)
    try:
        activate_code(f"http://127.0.0.1:{p2}", "z" * 43); raise AssertionError("no error")
    except LookupError:
        pass
    srv.should_exit = True; th.join(timeout=10)
    # the window methods (the system dialog is replaced)
    from fada_client.window import TokenApi
    api = TokenApi(path=ds / "window.json"); p = ds / "posto.fada"; p.write_text(text)
    opened = []
    api._dialog = lambda kind, **k: opened.append(k.get("directory")) or ([str(p)] if kind == "OPEN" else [str(ds)])
    assert api.pick_token_file() == {"name": "posto.fada", "text": text} and api.pick_folder(str(ds)) == str(ds)
    assert api.pick_folder(str(ds / "now")) == str(ds) and opened[-1] == str(ds / "now") and (ds / "now").is_dir()   # opens in the folder in use
    assert api.delete_token_file() and not p.exists() and not api.delete_token_file()
    p.write_text("x" * 5000)
    try:
        api.pick_token_file(); raise AssertionError("no error")
    except ValueError:
        pass
    print("ok: token files")


if __name__ == "__main__":
    main()
