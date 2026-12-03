"""Search of the central server on the network and the station routes that choose it. python common/tests/test_discovery.py"""
import socket
import sys
import tempfile
import threading
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
import uvicorn
from fastapi.testclient import TestClient

from fada_common import central_link, discovery
from fada_common.settings import load_settings
from fada_server.central import create_app
from try_errors import FakeDetector


def free_port(kind=socket.SOCK_STREAM):
    with socket.socket(socket.AF_INET, kind) as s:
        s.bind(("127.0.0.1", 0)); return s.getsockname()[1]


def main():
    udp = free_port(socket.SOCK_DGRAM)
    assert discovery.search(timeout=0.4, port=udp, targets=["127.0.0.1"]) == []                      # nobody there
    r = discovery.start_responder(8123, port=udp, name="srv<b>x")
    assert discovery.search(timeout=0.6, port=udp, targets=["127.0.0.1"]) == [{"name": "srvbx", "url": "http://127.0.0.1:8123"}]   # found; odd characters removed from the name
    r.close()
    r = discovery.start_responder(8123, port=udp, name="s", tls=True)
    assert discovery.search(timeout=0.6, port=udp, targets=["127.0.0.1"])[0]["url"] == "https://127.0.0.1:8123"
    r.close()

    assert central_link.clean_url("192.168.1.20") == "https://192.168.1.20:8000" and central_link.clean_url("https://a.local") == "https://a.local:8000" and central_link.clean_url("http://a.local:9/") == "http://a.local:9"
    for bad in ("", "ftp://x", "http://x/path", "a b", "http://user@host", "host:99999"):
        try:
            central_link.clean_url(bad); raise AssertionError(bad)
        except ValueError:
            pass

    d = Path(tempfile.mkdtemp()); s = replace(load_settings(), data_dir=d, stations_file=d / "stations.yaml", camera={"type": "none"}, hands={"enabled": False}, central={})
    port = free_port()
    d1 = Path(tempfile.mkdtemp())
    server = create_app(replace(s, data_dir=d1, stations_file=d1 / "stations.yaml", admin={"enabled": True}), FakeDetector())
    srv = uvicorn.Server(uvicorn.Config(server, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    for _ in range(100):
        if srv.started: break
        time.sleep(0.1)
    app = create_app(replace(s, admin={"enabled": False}), FakeDetector())
    here = TestClient(app, client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8000")
    other = TestClient(app, client=("192.168.1.50", 50000), base_url="http://127.0.0.1:8000")
    assert here.get("/v1/station/central").json() == {"url": "", "source": ""}
    assert other.get("/v1/station/central").status_code in (401, 403) and other.post("/v1/station/central", json={"url": "x"}).status_code in (401, 403)   # only at the station
    assert here.post("/v1/station/central", json={"url": "x"}, headers={"origin": "http://evil.example"}).status_code in (401, 403)
    assert here.post("/v1/station/central", json={"url": f"127.0.0.1:{free_port()}"}).status_code == 504                                              # nothing answers there
    ok = here.post("/v1/station/central", json={"url": f"http://127.0.0.1:{port}"})   # a development server without HTTPS: written in full
    assert ok.status_code == 200 and ok.json() == {"url": f"http://127.0.0.1:{port}", "source": "saved"}, ok.text
    assert here.get("/v1/station/central").json()["source"] == "saved" and (d / "central.json").exists()
    assert here.post("/v1/station/token-request", json={"pc": "p"}).json() == {"status": "requested"}                                                  # reaches the chosen server
    fixed = TestClient(create_app(replace(s, admin={"enabled": False}, central={"url": "http://10.0.0.1:8000"}), FakeDetector()), client=("127.0.0.1", 50000), base_url="http://127.0.0.1:8000")
    assert fixed.get("/v1/station/central").json() == {"url": "http://10.0.0.1:8000", "source": "config"}                                              # config.yaml / .env wins
    assert fixed.post("/v1/station/central", json={"url": f"127.0.0.1:{port}"}).status_code == 400
    srv.should_exit = True; th.join(timeout=10)
    print("ok: server search and choice")


if __name__ == "__main__":
    main()
