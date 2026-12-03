"""Start the central server (detection API + admin site): python server/run_server.py [--port 8000] [--host 127.0.0.1] [--device cpu] [--no-tls]"""
import argparse
import dataclasses
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "server")]
import uvicorn

from fada_common.auth import load_stations
from fada_common.settings import load_settings
from fada_common import discovery, tls
from fada_server import netinfo
from fada_server.central import create_app

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--device", default=None, help="override config.yaml device: cpu, 0, auto")
ap.add_argument("--config", default=str(ROOT / "server" / "config.yaml"))
ap.add_argument("--no-tls", action="store_true", help="plain HTTP, for development only (the default is HTTPS with the certificate of data/tls/)")
a = ap.parse_args()
s = load_settings(a.config)
if a.device:
    s = dataclasses.replace(s, device=a.device)
if not load_stations(s.stations_file):
    print("No station token yet: create stations on the admin site (Users) or run  python server/make_token.py <station_id>")
app = create_app(s)
scheme, https = "http", {}
if not a.no_tls:   # made at the first start
    cert, key = tls.server_files(s.data_dir, [u.split("://")[1].rsplit(":", 1)[0] for _, u in netinfo.addresses("0.0.0.0", a.port)])
    scheme, https = "https", {"ssl_certfile": str(cert), "ssl_keyfile": str(key)}
netinfo.show(a.host, a.port, admin=bool((s.admin or {}).get("enabled")), scheme=scheme)
if (s.admin or {}).get("enabled") and a.host not in ("127.0.0.1", "localhost"):   # a central server on the network: stations can search for it
    if discovery.start_responder(a.port, tls=bool(https)):
        print(f"Stations on this network can search for this server (UDP port {discovery.PORT}).\n", flush=True)
uvicorn.run(app, host=a.host, port=a.port, **https)
