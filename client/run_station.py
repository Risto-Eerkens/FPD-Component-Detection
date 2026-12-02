"""Start the station API: python client/run_station.py [--port 8000] [--device cpu] [--central URL]"""
import argparse
import dataclasses
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path[:0] = [str(ROOT / "common"), str(ROOT / "client")]
import uvicorn

from fada_common import cpu_speed
from fada_common.auth import load_stations
from fada_common.main import create_app
from fada_common.settings import load_settings

ap = argparse.ArgumentParser()
ap.add_argument("--host", default="127.0.0.1")
ap.add_argument("--port", type=int, default=8000)
ap.add_argument("--device", default=None, help="override config.yaml device: cpu, 0, auto")
ap.add_argument("--central", default=None, help="address of the central server: overrides central.url / FADA_CENTRAL_URL, for example http://192.168.1.10:8000")
ap.add_argument("--config", default=os.environ.get("FADA_STATION_CONFIG") or str(ROOT / "client" / "config.yaml"))   # FADA_STATION_CONFIG: a station installed read-only (AppImage) keeps its config elsewhere
a = ap.parse_args()
s = load_settings(a.config)
if a.device:
    s = dataclasses.replace(s, device=a.device)
if a.central:
    s = dataclasses.replace(s, central={**(s.central or {}), "url": a.central})
if not load_stations(s.stations_file):
    print("No station token yet: the operator window asks for one (an administrator creates it on the server), or run  python client/make_token.py <station_id>")
s = cpu_speed.apply(s)   # a slow CPU checks for hands less often
uvicorn.run(create_app(s, operator_page=ROOT / "client" / "fada_client" / "static" / "app.html"), host=a.host, port=a.port)
