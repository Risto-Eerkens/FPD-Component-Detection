"""Create (or replace) the token of a station: python server/make_token.py posto-01"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_common.auth import add_station
from fada_common.settings import load_settings

if len(sys.argv) != 2:
    sys.exit("usage: python server/make_token.py <station_id>")
print(add_station(load_settings().stations_file, sys.argv[1]))
