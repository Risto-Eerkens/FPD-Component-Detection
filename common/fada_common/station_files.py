"""Token files (CENTRAL SERVER): instead of typing the long station token, the station reads a small file made when the station is created"""
import hashlib
import json
import secrets
import threading
import time
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Request
from fastapi.responses import JSONResponse

from fada_common.auth import add_station, load_stations
from fada_common.errors import ApiError

CODE_HOURS = 24
TRIES_PER_MINUTE = 5
FORMAT = "fada-station-file"
_lock = threading.RLock()


def _hash(code):
    return hashlib.sha256(code.encode()).hexdigest()


def _path(stations_file):
    return Path(stations_file).with_name("station_codes.json")


def _load(stations_file):
    """{hash: {"station", "expires" (unix time)}} without the expired ones."""
    try:
        d = json.loads(_path(stations_file).read_text())
        return {h: v for h, v in d.items() if v["expires"] > time.time()}
    except (OSError, ValueError, KeyError, TypeError, AttributeError):
        return {}


def _save(stations_file, codes):
    p = _path(stations_file); p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(codes, indent=1))
    tmp.replace(p)


def drop_codes(stations_file, station_id):
    """The pending codes of this station stop working (revoked, a new file, or the token was pasted instead)."""
    with _lock:
        codes = _load(stations_file)
        left = {h: v for h, v in codes.items() if v["station"] != station_id}
        if len(left) != len(codes):
            _save(stations_file, left)


def new_station_file(stations_file, station_id, server_url, certificate=None):
    """The content of a token file for an existing station (version 2 when the server uses HTTPS: it carries the public certificate)"""
    with _lock:
        drop_codes(stations_file, station_id)
        code, expires = secrets.token_urlsafe(32), time.time() + CODE_HOURS * 3600
        codes = _load(stations_file)
        codes[_hash(code)] = {"station": station_id, "expires": expires}
        _save(stations_file, codes)
    return json.dumps({"format": FORMAT, "version": 2 if certificate else 1, "server": server_url, **({"certificate": certificate} if certificate else {}), "station": station_id, "code": code,
                       "expires": datetime.fromtimestamp(expires, timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")}, indent=1)


def redeem(stations_file, code):
    """(station_id, new token) for a pending code, which is used up; None when it is not valid."""
    with _lock:
        codes = _load(stations_file)
        v = codes.pop(_hash(code), None)
        if v is None:
            return None
        _save(stations_file, codes)
        st = load_stations(stations_file).get(v["station"])
        if st is None or st.get("revoked"):
            return None
        return v["station"], add_station(stations_file, v["station"])


def install_activation(app, settings):
    tries = []

    @app.post("/v1/station/activate", include_in_schema=False)   # no token: this is how a station gets one
    async def activate(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        code = body.get("code") if isinstance(body, dict) else None
        if not isinstance(code, str) or not 20 <= len(code) <= 100:
            raise ApiError("INVALID_INPUT", "no activation code")
        ip = request.client.host if request.client else "?"
        with _lock:
            now = time.time()
            tries[:] = [x for x in tries if now - x[0] < 60]
            if sum(1 for _, a in tries if a == ip) >= TRIES_PER_MINUTE:
                raise ApiError("INVALID_INPUT", "too many tries: wait a minute")
            tries.append((now, ip))
        got = redeem(settings.stations_file, code)
        if got is None:
            raise ApiError("UNAUTHORIZED", "this activation code is not valid")
        return JSONResponse({"station_id": got[0], "token": got[1]})
