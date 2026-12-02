"""Token per station (D25). Only the SHA-256 hash of each token is stored, in data/stations.yaml. Header: Authorization: Bearer <token>."""
import hashlib
import hmac
import secrets
from pathlib import Path

import yaml
from fastapi import Depends
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer

from fada_common.errors import ApiError

bearer = HTTPBearer(auto_error=False, description="Station token (see make_token.py)")


def _hash(token):
    return hashlib.sha256(token.encode()).hexdigest()


def load_stations(path):
    path = Path(path)
    return (yaml.safe_load(path.read_text()) or {}).get("stations", {}) if path.exists() else {}


def add_station(path, station_id):
    """Create a token for a station, store its hash, return the token (shown once)."""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    st = load_stations(path)
    token = secrets.token_urlsafe(32)
    st[station_id] = {"token_sha256": _hash(token)}
    path.write_text(yaml.safe_dump({"stations": st}))
    return token


def register_station_token(path, station_id, token):
    """Store the hash of a token that was made elsewhere (by the central server) for this station: the station's own API then accepts it"""
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    st = load_stations(path)
    st[station_id] = {"token_sha256": _hash(token)}
    path.write_text(yaml.safe_dump({"stations": st}))


def revoke_station(path, station_id):
    """Revoke a station: its token stops working at once"""
    st = load_stations(path)
    if station_id not in st:
        raise ValueError(f"no station called {station_id}")
    st[station_id]["revoked"] = True
    Path(path).write_text(yaml.safe_dump({"stations": st}))
    from fada_common.station_files import drop_codes   # here: station_files imports this module
    drop_codes(path, station_id)


def station_dependency(stations_file):
    def check(cred: HTTPAuthorizationCredentials = Depends(bearer)):
        if cred is None:
            raise ApiError("UNAUTHORIZED", "missing token (Authorization: Bearer <token>)")
        h = _hash(cred.credentials)
        for sid, v in load_stations(stations_file).items():   # re-read: a revoked station stops working at once
            if v.get("revoked"):
                continue
            if hmac.compare_digest(v["token_sha256"], h):
                return sid
        raise ApiError("UNAUTHORIZED", "invalid token")
    return check
