"""The link from a STATION to the central server (first use: the token request of the operator window)"""
import json
import re
import threading
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import urlparse

from fastapi import Body, Request
from fastapi.responses import JSONResponse

from fada_common import discovery, tls
from fada_common.auth import register_station_token
from fada_common.errors import ApiError
from fada_common.names import NAME_RE, clean_pc

COOLDOWN_S = 10   # this station passes on at most one request every 10 seconds


def forward_token_request(url, pc, timeout=5):
    """The status word of the central server ('requested', 'already_requested', 'try_later')"""
    req = urllib.request.Request(url.rstrip("/") + "/v1/station/token-request", data=json.dumps({"pc": pc}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=tls.unchecked_context()) as r:   # no certificate yet, and only the name of this PC travels
            body = json.loads(r.read(10_000).decode())
    except (urllib.error.URLError, ValueError, TimeoutError) as e:
        raise OSError(str(e)) from e
    status = body.get("status") if isinstance(body, dict) else None
    if status not in ("requested", "already_requested", "try_later"):
        raise OSError("the central server answered something unexpected")
    return status


def fetch_station_id(url, token, timeout=5, context=None):
    """Asks the central server who this token belongs to"""
    req = urllib.request.Request(url.rstrip("/") + "/v1/station/whoami", headers={"Authorization": "Bearer " + token})
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=context) as r:
            body = json.loads(r.read(10_000).decode())
    except urllib.error.HTTPError as e:
        if e.code in (401, 403):
            raise PermissionError("the central server does not know this token") from e
        raise OSError(f"the central server answered {e.code}") from e
    except (urllib.error.URLError, ValueError, TimeoutError) as e:
        raise OSError(str(e)) from e
    sid = body.get("station_id") if isinstance(body, dict) else None
    if not isinstance(sid, str) or not NAME_RE.match(sid):
        raise OSError("the central server answered something unexpected")
    return sid


def activate_code(url, code, timeout=5, context=None):
    """(station name, token) for the one-time code of a token file"""
    req = urllib.request.Request(url.rstrip("/") + "/v1/station/activate", data=json.dumps({"code": code}).encode(), headers={"Content-Type": "application/json"}, method="POST")
    try:
        with urllib.request.urlopen(req, timeout=timeout, context=context) as r:   # the certificate is checked BEFORE the code is sent
            body = json.loads(r.read(10_000).decode())
    except urllib.error.HTTPError as e:
        try:
            why = str(json.loads(e.read(2000).decode()).get("message"))
        except (ValueError, AttributeError, OSError):
            why = f"HTTP {e.code}"
        if e.code in (401, 403):
            raise PermissionError(why) from e
        if e.code in (404, 405) or why in ("Not Found", "Method Not Allowed"):
            raise LookupError(why) from e
        raise OSError(why) from e
    except (urllib.error.URLError, ValueError, TimeoutError) as e:
        raise OSError(str(e)) from e
    sid, token = (body.get("station_id"), body.get("token")) if isinstance(body, dict) else (None, None)
    if not isinstance(sid, str) or not NAME_RE.match(sid) or not isinstance(token, str) or not 8 <= len(token) <= 200:
        raise OSError("the central server answered something unexpected")
    return sid, token


URL_RE = re.compile(r"^https?://[A-Za-z0-9.\-]{1,253}(:\d{1,5})?$")
LOCAL = ("127.0.0.1", "::1")


def clean_url(text):
    """'192.168.1.20' -> 'https://192.168.1.20:8000'. Raises ValueError when it is not a plain server address."""
    u = str(text or "").strip().rstrip("/")
    if u and "://" not in u:
        u = "https://" + u
    if not URL_RE.match(u):
        raise ValueError("write the server address like 192.168.1.20:8000")
    p = urlparse(u)
    if p.port is None:
        u += ":8000"
    elif p.port is not None and not 0 < p.port < 65536:
        raise ValueError("wrong port number")
    return u


def saved_file(settings):
    return Path(settings.data_dir) / "central.json"


def current_url(settings):
    """(address, where it comes from): "config" (config.yaml, .env or --central; it wins), "saved" (chosen in the window) or ("", "")."""
    def safe(u):   # a station that has the certificate of its server never talks to it in plain HTTP
        return "https://" + u[7:] if u.startswith("http://") and tls.has_pinned(settings.data_dir) else u
    url = ((settings.central or {}).get("url") or "").strip()
    if url.startswith(("http://", "https://")):
        return safe(url), "config"
    try:
        return safe(clean_url(json.loads(saved_file(settings).read_text())["url"])), "saved"
    except (OSError, ValueError, KeyError, TypeError):
        return "", ""


def is_fada_server(url, timeout=3):
    """True when a FADA API answers there: whoami without a token is refused with the API's own UNAUTHORIZED answer. No token is sent."""
    try:
        urllib.request.urlopen(url + "/v1/station/whoami", timeout=timeout, context=tls.unchecked_context()).close()   # nothing secret is sent
    except urllib.error.HTTPError as e:
        try:
            return e.code == 401 and json.loads(e.read(2000).decode()).get("error") == "UNAUTHORIZED"
        except (ValueError, AttributeError, OSError):
            return False
    except (urllib.error.URLError, ValueError, OSError):
        return False
    return False


def install_token_forward(app, settings):
    def only_this_pc(request):
        """The choice of the server is made at the station itself: no other computer, and no foreign web page in its browser."""
        origin = request.headers.get("origin")
        if request.client is None or request.client.host not in LOCAL or (origin and origin.split("://", 1)[-1] != request.headers.get("host")):
            raise ApiError("UNAUTHORIZED", "the central server can only be chosen on the station itself")

    @app.get("/v1/station/central", include_in_schema=False)
    def central_now(request: Request):
        only_this_pc(request)
        url, source = current_url(settings)
        return {"url": url, "source": source}

    @app.get("/v1/station/discover", include_in_schema=False)
    def central_search(request: Request):
        only_this_pc(request)
        return {"servers": discovery.search()}

    @app.post("/v1/station/central", include_in_schema=False)
    def central_choose(request: Request, body: dict = Body(...)):
        only_this_pc(request)
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise ApiError("INVALID_INPUT", "send JSON")
        if current_url(settings)[1] == "config":
            raise ApiError("INVALID_INPUT", "the server address is set in config.yaml or .env of this station: change it there")
        try:
            url = clean_url(body.get("url"))
        except ValueError as e:
            raise ApiError("INVALID_INPUT", str(e))
        if not is_fada_server(url):
            raise ApiError("TIMEOUT", "no FADA server answers at " + url)
        f = saved_file(settings); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps({"url": url}))
        return {"url": url, "source": "saved"}

    state = {"t": 0.0}
    lock = threading.Lock()

    @app.post("/v1/station/token-request", include_in_schema=False)
    async def token_request(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        pc = clean_pc(body.get("pc")) if isinstance(body, dict) else ""
        with lock:
            if time.time() - state["t"] < COOLDOWN_S:
                return JSONResponse({"status": "already_requested"})
            state["t"] = time.time()
        url = current_url(settings)[0]
        if not url:
            return JSONResponse({"status": "not_delivered"})
        try:
            return JSONResponse({"status": forward_token_request(url, pc)})
        except OSError:
            return JSONResponse({"status": "not_delivered"})   # the central server cannot be reached: the window says so

    # A token that the central server made for this station is pasted into the window
    tries = []

    @app.post("/v1/station/import", include_in_schema=False)
    async def import_file(request: Request):
        """A token file chosen on the station: its one-time code is exchanged with the central server for the token. Only for this PC (the answer carries the token)."""
        only_this_pc(request)
        if not request.headers.get("content-type", "").startswith("application/json"):
            raise ApiError("INVALID_INPUT", "send JSON")
        raw = await request.body()
        try:
            body = json.loads(raw) if len(raw) <= 4000 else None
            ok = body["format"] == "fada-station-file" and body["version"] in (1, 2) and isinstance(body["code"], str) and 20 <= len(body["code"]) <= 100
            url = clean_url(body["server"])
            certificate = body["certificate"] if body["version"] == 2 else None   # version 2: an HTTPS server with its certificate
            context = tls.trust_only(certificate) if certificate is not None else None
            ok = ok and (certificate is None or url.startswith("https://"))
        except (ValueError, KeyError, TypeError):
            ok = False
        if not ok:
            raise ApiError("INVALID_INPUT", "this is not a FADA token file")
        current, source = current_url(settings)
        if source == "config":
            try:
                same = clean_url(current).split("://", 1)[1] == url.split("://", 1)[1]   # the same address
            except ValueError:
                same = False
            if not same:
                raise ApiError("INVALID_INPUT", f"this file is for {url}, but config.yaml or .env of this station set another server")
            if certificate is None:
                url = current.rstrip("/")
        elif not is_fada_server(url):
            raise ApiError("TIMEOUT", "no FADA server answers at " + url)
        try:
            sid, token = activate_code(url, body["code"], context=context)
        except PermissionError:
            raise ApiError("UNAUTHORIZED", "this token file is no longer valid (already used, expired or revoked): ask for a new one")
        except LookupError:
            raise ApiError("INVALID_INPUT", "the server is too old for token files: update it")
        except OSError as e:
            if "CERTIFICATE_VERIFY_FAILED" in str(e):
                raise ApiError("UNAUTHORIZED", "the server does not match the certificate in this file: ask for a new one")
            raise ApiError("TIMEOUT", "the central server did not take the file: " + str(e))
        register_station_token(settings.stations_file, sid, token)
        tls.pin(settings.data_dir, certificate)
        if source != "config":
            f = saved_file(settings); f.parent.mkdir(parents=True, exist_ok=True); f.write_text(json.dumps({"url": url}))
        return JSONResponse({"station_id": sid, "token": token})

    @app.post("/v1/station/enroll", include_in_schema=False)
    async def enroll(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        token = body.get("token") if isinstance(body, dict) else None
        if not isinstance(token, str) or not 8 <= len(token) <= 200:
            raise ApiError("INVALID_INPUT", "paste the station token")
        with lock:
            now = time.time()
            tries[:] = [x for x in tries if now - x < 60]
            if len(tries) >= 5:
                raise ApiError("INVALID_INPUT", "too many tries: wait a minute")
            tries.append(now)
        url = current_url(settings)[0]
        if not url:
            raise ApiError("INVALID_INPUT", "this station has no central server yet: choose one first")
        try:
            sid = fetch_station_id(url, token, context=tls.station_context(settings.data_dir))
        except PermissionError:
            raise ApiError("UNAUTHORIZED", "invalid token")
        except OSError:
            raise ApiError("TIMEOUT", "the central server could not be reached")
        register_station_token(settings.stations_file, sid, token)
        return JSONResponse({"station_id": sid})
