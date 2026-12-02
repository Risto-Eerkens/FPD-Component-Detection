"""Run from the repository root: python server/tests/test_admin.py   (fake detector, temporary data, no models; checks the login layer only)"""
import sys
import tempfile
import time
from dataclasses import replace
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from fastapi.testclient import TestClient

from fada_server import admin
from fada_common.auth import add_station
from fada_server.central import create_app
from fada_common.settings import load_settings
from try_errors import FakeDetector

PW = "correct horse battery"


def make(extra=None):
    d = Path(tempfile.mkdtemp())
    s = load_settings()
    cfg = {"enabled": True, "idle_minutes": 10, "max_failures": 3, "lock_minutes": 5, "require_2fa": False, **(extra or {})}
    s = replace(s, data_dir=d, stations_file=d / "stations.yaml", admin=cfg, camera={"type": "none"}, hands={"enabled": False})
    tok = add_station(s.stations_file, "posto-t")
    admin.set_admin(d / "admins.yaml", "ana", PW, role="root")
    return s, TestClient(create_app(s, FakeDetector()), follow_redirects=False), tok, d


def login(c, user="ana", pw=PW):
    return c.post("/admin/login", data={"username": user, "password": pw})


def main():
    # unit: passwords and TOTP (RFC 6238 test vector)
    h = admin.hash_password("abc"); assert admin.check_password("abc", h) and not admin.check_password("abd", h) and not admin.check_password("abc", "junk")
    sec = admin.base64.b32encode(b"12345678901234567890").decode()
    assert admin.totp_at(sec, 59 // 30) == "287082"
    assert admin.totp_counter_ok(sec, "287082", now=59) == 1 and admin.totp_counter_ok(sec, "287082", now=59, last_used=1) is None and admin.totp_counter_ok(sec, "000000", now=59) is None
    try:
        admin.set_admin(Path(tempfile.mkdtemp()) / "a.yaml", "x", "short"); assert False
    except ValueError:
        pass

    s, c, tok, d = make()
    # no session: /admin goes to the login page
    r = c.get("/admin"); assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    assert c.get("/admin/login").status_code == 200
    # wrong password and unknown user: same message, 401
    a, b = login(c, pw="wrong password!"), login(c, user="nobody")
    assert a.status_code == b.status_code == 401 and "wrong user or password" in a.text and "wrong user or password" in b.text
    # right password
    r = login(c); assert r.status_code == 303 and r.headers["location"] == "/admin"
    ck = r.headers["set-cookie"].lower(); assert "httponly" in ck and "samesite=strict" in ck and "max-age" not in ck   # no fixed life: the inactivity limit is on the server
    r = c.get("/admin"); assert r.status_code == 200 and "ana" in r.text
    assert TestClient(c.app, follow_redirects=False).get("/admin", headers={"Authorization": f"Bearer {tok}"}).status_code == 303
    assert c.get("/v1/health").status_code == 401   # the admin cookie does not open the station API either
    # logout needs the CSRF token
    csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    assert c.post("/admin/logout", data={"csrf": "x"}).status_code == 403 and c.get("/admin").status_code == 200
    assert c.post("/admin/logout", data={"csrf": csrf}).status_code == 303 and c.get("/admin").status_code == 303
    # cross-site login refused
    assert "refused" in c.post("/admin/login", data={"username": "ana", "password": PW}, headers={"origin": "http://evil.example"}).text
    login(c); sess = next(iter(c.app.state.admin_sessions.values())); sess["last"] -= 11 * 60
    assert c.get("/admin").status_code == 303
    login(c); sess = next(iter(c.app.state.admin_sessions.values())); sess["last"] -= 5 * 60
    assert c.get("/admin").status_code == 200   # 5 min idle is still fine, and the use renews it
    # lockout after max_failures (3): even the right password is refused for lock_minutes
    s, c, tok, d = make()
    for _ in range(3):
        assert login(c, pw="wrong password!").status_code == 401
    assert login(c).status_code == 429 and c.get("/admin").status_code == 303
    ev = [e[3] for e in admin.AdminLog(d).all()]; assert ev.count("login_failed:password") == 3 and "login_blocked" in ev
    try:
        import sqlite3
        sqlite3.connect(d / "admin.db").execute("DELETE FROM admin_events"); assert False
    except Exception as e:
        assert "append-only" in str(e)

    # 2FA: password alone gives no access
    s, c, tok, d = make()
    secret = admin.set_admin(d / "admins.yaml", "ana", None, True)
    r = login(c); assert r.status_code == 303 and r.headers["location"] == "/admin/login/code"
    assert c.get("/admin").status_code == 303   # still only the first step
    assert "wrong code" in c.post("/admin/login/code", data={"code": "000000"}).text
    code = admin.totp_at(secret, int(time.time() // 30))
    r = c.post("/admin/login/code", data={"code": code}); assert r.status_code == 303 and r.headers["location"] == "/admin" and c.get("/admin").status_code == 200
    c2 = TestClient(c.app, follow_redirects=False)   # the same code a second time is refused (replay)
    login(c2); assert "wrong code" in c2.post("/admin/login/code", data={"code": code}).text
    # require_2fa: a user without TOTP cannot log in
    s, c, tok, d = make({"require_2fa": True}); assert login(c).status_code == 401 and "2FA is required" in login(c).text
    # disabled (the default): the routes do not exist
    s0, c0 = make()[0], None
    c0 = TestClient(create_app(replace(s0, admin={"enabled": False}), FakeDetector()), follow_redirects=False)
    assert c0.get("/admin/login").status_code == 400   # unknown route = 400 INVALID_INPUT (no 404 in this API)
    # a browser (Accept: text/html) never sees the JSON error
    s, c, tok, d = make(); html = {"accept": "text/html,application/xhtml+xml,*/*;q=0.8"}
    for path in ("/", "/v1/health", "/v1/station/sample"):   # bare address and API addresses: the admin site
        r = c.get(path, headers=html); assert r.status_code == 303 and r.headers["location"] == "/admin", (path, r.status_code)
    for path in ("/nothing", "/admin/nothing", "/a/b?x=1"):   # unknown address: our 404 page
        r = c.get(path, headers=html); assert r.status_code == 404 and "404 Not Found" in r.text and "href=/admin>Back to login" in r.text, (path, r.status_code)
    for path in ("/", "/nothing", "/v1/health", "/v1/station/sample"):
        r = c.get(path); assert r.status_code in (400, 401) and "error" in r.json(), (path, r.status_code)
    r = c.post("/nothing", headers=html); assert r.status_code == 400 and "error" in r.json()
    assert c.get("/admin/login", headers=html).status_code == 200
    assert c0.get("/", headers=html).status_code == 400   # no admin site (a station): nothing changes
    print("ok: admin login")


main()
