"""Run from the repository root: python server/tests/test_profile.py   (user menu, profile page, password change; fake detector, temporary data)"""
import sys
import time
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_server import admin
from test_admin import PW, login, make

NEW = "another long passphrase"


def csrf_of(c):
    return next(iter(c.app.state.admin_sessions.values()))["csrf"]


def main():
    s, c, tok, d = make()
    af = d / "admins.yaml"
    # no session: both pages and both POSTs go to the login page
    for m, u in [("get", "/admin/profile"), ("get", "/admin/password"), ("post", "/admin/profile"), ("post", "/admin/password")]:
        r = getattr(c, m)(u); assert r.status_code == 303 and r.headers["location"] == "/admin/login", (m, u)
    login(c)
    # the dashboard shows the user menu: avatar, name, links, logout inside the dropdown
    r = c.get("/admin"); assert 'class="usermenu"' in r.text and 'href="/admin/profile#profile"' in r.text and "Log out" in r.text
    assert 'class="av a' in r.text and ">ana<" in r.text
    csrf = csrf_of(c)
    # the session ends after INACTIVITY
    r = c.get("/admin/static/activity.js"); assert r.status_code == 200 and "keepalive" in r.text and "/admin/static/activity.js" in c.get("/admin").text
    assert c.get("/admin/part/keepalive").status_code == 204
    sid = next(iter(c.app.state.admin_sessions)); c.app.state.admin_sessions[sid]["last"] -= 300   # 5 min of silence
    before = c.app.state.admin_sessions[sid]["last"]; assert c.get("/admin/part/keepalive").status_code == 204 and c.app.state.admin_sessions[sid]["last"] > before + 250   # the keepalive renews it
    r = c.get("/admin/part/notifbadge"); assert r.status_code == 200 and c.app.state.admin_sessions[sid]["last"] < time.time() - 1e-9   # the automatic refresh does not
    assert "Edit profile" in c.get("/admin/profile").text and "Change password" in c.get("/admin/password").text and "Edit profile" in c.get("/admin/password").text
    assert c.post("/admin/profile", data={"display_name": "X", "avatar": "a2"}).status_code == 403
    assert c.post("/admin/profile", data={"csrf": "wrong", "display_name": "X", "avatar": "a2"}).status_code == 403
    assert c.post("/admin/profile", data={"csrf": csrf, "display_name": "X", "avatar": "evil"}).status_code == 400
    assert c.post("/admin/profile", data={"csrf": csrf, "display_name": "x" * 41, "avatar": "a2"}).status_code == 400
    assert c.post("/admin/profile", data={"csrf": csrf, "display_name": "bad\x07name", "avatar": "a2"}).status_code == 400
    r = c.post("/admin/profile", data={"csrf": csrf, "display_name": "<script>alert(1)</script>", "avatar": "a3"})
    assert r.status_code == 200 and "Profile saved" in r.text and "<script>alert(1)" not in r.text and "&lt;script&gt;" in r.text
    assert admin.profile_of(af, "ana")["avatar"] == "a3" and "ana" in admin.load_admins(af)
    r = c.post("/admin/profile", data={"csrf": csrf, "display_name": "Ana Silva", "avatar": "a5"})
    p = admin.profile_of(af, "ana"); assert p["name"] == "Ana Silva" and p["initials"] == "AS" and p["avatar"] == "a5" and p["login"] == "ana"
    assert 'class="av a5"' in c.get("/admin").text and "Ana Silva" in c.get("/admin").text
    c.post("/admin/profile", data={"csrf": csrf, "display_name": "  ", "avatar": "a1"})   # empty name = back to the login name
    assert admin.profile_of(af, "ana")["name"] == "ana"
    assert admin.load_admins(af)["ana"]["password"].startswith("scrypt$")   # the profile save did not touch the password hash
    # password change: a second session of the same user must end, the first one stays
    other = TestClient(c.app, follow_redirects=False); login(other); assert other.get("/admin").status_code == 200
    def pw(**kw): return c.post("/admin/password", data={"csrf": csrf, "current": PW, "new": NEW, "repeat": NEW, **kw})
    assert c.post("/admin/password", data={"current": PW, "new": NEW, "repeat": NEW}).status_code == 403   # no CSRF
    r = pw(repeat="different one!!"); assert r.status_code == 400 and "different" in r.text
    r = pw(new="short", repeat="short"); assert r.status_code == 400 and "at least" in r.text
    r = pw(new=PW, repeat=PW); assert r.status_code == 400 and "different from the current" in r.text
    r = pw(current="wrong password!"); assert r.status_code == 400 and "wrong" in r.text
    assert admin.check_password(PW, admin.load_admins(af)["ana"]["password"])   # nothing changed so far
    r = pw(); assert r.status_code == 200 and "Password changed" in r.text
    assert admin.check_password(NEW, admin.load_admins(af)["ana"]["password"]) and not admin.check_password(PW, admin.load_admins(af)["ana"]["password"])
    assert c.get("/admin").status_code == 200 and other.get("/admin").status_code == 303   # this session stays, the other one ended
    assert login(TestClient(c.app, follow_redirects=False)).status_code == 401              # old password no longer works
    assert login(TestClient(c.app, follow_redirects=False), pw=NEW).status_code == 303
    # wrong current password is rate limited like the login
    s2, c2, tok2, d2 = make(); login(c2); cs2 = csrf_of(c2)
    for _ in range(3):
        assert c2.post("/admin/password", data={"csrf": cs2, "current": "nope nope nope", "new": NEW, "repeat": NEW}).status_code == 400
    r = c2.post("/admin/password", data={"csrf": cs2, "current": PW, "new": NEW, "repeat": NEW}); assert r.status_code == 429
    assert admin.check_password(PW, admin.load_admins(d2 / "admins.yaml")["ana"]["password"])
    # 2FA on the account page
    s3, c3, tok3, d3 = make({"max_failures": 20}); login(c3); cs3 = csrf_of(c3); af3 = d3 / "admins.yaml"; ss = next(iter(c3.app.state.admin_sessions.values()))
    assert "Set up 2FA" in c3.get("/admin/profile").text
    assert c3.post("/admin/2fa/start", data={"current": PW}).status_code == 403   # no CSRF
    assert c3.post("/admin/2fa/enable", data={"csrf": cs3, "code": "123456"}).status_code == 400   # not started
    r = c3.post("/admin/2fa/start", data={"csrf": cs3, "current": "wrong password"}); assert r.status_code == 400 and "wrong" in r.text and "totp_secret" not in admin.load_admins(af3)["ana"]
    r = c3.post("/admin/2fa/start", data={"csrf": cs3, "current": PW}); assert r.status_code == 200 and "data:image/svg" in r.text
    sec = ss["totp_pending"]; assert sec in r.text and "totp_secret" not in admin.load_admins(af3)["ana"]   # nothing stored before the code is proven
    r = c3.post("/admin/2fa/enable", data={"csrf": cs3, "code": "000000"}); assert r.status_code == 400 and "totp_secret" not in admin.load_admins(af3)["ana"]
    code = admin.totp_at(sec, int(time.time() // 30))
    r = c3.post("/admin/2fa/enable", data={"csrf": cs3, "code": code}); assert r.status_code == 200 and "2FA is on" in r.text
    assert admin.load_admins(af3)["ana"]["totp_secret"] == sec and "totp_pending" not in ss
    r = login(TestClient(c3.app, follow_redirects=False)); assert r.status_code == 303 and r.headers["location"] == "/admin/login/code"   # the next login asks for a code
    assert c3.post("/admin/2fa/start", data={"csrf": cs3, "current": PW}).status_code == 400   # already on
    r = c3.post("/admin/2fa/disable", data={"csrf": cs3, "current": PW, "code": code}); assert r.status_code == 400   # the code of the enabling step cannot be reused
    assert "totp_secret" in admin.load_admins(af3)["ana"]
    nxt = admin.totp_at(sec, int(time.time() // 30) + 1)
    r = c3.post("/admin/2fa/disable", data={"csrf": cs3, "current": "wrong password", "code": nxt}); assert r.status_code == 400
    r = c3.post("/admin/2fa/disable", data={"csrf": cs3, "current": PW, "code": nxt}); assert r.status_code == 200 and "2FA is off" in r.text and "totp_secret" not in admin.load_admins(af3)["ana"]
    # require_2fa on the server: no turning it off
    s4, c4, tok4, d4 = make({"require_2fa": True}); admin.set_admin(d4 / "admins.yaml", "ana", totp=True)
    sec4 = admin.load_admins(d4 / "admins.yaml")["ana"]["totp_secret"]
    r = c4.post("/admin/login", data={"username": "ana", "password": PW}); assert r.headers["location"] == "/admin/login/code"
    c4.post("/admin/login/code", data={"code": admin.totp_at(sec4, int(time.time() // 30))}); cs4 = csrf_of(c4)
    r = c4.post("/admin/2fa/disable", data={"csrf": cs4, "current": PW, "code": admin.totp_at(sec4, int(time.time() // 30) + 1)}); assert r.status_code == 400 and "requires 2FA" in r.text
    assert "totp_secret" in admin.load_admins(d4 / "admins.yaml")["ana"]
    # audit log has the events
    import sqlite3
    ev = {r[0] for r in sqlite3.connect(d / "admin.db").execute("select event from admin_events")}
    assert {"profile_changed", "password_changed"} <= ev and any(e.startswith("login_failed:password_change") for e in {r[0] for r in sqlite3.connect(d2 / "admin.db").execute("select event from admin_events")}), ev
    print("ok: profile")


if __name__ == "__main__":
    main()
