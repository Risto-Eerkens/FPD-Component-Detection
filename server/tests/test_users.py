"""Roles and the Users page: only a root can use it"""
import re
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_server import admin
from test_admin import PW, login, make


def main():
    s, c, tok, d = make()
    f = d / "admins.yaml"
    assert login(c).status_code == 303
    csrf = lambda cl, p="/admin/users": re.search(r'name="csrf" value="([^"]+)"', cl.get(p).text).group(1)
    ck = csrf(c)
    pg = c.get("/admin/users"); assert pg.status_code == 200 and "Create an admin" in pg.text and 'href="/admin/users"' in c.get("/admin").text   # root: the page and the menu entry
    post = lambda url, **k: c.post(url, data={"csrf": ck, "current": PW, **k})
    # create: needs the password, a valid name, a long enough temporary password
    assert c.post("/admin/users/create", data={"csrf": ck, "current": "wrong-password", "name": "bob", "temp": "temporary-pass-1"}).status_code == 400
    assert post("/admin/users/create", name="bad/name", temp="temporary-pass-1").status_code == 400 and post("/admin/users/create", name="bob", temp="short").status_code == 400
    assert post("/admin/users/create", name="bob", temp="temporary-pass-1", role="admin").status_code == 200 and admin.load_admins(f)["bob"]["role"] == "admin" and post("/admin/users/create", name="bob", temp="temporary-pass-1").status_code == 400
    r = post("/admin/users/create", name="Posto.Novo", role="station"); assert r.status_code == 400 and "Posto.Novo" in r.text and 'value="Posto.Novo"' in r.text and "no dots" in r.text   # the error says what was wrong and keeps what was typed
    r = post("/admin/users/create", name="Posto 07", role="station"); assert r.status_code == 200 and "Station posto-07 added" in r.text   # upper case and spaces are fixed
    assert post("/admin/users/create", name="Posto 07", role="station").status_code == 400                                   # and it exists now
    # a temporary password
    b = TestClient(c.app, follow_redirects=False)
    r = login(b, "bob", "temporary-pass-1"); assert r.status_code == 303 and r.headers["location"] == "/admin/profile"
    r = b.get("/admin"); assert r.status_code == 303 and r.headers["location"] == "/admin/profile"
    pb = b.get("/admin/profile"); assert pb.status_code == 200 and "Your password is temporary" in pb.text and 'href="/admin/users"' not in pb.text and 'hx-get="/admin/part/samgpu"' not in pb.text   # not a root: no Users menu, no SAM card
    kb = csrf(b, "/admin/profile")
    assert b.get("/admin/users").status_code == 303   # must change first
    r = b.post("/admin/password", data={"csrf": kb, "current": "temporary-pass-1", "new": "bobs-own-password", "repeat": "bobs-own-password"}); assert r.status_code == 200 and "must_change" not in admin.load_admins(f)["bob"]
    assert b.get("/admin").status_code == 200 and b.get("/admin/users").status_code == 403   # a plain admin: forbidden
    kb = csrf(b, "/admin")
    assert b.post("/admin/users/create", data={"csrf": kb, "current": "bobs-own-password", "name": "eve", "temp": "temporary-pass-1"}).status_code == 403 and "eve" not in admin.load_admins(f)
    assert b.post("/admin/samgpu", data={"csrf": kb, "current": "bobs-own-password", "gpu": ""}).status_code == 403 and b.get("/admin/part/samgpu").text == ""
    assert b.post("/admin/stations/revoke", data={"csrf": kb, "current": "bobs-own-password", "station": "posto-t"}).status_code == 403   # stations: root only
    # revoke: signed out at once, cannot sign in, the account stays
    assert b.get("/admin").status_code == 200
    assert post("/admin/users/act", act="revoke:bob").status_code == 400 and post("/admin/users/act", act="revoke:bob", confirm="confirm").status_code == 400 and "disabled" not in admin.load_admins(f)["bob"]   # CONFIRM in capitals is needed
    assert "Revoke bob" in c.get("/admin/part/userrevoke/bob").text and c.get("/admin/part/userrevoke/ana").text == "" and c.get("/admin/part/userrevoke/0").text == "" and b.get("/admin/part/userrevoke/bob").text == ""
    r = post("/admin/users/act", act="revoke:bob", confirm="CONFIRM"); assert r.status_code == 200 and admin.load_admins(f)["bob"]["disabled"] is True
    assert b.get("/admin").status_code == 303 and login(TestClient(c.app, follow_redirects=False), "bob", "bobs-own-password").status_code == 401 and len(c.app.state.admin_fails[("user", "bob")]) == 1   # session ended
    c.app.state.admin_fails.clear()   # session ended; the login page again
    assert "Restore bob" in c.get("/admin/part/userrestore/bob").text and c.get("/admin/part/userrestore/ana").text == "" and c.get("/admin/part/userrestore/0").text == ""
    assert post("/admin/users/act", act="revoke:ana", confirm="CONFIRM").status_code == 400 and post("/admin/users/act", act="revoke:nobody", confirm="CONFIRM").status_code == 400
    assert post("/admin/users/act", act="restore:bob").status_code == 200 and "disabled" not in admin.load_admins(f)["bob"] and login(TestClient(c.app, follow_redirects=False), "bob", "bobs-own-password").status_code == 303
    # a second root can revoke the first, but the last root stays
    assert post("/admin/users/create", name="rita", temp="temporary-pass-1", role="root").status_code == 200
    r2 = TestClient(c.app, follow_redirects=False); login(r2, "rita", "temporary-pass-1"); k2 = csrf(r2, "/admin/profile")
    import re as _re
    for u in _re.findall(r'hx-get="([^"]+)" hx-trigger="load', r2.get("/admin/profile").text):   # temporary root password: nothing the profile page loads by itself may send the browser to the sign-in page
        assert "HX-Redirect" not in r2.get(u, headers={"hx-request": "true"}).headers, u
    assert r2.post("/admin/password", data={"csrf": k2, "current": "temporary-pass-1", "new": "ritas-own-password", "repeat": "ritas-own-password"}).status_code == 200
    k2 = csrf(r2); r = r2.post("/admin/users/act", data={"csrf": k2, "current": "ritas-own-password", "act": "revoke:ana", "confirm": "CONFIRM"}); assert r.status_code == 200 and admin.load_admins(f)["ana"]["disabled"]
    assert r2.post("/admin/users/act", data={"csrf": k2, "current": "ritas-own-password", "act": "revoke:rita", "confirm": "CONFIRM"}).status_code == 400   # yourself (and the last root)
    assert c.get("/admin").status_code == 303   # ana's session ended
    w = r2.get("/admin/part/userreset/bob"); assert w.status_code == 200 and "Reset password of bob" in w.text and 'name="act" value="reset:bob"' in w.text and r2.get("/admin/part/userreset/0").text == "" and r2.get("/admin/part/userreset/rita").text == ""   # the window; not for yourself
    assert b.get("/admin/part/userreset/bob").text == "" and 'hx-get="/admin/part/userreset/bob"' in r2.get("/admin/users").text
    # reset: a new temporary password, sessions end, the log has the actions
    r = r2.post("/admin/users/act", data={"csrf": k2, "current": "ritas-own-password", "act": "reset:bob", "temp": "another-temp-pass"}); assert r.status_code == 200 and admin.load_admins(f)["bob"]["must_change"] is True
    assert b.get("/admin").status_code == 303 and login(TestClient(c.app, follow_redirects=False), "bob", "another-temp-pass").headers["location"] == "/admin/profile"
    lg = r2.get("/admin/log?range=24h").text; assert "Admin account created" in lg and "Admin account revoked" in lg and "Admin password reset" in lg
    # a station is made with the role "station" of the create form
    from fada_common.auth import load_stations
    assert 'value="station"' in r2.get("/admin/users").text and r2.get("/admin/static/users.js").status_code == 200
    k2 = csrf(r2); st = lambda cl, tk, **k: cl.post("/admin/users/create", data={"csrf": tk, "current": "ritas-own-password", "role": "station", **k})
    assert st(r2, k2, name="bad/name").status_code == 400 and st(r2, k2, name="posto-t").status_code == 400   # a bad name; a name that exists
    r = st(r2, k2, name="posto-nova"); assert r.status_code == 200 and "Download its token file now." in r.text and 'id="tok-file"' in r.text and "fada-station-file" in r.text and "127.0.0.1" not in r.text.split('data-file="')[1].split('"')[0] and "posto-nova" not in admin.load_admins(f)   # no account is made
    assert 'id="tok"' not in r.text and "Copy token" not in r.text and load_stations(s.stations_file)["posto-nova"]["token_sha256"]   # the token is never shown
    assert "Station added" in r2.get("/admin/log?range=24h").text
    b3 = TestClient(c.app, follow_redirects=False); login(b3, "bob", "another-temp-pass"); kb3 = csrf(b3, "/admin/profile")
    assert b3.post("/admin/password", data={"csrf": kb3, "current": "another-temp-pass", "new": "bobs-third-password", "repeat": "bobs-third-password"}).status_code == 200
    assert b3.post("/admin/users/create", data={"csrf": csrf(b3, "/admin"), "current": "bobs-third-password", "name": "posto-x", "role": "station"}).status_code == 403 and "posto-x" not in load_stations(s.stations_file)   # a plain admin cannot
    # role of an account made with make_admin / set_admin
    assert admin.set_admin(f, "ana", None, None, role="root") is None and admin.load_admins(f)["ana"]["role"] == "root"
    try:
        admin.set_admin(f, "ana", None, None, role="god"); assert False
    except ValueError:
        pass
    # first start: no account yet -> "root" with a temporary password that must be changed
    import io
    import contextlib
    import tempfile
    from dataclasses import replace
    from fada_server.central import create_app
    from fada_common.settings import load_settings
    from try_errors import FakeDetector
    d2 = Path(tempfile.mkdtemp()); st = replace(load_settings(), data_dir=d2, stations_file=d2 / "stations.yaml", admin={"enabled": True, "idle_minutes": 10, "max_failures": 3, "lock_minutes": 5}, camera={"type": "none"}, hands={"enabled": False})
    buf = io.StringIO()
    with contextlib.redirect_stdout(buf):
        c2 = TestClient(create_app(st, FakeDetector()), follow_redirects=False)
    m = re.search(r"Temporary password \(shown only now\): (\S+)", buf.getvalue()); assert m, buf.getvalue()
    a = admin.load_admins(d2 / "admins.yaml"); assert list(a) == ["root"] and a["root"]["role"] == "root" and a["root"]["must_change"] is True and len(m.group(1)) >= 10
    r = login(c2, "root", m.group(1)); assert r.status_code == 303 and r.headers["location"] == "/admin/profile" and c2.get("/admin").status_code == 303
    buf2 = io.StringIO()
    with contextlib.redirect_stdout(buf2):
        create_app(st, FakeDetector())
    assert "FIRST START" not in buf2.getvalue() and list(admin.load_admins(d2 / "admins.yaml")) == ["root"]
    print("ok: users, roles and revoke")


if __name__ == "__main__":
    main()
