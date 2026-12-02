"""Notifications: a station without a token says it needs one (a limited route that only makes a notice, with no name: the root names the station)"""
import re
import sqlite3
import sys
import tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_server import admin
from fada_server import notifications as nt
from test_admin import PW, login, make


def main():
    # unit: limits, the PC name, append-only
    assert nt.clean_pc("fedora\x00\n") == "fedora" and nt.clean_pc(None) == "" and nt.clean_pc(5) == "" and len(nt.clean_pc("x" * 200)) == 64
    n = nt.Notifications(Path(tempfile.mkdtemp()) / "n.db")
    t0 = 1_000_000.0
    assert n.add_token_request("fedora", "10.0.0.1", t0) == "requested" and n.add_token_request("fedora", "10.0.0.1", t0 + 5) == "already_requested"
    assert n.add_token_request("other", "10.0.0.2", t0 + 6) == "requested"                         # another PC (address) is another request
    assert n.add_token_request("fedora", "10.0.0.1", t0 + nt.SAME_PC_S + 1) == "requested"         # after a minute it counts again
    n.mark_done(1, "posto-01", "ana")
    assert n.add_token_request("fedora", "10.0.0.1", t0 + 20) in ("requested", "already_requested")
    for i in range(6):
        n.add_token_request("x", f"10.0.1.{i}", t0 + 2000)
    assert n.add_token_request("x", "10.0.9.9", t0 + 2001) == "try_later"                          # too many in one minute
    n2 = nt.Notifications(Path(tempfile.mkdtemp()) / "n.db")
    for i in range(nt.MAX_OPEN):
        assert n2.add_token_request("", f"10.1.0.{i}", t0 + i * 120) == "requested"
    assert n2.add_token_request("", "10.2.0.1", t0 + 99999) == "try_later"                         # 20 open notices
    n2.mark_done(1, "posto-01", "ana"); assert n2.add_token_request("", "10.2.0.1", t0 + 99999) == "requested"   # an answered one does not count
    for sql in ("DELETE FROM notifications", "UPDATE notifications SET pc='x'", "DELETE FROM notification_done"):
        try:
            with sqlite3.connect(n.path) as c: c.execute(sql)
            assert False, sql
        except sqlite3.DatabaseError: pass   # append-only

    assert nt.suggest_name("Fedora") == "fedora" and nt.suggest_name("My PC.local!") == "my-pc-local" and nt.suggest_name("x") == "" and nt.suggest_name("") == "" and len(nt.suggest_name("a" * 80)) == 32 and nt.suggest_name("-_-") == ""
    # the pages
    s, c, tok, d = make(); f = d / "admins.yaml"
    anon = TestClient(c.app, follow_redirects=False)
    r = anon.post("/v1/station/token-request", json={"pc": "fedora"}); assert r.status_code == 200 and r.json() == {"status": "requested"}   # no token needed, no name asked
    assert anon.post("/v1/station/token-request", json={"pc": "fedora"}).json() == {"status": "already_requested"}   # the same address
    assert login(c).status_code == 303
    ck = lambda cl, p="/admin": re.search(r'name="csrf" value="([^"]+)"', cl.get(p).text).group(1)
    assert 'hx-get="/admin/part/notifbadge"' in c.get("/admin").text and 'id="notifbox"' in c.get("/admin").text and "notif.js" in c.get("/admin").text
    b = c.get("/admin/part/notifbadge"); assert b.status_code == 200 and '<span class="count" aria-hidden="true">1</span>' in b.text
    w = c.get("/admin/part/notifications"); assert "A station" in w.text and "PC fedora" in w.text and 'href="/admin/users?request=1"' in w.text and "unread" in w.text   # root: Generate
    assert c.get("/admin/part/notifications?close=1").text == "" and anon.get("/admin/part/notifbadge").status_code == 401 and anon.get("/admin/part/notifications").status_code == 401
    # a plain admin sees it, but is told to ask a root
    admin.set_admin(f, "bob", "bobs-own-password"); b2 = TestClient(c.app, follow_redirects=False); login(b2, "bob", "bobs-own-password")
    assert '<span class="count" aria-hidden="true">1</span>' in b2.get("/admin/part/notifbadge").text
    wb = b2.get("/admin/part/notifications").text; assert "Ask a root to generate it." in wb and "/admin/users?request" not in wb
    # read marks are per admin
    r = c.post("/admin/notifications/read", data={"csrf": ck(c)}); assert r.status_code == 200 and r.headers["hx-trigger"] == "notif-changed" and 'class="unread"' not in r.text
    assert 'class="count"' not in c.get("/admin/part/notifbadge").text and '<span class="count" aria-hidden="true">1</span>' in b2.get("/admin/part/notifbadge").text   # bob still has it unread
    assert c.post("/admin/notifications/read", data={"csrf": "bad"}).status_code == 403
    # junk in the PC name is shown as plain text
    anon2 = TestClient(c.app, follow_redirects=False)
    assert anon2.post("/v1/station/token-request", content=b"not json").status_code == 200
    # Generate: the create form says which request it answers and asks for the name
    u = c.get("/admin/users?request=1").text; assert "Request from PC <b>fedora</b>" in u and 'name="nid" value="1"' in u and re.search(r'<option value="station" selected>', u) and 'id="n-name" name="name" maxlength="32" value="fedora" required>' in u   # the name comes from the PC name
    assert 'name="nid"' not in c.get("/admin/users?request=999").text and 'name="nid"' not in c.get("/admin/users?request=abc").text and 'name="nid"' not in c.get("/admin/users").text
    r = c.post("/admin/users/create", data={"csrf": ck(c, "/admin/users"), "current": PW, "name": "posto-04", "role": "station", "nid": "1"}); assert r.status_code == 200 and "Download its token file now" in r.text
    assert "done: posto-04" in c.get("/admin/part/notifications").text and 'name="nid"' not in c.get("/admin/users?request=1").text   # answered: not offered again
    # the link station -> central server
    import socket
    import threading
    import time
    from dataclasses import replace
    import uvicorn
    from fada_server.central import create_app
    from try_errors import FakeDetector
    sock = socket.socket(); sock.bind(("127.0.0.1", 0)); port = sock.getsockname()[1]; sock.close()
    srv = uvicorn.Server(uvicorn.Config(c.app, host="127.0.0.1", port=port, log_level="error"))
    th = threading.Thread(target=srv.run, daemon=True); th.start()
    for _ in range(100):
        if srv.started: break
        time.sleep(0.1)
    d2 = Path(tempfile.mkdtemp())
    st = replace(s, data_dir=d2, stations_file=d2 / "stations.yaml", admin={"enabled": False}, central={"url": f"http://127.0.0.1:{port}"})
    from fada_common import central_link
    central_link.COOLDOWN_S = 0.5
    sta = TestClient(create_app(st, FakeDetector()), follow_redirects=False)                       # a STATION: no admin site, its window talks to this API
    before = len(c.app.state.notifications.items("ana"))
    r = sta.post("/v1/station/token-request", json={"pc": "posto-pc"}); assert r.status_code == 200 and r.json() == {"status": "requested"}, r.text
    it = c.app.state.notifications.items("ana"); assert len(it) == before + 1 and it[0]["pc"] == "posto-pc" and it[0]["ip"] == "127.0.0.1"   # it reached the central server
    assert sta.post("/v1/station/token-request", json={"pc": "posto-pc"}).json() == {"status": "already_requested"}   # the station's own cool-down
    time.sleep(0.7); assert sta.post("/v1/station/token-request", json={"pc": "posto-pc"}).json() == {"status": "already_requested"}   # the central server: the same address a moment ago
    assert len(c.app.state.notifications.items("ana")) == before + 1
    assert "posto-pc" in c.get("/admin/part/notifications").text                                    # and the administrator sees it in the bell
    # a token made by the central server, pasted into the station
    hs = {"Authorization": "Bearer " + tok}
    assert sta.get("/v1/health", headers=hs).status_code == 401                                         # the station's own file does not know it yet
    r = sta.post("/v1/station/enroll", json={"token": tok}); assert r.status_code == 200 and r.json() == {"station_id": "posto-t"}, r.text
    assert sta.get("/v1/health", headers=hs).status_code == 200 and "posto-t" in (d2 / "stations.yaml").read_text() and tok not in (d2 / "stations.yaml").read_text()   # accepted now; only the hash is stored
    r = sta.post("/v1/station/enroll", json={"token": "x" * 43}); assert r.status_code == 401 and r.json()["error"] == "UNAUTHORIZED"   # the central server does not know it
    assert sta.post("/v1/station/enroll", json={"token": 5}).status_code == 400 and sta.post("/v1/station/enroll", content=b"junk").status_code == 400
    for k in range(3):
        assert sta.post("/v1/station/enroll", json={"token": f"w{k}" * 20}).status_code == 401                # tries 3, 4 and 5 of the minute (wrong tokens)
    r = sta.post("/v1/station/enroll", json={"token": "y" * 43}); assert r.status_code == 400 and "too many tries" in r.text   # the 6th: wait a minute
    srv.should_exit = True; th.join(timeout=10)
    st2 = replace(st, central={"url": f"http://127.0.0.1:{port}"})                                  # the central server is down now
    sta2 = TestClient(create_app(st2, FakeDetector()), follow_redirects=False)
    assert sta2.post("/v1/station/token-request", json={"pc": "x"}).json() == {"status": "not_delivered"}
    r = sta2.post("/v1/station/enroll", json={"token": "z" * 43}); assert r.status_code == 504 and r.json()["error"] == "TIMEOUT"   # the central server is down
    d3 = Path(tempfile.mkdtemp())                                                                    # no central server configured and none chosen yet
    sta3 = TestClient(create_app(replace(st, central={}, data_dir=d3, stations_file=d3 / "stations.yaml"), FakeDetector()), follow_redirects=False)
    assert sta3.post("/v1/station/token-request", json={"pc": "x"}).json() == {"status": "not_delivered"}
    assert sta3.post("/v1/station/enroll", json={"token": "z" * 43}).status_code == 400              # no server to ask
    print("ok: notifications and token requests")


if __name__ == "__main__":
    main()
