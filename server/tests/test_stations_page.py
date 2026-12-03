"""Run from the repository root: python server/tests/test_stations_page.py   (Stations page: table data, paging, revoke; fake detector, temporary data)"""
import sys
import sqlite3
from datetime import datetime, timedelta, timezone
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fastapi.testclient import TestClient

from fada_server import admin
from fada_common.auth import add_station, load_stations, revoke_station
from fada_server import stations_page
from fada_server.stations_page import model_history, stations_table
from fada_common.trace import TraceStore
from test_admin import PW, login, make
from test_dashboard import PNG, iso, resp


def main():
    stations_page.PAGE_SIZE = 10   # paging logic is tested with a small page (the real one is 50)
    now = datetime.now(timezone.utc)
    s, c, tok, d = make()
    t = TraceStore(d, 14)
    for i in range(13):   # 13 stations: two pages of 10 + 3
        add_station(s.stations_file, f"p{i:02d}")
    for i in range(3):
        r = resp(f"a{i}", iso(now - timedelta(minutes=2 + i)), "p00")
        r["hazard"] = {"present": i < 3, "classes": ["backlight_strip"], "count": 1, "message": "lamp"}
        t.record_request(r, PNG)
    for rid, dec in [("a0", "confirmed"), ("a1", "confirmed_not_accessible"), ("a2", "false_alarm")]:
        t.record_decision(rid, "p00", dec)
    t.record_report("a0", "p00", "wrong_class"); t.record_display("p00"); t.record_display("p00")
    t.record_request(resp("old", iso(now - timedelta(hours=30)), "p01"), PNG)
    r2 = resp("v2req", iso(now - timedelta(minutes=1)), "p00"); r2["model"]["version"] = "v2"; t.record_request(r2, PNG)   # newest request used another model version
    mh = {r["station"]: r for r in model_history(s, 50)["rows"]}
    assert "v2" in mh["p00"]["current"] and "v1" in mh["p00"]["previous"], mh["p00"]   # current = last used, previous = what a roll-back would go to
    assert mh["p01"]["current"] and mh["p01"]["previous"] is None and mh["p02"]["current"] is None   # one model only / never used
    assert len(model_history(s)["rows"]) == len(mh) and model_history(s)["more"] == 0 and len(model_history(s, 10)["rows"]) == 10 and model_history(s, 10)["more"] == len(mh) - 10
    tb = stations_table(s, "24h", 1, now)
    r0 = next(r for r in tb["rows"] if r["station"] == "p00")
    assert (r0["online"], r0["requests"], r0["alerts"], r0["confirmed"], r0["not_accessible"], r0["false_alarm"], r0["reports"], r0["displays"]) == (True, 4, 3, 1, 1, 1, 1, 2), r0
    assert r0["model"] and tb["rows"][0]["station"] == "p00"   # online first; model from the last request
    r1 = next(r for r in stations_table(s, "7d", 1, now)["rows"] if r["station"] == "p01")
    assert r1["requests"] == 1 and not r1["online"]
    assert next(r for r in tb["rows"] if r["station"] == "p01")["requests"] == 0   # 30 h ago is outside 24 h
    assert tb["total"] >= 13 and tb["pages"] == 2 and len(tb["rows"]) == 10 and len(stations_table(s, "24h", 2, now)["rows"]) == tb["total"] - 10
    assert stations_table(s, "24h", 99, now)["page"] == 2 and stations_table(s, "bad", 0, now)["rng"] == "24h"   # page and range are clamped

    r = c.get("/admin/stations"); assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    p = c.get("/admin/part/stationtable"); assert p.status_code == 401 and p.headers["HX-Redirect"] == "/admin/login"
    login(c)
    sess = next(iter(c.app.state.admin_sessions.values())); sess["last"] -= 100; before = sess["last"]
    r = c.get("/admin/stations"); assert r.status_code == 200 and "Hazard alerts" in r.text and "Models per station" in r.text and "Lamp (hazard)" not in r.text and ">p00<" in r.text and "Page 1 of 2" in r.text
    sess["last"] = before
    r = c.get("/admin/part/stationtable?page=2&range=7d"); assert r.status_code == 200 and "Page 2 of 2" in r.text and sess["last"] == before   # part does not renew the session
    r = c.get("/admin/part/stationtable?page=abc"); assert r.status_code == 200 and "Page 1 of 2" in r.text
    assert 'href="/admin/stations"' in c.get("/admin").text

    # revoke: CSRF, password, only a listed active station
    csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    assert c.post("/admin/stations/revoke", data={"station": "posto-t", "current": PW}).status_code == 403
    r = c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "posto-t", "current": "wrong password"}); assert r.status_code == 400 and "wrong" in r.text
    assert c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "nobody", "current": PW}).status_code == 400
    assert c.get("/v1/health", headers={"Authorization": f"Bearer {tok}"}).status_code == 200
    r = c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "posto-t", "current": PW}); assert r.status_code == 200 and "revoked" in r.text
    assert load_stations(s.stations_file)["posto-t"]["revoked"] is True
    assert c.get("/v1/health", headers={"Authorization": f"Bearer {tok}"}).status_code == 401   # the token no longer works
    assert next(r for r in stations_table(s, "24h", 1, now)["rows"] + stations_table(s, "24h", 2, now)["rows"] if r["station"] == "posto-t")["revoked"]
    assert c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "posto-t", "current": PW}).status_code == 400   # already revoked: not in the list
    tok2 = add_station(s.stations_file, "posto-t")   # a new token for the same name lifts the revocation (command line)
    assert c.get("/v1/health", headers={"Authorization": f"Bearer {tok2}"}).status_code == 200
    ev = {r[0] for r in sqlite3.connect(d / "admin.db").execute("select event from admin_events")}
    assert "station_revoked:posto-t" in ev and "login_failed:revoke_station" in ev, ev
    # revoke is rate limited like the login (max_failures 3)
    for _ in range(3):
        c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "p00", "current": "wrong password"})
    assert c.post("/admin/stations/revoke", data={"csrf": csrf, "station": "p00", "current": PW}).status_code == 429
    assert not load_stations(s.stations_file)["p00"].get("revoked")
    # the send and schedule windows tell where to find more models
    login(c); pg = c.get("/admin/stations").text; assert pg.count("Can't find the model you want? Go to") >= 2 and 'href="/admin/models">Models</a>' in pg   # in the send and schedule windows
print("ok: stations page")


if __name__ == "__main__":
    main()
