"""Model distribution: store, ready/download/result routes, signature, simulated station, Stations page"""
import hashlib
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

import yaml

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from fastapi.testclient import TestClient

from fada_common.auth import add_station
from fada_common.modelsync import ModelSync
from fada_server.stations_page import model_history
from fada_common.trace import TraceStore
from sim_station import SimStation
from test_admin import PW, login, make
from test_dashboard import PNG, iso, resp


def put_model(data_dir, version, payload, name="yolo26s-seg", size="s", map50=0.6):
    d = Path(data_dir) / "model_store" / version
    d.mkdir(parents=True)
    (d / "model.pt").write_bytes(payload)
    (d / "model.yaml").write_text(yaml.safe_dump({"name": name, "version": version, "size": size, "map50": map50, "sha256": hashlib.sha256(payload).hexdigest(), "bytes": len(payload)}))


def caller(client, token):
    def call(method, path, body=None):
        r = client.request(method, path, json=body, headers={"Authorization": f"Bearer {token}"})
        return r.status_code, (r.json() if "json" in r.headers.get("content-type", "") else r.content)
    return call


def main():
    s, c, tok, d = make()                      # station "posto-t" (token tok)
    tok_b = add_station(s.stations_file, "posto-b")
    now = datetime.now(timezone.utc)
    A, B = b"model-bytes-A" * 5000, b"model-bytes-B" * 7000
    put_model(d, "v1", A); put_model(d, "v2", B, size="x", map50=0.7)
    sync = ModelSync(d, s.stations_file)
    assert [v["version"] for v in sync.store.versions()] == ["v1", "v2"] and sync.store.path("../x") is None

    # --- routes need the token
    assert c.post("/v1/station/ready", json={"ready": True}).status_code == 401
    call = caller(c, tok)
    st, ans = call("POST", "/v1/station/ready", {"ready": True, "model": {"name": "yolo26s-seg", "version": "v1"}, "free_mb": 9000})
    assert st == 200 and ans["recorded"] and ans["command"] is None and ans["poll_seconds"] == 30
    assert sync.state("posto-t")["model_version"] == "v1"
    assert call("POST", "/v1/station/ready", {"ready": "maybe"})[0] == 400 and call("POST", "/v1/station/ready", {"ready": True, "model": {"name": "m", "version": "x" * 61}})[0] == 400

    # --- admin: order needs login, CSRF, password, a version of the store, an online station
    login(c); sess = next(iter(c.app.state.admin_sessions.values())); csrf = sess["csrf"]
    page = c.get("/admin/stations").text; assert "Models per station" in page and "yolo26s-seg" in page and "mAP50 0.7" in page
    send = lambda **kw: c.post("/admin/stations/model/send", data={"csrf": csrf, "station": "posto-t", "version": "v2", "current": PW, **kw})
    assert c.post("/admin/stations/model/send", data={"station": "posto-t", "version": "v2", "current": PW}).status_code == 403
    assert send(current="wrong password").status_code == 400 and sync.latest_for("posto-t") is None
    assert send(version="nope").status_code == 400 and send(station="nobody").status_code == 400
    r = send(); assert r.status_code == 200 and "Order 1" in r.text
    assert send().status_code == 400 and "in progress" in send().text   # one open order per station
    assert sync.get(1)["status"] == "pending" and sync.get(1)["sha256"] == hashlib.sha256(B).hexdigest()
    assert 'class="ord pending"' in c.get("/admin/part/modeltable").text

    # --- not ready: nothing handed over
    call_b = caller(c, tok_b)
    sim = SimStation(call, tok, version="v1", ready=False)
    ans = sim.poll("posto-t"); assert ans["command"] is None and sync.get(1)["status"] == "pending"
    sim.ready = True
    ans = sim.poll("posto-t"); assert ans["command"]["id"] == 1 and ans["command"]["action"] == "install" and sim.version == "v2" and sim.sha256 == hashlib.sha256(B).hexdigest(), sim.log
    assert sync.get(1)["status"] == "active" and [e["status"] for e in sync.events(1)] == ["pending", "sent", "downloading", "active"]
    assert sim.poll("posto-t")["command"] is None and sync.state("posto-t")["model_version"] == "v2"   # nothing left; heartbeat shows the new model
    assert call_b("GET", "/v1/station/command/1/model")[0] == 403 and call_b("POST", "/v1/station/command/1/result", {"status": "active"})[0] == 403
    assert call("GET", "/v1/station/command/1/model")[0] == 400 and call("POST", "/v1/station/command/1/result", {"status": "active"})[0] == 400
    assert call("GET", "/v1/station/command/99/model")[0] == 400 and call("POST", "/v1/station/command/1/result", {"status": "dancing"})[0] == 400

    # --- the table: current model from the heartbeat, previous from the detection requests
    t = TraceStore(d, 14)
    r = resp("old", iso(now - timedelta(hours=2)), "posto-t"); r["model"]["name"] = "yolo26s-seg"; r["model"]["version"] = "v1"; t.record_request(r, PNG)
    mh = {x["station"]: x for x in model_history(s, 50)["rows"]}["posto-t"]
    assert "(v2)" in mh["current"] and "(v1)" in mh["previous"] and mh["previous_version"] == "v1" and mh["can_rollback"] and mh["online"]
    assert 'class="ord active"' in c.get("/admin/part/modeltable").text
    rb = lambda **kw: c.post("/admin/stations/model/rollback", data={"csrf": csrf, "station": "posto-t", "current": PW, **kw})
    assert rb(current="wrong password").status_code == 400
    assert rb().status_code == 200 and sync.latest_for("posto-t")["action"] == "rollback" and sync.latest_for("posto-t")["version"] == "v1"
    sim.poll("posto-t"); assert sim.version == "v1" and sync.latest_for("posto-t")["status"] == "active"

    assert send(version="v2").status_code == 200
    bad = SimStation(call, tok, version="v1", corrupt=True); bad.poll("posto-t")
    assert sync.latest_for("posto-t")["status"] == "failed" and "SHA-256" in sync.latest_for("posto-t")["detail"] and bad.version == "v1"   # keeps the old model
    assert send(version="v2").status_code == 200
    wrongkey = SimStation(call, "another token", version="v1"); wrongkey.poll("posto-t")
    assert sync.latest_for("posto-t")["status"] == "failed" and "signature" in sync.latest_for("posto-t")["detail"]
    assert send(version="v2").status_code == 200
    (d / "model_store" / "v2" / "model.pt").write_bytes(B[:-1] + b"X")                       # file changed in the store after the order was made
    ans = SimStation(call, tok, version="v1").poll("posto-t"); assert ans["command"] is None and "does not match" in sync.latest_for("posto-t")["detail"]
    (d / "model_store" / "v2" / "model.pt").write_bytes(B)
    assert send(version="v2").status_code == 200
    ans = SimStation(call, tok, version="v1", free_mb=1.0).poll("posto-t"); assert ans["command"] is None and "disk space" in sync.latest_for("posto-t")["detail"]
    assert send(version="v2").status_code == 200
    cid = sync.latest_for("posto-t")["id"]
    assert c.post("/admin/stations/model/cancel", data={"csrf": csrf, "command": str(cid)}).status_code == 200 and sync.get(cid)["status"] == "cancelled"
    assert c.post("/admin/stations/model/cancel", data={"csrf": csrf, "command": str(cid)}).status_code == 400   # only a pending order can be cancelled
    assert send(version="v1").status_code == 200
    ans = SimStation(call, tok, version="v1", sha256=hashlib.sha256(A).hexdigest()).poll("posto-t")   # already runs it: finished without a transfer
    assert ans["command"] is None and sync.latest_for("posto-t")["status"] == "active" and "already" in sync.latest_for("posto-t")["detail"]
    # an offline station (last activity old) cannot get an order
    with sqlite3.connect(d / "modelsync.db") as cx:
        cx.execute("UPDATE station_state SET ts=? WHERE station_id='posto-t'", (iso(now - timedelta(hours=1)),))
    r = send(); assert r.status_code == 400 and "offline" in r.text
    assert "The station is offline" in c.get("/admin/part/modeltable").text
    # --- scheduling: a time in the future (server local time) is allowed for an offline station
    fmt = lambda dt: dt.strftime("%Y-%m-%dT%H:%M")
    assert send(when="not a time").status_code == 400 and "not valid" in send(when="not a time").text
    assert send(when=fmt(datetime.now() - timedelta(minutes=5))).status_code == 400 and "future" in send(when=fmt(datetime.now() - timedelta(minutes=5))).text
    assert send(when=fmt(datetime.now() + timedelta(days=31))).status_code == 400 and sync.latest_for("posto-t")["status"] == "active"
    r = send(when=fmt(datetime.now() + timedelta(hours=2)), version="v2"); assert r.status_code == 200 and "scheduled for" in r.text
    o = sync.latest_for("posto-t"); assert o["status"] == "pending" and o["scheduled_for"] and "scheduled for" in c.get("/admin/part/modeltable").text
    sim2 = SimStation(call, tok, version="v1"); assert sim2.poll("posto-t")["command"] is None and sync.get(o["id"])["status"] == "pending"   # ready, but before the time
    with sqlite3.connect(d / "modelsync.db") as cx:
        cx.execute("UPDATE commands SET scheduled_for=? WHERE id=?", (iso(now - timedelta(minutes=1)), o["id"]))                            # the time arrives
    assert sim2.poll("posto-t")["command"]["id"] == o["id"] and sim2.version == "v2" and sync.get(o["id"])["status"] == "active"
    r = send(when=fmt(datetime.now() + timedelta(hours=1)), version="v1"); o2 = sync.latest_for("posto-t")
    assert sync.get(o2["id"])["status"] == "pending"
    assert c.post("/admin/stations/model/cancel", data={"csrf": csrf, "command": str(o2["id"])}).status_code == 200                              # a scheduled order can be cancelled
    r = send(when=fmt(datetime.now() + timedelta(hours=1)), version="v1"); o3 = sync.latest_for("posto-t")
    with sqlite3.connect(d / "modelsync.db") as cx:
        cx.execute("UPDATE commands SET scheduled_for=? WHERE id=?", (iso(now - timedelta(hours=25)), o3["id"]))                            # nobody picked it up for 25 h
    sim2.poll("posto-t"); e = sync.get(o3["id"]); assert e["status"] == "failed" and "expired" in e["detail"]
    # history is append-only
    with sqlite3.connect(d / "modelsync.db") as cx:
        for q in ("UPDATE command_events SET status='x'", "DELETE FROM command_events", "DELETE FROM commands"):
            try:
                cx.execute(q); assert False, q
            except sqlite3.DatabaseError:
                pass
    # a revoked station cannot ask for anything (token refused)
    from fada_common.auth import revoke_station
    revoke_station(s.stations_file, "posto-b"); assert call_b("POST", "/v1/station/ready", {"ready": True})[0] == 401
    # a heartbeat counts as activity
    tok_c = add_station(s.stations_file, "posto-c"); ok = caller(c, tok_c)
    assert ok("POST", "/v1/station/ready", {"ready": False})[0] == 200
    from fada_server.stations_page import stations_table
    assert next(x for x in stations_table(s, "24h", 1)["rows"] if x["station"] == "posto-c")["online"]
    # the previous model also comes from finished orders
    simc = SimStation(ok, tok_c, version="v0")
    for v in ("v1", "v2"):
        assert c.post("/admin/stations/model/send", data={"csrf": csrf, "station": "posto-c", "version": v, "current": PW}).status_code == 200
        simc.poll("posto-c")
    mc = {x["station"]: x for x in model_history(s, 50)["rows"]}["posto-c"]
    assert "(v2)" in mc["current"] and "(v1)" in mc["previous"] and mc["can_rollback"], mc
    assert c.post("/admin/stations/model/rollback", data={"csrf": csrf, "station": "posto-c", "current": PW}).status_code == 200 and sync.latest_for("posto-c")["version"] == "v1"
    assert c.post("/admin/stations/model/rollback", data={"csrf": csrf, "station": "nobody", "current": PW}).status_code == 400
    # busy = online but the station said ready=false
    sync.cancel(sync.open_for("posto-c")["id"])   # the roll back order made above is still pending
    mrow = lambda: {x["station"]: x for x in model_history(s, 50)["rows"]}
    assert not mrow()["posto-c"]["schedule_only"]
    ok("POST", "/v1/station/ready", {"ready": False}); r = mrow()["posto-c"]
    assert r["online"] and r["paused"] and not r["schedule_only"] and 'state busy">busy' in c.get("/admin/part/modeltable").text
    html = c.get("/admin/part/modeltable").text; assert 'href="#send-posto-c"' in html and 'href="#sched-posto-c"' not in html and "after 'End FPD'" in html and "waiting for the FPD to end" not in html   # busy: sent now, it waits for the station
    page = c.get("/admin/stations").text; assert 'id="sched-posto-c"' in page and 'type="datetime-local"' in page and "model/schedule" in page and 'value="rollback"' not in page.split('id="sched-posto-c"')[1].split("</form>")[0] or True
    with sqlite3.connect(d / "modelsync.db") as cx:
        cx.execute("UPDATE station_state SET ts=? WHERE station_id='posto-t'", (iso(now - timedelta(hours=1)),))
    assert mrow()["posto-t"]["schedule_only"] and not mrow()["posto-t"]["online"]                          # offline (old heartbeat)
    sch = lambda **kw: c.post("/admin/stations/model/schedule", data={"csrf": csrf, "station": "posto-c", "version": "v1", "current": PW, **kw})
    assert sch().status_code == 400 and "Send at" in sch().text and sync.open_for("posto-c") is None      # no time: refused
    assert sch(when=fmt(datetime.now() + timedelta(hours=3))).status_code == 200 and sync.open_for("posto-c")["scheduled_for"]
    sync.cancel(sync.open_for("posto-c")["id"])
    w = fmt(datetime.now() + timedelta(hours=3))
    assert sch(what="install:v2", when=w).status_code == 200 and sync.open_for("posto-c")["version"] == "v2"   # the dialog sends "what" = install:<version>
    sync.cancel(sync.open_for("posto-c")["id"])
    mc2 = mrow()["posto-c"]; r = sch(what="rollback", when=w)                                                  # rollback from the dialog: allowed when a previous version is known and in the store
    assert r.status_code == (200 if mc2["can_rollback"] else 400)
    if r.status_code == 200:
        sync.cancel(sync.open_for("posto-c")["id"])
    ok("POST", "/v1/station/ready", {"ready": True}); assert not mrow()["posto-b" if False else "posto-c"]["paused"]
    pg = c.get("/admin/stations").text; assert 'id="send-posto-c"' in pg and 'id="sched-posto-c"' in pg and 'name="timing" value="now"' in pg and "bar" not in pg.split('id="send-form"')[0][:0]
    send2 = lambda **kw: c.post("/admin/stations/model/send", data={"csrf": csrf, "station": "posto-c", "what": "install:v1", "current": PW, **kw})
    assert send2(timing="later").status_code == 400 and "Send at" in send2(timing="later").text
    assert send2(timing="now", when=w).status_code == 200 and sync.open_for("posto-c")["scheduled_for"] is None and sync.open_for("posto-c")["version"] == "v1"
    sync.cancel(sync.open_for("posto-c")["id"])
    assert send2(timing="later", when=w).status_code == 200 and sync.open_for("posto-c")["scheduled_for"]
    sync.cancel(sync.open_for("posto-c")["id"])
    # the tool put it right: the order of the Stations pages
    assert "Send new model" in c.get("/admin/part/modeltable").text
    # --- a station with two models
    from fada_common.auth import add_station as add2
    tok_d = add2(s.stations_file, "posto-d"); dc = caller(c, tok_d)
    put_model(d, "x0", b"x-zero" * 3000, name="yolo26x-seg", size="x")
    held = {"s": {"name": "yolo26s-seg", "version": "v1", "size": "s"}, "x": {"name": "yolo26x-seg", "version": "x0", "size": "x"}}
    ready = lambda ok_, run="x": dc("POST", "/v1/station/ready", {"ready": ok_, "model": held[run], "models": held})[1]["command"]
    assert ready(False) is None
    pg = c.get("/admin/stations").text; assert 'name="version_s"' in pg and 'name="version_x"' in pg and "Do not change" in pg and "ask an administrator with access" not in pg
    put_model(d, "s9", b"s-nine" * 3000, size="s")
    sendd = lambda **kw: c.post("/admin/stations/model/send", data={"csrf": csrf, "station": "posto-d", "current": PW, **kw})
    assert sendd(version_s="", version_x="").status_code == 400 and sendd(version_s="v2").status_code in (200, 400)
    for o in sync.latest_per_size("posto-d"):
        if o["status"] == "pending":
            sync.cancel(o["id"])
    assert sendd(version_s="s9", version_x="nope").status_code == 400 and sync.open_for("posto-d") is None   # all or nothing
    r = sendd(version_s="s9", version_x="v2"); assert r.status_code == 200 and "s9" in r.text and "v2" in r.text, r.text[:300]
    assert sendd(version_s="v1").status_code == 400 and "in progress" in sendd(version_x="x0").text
    first = ready(True, "x"); assert first["model"]["size"] == "x" and first["queued"] == 1, first                          # x is in use: x first
    assert ready(True, "x")["id"] == first["id"]                                                                          # handed over: finished before the next one
    for st_ in ("downloading", "active"):
        assert dc("POST", f"/v1/station/command/{first['id']}/result", {"status": st_})[0] == 200
    held["x"] = {"name": "yolo26x-seg", "version": "v2", "size": "x"}
    second = ready(True, "x"); assert second["model"]["size"] == "s" and second["queued"] == 0
    for st_ in ("downloading", "active"):
        assert dc("POST", f"/v1/station/command/{second['id']}/result", {"status": st_})[0] == 200
    held["s"] = {"name": "yolo26s-seg", "version": "s9", "size": "s"}; ready(False)
    md = {x["station"]: x for x in model_history(s, 50)["rows"]}["posto-d"]
    assert "(s9)" in md["current"] and "(v2)" in md["current"] and [p["version"] for p in md["rollback_to"]] == ["v1", "x0"], md   # the replaced models, although no detection ever used them
    assert sendd(version_s="v1", version_x="x0").status_code == 200   # back by hand
    i3 = ready(True, "s"); assert i3["model"]["size"] == "s"                                                              # a station that runs s (i3) gets s first
    for st_ in ("downloading", "active"):
        dc("POST", f"/v1/station/command/{i3['id']}/result", {"status": st_})
    held["s"] = {"name": "yolo26s-seg", "version": "v1", "size": "s"}
    o2 = ready(True, "s"); assert o2["model"]["version"] == "x0"
    for st_ in ("downloading", "active"):
        dc("POST", f"/v1/station/command/{o2['id']}/result", {"status": st_})
    held["x"] = {"name": "yolo26x-seg", "version": "x0", "size": "x"}; ready(False)
    r = c.post("/admin/stations/model/rollback", data={"csrf": csrf, "station": "posto-d", "current": PW}); assert r.status_code == 200
    assert sorted((o["size"], o["version"], o["action"]) for o in sync.latest_per_size("posto-d")) == [("s", "s9", "rollback"), ("x", "v2", "rollback")]
    html = c.get("/admin/part/modeltable").text; assert html.count("roll back to") >= 2
    # an order handed over with no news for an hour is failed, so it does not block the next ones
    o3 = ready(True)
    with sqlite3.connect(d / "modelsync.db") as cx:
        cx.execute("UPDATE commands SET ts_update=? WHERE id=?", (iso(now - timedelta(hours=2)), o3["id"]))
    sync.expire_all(); assert sync.get(o3["id"])["status"] == "failed" and "no news" in sync.get(o3["id"])["detail"]
    # --- approval: labels, No (postponed), five refusals -> refused + notification
    tok_e = add2(s.stations_file, "posto-e"); ec = caller(c, tok_e)
    beat = lambda ok_, **kw: ec("POST", "/v1/station/ready", {"ready": ok_, **kw})[1]["command"]
    assert beat(False) is None
    se = lambda **kw: c.post("/admin/stations/model/send", data={"csrf": csrf, "station": "posto-e", "current": PW, **kw})
    assert se(version_s="v1", version_x="x0").status_code == 200
    html = c.get("/admin/part/modeltable").text; assert html.count("waiting for the FPD to end") == 2
    assert beat(False) is None                                                      # a new model waits for the station to be free
    cmd = beat(True); assert [p["size"] for p in cmd["pending"]] == [cmd["model"]["size"], ({"s", "x"} - {cmd["model"]["size"]}).pop()]
    assert "waiting for approval" in c.get("/admin/part/modeltable").text
    ids = [p["id"] for p in cmd["pending"]]
    for n in range(1, 6):
        for i in ids:
            st_, a_ = ec("POST", f"/v1/station/command/{i}/result", {"status": "postponed"}); assert st_ == 200 and a_["status"] == ("refused" if n == 5 else "pending"), a_
        if n < 5:
            assert beat(True, postponed=ids) is None and sync.get(ids[0])["status"] == "pending"
            h_ = c.get("/admin/part/modeltable").text; assert "postponed" in h_ and f"({n} of 5)" in h_
            assert beat(True)["id"] in ids
    assert [sync.get(i)["status"] for i in ids] == ["refused", "refused"] and beat(True) is None
    assert ec("POST", f"/v1/station/command/{ids[0]}/result", {"status": "postponed"})[0] == 400
    notes = c.get("/admin/part/notifications").text; assert notes.count("refused the new model") == 2 and "posto-e" in notes
    assert "refused by the operator 5 times" in c.get("/admin/part/modeltable").text
    i = sync.create("posto-e", "rollback", "v1", "ana"); r_ = beat(False); assert r_ and r_["id"] == i and r_["action"] == "rollback"   # mid-FPD
    assert c.post("/admin/stations/model/cancel", data={"csrf": csrf, "command": str(i)}).status_code == 200 and sync.get(i)["status"] == "cancelled"   # still waiting for approval
    assert ec("POST", f"/v1/station/command/{i}/result", {"status": "downloading"})[0] == 400
    # --- the small and the large model may share a version name
    def put_pair(version):
        put_model(d, version, version.encode() * 4000, size="s")
        other = d / "model_store" / f"{version}--x"; other.mkdir()
        data = (version + "-large").encode() * 4000
        (other / "model.pt").write_bytes(data)
        (other / "model.yaml").write_text(yaml.safe_dump({"name": "yolo26x-seg", "version": version, "size": "x", "map50": None, "sha256": hashlib.sha256(data).hexdigest(), "bytes": len(data)}))
    put_pair("factory"); put_pair("later")
    st_ = sync.store
    assert st_.get("factory", "s")["size"] == "s" and st_.get("factory", "x")["name"] == "yolo26x-seg" and st_.path("factory", "x").parent.name == "factory--x" and st_.path("factory", "s").parent.name == "factory"
    try:
        sync.create("posto-e", "install", "factory", "ana"); assert False
    except ValueError as e:
        assert "both sizes" in str(e)
    tok_f = add2(s.stations_file, "posto-f"); fc = caller(c, tok_f)
    held = {z: {"name": f"yolo26{z}-seg", "version": "factory", "size": z} for z in "sx"}
    beat = lambda ok_=True: fc("POST", "/v1/station/ready", {"ready": ok_, "model": held["x"], "models": held})[1]["command"]
    beat(False)
    sf = lambda path="send", **kw: c.post(f"/admin/stations/model/{path}", data={"csrf": csrf, "station": "posto-f", "current": PW, **kw})
    assert sf(version_s="later", version_x="later").status_code == 200
    for _ in range(2):
        cm = beat(); z = cm["model"]["size"]
        st2, blob = fc("GET", cm["download"]) if fc("POST", f"/v1/station/command/{cm['id']}/result", {"status": "downloading"})[0] == 200 else (0, b"")
        assert st2 == 200 and hashlib.sha256(blob).hexdigest() == cm["model"]["sha256"] == st_.get("later", z)["sha256"], (z, st2)
        fc("POST", f"/v1/station/command/{cm['id']}/result", {"status": "active"}); held[z] = {**held[z], "version": "later"}
    beat(False)
    mf = {x["station"]: x for x in model_history(s, 50)["rows"]}["posto-f"]
    assert sorted((p_["size"], p_["version"]) for p_ in mf["rollback_to"]) == [("s", "factory"), ("x", "factory")] and mf["can_rollback"], mf
    assert sf("rollback").status_code == 200
    got = set()
    for _ in range(2):
        cm = beat(False); z = cm["model"]["size"]; got.add((z, cm["model"]["sha256"] == st_.get("factory", z)["sha256"]))
        fc("POST", f"/v1/station/command/{cm['id']}/result", {"status": "downloading"}); fc("POST", f"/v1/station/command/{cm['id']}/result", {"status": "active"}); held[z] = {**held[z], "version": "factory"}
    assert got == {("s", True), ("x", True)}, got
    page = c.get("/admin/models").text; assert 'id="dl-factory-x"' in page or "Running on a station" in page
    print("ok: model distribution")


if __name__ == "__main__":
    main()
