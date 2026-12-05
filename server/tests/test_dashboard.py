"""Fake detector, temporary data"""
import re
import sqlite3
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
from fastapi.testclient import TestClient

from fada_server import admin
from fada_server import dashboard
from fada_common.auth import add_station
from fada_server.central import create_app
from fada_common.settings import load_settings
from fada_common.trace import TraceStore
from try_errors import FakeDetector

PW = "correct horse battery"
PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20
iso = lambda dt: dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def resp(rid, ts, station):
    return {"request_id": rid, "timestamp": ts, "station_id": station, "mode": "upload_2d", "model": {"name": "m", "version": "v1", "size": "s"}, "timing_ms": {"inference": 1.0, "total": 2.0},
            "hazard": {"present": False, "classes": [], "count": 0, "message": ""}, "warnings": [], "objects": []}


def make():
    d = Path(tempfile.mkdtemp())
    s = load_settings()
    s = replace(s, data_dir=d, stations_file=d / "stations.yaml", admin={"enabled": True, "idle_minutes": 10, "max_failures": 3, "lock_minutes": 5, "require_2fa": False},
                camera={"type": "none"}, hands={"enabled": False})
    add_station(s.stations_file, "posto-01"); add_station(s.stations_file, "posto-02")
    admin.set_admin(d / "admins.yaml", "ana", PW)
    return s, d


def put_event(d, ts, station, display=None):
    with sqlite3.connect(d / "trace.db") as c:
        c.execute("INSERT INTO display_events(ts, station_id, display_id) VALUES(?,?,?)", (ts, station, display))


def main():
    now = datetime.now(timezone.utc)
    s, d = make()
    t = TraceStore(d, 14)
    app = create_app(s, FakeDetector())   # also creates the tables
    hour0 = now.astimezone().replace(minute=30, second=0, microsecond=0)   # 30 min past the current local hour
    for ts, st in [(hour0, "posto-01"), (hour0, "posto-01"), (hour0 - timedelta(hours=2), "posto-01"), (hour0, "posto-02"), (hour0 - timedelta(hours=20), "posto-02")]:
        put_event(d, iso(min(ts, now - timedelta(seconds=1))), st)
    p12 = dashboard.productivity(s, "12h", now)
    tab = {r["station"]: r["total"] for r in p12["table"]}
    assert tab == {"posto-01": 3, "posto-02": 1}, tab                       # the one 20 h ago is outside 12 h
    assert p12["total"] == 4 and len(p12["xlabels"]) >= 6 and p12["unit"] == "hour"
    p24 = dashboard.productivity(s, "24h", now); assert {r["station"]: r["total"] for r in p24["table"]} == {"posto-01": 3, "posto-02": 2}
    last = [b for b in p24["bars"] if b["x"] > 600]                            # current hour = last slot: two stacked bars (posto-01 x2, posto-02 x1)
    assert len(last) == 2 and {b["cls"] for b in last} == {"s0", "s1"}
    ys = sorted(last, key=lambda b: b["y"]); assert abs((ys[0]["y"] + ys[0]["h"]) - ys[1]["y"]) < 0.2   # stacked, no gap
    b0 = [b for b in p24["bars"] if b["station"] == "posto-01"][-1]      # data of the hover box: this bar, the period total and the average of its station
    hours24 = (now - dashboard._buckets("24h", now)[2].astimezone(timezone.utc)).total_seconds() / 3600
    assert b0["total"] == 3 and b0["avg"] == round(3 / hours24, 2)
    assert b0["v"] >= 1 and 0 <= b0["px"] <= 100 and 0 <= b0["py"] <= 100 and b0["pw"] > 0 and b0["ph"] > 0 and isinstance(b0["flip"], bool)
    p7 = dashboard.productivity(s, "7d", now); assert p7["unit"] == "day" and p7["avg_unit"] == "day" and p7["total"] == 5
    # a station that only appears in the events (not in stations.yaml) is listed too
    put_event(d, iso(now - timedelta(seconds=2)), "posto-99"); assert "posto-99" in {r["station"] for r in dashboard.productivity(s, "12h", now)["table"]}

    for i, st in enumerate(["posto-01", "posto-01", "posto-02", "posto-02"]):
        t.record_request(resp(f"req{i}", iso(now - timedelta(minutes=10 + i)), st), PNG)
    t.record_report("req0", "posto-01", "wrong_class", "cable marked as connector"); t.record_report("req0", "posto-01", "wrong_pose")
    e = dashboard.errors(s, "24h", now)
    assert (e["total"], e["reported"], e["pct"], e["ok_pct"]) == (4, 1, 25.0, 75.0), e
    assert dict(e["types"]) == {"wrong_class": 1, "wrong_pose": 1}
    assert {x["station"]: (x["requests"], x["reported"], x["pct"]) for x in e["stations"]}["posto-01"] == (2, 1, 50.0)
    assert dashboard.errors(s, "12h", now + timedelta(days=3))["pct"] is None   # no requests in the window: no percentage, no division by zero

    # --- last problems: only 3, newest first, urgent flag, long note cut
    t.record_report("req1", "posto-01", "lamp_not_detected", "<script>alert(1)</script>" + "x" * 200)
    t.record_report("req2", "posto-02", "other", "")
    pr = dashboard.last_problems(s)
    assert len(pr) == 3 and [p["type"] for p in pr] == ["other", "lamp_not_detected", "wrong_pose"] and pr[1]["urgent"] and not pr[0]["urgent"]
    assert pr[1]["note"].endswith("…") and len(pr[1]["note"]) <= 141


    # --- new panels: stations (online), models running, top 2 models
    s3, d3 = make(); app3 = create_app(s3, FakeDetector()); t3 = TraceStore(d3, 14)
    for st in ("posto-03", "posto-04", "posto-05", "posto-06", "posto-07"):
        add_station(s3.stations_file, st)                                       # 7 stations in total (make() adds posto-01 and posto-02)

    def rq(rid, ts, st, name, ver, size):
        r = resp(rid, iso(ts), st); r["model"] = {"name": name, "version": ver, "size": size}; t3.record_request(r, PNG)
    for i in range(25):
        rq(f"s{i:02d}", now - timedelta(minutes=2 + i), "posto-01", "yolo26s-seg", "v3-D1w", "s")      # 25 requests of model s, 3 reported -> 88.0 %
    for i in range(22):
        rq(f"x{i:02d}", now - timedelta(minutes=5 + i), "posto-03", "yolo26x-seg", "v3-D4v3", "x")    # 22 requests of model x, 1 reported -> 95.5 %
    for i in range(5):
        rq(f"m{i:02d}", now - timedelta(minutes=3 + i), "posto-04", "other", "v9", "s")               # only 5 requests: not ranked yet
    for rid in ("s00", "s01", "s02"):
        t3.record_report(rid, "posto-01", "wrong_class")
    t3.record_report("x00", "posto-03", "wrong_pose")
    put_event(d3, iso(now - timedelta(minutes=30)), "posto-02")                    # posto-02: last heard 30 min ago -> offline
    st3 = dashboard.stations_status(s3, now)
    names = [x["station"] for x in st3["stations"]]
    assert st3["total"] == 7 and len(names) == 7 and st3["more"] == 0 and st3["minutes"] == 10 and st3["online"] == 3, st3
    assert set(names[:2]) == {"posto-01", "posto-03"} and names[2] == "posto-04" and [x["online"] for x in st3["stations"]][:4] == [True, True, True, False]   # online first, most recent first
    assert next(x for x in dashboard._station_order(s3, now)[0] if x["station"] == "posto-05")["last"] is None     # never heard: offline, no date
    assert [dashboard._ago(timedelta(minutes=m)) for m in (0, 59, 61, 60 * 25, 60 * 24 * 4)] == ["0 min ago", "59 min ago", "1 h ago", "1 day ago", "4 days ago"]
    one = {x["station"]: x["online"] for x in dashboard.stations_status(replace(s3, admin={**s3.admin, "online_minutes": 1}), now)["stations"]}
    assert one["posto-04"] is False and one["posto-01"] and one["posto-03"]   # window of 1 min: only the two stations with a report written just now are online
    md = dashboard.models_in_use(s3, now)
    assert md["rows"][0] == {"station": "posto-01", "online": True, "model": "yolo26s-seg v3-D1w", "size": "s", "label": "YOLO26s - W47"} and md["more"] == 0 and len(md["rows"]) == 7
    assert {r["station"]: r["model"] for r in md["rows"]}["posto-04"] == "other v9" and {r["station"]: r["label"] for r in md["rows"]}["posto-04"] == "other" and {r["station"]: r["model"] for r in md["rows"]}.get("posto-02") is None
    rq("x99", now - timedelta(minutes=1), "posto-03", "yolo26x-seg", "v3-D4v3", "x")                  # an unanswered request: does not count
    import csv as _csv
    (d3 / "dataset_log").mkdir(exist_ok=True)
    with open(d3 / "dataset_log" / "metadata.csv", "w", newline="") as _f:                          # the answered requests = the ones with a sample (Next)
        _w = _csv.writer(_f); _w.writerow(["image", "request_id"])
        for _r in sqlite3.connect(d3 / "trace.db").execute("SELECT request_id FROM requests WHERE request_id != 'x99'").fetchall(): _w.writerow(["a.png", _r[0]])
    tm = dashboard.top_models(s3, now)
    assert [m["label"] for m in tm["top"]] == ["YOLO26x - W47", "YOLO26s - W47"] and [m["model"] for m in tm["top"]] == ["yolo26x-seg v3-D4v3", "yolo26s-seg v3-D1w"] and [m["acc"] for m in tm["top"]] == [95.5, 88.0] and tm["waiting"] == 1, tm
    assert [m["map50"] for m in tm["top"]] == [0.78, 0.474] and tm["top"][0]["n"] == 22 and tm["top"][1]["bad"] == 3
    big = dashboard.top_models(replace(s3, admin={**s3.admin, "rank_min_requests": 30}), now); assert big["top"] == [] and big["waiting"] == 3
    keep = dashboard.METRICS_FILE; dashboard.METRICS_FILE = Path(tempfile.mkdtemp()) / "missing.yaml"
    assert [m["map50"] for m in dashboard.top_models(s3, now)["top"]] == [None, None]; dashboard.METRICS_FILE = keep      # no metrics file: shown as a dash
    c3 = TestClient(app3, follow_redirects=False)
    assert all(c3.get(f"/admin/part/{x}").status_code == 401 for x in ("stations", "models", "topmodels"))
    c3.post("/admin/login", data={"username": "ana", "password": PW})
    pg = c3.get("/admin").text
    assert "Stations" in pg and "Models running" in pg and "Top models running" in pg and "YOLO26x - W47" in pg and "95.5%" in pg and "Validation mAP50" in pg and "Hit rate = requests" not in pg and "not station data" not in pg and "online" in pg
    assert 'hx-get="/admin/part/stations"' in pg and 'hx-get="/admin/part/topmodels"' in pg
    assert all(c3.get(f"/admin/part/{x}").status_code == 200 for x in ("stations", "models", "topmodels"))


    # --- samples to review
    s4, d4 = make(); app4 = create_app(s4, FakeDetector()); t4 = TraceStore(d4, 14)
    real = datetime.now(timezone.utc)
    for rid in ("w0", "w1", "w2", "old"):
        t4.record_request(resp(rid, iso(real - timedelta(minutes=5)), "posto-01"), PNG)
    for rid in ("w0", "w1", "w2"):
        t4.record_report(rid, "posto-01", "other")                                   # written now = this week
    with sqlite3.connect(d4 / "trace.db") as c:                                      # a report of 10 days ago
        c.execute("INSERT INTO reports(request_id, ts, station_id, type, note, notify) VALUES('old', ?, 'posto-01', 'other', NULL, 0)", (iso(real - timedelta(days=10)),))
    from fada_server import samples_page as _sp
    rv = dashboard.review_status(s4, real); assert (rv["total"], rv["pct_done"]) == (0, None) and "week" not in rv   # no sample yet
    _real, _real_ts = _sp.samples_table, _sp.task_states
    _sp.samples_table = lambda settings, *a, **k: {"matching": 4, "reviewed_total": 2, "reviewed_tasks": [10, 11]}
    rv = dashboard.review_status(s4, real, states=lambda tasks: {10: True, 11: False}); assert (rv["todo"], rv["incvat"], rv["done"], rv["total"], rv["pct_done"], rv["pct_cvat"], rv["pct_todo"]) == (4, 1, 1, 6, 16.7, 16.7, 66.6), rv   # done = completed in CVAT only
    rv = dashboard.review_status(s4, real); assert (rv["todo"], rv["incvat"], rv["done"]) == (4, 2, 0), rv                      # CVAT cannot be asked: the ones in CVAT stay "in CVAT"
    rv = dashboard.review_status(s4, real, states=lambda tasks: {10: True, 11: None}); assert (rv["done"], rv["incvat"]) == (1, 1)
    _sp.samples_table = lambda settings, *a, **k: {"matching": 1, "reviewed_total": 2, "reviewed_tasks": [1, 2]}              # kept for the page below
    _sp.task_states = lambda settings, token, tasks, client=None: {t: True for t in tasks}                                    # both completed in CVAT: 2 done, 1 to do = 66.7 %
    from fada_server import training_jobs as _tj, training_page as _tp                         # queue = real trainings of the Training page (training.db)
    assert dashboard.training_queue(s4, real)["entries"] == []                                  # nothing waiting: empty list, no crash
    js, ts = _tj.JobStore(d4 / "training.db"), _tp.TrainingStore(d4 / "training.db")
    z = lambda d: d.strftime("%Y-%m-%dT%H:%M:%SZ")
    js.create("ana", "x", {}, {}, z(real + timedelta(hours=5)))                                  # scheduled later today
    js.create("ana", "s", {}, {}, z(real - timedelta(hours=2)))                                  # scheduled, time passed: overdue
    for k in range(3):
        js.create("ana", "x", {}, {"cv_group": "g1"}, None, status="queued")                     # one cross-validation of 3 trainings waiting for the GPU
    done = js.create("ana", "s", {}, {}, None); js.event(done, "finished")                       # finished: not shown
    qq = dashboard.training_queue(s4, real)
    assert [i["label"] for i in qq["entries"]] == ["YOLO26s", "YOLO26x", "YOLO26x - cross-validation (3 trainings)"], qq   # soonest first, waiting last
    assert qq["entries"][0]["overdue"] and not qq["entries"][1]["overdue"] and qq["entries"][2]["kind"] == "waiting" and qq["entries"][2]["when_text"] is None
    ts.confirm_roles({"D1": "train", "D2": "validation"}, "ana")                                 # data confirmed after the last launch: shown as not scheduled
    qq = dashboard.training_queue(s4, real)
    assert qq["total"] == 4 and qq["entries"][-1]["kind"] == "confirmed" and qq["entries"][-1]["label"].startswith("Next training (data confirmed"), qq
    c4 = TestClient(app4, follow_redirects=False)
    assert all(c4.get(f"/admin/part/{x}").status_code == 401 for x in ("review", "queue"))
    c4.post("/admin/login", data={"username": "ana", "password": PW})
    pg4 = c4.get("/admin").text
    assert "Samples to review" in pg4 and "Models pending training" in pg4 and "66.7%" in pg4 and "2 samples" in pg4 and 'hx-get="/admin/part/review"' in pg4 and 'hx-get="/admin/part/queue"' in pg4
    _sp.samples_table, _sp.task_states = _real, _real_ts
    assert all(c4.get(f"/admin/part/{x}").status_code == 200 for x in ("review", "queue"))

    # --- pages, with a real login
    c = TestClient(app, follow_redirects=False)
    assert c.get("/admin").status_code == 303 and c.get("/admin/part/errors").status_code == 401 and c.get("/admin/part/errors").headers["hx-redirect"] == "/admin/login"
    assert c.get("/admin/sketch").status_code == 303
    assert c.post("/admin/login", data={"username": "ana", "password": PW}).status_code == 303
    r = c.get("/admin")
    assert r.status_code == 200 and "FPDs disassembled per station" in r.text and "ana" in r.text and "75.0%" in r.text   # by now 3 of the 4 requests have a report
    pr_html = c.get("/admin/part/problems").text    # the list of problems is not on the dashboard any more
    assert "&lt;script&gt;alert(1)&lt;/script&gt;" in pr_html and "<script>alert(1)" not in pr_html and "Last 3 reported problems" not in r.text   # notes written by operators are escaped
    assert r.headers["content-security-policy"].startswith("default-src 'none'") and r.headers["cache-control"] == "no-store"
    assert 'class="hit' in r.text and "FPD(s)" in r.text and "Average per" in r.text and "In the period:" not in r.text    # hover boxes of the bars
    assert r.text.count('name="range"') == 2 and 'hx-include="#range-prod"' in r.text and 'hx-include="#range-err"' in r.text and 'id="range"' not in r.text   # one period selector per chart
    assert 'hx-get="/admin/part/productivity"' in r.text and __import__("re").findall(r"<script(?![^>]*src=)", r.text) == [] and r.text.count("<script") == 5      # htmx.min.js, i18n.js, notif.js, activity.js and chartfit.js: all from this server, no inline script
    for k in ("12h", "24h", "7d"):
        assert c.get(f"/admin?range={k}").status_code == 200 and c.get(f"/admin/part/productivity?range={k}").status_code == 200
    assert c.get("/admin?range=nonsense").status_code == 200          # unknown range falls back to 24 h
    assert 'class="legend"' in c.get("/admin/part/errors").text and "other" in c.get("/admin/part/problems").text
    sk = c.get("/admin/sketch"); assert sk.status_code == 200 and "sketch" in sk.text.lower()
    sp = c.get("/admin/part/stations"); assert sp.status_code == 200 and "last seen" not in sp.text   # online: no date; offline: how long ago (date in the tooltip)
    # static: whitelist only
    assert c.get("/admin/static/chartfit.js").status_code == 200
    js = c.get("/admin/static/htmx.min.js"); assert js.status_code == 200 and "javascript" in js.headers["content-type"] and len(js.content) > 10000
    assert c.get("/admin/static/admin.css").status_code == 200 and c.get("/admin/static/../../config.yaml").status_code in (400, 404) and c.get("/admin/static/NOTICE.txt").status_code == 400

    # --- session rules: an automatic refresh must NOT renew the session
    sess = next(iter(app.state.admin_sessions.values()))
    sess["last"] -= 9 * 60; before = sess["last"]
    assert c.get("/admin/part/problems").status_code == 200 and sess["last"] == before   # not renewed
    assert c.get("/admin").status_code == 200 and sess["last"] > before                    # renewed by real use
    sess["last"] -= 11 * 60
    r = c.get("/admin/part/productivity"); assert r.status_code == 401 and r.headers["hx-redirect"] == "/admin/login"
    # the dashboard never writes
    try:
        sqlite3.connect(f"file:{d / 'trace.db'}?mode=ro", uri=True).execute("INSERT INTO display_events(ts, station_id) VALUES('x','y')"); assert False
    except sqlite3.OperationalError:
        pass
    # missing database / missing table: empty panels, no crash
    s2, d2 = make(); (d2 / "trace.db").unlink(missing_ok=True)
    assert dashboard.productivity(s2, "24h", now)["total"] == 0 and dashboard.errors(s2, "24h", now)["total"] == 0 and dashboard.last_problems(s2) == []
    print("ok: dashboard")


main()
