"""Admin log page: readable events, filters, risk marks, escaping, session rules, read only"""
import sqlite3
import sys
from datetime import datetime, timedelta, timezone
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))

from fada_server import adminlog_page as al
from test_admin import login, make


def main():
    s, c, tok, d = make()
    # --- readable text of the event codes ---
    assert al.describe("training_started:job 5")[:4] == ("training", "Training started", "job 5", "ok")
    k, t, det, res, risky = al.describe("login_failed:wrong_password"); assert (k, t, det, res, risky) == ("account", "Failed sign-in", "wrong password", "failed", True)
    assert al.describe("login_blocked")[3] == "blocked" and al.describe("training_approve_blocked")[:2] == ("other", "Training approve blocked") and al.describe("training_approve_blocked")[3:] == ("blocked", True)
    assert al.describe("cvat_export:batch 1:3:task 7")[2] == "batch 1, 3 photos, task 7" and al.describe("training_export:1")[2] == "1 photo"
    assert al.describe("model_weights_deleted:w47-r1")[4] is True and al.describe("password_changed")[4] is True and al.describe("logout")[4] is False
    assert al.describe("something_new:x")[:3] == ("other", "Something new", "x") and al.describe("")[1] == "-"

    # --- the page ---
    assert c.get("/admin/log").status_code == 303 and c.get("/admin/log").headers["location"] == "/admin/login"
    r = c.get("/admin/part/adminlog"); assert r.status_code == 401 and r.headers["HX-Redirect"] == "/admin/login"
    login(c)
    from fada_server.admin import AdminLog
    lg = AdminLog(d)
    for user, ev in (("ana", "training_started:job 5"), ("bob", "model_weights_deleted:w47-r1"), ("bob", "login_failed:wrong_password"), ("eve", "cvat_export:batch <b>x</b>:3:task 7"), ("ana", "station_revoked:posto-03")):
        lg.add(user, "10.0.0.5", ev)
    con = sqlite3.connect(d / "admin.db")   # an old event: 10 days ago
    try:
        con.execute("DROP TRIGGER admin_events_no_update"); con.execute("UPDATE admin_events SET ts=? WHERE event='station_revoked:posto-03'", ((datetime.now(timezone.utc) - timedelta(days=10)).strftime("%Y-%m-%dT%H:%M:%SZ"),)); con.commit()
    finally:
        con.close()
    sess = next(iter(c.app.state.admin_sessions.values())); sess["last"] -= 100; before = sess["last"]
    p = c.get("/admin/log"); assert p.status_code == 200 and "Admin log" in p.text and "Training started" in p.text and "Model weights deleted" in p.text and "Failed sign-in" in p.text
    assert "Station revoked" not in p.text                                  # 10 days ago: outside the default 7 days
    assert "&lt;b&gt;x&lt;/b&gt;" in p.text and "<b>x</b>" not in p.text    # details are escaped
    assert p.text.count('class="riskdot"') == 2   # only the deleted weights and the failed sign-in
    assert 'href="/admin/log"' in p.text and "sketch" not in c.get("/admin").text.split("</nav>")[0]
    assert c.get("/admin/log?range=30d").text.count("Station revoked") == 1 and "Station revoked" not in c.get("/admin/log?range=24h").text
    sess["last"] = before
    q = c.get("/admin/part/adminlog?user=bob&range=30d"); assert q.status_code == 200 and "Model weights deleted" in q.text and "Training started" not in q.text and sess["last"] == before   # the part does not renew the session
    q = c.get("/admin/part/adminlog?type=samples&range=30d"); assert "Samples sent to CVAT" in q.text and "Training started" not in q.text
    q = c.get("/admin/part/adminlog?type=nonsense"); assert q.status_code == 200 and "Training started" in q.text                  # unknown type = all types
    assert "No events for this filter" in c.get("/admin/part/adminlog?user=nobody").text and c.get("/admin/part/adminlog?range=bogus").status_code == 200
    q = c.get("/admin/part/adminlog?user=x'; DROP TABLE admin_events;--&range=30d"); assert q.status_code == 200 and lg.all()   # a filter is never run as SQL
    # more rows than the page shows
    for i in range(130):
        lg.add("ana", "10.0.0.5", f"training_photos_add:{i}")
    big = al.log_view(lg, "7d", "", "", None); assert len(big["rows"]) == al.SHOW_ROWS and big["total"] >= 134 and "Showing the latest 100" in c.get("/admin/log").text
    # --- what the server did by itself joins the list
    from fada_server import training_jobs
    from fada_common.modelsync import ModelSync
    js = training_jobs.JobStore(d / "training.db"); jid = js.create("ana", "s", {"epochs": 5}, {}, None); js.event(jid, "running", {"pid": 1}); js.event(jid, "finished", "5 epochs, best mask mAP50 0.512")
    j2 = js.create("ana", "x", {"epochs": 5}, {}, None); js.event(j2, "failed", "exit code 1. CUDA out of memory")
    ms = ModelSync(d, s.stations_file); cn = sqlite3.connect(d / "modelsync.db"); now_ = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cn.execute("INSERT INTO commands(id, ts, station_id, action, name, version, size, sha256, bytes, created_by, status, ts_update) VALUES(1,?,?,?,?,?,?,?,?,?,?,?)", (now_, "posto-02", "install", "yolo26s-seg", "w47-r2", "s", "0" * 64, 1, "ana", "active", now_))
    cn.execute("INSERT INTO command_events(command_id, ts, status, detail) VALUES(1, ?, 'active', NULL)", (now_,)); cn.commit(); cn.close()
    sysp = c.get("/admin/part/adminlog?user=system&range=24h").text
    assert "Training finished" in sysp and "job 1, 5 epochs, best mask mAP50 0.512" in sysp and "Training failed" in sysp and "CUDA out of memory" in sysp and "Station switched to the model" in sysp and "posto-02, w47-r2" in sysp
    assert "Training started" not in sysp and "system" in c.get("/admin/log").text   # administrators' events are not in the "system" view
    sysv, allv = al.log_view(lg, "24h", "system", "", None, s), al.log_view(lg, "24h", "", "", None, s)
    assert sysv["total"] == 4 and allv["total"] >= 134 + 4                                                                          # the server's events join the administrators' ones
    assert c.get("/admin/part/adminlog?type=models&range=24h").text.count("Station switched") == 1 and "Training finished" not in c.get("/admin/part/adminlog?type=models&range=24h").text
    cn = sqlite3.connect(d / "admin.db"); old = (datetime.now(timezone.utc) - timedelta(days=40)).strftime("%Y-%m-%dT%H:%M:%SZ")
    cn.execute("INSERT INTO admin_events(ts, username, ip, event) VALUES(?,?,?,?)", (old, "ana", "x", "login_ok")); cn.commit()
    try:
        cn.execute("DELETE FROM admin_events WHERE ts > ?", (old,)); assert False   # a recent row: refused
    except sqlite3.DatabaseError:
        cn.rollback()
    n_before = cn.execute("SELECT COUNT(*) FROM admin_events").fetchone()[0]; cn.close()
    assert AdminLog(d, 30).retention == 30 and sqlite3.connect(d / "admin.db").execute("SELECT COUNT(*) FROM admin_events WHERE ts = ?", (old,)).fetchone()[0] == 0   # the 40-day-old row went at start
    assert sqlite3.connect(d / "admin.db").execute("SELECT COUNT(*) FROM admin_events").fetchone()[0] == n_before - 1
    keep = AdminLog(d, 0); cn = sqlite3.connect(d / "admin.db"); cn.execute("INSERT INTO admin_events(ts, username, ip, event) VALUES(?,?,?,?)", (old, "ana", "x", "login_ok")); cn.commit()
    assert keep.purge() == 0 and cn.execute("SELECT COUNT(*) FROM admin_events WHERE ts = ?", (old,)).fetchone()[0] == 1   # retention 0: nothing is ever removed
    cn.close(); AdminLog(d, 30)
    assert "Events are kept" not in c.get("/admin/part/adminlog").text and "All time" not in c.get("/admin/log").text
    # read only: no way to change the log from the web, and the table refuses edits
    for m in (c.post, c.put, c.delete):
        assert m("/admin/log").status_code in (400, 403, 404, 405)
    con = sqlite3.connect(d / "admin.db")
    try:
        con.execute("DELETE FROM admin_events"); assert False
    except sqlite3.DatabaseError:
        pass
    finally:
        con.rollback(); con.close()
    print("ok: admin log page")


if __name__ == "__main__":
    main()
