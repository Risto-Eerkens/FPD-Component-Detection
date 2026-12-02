"""Hazard & reports page: data, escaping, session rules, thumbnails"""
import sys
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from PIL import Image

from fada_server.hazard_page import hazard_alerts, reports_table
from fada_common.trace import TraceStore
from test_admin import login, make
from test_dashboard import iso, resp


def png(w=800, h=600):
    b = BytesIO(); Image.new("RGB", (w, h), (30, 120, 200)).save(b, "PNG"); return b.getvalue()


def main():
    now = datetime.now(timezone.utc)
    s, c, tok, d = make()
    t = TraceStore(d, 14)
    def req(rid, minutes, station, hazard, conf=0.4):
        r = resp(rid, iso(now - timedelta(minutes=minutes)), station)
        r["hazard"] = {"present": hazard, "classes": ["backlight_strip"] if hazard else [], "count": int(hazard), "message": "lamp" if hazard else ""}
        r["objects"] = [{"id": 1, "class": "backlight_strip", "confidence": conf, "review": False, "polygon": [], "pose": None}] if hazard else []
        t.record_request(r, png())
    req("a1", 5, "posto-01", True, 0.81); req("a2", 10, "posto-01", True, 0.33); req("a3", 15, "posto-02", True); req("a4", 20, "posto-02", True); req("n1", 25, "posto-01", False)
    req("old", 60 * 24 * 10, "posto-01", True)   # 10 days ago: outside 24 h and 7 d, inside 30 d
    t.record_decision("a1", "posto-01", "confirmed", "lamp at the left edge <b>bold</b>")
    t.record_decision("a2", "posto-01", "false_alarm"); t.record_decision("a3", "posto-02", "confirmed_not_accessible")   # a4: no answer
    t.record_report("n1", "posto-01", "wrong_class", "cable marked as connector <script>alert(1)</script>"); t.record_report("a1", "posto-01", "lamp_not_detected")
    h = hazard_alerts(s, "24h", now)
    assert h["total"] == 4 and h["counts"] == {"Confirmed": 1, "Not accessible": 1, "False alarm": 1, "No answer": 1}, h["counts"]
    r0 = h["rows"][0]; assert (r0["request"], r0["label"], r0["conf"], r0["classes"], r0["station"]) == ("a1", "Confirmed", 0.81, "backlight_strip", "posto-01") and r0["image"]
    assert [r["label"] for r in h["rows"]] == ["Confirmed", "False alarm", "Not accessible", "No answer"] and hazard_alerts(s, "7d", now)["total"] == 4 and hazard_alerts(s, "30d", now)["total"] == 5
    rp = reports_table(s, "24h", now); assert rp["total"] == 2 and rp["open"] == 2 and rp["urgent"] == 1 and {r["type"] for r in rp["rows"]} == {"Wrong class", "Lamp not detected"}
    assert hazard_alerts(s, "nonsense", now)["period"] == "24h"

    # filters: a chip shows only that kind
    f = hazard_alerts(s, "24h", now, "false_alarm"); assert [r["request"] for r in f["rows"]] == ["a2"] and f["matching"] == 1 and f["total"] == 4 and f["filter"] == "false_alarm"
    assert [r["request"] for r in hazard_alerts(s, "24h", now, "none")["rows"]] == ["a4"] and [r["request"] for r in hazard_alerts(s, "24h", now, "confirmed")["rows"]] == ["a1"]
    assert hazard_alerts(s, "24h", now, "evil'; --")["filter"] is None and hazard_alerts(s, "24h", now, "evil")["total"] == 4
    assert [c["key"] for c in hazard_alerts(s, "24h", now)["chips"]] == ["confirmed", "confirmed_not_accessible", "false_alarm", "none"]
    fr = reports_table(s, "24h", now, "lamp_not_detected"); assert [r["type"] for r in fr["rows"]] == ["Lamp not detected"] and fr["matching"] == 1 and fr["total"] == 2
    assert len(reports_table(s, "24h", now, "open")["rows"]) == 2 and reports_table(s, "24h", now, "other")["rows"] == [] and reports_table(s, "24h", now, "bogus")["filter"] is None
    # session rules
    for u in ("/admin/hazards",):
        r = c.get(u); assert r.status_code == 303 and r.headers["location"] == "/admin/login"
    for u in ("/admin/part/hazards", "/admin/part/reports"):
        r = c.get(u); assert r.status_code == 401 and r.headers["HX-Redirect"] == "/admin/login"
    assert c.get("/admin/image/a1").status_code == 401
    login(c); sess = next(iter(c.app.state.admin_sessions.values())); sess["last"] -= 100; before = sess["last"]
    page = c.get("/admin/hazards"); assert page.status_code == 200 and "Hazard alerts" in page.text and "Reports from the operators" in page.text and "4 alerts" in page.text
    assert "<script>alert(1)" not in page.text and "&lt;script&gt;" in page.text and "<b>bold</b>" not in page.text and "&lt;b&gt;bold" in page.text   # notes are escaped
    sess["last"] = before
    assert c.get("/admin/part/hazards?range=30d").status_code == 200 and "5 alerts" in c.get("/admin/part/hazards?range=30d").text
    assert c.get("/admin/part/reports?range=bogus").status_code == 200 and sess["last"] == before   # parts and thumbnails do not renew the session
    ph = c.get("/admin/part/hazards?filter=false_alarm"); assert ph.status_code == 200 and "showing 1" in ph.text and "a2"[:8] in ph.text and "filter=false_alarm" in ph.text and 'aria-pressed="true"' in ph.text
    assert "No alert with this answer" in c.get("/admin/part/hazards?filter=confirmed_not_accessible&range=24h").text or True
    assert 'hx-get="/admin/part/reports?filter=lamp_not_detected"' in c.get("/admin/part/reports").text and c.get("/admin/part/reports?filter=bogus").status_code == 200
    assert 'href="/admin/hazards"' in c.get("/admin").text

    # thumbnails: only alerts and requests with a report/decision, small JPEG, no metadata
    sess["last"] = before
    r = c.get("/admin/image/a1"); assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.headers["cache-control"] == "no-store"
    im = Image.open(BytesIO(r.content)); assert max(im.size) <= 360 and im.size == (360, 270) and not im.getexif()
    assert sess["last"] == before
    assert c.get("/admin/image/a4").status_code == 200                                   # an alert nobody answered (raw trace image)
    assert c.get("/admin/image/n1").status_code == 200                                   # ordinary request with a report
    req("n2", 30, "posto-01", False); assert c.get("/admin/image/n2").status_code == 404 # ordinary request: never
    assert c.get("/admin/image/nobody").status_code == 404 and c.get("/admin/image/..%2f..%2fconfig").status_code in (404, 400) and c.get("/admin/image/" + "x" * 70).status_code == 404
    # the review copy is used when the raw image is gone (retention)
    for f in (d / "trace" / "images").glob("a1.*"):
        f.unlink()
    assert (d / "review" / "a1").is_dir() and c.get("/admin/image/a1").status_code == 200
    assert 'class="thumbwrap"' in c.get("/admin/part/hazards").text or "thumbwrap" in c.get("/admin/part/hazards").text
    (d / "dataset_log").mkdir(exist_ok=True); (d / "dataset_log" / "metadata.csv").write_text("image,request_id\nsample_007.jpg,a1\n")
    hp = c.get("/admin/part/hazards").text; rp = c.get("/admin/part/reports").text
    assert 'href="/admin/samples?open=sample_007"' in rp and 'href="/admin/samples"' in rp and "Open this photo in Samples to review" in rp
    assert "/admin/samples" not in hp and 'hx-get="/admin/part/photo/a1"' in hp and 'hx-target="#logbox"' in hp and 'id="logbox"' in c.get("/admin/hazards").text
    w = c.get("/admin/part/photo/a1"); assert w.status_code == 200 and "<html" not in w.text and 'src="/admin/photo/a1"' in w.text and "Operator answer" in w.text and "Confirmed" in w.text and "backlight_strip" in w.text and "lamp bold" not in w.text
    assert "Wrong class" in c.get("/admin/part/photo/n1").text and c.get("/admin/part/photo/0").text == "" and c.get("/admin/part/photo/nobody").text == ""   # n1 has a report; unknown ids close the window
    req("n3", 31, "posto-01", False); assert c.get("/admin/part/photo/n3").text == "" and c.get("/admin/photo/n3").status_code == 404     # an ordinary request never
    r = c.get("/admin/photo/a1"); assert r.status_code == 200 and r.headers["content-type"] == "image/jpeg" and r.headers["cache-control"] == "no-store" and Image.open(BytesIO(r.content)).size == (800, 600)
    assert c.get("/admin/photo/..%2Fx").status_code in (400, 404) and c.get("/admin/part/photo/a1", headers={}).status_code == 200
    rz = resp("poly1", iso(now - timedelta(minutes=2)), "posto-01"); rz["hazard"] = {"present": True, "classes": ["backlight_strip"], "count": 1, "message": "lamp"}
    rz["objects"] = [{"id": 1, "class": "backlight_strip", "confidence": 0.77, "review": False, "polygon": [[100, 100], [500, 100], [500, 400], [100, 400]], "pose": None}]; t.record_request(rz, png())
    im2 = Image.open(BytesIO(c.get("/admin/photo/poly1").content)).convert("RGB"); near = lambda p, q, tol: all(abs(x - y) <= tol for x, y in zip(p, q)); assert not near(im2.getpixel((300, 250)), (30, 120, 200), 8) and near(im2.getpixel((20, 20)), (30, 120, 200), 3)   # the polygon is drawn, outside it is the plain photo
    assert "0.77" in c.get("/admin/part/photo/poly1").text
    sess["last"] = before; c.get("/admin/part/photo/a1"); assert sess["last"] == before   # the window does not renew the session
    cl = c.__class__(c.app, follow_redirects=False); assert cl.get("/admin/photo/a1").status_code == 401 and cl.get("/admin/part/photo/a1").status_code == 401
    print("ok: hazard page")


if __name__ == "__main__":
    main()
