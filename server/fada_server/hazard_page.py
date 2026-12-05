"""'Hazard & reports' page of the admin site: read-only"""
import json
import re
import threading
from collections import OrderedDict
from datetime import datetime, timedelta, timezone
from io import BytesIO
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, Response, RedirectResponse
from PIL import Image

from fada_server.dashboard import _iso, _query, _utc

PERIODS = {"24h": ("Last 24 hours", timedelta(hours=24)), "7d": ("Last 7 days", timedelta(days=7)), "30d": ("Last 30 days", timedelta(days=30))}
MAX_ROWS = 50
DECISIONS = {"confirmed": "Confirmed", "confirmed_not_accessible": "Not accessible", "false_alarm": "False alarm", None: "No answer"}
TYPES = {"lamp_not_detected": "Lamp not detected", "wrong_class": "Wrong class", "wrong_pose": "Wrong pose", "other": "Other"}
ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,64}$")
IMAGE_EXT = (".jpg", ".jpeg", ".png", ".img", ".bmp", ".webp")
THUMB_PX = 360


def _since(period, now):
    return _iso(now - PERIODS.get(period, PERIODS["24h"])[1])


def image_file(data_dir, rid):
    """The stored photo of a request: the copy kept for review, else the raw trace image (kept 14 days), else None."""
    if not ID_RE.match(rid or ""):
        return None
    d = Path(data_dir)
    for folder, pat in ((d / "review" / rid, None), (d / "trace" / "images", rid)):
        if folder.is_dir():
            for f in sorted(folder.iterdir()):
                if f.suffix.lower() in IMAGE_EXT and "_depth" not in f.stem and (pat is None or f.stem == pat):
                    return f
    return None


def _hazard_classes(response_json):
    try:
        r = json.loads(response_json)
        classes = r.get("hazard", {}).get("classes") or []
        conf = [o.get("confidence", 0) for o in r.get("objects", []) if o.get("class") in classes]
        return ", ".join(classes), (round(max(conf), 2) if conf else None)
    except (ValueError, AttributeError, TypeError):
        return "", None


HAZARD_FILTERS = ("confirmed", "confirmed_not_accessible", "false_alarm", "none")   # none = no answer
REPORT_FILTERS = ("open", "lamp_not_detected", "wrong_class", "wrong_pose", "other")


def sample_links(settings):
    """{request_id: sample id} of the photos that were also saved for review ("Add to dataset"): their link opens that sample"""
    from fada_server.samples_page import _read_rows
    out = {}
    for r in _read_rows(settings):
        if r.get("request_id") and r.get("image"):
            out[r["request_id"]] = Path(r["image"]).stem
    return out


def _alert_or_report(settings, rid):
    """True for a request the page may show a photo of: a hazard alert, or a request with a report or an operator answer (ordinary requests never)."""
    return bool(ID_RE.match(rid or "") and _query(settings.data_dir / "trace.db",
                "SELECT 1 FROM requests q WHERE q.request_id = ? AND (q.hazard_present = 1 OR EXISTS (SELECT 1 FROM reports r WHERE r.request_id = q.request_id) "
                "OR EXISTS (SELECT 1 FROM hazard_decisions d WHERE d.request_id = q.request_id))", (rid,)))


def photo_detail(settings, rid):
    """What the photo window shows about one request: when, where, the model, what it detected, the operator's answer and the reports"""
    if not _alert_or_report(settings, rid):
        return None
    db = settings.data_dir / "trace.db"
    q = _query(db, "SELECT ts, station_id, model_name, model_version, response_json FROM requests WHERE request_id = ?", (rid,))
    if not q:
        return None
    try:
        resp = json.loads(q[0]["response_json"])
    except ValueError:
        resp = {}
    hazard = set((resp.get("hazard") or {}).get("classes") or [])
    objs = [{"class": o.get("class", "?"), "conf": o.get("confidence"), "hazard": o.get("class") in hazard} for o in resp.get("objects") or []]
    dec = _query(db, "SELECT decision, note FROM hazard_decisions WHERE request_id = ? ORDER BY id DESC LIMIT 1", (rid,))
    reps = [f"{TYPES.get(r['type'], r['type'])}" + (f": {r['note'][:200]}" if r["note"] else "") for r in _query(db, "SELECT type, note FROM reports WHERE request_id = ? ORDER BY id", (rid,))]
    return {"id": rid, "time": _utc(q[0]["ts"]).astimezone().strftime("%d %b %Y %H:%M:%S"), "station": q[0]["station_id"], "model": f"{q[0]['model_name'] or ''} {q[0]['model_version'] or ''}".strip(),
            "objects": objs, "decision": DECISIONS.get(dec[0]["decision"], dec[0]["decision"]) if dec else DECISIONS[None], "note": (dec[0]["note"] or "")[:200] if dec else "", "reports": reps}


def annotated_request(settings, rid, max_px=1600):
    """The stored photo of a request with the polygons and class names the model found drawn on it (JPEG bytes), or None."""
    from PIL import ImageDraw, ImageFont, ImageOps
    from fada_server.samples_page import _color
    if not _alert_or_report(settings, rid):
        return None
    f = image_file(settings.data_dir, rid)
    q = _query(settings.data_dir / "trace.db", "SELECT response_json FROM requests WHERE request_id = ?", (rid,))
    if f is None or not q:
        return None
    try:
        objs = json.loads(q[0]["response_json"]).get("objects") or []
        im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    except (ValueError, OSError):
        return None
    k = min(1.0, max_px / max(im.size))
    w0 = im.width
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    try:
        font = ImageFont.load_default(size=max(12, im.width // 60))
    except TypeError:
        font = ImageFont.load_default()
    names = list(settings.classes)
    for o in objs:
        pts = [(float(x) * k, float(y) * k) for x, y in (o.get("polygon") or []) if isinstance(x, (int, float)) and isinstance(y, (int, float))]
        if len(pts) < 3:
            continue
        col = _color(names.index(o.get("class")) if o.get("class") in names else 0)
        rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        d.polygon(pts, fill=rgb + (70,), outline=rgb + (255,))
        d.line(pts + [pts[0]], fill=rgb + (255,), width=max(2, im.width // 400))
        conf = o.get("confidence")
        d.text((min(x for x, _ in pts) + 3, min(y for _, y in pts) + 2), f"{o.get('class', '?')}" + (f" {conf:.2f}" if isinstance(conf, (int, float)) else ""), fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
    out = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    b = BytesIO()
    out.save(b, "JPEG", quality=88)
    return b.getvalue()


def hazard_alerts(settings, period="24h", now=None, flt=None):
    """flt: only the alerts with this operator answer (a key of HAZARD_FILTERS); the counts of the chips always cover the whole period."""
    now = now or datetime.now(timezone.utc)
    period = period if period in PERIODS else "24h"
    flt = flt if flt in HAZARD_FILTERS else None
    since, db = _since(period, now), settings.data_dir / "trace.db"
    links = sample_links(settings)
    last_dec = ("(SELECT {c} FROM hazard_decisions d WHERE d.request_id = q.request_id ORDER BY d.id DESC LIMIT 1)")
    base = "FROM requests q WHERE q.hazard_present = 1 AND q.ts >= ?"
    where = f" AND COALESCE({last_dec.format(c='decision')}, 'none') = ?" if flt else ""
    rows = _query(db, f"SELECT q.request_id, q.ts, q.station_id, q.response_json, {last_dec.format(c='decision')} decision, {last_dec.format(c='note')} note {base}{where} ORDER BY q.ts DESC LIMIT ?",
                  (since, flt, MAX_ROWS) if flt else (since, MAX_ROWS))
    counts = {r["decision"]: r["n"] for r in _query(db, f"SELECT {last_dec.format(c='decision')} decision, COUNT(*) n {base} GROUP BY 1", (since,))}
    out = []
    for r in rows:
        cls, conf = _hazard_classes(r["response_json"])
        note = (r["note"] or "").strip()
        out.append({"time": _utc(r["ts"]).astimezone().strftime("%d %b %H:%M"), "station": r["station_id"], "classes": cls, "conf": conf, "decision": r["decision"],
                    "label": DECISIONS.get(r["decision"], r["decision"]), "note": note[:200] + ("…" if len(note) > 200 else ""), "request": r["request_id"],
                    "short": r["request_id"][:8], "image": image_file(settings.data_dir, r["request_id"]) is not None, "sample": links.get(r["request_id"], "")})
    total = sum(counts.values())
    return {"rows": out, "total": total, "shown": len(out), "title": PERIODS[period][0], "period": period, "filter": flt, "matching": counts.get(None if flt == "none" else flt, 0) if flt else total,
            "chips": [{"key": k or "none", "label": DECISIONS[k], "n": counts.get(k, 0)} for k in DECISIONS], "counts": {DECISIONS[k]: counts.get(k, 0) for k in DECISIONS},
            "updated": now.astimezone().strftime("%H:%M:%S")}


def reports_table(settings, period="24h", now=None, flt=None):
    """flt: 'open' (status) or a report type (a key of REPORT_FILTERS); the counts of the chips always cover the whole period."""
    now = now or datetime.now(timezone.utc)
    period = period if period in PERIODS else "24h"
    flt = flt if flt in REPORT_FILTERS else None
    since, db = _since(period, now), settings.data_dir / "trace.db"
    links = sample_links(settings)
    where, args = ("", (since, MAX_ROWS)) if not flt else ((" AND status = 'open'", (since, MAX_ROWS)) if flt == "open" else (" AND type = ?", (since, flt, MAX_ROWS)))
    rows = _query(db, f"SELECT id, ts, station_id, type, note, request_id, notify, status FROM reports WHERE ts >= ?{where} ORDER BY id DESC LIMIT ?", args)
    by_type = {r["type"]: r["n"] for r in _query(db, "SELECT type, COUNT(*) n FROM reports WHERE ts >= ? GROUP BY type", (since,))}
    c = _query(db, "SELECT COUNT(*) n, SUM(status = 'open') open_n, SUM(notify = 1) urgent FROM reports WHERE ts >= ?", (since,))
    c = c[0] if c else {"n": 0, "open_n": 0, "urgent": 0}
    out = []
    for r in rows:
        note = (r["note"] or "").strip()
        out.append({"time": _utc(r["ts"]).astimezone().strftime("%d %b %H:%M"), "station": r["station_id"], "type": TYPES.get(r["type"], r["type"]), "note": note[:200] + ("…" if len(note) > 200 else ""),
                    "status": r["status"], "urgent": bool(r["notify"]), "request": r["request_id"], "short": r["request_id"][:8],
                    "image": image_file(settings.data_dir, r["request_id"]) is not None, "sample": links.get(r["request_id"], "")})
    chips = [{"key": "open", "label": "Still open", "n": c["open_n"] or 0}] + [{"key": k, "label": v, "n": by_type.get(k, 0)} for k, v in TYPES.items()]
    return {"rows": out, "total": c["n"] or 0, "open": c["open_n"] or 0, "urgent": c["urgent"] or 0, "shown": len(out), "title": PERIODS[period][0], "period": period, "filter": flt,
            "matching": ((c["open_n"] or 0) if flt == "open" else by_type.get(flt, 0)) if flt else (c["n"] or 0), "chips": chips, "updated": now.astimezone().strftime("%H:%M:%S")}


_cache, _cache_lock = OrderedDict(), threading.Lock()


def thumbnail(path):
    """Small JPEG of a stored photo (EXIF and other metadata are not copied). Cached by file and time of change."""
    key = (str(path), path.stat().st_mtime_ns)
    with _cache_lock:
        if key in _cache:
            _cache.move_to_end(key)
            return _cache[key]
    im = Image.open(path)
    im.draft("RGB", (THUMB_PX * 2, THUMB_PX * 2))   # JPEG: decode at reduced size
    im = im.convert("RGB"); im.thumbnail((THUMB_PX, THUMB_PX))
    buf = BytesIO(); im.save(buf, "JPEG", quality=70)
    data = buf.getvalue()
    with _cache_lock:
        _cache[key] = data
        while len(_cache) > 64:
            _cache.popitem(last=False)
    return data


def install_hazard_pages(app, settings, session_of, ppage, penv, CSP):
    hdr = {"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    flt = lambda r: r.query_params.get("filter") or None
    per = lambda r: r.query_params.get("range", "24h") if r.query_params.get("range", "24h") in PERIODS else "24h"
    guard = lambda r: session_of(r, touch=False)   # HTMX refreshes and thumbnails do not renew the session
    gone = lambda: HTMLResponse("", status_code=401, headers={"HX-Redirect": "/admin/login"})

    @app.get("/admin/hazards", include_in_schema=False)
    def hazards_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        p = per(request)
        return ppage("hazards.html", s, active="Hazard & reports", periods=PERIODS, haz=hazard_alerts(settings, p), rep=reports_table(settings, p), rng=p)

    @app.get("/admin/part/hazards", include_in_schema=False)
    def part_hazards(request: Request):
        return gone() if guard(request) is None else HTMLResponse(penv.get_template("_hazards.html").render(haz=hazard_alerts(settings, per(request), None, flt(request))), headers=hdr)

    @app.get("/admin/part/reports", include_in_schema=False)
    def part_reports(request: Request):
        return gone() if guard(request) is None else HTMLResponse(penv.get_template("_reports.html").render(rep=reports_table(settings, per(request), None, flt(request))), headers=hdr)

    @app.get("/admin/photo/{rid}", include_in_schema=False)   # the photo of an alert or a reported request with what the model found drawn on it
    def photo_image(rid: str, request: Request):
        if guard(request) is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        data = annotated_request(settings, rid)
        if data is None:
            return Response(status_code=404, headers={"Cache-Control": "no-store"})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"})

    @app.get("/admin/part/photo/{rid}", include_in_schema=False)   # HTMX: the window with the big photo and its data
    def part_photo(rid: str, request: Request):
        if guard(request) is None:
            return gone()
        d = photo_detail(settings, rid)
        return HTMLResponse(penv.get_template("_photo.html").render(d=d) if d else "", headers=hdr)

    @app.get("/admin/image/{rid}", include_in_schema=False)
    def thumb(rid: str, request: Request):
        if guard(request) is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        db = settings.data_dir / "trace.db"
        ok = ID_RE.match(rid) and _query(db, "SELECT 1 FROM requests q WHERE q.request_id = ? AND (q.hazard_present = 1 OR EXISTS (SELECT 1 FROM reports r WHERE r.request_id = q.request_id) "
                                              "OR EXISTS (SELECT 1 FROM hazard_decisions d WHERE d.request_id = q.request_id))", (rid,))
        f = image_file(settings.data_dir, rid) if ok else None   # ordinary requests never get a thumbnail: only alerts and reports
        if f is None:
            return Response(status_code=404, headers={"Cache-Control": "no-store"})
        try:
            data = thumbnail(f)
        except Exception:
            return Response(status_code=404, headers={"Cache-Control": "no-store"})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"})
