import json
import sqlite3 #Base de dados
import yaml # model_metrics.yaml (validation mAP per model version)
from datetime import datetime, timedelta, timezone #Data e Hora
from pathlib import Path #Caminhos

from fastapi import Request #FastAPI 
from fastapi.responses import FileResponse, HTMLResponse, RedirectResponse #Respostas HTTP da FastAPI
from jinja2 import Environment, FileSystemLoader, select_autoescape #Liga HTML com Python (Jinja2)

WEB = Path(__file__).resolve().parent / "web" #Caminho para a pagina web (templates e static)
import fada_common
LOGO_DIR = Path(fada_common.__file__).resolve().parent / "images"   # the logo lives in the common package
IMAGES = {"INESCTEC_logotipo_color.png": "image/png"}
STATIC_FILES = {"htmx.min.js": "text/javascript", "admin.css": "text/css", "users.js": "text/javascript", "sam.js": "text/javascript", "notif.js": "text/javascript", "activity.js": "text/javascript", "i18n.js": "text/javascript", "chartfit.js": "text/javascript"}   # static files served under /admin/static
RANGES = {"12h": ("Last 12 hours", "hour", 12), "24h": ("Last 24 hours", "hour", 24), "7d": ("Last 7 days", "day", 7)} #Define o periodo de tempo do grafico da dashboard
CSP = ("default-src 'none'; script-src 'self'; style-src 'self'; style-src-attr 'unsafe-inline'; img-src 'self' data:; connect-src 'self'; form-action 'self'; "
       "frame-ancestors 'none'; base-uri 'none'")
from fada_server.roles import nav_for
NAV = [("Dashboard", "/admin", False), ("Stations", "/admin/stations", False), ("Hazard & reports", "/admin/hazards", False),
       ("Samples to review", "/admin/samples", False), ("Training", "/admin/training", False), ("Models", "/admin/models", False),
       ("Admin log", "/admin/log", False), ("About", "/admin/about", False)]  #Menu lateral de navegação da dashboard



def _query(db, sql, params=()):
    try:
        c = sqlite3.connect(f"file:{db}?mode=ro", uri=True, timeout=5)
        try:
            c.row_factory = sqlite3.Row
            return c.execute(sql, params).fetchall()
        finally:
            c.close()
    except sqlite3.Error:
        return []


def _utc(s): # Mostra a data e hora no formato UTC (Coordinated Universal Time)
    return datetime.strptime(s, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc)


def _iso(dt): #Escreve a data e hora no formato ISO.
    return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _buckets(rng, now): #Cria as caixas de tempo (horas ou dias) no eixo X do grafico
    _, unit, n = RANGES[rng]
    local = now.astimezone()
    if unit == "hour":
        end, step = local.replace(minute=0, second=0, microsecond=0), timedelta(hours=1)
    else:
        end, step = local.replace(hour=0, minute=0, second=0, microsecond=0), timedelta(days=1)
    starts = [end - step * (n - 1 - i) for i in range(n)]
    return starts, unit, starts[0]


def _stations(settings, extra): #Lista os postos registados
    try:
        from fada_common.auth import load_stations
        names = list(load_stations(settings.stations_file)) #Fonte: stations.yaml
    except Exception:
        names = []
    return sorted(set(names) | set(extra))


def _nice_max(v): #Serve as magnitudes do grafico de produtividade
    if v <= 4:
        return max(v, 1)
    mag = 10 ** (len(str(int(v))) - 1)
    for m in (1, 2, 5, 10): # Define as magnitudes, caso seja maior ou igual a v, passa para o nivel seguinte
        if v <= m * mag:
            return m * mag
    return v


def productivity(settings, rng, now=None): #Escreve os dados de produtividade no grafico da dashboard
    now = now or datetime.now(timezone.utc) 
    starts, unit, first = _buckets(rng, now)
    rows = _query(settings.data_dir / "trace.db", "SELECT ts, station_id FROM display_events WHERE ts >= ?", (_iso(first),)) #Obtém a coluna de display concluido da db
    stations = _stations(settings, {r["station_id"] for r in rows})
    counts = {s: [0] * len(starts) for s in stations}
    step = timedelta(hours=1) if unit == "hour" else timedelta(days=1)
    for r in rows: #Calcula o número de displays por hora
        t = _utc(r["ts"]).astimezone()
        i = int((t - first) / step)
        if 0 <= i < len(starts):
            counts[r["station_id"]][i] += 1
    totals = [sum(counts[s][i] for s in stations) for i in range(len(starts))] #Total a cada hora
    top = _nice_max(max(totals + [1])) #Chama a função responsavel pelas magnitudes do grafico de produtividade
    W, H, L, R, T, B = 640, 250, 34, 8, 12, 30
    pw, ph, n = W - L - R, H - T - B, len(starts)
    slot = pw / n
    hours = max((now - first.astimezone(timezone.utc)).total_seconds() / 3600, 1) #Escreve o eixo dos xx do grafico de barras (horas)
    per = 24 if unit == "day" else 1
    tot = {s: sum(counts[s]) for s in stations}
    bars, labels = [], []
    for i in range(n): #Responsavel por ler e escrever o dados no grafico de barras da dashboard
        y = H - B
        for k, s in enumerate(stations):
            v = counts[s][i]
            if v:
                h = ph * v / top
                y -= h
                bars.append({"x": round(L + slot * i + slot * 0.15, 1), "y": round(y, 1), "w": round(slot * 0.7, 1), "h": round(h, 1), "cls": f"s{k % 8}",
                             "station": s, "v": v, "when": starts[i].strftime("%a %d %b %H:%M" if unit == "hour" else "%a %d %b"), "total": tot[s], "avg": round(tot[s] / hours * per, 2),
                             "px": round((L + slot * i + slot * 0.15) / W * 100, 2), "py": round(y / H * 100, 2), "pw": round(slot * 0.7 / W * 100, 2), "ph": round(h / H * 100, 2),
                             "flip": (L + slot * (i + 0.5)) > W * 0.55})   # hover box opens to the left in the right half of the chart
        if n <= 12 or i % 2 == 0 or unit == "day":
            labels.append({"x": round(L + slot * (i + 0.5), 1), "text": starts[i].strftime("%Hh" if unit == "hour" else "%a %d")})
    ticks = [{"y": round(H - B - ph * f, 1), "text": str(int(round(top * f)))} for f in (0, 0.5, 1) if f == 0 or top >= 2]
    table = [{"station": s, "cls": f"s{k % 8}", "total": tot[s], "avg": round(tot[s] / hours * per, 2)} for k, s in enumerate(stations)]
    return {"title": RANGES[rng][0], "unit": unit, "avg_unit": "day" if unit == "day" else "hour", "bars": bars, "xlabels": labels, "ticks": ticks,
            "geom": {"W": W, "H": H, "L": L, "R": R, "B": B}, "table": table, "total": sum(totals), "any_requests": bool(_query(
                settings.data_dir / "trace.db", "SELECT 1 FROM requests WHERE ts >= ? LIMIT 1", (_iso(first),))),
            "tz": now.astimezone().tzname(), "updated": now.astimezone().strftime("%H:%M:%S")}


def errors(settings, rng, now=None): ##
    """Share of requests with at least one operator report ('Report a problem'), per station and per report type."""
    now = now or datetime.now(timezone.utc)
    first = _buckets(rng, now)[2]
    db, f = settings.data_dir / "trace.db", _iso(first)
    reqs = {r["station_id"]: r["n"] for r in _query(db, "SELECT station_id, COUNT(*) n FROM requests WHERE ts >= ? GROUP BY station_id", (f,))}
    rep = {r["station_id"]: r["n"] for r in _query(db, "SELECT q.station_id, COUNT(DISTINCT q.request_id) n FROM reports r JOIN requests q ON q.request_id = r.request_id "
                                                      "WHERE q.ts >= ? GROUP BY q.station_id", (f,))}
    types = [(r["type"], r["n"]) for r in _query(db, "SELECT r.type, COUNT(*) n FROM reports r JOIN requests q ON q.request_id = r.request_id WHERE q.ts >= ? "
                                                     "GROUP BY r.type ORDER BY n DESC", (f,))]
    total, bad = sum(reqs.values()), sum(rep.values())
    pct = round(100 * bad / total, 1) if total else None
    stations = [{"station": s, "requests": reqs.get(s, 0), "reported": rep.get(s, 0), "pct": round(100 * rep.get(s, 0) / reqs[s], 1) if reqs.get(s) else None}
                for s in _stations(settings, set(reqs) | set(rep))]
    return {"title": RANGES[rng][0], "total": total, "reported": bad, "pct": pct, "ok_pct": round(100 - pct, 1) if pct is not None else None, "types": types,
            "stations": stations, "updated": now.astimezone().strftime("%H:%M:%S")}


def last_problems(settings, n=3):
    out = []
    for r in _query(settings.data_dir / "trace.db", "SELECT id, ts, station_id, type, note, request_id, notify, status FROM reports ORDER BY id DESC LIMIT ?", (n,)):
        note = (r["note"] or "").strip()
        out.append({"time": _utc(r["ts"]).astimezone().strftime("%d %b %H:%M"), "station": r["station_id"], "type": r["type"], "note": note[:140] + ("…" if len(note) > 140 else ""),
                    "request": r["request_id"][:8], "urgent": bool(r["notify"]), "status": r["status"]})
    return out


# ---- stations, models in use, top models (new panels) ----
METRICS_FILE = Path(__file__).resolve().parent.parent / "model_metrics.yaml"   # validation mAP per model version (NOT station data)
LIST_MAX = 5   # the dashboard shows at most this many stations in the lists


def _cfg(settings, key, default):
    try:
        return type(default)((settings.admin or {}).get(key, default))
    except (TypeError, ValueError):
        return default


def _activity(settings):
    """Last time (UTC datetime) each station was heard"""
    rows = _query(settings.data_dir / "trace.db",
                  "SELECT station_id, MAX(ts) ts FROM (SELECT station_id, ts FROM requests UNION ALL SELECT station_id, ts FROM display_events "
                  "UNION ALL SELECT station_id, ts FROM reports UNION ALL SELECT station_id, ts FROM hazard_decisions) GROUP BY station_id")
    seen = {r["station_id"]: _utc(r["ts"]) for r in rows}
    for r in _query(settings.data_dir / "modelsync.db", "SELECT station_id, ts FROM station_state"):   # the 'ready' call every 30 s of a station also counts as activity
        t = _utc(r["ts"])
        if r["station_id"] not in seen or t > seen[r["station_id"]]:
            seen[r["station_id"]] = t
    return seen


def _ago(d):
    """How long ago, short: 5 min ago, 3 h ago, 2 days ago (the date itself is in the tooltip)"""
    m = int(d.total_seconds() // 60)
    if m < 60:
        return f"{max(m, 0)} min ago"
    if m < 24 * 60:
        return f"{m // 60} h ago"
    return "1 day ago" if m < 48 * 60 else f"{m // 1440} days ago"


def _station_order(settings, now):
    """Stations with their status, online first, then the most recently heard (online = activity in the last `admin.online_minutes`, default 10)."""
    now = now or datetime.now(timezone.utc)
    limit = timedelta(minutes=_cfg(settings, "online_minutes", 10))
    seen = _activity(settings)
    out = []
    for s in _stations(settings, set(seen)):
        last = seen.get(s)
        out.append({"station": s, "online": last is not None and now - last <= limit, "last": last,
                    "last_text": last.astimezone().strftime("%d %b %H:%M") if last else None,
                    "ago_min": int((now - last).total_seconds() // 60) if last else None, "ago": _ago(now - last) if last else None})
    out.sort(key=lambda x: (not x["online"], -(x["last"].timestamp() if x["last"] else 0), x["station"]))
    return out, int(limit.total_seconds() // 60)


def stations_status(settings, now=None):
    order, minutes = _station_order(settings, now)
    return {"stations": order, "total": len(order), "more": 0, "online": sum(1 for x in order if x["online"]), "minutes": minutes,
            "updated": (now or datetime.now(timezone.utc)).astimezone().strftime("%H:%M:%S")}


def models_in_use(settings, now=None):
    """The model each station used for its last detection request (the API keeps no other record of what a station runs)."""
    order, _ = _station_order(settings, now)
    last = {r["station_id"]: r for r in _query(settings.data_dir / "trace.db",
            "SELECT station_id, model_name, model_version, model_size, MAX(ts) ts FROM requests GROUP BY station_id")}
    rows, metrics = [], _metrics()
    for x in order:
        r = last.get(x["station"])
        rows.append({"station": x["station"], "online": x["online"], "model": f"{r['model_name']} {r['model_version']}" if r else None, "size": r["model_size"] if r else None,
                     "label": _label(r["model_name"], r["model_version"], metrics) if r else None})
    return {"rows": rows, "more": 0, "updated": (now or datetime.now(timezone.utc)).astimezone().strftime("%H:%M:%S")}


def _metrics():
    try:
        data = yaml.safe_load(METRICS_FILE.read_text()) or {}
        return {(m["name"], str(m["version"])): m for m in data.get("models", [])}
    except (OSError, yaml.YAMLError, KeyError, TypeError):
        return {}


def _pretty(name):
    return "YOLO" + name[4:].split("-")[0] if name.lower().startswith("yolo") else name


def _label(name, version, metrics):
    """Name shown for a model version: 'YOLO26s - W47' (size and ISO week of the model); without a week in model_metrics.yaml only 'YOLO26s'."""
    pretty = _pretty(name)
    m = metrics.get((name, str(version)))
    return f"{pretty} - W{m['week']}" if m and m.get("week") else pretty


def top_models(settings, now=None, limit=2):
    """The two model versions with the best hit rate: of the requests the operator answered (Next; request_id in dataset_log/metadata.csv) the share without a report. Unanswered requests do not count"""
    need = _cfg(settings, "rank_min_requests", 20)
    from fada_server.samples_page import _read_rows
    answered = {r.get("request_id") for r in _read_rows(settings) if r.get("request_id")}
    per = {}
    for r in _query(settings.data_dir / "trace.db", "SELECT request_id, model_name, model_version, EXISTS (SELECT 1 FROM reports r WHERE r.request_id = requests.request_id) AS bad FROM requests"):
        if r["request_id"] in answered:
            k = per.setdefault((r["model_name"], r["model_version"]), {"model_name": r["model_name"], "model_version": r["model_version"], "n": 0, "bad": 0})
            k["n"] += 1
            k["bad"] += 1 if r["bad"] else 0
    rows = list(per.values())
    metrics, ranked, waiting = _metrics(), [], 0
    for r in rows:
        if r["n"] < need:
            waiting += 1
            continue
        acc = round(100 - 100 * r["bad"] / r["n"], 1)
        m = metrics.get((r["model_name"], str(r["model_version"])))
        ranked.append({"model": f"{r['model_name']} {r['model_version']}", "version": str(r["model_version"]), "label": _label(r["model_name"], r["model_version"], metrics), "n": r["n"], "bad": r["bad"], "acc": acc, "err": round(100 - acc, 1),
                       "map50": m.get("map50") if m else None, "map_source": m.get("source") if m else None})
    ranked.sort(key=lambda x: (-x["acc"], -x["n"], x["model"]))
    return {"top": ranked[:limit], "waiting": waiting, "need": need, "updated": (now or datetime.now(timezone.utc)).astimezone().strftime("%H:%M:%S")}


def review_status(settings, now=None, states=None):
    """Three numbers as in 'Samples to review': to do, in CVAT, done"""
    from fada_server import samples_page
    s = samples_page.samples_table(settings)
    tasks = s["reviewed_tasks"]
    st = states(tasks) if (states and tasks) else {}
    done = sum(1 for tid in tasks if st.get(tid))
    incvat, todo = len(tasks) - done, s["matching"]
    total = todo + incvat + done
    pct = lambda n: round(100 * n / total, 1) if total else None
    pct_done, pct_cvat = pct(done), pct(incvat)
    return {"todo": todo, "incvat": incvat, "done": done, "total": total, "pct_done": pct_done, "pct_cvat": pct_cvat, "pct_todo": round(100 - pct_done - pct_cvat, 1) if total else None,
            "updated": (now or datetime.now(timezone.utc)).astimezone().strftime("%H:%M:%S")}


def _when(v):
    if isinstance(v, datetime):
        dt = v
    else:
        try:
            dt = datetime.fromisoformat(str(v).strip())
        except ValueError:
            return None
    return dt.astimezone() if dt.tzinfo is None else dt   # a time without a zone is the local time of the server


def training_queue(settings, now=None):
    """Trainings waiting to run, from the Training page (training.db): the ones scheduled for a time, the ones queued for the GPU,
    and a training plan whose data was confirmed (Confirm) after the last training was launched (not scheduled yet). Soonest first."""
    now = now or datetime.now(timezone.utc)
    db = Path(settings.data_dir) / "training.db"
    rows = _query(db, "SELECT j.id, j.ts, j.size, j.form, j.scheduled_for, (SELECT status FROM job_events e WHERE e.job_id = j.id ORDER BY e.id DESC LIMIT 1) AS status FROM jobs j")
    items, groups = [], {}
    for r in rows:
        if r["status"] not in ("scheduled", "queued"):
            continue
        try:
            group = (json.loads(r["form"] or "{}") or {}).get("cv_group")
        except ValueError:
            group = None
        when = _when(r["scheduled_for"]) if r["scheduled_for"] else None
        if group:   # a cross-validation is one entry, however many folds wait
            g = groups.setdefault(group, {"size": r["size"], "when": when, "n": 0})
            g["n"] += 1
            if when and (g["when"] is None or when < g["when"]):
                g["when"] = when
            continue
        items.append({"label": f"YOLO26{r['size']}", "when": when, "kind": "scheduled" if when else "waiting"})
    for g in groups.values():
        items.append({"label": f"YOLO26{g['size']} - cross-validation ({g['n']} trainings)", "when": g["when"], "kind": "scheduled" if g["when"] else "waiting"})
    last_job = max((r["ts"] for r in rows), default="")
    conf = _query(db, "SELECT MAX(ts) AS ts FROM plan_roles")
    conf_ts = conf[0]["ts"] if conf and conf[0]["ts"] else ""
    if conf_ts and conf_ts >= last_job:   # data confirmed, training not launched yet (same second counts as after)
        items.append({"label": "Next training (data confirmed " + _utc(conf_ts).astimezone().strftime("%d %b %H:%M") + ")", "when": None, "kind": "confirmed"})
    for it in items:
        it["when_text"] = it["when"].astimezone().strftime("%a %d %b %H:%M") if it["when"] else None
        it["overdue"] = bool(it["when"] and it["when"] < now)
        it["note"] = ""
    items.sort(key=lambda x: (x["when"] is None, x["kind"] == "confirmed", x["when"].timestamp() if x["when"] else 0, x["label"]))   # scheduled, then waiting, then confirmed data
    return {"entries": items[:LIST_MAX], "total": len(items), "updated": now.astimezone().strftime("%H:%M:%S")}


# ---- pages ----
def install_dashboard(app, settings, session_of, idle, sketch_page, ready_of=None):
    env = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]), trim_blocks=True, lstrip_blocks=True)

    def reply(name, status=200, **ctx):
        if "user" in ctx:   # full pages: name and avatar for the user menu in the top bar
            from fada_server.admin import profile_of
            ctx["me"] = profile_of(settings.data_dir / "admins.yaml", ctx["user"])
        return HTMLResponse(env.get_template(name).render(**ctx), status_code=status, headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    def rng_of(request):
        r = request.query_params.get("range", "24h")
        return r if r in RANGES else "24h"

    def part_guard(request):   # HTMX refreshes must NOT renew the session (they would keep it alive for ever): touch=False
        s = session_of(request, touch=False)
        if s is None:
            return None, HTMLResponse("", status_code=401, headers={"HX-Redirect": "/admin/login"})
        return s, None

    @app.get("/admin", include_in_schema=False)
    def admin_home(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        rng = rng_of(request)
        return reply("dashboard.html", user=s["user"], csrf=s["csrf"], idle_min=int(idle // 60), nav=nav_for(NAV, settings, s["user"]), active="Dashboard", ranges=RANGES, rng=rng,
                     prod=productivity(settings, rng), err=errors(settings, rng),
                     stn=stations_status(settings), mdl=models_in_use(settings), top=top_models(settings),
                     rev=review_status(settings, states=(lambda tasks: ready_of(s["user"], tasks)) if ready_of else None), que=training_queue(settings))

    @app.get("/admin/part/productivity", include_in_schema=False)
    def part_productivity(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_productivity.html", prod=productivity(settings, rng_of(request)))

    @app.get("/admin/part/errors", include_in_schema=False)
    def part_errors(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_errors.html", err=errors(settings, rng_of(request)))

    @app.get("/admin/part/problems", include_in_schema=False)
    def part_problems(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_problems.html", problems=last_problems(settings))

    @app.get("/admin/part/stations", include_in_schema=False)
    def part_stations(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_stations.html", stn=stations_status(settings))

    @app.get("/admin/part/models", include_in_schema=False)
    def part_models(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_models.html", mdl=models_in_use(settings))

    @app.get("/admin/part/topmodels", include_in_schema=False)
    def part_topmodels(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_topmodels.html", top=top_models(settings))

    @app.get("/admin/part/review", include_in_schema=False)
    def part_review(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_review.html", rev=review_status(settings, states=(lambda tasks: ready_of(s["user"], tasks)) if ready_of else None))

    @app.get("/admin/part/queue", include_in_schema=False)
    def part_queue(request: Request):
        s, deny = part_guard(request)
        return deny or reply("_queue.html", que=training_queue(settings))

    @app.get("/admin/sketch", include_in_schema=False)
    def sketch(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return sketch_page(s)

    @app.get("/admin/images/{name}", include_in_schema=False)
    def images(name: str):
        if name not in IMAGES:
            return HTMLResponse("", status_code=400)
        if not (LOGO_DIR / name).is_file():   # the logo is not in the public repository
            return HTMLResponse("", status_code=404)
        return FileResponse(LOGO_DIR / name, media_type=IMAGES[name], headers={"Cache-Control": "no-cache"})

    @app.get("/admin/static/{name}", include_in_schema=False)
    def static(name: str):
        if name not in STATIC_FILES:
            return HTMLResponse("", status_code=400)
        return FileResponse(WEB / "static" / name, media_type=STATIC_FILES[name], headers={"Cache-Control": "no-cache"})
