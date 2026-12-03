"""'Samples to review' page of the admin site"""
import csv
import io
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response
from PIL import Image, ImageDraw, ImageFont, ImageOps

from fada_server.cvat_client import CvatClient, CvatError

ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,80}$")
PALETTE = ["#00a7be", "#f2b84b", "#6acfe4", "#e58fba", "#4cc38a", "#a99cf2", "#3f7fe0", "#ff6b6b", "#8fa3b8", "#c8d36b"]
FILTERS = {"pending": "Pending", "in_cvat": "In CVAT"}
MAX_ROWS = 200
MAX_EXPORT = 200
CTYPE = {".jpg": "image/jpeg", ".png": "image/png"}


class ExportStore:
    """Append-only record of the exports: one row per sample and export."""

    def __init__(self, path):
        self.path, self.lock = Path(path), threading.Lock()
        with self._c() as c:
            c.executescript("CREATE TABLE IF NOT EXISTS cvat_exports(id INTEGER PRIMARY KEY AUTOINCREMENT, sample TEXT NOT NULL, task_id INTEGER, task_name TEXT, url TEXT, ts TEXT NOT NULL, username TEXT);"
                            "CREATE INDEX IF NOT EXISTS cvat_exports_sample ON cvat_exports(sample);"
                            "CREATE TABLE IF NOT EXISTS training_exports(id INTEGER PRIMARY KEY AUTOINCREMENT, sample TEXT NOT NULL, ts TEXT NOT NULL, username TEXT);"
                            "CREATE TRIGGER IF NOT EXISTS training_exports_no_update BEFORE UPDATE ON training_exports BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS training_exports_no_delete BEFORE DELETE ON training_exports BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TABLE IF NOT EXISTS training_returns(id INTEGER PRIMARY KEY AUTOINCREMENT, sample TEXT NOT NULL, export_id INTEGER NOT NULL, ts TEXT NOT NULL, username TEXT);"
                            "CREATE TRIGGER IF NOT EXISTS training_returns_no_update BEFORE UPDATE ON training_returns BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS training_returns_no_delete BEFORE DELETE ON training_returns BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS cvat_exports_no_update BEFORE UPDATE ON cvat_exports BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "CREATE TRIGGER IF NOT EXISTS cvat_exports_no_delete BEFORE DELETE ON cvat_exports BEGIN SELECT RAISE(ABORT, 'append-only'); END;")

    def _c(self):
        c = sqlite3.connect(self.path, timeout=10)
        return c

    def add(self, samples, task_id, task_name, url, user):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.lock, self._c() as c:
            c.executemany("INSERT INTO cvat_exports(sample, task_id, task_name, url, ts, username) VALUES(?,?,?,?,?,?)", [(s, task_id, task_name, url, ts, user) for s in samples])

    def add_training(self, samples, user):
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.lock, self._c() as c:
            c.executemany("INSERT INTO training_exports(sample, ts, username) VALUES(?,?,?)", [(s, ts, user) for s in samples])

    def training(self):
        """{sample: ts} of the samples exported to the training pool and not returned to review since."""
        with self._c() as c:
            return dict(c.execute("SELECT sample, ts FROM training_exports WHERE id NOT IN (SELECT export_id FROM training_returns) ORDER BY id").fetchall())

    def return_to_review(self, sample, user):
        """The sample leaves the training pool and goes back to the reviewed list (its CVAT export is untouched)"""
        ts = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        with self.lock, self._c() as c:
            row = c.execute("SELECT id FROM training_exports WHERE sample = ? AND id NOT IN (SELECT export_id FROM training_returns) ORDER BY id DESC LIMIT 1", (sample,)).fetchone()
            if row is None:
                return False
            c.execute("INSERT INTO training_returns(sample, export_id, ts, username) VALUES(?,?,?,?)", (sample, row[0], ts, user))
            return True

    def latest(self):
        """{sample: (task_id, task_name, url, ts)} of the latest export of each sample."""
        with self._c() as c:
            rows = c.execute("SELECT sample, task_id, task_name, url, ts FROM cvat_exports ORDER BY id").fetchall()
        return {r[0]: r[1:] for r in rows}


def _read_rows(settings, root="dataset_log"):
    f = settings.data_dir / root / "metadata.csv"
    if not f.exists():
        return []
    with open(f, newline="") as fh:
        return list(csv.DictReader(fh))


def _labels(settings, stem, root="dataset_log"):
    """[(class_name, [(x_norm, y_norm), ...])] of a sample, from its YOLO .txt file"""
    f = settings.data_dir / root / "labels" / (stem + ".txt")
    out = []
    if not f.exists():
        return out
    for line in f.read_text().splitlines():
        p = line.split()
        if len(p) < 7 or not p[0].isdigit() or int(p[0]) >= len(settings.classes):
            continue
        v = list(map(float, p[1:]))
        out.append((settings.classes[int(p[0])], list(zip(v[0::2], v[1::2]))))
    return out


def _view(settings, row, exp, trn=None):
    stem = Path(row["image"]).stem
    e = exp.get(stem)
    trn = trn or {}
    labs = _labels(settings, stem)
    counts = {}
    for c, _ in labs:
        counts[c] = counts.get(c, 0) + 1
    return {"id": stem, "image": row["image"], "time": row.get("capture_datetime", ""), "station": row.get("station_id", ""), "display": row.get("display_id", ""), "stage": row.get("stage", ""),
            "request": row.get("request_id", ""), "model": (row.get("model", "") + " " + row.get("model_version", "")).strip(), "hazard": row.get("hazard_decision", ""),
            "n": len(labs), "counts": counts, "status": "in_training" if stem in trn else "in_cvat" if e else row.get("status", "pending"), "task_id": e[0] if e else None, "task_name": e[1] if e else "", "task_url": e[2] if e else "",
            "exported": e[3].replace("T", " ").rstrip("Z")[:16] if e else ""}


READY_TTL = 60.0   # seconds a "task completed in CVAT" answer is kept (the dashboard asks every 30 s)
_ready_cache = {}


def task_states(settings, token, tasks, client=None):
    """{task_id: True | False | None}: every job of the task completed in CVAT (None: cannot be read)"""
    import time
    cfg = (settings.admin or {}).get("cvat") or {}
    cl = client or CvatClient.from_settings(cfg, token)
    cl.timeout = 5
    out, now = {}, time.time()
    for tid in sorted({t for t in tasks if t}):
        key = (cfg.get("url"), token, tid)
        hit = _ready_cache.get(key)
        if hit and now - hit[0] < READY_TTL:
            out[tid] = hit[1]
            continue
        try:
            out[tid] = cl.task_ready(tid)
        except CvatError:
            out[tid] = None
            for rest in sorted({t for t in tasks if t}):
                out.setdefault(rest, None)
            break
        _ready_cache[key] = (now, out[tid])
    return out


def samples_table(settings, flt=None, request=None):
    """Two lists: samples still to review, and reviewed ones not yet in the training pool"""
    store = ExportStore(settings.data_dir / "samples.db")
    exp, trn = store.latest(), store.training()
    rows = [_view(settings, r, exp, trn) for r in _read_rows(settings)]
    rows.reverse()   # newest first
    match = [r for r in rows if r["status"] == "pending" and (not request or r["request"] == request)]
    done = [r for r in rows if r["status"] == "in_cvat"]
    return {"rows": match[:MAX_ROWS], "total": len(rows), "matching": len(match), "shown": min(len(match), MAX_ROWS), "request": request, "reviewed": done[:MAX_ROWS], "reviewed_total": len(done), "reviewed_tasks": [r["task_id"] for r in done],
            "reviewed_ready": sum(1 for r in done if r["status"] == "in_cvat"), "updated": datetime.now().strftime("%H:%M:%S")}


def pending_ids(settings):
    """Every sample that was neither sent to CVAT nor to training yet (not limited to the rows shown in the table)."""
    store = ExportStore(settings.data_dir / "samples.db")
    exp, trn = store.latest(), store.training()
    return [r["id"] for r in (_view(settings, x, exp, trn) for x in _read_rows(settings)) if r["status"] == "pending"]


def sample_detail(settings, sid):
    store = ExportStore(settings.data_dir / "samples.db")
    exp, trn = store.latest(), store.training()
    for r in _read_rows(settings):
        if Path(r["image"]).stem == sid:
            return _view(settings, r, exp, trn)
    return None


def _color(i):
    return PALETTE[i % len(PALETTE)]


def annotated_jpeg(settings, sid, max_px=1600, root="dataset_log"):
    """The photo with the polygons and class names drawn on it (JPEG bytes), or None"""
    row = next((r for r in _read_rows(settings, root) if Path(r["image"]).stem == sid), None)
    f = settings.data_dir / root / "images" / row["image"] if row else None
    if f is None or not f.exists():
        return None
    im = ImageOps.exif_transpose(Image.open(f)).convert("RGB")
    k = min(1.0, max_px / max(im.size))
    if k < 1:
        im = im.resize((round(im.width * k), round(im.height * k)), Image.LANCZOS)
    w, h = im.size
    over = Image.new("RGBA", im.size, (0, 0, 0, 0))
    d = ImageDraw.Draw(over)
    try:
        font = ImageFont.load_default(size=max(12, w // 60))
    except TypeError:
        font = ImageFont.load_default()
    for cls, pts in _labels(settings, sid, root):
        col = _color(settings.classes.index(cls))
        rgb = tuple(int(col[i:i + 2], 16) for i in (1, 3, 5))
        xy = [(x * w, y * h) for x, y in pts]
        d.polygon(xy, fill=rgb + (70,), outline=rgb + (255,))
        d.line(xy + [xy[0]], fill=rgb + (255,), width=max(2, w // 400))
        d.text((min(x for x, _ in xy) + 3, min(y for _, y in xy) + 2), cls, fill=(255, 255, 255, 255), font=font, stroke_width=2, stroke_fill=(0, 0, 0, 255))
    out = Image.alpha_composite(im.convert("RGBA"), over).convert("RGB")
    b = io.BytesIO()
    out.save(b, "JPEG", quality=88)
    return b.getvalue()


def legend(settings, sid, root="dataset_log"):
    labs = _labels(settings, sid, root)
    return [{"name": c, "color": _color(settings.classes.index(c)), "n": n} for c, n in sorted({c: sum(1 for x, _ in labs if x == c) for c, _ in labs}.items())]


def build_export(settings, sids):
    """Photos and polygons (pixels) of the chosen samples, in the form CvatClient.export wants"""
    by_id = {Path(r["image"]).stem: r for r in _read_rows(settings)}
    out = []
    for sid in sids:
        r = by_id[sid]
        f = settings.data_dir / "dataset_log" / "images" / r["image"]
        raw = f.read_bytes()
        im = Image.open(io.BytesIO(raw))
        fixed = ImageOps.exif_transpose(im)
        name, ctype = r["image"], CTYPE.get(f.suffix.lower(), "application/octet-stream")
        if fixed.size != im.size or (im.getexif().get(0x0112, 1) not in (1, None)):
            b = io.BytesIO()
            fixed.convert("RGB").save(b, "JPEG", quality=98)
            raw, name, ctype = b.getvalue(), Path(r["image"]).stem + ".jpg", "image/jpeg"
        w, h = fixed.size
        out.append({"name": name, "data": raw, "ctype": ctype, "width": w, "height": h, "sid": sid, "shapes": [(c, [(x * w, y * h) for x, y in pts]) for c, pts in _labels(settings, sid)]})
    return out


def export_training(settings, sids, labels=None, status="validated"):
    """Copies the chosen samples (photo, labels, depth, metadata row) to data/training_pool/, the folder the weekly training will read"""
    root = settings.data_dir / "training_pool"
    for d in ("images", "labels", "depth"):
        (root / d).mkdir(parents=True, exist_ok=True)
    by_id = {Path(r["image"]).stem: r for r in _read_rows(settings)}
    src = settings.data_dir / "dataset_log"
    csvf = root / "metadata.csv"
    new = not csvf.exists()
    with open(csvf, "a", newline="") as fh:
        wr = csv.writer(fh)
        for sid in sids:
            r = by_id[sid]
            for sub, name in (("images", r["image"]), ("labels", sid + ".txt"), ("depth", r.get("depth", ""))):
                if sub == "labels" and labels is not None:
                    ids = {n: i for i, n in enumerate(settings.classes)}
                    lines = [f"{ids[c]} " + " ".join(f"{min(max(x, 0), 1):.6f} {min(max(y, 0), 1):.6f}" for x, y in pts) for c, pts in labels[sid]]
                    if not (root / sub / name).exists():
                        (root / sub / name).write_text("\n".join(lines) + ("\n" if lines else ""))
                elif name and (src / sub / name).exists() and not (root / sub / name).exists():
                    (root / sub / name).write_bytes((src / sub / name).read_bytes())
            if new:
                wr.writerow(list(r.keys())); new = False
            wr.writerow([(status if k == "status" else v) for k, v in r.items()])
    return len(sids)


def remove_from_pool(settings, sid):
    """Takes one photo out of data/training_pool/: its image, labels, depth and its row of metadata.csv (the operator's original in dataset_log is untouched)"""
    root = settings.data_dir / "training_pool"
    f = root / "metadata.csv"
    if not f.exists():
        return False
    with open(f, newline="") as fh:
        rd = csv.DictReader(fh); cols, rows = rd.fieldnames, list(rd)
    keep = [r for r in rows if Path(r["image"]).stem != sid]
    gone = [r for r in rows if Path(r["image"]).stem == sid]
    if not gone:
        return False
    for r in gone:
        for sub, name in (("images", r["image"]), ("labels", sid + ".txt"), ("depth", r.get("depth", ""))):
            if name and (root / sub / name).is_file():
                (root / sub / name).unlink()
    with open(f, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols); w.writeheader(); w.writerows(keep)
    return True


def install_sample_pages(app, settings, session_of, ppage, penv, CSP, checked_form, log, ip_of, token_of=None, client=None):
    hdr = {"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}
    store = ExportStore(settings.data_dir / "samples.db")
    cvat_cfg = (settings.admin or {}).get("cvat") or {}
    skip_cvat = bool(((settings.admin or {}).get("samples") or {}).get("skip_cvat"))   # admin.samples.skip_cvat: send pending samples to training without CVAT
    mine = lambda s: (token_of(s["user"]) if token_of else "")
    get_client = lambda s: client or CvatClient.from_settings(cvat_cfg, mine(s))
    flt = lambda r: r.query_params.get("filter") if r.query_params.get("filter") in FILTERS else None
    req = lambda r: r.query_params.get("request") if ID_RE.match(r.query_params.get("request") or "") else None

    def cvat_base(request=None):
        """Where the BROWSER opens CVAT: `public_url` of the config, else `url`"""
        return (cvat_cfg.get("public_url") or cvat_cfg.get("url") or "http://localhost:8080").rstrip("/")

    def ready_states(s, smp):
        """Marks each reviewed sample 'ready' (every job of its CVAT task is completed), not ready, or unknown (CVAT cannot be read)"""
        rows = [r for r in smp["reviewed"] if r["status"] == "in_cvat"]
        err, state, cl = "", {}, get_client(s)
        cl.timeout = 5   # the page must not hang when CVAT is down
        for tid in sorted({r["task_id"] for r in rows}):
            try:
                state[tid] = cl.task_ready(tid)
            except CvatError as e:
                err = str(e)
                break
        for r in rows:
            r["ready"] = state.get(r["task_id"])
        smp["reviewed_ready"] = sum(1 for r in rows if r["ready"])
        return err

    def training_now():
        tr = getattr(app.state, "trainer", None)   # the Training page creates it after this one
        return bool(tr and tr.running())

    def page(s, status=200, **ctx):
        base = cvat_base(ctx.pop("request", None))
        smp = samples_table(settings, ctx.pop("flt", None), ctx.pop("req", None))
        ctx.setdefault("err_state", ready_states(s, smp))
        sid = ctx.pop("open_sid", "") or ""
        win = dict(open_d=sample_detail(settings, sid) if sid and ID_RE.match(sid) else None, legend=legend(settings, sid) if sid and ID_RE.match(sid) else [],
                   win_msg=ctx.pop("win_msg", ""), win_err=ctx.pop("win_err", ""), win_name=ctx.pop("win_name", ""))
        if win["open_d"] is None:
            win["legend"] = []
        win["d"] = win["open_d"]
        win["ready"] = next((r.get("ready") for r in smp["reviewed"] if r["id"] == sid), None) if sid else None   # the task of this sample is completed in CVAT (read just now for the list)
        return ppage("samples.html", s, status, active="Samples to review", smp=smp, cvat_base=base, training_now=training_now(), skip_cvat=skip_cvat, **win, err_state=ctx["err_state"],
                     msg_cvat=ctx.get("msg_cvat", ""), err_cvat=ctx.get("err_cvat", ""), msg_train=ctx.get("msg_train", ""), err_train=ctx.get("err_train", ""), cvat_url=cvat_cfg.get("url") or "http://localhost:8080", cvat_ready=bool(client or CvatClient.from_settings(cvat_cfg, mine(s)).token), name_hint=datetime.now().strftime("review %Y-%m-%d %H:%M"))

    @app.get("/admin/samples", include_in_schema=False)
    def samples_get(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return page(s, flt=flt(request), req=req(request), request=request, open_sid=request.query_params.get("open", ""))

    @app.get("/admin/samples/view/{sid}", include_in_schema=False)   # an old link: the sample is a window of the list now
    def sample_view(sid: str, request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        if not ID_RE.match(sid) or sample_detail(settings, sid) is None:
            return Response("Unknown sample.", status_code=404, headers={"Cache-Control": "no-store"})
        return RedirectResponse(f"/admin/samples?open={sid}", status_code=303)

    @app.get("/admin/part/sample/{sid}", include_in_schema=False)   # HTMX: the window of one sample (photo with its labels, data, export to CVAT)
    def part_sample(sid: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        d = sample_detail(settings, sid) if ID_RE.match(sid) else None
        if d is None:
            return HTMLResponse("", headers=hdr)
        ready = None
        if d["status"] == "in_cvat" and d.get("task_id"):   # is the CVAT task completed? (one short question to CVAT; unknown when it cannot be read)
            try:
                cl = get_client(s); cl.timeout = 5
                ready = bool(cl.task_ready(d["task_id"]))
            except CvatError:
                ready = None
        return HTMLResponse(penv.get_template("_sample.html").render(d=d, ready=ready, legend=legend(settings, sid), csrf=s["csrf"], cvat_base=cvat_base(request), training_now=training_now(), win_msg="", win_err="", win_name="",
                                                                      name_hint=datetime.now().strftime("review %Y-%m-%d %H:%M")), headers=hdr)

    @app.get("/admin/samples/image/{sid}", include_in_schema=False)
    def sample_image(sid: str, request: Request):
        if session_of(request, touch=False) is None:
            return Response(status_code=401)
        data = annotated_jpeg(settings, sid) if ID_RE.match(sid) else None
        if data is None:
            return Response(status_code=404, headers={"Cache-Control": "no-store"})
        return Response(data, media_type="image/jpeg", headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff", "Content-Security-Policy": "default-src 'none'"})

    @app.post("/admin/samples/training", include_in_schema=False)
    async def samples_training(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        ids = [k[2:] for k, v in f.items() if k.startswith("s_") and v and ID_RE.match(k[2:])]
        smp = samples_table(settings)
        err = ready_states(s, smp)
        if err:
            return page(s, 502, request=request, err_train="Cannot check the state in CVAT: " + err, err_state=err)
        ready = {r["id"]: r for r in smp["reviewed"] if r.get("ready")}
        if f.get("all") == "reviewed":
            ids = list(ready)
        ids = [i for i in ids if i in ready]   # only samples whose CVAT task is completed and that are not in the training pool yet
        if not ids:
            return page(s, 400, request=request, err_train="Choose at least one sample that is ready (completed in CVAT) and not in training yet.", err_state=err)
        cl, ann, labels, ignored, ops = get_client(s), {}, {}, 0, 0
        try:
            for sid in ids:
                tid = ready[sid]["task_id"]
                if tid not in ann:
                    ann[tid] = cl.annotations(tid)
                a = ann[tid]
                name = next((n for n in a["frames"] if Path(n).stem == sid), None)
                if name is None:
                    raise CvatError(f"Sample {sid} is not in CVAT task {tid} any more.")
                w, h = a["sizes"][name]
                if not w or not h:
                    raise CvatError(f"CVAT did not give the size of {name}.")
                labels[sid] = [(c, [(x / w, y / h) for x, y in pts]) for c, pts in a["frames"][name]]
                ops += ready[sid]["n"]
            ignored = sum(a["ignored"] for a in ann.values())
        except CvatError as e:
            log.add(s["user"], ip_of(request), f"training_export_failed:{len(ids)}")
            return page(s, 502, request=request, err_train=str(e))
        export_training(settings, ids, labels)
        store.add_training(ids, s["user"])
        log.add(s["user"], ip_of(request), f"training_export:{len(ids)}")
        new = sum(len(v) for v in labels.values())
        return page(s, request=request, msg_train=f"{len(ids)} sample{'s' if len(ids) != 1 else ''} exported to training ({new} polygon{'s' if new != 1 else ''})."
                    + (f" {ignored} shape{'s' if ignored != 1 else ''} in CVAT {'were' if ignored != 1 else 'was'} not polygons and {'were' if ignored != 1 else 'was'} ignored." if ignored else ""))

    @app.post("/admin/samples/direct", include_in_schema=False)
    async def samples_direct(request: Request):
        """Pending samples to the training pool WITHOUT the CVAT review: the labels are the ones the operator made at the station."""
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if not skip_cvat:
            return page(s, 400, request=request, err_train="This option is not enabled.")
        pending = pending_ids(settings)
        ids = pending if f.get("all") == "pending" else [k[2:] for k, v in f.items() if k.startswith("s_") and v and ID_RE.match(k[2:])]
        ids = [i for i in ids if i in set(pending)]
        if not ids:
            return page(s, 400, request=request, err_train="Choose at least one pending sample.")
        if len(ids) > 5 * MAX_EXPORT:
            return page(s, 400, request=request, err_train=f"Send at most {5 * MAX_EXPORT} samples at a time.")
        export_training(settings, ids, None, "validated_without_review")
        store.add_training(ids, s["user"])
        log.add(s["user"], ip_of(request), f"training_export_direct:{len(ids)}")
        return page(s, request=request, msg_train=f"{len(ids)} sample{'s' if len(ids) != 1 else ''} sent to training WITHOUT the CVAT review (the labels are the operator's).")

    @app.post("/admin/samples/export", include_in_schema=False)
    async def samples_export(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        back = f.get("back", "")
        ids = [k[2:] for k, v in f.items() if k.startswith("s_") and v and ID_RE.match(k[2:])]
        if f.get("all") == "pending":   # the "export all pending" button
            ids = [r["id"] for r in samples_table(settings, "pending")["rows"]]
        show = (lambda st, **c: page(s, st, request=request, open_sid=back, win_msg=c.get("msg_cvat", ""), win_err=c.get("err_cvat", ""), win_name=f.get("name", ""))) if back else \
               (lambda st, **c: page(s, st, request=request, **c))
        known = {Path(r["image"]).stem for r in _read_rows(settings)}
        ids = [i for i in ids if i in known]
        if not ids:
            return show(400, err_cvat="Choose at least one sample.")
        if len(ids) > MAX_EXPORT:
            return show(400, err_cvat=f"Export at most {MAX_EXPORT} samples at a time.")
        done = store.latest()
        again = [i for i in ids if i in done]
        if again:
            return show(400, err_cvat=f"{len(again)} of the chosen samples are already in CVAT (task {done[again[0]][0]}): leave them out.")
        name = (f.get("name") or "").strip() or datetime.now().strftime("review %Y-%m-%d %H:%M")
        if len(name) > 100:
            return show(400, err_cvat="The task name is too long (100 characters at most).")
        try:
            res = get_client(s).export(name, build_export(settings, ids), list(settings.classes))
        except CvatError as e:
            log.add(s["user"], ip_of(request), f"cvat_export_failed:{len(ids)}")
            return show(502, err_cvat=str(e))
        store.add(ids, res["task_id"], name, res["url"], s["user"])
        log.add(s["user"], ip_of(request), f"cvat_export:{name}:{len(ids)}:task {res['task_id']}")
        return show(200, msg_cvat=f"{len(ids)} sample{'s' if len(ids) != 1 else ''} exported to CVAT as task {res['task_id']} ('{name}') with {res['shapes']} polygons.")
