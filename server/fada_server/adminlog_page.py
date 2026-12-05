"""Admin log page: what the administrators did on the admin site (read only)"""
from datetime import datetime, timedelta, timezone

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

PERIODS = {"24h": ("Last 24 hours", timedelta(hours=24)), "7d": ("Last 7 days", timedelta(days=7)), "30d": ("Last 30 days", timedelta(days=30))}
TYPES = {"": "All types", "account": "Account & security", "training": "Training", "models": "Models", "samples": "Samples", "stations": "Stations", "other": "Other"}
SHOW_ROWS = 100
FETCH_ROWS = 3000

# event code (before the first colon) -> (type, text, risky)
KNOWN = {
    "login_ok": ("account", "Signed in", False), "login_ok_2fa": ("account", "Signed in with 2FA", False), "login_failed": ("account", "Failed sign-in", True),
    "login_blocked": ("account", "Sign-in blocked (too many attempts)", True), "logout": ("account", "Signed out", False),
    "2fa_enabled": ("account", "2FA turned on", False), "2fa_disabled": ("account", "2FA turned off", True),
    "password_changed": ("account", "Password changed", True), "password_change_blocked": ("account", "Password change blocked", True), "profile_changed": ("account", "Profile changed", False),
    "cvat_token_saved": ("account", "CVAT token saved", True), "cvat_token_removed": ("account", "CVAT token removed", True), "cvat_token_blocked": ("account", "CVAT token change blocked", True),
    "cvat_export": ("samples", "Samples sent to CVAT", False), "cvat_export_failed": ("samples", "Sending samples to CVAT failed", False),
    "training_export": ("samples", "Samples sent to training", False), "training_export_direct": ("samples", "Samples sent to training without CVAT", False), "training_export_failed": ("samples", "Sending samples to training failed", False),
    "training_return": ("samples", "Sample returned to review", False), "training_photos_add": ("training", "New photos added to the next training", False), "training_photos_remove": ("training", "New photos removed from the next training", False),
    "training_data_confirmed": ("training", "Training plan confirmed", False), "training_started": ("training", "Training started", False),
    "training_scheduled": ("training", "Training scheduled", False), "training_cancelled": ("training", "Training cancelled", False),
    "cross_validation_started": ("training", "Cross-validation started", False), "cross_validation_scheduled": ("training", "Cross-validation scheduled", False), "cross_validation_cancelled": ("training", "Cross-validation cancelled", False),
    "training_approved": ("models", "Model approved", False), "training_approved_anyway": ("models", "Model approved without the gates", True), "training_approve_anyway_blocked": ("models", "Approval without the gates blocked", True), "training_registered": ("models", "Training registered by hand", False), "training_log_added": ("models", "Training added from a log", False),
    "root_created": ("account", "First start: root account created", True),
    "station_added": ("stations", "Station added", True),
    "user_created": ("account", "Admin account created", True), "user_revoked": ("account", "Admin account revoked", True), "user_restored": ("account", "Admin account restored", True),
    "user_password_reset": ("account", "Admin password reset", True), "user_action_blocked": ("account", "Account action blocked", True),
    "sam_install_started": ("training", "SAM installation started", True), "sam_install_done": ("training", "SAM installed in CVAT", False), "sam_install_failed": ("training", "SAM installation failed", True),
    "sam_model_set": ("training", "SAM model chosen", True),
    "sam_gpu_set": ("training", "GPU reserved for SAM changed", True),
    "base_dataset_imported": ("training", "Base dataset imported", True), "base_dataset_import_failed": ("training", "Base dataset import refused", True),
    "model_weights_deleted": ("models", "Model weights deleted", True),
    "model_install": ("models", "Model sent to a station", False), "model_rollback": ("models", "Rollback sent to a station", False), "model_cancel": ("models", "Model order cancelled", False),
    "sys_training_running": ("training", "Training running", False), "sys_training_finished": ("training", "Training finished", False), "sys_training_failed": ("training", "Training failed", True),
    "sys_training_cancelled": ("training", "Training stopped", False), "sys_model_active": ("models", "Station switched to the model", False), "sys_model_failed": ("models", "Station could not install the model", True),
    "station_revoked": ("stations", "Station revoked", True), "revoke_blocked": ("stations", "Revoking a station blocked", True),
}


def describe(event):
    """(type, text, details, result, risky) of an event code. Unknown codes are shown as they are (type Other)."""
    head, _, rest = (event or "").partition(":")
    kind, text, risky = KNOWN.get(head, ("other", head.replace("_", " ").capitalize() or "-", head.endswith("_blocked")))
    result = "blocked" if head.endswith("_blocked") or head == "login_blocked" else ("failed" if head.endswith("_failed") else "ok")
    if head == "cvat_export":   # name:count:task N
        bits = rest.split(":")
        rest = f"{bits[0]}, {bits[1]} photos, {bits[2]}" if len(bits) == 3 else rest
    elif head in ("training_export", "training_export_direct", "training_export_failed", "cvat_export_failed", "training_photos_add", "training_photos_remove") and rest.isdigit():
        rest = f"{rest} photo{'s' if rest != '1' else ''}"
    elif head == "login_failed":
        rest = rest.replace("_", " ")
    return kind, text, rest, result, risky or result != "ok"


def _local(ts):
    try:
        return datetime.strptime(ts, "%Y-%m-%dT%H:%M:%SZ").replace(tzinfo=timezone.utc).astimezone().strftime("%Y-%m-%d %H:%M:%S")
    except (TypeError, ValueError):
        return ts or ""


def system_events(settings, since):
    """What the server did by itself, from the append-only training and model-order tables"""
    from fada_server.dashboard import _query
    out = []
    w, a = (" AND e.ts >= ?", (since,)) if since else ("", ())
    for r in _query(settings.data_dir / "training.db", "SELECT e.job_id, e.ts, e.status, e.detail FROM job_events e WHERE e.status IN ('running', 'finished', 'failed', 'cancelled')" + w, a):
        det = (r["detail"] or "").replace("\n", " ").strip()
        out.append((r["ts"], "system", "", f"sys_training_{'running' if r['status'] == 'running' else r['status']}:job {r['job_id']}" + (f", {det[:110]}" if r["status"] in ("finished", "failed") and det else "")))
    for r in _query(settings.data_dir / "modelsync.db", "SELECT e.ts, e.status, e.detail, c.station_id, c.version FROM command_events e JOIN commands c ON c.id = e.command_id WHERE e.status IN ('active', 'failed')" + w, a):
        out.append((r["ts"], "system", "", f"sys_model_{r['status']}:{r['station_id']}, {r['version']}" + (f", {(r['detail'] or '')[:100]}" if r["status"] == "failed" and r["detail"] else "")))
    return out


def log_view(log, period, user, kind, now=None, settings=None):
    """The rows to show: newest first, at most SHOW_ROWS, with how many matched; and the list of users for the filter."""
    now = now or datetime.now(timezone.utc)
    delta = PERIODS[period][1]
    since = (now - delta).strftime("%Y-%m-%dT%H:%M:%SZ") if delta else None
    rows, users = log.search(since, user or None, FETCH_ROWS)
    if settings is not None and (not user or user == "system"):   # the events of the server itself
        floor = (now - timedelta(days=log.retention)).strftime("%Y-%m-%dT%H:%M:%SZ") if log.retention else None
        extra = system_events(settings, max(since or "", floor or "") or None)
        rows = sorted(list(rows) + extra, key=lambda r: r[0], reverse=True)[:FETCH_ROWS]
        users = sorted(set(users) | {"system"})
    out = []
    for ts, name, ip, event in rows:
        k, text, details, result, risky = describe(event)
        if kind and k != kind:
            continue
        out.append({"time": _local(ts), "user": name or "(unknown)", "ip": ip or "-", "text": text, "details": details, "result": result, "risky": risky, "kind": TYPES[k] if k in TYPES else "Other"})
    return {"rows": out[:SHOW_ROWS], "total": len(out), "users": users, "period": period, "user": user or "", "kind": kind or "", "updated": datetime.now().strftime("%H:%M:%S"), "retention": log.retention}


def install_adminlog_pages(app, settings, session_of, ppage, penv, CSP, log):
    hdr = {"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"}

    def args(request):
        q = request.query_params
        p = q.get("range", "7d")
        k = q.get("type", "")
        return (p if p in PERIODS else "7d"), (q.get("user") or "")[:60], (k if k in TYPES else "")

    @app.get("/admin/log", include_in_schema=False)
    def adminlog_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return ppage("adminlog.html", s, active="Admin log", periods=PERIODS, types=TYPES, view=log_view(log, *args(request), settings=settings))

    @app.get("/admin/part/adminlog", include_in_schema=False)   # HTMX: every 30 s and when a filter changes
    def part_adminlog(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return HTMLResponse(penv.get_template("_adminlog.html").render(view=log_view(log, *args(request), settings=settings)), headers=hdr)
