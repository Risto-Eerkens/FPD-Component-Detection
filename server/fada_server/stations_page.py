"""Data for the Stations page of the admin site (read-only queries on trace.db, same helpers as the dashboard). One row per station"""
import re
from datetime import datetime, timezone

from fada_common.auth import load_stations
from fada_server.dashboard import RANGES, _buckets, _iso, _label, _metrics, _query, _station_order, _utc

PAGE_SIZE = 50   # rows per page


def _count(settings, sql, since):
    return {r["station_id"]: r["n"] for r in _query(settings.data_dir / "trace.db", sql, (since,))}


def stations_table(settings, rng="24h", page=1, now=None):
    now = now or datetime.now(timezone.utc)
    rng = rng if rng in RANGES else "24h"
    since = _iso(_buckets(rng, now)[2])
    order, minutes = _station_order(settings, now)
    revoked = {k for k, v in load_stations(settings.stations_file).items() if (v or {}).get("revoked")}
    displays = _count(settings, "SELECT station_id, COUNT(*) n FROM display_events WHERE ts >= ? GROUP BY station_id", since)
    requests = _count(settings, "SELECT station_id, COUNT(*) n FROM requests WHERE ts >= ? GROUP BY station_id", since)
    reports = _count(settings, "SELECT station_id, COUNT(*) n FROM reports WHERE ts >= ? GROUP BY station_id", since)
    alerts = _count(settings, "SELECT station_id, COUNT(*) n FROM requests WHERE ts >= ? AND hazard_present = 1 GROUP BY station_id", since)
    dec = {d: _count(settings, "SELECT station_id, COUNT(*) n FROM hazard_decisions WHERE ts >= ? AND decision = '" + d + "' GROUP BY station_id", since)
           for d in ("confirmed", "confirmed_not_accessible", "false_alarm")}
    last = {r["station_id"]: r for r in _query(settings.data_dir / "trace.db",
            "SELECT station_id, model_name, model_version, MAX(ts) ts FROM requests GROUP BY station_id")}
    metrics = _metrics()
    rows = []
    for x in order:
        s, m = x["station"], last.get(x["station"])
        rows.append({**x, "revoked": s in revoked, "model": _label(m["model_name"], m["model_version"], metrics) if m else None,
                     "displays": displays.get(s, 0), "requests": requests.get(s, 0), "reports": reports.get(s, 0), "alerts": alerts.get(s, 0),
                     "confirmed": dec["confirmed"].get(s, 0), "not_accessible": dec["confirmed_not_accessible"].get(s, 0), "false_alarm": dec["false_alarm"].get(s, 0)})
    rows.sort(key=lambda r: r["station"])   # stable order by name
    pages = max(1, -(-len(rows) // PAGE_SIZE))
    page = min(max(page, 1), pages)
    return {"rows": rows[(page - 1) * PAGE_SIZE:page * PAGE_SIZE], "total": len(rows), "page": page, "pages": pages, "rng": rng, "title": RANGES[rng][0], "minutes": minutes,
            "online": sum(1 for r in rows if r["online"] and not r["revoked"]), "updated": now.astimezone().strftime("%H:%M:%S"),
            "active": [r["station"] for r in rows if not r["revoked"]]}


def active_stations(settings):
    return sorted(k for k, v in load_stations(settings.stations_file).items() if not (v or {}).get("revoked"))


def _now_utc():
    return datetime.now(timezone.utc)


def model_history(settings, limit=PAGE_SIZE):
    """Per active station: the model it runs now, the one before it and the state of the orders"""
    from fada_common.modelsync import OPEN, ModelSync
    sync = ModelSync(settings.data_dir, settings.stations_file)
    sync.expire_all()
    order, _ = _station_order(settings, None)
    active = set(active_stations(settings))
    rows = _query(settings.data_dir / "trace.db", "SELECT station_id, model_name, model_version, model_size, MAX(ts) last FROM requests GROUP BY station_id, model_name, model_version, model_size")
    per = {}
    for r in rows:
        per.setdefault(r["station_id"], []).append(r)
    metrics, versions, out = _metrics(), sync.store.versions(), []
    lab = lambda name, ver: f"{_label(name, ver, metrics)} ({ver})"   # the version too: a roll-back needs to tell two versions apart
    for x in sorted(order, key=lambda x: x["station"]):   # stable order by name (the table is refreshed every 15 s and must not shuffle)
        sid = x["station"]
        if sid not in active:
            continue
        used = sorted(per.get(sid, []), key=lambda r: r["last"], reverse=True)
        st = sync.state(sid)
        held = sync.models_of(sid)   # {size: model} when the station reports its two models
        seen = [{"last": r["last"], "model_name": r["model_name"], "model_version": r["model_version"], "size": r["model_size"]} for r in used]   # versions seen in detection requests ...
        seen += [{"last": ts, "model_name": n, "model_version": v, "size": z} for ts, n, v, z in sync.finished_versions(sid)]
        seen.sort(key=lambda r: r["last"], reverse=True)
        currents, previous = [], {}   # one entry per size (or a single one for a station that reports only what it runs)
        for z in [z for z in ("s", "x") if z in held] or [None]:
            if z:
                now_m = (held[z].get("name"), held[z].get("version"))
            elif st and st["model_version"]:
                now_m = (st["model_name"], st["model_version"])
            else:
                now_m = (used[0]["model_name"], used[0]["model_version"]) if used else None
            if now_m:
                currents.append({"size": z, "label": lab(*now_m)})
            p = next((r for r in seen if (z is None or r["size"] == z) and (not now_m or r["model_version"] != now_m[1])), None)
            if p:
                previous[z] = p
        prev = [{"size": z, "version": p["model_version"], "label": lab(p["model_name"], p["model_version"]), "stored": any(v["version"] == p["model_version"] and z in (None, v["size"]) for v in versions)} for z, p in previous.items()]
        cmds = sync.latest_per_size(sid)
        busy_sizes = {c["size"] for c in cmds if c["status"] in OPEN}
        busy = bool(busy_sizes)
        paused = bool(x["online"] and st and not st["ready"] and (_now_utc() - _utc(st["ts"])).total_seconds() < 120)   # online but the station itself said "not ready" in its last call (busy working)
        back = [p for p in prev if p["stored"]]
        out.append({"station": sid, "online": x["online"], "paused": paused, "schedule_only": not x["online"], "slug": re.sub(r"[^A-Za-z0-9_-]", "_", sid),
                    "current": " | ".join(c["label"] for c in currents) or None, "currents": currents,
                    "previous": " | ".join(p["label"] for p in prev) or None, "previous_list": prev,
                    "previous_version": prev[-1]["version"] if prev else None, "rollback_to": back,
                    "commands": [{"id": c["id"], "action": c["action"], "status": c["status"], "version": c["version"], "size": c["size"], "detail": c["detail"], "when": c["ts_update"],
                                  "scheduled": _utc(c["scheduled_for"]).astimezone().strftime("%d %b %H:%M") if c["scheduled_for"] else None,
                                  "label": {"pending": "postponed" if c["refusals"] else "waiting for the FPD to end" if paused and c["action"] == "install" else "pending",
                                            "sent": "waiting for approval"}.get(c["status"], c["status"]),
                                  "open": c["status"] in OPEN, "cancel": c["status"] in ("pending", "sent")} for c in cmds],
                    "busy_sizes": busy_sizes, "can_send": not busy and bool(versions), "can_rollback": not busy and bool(back),
                    "offline_note": "" if x["online"] else "The station is offline: set a time in 'Send at' (it gets the order when it is back and ready).",
                    "why_send": "" if not busy and versions else ("an order is in progress" if busy else "the model store is empty"),
                    "why_rollback": "" if not busy and back else ("an order is in progress" if busy else "no previous model known" if not prev else "the previous version is not in the model store")})
    by_age = sorted(versions, key=lambda v: (sync.store.path(v["version"], v["size"]).stat().st_mtime, v["version"]), reverse=True)   # newest first: preselected in the dialogs
    choices = [(z, title, [v for v in by_age if v["size"] == z]) for z, title in (("s", "Small model (s)"), ("x", "Large model (x)"))]
    return {"rows": out[:limit], "more": max(len(out) - limit, 0), "versions": versions, "choices": choices}
