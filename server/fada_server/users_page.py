"""Users page (root only): create admins or stations (a station gets a token), revoke or restore them, reset a password"""
import re
from datetime import datetime

from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

from fada_common.auth import add_station, load_stations
from fada_server import netinfo
from fada_common.station_files import new_station_file
from fada_server.notifications import suggest_name
from fada_server.roles import is_root

from fada_common.names import NAME_RE   # a station name (shared with fada_common/central_link.py)


def install_users_pages(app, settings, penv, CSP, MIN_PASSWORD, session_of, ppage, checked_form, password_ok, log, ip_of, sessions, lock, admins_file, set_admin, load_admins, save_admins):
    def rows():
        out = []
        for name, a in sorted(load_admins(admins_file).items()):
            out.append({"name": name, "role": "root" if a.get("role") == "root" else "admin", "totp": bool(a.get("totp_secret")), "disabled": bool(a.get("disabled")), "temp": bool(a.get("must_change"))})
        return out

    def view(s, status=200, msg="", err="", where="users", role="admin", req=None, name_value="", station_file="", file_name=""):
        return ppage("users.html", s, status, active="Users", station_file=station_file, file_name=file_name, users=rows(), msg=msg, err=err, where=where, role=role, req=req, name_value=name_value, updated=datetime.now().strftime("%H:%M:%S"))

    def server_url(request):
        """The address a station can reach this server at: the one the administrator used, or the local network address when they sit at the server itself."""
        if request.url.hostname not in ("127.0.0.1", "localhost", "::1"):
            return f"{request.url.scheme}://{request.url.netloc}"
        return netinfo.addresses("0.0.0.0", request.url.port or 8000, request.url.scheme)[0][1]

    def certificate(request):
        """The public certificate of this server for the token file (HTTPS only)."""
        f = settings.data_dir / "tls" / "cert.pem"
        return f.read_text() if request.url.scheme == "https" and f.exists() else None

    def only_root(s):
        return None if is_root(settings, s["user"]) else Response("Only a root can use this page.", status_code=403)

    def end_sessions(name):
        with lock:
            for k in [k for k, v in sessions.items() if v["user"] == name]:
                sessions.pop(k)

    @app.get("/admin/users", include_in_schema=False)
    def users_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        nid = request.query_params.get("request", "")   # "Generate" in a notification
        notes = getattr(app.state, "notifications", None)
        req = notes.get(int(nid)) if (notes and nid.isdigit()) else None
        return only_root(s) or (view(s, role="station", req=req, name_value=suggest_name(req["pc"])) if req and not req["done"] else view(s))

    @app.get("/admin/part/userreset/{name}", include_in_schema=False)   # the window of "Reset password" (HTMX)
    def part_userreset(name: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        a = load_admins(admins_file).get(name)
        if not is_root(settings, s["user"]) or a is None or name == s["user"]:
            return Response("")
        return HTMLResponse(penv.get_template("_userreset.html").render(name=name, csrf=s["csrf"], min_len=MIN_PASSWORD), headers={"Content-Security-Policy": CSP})

    @app.get("/admin/part/userrevoke/{name}", include_in_schema=False)   # the window of "Revoke" (HTMX)
    def part_userrevoke(name: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        a = load_admins(admins_file).get(name)
        if not is_root(settings, s["user"]) or a is None or name == s["user"] or a.get("disabled"):
            return Response("")
        return HTMLResponse(penv.get_template("_userrevoke.html").render(name=name, csrf=s["csrf"]), headers={"Content-Security-Policy": CSP})

    @app.get("/admin/part/userrestore/{name}", include_in_schema=False)   # the window of "Restore" (HTMX)
    def part_userrestore(name: str, request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        a = load_admins(admins_file).get(name)
        if not is_root(settings, s["user"]) or a is None or not a.get("disabled"):
            return Response("")
        return HTMLResponse(penv.get_template("_userrestore.html").render(name=name, csrf=s["csrf"]), headers={"Content-Security-Policy": CSP})

    @app.post("/admin/users/create", include_in_schema=False)
    async def users_create(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if not is_root(settings, s["user"]):
            log.add(s["user"], ip_of(request), "user_action_blocked")
            return Response("Only a root can use this page.", status_code=403)
        err = password_ok(request, s, f, "user_action")
        if err:
            return view(s, 429 if err.startswith("Too many") else 400, err=err, where="create", role=f.get("role", "admin"))
        raw, role = f.get("name", "").strip(), f.get("role", "admin")
        name = re.sub(r"\s+", "-", raw.lower())   # "Posto 04" is taken as posto-04
        if not NAME_RE.match(name):
            return view(s, 400, err=f"\"{raw[:40]}\" is not a valid name: use 2 to 32 characters, lower-case letters, digits, - and _ (no dots or other symbols).", where="create", role=f.get("role", "admin"), name_value=raw[:40])
        if role == "station":   # not an account: a station gets a one-time token file
            old = load_stations(settings.stations_file).get(name)
            if old is not None and not old.get("revoked"):   # a revoked station can be made again (new token and file)
                return view(s, 400, err=f"The station {name} already exists.", where="create", role=f.get("role", "admin"))
            add_station(settings.stations_file, name)
            log.add(s["user"], ip_of(request), f"station_added:{name}")
            notes, nid = getattr(app.state, "notifications", None), f.get("nid", "")
            if notes and nid.isdigit() and notes.get(int(nid)):
                notes.mark_done(int(nid), name, s["user"])   # the request this station was made for is answered
            return view(s, msg=f"Station {name} added. Download its token file now.", where="create", role=f.get("role", "admin"),
                        station_file=new_station_file(settings.stations_file, name, server_url(request), certificate(request)), file_name=f"{name}.fada")
        if name in load_admins(admins_file):
            return view(s, 400, err=f"{name} already exists.", where="create", role=f.get("role", "admin"))
        try:
            set_admin(admins_file, name, f.get("temp", ""), None, role=role if role in ("admin", "root") else "admin", temp=True)
        except ValueError as e:
            return view(s, 400, err=str(e), where="create", role=f.get("role", "admin"))
        log.add(s["user"], ip_of(request), f"user_created:{name}:{role}")
        return view(s, msg=f"{name} created with a temporary password: it must be changed at the first sign-in.", where="create", role=f.get("role", "admin"))

    @app.post("/admin/users/act", include_in_schema=False)
    async def users_act(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        me = s["user"]
        if not is_root(settings, me):
            log.add(me, ip_of(request), "user_action_blocked")
            return Response("Only a root can use this page.", status_code=403)
        err = password_ok(request, s, f, "user_action")
        if err:
            return view(s, 429 if err.startswith("Too many") else 400, err=err)
        what, _, name = f.get("act", "").partition(":")
        admins = load_admins(admins_file)
        a = admins.get(name)
        if a is None or what not in ("revoke", "restore", "reset"):
            return view(s, 400, err="Unknown account or action.")
        if what == "revoke":
            if f.get("confirm", "") != "CONFIRM":
                return view(s, 400, err="To revoke an account, type CONFIRM in capital letters.")
            roots = [n for n, x in admins.items() if x.get("role") == "root" and not x.get("disabled")]
            if name == me:
                return view(s, 400, err="You cannot revoke your own account.")
            if a.get("role") == "root" and roots == [name]:
                return view(s, 400, err="This is the last root: it cannot be revoked.")
            a["disabled"] = True
            save_admins(admins_file, admins)
            end_sessions(name)
            log.add(me, ip_of(request), f"user_revoked:{name}")
            return view(s, msg=f"{name} revoked: signed out and cannot sign in. The account is kept; you can restore it.")
        if what == "restore":
            a.pop("disabled", None)
            save_admins(admins_file, admins)
            log.add(me, ip_of(request), f"user_restored:{name}")
            return view(s, msg=f"{name} restored.")
        try:   # reset
            set_admin(admins_file, name, f.get("temp", ""), None, temp=True)
        except ValueError as e:
            return view(s, 400, err=str(e))
        end_sessions(name)
        log.add(me, ip_of(request), f"user_password_reset:{name}")
        return view(s, msg=f"Password of {name} reset to the temporary one: it must be changed at the next sign-in. Its sessions ended.")
