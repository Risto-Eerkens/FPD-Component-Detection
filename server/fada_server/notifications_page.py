"""Notifications on the admin site (the bell in the top bar) and the route a station without a token uses to say it needs one"""
from fastapi import Request
from fastapi.responses import HTMLResponse, JSONResponse, Response

from fada_server.notifications import Notifications, clean_pc
from fada_server.roles import is_root


def install_notification_pages(app, settings, penv, CSP, session_of, checked_form, ip_of):
    store = Notifications(settings.data_dir / "notifications.db")
    app.state.notifications = store
    hdr = {"Content-Security-Policy": CSP, "Cache-Control": "no-store"}

    def window(s):
        return HTMLResponse(penv.get_template("_notifications.html").render(items=store.items(s["user"]), csrf=s["csrf"], root=is_root(settings, s["user"])), headers=hdr)

    @app.post("/v1/station/token-request", include_in_schema=False)
    async def token_request(request: Request):
        try:
            body = await request.json()
        except ValueError:
            body = None
        pc = clean_pc(body.get("pc")) if isinstance(body, dict) else ""   # optional: the name of the PC, only to help the administrator find it
        return JSONResponse({"status": store.add_token_request(pc, ip_of(request))})

    @app.get("/admin/part/notifbadge", include_in_schema=False)
    def part_badge(request: Request):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return HTMLResponse(penv.get_template("_notifbell.html").render(n=store.unread(s["user"])), headers=hdr)

    @app.get("/admin/part/notifications", include_in_schema=False)
    def part_notifications(request: Request, close: int = 0):
        s = session_of(request, touch=False)
        if s is None:
            return Response(status_code=401, headers={"HX-Redirect": "/admin/login"})
        return Response("") if close else window(s)

    @app.post("/admin/notifications/read", include_in_schema=False)
    async def notifications_read(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        store.mark_read(s["user"])
        r = window(s)
        r.headers["HX-Trigger"] = "notif-changed"   # the bell refreshes its number
        return r
