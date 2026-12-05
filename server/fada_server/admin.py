"""Admin login (D11): ONE admin level, separate from the station tokens (D25). Not a certified security product"""
import base64
import hashlib
import hmac
import html
import secrets
import sqlite3
import struct
import threading
import time
from datetime import datetime, timedelta, timezone
from pathlib import Path
from urllib.parse import parse_qs

import yaml
from fada_server.roles import is_root, nav_for
from fastapi import Request
from fastapi.responses import HTMLResponse, RedirectResponse, Response

COOKIE = "fpd_admin"
MIN_PASSWORD = 10


class GoToProfile(Exception):
    """Raised for a session with a temporary password: the handler sends the browser to the profile page."""
MUST_CHANGE_OK = ("/admin/profile", "/admin/password", "/admin/logout", "/admin/part/samgpu", "/admin/part/notifbadge", "/admin/part/keepalive", "/admin/images", "/admin/static")
_SCRYPT = dict(n=2 ** 14, r=8, p=1, dklen=32)


# ---- passwords ----
def hash_password(password):
    salt = secrets.token_bytes(16)
    h = hashlib.scrypt(password.encode(), salt=salt, **_SCRYPT)
    return "scrypt$" + base64.b64encode(salt).decode() + "$" + base64.b64encode(h).decode()


def check_password(password, stored):
    try:
        _, salt, h = stored.split("$")
        got = hashlib.scrypt(password.encode(), salt=base64.b64decode(salt), **_SCRYPT)
        return hmac.compare_digest(got, base64.b64decode(h))
    except Exception:
        return False


DUMMY = hash_password("not-a-real-password")   # unknown users cost the same time as known ones


# ---- TOTP (RFC 6238: HMAC-SHA1, 30 s, 6 digits) ----
def new_totp_secret():
    return base64.b32encode(secrets.token_bytes(20)).decode().rstrip("=")


def totp_at(secret, counter):
    key = base64.b32decode(secret + "=" * (-len(secret) % 8))
    d = hmac.new(key, struct.pack(">Q", counter), hashlib.sha1).digest()
    o = d[-1] & 15
    return f"{(struct.unpack('>I', d[o:o + 4])[0] & 0x7FFFFFFF) % 10 ** 6:06d}"


def totp_counter_ok(secret, code, now=None, last_used=-1):
    """Return the time-step counter the code belongs to (this one and the one before/after are accepted) or None. A step already used is refused."""
    c = int((now if now is not None else time.time()) // 30)
    code = (code or "").strip().replace(" ", "")
    for k in (c - 1, c, c + 1):
        if k > last_used and hmac.compare_digest(totp_at(secret, k), code):
            return k
    return None


def totp_uri(name, secret, issuer="FPD disassembly"):
    return f"otpauth://totp/{issuer.replace(' ', '%20')}:{name}?secret={secret}&issuer={issuer.replace(' ', '%20')}&digits=6&period=30"


# ---- admins file ----
def load_admins(path):
    path = Path(path)
    return (yaml.safe_load(path.read_text()) or {}).get("admins", {}) if path.exists() else {}


def save_admins(path, admins):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(yaml.safe_dump({"admins": admins}))
    path.chmod(0o600)   # holds the password hashes and the TOTP secrets


def set_admin(path, name, password=None, totp=None, role=None, temp=False):
    """password: new password (None = keep). totp: True = new secret, False = remove 2FA, None = keep. Returns the TOTP secret when one was created."""
    admins = load_admins(path)
    a = admins.get(name, {})
    if password is not None:
        if len(password) < MIN_PASSWORD:
            raise ValueError(f"the password needs at least {MIN_PASSWORD} characters")
        a["password"] = hash_password(password)
        a.pop("must_change", None)
        if temp:
            a["must_change"] = True   # a temporary password: it must be changed at the first sign-in
    if role is not None:
        if role not in ("admin", "root"):
            raise ValueError("the role is admin or root")
        a["role"] = role
    if "password" not in a:
        raise ValueError("a new admin needs a password")
    secret = None
    if totp is True:
        secret = a["totp_secret"] = new_totp_secret(); a["totp_last"] = -1
    elif totp is False:
        a.pop("totp_secret", None); a.pop("totp_last", None)
    admins[name] = a
    save_admins(path, admins)
    return secret


def remove_admin(path, name):
    admins = load_admins(path)
    if admins.pop(name, None) is None:
        raise ValueError(f"no admin called {name}")
    save_admins(path, admins)


# ---- event log ----
AVATARS = ["a1", "a2", "a3", "a4", "a5", "a6"]   # colour variants drawn in the template / admin.css (no uploaded files)
NAME_MAX = 40


def profile_of(path, user):
    """What the menu shows for a user: display name (login name when none is set), avatar key, initials."""
    a = load_admins(path).get(user, {})
    name = (a.get("display_name") or "").strip() or user
    av = a.get("avatar") if a.get("avatar") in AVATARS else AVATARS[sum(map(ord, user)) % len(AVATARS)]   # default: one of them, stable per user
    parts = [w for w in name.replace("-", " ").replace("_", " ").split() if w]
    ini = ((parts[0][0] + (parts[1][0] if len(parts) > 1 else "")) if parts else "?").upper()
    return {"name": name, "avatar": av, "initials": ini, "login": user}


def cvat_token_of(path, user):
    return (load_admins(path).get(user) or {}).get("cvat_token", "")


def set_cvat_token(path, user, token):
    """token "" removes it. Stored in admins.yaml (file mode 600) like the 2FA secret; shown nowhere afterwards."""
    admins = load_admins(path)
    if user not in admins:
        raise ValueError("unknown user")
    if token:
        admins[user]["cvat_token"] = token
    else:
        admins[user].pop("cvat_token", None)
    save_admins(path, admins)


def set_profile(path, user, display_name, avatar):
    """Raises ValueError with a message for the page. An empty name goes back to the login name."""
    name = (display_name or "").strip()
    if len(name) > NAME_MAX:
        raise ValueError(f"the name can have at most {NAME_MAX} characters")
    if any(ord(c) < 32 or ord(c) == 127 for c in name):
        raise ValueError("the name has invalid characters")
    if avatar not in AVATARS:
        raise ValueError("choose one of the avatars")
    admins = load_admins(path)
    if user not in admins:
        raise ValueError("unknown user")
    if name:
        admins[user]["display_name"] = name
    else:
        admins[user].pop("display_name", None)
    admins[user]["avatar"] = avatar
    save_admins(path, admins)


class AdminLog:
    """Append-only log of what the administrators did"""
    def __init__(self, data_dir, retention_days=30):
        self.db = Path(data_dir) / "admin.db"; self.db.parent.mkdir(parents=True, exist_ok=True)
        self.retention = max(0, int(retention_days))
        self.last_purge = 0.0
        cutoff = f"strftime('%Y-%m-%dT%H:%M:%SZ','now','-{self.retention} days')"
        with self._c() as c:
            c.executescript("CREATE TABLE IF NOT EXISTS admin_events(id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, username TEXT, ip TEXT, event TEXT NOT NULL);"
                            "CREATE TRIGGER IF NOT EXISTS admin_events_no_update BEFORE UPDATE ON admin_events BEGIN SELECT RAISE(ABORT, 'append-only'); END;"
                            "DROP TRIGGER IF EXISTS admin_events_no_delete;"   # made again at every start, so a changed retention applies
                            "CREATE TRIGGER admin_events_no_delete BEFORE DELETE ON admin_events" + (f" WHEN OLD.ts > {cutoff}" if self.retention else "") + " BEGIN SELECT RAISE(ABORT, 'append-only'); END;")
        self.purge()

    def purge(self):
        """Delete the events older than the retention (only those: the trigger refuses the rest). Returns how many."""
        self.last_purge = time.time()
        if not self.retention:
            return 0
        with self._c() as c:
            return c.execute(f"DELETE FROM admin_events WHERE ts <= strftime('%Y-%m-%dT%H:%M:%SZ','now','-{self.retention} days')").rowcount

    def _c(self):
        return sqlite3.connect(self.db, timeout=10)

    def add(self, username, ip, event):
        if time.time() - self.last_purge > 6 * 3600:
            self.purge()
        with self._c() as c:
            c.execute("INSERT INTO admin_events(ts, username, ip, event) VALUES(?,?,?,?)", (datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), username, ip, event))

    def all(self):
        with self._c() as c:
            return c.execute("SELECT ts, username, ip, event FROM admin_events ORDER BY id").fetchall()

    def search(self, since=None, user=None, limit=3000):
        """(rows newest first, users): the events since a UTC time (or all) of one user (or all), and every user that appears in the log."""
        q, a = "SELECT ts, username, ip, event FROM admin_events WHERE 1=1", []
        if since:
            q += " AND ts >= ?"; a.append(since)
        if user:
            q += " AND username = ?"; a.append(user)
        with self._c() as c:
            rows = c.execute(q + " ORDER BY id DESC LIMIT ?", (*a, limit)).fetchall()
            users = [r[0] for r in c.execute("SELECT DISTINCT username FROM admin_events WHERE username IS NOT NULL AND username != '' ORDER BY username")]
        return rows, users


# ---- pages ----
CSS = """:root{color-scheme:dark}
body{margin:0;min-height:100vh;box-sizing:border-box;border-left:.6rem solid #00a7be;background:#09182f;color:#fff;font:16px "Helvetica Neue",Helvetica,Arial,"Liberation Sans",sans-serif;padding:1rem;display:flex;align-items:center;justify-content:center}
main.card{width:100%;max-width:26rem;margin:0;background:#0f2543;border-radius:1.6rem;padding:2rem 2rem 2.2rem}
img.logo{display:block;height:2.4rem;width:auto;margin:0 0 1.6rem}
.eyebrow{margin:0 0 .3rem;color:#6acfe4;font-weight:700;font-size:.8rem;letter-spacing:.02em}
h1{margin:0 0 1.2rem;font-size:1.9rem;color:#fff}
h1::after{content:"";display:block;width:4rem;height:.2rem;background:#00a7be;margin-top:.5rem}
label{display:block;color:#adc6d7;font-size:.9rem;margin-top:.8rem}
input,button{font:inherit;box-sizing:border-box;width:100%;padding:.6rem .8rem;margin:.3rem 0;border-radius:.7rem}
input{background:#09182f;color:#fff;border:1px solid #1c3a5e}
input:focus-visible{outline:2px solid #00a7be}
input:-webkit-autofill,input:autofill{-webkit-box-shadow:0 0 0 1000px #09182f inset;-webkit-text-fill-color:#fff;caret-color:#fff}
button{margin-top:1.2rem;border:0;background:#00a7be;color:#04202a;font-weight:700;cursor:pointer}
button:hover,button:focus-visible{background:#6acfe4;outline:none}
p{color:#adc6d7}
.err{color:#ff9d6b;margin:.2rem 0 0}
a.btn{display:block;text-align:center;text-decoration:none;margin-top:1.2rem;padding:.6rem .8rem;border-radius:.7rem;background:#00a7be;color:#04202a;font-weight:700}
a.btn:hover,a.btn:focus-visible{background:#6acfe4;outline:none}
"""
LOGO = '<img class=logo src="/admin/images/INESCTEC_logotipo_color.png" alt="INESC TEC" height=38>'


def page(title, body, status=200, css=CSS, top=""):
    if css is CSS:   # login pages: card with the logo
        body = f"<main class=card><div style='display:flex;justify-content:space-between;align-items:center;gap:1rem'>{LOGO}{top}</div><p class=eyebrow>FADA · FLAT PANEL DISPLAY DISASSEMBLY AUTOMATION</p>{body}</main>"
    return HTMLResponse(f"<!doctype html><meta charset=utf-8><meta name=viewport content='width=device-width,initial-scale=1'><title>{html.escape(title)}</title><style>{css}</style>{body}", status_code=status)


WIDE_CSS = """body{font:15px system-ui,sans-serif;margin:0;color:#222;background:#f5f6f8}header{background:#1f2937;color:#fff;padding:.7rem 1rem;display:flex;gap:1rem;align-items:center;flex-wrap:wrap}
header form{margin-left:auto}header button{width:auto;padding:.3rem .8rem}nav{display:flex;gap:.4rem;flex-wrap:wrap;padding:.6rem 1rem;background:#e5e7eb}nav a{padding:.25rem .7rem;background:#fff;border-radius:1rem;text-decoration:none;color:#222}
main{padding:1rem;max-width:62rem;margin:auto}.note{background:#fff7d6;border:1px solid #e6c84a;padding:.6rem .8rem;border-radius:.4rem}section{background:#fff;border:1px solid #d1d5db;border-radius:.5rem;padding:.8rem 1rem;margin:1rem 0}
h2{margin:.1rem 0 .3rem;font-size:1.1rem}.src{color:#666;font-size:.85rem;margin:0 0 .5rem}table{border-collapse:collapse;width:100%;font-size:.9rem}th,td{border-bottom:1px solid #e5e7eb;padding:.3rem .4rem;text-align:left}th{background:#f3f4f6}
button.x{width:auto;padding:.15rem .6rem;margin:0 .1rem}.tag{font-size:.75rem;background:#e5e7eb;border-radius:.3rem;padding:0 .35rem}.ok{color:#0a7a2f}.bad{color:#b00020}"""


def sketch():
    """A SKETCH of the admin panel (static HTML, example rows, no data, no working buttons)."""
    def tbl(head, rows):
        return "<table><tr>" + "".join(f"<th>{h}</th>" for h in head) + "</tr>" + "".join("<tr>" + "".join(f"<td>{c}</td>" for c in r) + "</tr>" for r in rows) + "</table>"
    ap = "<button class=x disabled>Approve</button><button class=x disabled>Reject</button>"
    return f"""<nav><a href=#samples>Samples to review</a><a href=#reports>Hazard &amp; reports</a><a href=#stations>Stations</a><a href=#training>Training</a><a href=#models>Models</a><a href=#log>Admin log</a></nav>
<main><p class=note><b>Here the admin panel will appear.</b> This page is only a <b>sketch</b>: the tables show EXAMPLE rows, the buttons do nothing and no real data is read.</p>
<section id=samples><h2>Samples to review <span class=tag>pending</span></h2><p class=src>Source: dataset_log/metadata.csv (status pending), added with "Add to dataset". The engineer sees the photo with its labels and approves or rejects it; approved samples go to CVAT.</p>
{tbl(["Photo", "Display", "Station", "Model", "Hazard decision", "Hands check", "Labels", ""], [["20261120_101502_posto-01_a1b2c3.jpg", "D6", "posto-01", "s v3-D1w", "confirmed", "no_hands", "7", "<button class=x disabled>Open</button>" + ap], ["20261120_101730_posto-01_d4e5f6.jpg", "D6", "posto-01", "x v3-D4v3", "(none)", "not_checked", "0", "<button class=x disabled>Open</button>" + ap]])}</section>
<section id=reports><h2>Hazard decisions and reports <span class=tag>D20, D22</span></h2><p class=src>Source: trace.db (hazard_decisions, reports) and review/. "lamp_not_detected" asks for an immediate look.</p>
{tbl(["Time", "Station", "Request", "Type / decision", "Note", "Status", ""], [["2026-11-20 10:21", "posto-01", "cafec196292f", "lamp_not_detected", "lamp under the plastic", "<span class=bad>open</span>", "<button class=x disabled>Open</button><button class=x disabled>Close</button>"], ["2026-11-20 10:40", "posto-02", "9b1e22c07a41", "confirmed_not_accessible", "", "<span class=ok>recorded</span>", "<button class=x disabled>Open</button>"]])}</section>
<section id=stations><h2>Stations <span class=tag>D25</span></h2><p class=src>Source: stations.yaml (token hashes) and trace.db. Today this is done with make_token.py.</p>
{tbl(["Station", "Last request", "Model version", "Requests (7 days)", "Status", ""], [["posto-01", "2026-11-20 10:40", "s v3-D1w / x v3-D4v3", "212", "<span class=ok>active</span>", "<button class=x disabled>New token</button><button class=x disabled>Revoke</button>"], ["posto-02", "2026-11-19 16:02", "s v3-D1w", "35", "<span class=ok>active</span>", "<button class=x disabled>New token</button><button class=x disabled>Revoke</button>"]])}</section>
<section id=training><h2>Weekly training <span class=tag>D10, D12</span></h2><p class=src>Only validated data. A new model reaches the stations only if it passes the gates AND the engineer approves.</p>
{tbl(["Run", "Data (approved samples)", "mask mAP50", "Lamp recall", "Gates", ""], [["2026-W48", "+143 photos", "0.66 (fixed validation set)", "0.41", "<span class=bad>lamp recall not higher</span>", "<button class=x disabled>Details</button>"], ["2026-W49", "+210 photos", "0.68", "0.55", "<span class=ok>passed</span>", "<button class=x disabled>Approve model</button>"]])}</section>
<section id=models><h2>Models and versions <span class=tag>D12</span></h2><p class=src>Versions with checksum, activation when the station is idle, rollback.</p>
{tbl(["Model", "Version", "Checksum", "Active on", ""], [["yolo26s-seg", "v3-D1w", "3fa9…c1", "posto-01, posto-02", "<button class=x disabled>Rollback</button>"], ["yolo26x-seg", "v3-D4v3", "81bd…07", "posto-01", "<button class=x disabled>Rollback</button>"]])}</section>
<section id=log><h2>Admin log</h2><p class=src>Source: admin.db (append-only): every login, failure and logout.</p>
{tbl(["Time", "User", "IP", "Event"], [["2026-11-20 09:58", "admin", "192.168.1.20", "login_ok_2fa"], ["2026-11-20 09:57", "admin", "192.168.1.20", "login_failed:code"]])}</section></main>"""


LANG_COOKIE = "fada_lang"
PT = {   # Portuguese text of the sign-in pages (English is the key); the rest of the admin site stays in English
    "Admin login": "Iniciar sessão", "User": "Utilizador", "Password": "Palavra-passe", "Log in": "Entrar",
    "Admin login: code": "Iniciar sessão: código", "Two-factor authentication": "Autenticação de dois fatores",
    "Code of the authenticator app (6 digits).": "Código da aplicação de autenticação (6 dígitos).", "Confirm": "Confirmar",
    "request refused": "pedido recusado", "wrong user or password": "utilizador ou palavra-passe errados", "wrong code": "código errado",
    "2FA is required and not set up for this user (make_admin.py --totp)": "A autenticação de dois fatores é obrigatória e não está configurada para este utilizador (make_admin.py --totp)",
    "Too many attempts": "Demasiadas tentativas", "Wait {0} minutes.": "Aguarde {0} minutos.",
}


def lang_of(request):   # ?lang=en|pt on the sign-in page, then the cookie
    q = request.query_params.get("lang") if request is not None else None
    if q in ("en", "pt"):
        return q
    return "pt" if request is not None and request.cookies.get(LANG_COOKIE) == "pt" else "en"


def tr(text, lang, *args):
    return (PT.get(text, text) if lang == "pt" else text).format(*args)


def lang_links(lang, path):
    a = lambda code, name: f"<b>{name}</b>" if code == lang else f"<a href='{path}?lang={code}' style='color:#6acfe4'>{name}</a>"
    return f"<span style='font-size:.9rem;white-space:nowrap'>{a('en', 'English')} | {a('pt', 'Português')}</span>"


def with_lang(resp, request):   # keeps the choice made with ?lang= in a cookie (sign-in pages only)
    q = request.query_params.get("lang") if request is not None else None
    if q in ("en", "pt"):
        resp.set_cookie(LANG_COOKIE, q, httponly=False, samesite="strict", path="/admin", max_age=365 * 24 * 3600)
    return resp


def login_form(msg="", lang="en"):
    t = lambda x: tr(x, lang)
    return page(t("Admin login"), f"<h1>{t('Admin login')}</h1><p class=err>{html.escape(t(msg))}</p><form method=post action=/admin/login>"
                f"<label>{t('User')}<input name=username autocomplete=username required></label>"
                f"<label>{t('Password')}<input name=password type=password autocomplete=current-password required></label><button>{t('Log in')}</button></form>",
                401 if msg else 200, top=lang_links(lang, '/admin/login'))


def code_form(msg="", lang="en"):
    t = lambda x: tr(x, lang)
    return page(t("Admin login: code"), f"<h1>{t('Two-factor authentication')}</h1><p class=err>{html.escape(t(msg))}</p><p>{t('Code of the authenticator app (6 digits).')}</p>"
                f"<form method=post action=/admin/login/code><input name=code inputmode=numeric autocomplete=one-time-code required autofocus><button>{t('Confirm')}</button></form>",
                401 if msg else 200)


def too_many_page(lang, minutes):
    return page(tr("Admin login", lang), f"<h1>{tr('Too many attempts', lang)}</h1><p class=err>{tr('Wait {0} minutes.', lang, minutes)}</p>", 429)


def not_found_page():   # /admin shows the sign-in page, or the dashboard to who is signed in
    return page("Page not found", f"<h1>404 Not Found</h1><p>This page does not exist.</p><a class=btn href=/admin>Back to login</a>", 404)


async def form(request):
    return {k: v[0] for k, v in parse_qs((await request.body()).decode("utf-8", "replace")).items()}


def install_admin(app, settings, cvat_client=None):
    cfg = settings.admin or {}
    if not cfg.get("enabled"):
        return
    admins_file = settings.data_dir / "admins.yaml"

    @app.exception_handler(GoToProfile)
    async def _to_profile(request, exc):
        return RedirectResponse("/admin/profile", status_code=303)

    @app.middleware("http")
    async def _browser_pages(request, call_next):   # a person in a browser never sees the JSON error: unknown address = our 404 page
        response = await call_next(request)
        if (request.method in ("GET", "HEAD") and "text/html" in request.headers.get("accept", "") and 400 <= response.status_code < 500
                and response.headers.get("content-type", "").startswith("application/json") and request.url.path != "/admin"):
            return not_found_page() if "endpoint" not in request.scope and request.url.path != "/" else RedirectResponse("/admin", status_code=303)
        return response
    cfg_cvat = cfg.get("cvat") or {}
    log = AdminLog(settings.data_dir, int((settings.admin or {}).get("log_retention_days", 30)))
    if not load_admins(admins_file):   # first start: no account yet
        first = secrets.token_urlsafe(12)
        set_admin(admins_file, "root", first, None, role="root", temp=True)
        print(f"\nFIRST START of the admin site: user 'root' created.\n  Temporary password (shown only now): {first}\n  Sign in at /admin; you must set a new password at once. Lost it? python server/make_admin.py root\n", flush=True)
        log.add("system", "-", "root_created")

    idle = float(cfg.get("idle_minutes", 10)) * 60
    max_fail, lock_s = int(cfg.get("max_failures", 5)), float(cfg.get("lock_minutes", 5)) * 60
    require_2fa = bool(cfg.get("require_2fa", False))
    lock = threading.Lock()
    sessions = {}   # sid -> {"user", "last", "csrf", "stage": "code"|"ok", "t0"}
    fails = {}      # ("user", name) / ("ip", ip) -> [timestamps of recent failures]

    def ip_of(r):
        return r.client.host if r.client else "?"

    def locked(keys, now):
        with lock:
            for k in keys:
                fails[k] = [t for t in fails.get(k, []) if now - t < lock_s]
                if len(fails[k]) >= max_fail:
                    return True
        return False

    def fail(keys, user, ip, why, now):
        with lock:
            for k in keys:
                fails.setdefault(k, []).append(now)
        log.add(user, ip, "login_failed:" + why)

    def same_origin(r):   # login CSRF: a browser always sends Origin on a cross-site POST
        o = r.headers.get("origin")
        return o is None or o.split("://", 1)[-1] == r.headers.get("host")

    def session_of(r, stage="ok", touch=True):
        sid = r.cookies.get(COOKIE)
        now = time.time()
        with lock:
            for k in [k for k, v in sessions.items() if now - v["last"] > idle]:
                sessions.pop(k)   # ended by inactivity
            s = sessions.get(sid)
            if s is None or s["stage"] != stage:
                return None
            if touch:   # the automatic refreshes of the dashboard (touch=False) do not keep a session alive
                s["last"] = now
            if s.get("must_change") and not r.url.path.startswith(MUST_CHANGE_OK):   # a temporary password: only the profile page (to change it) and the sign-out work
                if r.headers.get("hx-request"):
                    return None
                raise GoToProfile()
            return s

    def start(user, stage, secure, lang="en"):   # secure: the cookie only travels over HTTPS; lang: the language chosen on the sign-in page
        sid = secrets.token_urlsafe(32)
        must = bool((load_admins(admins_file).get(user) or {}).get("must_change")) and stage == "ok"
        with lock:
            sessions[sid] = {"user": user, "last": time.time(), "t0": time.time(), "csrf": secrets.token_urlsafe(16), "stage": stage, "must_change": must, "lang": lang}
        resp = RedirectResponse("/admin/login/code" if stage == "code" else ("/admin/profile" if must else "/admin"), status_code=303)
        resp.set_cookie(COOKIE, sid, httponly=True, samesite="strict", path="/admin", secure=secure)   # no max_age: the browser keeps it until it closes
        return resp

    @app.get("/admin/part/keepalive", include_in_schema=False)
    def keepalive(request: Request):   # the page calls it while the admin is active
        return Response(status_code=204, headers={"Cache-Control": "no-store"}) if session_of(request) is not None else Response(status_code=401)

    @app.get("/admin/login", include_in_schema=False)
    def login_page(request: Request):
        return with_lang(login_form(lang=lang_of(request)), request)

    @app.post("/admin/login", include_in_schema=False)
    async def login(request: Request):
        ip, now = ip_of(request), time.time()
        lang = lang_of(request)
        if not same_origin(request):
            return login_form("request refused", lang)
        f = await form(request)
        user, pw = f.get("username", ""), f.get("password", "")
        keys = [("user", user), ("ip", ip)]
        if locked(keys, now):
            log.add(user, ip, "login_blocked")
            return too_many_page(lang, int(lock_s // 60))
        a = load_admins(admins_file).get(user)
        ok = check_password(pw, a["password"] if a else DUMMY) and a is not None
        if ok and a.get("disabled"):   # a revoked account: the same answer as a wrong password
            fail(keys, user, ip, "revoked_account", now)
            return login_form("wrong user or password", lang)
        if not ok:
            fail(keys, user, ip, "password", now)
            return login_form("wrong user or password", lang)
        if a.get("totp_secret"):
            return start(user, "code", request.url.scheme == "https", lang)
        if require_2fa:
            fail(keys, user, ip, "2fa_required_but_not_set", now)
            return login_form("2FA is required and not set up for this user (make_admin.py --totp)", lang)
        log.add(user, ip, "login_ok")
        return start(user, "ok", request.url.scheme == "https", lang)

    @app.get("/admin/login/code", include_in_schema=False)
    def code_page(request: Request):
        return code_form(lang=lang_of(request)) if session_of(request, "code") else RedirectResponse("/admin/login", status_code=303)

    @app.post("/admin/login/code", include_in_schema=False)
    async def code(request: Request):
        ip, now = ip_of(request), time.time()
        lang = lang_of(request)
        s = session_of(request, "code")
        if s is None or not same_origin(request):
            return RedirectResponse("/admin/login", status_code=303)
        user = s["user"]; keys = [("user", user), ("ip", ip)]
        if locked(keys, now):
            log.add(user, ip, "login_blocked")
            return too_many_page(lang, int(lock_s // 60))
        admins = load_admins(admins_file); a = admins.get(user)
        k = totp_counter_ok(a["totp_secret"], (await form(request)).get("code"), last_used=int(a.get("totp_last", -1))) if a and a.get("totp_secret") else None
        if k is None:
            fail(keys, user, ip, "code", now)
            return code_form("wrong code", lang)
        a["totp_last"] = k; save_admins(admins_file, admins)   # the same code cannot be used twice
        with lock:
            sessions.pop(request.cookies.get(COOKIE), None)
        log.add(user, ip, "login_ok_2fa")
        return start(user, "ok", request.url.scheme == "https", s.get("lang", lang))

    def sketch_page(s):   # the older static SKETCH of the other admin pages
        head = (f"<header><b>FADA</b><span>logged in as <b>{html.escape(s['user'])}</b> (the session ends after {int(idle // 60)} min without use)</span>"
                f"<a href=/admin style='color:#fff'>Back to the dashboard</a>"
                f"<form method=post action=/admin/logout><input type=hidden name=csrf value={s['csrf']}><button>Log out</button></form></header>")
        return page("Admin sketch", head + sketch(), css=WIDE_CSS)

    from fada_server.dashboard import install_dashboard
    from fada_server import samples_page as _samples
    install_dashboard(app, settings, session_of, idle, sketch_page, ready_of=lambda user, tasks: _samples.task_states(settings, cvat_token_of(admins_file, user), tasks, client=cvat_client))   # GET /admin (dashboard), /admin/part/*, /admin/sketch, /admin/static/*

    # ---- profile and password pages
    from jinja2 import Environment, FileSystemLoader, select_autoescape
    from fada_server.dashboard import CSP, NAV, WEB
    penv = Environment(loader=FileSystemLoader(WEB / "templates"), autoescape=select_autoescape(["html"]), trim_blocks=True, lstrip_blocks=True)

    def setup_of(s):   # 2FA set-up in progress
        sec = s.get("totp_pending")
        if not sec:
            return None
        uri = totp_uri(s["user"], sec)
        try:
            import segno
            qr = segno.make(uri, error="m").svg_data_uri(scale=5, border=3, dark="#000000", light="#ffffff")
        except ImportError:   # no QR library: the page shows the secret and the link as text
            qr = None
        return {"secret": sec, "uri": uri, "qr": qr}

    def ppage(name, s, status=200, **ctx):
        base = dict(user=s["user"], csrf=s["csrf"], nav=nav_for(NAV, settings, s["user"]), is_root=is_root(settings, s["user"]), must_change=bool(s.get("must_change")), me=profile_of(admins_file, s["user"]), avatars=AVATARS, min_len=MIN_PASSWORD, lang=s.get("lang", "en"), msg_profile="", err_profile="", msg_pw="", err_pw="",
                    msg_2fa="", err_2fa="", totp=bool(load_admins(admins_file).get(s["user"], {}).get("totp_secret")), cvat_set=bool(cvat_token_of(admins_file, s["user"])), cvat_url=(cfg.get("cvat") or {}).get("url") or "http://localhost:8080", msg_tok="", err_tok="", require_2fa=require_2fa, setup=setup_of(s))
        return HTMLResponse(penv.get_template(name).render(**{**base, **ctx}), status_code=status,
                            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    async def request_form(request, max_mb):   # multipart form with files
        s = session_of(request)
        if s is None:
            return None
        refuse = lambda msg, st: (s, {}, {}, page("Admin", f"<p class=err>{msg}</p>", st))
        if int(request.headers.get("content-length") or 0) > (max_mb + 5) * 2 ** 20:
            return refuse("file too large", 413)
        if not same_origin(request):
            return refuse("request refused", 403)
        form = await request.form()
        f = {k: v for k, v in form.items() if isinstance(v, str)}
        if not hmac.compare_digest(f.get("csrf", ""), s["csrf"]):
            return refuse("request refused", 403)
        files = {}
        for k, v in form.items():
            if not isinstance(v, str) and getattr(v, "filename", ""):
                data = await v.read()
                if len(data) > max_mb * 2 ** 20:
                    return refuse("file too large", 413)
                files[k] = {"name": v.filename, "data": data}
        return s, f, files, None

    async def checked_form(request):   # session + same origin + CSRF token
        s = session_of(request)
        if s is None:
            return None, None, RedirectResponse("/admin/login", status_code=303)
        f = await form(request)
        if not same_origin(request) or not hmac.compare_digest(f.get("csrf", ""), s["csrf"]):
            return None, None, page("Admin", "<p class=err>request refused</p>", 403)
        return s, f, None

    @app.get("/admin/profile", include_in_schema=False)
    def profile_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return ppage("account.html", s, active="Account")

    @app.post("/admin/profile", include_in_schema=False)
    async def profile_save(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        try:
            with lock:
                set_profile(admins_file, s["user"], f.get("display_name", ""), f.get("avatar", ""))
        except ValueError as e:
            return ppage("account.html", s, 400, active="Account", err_profile=str(e))
        if f.get("lang") in ("en", "pt"):   # the language of the admin site: changed only here after the sign-in (kept in the session and in the browser)
            s["lang"] = f["lang"]
        log.add(s["user"], ip_of(request), "profile_changed")
        resp = ppage("account.html", s, active="Account", msg_profile="Profile saved.")
        resp.set_cookie(LANG_COOKIE, s.get("lang", "en"), httponly=False, samesite="strict", path="/admin", max_age=365 * 24 * 3600)
        return resp

    @app.get("/admin/password", include_in_schema=False)
    def password_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        return ppage("account.html", s, active="Account")

    @app.post("/admin/password", include_in_schema=False)
    async def password_save(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        user, ip, now = s["user"], ip_of(request), time.time()
        keys = [("user", user), ("ip", ip)]
        def again(msg, status=400):
            return ppage("account.html", s, status, active="Account", err_pw=msg)
        if locked(keys, now):   # same limit as the login
            log.add(user, ip, "password_change_blocked")
            return again(f"Too many attempts. Wait {int(lock_s // 60)} minutes.", 429)
        a = load_admins(admins_file).get(user)
        cur, new, rep = f.get("current", ""), f.get("new", ""), f.get("repeat", "")
        if a is None or not check_password(cur, a["password"]):
            fail(keys, user, ip, "password_change", now)
            return again("The current password is wrong.")
        if new != rep:
            return again("The new password and the repetition are different.")
        if len(new) < MIN_PASSWORD:
            return again(f"The new password needs at least {MIN_PASSWORD} characters.")
        if new == cur:
            return again("The new password must be different from the current one.")
        with lock:
            set_admin(admins_file, user, password=new)
            mine = request.cookies.get(COOKIE)
            for k in [k for k, v in sessions.items() if v["user"] == user and k != mine]:
                sessions.pop(k)   # every other session of this user ends
        s["must_change"] = False
        log.add(user, ip, "password_changed")
        return ppage("account.html", s, active="Account", msg_pw="Password changed. Your other sessions were ended.")

    # ---- CVAT token of the admin
    @app.post("/admin/cvat/save", include_in_schema=False)
    async def cvat_save(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        user, ip, now = s["user"], ip_of(request), time.time()
        keys = [("user", user), ("ip", ip)]
        again = lambda msg, st=400: ppage("account.html", s, st, active="Account", err_tok=msg)
        if locked(keys, now):
            log.add(user, ip, "cvat_token_blocked")
            return again(f"Too many attempts. Wait {int(lock_s // 60)} minutes.", 429)
        a = load_admins(admins_file).get(user)
        if a is None or not check_password(f.get("current", ""), a["password"]):
            fail(keys, user, ip, "cvat_token", now)
            return again("The current password is wrong.")
        tok = (f.get("token") or "").strip()
        if not tok or len(tok) > 200 or any(ord(c) <= 32 or ord(c) >= 127 for c in tok):
            return again("The token is empty or has invalid characters (no spaces).")
        from fada_server.cvat_client import CvatClient, CvatError
        try:
            CvatClient(cfg_cvat.get("url") or "http://localhost:8080", tok, timeout=8).check()   # a wrong token is not saved
        except CvatError as e:
            return again(str(e))
        with lock:
            set_cvat_token(admins_file, user, tok)
        log.add(user, ip, "cvat_token_saved")
        return ppage("account.html", s, active="Account", msg_tok="CVAT token saved. The connection to CVAT works.")

    @app.post("/admin/cvat/remove", include_in_schema=False)
    async def cvat_remove(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        user, ip, now = s["user"], ip_of(request), time.time()
        keys = [("user", user), ("ip", ip)]
        if locked(keys, now):
            return ppage("account.html", s, 429, active="Account", err_tok=f"Too many attempts. Wait {int(lock_s // 60)} minutes.")
        a = load_admins(admins_file).get(user)
        if a is None or not check_password(f.get("current", ""), a["password"]):
            fail(keys, user, ip, "cvat_token", now)
            return ppage("account.html", s, 400, active="Account", err_tok="The current password is wrong.")
        with lock:
            set_cvat_token(admins_file, user, "")
        log.add(user, ip, "cvat_token_removed")
        return ppage("account.html", s, active="Account", msg_tok="CVAT token removed.")

    from fada_server.dashboard import RANGES
    from fada_server.stations_page import active_stations, model_history, stations_table
    from fada_common.auth import revoke_station

    def rng_page(request):
        r = request.query_params.get("range", "24h")
        try:
            pg = int(request.query_params.get("page", "1"))
        except ValueError:
            pg = 1
        return (r if r in RANGES else "24h"), pg

    def stations_page(s, status=200, **ctx):
        rng, pg = ctx.pop("rng", "24h"), ctx.pop("pg", 1)
        return ppage("stations.html", s, status, active="Stations", ranges=RANGES, rng=rng, stn=stations_table(settings, rng, pg), active_names=active_stations(settings), mh=model_history(settings),
                     msg_revoke=ctx.get("msg_revoke", ""), err_revoke=ctx.get("err_revoke", ""), msg_model=ctx.get("msg_model", ""), err_model=ctx.get("err_model", ""))

    @app.get("/admin/stations", include_in_schema=False)
    def stations_get(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        rng, pg = rng_page(request)
        return stations_page(s, rng=rng, pg=pg)

    @app.get("/admin/part/stationtable", include_in_schema=False)
    def stations_part(request: Request):   # HTMX refresh and paging: does NOT renew the session (touch=False)
        s = session_of(request, touch=False)
        if s is None:
            return HTMLResponse("", status_code=401, headers={"HX-Redirect": "/admin/login"})
        rng, pg = rng_page(request)
        return HTMLResponse(penv.get_template("_stationtable.html").render(stn=stations_table(settings, rng, pg), rng=rng),
                            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    @app.get("/admin/part/modeltable", include_in_schema=False)
    def models_part(request: Request):   # HTMX refresh of the models table (every 15 s): does NOT renew the session
        s = session_of(request, touch=False)
        if s is None:
            return HTMLResponse("", status_code=401, headers={"HX-Redirect": "/admin/login"})
        return HTMLResponse(penv.get_template("_modeltable.html").render(mh=model_history(settings), csrf=s["csrf"]),
                            headers={"Content-Security-Policy": CSP, "Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})

    from fada_common.modelsync import ModelSync
    msync = ModelSync(settings.data_dir, settings.stations_file)

    def password_ok(request, s, f, why):   # the admin's own password for every model order
        user, ip = s["user"], ip_of(request)
        if locked([("user", user), ("ip", ip)], time.time()):
            log.add(user, ip, why + "_blocked")
            return f"Too many attempts. Wait {int(lock_s // 60)} minutes."
        a = load_admins(admins_file).get(user)
        if a is None or not check_password(f.get("current", ""), a["password"]):
            fail([("user", user), ("ip", ip)], user, ip, why, time.time())
            return "The password is wrong."
        return ""

    async def model_order(request, action, need_when=False):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        user, ip = s["user"], ip_of(request)
        err = password_ok(request, s, f, "model_" + action)
        if err:
            return stations_page(s, 429 if err.startswith("Too many") else 400, err_model=err)
        what = f.get("what", "")   # from the Schedule dialog: "install:<version>" or "rollback"
        if what == "rollback":
            action = "rollback"
        elif what.startswith("install:"):
            action, f["version"] = "install", what[len("install:"):]
        sid = f.get("station", "")
        row = next((r for r in model_history(settings, 10 ** 6)["rows"] if r["station"] == sid), None)
        if row is None:
            return stations_page(s, 400, err_model="Choose a station of the table.")
        when_raw, when = (f.get("when") or "").strip(), None
        timing = f.get("timing", "")   # from the dialogs: "now" ignores the day/time field, "later" requires it
        if timing == "now":
            when_raw = ""
        elif timing == "later":
            need_when = True
        if need_when and not when_raw:
            return stations_page(s, 400, err_model="Fill in 'Send at' to schedule an order.")
        if when_raw:   # optional time (server local time, from the datetime-local field)
            try:
                local = datetime.strptime(when_raw, "%Y-%m-%dT%H:%M").astimezone()
            except ValueError:
                return stations_page(s, 400, err_model="The time is not valid.")
            if local <= datetime.now().astimezone():
                return stations_page(s, 400, err_model="Choose a time in the future (or leave 'Send at' empty to send now).")
            if local > datetime.now().astimezone() + timedelta(days=30):
                return stations_page(s, 400, err_model="Choose a time within the next 30 days.")
            when = local.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        elif not row["online"]:
            return stations_page(s, 400, err_model=f"{sid} is offline: set a time in 'Send at' to send later, or wait until it is online.")
        if action == "install":   # the dialogs send one choice per size
            wanted = [(f[f"version_{z}"], z) for z in ("s", "x") if f.get(f"version_{z}")] or ([(f["version"], None)] if f.get("version") else [])
            if not wanted:
                return stations_page(s, 400, err_model="Choose at least one model.")
        else:   # every size that has a previous version in the store goes back
            wanted = [(p["version"], p["size"]) for p in row["rollback_to"]]
            if not wanted:
                return stations_page(s, 400, err_model=f"No previous model is known for {sid} (or it is no longer in the model store): there is nothing to roll back to.")
        found = []
        for v, z in wanted:   # check everything first: either all the orders are made or none
            m = msync.store.get(v, z)
            if m is None:
                return stations_page(s, 400, err_model=f"version {v} is not in the model store")
            found.append((v, m["size"]))
        sizes = [z for _, z in found]
        msync.expire_all()
        if len(set(sizes)) != len(sizes):
            return stations_page(s, 400, err_model="Choose only one model of each size.")
        if any(c["status"] in ("pending", "sent", "downloading") and (c["size"] in sizes or c["size"] is None or None in sizes) for c in msync.latest_per_size(sid)):
            return stations_page(s, 400, err_model="This station already has an order in progress for this model size: wait for it or cancel it.")
        made = []
        for v, z in found:
            try:
                made.append((msync.create(sid, action, v, user, when, size=z), v))
            except ValueError as e:
                return stations_page(s, 400, err_model=str(e))
            log.add(user, ip, f"model_{action}:{sid}:{v}" + (f" ({z})" if z else "") + (f":at {when}" if when else ""))
        what = " and ".join(f"Order {cid} ({'send' if action == 'install' else 'roll back to'} {v})" for cid, v in made)
        return stations_page(s, msg_model=f"{what} for {sid}: " + (f"scheduled for {when_raw.replace('T', ' ')}. The station gets {'them' if len(made) > 1 else 'it'} after that time, when it is ready." if when else "now. The operator is asked to approve " + ("them" if len(made) > 1 else "it") + (": at once for a roll back." if action == "rollback" else ": at once if the station is free, else after 'End FPD'.")))

    @app.post("/admin/stations/model/send", include_in_schema=False)
    async def model_send(request: Request):
        return await model_order(request, "install")

    @app.post("/admin/stations/model/schedule", include_in_schema=False)   # the "Schedule" button of a station that is offline or busy
    async def model_schedule(request: Request):
        return await model_order(request, "install", need_when=True)

    @app.post("/admin/stations/model/rollback", include_in_schema=False)
    async def model_rollback(request: Request):
        return await model_order(request, "rollback")

    @app.post("/admin/stations/model/cancel", include_in_schema=False)
    async def model_cancel(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        try:
            msync.cancel(int(f.get("command", "0") or 0))
        except ValueError as e:
            return stations_page(s, 400, err_model=str(e))
        log.add(s["user"], ip_of(request), "model_cancel:" + f.get("command", ""))
        return stations_page(s, msg_model="Order cancelled.")

    @app.post("/admin/stations/revoke", include_in_schema=False)
    async def stations_revoke(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        user, ip = s["user"], ip_of(request)
        if not is_root(settings, user):
            log.add(user, ip, "revoke_blocked")
            return stations_page(s, 403, err_revoke="Only a root can revoke a station.")
        if locked([("user", user), ("ip", ip)], time.time()):   # same limit as the login
            log.add(user, ip, "revoke_blocked")
            return stations_page(s, 429, err_revoke=f"Too many attempts. Wait {int(lock_s // 60)} minutes.")
        a = load_admins(admins_file).get(user)
        if a is None or not check_password(f.get("current", ""), a["password"]):
            fail([("user", user), ("ip", ip)], user, ip, "revoke_station", time.time())
            return stations_page(s, 400, err_revoke="The current password is wrong.")
        sid = f.get("station", "")
        if sid not in active_stations(settings):
            return stations_page(s, 400, err_revoke="Choose one of the stations in the list.")
        revoke_station(settings.stations_file, sid)
        log.add(user, ip, "station_revoked:" + sid)
        return stations_page(s, msg_revoke=f"Station {sid} revoked: its token no longer works.")

    from fada_server.hazard_page import install_hazard_pages
    from fada_server.users_page import install_users_pages
    install_users_pages(app, settings, penv, CSP, MIN_PASSWORD, session_of, ppage, checked_form, password_ok, log, ip_of, sessions, lock, admins_file, set_admin, load_admins, save_admins)
    from fada_server.notifications_page import install_notification_pages
    install_notification_pages(app, settings, penv, CSP, session_of, checked_form, ip_of)
    from fada_server.training_page import install_training_pages
    install_training_pages(app, settings, session_of, ppage, penv, CSP, checked_form, log, ip_of, password_ok, request_form)
    from fada_server.samples_page import install_sample_pages
    install_sample_pages(app, settings, session_of, ppage, penv, CSP, checked_form, log, ip_of, token_of=lambda u: cvat_token_of(admins_file, u), client=cvat_client)
    from fada_server.about_page import install_about_pages
    install_about_pages(app, settings, session_of, ppage)   # /admin/about (read only)
    from fada_server.help_page import install_help_pages
    install_help_pages(app, settings, session_of, ppage)   # /admin/help and /admin/help/file/<name>: the documents of help_docs/ (read only)
    from fada_server.adminlog_page import install_adminlog_pages
    install_adminlog_pages(app, settings, session_of, ppage, penv, CSP, log)   # /admin/log, /admin/part/adminlog (read only)
    install_hazard_pages(app, settings, session_of, ppage, penv, CSP)   # /admin/hazards, /admin/part/hazards, /admin/part/reports, /admin/image/{id} (read-only)

    # ---- two-factor authentication on the account page
    def limited(request, s, why):   # same limit as the login for every secret asked on this page
        user, ip = s["user"], ip_of(request)
        if locked([("user", user), ("ip", ip)], time.time()):
            log.add(user, ip, why + "_blocked")
            return ppage("account.html", s, 429, active="Account", err_2fa=f"Too many attempts. Wait {int(lock_s // 60)} minutes.")
        return None

    def bad(request, s, why, msg):
        fail([("user", s["user"]), ("ip", ip_of(request))], s["user"], ip_of(request), why, time.time())
        return ppage("account.html", s, 400, active="Account", err_2fa=msg)

    @app.post("/admin/2fa/start", include_in_schema=False)
    async def twofa_start(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        a = load_admins(admins_file).get(s["user"])
        if a is None or a.get("totp_secret"):
            return ppage("account.html", s, 400, active="Account", err_2fa="2FA is already on.")
        blocked = limited(request, s, "2fa")
        if blocked:
            return blocked
        if not check_password(f.get("current", ""), a["password"]):
            return bad(request, s, "2fa_start", "The current password is wrong.")
        with lock:
            s["totp_pending"] = new_totp_secret()
        return ppage("account.html", s, active="Account")

    @app.post("/admin/2fa/enable", include_in_schema=False)
    async def twofa_enable(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        blocked = limited(request, s, "2fa")
        if blocked:
            return blocked
        sec = s.get("totp_pending")
        if not sec:
            return ppage("account.html", s, 400, active="Account", err_2fa="Start the set-up first.")
        counter = totp_counter_ok(sec, f.get("code", ""))
        if counter is None:
            return bad(request, s, "2fa_enable", "That code is wrong. Check the time of your phone and try the next code.")
        with lock:
            admins = load_admins(admins_file)
            admins[s["user"]]["totp_secret"] = sec; admins[s["user"]]["totp_last"] = counter
            save_admins(admins_file, admins)
            s.pop("totp_pending", None)
        log.add(s["user"], ip_of(request), "2fa_enabled")
        return ppage("account.html", s, active="Account", msg_2fa="2FA is on. The next login asks for a code.")

    @app.post("/admin/2fa/cancel", include_in_schema=False)
    async def twofa_cancel(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        with lock:
            s.pop("totp_pending", None)
        return ppage("account.html", s, active="Account")

    @app.post("/admin/2fa/disable", include_in_schema=False)
    async def twofa_disable(request: Request):
        s, f, deny = await checked_form(request)
        if deny:
            return deny
        if require_2fa:
            return ppage("account.html", s, 400, active="Account", err_2fa="The server requires 2FA (admin.require_2fa): it cannot be turned off here.")
        a = load_admins(admins_file).get(s["user"])
        if a is None or not a.get("totp_secret"):
            return ppage("account.html", s, 400, active="Account", err_2fa="2FA is not on.")
        blocked = limited(request, s, "2fa")
        if blocked:
            return blocked
        if not check_password(f.get("current", ""), a["password"]):
            return bad(request, s, "2fa_disable", "The current password is wrong.")
        counter = totp_counter_ok(a["totp_secret"], f.get("code", ""), last_used=a.get("totp_last", -1))
        if counter is None:
            return bad(request, s, "2fa_disable", "That code is wrong or was already used. Wait for the next one.")
        with lock:
            admins = load_admins(admins_file)
            admins[s["user"]].pop("totp_secret", None); admins[s["user"]].pop("totp_last", None)
            save_admins(admins_file, admins)
        log.add(s["user"], ip_of(request), "2fa_disabled")
        return ppage("account.html", s, active="Account", msg_2fa="2FA is off.")

    @app.post("/admin/logout", include_in_schema=False)
    async def logout(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        if not hmac.compare_digest((await form(request)).get("csrf", ""), s["csrf"]):
            return page("Admin", "<p class=err>request refused</p>", 403)
        with lock:
            sessions.pop(request.cookies.get(COOKIE), None)
        log.add(s["user"], ip_of(request), "logout")
        resp = RedirectResponse("/admin/login", status_code=303)
        resp.delete_cookie(COOKIE, path="/admin")
        return resp

    app.state.admin_sessions = sessions   # for the tests
    app.state.admin_fails = fails
