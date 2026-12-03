"""Create or change an admin of the central server (password hash in data/admins.yaml; the password is asked in the terminal, never stored)"""
import argparse
import getpass
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_server.admin import remove_admin, set_admin, totp_uri
from fada_common.settings import load_settings

ap = argparse.ArgumentParser()
ap.add_argument("name")
g = ap.add_mutually_exclusive_group()
g.add_argument("--totp", action="store_true"); g.add_argument("--no-totp", action="store_true")
g.add_argument("--totp-only", action="store_true"); g.add_argument("--remove", action="store_true")
ap.add_argument("--root", action="store_true", help="make this account a root (users, stations, SAM set-up)")
ap.add_argument("--admin", action="store_true", help="make this account a normal admin")
a = ap.parse_args()
f = load_settings().data_dir / "admins.yaml"
try:
    if a.remove:
        remove_admin(f, a.name); sys.exit(f"removed {a.name}")
    pw = None
    if not a.totp_only and not a.no_totp:
        pw = getpass.getpass("Password (at least 10 characters): ")
        if pw != getpass.getpass("Again: "):
            sys.exit("the passwords differ")
    elif a.no_totp:
        pass
    secret = set_admin(f, a.name, pw, True if (a.totp or a.totp_only) else False if a.no_totp else None, role="root" if a.root else ("admin" if a.admin else None))
except ValueError as e:
    sys.exit(str(e))
print("saved", a.name)
if secret:
    print("2FA secret:", secret); print("link for the app:", totp_uri(a.name, secret))
