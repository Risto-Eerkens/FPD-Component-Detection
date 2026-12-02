"""Roles of the admin accounts: `root` (users, stations, SAM/CVAT) or `admin` (review, training, models)"""
from pathlib import Path

import yaml

ROLES = ("admin", "root")


def _load(settings):
    f = Path(settings.data_dir) / "admins.yaml"
    return (yaml.safe_load(f.read_text()) or {}).get("admins", {}) if f.exists() else {}


def role_of(settings, user):
    a = _load(settings).get(user) or {}
    return "root" if a.get("role") == "root" and not a.get("disabled") else "admin"


def is_root(settings, user):
    return role_of(settings, user) == "root"


def nav_for(nav, settings, user):
    """The menu: the Users page only for a root."""
    return nav + [("Users", "/admin/users", False)] if is_root(settings, user) else nav
