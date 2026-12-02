"""Small text rules shared by the station and the central server (the token request of a station names its PC and itself)."""
import re

NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{1,31}$")   # a station name


def clean_pc(pc):
    """The name of the PC as the station says it: text only, no control characters, at most 64 characters (it is shown to the administrators, always escaped)"""
    return re.sub(r"[\x00-\x1f\x7f]", "", pc if isinstance(pc, str) else "").strip()[:64]
