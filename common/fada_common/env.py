"""Secrets and machine-specific values live in a `.env` file (never in git, never in config.yaml)"""
import os
from pathlib import Path


def load_env(path=None):
    """Reads `path`, else $FADA_ENV, else ./.env (the folder the program is started from). Returns the file used, or None."""
    f = Path(path or os.environ.get("FADA_ENV") or ".env")
    if not f.is_file():
        return None
    for line in f.read_text(encoding="utf-8").splitlines():
        line = line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        k, v = k.strip(), v.strip()
        if len(v) >= 2 and v[0] == v[-1] and v[0] in "\"'":
            v = v[1:-1]
        if k and k not in os.environ:
            os.environ[k] = v
    return f
