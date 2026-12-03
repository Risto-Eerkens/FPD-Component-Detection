"""Admin tool: show the latest records of the trace store as plain tables (reads data/trace.db directly, no API, no login yet)"""
import argparse
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_common.settings import load_settings
from fada_common.trace import TraceStore

ap = argparse.ArgumentParser()
ap.add_argument("--limit", type=int, default=20)
a = ap.parse_args()
s = load_settings()
if not (s.data_dir / "trace.db").exists():
    sys.exit(f"no trace store yet ({s.data_dir / 'trace.db'}): send a request to the API first")
t = TraceStore(s.data_dir, s.limits.retention_days).recent(a.limit)


def show(title, rows):
    print(f"\n{title} ({len(rows)})")
    if not rows:
        return print("  (none)")
    cols = rows[0].keys()
    w = {c: max(len(c), *(len(str(r[c] if r[c] is not None else "")) for r in rows)) for c in cols}
    print("  " + "  ".join(c.ljust(w[c]) for c in cols))
    for r in rows:
        print("  " + "  ".join(str(r[c] if r[c] is not None else "").ljust(w[c]) for c in cols))


show("requests (hazard_present 1 = lamp alert, retained 1 = copy kept for review)", t["requests"])
show("hazard decisions of the operator", t["decisions"])
show("problem reports (notify 1 = engineer must be told at once)", t["reports"])
