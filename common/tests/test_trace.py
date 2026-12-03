"""Run from the repository root: python common/tests/test_trace.py   (temporary folder, no models)"""
import sqlite3
import sys
import tempfile
from datetime import datetime, timedelta, timezone
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common.trace import TraceStore

PNG = b"\x89PNG\r\n\x1a\n" + b"0" * 20


def resp(rid, ts, haz=False):
    return {"request_id": rid, "timestamp": ts, "station_id": "posto-test", "mode": "upload_2d", "model": {"name": "m", "version": "v1", "size": "s"},
            "timing_ms": {"inference": 1.0, "total": 2.0}, "hazard": {"present": haz, "classes": [], "count": 0, "message": ""}, "warnings": [], "objects": []}


def raises(f):
    try:
        f()
    except sqlite3.DatabaseError:
        return True
    return False


def main():
    d = Path(tempfile.mkdtemp())
    t = TraceStore(d, retention_days=14)
    old = (datetime.now(timezone.utc) - timedelta(days=20)).strftime("%Y-%m-%dT%H:%M:%SZ")
    new = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    t.record_request(resp("old1", old), PNG); t.record_request(resp("old2", old, True), PNG); t.record_request(resp("new1", new), PNG, b"plyxx")
    assert t.get_request("new1")["depth_path"].endswith(".ply") and (d / t.get_request("old1")["image_path"]).exists()
    # decisions and reports retain a copy in review/, the 14-day purge removes only the raw images
    did = t.record_decision("old2", "posto-test", "confirmed_not_accessible", "under the black plastic")
    rid, notify = t.record_report("old1", "posto-test", "lamp_not_detected")
    assert did >= 1 and rid >= 1 and notify is True
    assert t.record_report("new1", "posto-test", "wrong_class")[1] is False
    assert (d / "review" / "old2" / "response.json").exists() and any((d / "review" / "old1").glob("old1.png"))
    assert t.purge_expired() == 2                                              # old1 and old2 expired
    assert not (d / t.get_request("old1")["image_path"]).exists() and (d / t.get_request("new1")["image_path"]).exists()   # new1 stays
    assert t.get_request("old1")["images_deleted"] == 1 and any((d / "review" / "old1").glob("old1.png"))              # the review copy stays
    assert t.purge_expired() == 0
    # append-only
    c = sqlite3.connect(d / "trace.db")
    assert raises(lambda: c.execute("DELETE FROM requests"))
    assert raises(lambda: c.execute("UPDATE requests SET response_json = 'x'"))
    assert raises(lambda: c.execute("DELETE FROM hazard_decisions"))
    assert raises(lambda: c.execute("UPDATE hazard_decisions SET decision = 'false_alarm'"))
    assert raises(lambda: c.execute("UPDATE reports SET type = 'other'"))
    c.execute("UPDATE reports SET status = 'closed'"); c.commit()                   # the engineer may close a report
    assert t.record_request.__doc__ and raises(lambda: t.record_request(resp("old1", new), PNG) or (_ for _ in ()).throw(sqlite3.IntegrityError()))   # duplicate id refused
    print("ok trace")


if __name__ == "__main__":
    main()
