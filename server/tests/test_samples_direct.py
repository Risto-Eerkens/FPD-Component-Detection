"""Run from the repository root: python server/tests/test_samples_direct.py   (pending samples sent to training without CVAT: admin.samples.skip_cvat)"""
import csv
import json
import sys
from io import BytesIO
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "server", "server/tests")]
from PIL import Image

from fada_common.dataset import DatasetStore
from fada_server import samples_page
from test_admin import login, make


def jpg(w=200, h=150):
    b = BytesIO(); Image.new("RGB", (w, h), (90, 90, 90)).save(b, "JPEG"); return b.getvalue()


def add(s, d, n, display="D6"):
    ds = DatasetStore(d / "dataset_log", list(s.classes), s.classes_version)
    poly = [[10, 10], [90, 10], [90, 60], [10, 60]]
    return [ds.add("posto-t", jpg(), json.dumps([{"class": "cable", "polygon": poly}]), f"req{i}{display}", None, "yolo26s", "v1", "", "no_hands", display_id=display)["sample_id"] for i in range(n)]


def main():
    # off by default: no buttons, and the route refuses
    s, c, tok, d = make()
    ids = add(s, d, 2)
    login(c); csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    assert "(no CVAT)" not in c.get("/admin/samples").text
    r = c.post("/admin/samples/direct", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 400 and "not enabled" in r.text and not (d / "training_pool").exists()
    # on
    s, c, tok, d = make({"samples": {"skip_cvat": True}})
    ids = add(s, d, 3)
    login(c); csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    p = c.get("/admin/samples"); assert "Send selected to training (no CVAT)" in p.text and "Send all pending to training (no CVAT)" in p.text and 'formaction="/admin/samples/direct"' in p.text
    assert c.post("/admin/samples/direct", data={"csrf": "x", f"s_{ids[0]}": "1"}).status_code == 403
    r = c.post("/admin/samples/direct", data={"csrf": csrf}); assert r.status_code == 400 and "at least one" in r.text
    r = c.post("/admin/samples/direct", data={"csrf": csrf, "s_unknown": "1"}); assert r.status_code == 400
    r = c.post("/admin/samples/direct", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 200 and "1 sample sent to training WITHOUT" in r.text, r.text[:300]
    pool = d / "training_pool"
    assert (pool / "images" / f"{ids[0]}.jpg").exists() and (pool / "labels" / f"{ids[0]}.txt").read_text() == (d / "dataset_log" / "labels" / f"{ids[0]}.txt").read_text()   # the operator's labels
    rows = list(csv.DictReader(open(pool / "metadata.csv"))); assert len(rows) == 1 and rows[0]["status"] == "validated_without_review" and rows[0]["display_id"] == "D6"
    assert ids[0] not in {x["id"] for x in samples_page.samples_table(s)["rows"]} and samples_page.sample_detail(s, ids[0])["status"] == "in_training"
    r = c.post("/admin/samples/direct", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 400   # not twice
    r = c.post("/admin/samples/direct", data={"csrf": csrf, "all": "pending"}); assert r.status_code == 200 and "2 samples sent" in r.text
    assert len(list(csv.DictReader(open(pool / "metadata.csv")))) == 3 and not samples_page.pending_ids(s)
    assert "sent to training without CVAT" in c.get("/admin/log?range=24h").text
    print("ok: samples to training without CVAT")


if __name__ == "__main__":
    main()
