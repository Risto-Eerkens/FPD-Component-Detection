"""Samples to review: list, detail, annotated image, export to CVAT against a FAKE CVAT server"""
import os
import json
import re
import sys
import threading
from http.server import BaseHTTPRequestHandler, HTTPServer
from io import BytesIO
from pathlib import Path
from urllib.parse import urlparse, parse_qs

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from PIL import Image

from fada_server import samples_page
from fada_server.cvat_client import CvatClient, CvatError
from fada_common.dataset import DatasetStore
from test_admin import login, make

STATE = {}


class Fake(BaseHTTPRequestHandler):
    def log_message(self, *a):
        pass

    def _send(self, obj, code=200):
        b = json.dumps(obj).encode(); self.send_response(code); self.send_header("Content-Type", "application/json"); self.send_header("Content-Length", str(len(b))); self.end_headers(); self.wfile.write(b)

    def _body(self):
        return self.rfile.read(int(self.headers.get("Content-Length") or 0))

    def _auth(self):
        if self.headers.get("Authorization") != "Token good":
            self._send({"detail": "no"}, 401); return False
        return True

    def do_GET(self):
        if not self._auth():
            return
        u = urlparse(self.path); q = parse_qs(u.query)
        if u.path == "/api/server/about": return self._send({"version": "2.78.1"})
        if u.path == "/api/users/self": return self._send({"username": "x"})
        if u.path == "/api/projects": return self._send({"results": STATE.get("projects", [])})
        if u.path == "/api/labels":
            if "project_id" in q: return self._send({"results": [{"id": i + 100, "name": n} for i, n in enumerate(STATE.get("labels", []))]})
            return self._send({"results": [{"id": i + 500, "name": n} for i, n in enumerate(STATE["labels"])]})
        if u.path.startswith("/api/requests/"): return self._send({"status": STATE.get("rq", "finished")})
        if u.path == "/api/jobs": return self._send({"results": [{"state": STATE.get("job_state", "in progress")}]})
        m = re.fullmatch(r"/api/tasks/(\d+)/data/meta", u.path)
        if m:
            fl = STATE["tasks"][int(m.group(1))]["files"]
            return self._send({"frames": [{"name": n, "width": STATE["dims"][n][0], "height": STATE["dims"][n][1]} for n in sorted(fl)]})
        m = re.fullmatch(r"/api/tasks/(\d+)/annotations", u.path)
        if m: return self._send(STATE["ann_override"] if "ann_override" in STATE else STATE["tasks"][int(m.group(1))]["ann"])
        self._send({}, 404)

    def do_POST(self):
        if not self._auth():
            return
        body = self._body()
        if self.path == "/api/projects":
            d = json.loads(body); STATE["labels"] = [l["name"] for l in d["labels"]]; STATE["projects"] = [{"id": 7, "name": d["name"]}]; return self._send({"id": 7}, 201)
        if self.path == "/api/tasks":
            d = json.loads(body); STATE["task"] = d; STATE["n"] = STATE.get("n", 41) + 1; STATE.setdefault("tasks", {})[STATE["n"]] = {"files": [], "ann": {}}; return self._send({"id": STATE["n"]}, 201)
        m = re.fullmatch(r"/api/tasks/(\d+)/data", self.path)
        if m:
            STATE["files"] = [f.decode() for f in re.findall(rb'filename="([^"]+)"', body)]; STATE["tasks"][int(m.group(1))]["files"] = STATE["files"]; return self._send({"rq_id": "rq1"}, 202)
        self._send({}, 404)

    def do_PATCH(self):
        if not self._auth():
            return
        STATE["ann"] = json.loads(self._body()); m = re.fullmatch(r"/api/tasks/(\d+)/annotations", urlparse(self.path).path); STATE["tasks"][int(m.group(1))]["ann"] = STATE["ann"]; self._send({}, 200)


def jpg(w, h):
    b = BytesIO(); Image.new("RGB", (w, h), (90, 140, 200)).save(b, "JPEG"); return b.getvalue()


def main():
    srv = HTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_port}"
    # --- client alone ---
    assert CvatClient(url, "good").check() == "2.78.1"
    for bad, word in ((CvatClient(url, "bad"), "refused the token"), (CvatClient(url, ""), "Edit profile"), (CvatClient("http://127.0.0.1:1", "good"), "Cannot reach")):
        try: bad.check(); assert False
        except CvatError as e: assert word in str(e), str(e)
    s, c, tok, d = make({"cvat": {"url": url}})
    from fada_server import samples_page as sp
    class FakeCl:
        calls = 0; fail = False
        def task_ready(self, tid):
            FakeCl.calls += 1
            if FakeCl.fail: raise CvatError("down")
            return tid == 1
    sp._ready_cache.clear()
    assert sp.task_states(s, "tok", [1, 2, 2, None], FakeCl()) == {1: True, 2: False} and FakeCl.calls == 2
    assert sp.task_states(s, "tok", [1, 2], FakeCl()) == {1: True, 2: False} and FakeCl.calls == 2   # kept for READY_TTL seconds: CVAT is not asked again
    sp._ready_cache.clear(); FakeCl.fail = True
    assert sp.task_states(s, "tok", [1, 2, 3], FakeCl()) == {1: None, 2: None, 3: None}
    sp._ready_cache.clear()
    classes = list(s.classes)
    ds = DatasetStore(d / "dataset_log", classes, s.classes_version)
    poly = lambda x0: [[x0, 50], [x0 + 100, 50], [x0 + 100, 120], [x0, 120]]
    ids = []
    for i, (w, h, cls) in enumerate([(400, 300, "main_board"), (640, 480, "backlight_strip"), (300, 250, "led_strip")]):
        r = ds.add("posto-t", jpg(w, h), json.dumps([{"class": cls, "polygon": poly(10 + i)}, {"class": "cable", "polygon": poly(150)}]), f"req{i}", None, "yolo26s", "v1", "confirmed", "no_hands", display_id="D6")
        ids.append(r["sample_id"])
    # --- table and detail ---
    t = samples_page.samples_table(s); assert t["total"] == 3 and [r["id"] for r in t["rows"]] == ids[::-1] and t["rows"][0]["n"] == 2 and t["rows"][0]["status"] == "pending"
    assert [r["id"] for r in samples_page.samples_table(s, request="req1")["rows"]] == [ids[1]]
    assert samples_page.sample_detail(s, ids[0])["counts"] == {"main_board": 1, "cable": 1} and samples_page.sample_detail(s, "nope") is None
    jp = samples_page.annotated_jpeg(s, ids[0]); assert Image.open(BytesIO(jp)).size == (400, 300)
    # --- session rules ---
    assert c.get("/admin/samples").status_code == 303 and c.get(f"/admin/samples/image/{ids[0]}").status_code == 401
    assert c.post("/admin/samples/export", data={}).status_code in (303, 403)
    login(c)
    p = c.get("/admin/samples"); assert p.status_code == 200 and "3 pending samples" in p.text and f'name="s_{ids[0]}"' in p.text and "Export selected to CVAT" in p.text
    assert "Samples reviewed" in p.text and "No reviewed sample yet" in p.text and "Export selected to training" in p.text
    assert f"/admin/samples/image/{ids[0]}" in p.text
    v = c.get(f"/admin/samples/view/{ids[0]}"); assert v.status_code == 303 and v.headers["location"] == f"/admin/samples?open={ids[0]}"   # an old link opens the window on the list
    w = c.get(f"/admin/part/sample/{ids[0]}"); assert w.status_code == 200 and "main_board" in w.text and "Export to CVAT" in w.text and "<html" not in w.text and 'role="dialog"' in w.text
    assert c.get("/admin/part/sample/0").text == "" and c.get("/admin/part/sample/nope").text == "" and c.get("/admin/part/sample/..%2Fx").status_code in (200, 400, 404)
    po = c.get(f"/admin/samples?open={ids[0]}"); assert po.status_code == 200 and "Samples to review" in po.text and 'id="logbox"><div class="logwin samplewin"' in po.text.replace("\n", "") and "main_board" in po.text   # the list with the window already open
    assert 'id="logbox"></div>' in c.get("/admin/samples").text.replace("\n", "") and 'hx-get="/admin/part/sample/' in c.get("/admin/samples").text
    assert c.get("/admin/samples/view/..%2Fx").status_code in (400, 404, 422) and c.get("/admin/samples/view/nope").status_code == 404
    assert c.get(f"/admin/samples/image/{ids[0]}").headers["content-type"] == "image/jpeg" and c.get("/admin/samples/image/nope").status_code == 404
    csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    # --- CVAT token of the admin (Edit profile) ---
    from test_admin import PW
    from fada_server import admin as adm
    assert "No CVAT token saved" in p.text and "No CVAT token saved" in c.get("/admin/profile").text   # nothing saved yet (and no CVAT_TOKEN in the environment)
    r = c.post("/admin/cvat/save", data={"csrf": csrf, "token": "bad", "current": PW}); assert r.status_code == 400 and "refused the token" in r.text and not adm.cvat_token_of(d / "admins.yaml", "ana")
    r = c.post("/admin/cvat/save", data={"csrf": csrf, "token": "good", "current": "wrong-pass"}); assert r.status_code == 400 and "password is wrong" in r.text
    r = c.post("/admin/cvat/save", data={"csrf": csrf, "token": "go od", "current": PW}); assert r.status_code == 400 and "invalid characters" in r.text
    r = c.post("/admin/cvat/save", data={"csrf": "x", "token": "good", "current": PW}); assert r.status_code == 403
    r = c.post("/admin/cvat/save", data={"csrf": csrf, "token": "good", "current": PW}); assert r.status_code == 200 and "token saved" in r.text and adm.cvat_token_of(d / "admins.yaml", "ana") == "good"
    assert "good" not in c.get("/admin/profile").text and "No CVAT token saved" not in c.get("/admin/samples").text   # never shown again
    assert os.name != "posix" or oct((d / "admins.yaml").stat().st_mode)[-3:] == "600"
    # --- export: refusals first ---
    samples_page.CvatClient.from_settings = classmethod(lambda cls, cfg, token=None: CvatClient(url, "good"))
    r = c.post("/admin/samples/export", data={"csrf": "wrong", f"s_{ids[0]}": "1"}); assert r.status_code == 403
    r = c.post("/admin/samples/export", data={"csrf": csrf}); assert r.status_code == 400 and "at least one" in r.text
    r = c.post("/admin/samples/export", data={"csrf": csrf, "s_unknown": "1"}); assert r.status_code == 400
    samples_page.CvatClient.from_settings = classmethod(lambda cls, cfg, token=None: CvatClient(url, "bad"))
    r = c.post("/admin/samples/export", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 502 and "refused the token" in r.text
    assert samples_page.samples_table(s)["matching"] == 3   # a failed export changes nothing
    STATE["dims"] = {f"{ids[0]}.jpg": (400, 300), f"{ids[1]}.jpg": (640, 480), f"{ids[2]}.jpg": (300, 250)}
    # --- export two samples ---
    samples_page.CvatClient.from_settings = classmethod(lambda cls, cfg, token=None: CvatClient(url, "good"))
    r = c.post("/admin/samples/export", data={"csrf": csrf, f"s_{ids[0]}": "1", f"s_{ids[1]}": "1", "name": "my batch"})
    assert r.status_code == 200 and "exported to CVAT as task 42" in r.text and "4 polygons" in r.text, r.text[:400]
    assert STATE["task"] == {"name": "my batch", "project_id": 7} and sorted(STATE["files"]) == sorted([f"{ids[0]}.jpg", f"{ids[1]}.jpg"])
    shapes = STATE["ann"]["shapes"]; assert len(shapes) == 4 and all(x["type"] == "polygon" and len(x["points"]) == 8 for x in shapes)
    order = sorted(STATE["files"]); first = [x for x in shapes if x["frame"] == order.index(f"{ids[0]}.jpg")]
    assert {x["label_id"] for x in first} == {500 + classes.index("main_board"), 500 + classes.index("cable")} and first[0]["points"][0] == 10.0   # pixels of the 400x300 photo
    assert set(STATE["labels"]) == set(classes)   # the project got the 21 classes
    t = samples_page.samples_table(s); assert [r["id"] for r in t["rows"]] == [ids[2]] and {r["id"]: r["status"] for r in t["reviewed"]} == {ids[0]: "in_cvat", ids[1]: "in_cvat"}
    assert "in CVAT" in c.get("/admin/samples").text and f'name="s_{ids[0]}"' not in c.get("/admin/samples").text   # in the reviewed table, no checkbox until the CVAT task is completed
    # not twice
    r = c.post("/admin/samples/export", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 400 and "already in CVAT" in r.text
    # one from its own page, and "all pending"
    r = c.post("/admin/samples/export", data={"csrf": csrf, "back": ids[2], f"s_{ids[2]}": "1", "name": "single"}); assert r.status_code == 200 and "exported" in r.text and "task 43" in r.text
    assert samples_page.samples_table(s)["matching"] == 0
    r = c.post("/admin/samples/export", data={"csrf": csrf, "all": "pending"}); assert r.status_code == 400   # nothing pending any more
    # link to the CVAT tasks page
    pg = c.get("/admin/samples"); assert f'href="{url}/tasks"' in pg.text and 'target="_blank"' in pg.text and 'rel="noopener noreferrer"' in pg.text
    assert f'{url}/tasks' in c.get(f"/admin/part/sample/{ids[0]}").text
    # --- export to training: only samples whose CVAT task is completed
    r = c.post("/admin/samples/training", data={"csrf": csrf}); assert r.status_code == 400 and "at least one" in r.text
    r = c.post("/admin/samples/training", data={"csrf": "x", f"s_{ids[0]}": "1"}); assert r.status_code == 403
    pg = c.get("/admin/samples"); assert f'name="s_{ids[0]}"' not in pg.text and "disabled" in pg.text and "not completed" not in pg.text.replace("Not ready: the CVAT task is not completed", "") and "0 ready for training" in pg.text   # job state 'in progress'
    r = c.post("/admin/samples/training", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 400 and not (d / "training_pool").exists()
    for rr in (c.post("/admin/samples/export", data={"csrf": csrf}), r):   # the error pages show the same counts as the page itself
        assert "0 ready for training" in rr.text and f'name="s_{ids[0]}"' not in rr.text
    w0 = c.get(f"/admin/part/sample/{ids[0]}").text; assert "Already exported" in w0 and "Need to review again" not in w0   # not completed in CVAT yet
    STATE["job_state"] = "completed"
    w1 = c.get(f"/admin/part/sample/{ids[0]}").text; assert "Need to review again? " in w1 and "Open CVAT" in w1 and "Already exported" not in w1 and f'href="{url}/tasks"' in w1   # ready: it can be reviewed again
    assert "Need to review again" in c.get(f"/admin/samples?open={ids[0]}").text   # the same on the list with the window already open
    pg = c.get("/admin/samples"); assert f'name="s_{ids[0]}"' in pg.text and "ready" in pg.text and "3 ready for training" in pg.text
    # the annotator changed task 42 in CVAT
    ann = json.loads(json.dumps(STATE["tasks"][42]["ann"])); fr0 = sorted(STATE["tasks"][42]["files"]).index(f"{ids[0]}.jpg")
    mine = [x for x in ann["shapes"] if x["frame"] == fr0]; ann["shapes"].remove(mine[0]); mine[1]["points"] = [20, 20, 120, 20, 120, 100, 20, 100]
    ann["shapes"].append({"type": "rectangle", "frame": fr0, "label_id": 500, "points": [1, 1, 5, 5], "outside": False})
    STATE["ann_override"] = ann
    r = c.post("/admin/samples/training", data={"csrf": csrf, f"s_{ids[0]}": "1", f"s_{ids[1]}": "1"}); assert r.status_code == 200 and "2 samples exported to training (" in r.text and 'Go to the <a href="/admin/training">Training page</a>' in r.text and r.text.index("exported to training (") > r.text.index("Samples reviewed") and "polygons)." in r.text and "1 shape in CVAT was not" in r.text, r.text[:400]
    pool = d / "training_pool"; assert sorted(x.name for x in (pool / "images").iterdir()) == sorted([f"{ids[0]}.jpg", f"{ids[1]}.jpg"])
    lab0 = (pool / "labels" / (ids[0] + ".txt")).read_text().split("\n")[:-1]; assert len(lab0) == 1 and lab0[0].split()[0] in {str(classes.index("main_board")), str(classes.index("cable"))}
    assert abs(float(lab0[0].split()[1]) - 20 / 400) < 1e-4 and abs(float(lab0[0].split()[2]) - 20 / 300) < 1e-4   # the CVAT polygon, normalised by the photo size
    assert "main_board" not in (d / "dataset_log" / "labels" / (ids[0] + ".txt")).read_text() and len((d / "dataset_log" / "labels" / (ids[0] + ".txt")).read_text().split("\n")) == 3   # the operator's original is untouched
    rows = list(__import__("csv").DictReader(open(pool / "metadata.csv"))); assert len(rows) == 2 and {x["status"] for x in rows} == {"validated"}
    assert {x["id"]: x["status"] for x in samples_page.samples_table(s)["reviewed"]} == {ids[2]: "in_cvat"}   # the two sent to training left the table
    pgr = c.get("/admin/samples").text; assert ids[2] in pgr and f'name="s_{ids[0]}"' not in pgr and f'/admin/part/sample/{ids[0]}' not in pgr and "1 sample reviewed" in pgr
    assert "in training" in c.get(f"/admin/part/sample/{ids[0]}").text.replace("\n", " ") or "Already exported" in c.get(f"/admin/part/sample/{ids[0]}").text   # its window still opens
    r = c.post("/admin/samples/training", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 400   # not twice
    STATE.pop("ann_override")
    r = c.post("/admin/samples/training", data={"csrf": csrf, "all": "reviewed"}); assert r.status_code == 200 and "1 sample exported" in r.text and len(list((pool / "images").iterdir())) == 3
    # --- "Go back to review" on a photo of the training pool
    ret = lambda sid, tok=None: c.post("/admin/training/return", data={"csrf": tok or csrf, "sample": sid})
    assert ret(ids[0], "x").status_code == 403 and ret("nope").status_code == 400 and ret("..%2Fx").status_code == 400
    r = ret(ids[0]); assert r.status_code == 303 and r.headers["location"] == f"/admin/samples?open={ids[0]}"
    assert not (pool / "images" / f"{ids[0]}.jpg").exists() and not (pool / "labels" / f"{ids[0]}.txt").exists() and len(list((pool / "images").iterdir())) == 2
    assert ids[0] not in open(pool / "metadata.csv").read() and (d / "dataset_log" / "images" / f"{ids[0]}.jpg").exists()   # the operator's original stays
    assert samples_page.ExportStore(d / "samples.db").training().keys() == {ids[1], ids[2]}
    assert {x["id"]: x["status"] for x in samples_page.samples_table(s)["reviewed"]} == {ids[0]: "in_cvat"}   # back in the reviewed table (ids[1] and ids[2] are in training)
    po = c.get(r.headers["location"]); assert po.status_code == 200 and "Need to review again? " in po.text and "Open CVAT" in po.text and f'name="s_{ids[0]}"' in po.text   # ready again, and its window is open
    assert ret(ids[0]).status_code == 400   # it is not in the pool any more
    r = c.post("/admin/samples/training", data={"csrf": csrf, f"s_{ids[0]}": "1"}); assert r.status_code == 200 and f"{ids[0]}.jpg" in [x.name for x in (pool / "images").iterdir()]   # it can be exported to training again
    from fada_server.admin import AdminLog
    assert any(e[3] == f"training_return:{ids[0]}" and e[1] == "ana" for e in AdminLog(d).all())   # the return is in the admin log
    r = c.post("/admin/cvat/remove", data={"csrf": csrf, "current": PW}); assert r.status_code == 200 and "removed" in r.text and not adm.cvat_token_of(d / "admins.yaml", "ana")
    # admin log records the exports
    ev = [e[3] for e in c.app.state.admin_log.rows()] if hasattr(c.app.state, "admin_log") else []
    print("ok: samples page and CVAT export (fake CVAT)")


if __name__ == "__main__":
    main()
