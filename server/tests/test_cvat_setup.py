"""Run from fpd-pipeline: python server/tests/test_cvat_setup.py"""
import json
import os
import stat
import sys
import tempfile
import threading
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from fada_server import cvat_setup
from test_admin import PW, login, make

READY = {"up": False}


def network_address():
    """A new installation takes the network address instead of localhost and a restart of the server keeps it."""
    d, keep = tempfile.mkdtemp(), (cvat_setup.lan_ip, cvat_setup.local_state)
    cvat_setup.lan_ip, cvat_setup.local_state = lambda: "10.1.2.3", lambda c: "absent"
    try:
        cfg = {"url": "http://localhost:8080"}
        s = cvat_setup.Setup(d, cfg); s.dir.mkdir(parents=True); s.use_network_address()
        assert cfg["url"] == "http://10.1.2.3:8080" and cvat_setup.cvat_host(cfg) == "10.1.2.3"
        again = {"url": "http://localhost:8080"}; cvat_setup.Setup(d, again); assert again == cfg
        own = {"url": "http://cvat.lab:8080"}; cvat_setup.Setup(d, own); assert own["url"] == "http://cvat.lab:8080"   # a chosen address is never replaced
        cvat_setup.local_state = lambda c: "present"; old = {"url": "http://localhost:8080"}
        s = cvat_setup.Setup(tempfile.mkdtemp(), old); s.use_network_address(); assert old["url"] == "http://localhost:8080"   # an installed CVAT is not moved
    finally:
        cvat_setup.lan_ip, cvat_setup.local_state = keep


class Fake(BaseHTTPRequestHandler):
    def do_GET(self):
        ok = READY["up"] and self.path == "/api/server/about"
        self.send_response(200 if ok else 503); self.end_headers()
        if ok:
            self.wfile.write(b'{"version": "2.74.0"}')

    def log_message(self, *a):
        pass


def fake_bin(root, calls):
    b = Path(root) / "bin"; b.mkdir()
    (b / "git").write_text(f'#!/bin/bash\necho "git $@" >> "{calls}"\nd="${{@: -1}}"\nmkdir -p "$d/components/serverless"\ntouch "$d/docker-compose.yml" "$d/components/serverless/docker-compose.serverless.yml"\n')
    (b / "docker").write_text(f'#!/bin/bash\necho "docker $@ | CVAT_HOST=$CVAT_HOST pw_in_env=${{DJANGO_SUPERUSER_PASSWORD:+yes}}" >> "{calls}"\n'
                              f'if [ "$1" = ps ]; then exit 0; fi\nif [ "$1" = compose ] && [ "$2" = up ]; then touch "{root}/up"; fi\nexit 0\n')
    for f in b.iterdir():
        f.chmod(f.stat().st_mode | stat.S_IEXEC)
    return b


def main():
    network_address()
    root = Path(tempfile.mkdtemp()); calls = root / "calls.txt"
    srv = HTTPServer(("127.0.0.1", 0), Fake); threading.Thread(target=srv.serve_forever, daemon=True).start()
    url = f"http://127.0.0.1:{srv.server_address[1]}"
    os.environ["PATH"] = str(fake_bin(root, calls)) + os.pathsep + os.environ["PATH"]
    cvat_setup.MIN_FREE_GB = 0
    cfg = {"url": url, "dir": str(root / "cvat"), "public_url": "http://cvat.example:8080"}
    # unit: the host CVAT must be started with, the link, the probe
    assert cvat_setup.cvat_host(cfg) == "cvat.example" and cvat_setup.link_url(cfg) == "http://cvat.example:8080" and cvat_setup.cvat_host({}) == "localhost"
    assert cvat_setup.probe(cfg)[0] == "down" and cvat_setup.local_state(cfg) == "absent"
    steps = cvat_setup.steps_for(cfg)
    assert steps[0]["argv"][:2] == ["git", "clone"] and cvat_setup.CVAT_TAG in steps[0]["argv"] and "docker-compose.serverless.yml" in " ".join(steps[1]["argv"]) and steps[1]["env"] == {"CVAT_HOST": "cvat.example"}
    assert all("password" not in json.dumps(s).lower() for s in steps)   # no secret in the job
    # the site: the card is loaded in the profile page
    s, c, tok, d = make({"cvat": cfg})
    login(c); csrf = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    assert 'hx-get="/admin/part/cvatsetup"' in c.get("/admin/profile").text
    pg = c.get("/admin/part/cvatsetup").text; assert "CVAT is not installed" in pg and "Install CVAT" in pg
    assert c.post("/admin/cvat/setup", data={"csrf": "bad", "current": PW}).status_code == 403
    assert "password" in c.post("/admin/cvat/setup", data={"csrf": csrf, "current": "wrong"}).text.lower() and "git clone" not in (calls.read_text() if calls.exists() else "")   # wrong password: nothing ran
    # the install: runs in its own process
    r = c.post("/admin/cvat/setup", data={"csrf": csrf, "current": PW}); assert "Started." in r.text and "Working: step" in r.text
    assert "already running" in c.post("/admin/cvat/setup", data={"csrf": csrf, "current": PW}).text
    time.sleep(1.5); READY["up"] = True
    ins = c.app.state.cvat_setup
    for _ in range(60):
        if ins.status()["state"] != "running": break
        time.sleep(0.5)
    assert ins.status()["state"] == "done", (ins.status(), ins.log_tail(20))
    pg = c.get("/admin/part/cvatsetup").text
    assert "CVAT is running" in pg and "version 2.74.0" in pg and 'href="http://cvat.example:8080"' in pg and "shown only once" in pg and "cvat_admin" in pg and 'download="cvat_credentials.txt"' in pg and "Password%3A%20" in pg and "cvat_admin" in pg.split("data:text/plain")[1]   # a downloadable file with address, user and password # the account password is shown once
    assert "shown only once" not in c.get("/admin/part/cvatsetup").text   # and never again on the site
    f = ins.dir / "cvat_credentials.txt"; assert f.exists() and oct(f.stat().st_mode & 0o777) == "0o600" and "User:     cvat_admin" in f.read_text() and "Address:  http://cvat.example:8080" in f.read_text()   # but the file stays on the server, readable only by its owner
    log = calls.read_text(); assert "git clone" in log and "CVAT_HOST=cvat.example" in log and "pw_in_env=yes" in log
    assert "docker exec -e DJANGO_SUPERUSER_PASSWORD" in log and (ins.dir / "log.txt").exists()
    cmd = [l for l in log.splitlines() if "createsuperuser" in l][0]; assert "pw_in_env=yes" in cmd   # the password reaches docker through the environment only
    # a stopped CVAT whose files are there: "Start", not "Install"
    READY["up"] = False
    pg = c.get("/admin/part/cvatsetup").text; assert "Start CVAT" in pg and "Install CVAT" not in pg
    # an existing folder that is not CVAT is never overwritten
    cfg2 = {**cfg, "dir": str(root / "other")}; (root / "other").mkdir(); (root / "other" / "mine.txt").write_text("x")
    try: cvat_setup.Setup(d, cfg2).preflight(); assert False
    except Exception as e: assert "not a CVAT folder" in str(e)
    # Docker missing or not allowed: the site says what to do instead of failing
    old = os.environ["PATH"]; os.environ["PATH"] = "/nonexistent"
    assert "not installed" in cvat_setup.docker_problem(); os.environ["PATH"] = old
    print("ok: CVAT setup")


if __name__ == "__main__":
    main()
