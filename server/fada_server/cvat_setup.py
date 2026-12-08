"""Status, start and installation of CVAT (the annotation tool) from the admin site: Edit profile -> CVAT"""
import json
import os
import re
import shutil
import socket
import subprocess
import sys
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

from .sam_install import Installer, InstallError

CVAT_TAG = "v2.74.0"   # the release the SAM adaptation (sam_install.build_function) was checked against
CVAT_REPO = "https://github.com/cvat-ai/cvat.git"
COMPOSE = ("docker-compose.yml", "components/serverless/docker-compose.serverless.yml")   # the serverless file is what SAM (nuclio) needs
RUNNER = Path(__file__).resolve().parent.parent / "tools" / "cvat_setup_run.py"
MIN_FREE_GB = 15
ADMIN_USER = "cvat_admin"


def cvat_dir(cfg):
    return Path((cfg or {}).get("dir") or "~/cvat").expanduser()


def api_url(cfg):
    return ((cfg or {}).get("url") or "http://localhost:8080").rstrip("/")


def link_url(cfg):
    """Where the BROWSER opens CVAT (same rule as the Samples page)."""
    return ((cfg or {}).get("public_url") or api_url(cfg)).rstrip("/")


def cvat_host(cfg):
    """CVAT answers only to the host name it was started with (CVAT_HOST): the one in public_url, else the one in url."""
    return urllib.parse.urlparse(link_url(cfg)).hostname or "localhost"


def lan_ip():
    """The address of this PC on the local network, None without one (nothing is sent: UDP only picks the route)."""
    try:
        with socket.socket(socket.AF_INET, socket.SOCK_DGRAM) as s:
            s.connect(("192.0.2.1", 9))
            ip = s.getsockname()[0]
    except OSError:
        return None
    return None if ip.startswith("127.") else ip


def _is_default(cfg):
    """True while the address is the shipped 'localhost' one (a CVAT installed like that cannot be opened from another PC)."""
    return not cfg.get("public_url") and urllib.parse.urlparse(api_url(cfg)).hostname == "localhost"


def probe(cfg, timeout=3):
    """('running', version) | ('wrong_host', '') | ('down', reason)."""
    try:
        with urllib.request.urlopen(api_url(cfg) + "/api/server/about", timeout=timeout) as r:
            try:
                ver = json.loads(r.read(4000).decode("utf-8", "replace")).get("version", "")
            except ValueError:
                ver = ""
            return "running", ver
    except urllib.error.HTTPError as e:
        return ("wrong_host", "") if e.code == 404 else ("down", f"HTTP {e.code}")
    except (urllib.error.URLError, OSError, ValueError) as e:
        return "down", str(getattr(e, "reason", e))[:120]


def _run(argv, timeout=15):
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout, stdin=subprocess.DEVNULL)
        return p.returncode, (p.stdout or "") + (p.stderr or "")
    except (OSError, subprocess.TimeoutExpired) as e:
        return 127, str(e)


def local_state(cfg):
    """'present' (a CVAT container exists but does not answer), 'checkout' (the code is there, never started) or 'absent'."""
    rc, out = _run(["docker", "ps", "-a", "--filter", "name=cvat_server", "--format", "{{.Names}}"])
    if rc == 0 and out.strip():
        return "present"
    return "checkout" if (cvat_dir(cfg) / COMPOSE[0]).is_file() else "absent"


def docker_problem():
    """None when Docker works for the user that runs this server, else what to do (needs sudo: the site cannot do it)."""
    if not shutil.which("docker"):
        return "Docker is not installed. Install Docker Engine and the compose plugin (see docs.docker.com/engine/install), then reload this page."
    rc, out = _run(["docker", "info"], timeout=20)
    if rc != 0:
        if "permission denied" in out.lower():
            return "The user that runs this server cannot use Docker. As an administrator run: sudo usermod -aG docker $USER, then restart this server."
        return "Docker does not answer (is the docker service running?): " + out.strip().splitlines()[-1][:160] if out.strip() else "Docker does not answer."
    rc, _out = _run(["docker", "compose", "version"])
    return None if rc == 0 else "The Docker compose plugin is missing (package docker-compose-plugin)."


def free_gb(path):
    p = Path(path)
    while not p.exists() and p != p.parent:
        p = p.parent
    return shutil.disk_usage(p).free / 1e9


def steps_for(cfg):
    """The steps of the runner for this machine (no secrets here: the account password is made by the runner and never written to job.json)."""
    d = cvat_dir(cfg)
    steps = []
    if not (d / COMPOSE[0]).is_file():
        steps.append({"title": "Download CVAT " + CVAT_TAG, "argv": ["git", "clone", "--depth", "1", "--branch", CVAT_TAG, CVAT_REPO, str(d)]})
    files = []
    for f in COMPOSE:
        files += ["-f", f]
    steps.append({"title": "Start CVAT (the first start downloads several GB of images)", "argv": ["docker", "compose", *files, "up", "-d"], "cwd": str(d), "env": {"CVAT_HOST": cvat_host(cfg)}})
    steps.append({"title": "Wait until CVAT answers", "wait_url": api_url(cfg) + "/api/server/about", "seconds": 900})
    steps.append({"title": "Create the first CVAT account", "superuser": ADMIN_USER, "container": "cvat_server", "link": link_url(cfg)})
    return steps


class Setup:
    """Same status file idea as sam_install.Installer (folder data/cvat_setup)."""

    def __init__(self, data_dir, cfg):
        self.dir, self.cfg = Path(data_dir) / "cvat_setup", cfg or {}
        self._i = Installer(data_dir, cfg)   # only for its status/alive logic
        self._i.dir = self.dir
        saved = self.dir / "url"   # the network address a new installation was made with
        if saved.is_file() and _is_default(self.cfg):
            self.cfg["url"] = saved.read_text().strip()

    def use_network_address(self):
        """Before a NEW installation: the network address instead of localhost, remembered for the next starts."""
        ip = lan_ip() if _is_default(self.cfg) and local_state(self.cfg) != "present" else None
        if ip:
            self.cfg["url"] = f"http://{ip}:{urllib.parse.urlparse(api_url(self.cfg)).port or 8080}"
            (self.dir / "url").write_text(self.cfg["url"])

    def status(self):
        return self._i.status()

    def log_tail(self, lines=8):
        return self._i.log_tail(lines)

    def mark_logged(self):
        self._i.mark_logged()

    def credentials(self):
        """The CVAT account made at the end of an installation, shown on the site once"""
        f, shown = self.dir / "creds.json", self.dir / "creds.shown"
        if shown.exists():
            return None
        try:
            c = json.loads(f.read_text())
        except (OSError, ValueError):
            return None
        shown.write_text("1")
        return c

    def preflight(self):
        bad = docker_problem()
        if bad:
            raise InstallError(bad)
        if local_state(self.cfg) != "present":
            need = MIN_FREE_GB
            if free_gb(cvat_dir(self.cfg).parent) < need:
                raise InstallError(f"Less than {need} GB free where CVAT goes ({cvat_dir(self.cfg).parent}). CVAT and the SAM image need several GB (estimate).")
            if not (cvat_dir(self.cfg) / COMPOSE[0]).is_file() and not shutil.which("git"):
                raise InstallError("git is not installed: it is needed to download CVAT (sudo apt install git / sudo dnf install git).")
            d = cvat_dir(self.cfg)
            if d.exists() and not (d / COMPOSE[0]).is_file() and any(d.iterdir()):
                raise InstallError(f"{d} exists but is not a CVAT folder: it will not be overwritten. Move it away or set admin.cvat.dir in config.yaml.")

    def start(self):
        if self.status()["state"] == "running":
            raise InstallError("A CVAT start or installation is already running.")
        self.preflight()
        self.dir.mkdir(parents=True, exist_ok=True)
        self.use_network_address()
        steps = steps_for(self.cfg)
        (self.dir / "job.json").write_text(json.dumps({"steps": steps}))
        (self.dir / "status.json").write_text(json.dumps({"state": "running", "step": 0, "steps": len(steps), "title": "", "started": time.time(), "logged": False}))
        for n in ("creds.json", "creds.shown"):   # a new installation makes new credentials
            (self.dir / n).unlink(missing_ok=True)
        subprocess.Popen([sys.executable, str(RUNNER), str(self.dir)], cwd=str(self.dir), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)
