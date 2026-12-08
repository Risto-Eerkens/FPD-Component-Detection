"""Installs the SAM annotation function in CVAT (Nuclio) for the model and hardware the root chose in Edit profile"""
import json
import os
import re
import shutil
import subprocess
import sys
import time
from pathlib import Path

try:
    import psutil
except ImportError:   # pragma: no cover
    psutil = None

WEIGHTS = {"b": ("vit_b", "sam_vit_b_01ec64.pth"), "l": ("vit_l", "sam_vit_l_0b3195.pth"), "h": ("vit_h", "sam_vit_h_4b8939.pth")}
UUID_RE = re.compile(r"^GPU-[0-9a-fA-F-]{8,64}$")
SRC_REL = Path("serverless/pytorch/facebookresearch/sam/nuclio")
RUNNER = Path(__file__).resolve().parent.parent / "tools" / "sam_install_run.py"


class InstallError(Exception):
    pass


NUCTL_VERSION = "1.16.3"   # fallback: the nuclio of CVAT v2.74.0


def nuctl_version(cvat):
    """nuctl must be the version of the nuclio dashboard that CVAT starts (components/serverless/docker-compose.serverless.yml)."""
    try:
        m = re.search(r"nuclio/dashboard:(\d+\.\d+\.\d+)", (Path(cvat) / "components/serverless/docker-compose.serverless.yml").read_text())
    except OSError:
        m = None
    return m.group(1) if m else NUCTL_VERSION


def nuctl_url(cvat):
    v = nuctl_version(cvat)
    return f"https://github.com/nuclio/nuclio/releases/download/{v}/nuctl-{v}-linux-amd64"


def find_nuctl(configured, cvat):
    """The nuctl program: the path in config.yaml if it works, else (any PC) a file nuctl* in the CVAT folder or in the home folder, or `nuctl` in the PATH."""
    cands = []
    if configured:
        cands.append(Path(configured).expanduser())
    for folder in (Path(cvat).expanduser(), Path.home()):
        if folder.is_dir():
            cands += sorted(folder.glob("nuctl*"), reverse=True)
    on_path = shutil.which("nuctl")
    if on_path:
        cands.append(Path(on_path))
    for c in cands:
        if c.is_file() and os.access(c, os.X_OK):
            return c
    return None


def paths(cfg):
    """(nuctl, cvat folder) from admin.cvat in config.yaml; InstallError with the reason when they are not usable."""
    cfg = cfg or {}
    cvat = Path(cfg.get("dir") or "~/cvat").expanduser()   # the same default as the CVAT card (cvat_setup.cvat_dir)
    if not cvat.is_dir():
        raise InstallError(f"CVAT was not found in {cvat}: install it with the CVAT card first (or set CVAT_DIR in the .env file).")
    nuctl = find_nuctl(cfg.get("nuctl"), cvat)
    if nuctl is None:
        raise InstallError(f"The nuctl program was not found (looked at admin.cvat.nuctl, in {cvat}, in the home folder and in the PATH). "
                           f"Download it once (the version of the nuclio that CVAT starts): curl -L -o {cvat}/nuctl-{nuctl_version(cvat)}-linux-amd64 {nuctl_url(cvat)} && chmod +x {cvat}/nuctl-{nuctl_version(cvat)}-linux-amd64")
    if not (cvat / SRC_REL / "function.yaml").is_file():
        raise InstallError(f"The CVAT SAM function was not found in {cvat / SRC_REL}.")
    return nuctl, cvat


def _swap(text, old, new, what):
    if old not in text:
        raise InstallError(f"The SAM function of this CVAT version looks different ({what} not found): it cannot be adapted automatically.")
    return text.replace(old, new)


def build_function(cvat, dst, model, gpu_id=""):
    """Copies the CVAT SAM function to `dst` for this model (and GPU) and returns the path of its yaml."""
    if model not in WEIGHTS:
        raise InstallError("Unknown SAM model.")
    if gpu_id and not UUID_RE.match(gpu_id):
        raise InstallError("The GPU id does not look like a GPU UUID.")
    mtype, wfile = WEIGHTS[model]
    src, dst = Path(cvat) / SRC_REL, Path(dst)
    if dst.exists():
        shutil.rmtree(dst)
    shutil.copytree(src, dst)
    yml = dst / ("function-gpu.yaml" if gpu_id else "function.yaml")
    t = yml.read_text()
    t = _swap(t, "name: pth-facebookresearch-sam-vit-h", f"name: pth-facebookresearch-sam-{mtype.replace('_', '-')}", "the function name")
    t = _swap(t, "cvat.pth.facebookresearch.sam.vit_h", f"cvat.pth.facebookresearch.sam.{mtype}", "the image name")
    t = _swap(t, "sam_vit_h_4b8939.pth", wfile, "the weights file")
    t = _swap(t, "    name: Segment Anything\n", f"    name: Segment Anything ViT-{model.upper()}\n", "the display name")
    if gpu_id:
        t = _swap(t, "NVIDIA_VISIBLE_DEVICES=all", f"NVIDIA_VISIBLE_DEVICES={gpu_id}", "NVIDIA_VISIBLE_DEVICES")
    yml.write_text(t)
    h = dst / "model_handler.py"
    ht = _swap(h.read_text(), "sam_vit_h_4b8939.pth", wfile, "the weights path in model_handler.py")
    h.write_text(_swap(ht, '"vit_h"', f'"{mtype}"', "the model type in model_handler.py"))
    return yml


def commands(nuctl, yml):
    """The steps, as lists of words. `tolerant`: a failure is not an error (the project may exist already)."""
    return [{"argv": [str(nuctl), "create", "project", "cvat", "--platform", "local"], "tolerant": True},
            {"argv": [str(nuctl), "deploy", "--project-name", "cvat", "--path", str(Path(yml).parent), "--file", str(yml), "--platform", "local",
                      "--env", "CVAT_FUNCTIONS_REDIS_HOST=cvat_redis_ondisk", "--env", "CVAT_FUNCTIONS_REDIS_PORT=6666",
                      "--platform-config", '{"attributes": {"network": "cvat_cvat"}}'], "tolerant": False}]


class Installer:
    def __init__(self, data_dir, cfg):
        self.dir, self.cfg = Path(data_dir) / "sam_install", cfg or {}

    def status(self):
        """{state: 'none'|'running'|'done'|'failed', ...} from status.json (a runner that died without finishing counts as failed)."""
        f = self.dir / "status.json"
        if not f.exists():
            return {"state": "none"}
        try:
            st = json.loads(f.read_text())
        except (OSError, ValueError):
            return {"state": "failed", "error": "The status file cannot be read."}
        if st.get("state") == "running" and not self._alive(st):
            st = {**st, "state": "failed", "error": "The installation stopped before it finished (the server was restarted or the process was killed)."}
        return st

    @staticmethod
    def _alive(st):
        pid, ctime = st.get("pid"), st.get("ctime")
        if not pid:   # the runner has not written its PID yet (it starts in a moment)
            return time.time() - st.get("started", 0) < 15
        if psutil is None:
            return False
        try:
            p = psutil.Process(pid)
            return p.is_running() and p.status() != psutil.STATUS_ZOMBIE and (not ctime or abs(p.create_time() - ctime) < 2)
        except psutil.Error:
            return False

    def log_tail(self, lines=8):
        try:
            txt = (self.dir / "log.txt").read_bytes()[-6000:].decode("utf-8", "replace")
        except OSError:
            return []
        return [ln.strip()[:200] for ln in re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", txt).replace("\r", "\n").split("\n") if ln.strip()][-lines:]

    def preflight(self):
        return paths(self.cfg)

    def start(self, model, gpu_id=""):
        """Starts the installation in its own process. Raises InstallError when it cannot start."""
        if self.status()["state"] == "running":
            raise InstallError("An installation is already running.")
        nuctl, cvat = paths(self.cfg)
        self.dir.mkdir(parents=True, exist_ok=True)
        yml = build_function(cvat, self.dir / "function", model, gpu_id)
        (self.dir / "job.json").write_text(json.dumps({"model": model, "gpu": gpu_id, "steps": commands(nuctl, yml)}))
        (self.dir / "status.json").write_text(json.dumps({"state": "running", "step": 0, "steps": 2, "model": model, "gpu": gpu_id, "started": time.time(), "logged": False}))
        subprocess.Popen([sys.executable, str(RUNNER), str(self.dir)], cwd=str(self.dir), stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL, start_new_session=True)

    def mark_logged(self):
        f = self.dir / "status.json"
        try:
            st = json.loads(f.read_text()); st["logged"] = True; f.write_text(json.dumps(st))
        except (OSError, ValueError):
            pass
