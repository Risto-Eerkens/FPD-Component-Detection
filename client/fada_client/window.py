"""The operator window: a native window (pywebview, the web engine of the system) that shows the operator page of the local API"""
import argparse
import json
import os
import signal
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

HERE = Path(__file__).resolve().parent
LOADING = """<!doctype html><meta charset="utf-8"><title>FADA</title>
<style>@keyframes spin{to{transform:rotate(360deg)}} @keyframes dot{0%%,20%%{opacity:.15}40%%,100%%{opacity:1}} .ld{display:flex;align-items:center;justify-content:center;gap:14px;margin-top:22px;color:#c9d6e6} .sp{width:30px;height:30px;border:4px solid rgba(255,255,255,.15);border-top-color:#00a7be;border-radius:50%%;animation:spin 1s linear infinite} .ld i{font-style:normal;animation:dot 1.2s infinite} .ld i:nth-of-type(2){animation-delay:.2s} .ld i:nth-of-type(3){animation-delay:.4s}</style>
<body style="margin:0;background:#09182f;color:#fff;font:18px 'Helvetica Neue',Helvetica,Arial,sans-serif;height:100vh;display:flex;align-items:center;justify-content:center">
<div style="text-align:center"><div style="font-size:34px;font-weight:700;color:#6acfe4">FADA</div><div style="margin-top:6px;font-size:13px;letter-spacing:.14em;color:#9fb3c8">FLAT PANEL DISPLAY DISASSEMBLY AUTOMATION</div>%s</div></body>"""
SPINNER = '<div class="ld"><div class="sp"></div><span>Loading<i>.</i><i>.</i><i>.</i></span></div>'   # the start screen: the name, a turning wheel and Loading
def failure(text):
    return LOADING % f'<p style="margin:22px 0 0;max-width:520px">{text}</p>'   # only when the start fails: the reason



def config_file():
    """Where this station keeps its token: the user's config folder (XDG on Linux, APPDATA on Windows)."""
    base = os.environ.get("APPDATA") if os.name == "nt" else (os.environ.get("XDG_CONFIG_HOME") or str(Path.home() / ".config"))
    return Path(base or Path.home()) / "fada" / "station.json"


class TokenApi:
    """Called from the page: keeps the station token and settings in a file only this user can read"""

    def __init__(self, path=None):
        self.path = Path(path) if path else config_file()

    def _read(self):
        try:
            d = json.loads(self.path.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def _write(self, d):
        self.path.parent.mkdir(parents=True, exist_ok=True)
        tmp = self.path.with_suffix(".tmp")
        fd = os.open(tmp, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
        with os.fdopen(fd, "w") as f:
            json.dump(d, f)
        os.replace(tmp, self.path)

    def get_token(self):
        return self._read().get("token", "")

    def set_token(self, token):
        d = self._read(); d["token"] = str(token or "").strip(); self._write(d)
        return True

    def forget_token(self):
        d = self._read(); d.pop("token", None); self._write(d)   # the settings stay
        return True

    def get_settings(self):
        s = self._read().get("settings")
        return s if isinstance(s, dict) else None

    def set_settings(self, settings):
        if not isinstance(settings, dict):
            return False
        d = self._read(); d["settings"] = {str(k): v for k, v in settings.items() if isinstance(v, (int, float, str, bool))}; self._write(d)
        return True

    def export_json(self, folder, filename, text):
        """Saves an exported coordinates file (the page builds the JSON) in `folder` (default: FADA_exports in the home folder). Returns the full path."""
        import re
        if not re.fullmatch(r"[A-Za-z0-9_.-]{1,120}\.json", str(filename)) or ".." in str(filename):
            raise ValueError("invalid file name")
        d = Path(str(folder).strip()).expanduser() if str(folder or "").strip() else Path.home() / "FADA_exports"
        d.mkdir(parents=True, exist_ok=True)
        out = d / filename
        tmp = out.with_suffix(".tmp")
        tmp.write_text(str(text), encoding="utf-8")
        os.replace(tmp, out)
        return str(out)

    def check_folder(self, folder):
        """The folder for the exported coordinates: made if it does not exist and tested with a small file"""
        d = Path(str(folder).strip()).expanduser() if str(folder or "").strip() else Path.home() / "FADA_exports"
        d.mkdir(parents=True, exist_ok=True)
        probe = d / ".fada_write_test"
        probe.write_text("ok")
        probe.unlink()
        return str(d)

    def _dialog(self, kind, **options):
        import webview
        return webview.windows[0].create_file_dialog(getattr(webview.FileDialog, kind), **options)

    def pick_token_file(self):
        """The operator chooses a token file; returns {"name", "text"} or None. The path stays here, for delete_token_file."""
        chosen = self._dialog("OPEN", allow_multiple=False, file_types=("FADA token file (*.fada)", "All files (*.*)"))
        if not chosen:
            return None
        p = Path(chosen[0])
        if p.stat().st_size > 4000:
            raise ValueError("this is not a FADA token file")
        self._picked = p
        return {"name": p.name, "text": p.read_text(encoding="utf-8")}

    def delete_token_file(self):
        """Deletes the file chosen last (after it was used). False when it cannot be deleted (for example a read-only pen)."""
        p, self._picked = getattr(self, "_picked", None), None
        try:
            p.unlink()
            return True
        except (AttributeError, OSError):
            return False

    def pick_folder(self, current=""):
        """The operator chooses the export folder, starting in the one in use ('' = the default, made if needed); '' when the choice is cancelled."""
        try:
            start = self.check_folder(current)
        except OSError:   # the folder in use is gone (for example a pen that was taken out)
            start = str(Path.home())
        chosen = self._dialog("FOLDER", directory=start)
        return str(chosen[0]) if chosen else ""

    def get_hostname(self):
        """The name of this PC as a suggestion for the station name (lower-case letters, digits, - and _)."""
        import re
        import socket
        return re.sub(r"[^a-z0-9_-]+", "-", socket.gethostname().lower()).strip("-")[:32]


def port_open(host, port):
    try:
        with socket.create_connection((host, port), timeout=0.5):
            return True
    except OSError:
        return False


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", default="http://127.0.0.1:8000/app?shell=1")
    ap.add_argument("--start-api", action="store_true", help="start client/run_station.py and stop it when the window closes")
    ap.add_argument("--api-script", default=str(HERE.parent / "run_station.py"), help=argparse.SUPPRESS)   # for the tests
    ap.add_argument("--device", default=None, help="passed to run_station.py (cpu, auto, 0)")
    ap.add_argument("--central", default=None, help="address of the central server, passed to run_station.py (so the token request reaches the admin site)")
    ap.add_argument("--fullscreen", action="store_true")
    ap.add_argument("--width", type=int, default=1200)
    ap.add_argument("--height", type=int, default=800)
    ap.add_argument("--wait-s", type=int, default=240, help="how long to wait for the API to answer (it loads the models first)")
    ap.add_argument("--close-after", type=float, default=0, help=argparse.SUPPRESS)   # for the tests
    a = ap.parse_args()
    try:
        import webview
    except ImportError:
        sys.exit("pywebview is not installed:  pip install pywebview")
    u = urlparse(a.url)
    host, port = u.hostname or "127.0.0.1", u.port or 80
    proc = None
    if a.start_api:
        if port_open(host, port):
            sys.exit(f"Something already answers on {host}:{port}: stop it first, or run without --start-api.")
        cmd = [sys.executable, a.api_script, "--port", str(port)] + (["--device", a.device] if a.device else []) + (["--central", a.central] if a.central else [])
        proc = subprocess.Popen(cmd, cwd=str(HERE.parent.parent), stdin=subprocess.DEVNULL, start_new_session=True)   # its own process group: stopped by PID when the window closes
    elif not port_open(host, port):
        print(f"Nothing answers on {host}:{port} yet: the window waits for it (start the API with python client/run_station.py).", flush=True)

    window = webview.create_window("FADA - operator", html=LOADING % SPINNER, width=a.width, height=a.height, fullscreen=a.fullscreen, js_api=TokenApi())

    def wait_and_load():
        t0 = time.time()
        while not port_open(host, port):
            if proc is not None and proc.poll() is not None:
                window.load_html(failure(f"The API stopped (exit code {proc.returncode}). Look at the terminal."))
                return
            if time.time() - t0 > a.wait_s:
                window.load_html(failure(f"The API did not answer in {a.wait_s} s."))
                return
            time.sleep(0.5)
        window.load_url(a.url)
        if a.close_after:
            time.sleep(a.close_after)
            window.destroy()

    try:
        webview.start(wait_and_load)
    finally:
        if proc is not None and proc.poll() is None:
            if os.name == "nt":   # Windows has no process groups or SIGKILL: stop the API and its children by PID
                subprocess.run(["taskkill", "/PID", str(proc.pid), "/T", "/F"], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
            else:
                try:
                    os.killpg(proc.pid, signal.SIGTERM)   # by PID of its group, never by name
                    proc.wait(timeout=15)
                except (ProcessLookupError, subprocess.TimeoutExpired):
                    try:
                        os.killpg(proc.pid, signal.SIGKILL)
                    except ProcessLookupError:
                        pass


if __name__ == "__main__":
    main()
