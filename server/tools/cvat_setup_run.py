"""Runs the steps of one CVAT setup job folder (job.json), writes status.json and log.txt there"""
import json
import os
import secrets
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

try:
    import psutil
except ImportError:
    psutil = None

d = Path(sys.argv[1])
job = json.loads((d / "job.json").read_text())
status = json.loads((d / "status.json").read_text())
status.update(pid=os.getpid(), ctime=psutil.Process().create_time() if psutil else 0)


def save(**k):
    status.update(k)
    tmp = d / "status.json.tmp"   # written whole, then renamed: the site never reads a half-written file
    tmp.write_text(json.dumps(status))
    os.replace(tmp, d / "status.json")


def fail(i, msg, rc=1):
    save(state="failed", rc=rc, error=msg, ended=time.time())
    sys.exit(rc)


def answers(url):
    try:
        with urllib.request.urlopen(url, timeout=5):
            return True
    except (urllib.error.URLError, OSError, ValueError):
        return False


save()
with open(d / "log.txt", "wb") as log:
    def say(t):
        log.write(t.encode()); log.flush()

    for i, step in enumerate(job["steps"], 1):
        save(step=i, title=step.get("title", ""))
        say(f"\n== {step.get('title', '')}\n")
        if "wait_url" in step:
            end = time.time() + step.get("seconds", 600)
            while time.time() < end and not answers(step["wait_url"]):
                time.sleep(5)
            if not answers(step["wait_url"]):
                say("CVAT did not answer in time.\n")
                fail(i, f"Step {i}: CVAT did not answer at {step['wait_url']} in time. See the log (docker compose logs in the CVAT folder).")
            continue
        if "superuser" in step:
            pw = secrets.token_urlsafe(12)
            env = {**os.environ, "DJANGO_SUPERUSER_PASSWORD": pw}
            argv = ["docker", "exec", "-e", "DJANGO_SUPERUSER_PASSWORD", "-w", "/home/django", step["container"], "python3", "manage.py", "createsuperuser", "--noinput",
                    "--username", step["superuser"], "--email", "admin@localhost"]
            out = subprocess.run(argv, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
            say(out.stdout.replace(pw, "***"))
            if out.returncode == 0:
                for name, text in (("creds.json", json.dumps({"username": step["superuser"], "password": pw})),
                                   ("cvat_credentials.txt", f"CVAT credentials (created by the FADA server)\n\nAddress:  {step.get('link', '')}\nUser:     {step['superuser']}\nPassword: {pw}\n\nNext step: sign in, open your name (top right) -> Profile -> Security, create a token and paste it in the FADA server: Edit profile -> CVAT token.\nKeep this file private.\n")):
                    fd = os.open(d / name, os.O_WRONLY | os.O_CREAT | os.O_TRUNC, 0o600)
                    with os.fdopen(fd, "w") as f:
                        f.write(text)
            else:
                say("The account was not created (it may exist already).\n")
            continue
        env = {**os.environ, **step.get("env", {})}
        try:
            rc = subprocess.run(step["argv"], cwd=step.get("cwd") or str(d), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as e:
            say(f"cannot run: {e}\n"); rc = 127
        if rc != 0:
            fail(i, f"Step {i} failed (exit code {rc}). See the log.", rc)
save(state="done", ended=time.time())
