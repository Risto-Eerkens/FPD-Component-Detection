"""Runs the SAM install steps of one job folder (job.json), one after the other, and writes status.json and log.txt there"""
import json
import os
import subprocess
import sys
import time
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


save()
env = {**os.environ, "DOCKER_BUILDKIT": "1"}
with open(d / "log.txt", "wb") as log:
    for i, step in enumerate(job["steps"], 1):
        save(step=i)
        log.write(f"\n$ {' '.join(step['argv'][:3])} ...\n".encode()); log.flush()
        try:
            rc = subprocess.run(step["argv"], cwd=str(d), env=env, stdin=subprocess.DEVNULL, stdout=log, stderr=subprocess.STDOUT).returncode
        except OSError as e:
            log.write(f"cannot run: {e}\n".encode()); rc = 127
        if rc != 0 and not step.get("tolerant"):
            save(state="failed", rc=rc, error=f"Step {i} failed (exit code {rc}). See the log.", ended=time.time())
            sys.exit(rc)
save(state="done", ended=time.time())
