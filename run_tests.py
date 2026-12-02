"""Runs every test script of common/, client/ and server/ (CPU only, no GPU needed) and prints one line each: python run_tests.py [common|client|server]"""
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
env = {**os.environ, "CUDA_VISIBLE_DEVICES": ""}
only = sys.argv[1:] or ["common", "client", "server"]
bad = 0
for pkg in only:
    for t in sorted((ROOT / pkg / "tests").glob("test_*.py")):
        r = subprocess.run([sys.executable, str(t)], cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=1800)
        last = (r.stdout.strip().splitlines() or r.stderr.strip().splitlines() or [""])[-1][:110]
        ok = r.returncode == 0
        bad += not ok
        print(f"{'ok  ' if ok else 'FAIL'} {pkg}/{t.name}: {last}", flush=True)
sys.exit(1 if bad else 0)
