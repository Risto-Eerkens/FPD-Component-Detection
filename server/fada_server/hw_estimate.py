"""Rough estimate of how long SAM takes per photo on this server"""
import os
import subprocess
import sys
import threading
import time

from fada_common.cpu_speed import PROBE

SAM_CPU_REF = {"b": 7.1, "l": 17.1, "h": 24.2}   # 12 threads (what the SAM inside CVAT uses), Ryzen 5 5600H, 2026-11-23
SAM_WORK = {"b": 2630.0, "l": 6340.0, "h": 10200.0}
CPU_REF = {"cores": 6, "ghz": 4.2}
SAM_GPU_REF_B = 0.8          # ViT-B, fp32, GTX 1650
GPU_REF_TFLOPS = 2.98
SAM_NAMES = {"b": "ViT-B (small)", "l": "ViT-L (medium)", "h": "ViT-H (large)"}
GPU_MIN_GB = {"b": 3.0}      # ViT-B peaked at 2.7 GiB; ViT-H did not fit 4 GB in fp32


def cpu_info():
    """{name, cores (physical), threads, ghz (maximum clock, None when unknown)} of this machine."""
    name, cores, threads, ghz = "", None, os.cpu_count(), None
    try:
        import psutil
        cores = psutil.cpu_count(logical=False)
        clocks = [f.max for f in psutil.cpu_freq(percpu=True) if f.max]   # switched-off cores report 0: leave them out of the average
        ghz = round(sum(clocks) / len(clocks) / 1000, 2) if clocks else None
    except Exception:   # noqa: BLE001 - psutil missing or the clock cannot be read
        pass
    try:
        for line in open("/proc/cpuinfo"):
            if line.lower().startswith("model name"):
                name = line.split(":", 1)[1].strip()
                break
    except OSError:
        pass
    return {"name": name or "CPU", "cores": cores or threads, "threads": threads, "ghz": ghz}


GFLOPS_KEEP_S = 3600.0   # a measurement is kept for one hour (it varies by +-12 % from one moment to the next)
_G = {"t": 0.0, "v": None, "busy": False}


def _run_probe():
    """The probe runs in its own process (the server's own PyTorch settings stay untouched) and takes about 10 s."""
    r = subprocess.run([sys.executable, "-c", PROBE], capture_output=True, text=True, timeout=90, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
    return r.stdout


def gflops_now():
    """The last measurement of this CPU (GFLOPS, fp32 matrix multiplication with all threads), or None when there is none or it is older than an hour."""
    return _G["v"] if _G["v"] and time.time() - _G["t"] < GFLOPS_KEEP_S else None


def measure_gflops():
    """Measures this CPU now (about 10 s, blocking); returns the GFLOPS or None when the probe cannot run (no PyTorch, timeout...)."""
    try:
        v = float((_run_probe() or "").strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    if v > 0:
        _G.update(t=time.time(), v=v)
        return v
    return None


def measure_async():
    """Starts the measurement in the background (once at a time); the estimates use it from the next page load."""
    if _G["busy"] or gflops_now():
        return
    _G["busy"] = True

    def work():
        try:
            measure_gflops()
        finally:
            _G["busy"] = False
    threading.Thread(target=work, daemon=True).start()


def sam_seconds_cpu(cores, ghz, gflops=None):
    """{'b','l','h': seconds per photo}"""
    if gflops:
        return {m: round(w / gflops, 1) for m, w in SAM_WORK.items()}
    if not cores or not ghz:
        return None
    k = (CPU_REF["cores"] * CPU_REF["ghz"]) / (cores * ghz)
    return {m: round(s * k, 1) for m, s in SAM_CPU_REF.items()}


def sam_seconds_gpu(tflops, gb=None):
    """{'b','l','h': seconds per photo, or None when it probably does not fit in the memory} or None when the TFLOPS are not known."""
    if not tflops:
        return None
    k = GPU_REF_TFLOPS / tflops
    out = {m: round(SAM_GPU_REF_B * SAM_CPU_REF[m] / SAM_CPU_REF["b"] * k, 1) for m in SAM_CPU_REF}
    if gb is not None:
        for m in out:
            if gb < GPU_MIN_GB.get(m, 8.0):   # l and h: not measured in fp32, 8 GB is a guess
                out[m] = None
    return out


def sam_nofit(tflops, gb):
    """The models that probably do not fit in this GPU (comma separated letters, '' when they all fit or the memory is unknown)."""
    est = sam_seconds_gpu(tflops, gb)
    return ",".join(m for m, s in (est or {}).items() if s is None)
