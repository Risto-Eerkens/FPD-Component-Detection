"""Speed of this CPU, measured once at start-up of a station: a slow CPU checks for hands less often (the hand detector would take too much of it)."""
import dataclasses
import os
import subprocess
import sys

from fada_common.core.hands import gpu_device

PROBE = """import os, time, statistics, torch
torch.set_num_threads(os.cpu_count() or 1)
def g(n=2048, secs=1.0):
    a = torch.randn(n, n); b = torch.randn(n, n); a @ b
    t = time.perf_counter(); k = 0
    while time.perf_counter() - t < secs:
        a @ b; k += 1
    return 2 * n**3 * k / (time.perf_counter() - t) / 1e9
print(round(max(g() for _ in range(6)), 1))   # the best of 6 short runs: other programs only slow a run down, so the best one is the CPU when it is free
"""
QUICK_PROBE = PROBE.replace("secs=1.0", "secs=0.5").replace("range(6)", "range(3)")   # the station at start-up: 3 runs of 0.5 s gave the same value as 6 of 1 s (within 2 %, 2026-12-05), 5 s less
SLOW_CPU_GFLOPS = 150.0   # starting value from two machines only
SLOW_INTERVAL_S = 0.5
VERY_SLOW_CPU_GFLOPS = 60.0   # not tested on a real CPU this slow (chosen 2026-11-28)
VERY_SLOW_INTERVAL_S = 0.75
MIN_CPU_GFLOPS = 20.0   # below this the station warns that the CPU is too slow (it still works)
LOWEST_CPU_GFLOPS = 30.0   # tried at about 22 and 11 GFLOPS on a limited i3 (2026-11-28)
LOWEST_INTERVAL_S = 1.0


def measure():
    """GFLOPS of this CPU (fp32 matrix multiplication, all threads, about 2 s plus the start of PyTorch, own process), or None when it cannot be measured."""
    try:
        r = subprocess.run([sys.executable, "-c", QUICK_PROBE], capture_output=True, text=True, timeout=90, env={**os.environ, "CUDA_VISIBLE_DEVICES": ""})
        v = float(r.stdout.strip().splitlines()[-1])
    except (OSError, ValueError, IndexError, subprocess.SubprocessError):
        return None
    return v if v > 0 else None


def no_hands_s(auto_capture, hand_check_s):
    """Time without hands before the automatic photo: the configured one, but the hand detector must run at least twice in it."""
    return max(float((auto_capture or {}).get("no_hands_s", 1.0)), 2 * hand_check_s)


def apply(settings, probe=measure, gpu=gpu_device):
    """Settings of a station adjusted to the speed of its CPU, measured once"""
    h = settings.hands or {}
    limit = float(h.get("slow_cpu_gflops", SLOW_CPU_GFLOPS) or 0)
    floor = float(h.get("min_cpu_gflops", MIN_CPU_GFLOPS) or 0)
    now = float(h.get("live_interval_s", 0.25))
    lowest = float(h.get("lowest_cpu_gflops", LOWEST_CPU_GFLOPS) or 0)
    steps = ((lowest, float(h.get("live_interval_lowest_s", LOWEST_INTERVAL_S))),
             (float(h.get("very_slow_cpu_gflops", VERY_SLOW_CPU_GFLOPS) or 0), float(h.get("live_interval_very_slow_s", VERY_SLOW_INTERVAL_S))),
             (limit, float(h.get("live_interval_slow_s", SLOW_INTERVAL_S))))   # the slowest step first
    timings = bool(h.get("enabled", True)) and limit > 0 and max(s for _, s in steps) > now
    on_gpu = gpu(settings.device) is not None   # the parts are detected on the GPU
    hands_on_gpu = str(h.get("device", "cpu")) != "cpu" and (str(h.get("device")) != "auto" or on_gpu)
    if hands_on_gpu:
        timings = False
        print(f"Hand detector on the GPU: hand check every {now:g} s.", flush=True)
    if on_gpu:
        floor = 0.0
    if not timings and floor <= 0:
        return settings
    print("Measuring the speed of this CPU (a few seconds)...", flush=True)
    g = probe()
    if g is None:
        print(f"CPU speed not measured: hand check every {now:g} s.", flush=True)
        return settings
    hands, auto = dict(h), dict(settings.auto_capture or {})
    if timings:
        hands["live_interval_s"] = max(now, next((s for below, s in steps if g < below), now))   # never more often than the configured value
    every = float(hands.get("live_interval_s", now))
    auto["no_hands_s"] = no_hands_s(auto, every)
    print(f"CPU: {g:g} GFLOPS: hand check every {every:g} s, {auto['no_hands_s']:g} s without hands before the photo.", flush=True)
    if g < floor:
        hands["cpu_too_slow"] = True
        print(f"WARNING: this CPU is very slow (below {floor:g} GFLOPS): low productivity expected.", flush=True)
    return dataclasses.replace(settings, hands=hands, auto_capture=auto)
