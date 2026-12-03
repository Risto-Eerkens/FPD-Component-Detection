"""Simulated robot client (D14): behaves like a robot controller that asks the API and applies the safety rules, but only PRINTS what it would do"""
import argparse
import sys
from pathlib import Path

import httpx

ap = argparse.ArgumentParser()
ap.add_argument("--url", default="http://127.0.0.1:8000")
ap.add_argument("--token", required=True)
ap.add_argument("--photos", nargs="+", required=True)
ap.add_argument("--depth", nargs="*", default=[], help="one depth PNG or .ply per photo (optional)")
ap.add_argument("--answer", default="ask", choices=["ask", "confirmed", "confirmed_not_accessible", "false_alarm"], help="operator answer to a lamp alert")
ap.add_argument("--model", default="auto")
a = ap.parse_args()
H = {"Authorization": f"Bearer {a.token}"}
state = {"lamp_not_accessible": False}


def stop(why):
    print(f"   NOT SAFE: {why}. The arm does not act.")


for i, photo in enumerate(a.photos):
    print(f"\n[step {i + 1}] {Path(photo).name}")
    files = {"image": (Path(photo).name, open(photo, "rb"))}
    if i < len(a.depth):
        files["depth"] = (Path(a.depth[i]).name, open(a.depth[i], "rb"))
    try:
        r = httpx.post(f"{a.url}/v1/detect", headers=H, files=files, data={"model": a.model}, timeout=10)
    except httpx.TimeoutException:
        stop("no answer within 10 s (TIMEOUT)"); continue
    except httpx.HTTPError as e:
        stop(f"the API is not reachable ({type(e).__name__})"); continue
    if r.status_code != 200:
        stop(f"error {r.status_code} {r.json().get('error')}: {r.json().get('message')}"); continue
    d = r.json()
    if "hazard" not in d:
        stop("the answer has no hazard field"); continue
    print(f"   request {d['request_id']} | model {d['model']['size']} {d['model']['version']} | {d['mode']} | {d['timing_ms']['total']:.0f} ms | {len(d['objects'])} objects | warnings {d['warnings']}")
    if d["hazard"]["present"]:
        lamps = [o for o in d["objects"] if o["class"] in d["hazard"]["classes"]]
        if state["lamp_not_accessible"] and all(o["review"] for o in lamps):
            print("   BANNER: this monitor has a lamp that is not accessible yet. Careful mode; weak lamp indications do not stop the work again.")
        else:
            print(f"   STOP: {d['hazard']['message']} ({d['hazard']['count']} detection, classes {d['hazard']['classes']}, best confidence {max(o['confidence'] for o in lamps):.2f})")
            ans = a.answer
            while ans == "ask":
                ans = input("   operator [confirmed / confirmed_not_accessible / false_alarm]: ").strip()
                if ans not in ("confirmed", "confirmed_not_accessible", "false_alarm"):
                    ans = "ask"
            c = httpx.post(f"{a.url}/v1/hazard/confirm", headers=H, json={"request_id": d["request_id"], "decision": ans}, timeout=10)
            print(f"   operator answered {ans}; API recorded it: {c.status_code} {c.json()}")
            if ans == "confirmed":
                print("   -> safe-handling procedure for the lamp; no automatic action on this step."); continue
            if ans == "confirmed_not_accessible":
                state["lamp_not_accessible"] = True
                print("   -> careful mode with a visible banner for the rest of this monitor.")
    if d["mode"] == "upload_2d":
        print("   robot commands are disabled (2D mode: no pose)."); continue
    bad = [w for w in d["warnings"] if w in ("default_intrinsics", "ply_converted", "ply_fit_poor", "ply_fit_failed_defaults")]
    if bad:
        print(f"   upload data ({', '.join(bad)}): poses are for analysis only and are NOT used to drive the robot."); continue
    for o in d["objects"]:
        p = o["pose"]
        print(f"   [SIMULATION] {o['class']} #{o['id']}: " + (f"would plan a grasp at {p['centroid_m']} m" if p["quality"] == "ok" else f"pose quality {p['quality']}: no robot command"))
