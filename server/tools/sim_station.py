"""Simulated STATION for the model distribution (no camera, no models): does what a real station must do, so the server side can be tested"""
import argparse
import hashlib
import hmac
import json
import sys
import time
import urllib.error
import urllib.request


class SimStation:
    def __init__(self, call, token, name="yolo26s-seg", version="v0", sha256=None, ready=True, free_mb=50000.0, corrupt=False):
        """call(method, path, json_body=None) -> (status, body): body is a dict for JSON answers and bytes for the model download."""
        self.call, self.key = call, hashlib.sha256(token.encode()).hexdigest()
        self.name, self.version, self.sha256, self.ready, self.free_mb, self.corrupt = name, version, sha256, ready, free_mb, corrupt
        self.log = []
        self.last_status, self.last_answer = None, None

    def _report(self, cid, status, detail=None):
        return self.call("POST", f"/v1/station/command/{cid}/result", {"status": status, "detail": detail})

    def poll(self, station_id):
        """One 'ready' call and, if an order comes back, the whole transaction. Returns the answer of the server."""
        st, ans = self.call("POST", "/v1/station/ready", {"ready": self.ready, "model": {"name": self.name, "version": self.version, "sha256": self.sha256}, "free_mb": self.free_mb})
        self.last_status, self.last_answer = st, ans
        if st != 200 or not isinstance(ans, dict) or not ans.get("command"):
            return ans
        c = ans["command"]; m = c["model"]
        expect = hmac.new(self.key.encode(), "|".join(str(x) for x in (c["id"], c["action"], m["name"], m["version"], m["sha256"], station_id)).encode(), hashlib.sha256).hexdigest()
        if not hmac.compare_digest(expect, c["signature"]):
            self.log.append("refused: bad signature"); self._report(c["id"], "failed", "the order has no valid signature"); return ans
        self._report(c["id"], "downloading")
        st, blob = self.call("GET", c["download"])
        if st != 200:
            self.log.append(f"download failed {st}"); self._report(c["id"], "failed", f"download answered {st}"); return ans
        if self.corrupt:
            blob = blob[:-1] + bytes([blob[-1] ^ 1])
        if len(blob) != m["bytes"] or hashlib.sha256(blob).hexdigest() != m["sha256"]:
            self.log.append("refused: SHA-256 differs"); self._report(c["id"], "failed", "the SHA-256 of the downloaded file does not match the order"); return ans
        # a real station loads the model and runs a test image here
        self.name, self.version, self.sha256 = m["name"], m["version"], m["sha256"]
        self.log.append(f"now runs {self.version}"); self._report(c["id"], "active")
        return ans


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("--url", required=True); ap.add_argument("--token", required=True); ap.add_argument("--station-id", required=True, help="the name of the station (to check the signature)")
    ap.add_argument("--name", default="yolo26s-seg"); ap.add_argument("--version", default="v0"); ap.add_argument("--busy", action="store_true"); ap.add_argument("--corrupt", action="store_true")
    ap.add_argument("--interval", type=float, default=30); ap.add_argument("--once", action="store_true")
    a = ap.parse_args()

    def call(method, path, body=None):
        req = urllib.request.Request(a.url + path, method=method, headers={"Authorization": f"Bearer {a.token}", **({"Content-Type": "application/json"} if body is not None else {})},
                                     data=json.dumps(body).encode() if body is not None else None)
        try:
            with urllib.request.urlopen(req, timeout=30) as r:
                raw = r.read(); return r.status, (json.loads(raw) if "json" in r.headers.get("Content-Type", "") else raw)
        except urllib.error.HTTPError as e:
            return e.code, e.read().decode(errors="replace")
    s = SimStation(call, a.token, a.name, a.version, ready=not a.busy, corrupt=a.corrupt)
    while True:
        ans = s.poll(a.station_id)
        if s.last_status != 200:   # do not hide a refusal
            print(time.strftime("%H:%M:%S"), f"ERROR: the server answered {s.last_status}: {str(s.last_answer)[:150]}  -> wrong or old token? (use the command printed by the demo at its last start)")
            if a.once:
                sys.exit(1)
            time.sleep(a.interval); continue
        print(time.strftime("%H:%M:%S"), "ready" if s.ready else "busy", "| runs", s.version, "|", s.log[-1] if s.log else "-", "| order" if isinstance(ans, dict) and ans.get("command") else "")
        if a.once:
            return
        time.sleep(a.interval)


if __name__ == "__main__":
    main()
