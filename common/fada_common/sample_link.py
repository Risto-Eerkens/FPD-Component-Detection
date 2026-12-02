"""Samples from the stations to the central server ("Confirm and send for review")"""
import csv
import hashlib
import hmac
import json
import threading
from pathlib import Path

import httpx
from fastapi import Depends, File, Form, UploadFile
from fastapi.concurrency import run_in_threadpool

from fada_common import errors, tls
from fada_common.auth import load_stations
from fada_common.central_link import current_url

MAX_BYTES = 25 * 1024 * 1024


class SampleUploader:
    """The queue of one station."""

    def __init__(self, settings, store):
        self.settings, self.store = settings, store
        self.state_file = store.root / "sent.json"
        self.lock, self.wake = threading.Lock(), threading.Event()
        self.token = self.station = None
        self.stopped = False

    def see(self, token):
        """Called with the token of an accepted request: remembers it (memory only) and sends what is waiting."""
        if token == self.token:
            return
        h = hashlib.sha256(token.encode()).hexdigest()
        for sid, v in load_stations(self.settings.stations_file).items():
            if not v.get("revoked") and hmac.compare_digest(v["token_sha256"], h):
                self.token, self.station = token, sid
                self.wake.set()
                return

    def state(self):
        try:
            d = json.loads(self.state_file.read_text())
            return d if isinstance(d, dict) else {}
        except (OSError, ValueError):
            return {}

    def pending(self):
        """Rows of metadata.csv of this station that are not on the server yet."""
        if not self.store.csv.exists():
            return []
        done = self.state()
        with open(self.store.csv, newline="") as f:
            return [r for r in csv.DictReader(f) if r["station_id"] == self.station and r["display_id"] and Path(r["image"]).stem not in done]   # no display_id = its display is not finished yet

    def flush(self):
        """Sends the waiting samples, oldest first; stops at the first one that cannot be delivered. Returns {sample_id: ("sent"|"rejected"|"waiting", reason)}."""
        out = {}
        with self.lock:
            url, token = current_url(self.settings)[0], self.token
            for row in self.pending() if token else []:
                stem = Path(row["image"]).stem
                if not url:
                    out[stem] = ("waiting", "no central server chosen")
                    break
                try:
                    files = {"image": (row["image"], (self.store.root / "images" / row["image"]).read_bytes())}
                    if row.get("depth"):
                        files["depth"] = (row["depth"], (self.store.root / "depth" / row["depth"]).read_bytes())
                    data = {"meta": json.dumps(row), "labels": (self.store.root / "labels" / (stem + ".txt")).read_text()}
                except OSError as e:
                    out[stem] = self._mark(stem, "rejected", f"a file of the sample is missing on the station: {e}")
                    continue
                try:
                    r = httpx.post(url.rstrip("/") + "/v1/station/sample", data=data, files=files, headers={"Authorization": "Bearer " + token}, timeout=30, verify=tls.station_context(self.settings.data_dir))
                except httpx.HTTPError:
                    out[stem] = ("waiting", "the central server cannot be reached")
                    break
                if r.status_code == 200:
                    out[stem] = self._mark(stem, "sent", "")
                    continue
                try:
                    why = str(r.json().get("message"))
                except (ValueError, AttributeError):
                    why = f"HTTP {r.status_code}"
                if r.status_code == 400 and why.startswith("sample: monitor") and row["display_id"].startswith("G"):   # a server that does not number displays yet: keep the photo
                    out[stem] = ("waiting", "the central server needs an update")
                    break
                if r.status_code == 400 and why.startswith("sample:"):   # the server looked at THIS sample and refused it: sending it again cannot help
                    out[stem] = self._mark(stem, "rejected", why)
                    continue
                out[stem] = ("waiting", "the server did not take it: " + why)   # unknown token, old server, server error: tried again later
                break
        return out

    def _mark(self, stem, status, reason):
        d = self.state()
        d[stem] = {"status": status, "reason": reason}
        self.state_file.write_text(json.dumps(d, indent=1))
        return status, reason


def install_receiver(app, store, station):
    @app.post("/v1/station/sample", include_in_schema=False)
    async def station_sample(image: UploadFile = File(...), meta: str = Form(...), labels: str = Form(""), depth: UploadFile = File(None), station_id: str = Depends(station)):
        data = await image.read(MAX_BYTES + 1)
        dep = await depth.read(MAX_BYTES + 1) if depth is not None else None
        if len(data) > MAX_BYTES or (dep is not None and len(dep) > MAX_BYTES) or len(labels) > 2_000_000 or len(meta) > 5_000:
            raise errors.ApiError("INVALID_INPUT", "sample: too large")
        try:
            row = json.loads(meta)
            assert isinstance(row, dict)
        except (ValueError, AssertionError):
            raise errors.ApiError("INVALID_INPUT", "sample: meta must be a JSON object")
        return await run_in_threadpool(store.receive, station_id, row, data, labels, dep)
