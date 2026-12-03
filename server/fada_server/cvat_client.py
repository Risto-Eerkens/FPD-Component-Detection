"""Small client for the CVAT REST API (CVAT 2.x, running on the central server)"""
import io
import json
import os
import time
import uuid
import urllib.error
import urllib.parse
import urllib.request


class CvatError(Exception):
    """A problem the admin can read: unreachable, token refused, CVAT rejected something."""


class CvatClient:
    def __init__(self, url, token, project="FPD disassembly", timeout=30, wait_s=120):
        self.url, self.token, self.project, self.timeout, self.wait_s = url.rstrip("/"), token, project, timeout, wait_s

    @classmethod
    def from_settings(cls, cfg, token=None):
        """token: the one of the logged-in admin (Edit profile). Without it, the environment variable is used (a token for the whole server)."""
        cfg = cfg or {}
        token = token or os.environ.get(cfg.get("token_env") or "CVAT_TOKEN", "")
        return cls(cfg.get("url") or "http://localhost:8080", token, cfg.get("project") or "FPD disassembly")

    # ---- HTTP ----
    def _call(self, method, path, body=None, raw=None, ctype=None):
        if not self.token:
            raise CvatError("No CVAT token: add yours in Edit profile (top right menu).")
        data = raw if raw is not None else (json.dumps(body).encode() if body is not None else None)
        try:
            return self._send(method, path, data, ctype, body, getattr(self, "scheme", "Token"))
        except CvatError as e:
            if "HTTP 401" not in str(e) or getattr(self, "scheme", None):
                raise
        out = self._send(method, path, data, ctype, body, "Bearer")   # newer CVAT API tokens use "Bearer"
        self.scheme = "Bearer"
        return out

    def _send(self, method, path, data, ctype, body, scheme):
        req = urllib.request.Request(self.url + path, data=data, method=method)
        req.add_header("Authorization", scheme + " " + self.token)
        req.add_header("Accept", "application/vnd.cvat+json")
        if ctype or body is not None:
            req.add_header("Content-Type", ctype or "application/json")
        try:
            with urllib.request.urlopen(req, timeout=self.timeout) as r:
                txt = r.read().decode("utf-8", "replace")
                return r.status, (json.loads(txt) if txt.strip() else {})
        except urllib.error.HTTPError as e:
            detail = e.read().decode("utf-8", "replace")[:300]
            if e.code in (401, 403):
                raise CvatError("CVAT refused the token (HTTP %d). Check that it is a valid CVAT token." % e.code)
            raise CvatError(f"CVAT answered HTTP {e.code} for {method} {path}: {detail}")
        except (urllib.error.URLError, OSError, ValueError) as e:
            raise CvatError(f"Cannot reach CVAT at {self.url}: {e}")

    def check(self):
        """Returns the CVAT version; raises CvatError when CVAT is unreachable or the token is refused."""
        _, about = self._call("GET", "/api/server/about")
        self._call("GET", "/api/users/self")
        return about.get("version", "?")

    # ---- project and task ----
    def _project_id(self, class_names):
        _, res = self._call("GET", "/api/projects?" + urllib.parse.urlencode({"search": self.project, "page_size": 50}))
        for p in res.get("results", []):
            if p.get("name") == self.project:
                have = {l["name"] for l in self._labels(project_id=p["id"])}
                missing = [c for c in class_names if c not in have]
                if missing:
                    raise CvatError(f"The CVAT project '{self.project}' has no label for: {', '.join(missing)}. Add them in CVAT (same names as classes.yaml).")
                return p["id"]
        _, p = self._call("POST", "/api/projects", {"name": self.project, "labels": [{"name": n} for n in class_names]})
        return p["id"]

    def _labels(self, project_id=None, task_id=None):
        q = {"page_size": 200}
        q.update({"project_id": project_id} if project_id else {"task_id": task_id})
        _, res = self._call("GET", "/api/labels?" + urllib.parse.urlencode(q))
        return res.get("results", [])

    def _wait(self, rq_id):
        end = time.time() + self.wait_s
        while time.time() < end:
            _, st = self._call("GET", "/api/requests/" + urllib.parse.quote(str(rq_id)))
            state = (st.get("status") or "").lower()
            if state == "finished":
                return
            if state == "failed":
                raise CvatError("CVAT could not process the photos: " + str(st.get("message", ""))[:200])
            time.sleep(1)
        raise CvatError("CVAT took too long to process the photos (more than %d s). Look at the task in CVAT." % self.wait_s)

    @staticmethod
    def _multipart(fields, files):
        b = uuid.uuid4().hex
        out = io.BytesIO()
        for k, v in fields.items():
            out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode())
        for k, (name, content, ctype) in files.items():
            out.write(f'--{b}\r\nContent-Disposition: form-data; name="{k}"; filename="{name}"\r\nContent-Type: {ctype}\r\n\r\n'.encode())
            out.write(content)
            out.write(b"\r\n")
        out.write(f"--{b}--\r\n".encode())
        return out.getvalue(), f"multipart/form-data; boundary={b}"

    def task_ready(self, task_id):
        """True when the task has jobs and every job has the state 'completed' (set by the annotator in CVAT)."""
        _, res = self._call("GET", "/api/jobs?" + urllib.parse.urlencode({"task_id": task_id, "page_size": 100}))
        jobs = res.get("results", [])
        return bool(jobs) and all(j.get("state") == "completed" for j in jobs)

    def annotations(self, task_id):
        """The CURRENT annotations of a task: {"frames": {file name: [(class name, [(x, y), ...]), ...]}, "sizes": {file name: (w, h)}, "ignored": n} in pixels"""
        _, meta = self._call("GET", f"/api/tasks/{task_id}/data/meta")
        frames = meta.get("frames", [])
        label = {l["id"]: l["name"] for l in self._labels(task_id=task_id)}
        _, ann = self._call("GET", f"/api/tasks/{task_id}/annotations")
        out = {f["name"]: [] for f in frames}
        ignored = len(ann.get("tracks", []))
        for s in ann.get("shapes", []):
            pts = s.get("points") or []
            if s.get("type") != "polygon" or s.get("outside") or len(pts) < 6 or s.get("frame", -1) >= len(frames) or s.get("label_id") not in label:
                ignored += 1
                continue
            out[frames[s["frame"]]["name"]].append((label[s["label_id"]], list(zip(map(float, pts[0::2]), map(float, pts[1::2])))))
        return {"frames": out, "sizes": {f["name"]: (f.get("width"), f.get("height")) for f in frames}, "ignored": ignored}

    def export(self, task_name, samples, class_names):
        """samples: list of dicts {name (file name, unique), data (image bytes), ctype, width, height, shapes: [(class_name, [(x, y), ...]), ...]} (pixels)"""
        if not samples:
            raise CvatError("No photo to export.")
        pid = self._project_id(class_names)
        _, task = self._call("POST", "/api/tasks", {"name": task_name, "project_id": pid})
        tid = task["id"]
        files = {f"client_files[{i}]": (s["name"], s["data"], s["ctype"]) for i, s in enumerate(samples)}
        raw, ctype = self._multipart({"image_quality": "100", "sorting_method": "lexicographical"}, files)
        _, res = self._call("POST", f"/api/tasks/{tid}/data", raw=raw, ctype=ctype)
        if res.get("rq_id"):
            self._wait(res["rq_id"])
        _, meta = self._call("GET", f"/api/tasks/{tid}/data/meta")
        frame_of = {f["name"]: i for i, f in enumerate(meta.get("frames", []))}
        label_id = {l["name"]: l["id"] for l in self._labels(task_id=tid)}
        shapes = []
        for s in samples:
            if s["name"] not in frame_of:
                raise CvatError(f"CVAT did not list the photo {s['name']} in the task (task {tid} may be incomplete).")
            for cls, pts in s["shapes"]:
                if cls not in label_id:
                    raise CvatError(f"CVAT has no label '{cls}' in the task {tid}.")
                shapes.append({"type": "polygon", "frame": frame_of[s["name"]], "label_id": label_id[cls], "points": [round(float(v), 2) for p in pts for v in p],
                               "occluded": False, "outside": False, "z_order": 0, "group": 0, "source": "manual", "rotation": 0, "attributes": []})
        if shapes:
            self._call("PATCH", f"/api/tasks/{tid}/annotations?action=create", {"version": 0, "tags": [], "shapes": shapes, "tracks": []})
        return {"task_id": tid, "url": f"{self.url}/tasks/{tid}", "shapes": len(shapes)}
