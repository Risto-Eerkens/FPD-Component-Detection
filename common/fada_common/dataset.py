"""'Add to dataset' (D9), ported from app.py `add()`"""
import csv
import io
import json
import re
import secrets
import threading
from datetime import datetime, timezone
from pathlib import Path

from PIL import Image, ImageOps, UnidentifiedImageError

from fada_common import errors

FINAL_TEST = {"D7"}   # never enters the dataset: the final test display of the V5 split
GROUP_RE = re.compile(r"G\d{14}-[0-9A-F]{6}")   # one finished display of a station, still without a number
FIRST_NEW = 10   # D1 to D9 are the displays of the base dataset
HEADER = ["image", "source", "capture_datetime", "display_id", "stage", "classes_version", "station_id", "request_id", "model", "model_version", "hazard_decision", "hands_check", "depth", "status"]
EXT = {"JPEG": ".jpg", "PNG": ".png"}


class DatasetStore:
    def __init__(self, root, classes, classes_version):
        self.root, self.ids, self.version = Path(root), {n: i for i, n in enumerate(classes)}, classes_version
        self.lock = threading.Lock()
        for d in ("images", "labels", "depth"):
            (self.root / d).mkdir(parents=True, exist_ok=True)
        self.csv = self.root / "metadata.csv"

    def _parse_labels(self, labels_json, w, h):
        try:
            items = json.loads(labels_json or "[]")
            assert isinstance(items, list)
        except (ValueError, AssertionError):
            raise errors.ApiError("INVALID_INPUT", 'labels must be a JSON list: [{"class": "main_board", "polygon": [[x, y], ...]}, ...] (pixels of the photo)')
        lines = []
        for n, it in enumerate(items, 1):
            name = it.get("class") if isinstance(it, dict) else None
            if name not in self.ids:
                raise errors.ApiError("INVALID_INPUT", f"label {n}: unknown class {name!r}")
            poly = it.get("polygon")
            ok = isinstance(poly, list) and len(poly) >= 3 and all(isinstance(p, (list, tuple)) and len(p) == 2 and all(isinstance(v, (int, float)) for v in p) for p in poly)
            if not ok:
                raise errors.ApiError("INVALID_INPUT", f"label {n} ({name}): polygon needs at least 3 points [x, y] in pixels")
            if any(not (-2 <= x <= w + 2 and -2 <= y <= h + 2) for x, y in poly):
                raise errors.ApiError("INVALID_INPUT", f"label {n} ({name}): a point is outside the {w}x{h} photo")
            lines.append(f"{self.ids[name]} " + " ".join(f"{min(max(x / w, 0), 1):.6f} {min(max(y / h, 0), 1):.6f}" for x, y in poly))
        return lines

    def _number(self, station_id, group):
        """The display number of a station's group (call with the lock held). The same group always gets the same number; a number is never given twice."""
        path = self.root / "display_groups.json"
        known = json.loads(path.read_text()) if path.exists() else {}
        key = f"{station_id}|{group}"
        if key not in known:
            used = list(known.values())
            if self.csv.exists():
                with open(self.csv, newline="") as f:
                    used += [r.get("display_id") or "" for r in csv.DictReader(f)]
            known[key] = f"D{max([FIRST_NEW - 1] + [int(d[1:]) for d in used if re.fullmatch(r'D\d+', d)]) + 1}"
            tmp = path.with_suffix(".tmp")
            tmp.write_text(json.dumps(known, indent=1))
            tmp.replace(path)
        return known[key]

    def receive(self, station_id, row, image_bytes, label_text, depth_bytes):
        """A sample sent by a station to the central server (POST /v1/station/sample): checked, then stored under the same file name"""
        def bad(text):
            raise errors.ApiError("INVALID_INPUT", "sample: " + text)
        text = {k: str(row.get(k, "") or "")[:200].replace("\n", " ").replace("\r", " ") for k in HEADER}
        name = text["image"]
        m = re.fullmatch(r"([A-Za-z0-9_-]{1,150})\.(jpg|png)", name)
        if not m or f"_{re.sub(r'[^A-Za-z0-9_-]', '', station_id)}_" not in name:
            bad("wrong file name for this station")
        stem = m.group(1)
        monitor = text["display_id"].upper()
        group = monitor if GROUP_RE.fullmatch(monitor) else None
        if not group and (not re.fullmatch(r"D\d+", monitor) or monitor in FINAL_TEST):
            bad(f"monitor {monitor!r} is not accepted")
        if text["classes_version"] != str(self.version):
            bad(f"the station uses class list version {text['classes_version']}, the server {self.version}")
        try:
            im = Image.open(io.BytesIO(image_bytes))
            if EXT.get(im.format) != "." + m.group(2):
                raise ValueError
            size = ImageOps.exif_transpose(im).size
        except (UnidentifiedImageError, OSError, ValueError):
            bad("the file is not a readable JPEG or PNG")
        lines = [ln for ln in label_text.splitlines() if ln.strip()]
        for ln in lines:
            p = ln.split()
            try:
                ok = len(p) >= 7 and len(p) % 2 == 1 and p[0].isdigit() and int(p[0]) < len(self.ids) and all(0 <= float(v) <= 1 for v in p[1:])
            except ValueError:
                ok = False
            if not ok:
                bad("wrong label line")
        if depth_bytes is not None:
            try:
                d = Image.open(io.BytesIO(depth_bytes))
                if d.format != "PNG" or d.mode not in ("I;16", "I") or d.size != size:
                    raise ValueError
            except (UnidentifiedImageError, OSError, ValueError):
                bad("wrong depth map")
        text.update(station_id=station_id, display_id=monitor, depth=(stem + ".png") if depth_bytes is not None else "", status="pending")
        with self.lock:
            if (self.root / "images" / name).exists():
                return {"stored": False, "already": True, "sample_id": stem}
            if group:
                text["display_id"] = self._number(station_id, group)
            (self.root / "labels" / (stem + ".txt")).write_text("".join(ln.strip() + "\n" for ln in lines))
            if depth_bytes is not None:
                (self.root / "depth" / (stem + ".png")).write_bytes(depth_bytes)
            (self.root / "images" / name).write_bytes(image_bytes)
            new = not self.csv.exists()
            with open(self.csv, "a", newline="") as f:
                wr = csv.writer(f)
                if new:
                    wr.writerow(HEADER)
                wr.writerow([text[k] for k in HEADER])
        return {"stored": True, "already": False, "sample_id": stem}

    def close_group(self, station_id):
        """The operator finished a display: the photos saved since the last time get one group id and can be sent"""
        with self.lock:
            if not self.csv.exists():
                return None
            with open(self.csv, newline="") as f:
                rows = list(csv.reader(f))
            d, s = rows[0].index("display_id"), rows[0].index("station_id")
            open_rows = [r for r in rows[1:] if len(r) > max(d, s) and r[s] == station_id and not r[d]]
            if not open_rows:
                return None
            group = f"G{datetime.now(timezone.utc):%Y%m%d%H%M%S}-{secrets.token_hex(3).upper()}"
            for r in open_rows:
                r[d] = group
            tmp = self.csv.with_suffix(".tmp")
            with open(tmp, "w", newline="") as f:
                csv.writer(f).writerows(rows)
            tmp.replace(self.csv)
            return group

    def add(self, station_id, image_bytes, labels_json, request_id, depth_bytes, model="", model_version="", hazard_decision="", hands_check="", display_id=""):
        """model, model_version, hazard_decision come from the trace record of request_id (the caller looks them up)"""
        try:
            im = Image.open(io.BytesIO(image_bytes))
            fmt = im.format
            w, h = ImageOps.exif_transpose(im).size   # labels refer to the photo as the model sees it (EXIF rotation applied)
        except (UnidentifiedImageError, OSError, ValueError):
            raise errors.ApiError("INVALID_INPUT", "the file is not a readable image")
        if fmt not in EXT:
            raise errors.ApiError("INVALID_INPUT", "the photo must be a JPEG or PNG (the original is stored unchanged)")
        lines = self._parse_labels(labels_json, w, h)
        if depth_bytes is not None:
            try:
                d = Image.open(io.BytesIO(depth_bytes))
                if d.format != "PNG" or d.mode not in ("I;16", "I") or d.size != (w, h):
                    raise ValueError
            except (UnidentifiedImageError, OSError, ValueError):
                raise errors.ApiError("INVALID_INPUT", f"depth must be a 16-bit grayscale PNG (mm) of the same size as the photo ({w}x{h})")
        now = datetime.now(timezone.utc)
        stem = f"{now:%Y%m%d_%H%M%S}_{re.sub(r'[^A-Za-z0-9_-]', '', station_id)}_{secrets.token_hex(3)}"
        name = stem + EXT[fmt]
        with self.lock:
            (self.root / "images" / name).write_bytes(image_bytes)
            (self.root / "labels" / (stem + ".txt")).write_text("\n".join(lines) + ("\n" if lines else ""))
            if depth_bytes is not None:
                (self.root / "depth" / (stem + ".png")).write_bytes(depth_bytes)
            new = not self.csv.exists()
            with open(self.csv, "a", newline="") as f:
                wr = csv.writer(f)
                if new:
                    wr.writerow(HEADER)
                wr.writerow([name, "api", now.strftime("%Y-%m-%d %H:%M:%S"), display_id, "", self.version, station_id, request_id or "", model or "", model_version or "", hazard_decision or "", hands_check or "",
                             (stem + ".png") if depth_bytes is not None else "", "pending"])
            total = sum(1 for _ in open(self.csv)) - 1
        return {"saved": True, "sample_id": stem, "polygons": len(lines), "pending_samples": total,
                "warnings": ([] if lines else ["no_labels"]) + (["hands_check_unavailable"] if hands_check == "not_checked" else [])}
