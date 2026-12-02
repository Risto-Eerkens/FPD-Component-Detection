"""Download PART of the Fraunhofer IPA hand dataset (real images, one class `hand`, bare AND gloved hands, CC BY 4.0) from Zenodo, WITHOUT the 34 GB zip"""
import argparse
import io
import struct
import sys
import time
import urllib.error
import urllib.request
import zipfile
import zlib
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from PIL import Image

URL = "https://zenodo.org/api/records/21705301/files/ScheduleSensitiveEvaluationofGenerativeData.zip/content"
OUT = Path("hands/data_ipa")
WIDTH = 960


class RemoteFile(io.RawIOBase):
    """Seekable read-only file over HTTP Range requests (zipfile needs the central directory at the end and then single members)."""
    def __init__(self, url):
        self.url, self.pos = url, 0
        with urllib.request.urlopen(urllib.request.Request(url, method="HEAD")) as r:
            self.size = int(r.headers["Content-Length"])

    def seekable(self): return True
    def readable(self): return True
    def tell(self): return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def read(self, n=-1):
        if n < 0 or self.pos + n > self.size:
            n = self.size - self.pos
        if n <= 0:
            return b""
        for attempt in range(5):
            try:
                req = urllib.request.Request(self.url, headers={"Range": f"bytes={self.pos}-{self.pos + n - 1}"})
                with urllib.request.urlopen(req, timeout=60) as r:
                    data = r.read()
                if len(data) != n:   # a rate-limit page or a cut answer: try again
                    raise OSError(f"got {len(data)} bytes, wanted {n}")
                break
            except Exception:
                if attempt == 4:
                    raise
                time.sleep(2 * (attempt + 1))
        self.pos += len(data)
        return data

    def readinto(self, b):
        d = self.read(len(b)); b[:len(d)] = d
        return len(d)


class Limiter:
    """Zenodo allows about 133 requests per minute for anonymous clients (header x-ratelimit-limit): stay below it."""
    def __init__(self, per_minute=115):
        import threading
        self.gap, self.lock, self.next = 60.0 / per_minute, threading.Lock(), 0.0

    def wait(self):
        with self.lock:
            now = time.monotonic()
            t = max(now, self.next)
            self.next = t + self.gap
        if t > now:
            time.sleep(t - now)


LIMITER = Limiter()


def ranged(start, end):
    """Bytes start..end-1 of the remote zip, with the rate limit, retries and a length check."""
    for attempt in range(8):
        LIMITER.wait()
        try:
            req = urllib.request.Request(URL, headers={"Range": f"bytes={start}-{end - 1}"})
            with urllib.request.urlopen(req, timeout=120) as r:
                data = r.read()
            if len(data) != end - start:
                raise OSError(f"got {len(data)} bytes, wanted {end - start}")
            return data
        except urllib.error.HTTPError as e:
            time.sleep(int(e.headers.get("retry-after", 60)) + 1 if e.code == 429 else 3 * (attempt + 1))
        except Exception:
            time.sleep(3 * (attempt + 1))
    raise RuntimeError("download failed after 8 tries")


def member(info):
    """Content of one zip member: ONE ranged request (local header + data)."""
    start = info.header_offset
    end = min(start + 30 + len(info.filename.encode()) + 256 + info.compress_size, REMOTE_SIZE)   # 256 = room for the local extra field
    buf = ranged(start, end)
    sig, = struct.unpack("<I", buf[:4])
    assert sig == 0x04034B50, "not a local file header"
    n, m = struct.unpack("<HH", buf[26:30])
    data = buf[30 + n + m: 30 + n + m + info.compress_size]
    return data if info.compress_type == 0 else zlib.decompress(data, -15)


def fetch(png, txt, dst_img, dst_txt):
    """The members are scattered in the zip (the label does not follow its image), so an image takes two requests."""
    if dst_img.exists() and dst_txt.exists():
        return 0
    lab = member(txt).decode()
    img = Image.open(io.BytesIO(member(png))).convert("RGB")
    if img.width > WIDTH:
        img = img.resize((WIDTH, round(img.height * WIDTH / img.width)), Image.LANCZOS)
    dst_img.parent.mkdir(parents=True, exist_ok=True); dst_txt.parent.mkdir(parents=True, exist_ok=True)
    img.save(dst_img, "JPEG", quality=92)
    dst_txt.write_text(lab)
    return 1


def main():
    global REMOTE_SIZE
    ap = argparse.ArgumentParser()
    ap.add_argument("--bare-step", type=int, default=6)
    ap.add_argument("--val-step", type=int, default=5)
    ap.add_argument("--workers", type=int, default=4)
    ap.add_argument("--limit", type=int, default=0, help="only the first N members per group (test the speed)")
    a = ap.parse_args()

    rf = RemoteFile(URL)
    REMOTE_SIZE = rf.size
    info = {i.filename: i for i in zipfile.ZipFile(rf).infolist()}   # the central directory: a few requests
    def frames(d):   # frame numbers that have BOTH an image and a label file
        return sorted(int(n.rsplit("_", 1)[1][:-4]) for n in info
                      if n.startswith(f"01_raw_data/{d}/") and n.endswith(".PNG") and n[:-4] + ".txt" in info)
    tr, te, va = frames("obj_Train_data"), frames("obj_Test_data"), frames("obj_Validation_data")
    glove = lambda f: 2801 <= f <= 3800
    jobs = []   # (directory, frame number, group, prefix)
    jobs += [("obj_Train_data", f, "gloved", "tr") for f in tr if glove(f)]
    jobs += [("obj_Test_data", f, "gloved", "te") for f in te if glove(f)]
    bare = [f for f in tr if not glove(f)]
    jobs += [("obj_Train_data", f, "bare", "tr") for f in bare[::a.bare_step]]
    jobs += [("obj_Validation_data", f, "val", "va") for f in va[::a.val_step]]
    if a.limit:
        seen, keep = {}, []
        for j in jobs:
            seen[j[2]] = seen.get(j[2], 0) + 1
            if seen[j[2]] <= a.limit:
                keep.append(j)
        jobs = keep
    print({k: sum(1 for j in jobs if j[2] == k) for k in ("gloved", "bare", "val")}, "images to fetch", flush=True)

    def work(j):
        d, f, grp, pre = j
        stem = f"frame_{f:06d}"
        base = f"01_raw_data/{d}/{stem}"
        dst = OUT / grp
        return fetch(info[base + ".PNG"], info[base + ".txt"], dst / "images" / f"{pre}_{stem}.jpg", dst / "labels" / f"{pre}_{stem}.txt")

    t0, done = time.time(), 0
    with ThreadPoolExecutor(a.workers) as ex:
        for r in ex.map(work, jobs):
            done += 1
            if done % 100 == 0:
                print(f"{done}/{len(jobs)}  {time.time() - t0:.0f} s", flush=True)
    print("done", done, f"{time.time() - t0:.0f} s")


if __name__ == "__main__":
    main()
