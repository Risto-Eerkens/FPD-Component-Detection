"""Measures one YOLO segmentation model on a list of photos and writes the result as JSON. Run as its own process"""
import argparse
import json
import math
from pathlib import Path

import numpy as np

MIN_CONF = 0.001
IMGSZ = 640
HAZARD_CONFS = (0.25, 0.10)


def label_path(img):
    parts = list(Path(img).parts)   # by path parts: the separator is "\\" on Windows
    for i in range(len(parts) - 2, -1, -1):
        if parts[i] == "images":
            parts[i] = "labels"
            break
    return Path(*parts).with_suffix(".txt")


def read_polys(img):
    """[(class_id, Nx2 array of normalised x,y)] for one image."""
    lp = label_path(img)
    out = []
    if lp.exists():
        for line in lp.read_text().splitlines():
            t = line.split()
            if len(t) >= 7:
                out.append((int(t[0]), np.array(t[1:], dtype=np.float64).reshape(-1, 2)))
    return out


def rasterize(polys, h, w):
    """Boolean masks [N,h,w]; where polygons overlap the SMALLER object keeps the pixel (as in Ultralytics validation)."""
    import cv2
    m = np.zeros((len(polys), h, w), np.uint8)
    for i, (_, p) in enumerate(polys):
        cv2.fillPoly(m[i], [np.round(p * [w, h]).astype(np.int32)], 1)
    m = m.astype(bool)
    if len(m):
        idx = np.zeros((h, w), int)
        for i in np.argsort(-m.reshape(len(m), -1).sum(1), kind="stable"):   # big first, small drawn last (wins)
            idx[m[i]] = i + 1
        m = np.stack([idx == i + 1 for i in range(len(m))])
    return m


def grid_for(img, long_side=IMGSZ):
    from PIL import Image
    w, h = Image.open(img).size
    s = long_side / max(w, h)
    return max(1, round(h * s)), max(1, round(w * s))


def mask_iou(p, g):
    """p [P,h,w], g [G,h,w] bool -> IoU [P,G]."""
    p = p.reshape(len(p), -1).astype(np.float32); g = g.reshape(len(g), -1).astype(np.float32)
    inter = p @ g.T
    union = p.sum(1)[:, None] + g.sum(1)[None] - inter
    return inter / np.maximum(union, 1e-9)


def ap_101(tp, conf, n_gt):
    if n_gt == 0 or len(tp) == 0:
        return 0.0
    o = np.argsort(-conf)
    tpc = np.cumsum(tp[o]); fpc = np.cumsum(1 - tp[o])
    rec = tpc / n_gt; prec = tpc / (tpc + fpc)
    mrec = np.concatenate([[0.0], rec, [1.0]]); mpre = np.concatenate([[1.0], prec, [0.0]])
    mpre = np.flip(np.maximum.accumulate(np.flip(mpre)))
    x = np.linspace(0, 1, 101)
    trapz = getattr(np, "trapezoid", None) or np.trapz   # NumPy 2 / NumPy 1
    return float(trapz(np.interp(x, mrec, mpre), x))


def evaluate(predict, images, names, hazard, iou_thr=0.5, hazard_confs=HAZARD_CONFS):
    """predict(path, (h, w)) -> (cls [N], score [N], masks [N,h,w] bool). Returns (summary dict, {class name: (AP50, ground-truth objects)})."""
    nc = len(names)
    tps = {c: [] for c in range(nc)}; confs = {c: [] for c in range(nc)}; n_gt = np.zeros(nc, int)
    haz_ids = [names.index(h) for h in hazard if h in names]
    haz = {c: dict(gt=0, hit=0, fp=0) for c in hazard_confs}
    for k, p in enumerate(images):
        h, w = grid_for(p)
        gp = read_polys(p)
        gcls = np.array([c for c, _ in gp], int); gm = rasterize(gp, h, w)
        cls, score, pm = predict(p, (h, w))
        for c in gcls:
            n_gt[c] += 1
        iou = mask_iou(pm, gm) if len(pm) and len(gm) else np.zeros((len(pm), len(gm)))
        for c in range(nc):   # AP matching, per class
            pi = np.where(cls == c)[0]
            if len(pi) == 0:
                continue
            gi = np.where(gcls == c)[0]
            used = set(); tp = np.zeros(len(pi))
            for j in np.argsort(-score[pi]):
                best, bi = iou_thr, -1
                for g in gi:
                    if g not in used and iou[pi[j], g] >= best:
                        best, bi = iou[pi[j], g], g
                if bi >= 0:
                    used.add(bi); tp[j] = 1
            tps[c].append(tp); confs[c].append(score[pi])
        hg = np.where(np.isin(gcls, haz_ids))[0]   # hazard matching (either hazard class counts)
        for t in hazard_confs:
            hp = np.where(np.isin(cls, haz_ids) & (score >= t))[0]
            used = set(); hit = 0
            for j in hp[np.argsort(-score[hp])]:
                best, bi = iou_thr, -1
                for g in hg:
                    if g not in used and iou[j, g] >= best:
                        best, bi = iou[j, g], g
                if bi >= 0:
                    used.add(bi); hit += 1
            haz[t]["gt"] += len(hg); haz[t]["hit"] += hit; haz[t]["fp"] += len(hp) - hit
        print(f"photo {k + 1}/{len(images)}", flush=True)
    ap = {}
    for c in range(nc):
        if n_gt[c] > 0:
            tp = np.concatenate(tps[c]) if tps[c] else np.zeros(0)
            cf = np.concatenate(confs[c]) if confs[c] else np.zeros(0)
            ap[names[c]] = (ap_101(tp, cf, n_gt[c]), int(n_gt[c]))
    s = {"n_images": len(images), "mAP50_mask": float(np.mean([v[0] for v in ap.values()])) if ap else float("nan"), "hazard_objects": haz[hazard_confs[0]]["gt"]}
    for t in hazard_confs:
        d = haz[t]
        s[f"hazard_recall@{t:g}"] = d["hit"] / d["gt"] if d["gt"] else float("nan")
        s[f"hazard_fp_per_img@{t:g}"] = d["fp"] / len(images)
    return s, ap


def load_yolo(weights, device):
    """Mimics Ultralytics val(batch=1) preprocessing: shrink with INTER_AREA, pad to the 'rect' shape of val, cut the padding off the masks again."""
    import cv2
    import torch.nn.functional as F
    from ultralytics import YOLO
    m, dev = YOLO(str(weights)), "cpu" if str(device) == "cpu" else f"cuda:{device}"

    def predict(path, grid):
        img = cv2.imread(str(path))   # BGR
        s = IMGSZ / max(img.shape[:2])
        h, w = round(img.shape[0] * s), round(img.shape[1] * s)
        img = cv2.resize(img, (w, h), interpolation=cv2.INTER_AREA if s < 1 else cv2.INTER_LINEAR)
        H, W = (int(np.ceil(v / max(h, w) * IMGSZ / 32 + 0.5)) * 32 for v in (h, w))
        dh, dw = (H - h) / 2, (W - w) / 2
        top, left = round(dh - 0.1), round(dw - 0.1)
        canvas = np.full((H, W, 3), 114, np.uint8); canvas[top:top + h, left:left + w] = img
        r = m.predict(canvas, imgsz=max(H, W), conf=MIN_CONF, iou=0.7, max_det=300, device=dev, verbose=False)[0]
        if r.masks is None or len(r.boxes) == 0:
            return np.zeros(0, int), np.zeros(0), np.zeros((0, *grid), bool)
        mk = r.masks.data[:, top:top + h, left:left + w][:, None].float()
        masks = np.concatenate([(F.interpolate(c.float(), size=grid, mode="bilinear")[:, 0] > 0.5).cpu().numpy() for c in mk.split(32)])
        return r.boxes.cls.cpu().numpy().astype(int), r.boxes.conf.cpu().numpy(), masks
    return predict


def run(job, predict):
    """The result of `job` (see the module text) as a JSON-ready dict (a value that cannot be computed is None)."""
    images = [Path(job["dataset"]) / "images" / "train" / n for n in job["photos"]]
    missing = [p.name for p in images if not p.is_file() or not label_path(p).is_file()]
    if missing:
        raise SystemExit(f"photo or labels missing: {', '.join(missing[:5])}")
    s, ap = evaluate(predict, images, job["classes"], job["hazard"])
    s = {k: (None if isinstance(v, float) and math.isnan(v) else v) for k, v in s.items()}
    return s | {"per_class": [{"cls": k, "ap50": v[0], "n": v[1]} for k, v in ap.items()]}


def main(argv=None):
    a = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    a.add_argument("--job", required=True); a.add_argument("--out", required=True); a.add_argument("--device", default="0")
    a = a.parse_args(argv)
    job = json.loads(Path(a.job).read_text())
    res = run(job, load_yolo(job["weights"], a.device))
    tmp = Path(a.out + ".tmp")
    tmp.write_text(json.dumps(res))
    tmp.replace(a.out)   # the result appears only when it is complete
    print(f"done: mAP50={res['mAP50_mask']}", flush=True)


if __name__ == "__main__":
    main()
