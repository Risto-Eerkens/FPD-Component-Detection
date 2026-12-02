"""A FAKE train.py for the admin-site demo: it only pretends to train"""
import math
import random
import sys
import tempfile
import time
from pathlib import Path

a = dict(zip(sys.argv[1::2], sys.argv[2::2]))
fold, tag, model, epochs, batch = a.get("--fold", "demo"), a.get("--tag", ""), a.get("--model", "yolo26s-seg.pt"), int(a.get("--epochs", 5)), int(a.get("--batch", 2))
imgsz = a.get("--imgsz", "640")
FAIL_FLAG = Path(tempfile.gettempdir()) / "fada_demo_fail"
fail = FAIL_FLAG.exists() or int(a.get("--seed", 0)) == 13   # the demo's little secret: Seed 13 also fails
if FAIL_FLAG.exists():
    FAIL_FLAG.unlink()
lst = lambda f: [x for x in (Path("folds") / fold / f).read_text().split("\n") if x.strip()] if (Path("folds") / fold / f).exists() else []
n_train, n_val = len(lst("train.txt")), len(lst("val.txt"))
run = Path("runs") / f"{Path(model).stem}_{tag}" / fold
(run / "weights").mkdir(parents=True, exist_ok=True)
random.seed(7)
P = lambda s="": print(s, flush=True)
P("FAKE training (demo): nothing is really trained. Photos and options are the ones of the Training page.")
P(f"Ultralytics 8.4.208 (fake) Python-3.14 CUDA:0 (demo)  model={model} fold={fold} epochs={epochs} batch={batch} imgsz={imgsz}")
P(f"options: {' '.join(sys.argv[1:])}")
P(f"Using {n_train} train, {n_val} val images for fraction=1.0 at imgsz={imgsz}")
P(f"Logging results to {run}")
P(f"Starting training for {epochs} epochs...")
rows = ["epoch,time,metrics/mAP50(M),metrics/mAP50-95(M)"]
iters = max(1, math.ceil(n_train / max(1, batch)))
t0 = time.time()
for e in range(1, epochs + 1):
    k = 1 - math.exp(-e / max(3.0, epochs / 6))   # how far the fake training has come, 0 to 1
    box, seg, cls = 1.2 - 0.6 * k + random.uniform(-.03, .03), 3.4 - 1.5 * k + random.uniform(-.05, .05), 7.2 - 4.5 * k + random.uniform(-.1, .1)
    P("      Epoch    GPU_mem   box_loss   seg_loss   cls_loss    l1_loss   sem_loss  Instances       Size")
    P(f"{e:>7}/{epochs:<5}{0.30 + 0.68 * batch:>6.2f}G{box:>11.4g}{seg:>11.4g}{cls:>11.4g}{0.02 - 0.01 * k:>11.4g}{9.7 - 0.4 * k:>11.4g}{random.randint(6, 20):>11}        {imgsz}: 100% ━━━━━━━━━━━━ {iters}/{iters} 2.4it/s")
    time.sleep(0.8)
    m50 = max(0.0, min(0.9, 0.15 + 0.5 * k + random.uniform(-.03, .03)))
    m5095 = m50 * 0.62
    P("                 Class     Images  Instances      Box(P          R      mAP50  mAP50-95)     Mask(P          R      mAP50  mAP50-95)")
    P(f"                   all{n_val:>11}{n_val * 3:>11}{0.4 + 0.3 * k:>11.3g}{0.35 + 0.3 * k:>11.3g}{m50 + 0.02:>11.3g}{m5095 + 0.01:>11.3g}{0.4 + 0.3 * k:>11.3g}{0.35 + 0.3 * k:>11.3g}{m50:>11.3g}{m5095:>11.3g}")
    rows.append(f"{e},{time.time() - t0 + e * 1.2:.1f},{m50:.4f},{m5095:.4f}")
    (run / "results.csv").write_text("\n".join(rows) + "\n")
    time.sleep(1.2)
    if fail and e == min(2, epochs):
        P("Traceback (most recent call last):")
        P('  File "train.py", line 61, in <module>')
        P("torch.OutOfMemoryError: CUDA out of memory. Tried to allocate 20.00 MiB. GPU 0 has a total capacity of 3.63 GiB (FAKE error of the demo).")
        sys.exit(1)
(run / "weights" / "best.pt").write_bytes(b"PK" + b"fake demo weights")
P(f"{epochs} epochs completed in {(time.time() - t0) / 3600:.3f} hours.")
P(f"Results saved to {run}")
