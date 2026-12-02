"""Build leave-one-display-out folds from metadata.csv (needs a filled `display_id` column)"""
import argparse, csv, re
from collections import defaultdict
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--data", default="dataset")
ap.add_argument("--meta", default="metadata.csv")
ap.add_argument("--test", default="D3", help="display kept out for the final test (never used in cross-validation)")
a = ap.parse_args()
root = Path(a.data).resolve()

names = {int(m.group(1)): m.group(2).strip().strip("'\"") for l in (root / "data.yaml").read_text().splitlines()
         if (m := re.match(r"^\s+(\d+):\s*(.+)$", l))}
imgs = {p.name: p for p in (root / "images").rglob("*") if p.suffix.lower() in {".jpg", ".jpeg", ".png"}}

disp = {}
for r in csv.DictReader(open(a.meta, encoding="utf-8")):
    if r["display_id"].strip():
        disp[r["image"]] = r["display_id"].strip()
missing = [n for n in imgs if n not in disp]
if missing:
    raise SystemExit(f"{len(missing)} images without display_id, e.g. {missing[:3]}")

def label_of(p):  # YOLO convention: .../images/
    parts = list(p.parts)   # by path parts: the separator differs on Windows
    i = max(i for i, part in enumerate(parts) if part == "images")
    parts[i] = "labels"
    return Path(*parts).with_suffix(".txt")

by_display = defaultdict(list)
count = defaultdict(lambda: defaultdict(int))  # display -> class -> instances
for n, p in imgs.items():
    d = disp[n]
    by_display[d].append(p)
    lf = label_of(p)
    if lf.exists():
        for l in lf.read_text().splitlines():
            if l.strip():
                count[d][names[int(l.split()[0])]] += 1

out = Path("folds"); out.mkdir(exist_ok=True)
def write(name, train, val):
    d = out / name; d.mkdir(exist_ok=True)
    (d / "train.txt").write_text("\n".join(str(p) for p in sorted(train)) + "\n")
    (d / "val.txt").write_text("\n".join(str(p) for p in sorted(val)) + "\n")
    y = ["path: " + str(d.resolve()), "train: train.txt", "val: val.txt", "names:"]
    y += [f"  {i}: {n}" for i, n in names.items()]
    (d / "data.yaml").write_text("\n".join(y) + "\n")

dev = {d: v for d, v in by_display.items() if d != a.test}
for d, val in dev.items():  # cross-validation over the remaining displays
    write(d, [p for e, ps in dev.items() if e != d for p in ps], val)
write("test", [p for ps in dev.values() for p in ps], by_display[a.test])  # train on all dev displays, evaluate once on the test display
everything = [p for ps in by_display.values() for p in ps]
write("all", everything, everything)  # optional last model on all 5 displays

with open(out / "classes_per_display.csv", "w", newline="") as f:
    w = csv.writer(f); ds = sorted(by_display)
    w.writerow(["class"] + ds)
    for n in names.values():
        w.writerow([n] + [count[d][n] for d in ds])

print("displays:", {d: len(v) for d, v in sorted(by_display.items())})
for n in names.values():
    absent = [d for d in by_display if count[d][n] == 0]
    if absent:
        print(f"  warning: '{n}' has 0 instances in {absent} -> its metric is undefined in those folds")
