"""Plan of a training: which displays go to training, validation or test"""
import csv
import re
from pathlib import Path

ROLES = {"train": "Train", "validation": "Validation", "test": "Test", "off": "Not used"}
# In a cross-validation the same table uses other words
CV_ROLES = {"validation": "Fold", "train": "Always train", "test": "Test", "off": "Not used"}
SERVER_DIR = Path(__file__).resolve().parent.parent
IMAGE_TYPES = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
PIPE_ROLES = ("train", "validation")
NEEDS_VALIDATION = "Set at least one monitor to Validation."   # does not apply to a cross-validation: it sets the validation display of each fold itself

# (key, label, kind, min, max, step, note)
PARAMS = [
    ("imgsz", "Image size", "choice", 512, 1024, (512, 640, 800, 960, 1024), "Pixels of the longest side. 640 is the one we use (800 and 960 gave no gain in the earlier tests, and need much more memory)."),
    ("epochs", "Epochs", "int", 1, 300, 10, "Early stopping ends the run sooner (patience 30)."),
    ("batch", "Batch size", "int", 1, 64, 1, "2 on the 4 GB GTX 1650; 8 was used for model x on 12 GB."),
    ("seed", "Seed", "int", 0, 9999, 1, "Changes the random start; results vary about +-0.03 between seeds."),
    ("degrees", "Rotation (degrees)", "float", 0, 180, 5, "Maximum random rotation."),
    ("copy_paste", "Copy-paste", "float", 0, 1, 0.1, "Probability of pasting segments between photos."),
    ("mosaic", "Mosaic", "float", 0, 1, 0.1, "Probability of 4 photos in one."),
    ("close_mosaic", "Close mosaic (epochs)", "int", 0, 50, 1, "Mosaic and copy-paste are turned off in the last N epochs."),
    ("scale", "Scale", "float", 0, 1, 0.1, "Random zoom range."),
    ("translate", "Translate", "float", 0, 1, 0.05, "Random shift."),
    ("flipud", "Flip up-down", "float", 0, 1, 0.1, ""),
    ("fliplr", "Flip left-right", "float", 0, 1, 0.1, ""),
    ("erasing", "Random erasing", "float", 0, 1, 0.1, ""),
    ("mixup", "Mixup", "float", 0, 1, 0.1, ""),
    ("cutmix", "Cutmix", "float", 0, 1, 0.1, ""),
    ("hsv_h", "Colour: hue", "float", 0, 1, 0.005, ""),
    ("hsv_s", "Colour: saturation", "float", 0, 1, 0.1, ""),
    ("hsv_v", "Colour: brightness", "float", 0, 1, 0.1, ""),
    ("shear", "Shear (degrees)", "float", 0, 10, 0.5, "Kept at 0: it lowered mAP50 in the quick test."),
    ("perspective", "Perspective", "float", 0, 0.001, 0.0001, "Kept at 0: it lowered mAP50 in the quick test."),
    ("noise_p", "Camera noise (probability)", "float", 0, 1, 0.1, "Noise, blur, JPEG, brightness (augment_extra.py). 0 = off."),
    ("flare_p", "Sun or lamp flare (probability)", "float", 0, 1, 0.1, "0 = off."),
    ("shadow_p", "Shadow (probability)", "float", 0, 1, 0.1, "0 = off."),
    ("fog_p", "Haze (probability)", "float", 0, 1, 0.1, "0 = off."),
]
EXTRA_DEFAULTS = {"noise_p": 0.0, "flare_p": 0.0, "shadow_p": 0.0, "fog_p": 0.0}


def rules(cfg):
    """(final test display or "", displays only used for training, preferred validation display or "", displays used before) of config.yaml."""
    names = lambda v: tuple(str(x) for x in ([v] if isinstance(v, str) else v or ()))
    return str(cfg.get("final_test") or ""), names(cfg.get("train_only")), str(cfg.get("validation_default") or ""), names(cfg.get("used_before"))


def configured_history(cfg):
    """{display: roles} that follow from the configuration."""
    final, train_only, _, used = rules(cfg)
    out = {d: ("train", "validation") for d in used} | {d: ("train",) for d in train_only}
    return out | ({final: ("test",)} if final else {})


def natural(d):
    m = re.match(r"^D(\d+)$", d or "")
    return (0, int(m.group(1)), "") if m else (1, 0, (d or "").lower())   # D1, D2, 


def _labels(dataset_dir, stem, classes, hazard):
    f = Path(dataset_dir) / "labels" / "train" / (stem + ".txt")
    n = lamps = 0
    if f.exists():
        for line in f.read_text().splitlines():
            p = line.split()
            if p and p[0].isdigit() and int(p[0]) < len(classes):
                n += 1
                lamps += classes[int(p[0])] in hazard
    return n, lamps


def base_paths(settings, cfg):
    """(dataset folder, display listing, source) of the base dataset. The one imported in Edit profile (root) comes first,
    then the one set in config.yaml (admin.training.dataset_dir); (None, None, "none") when there is none: the Training
    page then uses only the photos that come from the review."""
    imported = settings.data_dir / "base_dataset"
    if (imported / "images" / "train").is_dir():
        return imported, imported / "display_ids.csv", "imported"
    if cfg.get("dataset_dir"):
        pipe = (SERVER_DIR / (cfg.get("pipeline_dir") or "..")).resolve()
        return (SERVER_DIR / cfg["dataset_dir"]).resolve(), pipe / (cfg.get("display_file") or "metadata.csv"), "configured"
    return None, None, "none"


def read_base(settings, cfg):
    """{display: [{id, name, objects, lamps}]} of the base dataset, and a text when it cannot be read completely."""
    dataset, listing, source = base_paths(settings, cfg)
    if source == "none":
        return {}, ""
    folder = dataset / "images" / "train"
    if not listing.is_file() or not folder.is_dir():
        gone = listing.name if not listing.is_file() else "images/train"
        return {}, f"Base dataset not found ({gone} is missing). Check admin.training.dataset_dir and display_file in config.yaml, or import a dataset in Edit profile."
    with open(listing, newline="", encoding="utf-8-sig") as fh:
        ids = {r["image"].strip(): (r.get("display_id") or "").strip() for r in csv.DictReader(fh) if r.get("image")}
    out, unknown = {}, []
    for f in sorted(folder.iterdir(), key=lambda p: (natural_photo(p.name), p.name)):
        if f.suffix.lower() not in IMAGE_TYPES:
            continue
        d = ids.get(f.name)
        if not d:
            unknown.append(f.name)
            continue
        n, lamps = _labels(dataset, f.stem, settings.classes, settings.hazard_classes)
        out.setdefault(d, []).append({"id": f.stem, "name": f.name, "objects": n, "lamps": lamps})
    why = f"{len(unknown)} photo(s) of the base dataset have no display_id in {listing.name} and are not used (first: {unknown[0]})." if unknown else ""
    return out, why


def natural_photo(name):
    m = re.match(r"^(\d+)", name)
    return int(m.group(1)) if m else 10 ** 12


def pool_photos(settings):
    """The photos exported to training from the review: [{id, name, display, station, objects, lamps}]."""
    root = settings.data_dir / "training_pool"
    f = root / "metadata.csv"
    out = []
    if not f.exists():
        return out
    with open(f, newline="") as fh:
        for r in csv.DictReader(fh):
            stem = Path(r["image"]).stem
            lab, lamps = root / "labels" / (stem + ".txt"), 0
            n = 0
            for line in lab.read_text().splitlines() if lab.exists() else []:
                p = line.split()
                if p and p[0].isdigit() and int(p[0]) < len(settings.classes):
                    n += 1
                    lamps += settings.classes[int(p[0])] in settings.hazard_classes
            out.append({"id": stem, "name": r["image"], "display": r.get("display_id", ""), "station": r.get("station_id", ""), "objects": n, "lamps": lamps})
    return out


def allowed_roles(display, history, final_test="", train_only=()):
    """{role: why-not text or ''} for a monitor given what it was used for before (set of roles). The final test monitor can only be Test."""
    if final_test and display == final_test:
        no = f"{final_test} is the final test display."
        return {"train": no, "validation": no, "test": "", "off": no}
    why = {r: "" for r in ROLES}
    if display in train_only:
        why["validation"] = why["test"] = f"{display} is only used for training."
        return why
    if history & set(PIPE_ROLES):
        why["test"] = "It was already used for training or validation: it can never be Test."
    if "test" in history:
        why["train"] = why["validation"] = "It was used as Test: it cannot be training or validation any more."
    return why


def page_role(raw, cv, switched, only_train, preferred):
    """The role of the pipeline for a value posted by the table"""
    if switched and cv and raw in PIPE_ROLES:
        return "train" if only_train else "validation"
    if switched and not cv and raw == "validation" and not preferred:
        return "train"
    return raw


def build_plan(settings, store, cfg, form=None):
    """The data part of the page. form: the posted fields (role_<display>, inc_<photo>, plan=1) or None for the defaults."""
    base, base_why = read_base(settings, cfg)
    pool = pool_photos(settings)
    posted = bool(form and form.get("plan"))
    hist = store.use_history()   # what the pages recorded ...
    for d, rs in configured_history(cfg).items():   # ... and what config.yaml says
        hist.setdefault(d, set()).update(rs)
    confirmed = store.confirmed_roles()
    trained = store.trained_set()   # photos of the review that a successful training already used
    shows = sorted(set(base) | {p["display"] for p in pool if p["display"]}, key=natural)
    final, train_only, preferred, _ = rules(cfg)
    can_validate = [d for d in shows if d != final and d not in train_only and "test" not in hist.get(d, ())]
    default_role = {preferred if preferred in can_validate else (can_validate[-1] if can_validate else ""): "validation"} | ({final: "test"} if final else {})
    cv = bool(form and form.get("kind") == "cv")   # the page is in cross-validation mode: its roles are CV_ROLES
    switched = cv != ((form or {}).get("prev_kind") == "cv") if (form or {}).get("prev_kind") else False   # the type was changed with this post: the roles still come from the other mode
    added = {k[4:] for k in form if k.startswith("inc_")} if (form and form.get("snap")) else store.added_set()   # a launched job keeps the photos frozen when it was created
    old, pool = [p for p in pool if p["id"] in trained], [p for p in pool if p["id"] not in trained]   # `pool` = the new photos only
    for p in pool:
        p["included"] = p["id"] in added
    rows, problems, count = [], [], {r: {"photos": 0, "lamps": 0, "displays": 0} for r in ROLES}
    files = {r: [] for r in ROLES}   # the photos of each role
    for d in shows:
        h = set(hist.get(d, ()))
        why = allowed_roles(d, h, final, train_only)
        role = (form.get("role_" + d) if posted else None) or confirmed.get(d) or default_role.get(d, "train")   # posted value, else the confirmed one, else the default
        if posted:
            role = page_role(role, cv, switched, d in train_only, d == preferred)
        if role not in ROLES:
            role = "off"
        if why.get(role):   # a default or a posted value that the rules forbid
            if posted:
                problems.append(f"{d}: {ROLES[role]} is not allowed. {why[role]}")
            role = next((r for r in ("train", "validation", "test", "off") if not why[r]), "off")
        b = base.get(d, [])
        ot = [p for p in old if p["display"] == d]   # already used by a successful training: counted with the base photos
        np_ = [p for p in pool if p["display"] == d]
        inc = [p for p in np_ if p["included"]]
        photos, lamps = len(b) + len(ot) + len(inc), sum(x["lamps"] for x in b) + sum(x["lamps"] for x in ot) + sum(x["lamps"] for x in inc)
        rows.append({"display": d, "base": len(b) + len(ot), "pool": len(np_), "pool_in": len(inc), "lamps": lamps, "role": role, "why": why, "history": sorted(h)})
        files[role] += [("base", x["name"]) for x in b] + [("pool", x["name"]) for x in ot] + [("pool", x["name"]) for x in inc]
        c = count[role]
        c["photos"] += photos; c["lamps"] += lamps; c["displays"] += 1
    for role in (("validation",) if cv else ("train", "validation")) + (("test",) if final else ()):   # a plan needs a monitor in each of these roles
        if not count[role]["displays"]:
            problems.append(NEEDS_VALIDATION if role == "validation" else f"Set at least one monitor to {ROLES[role]}.")
    warnings = []
    if count["validation"]["photos"] and not count["validation"]["lamps"]:
        warnings.append("The validation monitors have no lamps: the lamp recall cannot be measured.")
    return {"rows": rows, "pool": pool, "files": files, "count": count, "problems": problems, "warnings": warnings, "base_why": base_why, "base_none": base_paths(settings, cfg)[2] == "none", "posted": posted}


def cv_folds(settings, store, cfg, form):
    """The folds of a cross-validation (leave one display out) built from the roles of the page: (folds, problems)"""
    base_form = {k: v for k, v in {**(form or {}), "plan": "1"}.items() if k not in ("kind", "prev_kind")}   # the fold forms are single trainings
    f0 = {**(form or {}), "plan": "1", "kind": "cv"}
    if not any(k.startswith("role_") for k in f0):
        f0["prev_kind"] = "single"   # no table was posted: the defaults of a single training become folds
    first = build_plan(settings, store, cfg, f0)   # the table, read in cross-validation mode
    roles = {r["display"]: r["role"] for r in first["rows"]}
    problems = [p for p in first["problems"] if p != NEEDS_VALIDATION]
    used = [r["display"] for r in first["rows"] if roles[r["display"]] in PIPE_ROLES]
    held = [r["display"] for r in first["rows"] if roles[r["display"]] == "validation" and r["display"] not in rules(cfg)[1] and r["base"] + r["pool_in"] > 0]
    folds = []
    for d in held:
        f = {**base_form, **{"role_" + x: r for x, r in roles.items()}, **{"role_" + x: "train" for x in used}, "role_" + d: "validation"}
        p = build_plan(settings, store, cfg, f)
        problems += [x for x in p["problems"] if x not in problems]
        folds.append({"display": d, "form": f, "plan": p})
    if len(held) < 2:
        problems.append("A cross-validation needs at least two displays with photos set to Fold.")
    return folds, list(dict.fromkeys(problems))


def parse_params(form, defaults):
    """Values of the parameter boxes: (values, errors {key: text}). An empty or missing box means the default."""
    vals, errs = {}, {}
    for key, label, kind, lo, hi, step, note in PARAMS:
        raw = (form.get("p_" + key) or "").strip().replace(",", ".") if form else ""
        if raw == "":
            vals[key] = defaults[key]
            continue
        try:
            v = int(raw) if kind in ("int", "choice") else float(raw)
        except ValueError:
            errs[key] = f"{label}: not a number."
            vals[key] = defaults[key]
            continue
        if kind == "choice":
            if v not in step:
                errs[key] = f"{label}: choose one of {', '.join(map(str, step))}."
                vals[key] = defaults[key]
            else:
                vals[key] = v
            continue
        if not (lo <= v <= hi):
            errs[key] = f"{label}: between {lo} and {hi}."
            vals[key] = defaults[key]
            continue
        vals[key] = v
    return vals, errs
