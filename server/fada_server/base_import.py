"""Import of the base dataset (Edit profile, root only): a .zip in YOLO segmentation """
import csv
import io
import shutil
import stat
import zipfile
from pathlib import Path, PurePosixPath

from fada_server.training_plan import IMAGE_TYPES

MAX_FILES = 200_000
MAX_SHOWN = 5   # bad lines shown in an error


def _names_of(yaml_text):
    """Class names of a data.yaml ({id: name} or a list), or None when they cannot be read."""
    import yaml
    try:
        names = (yaml.safe_load(yaml_text) or {}).get("names")
    except yaml.YAMLError:
        return None
    if isinstance(names, dict):
        try:
            return [names[k] for k in sorted(names, key=int)]
        except (TypeError, ValueError):
            return None
    return list(names) if isinstance(names, list) else None


def _bad_line(line, n_classes):
    p = line.split()
    if not p:
        return ""
    if not p[0].isdigit() or int(p[0]) >= n_classes:
        return f"class {p[0]} does not exist (0 to {n_classes - 1})"
    xy = p[1:]
    if len(xy) < 6 or len(xy) % 2:
        return "a polygon needs an even number of at least 6 coordinates"
    try:
        if any(not 0 <= float(v) <= 1 for v in xy):
            return "coordinates must be between 0 and 1"
    except ValueError:
        return "a coordinate is not a number"
    return ""


def check_zip(path, classes, max_unpacked_mb):
    """Checks the zip without extracting it. Returns (summary, warnings); raises ValueError with the reason."""
    try:
        z = zipfile.ZipFile(path)
    except zipfile.BadZipFile:
        raise ValueError("The file is not a valid .zip.")
    with z:
        infos = [i for i in z.infolist() if not i.is_dir()]
        if not infos:
            raise ValueError("The .zip is empty.")
        if len(infos) > MAX_FILES:
            raise ValueError(f"The .zip has more than {MAX_FILES} files.")
        total = sum(i.file_size for i in infos)
        if total > max_unpacked_mb * 2 ** 20:
            raise ValueError(f"The .zip would take {total / 2 ** 20:.0f} MB once extracted; the limit is {max_unpacked_mb} MB.")
        for i in infos:
            p = PurePosixPath(i.filename.replace("\\", "/"))
            if p.is_absolute() or ".." in p.parts or ":" in p.parts[0]:
                raise ValueError(f"Unsafe path in the .zip: {i.filename}")
            if stat.S_ISLNK(i.external_attr >> 16):
                raise ValueError(f"Links are not accepted in the .zip: {i.filename}")
        # the folder that holds images/train (the zip root or one top folder)
        tops = {PurePosixPath(i.filename).parts[0] for i in infos}
        prefix = ""
        if not any(i.filename.startswith("images/train/") for i in infos):
            prefix = next((t + "/" for t in tops if any(i.filename.startswith(t + "/images/train/") for i in infos)), None)
            if prefix is None:
                raise ValueError("The .zip has no images/train folder (YOLO format).")
        inner = {i.filename[len(prefix):]: i for i in infos if i.filename.startswith(prefix)}
        images = {k.rsplit("/", 1)[1]: v for k, v in inner.items() if k.startswith("images/train/") and k.count("/") == 2 and Path(k).suffix.lower() in IMAGE_TYPES}
        labels = {k.rsplit("/", 1)[1]: v for k, v in inner.items() if k.startswith("labels/train/") and k.count("/") == 2 and k.endswith(".txt")}
        if not images:
            raise ValueError("images/train has no photos (.jpg, .png, ...).")
        if not labels:
            raise ValueError("labels/train has no .txt label files.")
        stems = {Path(n).stem for n in images}
        orphans = sorted(n for n in labels if Path(n).stem not in stems)
        if orphans:
            raise ValueError(f"{len(orphans)} label file(s) have no photo (first: {orphans[0]}).")
        listing = inner.get("display_ids.csv") or inner.get("metadata.csv")
        if listing is None:
            raise ValueError("The .zip needs display_ids.csv or metadata.csv (columns image, display_id) next to images/.")
        rows = list(csv.DictReader(io.StringIO(z.read(listing).decode("utf-8-sig", errors="replace"))))
        if not rows or "image" not in rows[0] or "display_id" not in rows[0]:
            raise ValueError(f"{Path(listing.filename).name} needs the columns image and display_id.")
        ids = {r["image"].strip(): (r["display_id"] or "").strip() for r in rows if (r.get("image") or "").strip()}
        warnings = []
        if "data.yaml" in inner:
            names = _names_of(z.read(inner["data.yaml"]).decode("utf-8", errors="replace"))
            if names is None:
                warnings.append("data.yaml could not be read: the class order was not checked.")
            elif names != list(classes)[:len(names)]:
                k = next((i for i, (a, b) in enumerate(zip(names, classes)) if a != b), min(len(names), len(classes)))
                raise ValueError(f"The classes of data.yaml are not those of this server, in the same order (first difference at id {k}: "
                                 f"{names[k] if k < len(names) else '-'} in data.yaml, {classes[k] if k < len(classes) else '-'} on this server).")
        else:
            warnings.append("No data.yaml in the .zip: the class order could not be checked.")
        bad, objects = [], 0
        for name, info in sorted(labels.items()):
            for no, line in enumerate(z.read(info).decode("utf-8", errors="replace").splitlines(), 1):
                why = _bad_line(line, len(classes))
                if why:
                    bad.append(f"{name} line {no}: {why}")
                elif line.strip():
                    objects += 1
        if bad:
            raise ValueError(f"{len(bad)} bad label line(s): " + "; ".join(bad[:MAX_SHOWN]) + ("; ..." if len(bad) > MAX_SHOWN else "."))
        no_id = sorted(n for n in images if not ids.get(n))
        if len(no_id) == len(images):
            raise ValueError("No photo of images/train has a display_id in the CSV.")
        if no_id:
            warnings.append(f"{len(no_id)} photo(s) have no display_id and will not be used (first: {no_id[0]}).")
        no_label = len(stems - {Path(n).stem for n in labels})
        if no_label:
            warnings.append(f"{no_label} photo(s) have no label file (used as photos without objects).")
        displays = sorted({ids[n] for n in images if ids.get(n)})
        summary = {"prefix": prefix, "photos": len(images), "objects": objects, "displays": displays, "bytes": total,
                   "members": {"images": images, "labels": labels}, "ids": {n: ids[n] for n in images if ids.get(n)}}
        return summary, warnings


def install_zip(path, data_dir, summary):
    """Extracts the checked photos and labels to data_dir/base_dataset.new, writes display_ids.csv, swaps it in
    (the previous base dataset becomes base_dataset.old; an older .old is deleted)."""
    data_dir = Path(data_dir)
    new, cur, old = data_dir / "base_dataset.new", data_dir / "base_dataset", data_dir / "base_dataset.old"
    shutil.rmtree(new, ignore_errors=True)
    if cur.exists():
        shutil.rmtree(old, ignore_errors=True)   # only one backup: the dataset in use now becomes it
    (new / "images" / "train").mkdir(parents=True)
    (new / "labels" / "train").mkdir(parents=True)
    try:
        with zipfile.ZipFile(path) as z:
            for kind in ("images", "labels"):
                for name, info in summary["members"][kind].items():
                    with z.open(info) as src, open(new / kind / "train" / name, "wb") as dst:
                        shutil.copyfileobj(src, dst, 2 ** 20)
        with open(new / "display_ids.csv", "w", newline="", encoding="utf-8") as fh:
            w = csv.writer(fh)
            w.writerow(["image", "display_id"])
            w.writerows(sorted(summary["ids"].items()))
    except Exception:
        shutil.rmtree(new, ignore_errors=True)
        raise
    if cur.exists():
        cur.rename(old)
    new.rename(cur)


def describe(settings, cfg):
    """What the Edit profile section shows: the source of the base dataset and its counts."""
    from fada_server import training_plan as plan
    dataset, listing, source = plan.base_paths(settings, cfg)
    if source == "none":
        return {"source": "none", "photos": 0, "displays": []}
    base, _ = plan.read_base(settings, cfg)
    return {"source": source, "photos": sum(len(v) for v in base.values()), "displays": sorted(base, key=plan.natural), "path": str(dataset)}
