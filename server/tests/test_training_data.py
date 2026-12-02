"""The Training page works with any dataset: displays read from metadata.csv, new displays appear, optional rules"""
import sys
import tempfile
from pathlib import Path
from types import SimpleNamespace

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "server")]
from fada_server import training_plan as plan
from fada_server import training_page as tp


def main():
    base = Path(tempfile.mkdtemp()); data = base / "dataset"
    (data / "images" / "train").mkdir(parents=True); (data / "labels" / "train").mkdir(parents=True)
    settings = SimpleNamespace(data_dir=base / "data", classes=["part", "lamp"], hazard_classes=["lamp"])
    cfg = {"pipeline_dir": str(base), "dataset_dir": str(data)}
    rows, why = plan.read_base(settings, cfg); assert rows == {} and "metadata.csv" in why

    def add(display, *names):
        for n in names:
            (data / "images" / "train" / n).write_bytes(b"x")
            (data / "labels" / "train" / (Path(n).stem + ".txt")).write_text("1 0.1 0.1 0.2 0.1 0.2 0.2\n")
        f = base / "metadata.csv"
        head = f.read_text() if f.exists() else "image,display_id\n"
        f.write_text(head + "".join(f"{n},{display}\n" for n in names))

    add("tv-a", "IMG 1.jpg", "IMG 2.jpeg"); add("tv-b", "photo.png")
    (data / "images" / "train" / "stray.jpg").write_bytes(b"x")   # no row: left out, and said so
    store = tp.TrainingStore(base / "training.db")
    p = plan.build_plan(settings, store, cfg)
    assert [r["display"] for r in p["rows"]] == ["tv-a", "tv-b"] and "1 photo(s)" in p["base_why"] and not p["problems"], (p["rows"], p["base_why"], p["problems"])
    assert {r["display"]: r["role"] for r in p["rows"]} == {"tv-a": "train", "tv-b": "validation"} and p["count"]["train"]["lamps"] == 2   # no rule configured: the last display validates, no Test needed
    add("D12", "n1.jpg", "n2.jpg")   # a new display appears by itself
    assert "D12" in [r["display"] for r in plan.build_plan(settings, store, cfg)["rows"]]
    folds, problems = plan.cv_folds(settings, store, cfg, None); assert not problems and len(folds) == 3, problems
    # the optional rules
    cfg = {**cfg, "final_test": "tv-b", "train_only": ["D12"], "used_before": ["tv-a"]}
    r = {r["display"]: r for r in plan.build_plan(settings, store, cfg)["rows"]}
    assert r["tv-b"]["role"] == "test" and r["tv-b"]["why"]["train"] and r["D12"]["why"]["validation"] and r["tv-a"]["why"]["test"], r
    assert "Set at least one monitor to Validation." not in plan.build_plan(settings, store, cfg)["problems"] or r["tv-a"]["role"] == "validation"
    # the final test is made
    cfg2 = {k: v for k, v in cfg.items() if k != "final_test"}
    r2 = {r["display"]: r for r in plan.build_plan(settings, store, cfg2)["rows"]}
    assert not r2["tv-b"]["why"]["train"] and not r2["tv-b"]["why"]["validation"] and r2["tv-b"]["why"]["test"] == "", r2["tv-b"]
    store.add_use({"tv-b": "validation"}, "a training launched from the page")   # what the page recorded stays
    assert plan.build_plan(settings, store, cfg2)["rows"][1]["why"]["test"], "a display used for validation by the page can never be Test"
    print("ok: training data of any dataset")


if __name__ == "__main__":
    main()
