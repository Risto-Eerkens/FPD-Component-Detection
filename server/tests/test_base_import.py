"""Base dataset import (Edit profile, root only): checks of the .zip, swap with one backup, the Training page uses it, no base = neutral note"""
import io
import sys
import tempfile
import zipfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_server import admin
from fada_server import base_import
from fada_server import training_plan as plan
from test_admin import PW, login, make


def zbytes(files, top=""):
    b = io.BytesIO()
    with zipfile.ZipFile(b, "w") as z:
        for name, data in files.items():
            z.writestr(top + name, data)
    return b.getvalue()


def good(classes, n=3, display="D1"):
    lamp = classes.index("backlight_strip")
    f = {"data.yaml": "names:\n" + "".join(f"  {i}: {c}\n" for i, c in enumerate(classes)), "display_ids.csv": "image,display_id\n"}
    for i in range(n):
        f[f"images/train/p{i}.jpg"] = b"x"
        f[f"labels/train/p{i}.txt"] = f"{lamp} 0.1 0.1 0.2 0.1 0.2 0.2\n0 0.3 0.3 0.4 0.3 0.4 0.4\n"
        f["display_ids.csv"] += f"p{i}.jpg,{display if i else 'D2'}\n"
    return f


def main():
    s, c, tok, d = make({"training": {"watch": False}})
    classes = list(s.classes)
    # unit: the checks of the zip
    tmp = Path(tempfile.mkdtemp())

    def check(files, top=""):
        p = tmp / "t.zip"; p.write_bytes(zbytes(files, top))
        return base_import.check_zip(p, classes, 100)

    sm, warns = check(good(classes)); assert sm["photos"] == 3 and sm["objects"] == 6 and sm["displays"] == ["D1", "D2"] and not warns, (sm, warns)
    sm, _ = check(good(classes), top="MyData/"); assert sm["prefix"] == "MyData/" and sm["photos"] == 3   # one top folder is fine
    bad = lambda files, text: (lambda e: text in e)(_err(check, files))
    assert bad({**good(classes), "../evil.txt": "x"}, "Unsafe path")
    assert bad({k: v for k, v in good(classes).items() if k != "display_ids.csv"}, "display_ids.csv or metadata.csv")
    assert bad({**good(classes), "labels/train/p1.txt": "99 0.1 0.1 0.2 0.1 0.2 0.2\n"}, "class 99 does not exist")
    assert bad({**good(classes), "labels/train/p1.txt": "0 0.1 0.1 0.2 1.5 0.2 0.2\n"}, "between 0 and 1")
    assert bad({**good(classes), "labels/train/p1.txt": "0 0.1 0.1 0.2\n"}, "at least 6")
    assert bad({**good(classes), "labels/train/zz.txt": ""}, "have no photo")
    swapped = classes[:]; swapped[0], swapped[1] = swapped[1], swapped[0]
    assert bad({**good(classes), "data.yaml": "names: " + str(swapped)}, "first difference at id 0")
    assert bad({"readme.txt": "x"}, "no images/train")
    _, warns = check({k: v for k, v in good(classes).items() if k != "data.yaml"}); assert any("No data.yaml" in w for w in warns)
    _, warns = check({**good(classes), "display_ids.csv": "image,display_id\np0.jpg,D1\np1.jpg,D1\n"}); assert any("1 photo(s) have no display_id" in w for w in warns)
    lnk = io.BytesIO()
    with zipfile.ZipFile(lnk, "w") as z:
        for k, v in good(classes).items():
            z.writestr(k, v)
        i = zipfile.ZipInfo("images/train/link.jpg"); i.external_attr = (0o120777 << 16); z.writestr(i, "/etc/passwd")
    (tmp / "l.zip").write_bytes(lnk.getvalue()); assert "Links are not accepted" in _err(lambda f: base_import.check_zip(tmp / "l.zip", classes, 100), None)
    big = tmp / "big.zip"; big.write_bytes(zbytes({**good(classes), "images/train/huge.jpg": b"0" * (3 * 2 ** 20)}))
    assert "the limit is 2 MB" in _err(lambda f: base_import.check_zip(big, classes, 2), None)

    # no base dataset: a neutral note, no red error
    cfg = {"watch": False}
    pl = plan.build_plan(s, _store(d), cfg); assert pl["base_none"] and pl["base_why"] == "" and pl["rows"] == []
    assert plan.base_paths(s, cfg)[2] == "none"

    # the route: root only, password, CSRF
    login(c); ck = next(iter(c.app.state.admin_sessions.values()))["csrf"]
    pg = c.get("/admin/profile"); assert 'hx-get="/admin/part/basedata"' in pg.text
    part = c.get("/admin/part/basedata"); assert "Base dataset" in part.text and "No base dataset" in part.text and 'hx-encoding="multipart/form-data"' in part.text
    up = lambda data, pw=PW, tok=None, **k: c.post("/admin/basedata/import", data={"csrf": tok or ck, "current": pw, **k}, files={"file": ("ds.zip", data, "application/zip")})
    assert up(zbytes(good(classes)), tok="x").status_code == 403
    assert "The password is wrong" in up(zbytes(good(classes)), pw="wrong-password").text
    assert "must be a .zip" in c.post("/admin/basedata/import", data={"csrf": ck, "current": PW}, files={"file": ("ds.tar", b"x")}).text
    assert "not a valid .zip" in up(b"not a zip").text
    r = up(zbytes(good(classes))); assert "Base dataset imported: 3 photos of 2 FPD(s)." in r.text and "Source" not in r.text and 'name="replace"' in r.text, r.text
    assert (d / "base_dataset" / "images" / "train" / "p0.jpg").is_file() and (d / "base_dataset" / "display_ids.csv").read_text().startswith("image,display_id")
    assert not list(d.glob("base_upload_*.zip"))   # the upload is deleted
    pl = plan.build_plan(s, _store(d), cfg); assert [r["display"] for r in pl["rows"]] == ["D1", "D2"] and not pl["base_none"] and pl["count"]["train"]["lamps"] + pl["count"]["validation"]["lamps"] == 3
    assert c.app.state.trainer.dataset == d / "base_dataset"
    # replacing needs the box; the old one is kept as the only backup
    assert "already an imported base dataset" in up(zbytes(good(classes, 4, "D9"))).text
    assert "4 photos of 2 FPD(s)" in up(zbytes(good(classes, 4, "D9")), replace="1").text and (d / "base_dataset.old" / "images" / "train" / "p0.jpg").is_file()
    assert "5 photos" in up(zbytes(good(classes, 5)), replace="1").text and len(list(d.glob("base_dataset*"))) == 2
    # a bad zip changes nothing
    assert "class 99" in up(zbytes({**good(classes), "labels/train/p1.txt": "99 0.1 0.1 0.2 0.1 0.2 0.2\n"}), replace="1").text and len(list((d / "base_dataset" / "images" / "train").iterdir())) == 5
    # not while a training waits
    jid = c.app.state.trainer.jobs.create("ana", "s", {}, {}, "2099-01-01T00:00:00", status="scheduled")
    assert "cannot change now" in up(zbytes(good(classes)), replace="1").text
    c.app.state.trainer.jobs.event(jid, "cancelled")
    # a plain admin: no card, refused on the server
    admin.set_admin(d / "admins.yaml", "bob", "bobs-own-password", role="admin")
    from fastapi.testclient import TestClient
    b = TestClient(c.app, follow_redirects=False); login(b, "bob", "bobs-own-password")
    kb = next(v for v in c.app.state.admin_sessions.values() if v["user"] == "bob")["csrf"]
    assert 'hx-get="/admin/part/basedata"' not in b.get("/admin/profile").text and b.get("/admin/part/basedata").text == ""
    assert b.post("/admin/basedata/import", data={"csrf": kb, "current": "bobs-own-password"}, files={"file": ("ds.zip", zbytes(good(classes)))}).status_code == 403
    print("ok: base dataset import")


def _err(fn, arg):
    try:
        fn(arg)
    except ValueError as e:
        return str(e)
    raise AssertionError("no error")


def _store(d):
    from fada_server import training_page as tp
    return tp.TrainingStore(d / "training.db")


if __name__ == "__main__":
    main()
