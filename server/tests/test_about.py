"""About page: versions, system, licences read from the installed packages, help"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))

from fada_server import about_page as ab
from test_admin import login, make


def main():
    ver, lic = ab.licence_of("ultralytics"); assert ver and "AGPL" in lic
    assert ab.licence_of("starlette")[1] == "BSD-3-Clause" and ab.licence_of("no-such-package-xyz") == (None, "not installed")
    assert "Copyright" not in ab.licence_of("numpy")[1] and len(ab.licence_of("torch")[1]) <= 60
    s, c, tok, d = make()
    assert c.get("/admin/about").status_code == 303 and c.get("/admin/about").headers["location"] == "/admin/login"
    login(c); p = c.get("/admin/about"); assert p.status_code == 200
    for needle in ("FlAt panel display Disassembly Automation", "Server system", "Licences", "Help", "FADA (this project)", "AGPL-3.0", "Ultralytics YOLO", "AGPL-3.0", "FastAPI", "HTMX", "0BSD", 'href="/docs"', "Admin log", "Python", "Operating system"):
        assert needle in p.text, needle
    assert str(d) not in p.text and "/home/" not in p.text   # no paths
    assert 'href="/admin/about"' in c.get("/admin").text
    assert "the final licence is still to be agreed" not in p.text and "Contact" not in p.text and 'href="/docs"' in p.text and "API documentation (/docs)" in p.text   # no sentence in Licences; Help only goes to the API docs
    import tempfile
    hd = Path(tempfile.mkdtemp()); (hd / "guide.md").write_text("hi"); (hd / "index.yaml").write_text("files:\n  guide.md:\n    title: User guide\n    description: How to use it.\n")
    s3, c3, _, _ = make({"help_dir": str(hd)}); login(c3); a3 = c3.get("/admin/about").text
    assert 'href="/admin/help/file/guide.md"' in a3 and "User guide" in a3 and "How to use it." in a3 and a3.index("API documentation (/docs)") < a3.index("User guide")   # the API docs first, then each document
    assert c3.get("/admin/help/file/guide.md").text == "hi"
    print("ok: about page")


if __name__ == "__main__":
    main()
