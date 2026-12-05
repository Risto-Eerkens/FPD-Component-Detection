"""The documents of the Help table on the About page: a folder, titles from index.yaml, only listed files, safe names, content types"""
import os
import sys
import tempfile
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))

from fada_server import help_page as hp
from test_admin import login, make


def main():
    docs = Path(tempfile.mkdtemp()); out = Path(tempfile.mkdtemp())
    (docs / "A1_decisions.pdf").write_bytes(b"%PDF-1.4 fake"); (docs / "README server.md").write_text("# hello\n<script>alert(1)</script>\n"); (docs / "openapi.yaml").write_bytes(b"openapi: 3.1.0\n")
    (docs / "notes.docx").write_bytes(b"PK fake"); (docs / "tool.exe").write_bytes(b"MZ"); (docs / ".hidden.md").write_text("x"); (docs / "sub").mkdir(); (docs / "sub" / "deep.md").write_text("x")
    (out / "secret.md").write_text("SECRET"); os.symlink(out / "secret.md", docs / "link.md")   # a link to a file outside: never listed or served
    (docs / "index.yaml").write_text("files:\n  A1_decisions.pdf:\n    title: API design decisions <b>x</b>\n    description: Why each decision was taken.\n  openapi.yaml:\n    title: OpenAPI\n")
    got = {d["name"]: d for d in hp.list_docs(docs.resolve())}
    assert set(got) == {"A1_decisions.pdf", "README server.md", "openapi.yaml", "notes.docx"}, set(got)   # no exe, no dotfile, no folder, no link, no index.yaml
    assert got["A1_decisions.pdf"]["title"].startswith("API design decisions") and got["A1_decisions.pdf"]["description"] == "Why each decision was taken." and got["README server.md"]["title"] == "README server"
    assert got["openapi.yaml"]["kind"] == "YAML" and got["A1_decisions.pdf"]["size"].endswith("KB")
    assert hp.list_docs(Path(tempfile.mkdtemp()) / "nope") == []
    ld = Path(tempfile.mkdtemp()); (ld / "index.yaml").write_text("links:\n  - {title: GitHub repository, url: 'https://github.com/x/y', description: Code}\n  - {title: Bad, url: 'javascript:alert(1)'}\n  - {title: Plain, url: 'http://x'}\n  - nonsense\n")
    assert hp.list_links(ld) == [{"title": "GitHub repository", "url": "https://github.com/x/y", "description": "Code"}]   # https only, bad entries ignored
    assert hp.list_links(Path(tempfile.mkdtemp())) == []

    s, c, tok, d = make({"help_dir": str(docs)})
    assert c.get("/admin/help/file/openapi.yaml").status_code == 401
    login(c); p = c.get("/admin/about"); assert p.status_code == 200
    for needle in ("API documentation (/docs)", 'href="/docs"', "OpenAPI", "Why each decision was taken.", "README server", "notes", 'href="/admin/help/file/A1_decisions.pdf"'):
        assert needle in p.text, needle
    assert "<b>x</b>" not in p.text and "&lt;b&gt;x&lt;/b&gt;" in p.text   # titles are escaped
    assert "tool.exe" not in p.text and "secret" not in p.text.lower() and "link.md" not in p.text and "deep" not in p.text and ".hidden" not in p.text and str(docs) not in p.text
    r = c.get("/admin/help/file/openapi.yaml"); assert r.status_code == 200 and r.text == "openapi: 3.1.0\n" and r.headers["content-type"].startswith("text/plain") and r.headers["x-content-type-options"] == "nosniff"
    r = c.get("/admin/help/file/README%20server.md"); assert r.status_code == 200 and "sandbox" in r.headers["content-security-policy"] and r.headers["content-disposition"].startswith("inline")   # text: shown, never run
    r = c.get("/admin/help/file/A1_decisions.pdf"); assert r.status_code == 200 and r.headers["content-type"] == "application/pdf" and r.headers["content-disposition"].startswith("inline")
    r = c.get("/admin/help/file/notes.docx"); assert r.status_code == 200 and r.headers["content-disposition"].startswith("attachment")
    for bad in ("tool.exe", "link.md", ".hidden.md", "index.yaml", "nope.pdf", "..%2F..%2Fconfig.yaml", "..%2Fsecret.md", "sub%2Fdeep.md", "%2Fetc%2Fpasswd"):
        assert c.get("/admin/help/file/" + bad).status_code in (400, 404), bad
    assert "SECRET" not in c.get("/admin/help/file/link.md").text
    s2, c2, _, _ = make({"help_dir": str(Path(tempfile.mkdtemp()))}); login(c2); assert 'href="/docs"' in c2.get("/admin/about").text   # an empty folder still links to the API docs
    print("ok: help page")


if __name__ == "__main__":
    main()
