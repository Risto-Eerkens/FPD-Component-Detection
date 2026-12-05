"""Help documents: the Help table of the About page links to the project documents"""
import re
from datetime import datetime
from pathlib import Path

import yaml
from fastapi import Request
from fastapi.responses import FileResponse, RedirectResponse, Response

SERVER_DIR = Path(__file__).resolve().parent
NAME_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._ -]{0,119}$")
KINDS = {"pdf": "application/pdf", "md": "text/plain; charset=utf-8", "txt": "text/plain; charset=utf-8", "yaml": "text/plain; charset=utf-8", "yml": "text/plain; charset=utf-8",
         "json": "text/plain; charset=utf-8", "csv": "text/plain; charset=utf-8", "png": "image/png", "jpg": "image/jpeg", "jpeg": "image/jpeg",
         "docx": "application/vnd.openxmlformats-officedocument.wordprocessingml.document", "xlsx": "application/vnd.openxmlformats-officedocument.spreadsheetml.sheet"}
INLINE = {"pdf", "md", "txt", "yaml", "yml", "json", "csv", "png", "jpg", "jpeg"}   # shown in the browser
MAX_FILES = 200


def help_dir(settings):
    d = (settings.admin or {}).get("help_dir") or "help_docs"
    return (SERVER_DIR / d).resolve()


def _size(n):
    return f"{n / 1048576:.1f} MB" if n >= 1048576 else f"{max(1, round(n / 1024))} KB"


def list_docs(folder):
    """[{name, title, description, kind, size, updated}] of the allowed files of the folder, by title."""
    meta = {}
    try:
        meta = ((yaml.safe_load((folder / "index.yaml").read_text()) or {}).get("files") or {})
    except (OSError, yaml.YAMLError, AttributeError):
        meta = {}
    out = []
    try:
        entries = sorted(folder.iterdir())
    except OSError:
        return out
    for f in entries[:MAX_FILES * 3]:
        kind = f.suffix.lower().lstrip(".")
        if f.name == "index.yaml" or not NAME_RE.match(f.name) or kind not in KINDS or f.is_symlink() or not f.is_file() or f.resolve().parent != folder:
            continue
        m = meta.get(f.name) if isinstance(meta.get(f.name), dict) else {}
        st = f.stat()
        out.append({"name": f.name, "title": str(m.get("title") or f.stem.replace("_", " ")).strip()[:120], "description": str(m.get("description") or "").strip()[:300], "kind": kind.upper(),
                    "size": _size(st.st_size), "updated": datetime.fromtimestamp(st.st_mtime).strftime("%Y-%m-%d")})
    out.sort(key=lambda d: d["title"].lower())
    return out[:MAX_FILES]


def list_links(folder):
    """[{title, url, description}] of the `links` of index.yaml (https addresses only), in the order written."""
    try:
        links = (yaml.safe_load((folder / "index.yaml").read_text()) or {}).get("links") or []
    except (OSError, yaml.YAMLError, AttributeError):
        return []
    out = []
    for l in links[:MAX_FILES] if isinstance(links, list) else []:
        if isinstance(l, dict) and str(l.get("url") or "").startswith("https://") and l.get("title"):
            out.append({"title": str(l["title"]).strip()[:120], "url": str(l["url"]).strip()[:300], "description": str(l.get("description") or "").strip()[:300]})
    return out


def install_help_pages(app, settings, session_of, ppage):
    folder = help_dir(settings)

    @app.get("/admin/help/file/{name}", include_in_schema=False)
    def help_file(name: str, request: Request):
        if session_of(request, touch=False) is None:
            return Response(status_code=401)
        doc = next((d for d in list_docs(folder) if d["name"] == name), None)   # only a file of the list, by its exact name
        if doc is None:
            return Response("Unknown document.", status_code=404, headers={"Cache-Control": "no-store", "X-Content-Type-Options": "nosniff"})
        kind = name.rsplit(".", 1)[-1].lower()
        disp = "inline" if kind in INLINE else "attachment"
        return FileResponse(folder / name, media_type=KINDS[kind], headers={"Content-Disposition": f'{disp}; filename="{name}"', "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store",
                                                                              "Content-Security-Policy": "default-src 'none'; img-src 'self'; style-src 'unsafe-inline'; sandbox"} if kind != "pdf" else
                            {"Content-Disposition": f'{disp}; filename="{name}"', "X-Content-Type-Options": "nosniff", "Cache-Control": "no-store"})
