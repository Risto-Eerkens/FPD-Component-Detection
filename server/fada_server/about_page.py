import platform
import shutil
import time
from datetime import datetime
from importlib import metadata
from pathlib import Path

from fastapi import Request
from fastapi.responses import RedirectResponse

APP_DIR = Path(__file__).resolve().parent
STARTED = time.time()
PACKAGES = [("ultralytics", "Ultralytics YOLO"), ("torch", "PyTorch"), ("opencv-python", "OpenCV"), ("numpy", "NumPy"), ("pillow", "Pillow"), ("fastapi", "FastAPI"), ("starlette", "Starlette"),
            ("uvicorn", "Uvicorn"), ("jinja2", "Jinja2"), ("pyyaml", "PyYAML"), ("python-multipart", "python-multipart"), ("psutil", "psutil"), ("httpx", "HTTPX")]


def licence_of(pkg): # Escreve todas as licenças presentes na pagina/projeto
    try:
        m = metadata.metadata(pkg)
        ver = metadata.version(pkg).split("+")[0]
    except metadata.PackageNotFoundError:
        return None, "not installed"
    lic = (m.get("License-Expression") or "").strip()
    if not lic:
        cls = [c.split("::")[-1].strip() for c in (m.get_all("Classifier") or []) if c.startswith("License ::") and "OSI Approved" in c]
        cls = [c for c in cls if c != "OSI Approved"]
        lic = cls[0] if cls else (m.get("License") or "").strip()
    lic = lic.split("\n")[0].strip()
    if " AND " in lic and len(lic) > 40:   # an expression with many licences (PyTorch): the first ones, then "and others"
        names = list(dict.fromkeys(x.split(" WITH ")[0].strip() for x in lic.split(" AND ")))
        lic = ", ".join(names[:3]) + (" and others" if len(names) > 3 else "")
    if not lic or len(lic) > 60 or lic.lower().startswith("copyright"):
        lic = "see the package"
    return ver, lic


def code_updated():
    files = [f for f in APP_DIR.glob("*.py")] + list((APP_DIR / "web").rglob("*.html")) + list((APP_DIR / "web").rglob("*.css"))
    return datetime.fromtimestamp(max((f.stat().st_mtime for f in files), default=0)).strftime("%Y-%m-%d %H:%M")


def system_info(settings):
    out = {"os": platform.platform(), "python": platform.python_version(), "started": datetime.fromtimestamp(STARTED).strftime("%Y-%m-%d %H:%M"), "cpu": platform.processor() or platform.machine()}
    try:
        import psutil
        out["cores"], out["ram"] = psutil.cpu_count(logical=True), f"{psutil.virtual_memory().total / 2 ** 30:.1f} GB"
    except Exception:   # noqa: BLE001
        out["cores"], out["ram"] = None, "-"
    try:
        u = shutil.disk_usage(settings.data_dir)
        out["disk"] = f"{u.free / 2 ** 30:.0f} GB free of {u.total / 2 ** 30:.0f} GB"
    except OSError:
        out["disk"] = "-"
    try:
        from fada_server.training_page import gpu_list
        out["gpus"] = [f"{g['name']}" + (f" ({g['gb']} GB)" if g.get("gb") else "") for g in gpu_list() if g.get("name") and g["name"] != "GPU check"] or ["none found"]
    except Exception:   # noqa: BLE001
        out["gpus"] = ["could not be read"]
    return out


def versions(settings):
    from fada_common.modelsync import ModelStore
    store = ModelStore(settings.data_dir / "model_store").versions()
    return {"api": "v1", "classes": f"{settings.classes_version} ({len(settings.classes)} classes)", "updated": code_updated(), "store": len(store),
            "models": [f"{m.name} {m.version}" for m in settings.models.values()]}


def install_about_pages(app, settings, session_of, ppage):
    @app.get("/admin/about", include_in_schema=False)
    def about_page(request: Request):
        s = session_of(request)
        if s is None:
            return RedirectResponse("/admin/login", status_code=303)
        libs = []
        for pkg, label in PACKAGES:
            ver, lic = licence_of(pkg)
            if ver:
                libs.append({"name": label, "version": ver, "licence": lic})
        from fada_server.help_page import help_dir, list_docs, list_links
        return ppage("about.html", s, active="About", ver=versions(settings), sysinfo=system_info(settings), libs=libs, docs=list_docs(help_dir(settings)), links=list_links(help_dir(settings)))
