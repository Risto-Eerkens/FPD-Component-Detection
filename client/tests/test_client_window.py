"""The bridge of the operator window (token, settings and exported coordinates files) and its rules."""
import os
import json
import sys
import tempfile
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "tools"))
_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "server" / "config.yaml"))
from fada_client.window import TokenApi


def main():
    d = Path(tempfile.mkdtemp())
    a = TokenApi(d / "cfg" / "station.json")
    assert a.get_settings() is None and a.get_token() == ""
    a.set_token("abc12345"); a.set_settings({"fps": 25, "model": "x", "conf": 0.3, "bad": {"x": 1}})
    assert a.get_token() == "abc12345" and a.get_settings() == {"fps": 25, "model": "x", "conf": 0.3}           # one file; a nested value is dropped
    a.set_token("zzz99999"); assert a.get_settings()["fps"] == 25                                               # a new token keeps the settings
    a.forget_token(); assert a.get_token() == "" and a.get_settings()["model"] == "x"                           # forgetting the token keeps the settings
    assert (os.name != "posix" or oct((d / "cfg" / "station.json").stat().st_mode & 0o777) == "0o600") and a.set_settings("nope") is False
    # exported coordinates: a file in the folder asked for, a safe name, written whole
    out = a.export_json(str(d / "exports"), "coordinates_abc123.json", '{"a": 1}\n')
    assert Path(out) == d / "exports" / "coordinates_abc123.json" and json.loads(Path(out).read_text()) == {"a": 1} and not list((d / "exports").glob("*.tmp"))
    for bad in ("../x.json", "a/b.json", "x.txt", "", "..json", "x" * 200 + ".json", "a b.json"):
        try:
            a.export_json(str(d / "exports"), bad, "{}"); assert False, bad
        except ValueError:
            pass
    assert sorted(p.name for p in (d / "exports").iterdir()) == ["coordinates_abc123.json"]
    f = d / "new" / "deeper"; assert a.check_folder(str(f)) == str(f) and f.is_dir() and not list(f.iterdir())
    ro = d / "ro"; ro.mkdir(); ro.chmod(0o500)
    try:
        if os.name == "posix":   # chmod does not make a folder read-only on Windows
            try:
                a.check_folder(str(ro / "sub")); assert False
            except OSError:
                pass
    finally:
        ro.chmod(0o700)
    print("ok: client window bridge")


if __name__ == "__main__":
    main()
