"""Run from the repository root: python common/tests/test_examples.py"""
import sys
from pathlib import Path

_R = next(q for q in Path(__file__).resolve().parents if (q / "common" / "fada_common").is_dir()); sys.path[:0] = [str(_R / d) for d in ("common", "client", "server", "common/tools", "server/tools", "client/tools")]; __import__("os").environ.setdefault("FADA_CONFIG", str(_R / "client" / "config.yaml"))
from fada_common import examples as ex
from fada_common import errors
from fada_common.main import create_app
from fada_common.schemas import DatasetAddOut, ErrorBody, HazardConfirmIn, HazardConfirmOut, Health, ReportIn, ReportOut
from fada_common.settings import load_settings


class _NoModels:
    pass


def main():
    for model, data in [(Health, ex.HEALTH), (HazardConfirmIn, ex.HAZARD_CONFIRM_IN), (HazardConfirmOut, ex.HAZARD_CONFIRM_OUT),
                        (ReportIn, ex.REPORT_IN), (ReportOut, ex.REPORT_OUT), (DatasetAddOut, ex.DATASET_ADD_OUT), (ErrorBody, ex.ERROR_BODY)]:
        model.model_validate(data)   # raises if a field is missing or has the wrong type
    for status, (name, msg) in ex.ERRORS.items():
        ErrorBody.model_validate({"error": name, "message": msg})
        assert name in errors.CODES and errors.CODES[name] in (status, 401) or status == 403, (status, name)   # 403 is UNAUTHORIZED with another status
    schema = create_app(load_settings(), detector=_NoModels()).openapi()
    comps = schema["components"]["schemas"]
    n_ok = n_err = 0
    for path, ops in schema["paths"].items():
        for method, op in ops.items():
            assert op.get("x-codeSamples"), f"{method} {path}: no curl"
            for code, r in op["responses"].items():
                if code == "200":
                    ref = r.get("content", {}).get("application/json", {}).get("schema", {}).get("$ref")
                    if ref:   # JPEG route has no JSON schema
                        assert "example" in comps[ref.split("/")[-1]], f"{method} {path}: no answer example"
                        n_ok += 1
                else:
                    assert r["content"]["application/json"]["example"]["error"], f"{method} {path} {code}: no error example"
                    n_err += 1
    # co-work review of 2026-11-17: examples must fit their route
    msg = lambda path, method, code: schema["paths"][path][method]["responses"][code]["content"]["application/json"]["example"]["message"]
    assert "model must be" in msg("/v1/detect", "post", "400")
    for path in ("/v1/hazard/confirm", "/v1/report", "/v1/dataset/add"):
        assert "model must be" not in msg(path, "post", "400"), path
    assert "record could not be written" in msg("/v1/detect", "post", "500")
    for path, method in (("/v1/health", "get"), ("/v1/camera/frame", "get"), ("/v1/hazard/confirm", "post"), ("/v1/report", "post"), ("/v1/dataset/add", "post")):
        assert "record could not be written" not in msg(path, method, "500"), path
    ok = schema["paths"]["/v1/camera/frame"]["get"]["responses"]["200"]
    assert list(ok["content"]) == ["image/jpeg"] and "X-Hands-Present" in ok["headers"], ok
    modes = {m for m in schema["components"]["schemas"]["Health"]["example"]["modes"] if m.startswith("camera")}
    assert modes == {"camera_2d", "camera_3d"}
    print(f"ok: {len(schema['paths'])} routes, {n_ok} answer examples, {n_err} error examples, all with curl")


if __name__ == "__main__":
    main()
