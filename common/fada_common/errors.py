"""Fixed error codes (API_design_decisions_A1, D17). Every error body is {"error": NAME, "message": text}; any error means NOT SAFE for the client."""
from fastapi import Request
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

CODES = {  # name -> HTTP status
    "INVALID_INPUT": 400, "UNAUTHORIZED": 401, "MODEL_UNAVAILABLE": 409, "LIMITS_NOT_DETECTED": 422,
    "CAMERA_UNAVAILABLE": 503, "TIMEOUT": 504, "INTERNAL_ERROR": 500,   # INTERNAL_ERROR is new (not in D17 yet)
}


class ApiError(Exception):
    def __init__(self, name, message, status=None):
        self.name, self.message, self.status = name, message, status


def _resp(name, message, status=None):
    return JSONResponse({"error": name, "message": message}, status_code=status or CODES[name])


def install(app):
    @app.exception_handler(ApiError)
    async def _api(_: Request, e: ApiError):
        return _resp(e.name, e.message, e.status)

    @app.exception_handler(RequestValidationError)
    async def _val(_: Request, e: RequestValidationError):   # FastAPI would answer 422, which is LIMITS_NOT_DETECTED here
        return _resp("INVALID_INPUT", "invalid or missing parameters: " + "; ".join(f"{'.'.join(map(str, x['loc']))}: {x['msg']}" for x in e.errors()))

    @app.exception_handler(StarletteHTTPException)
    async def _http(_: Request, e: StarletteHTTPException):
        name = {404: "INVALID_INPUT", 405: "INVALID_INPUT"}.get(e.status_code, "INTERNAL_ERROR")
        return _resp(name, str(e.detail), 400 if name == "INVALID_INPUT" else e.status_code)

    @app.exception_handler(Exception)
    async def _any(_: Request, e: Exception):
        return _resp("INTERNAL_ERROR", f"{type(e).__name__}: {e}")
