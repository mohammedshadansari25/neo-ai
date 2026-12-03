import json
import logging
import os
import re
import threading
import time
import traceback
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any

from celery.signals import task_failure
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse

APP_ROOT = Path(__file__).resolve().parents[1]  # .../backend/app regardless of cwd

_SENSITIVE_KEYS = {
    "password",
    "passwd",
    "token",
    "access_token",
    "refresh_token",
    "authorization",
    "cookie",
    "api_key",
    "apikey",
    "secret",
    "client_secret",
    "private_key",
}
_SECRET_PATTERN = re.compile(
    r"(Bearer\s+[A-Za-z0-9\-._~+/]+=*"
    r"|sk-[A-Za-z0-9_\-]{12,}"
    r"|tvly-[A-Za-z0-9_\-]{12,}"
    r"|AIza[0-9A-Za-z\-_]{20,}"
    r"|postgresql(?:\+\w+)?://[^\s\"']+)",
    re.IGNORECASE,
)
_INTERRUPT_CLASS_NAMES = {"GraphInterrupt", "NodeInterrupt"}

_THROTTLE_SECONDS = float(os.getenv("XRAY_THROTTLE_SECONDS", "10.0"))
_MAX_CALL_CHAIN_FRAMES = 20
_THROTTLE_LOCK = threading.Lock()
_SEEN_FINGERPRINTS: dict[tuple[str, str, str, int], tuple[float, int]] = {}


def reset_xray_throttle() -> None:
    """Clear in-memory throttle state (use in pytest fixtures)."""
    with _THROTTLE_LOCK:
        _SEEN_FINGERPRINTS.clear()


def _redact_text(value: Any, max_len: int = 300) -> str:
    text = _SECRET_PATTERN.sub("[REDACTED]", str(value))
    return text[:max_len] + ("..." if len(text) > max_len else "")


def _redact_value(value: Any, max_len: int = 200, _depth: int = 0) -> Any:
    """Recursively redacts sensitive keys and secret patterns across nested structures."""
    if _depth > 4:
        return "[TRUNCATED]"
    if isinstance(value, dict):
        return {
            str(k): (
                "[REDACTED]"
                if str(k).lower() in _SENSITIVE_KEYS
                else _redact_value(v, max_len, _depth + 1)
            )
            for k, v in value.items()
        }
    if isinstance(value, (list, tuple)):
        return [_redact_value(item, max_len, _depth + 1) for item in value[:20]]
    return _redact_text(value, max_len)


@lru_cache(maxsize=512)
def _resolve_repo_frame(filename: str) -> tuple[str, str] | None:
    """Cached path check so crash loops don't hammer filesystem stat() calls."""
    if not filename or filename.startswith("<"):
        return None
    try:
        abs_path = Path(filename).resolve()
        if abs_path.is_relative_to(APP_ROOT):
            rel_path = abs_path.relative_to(APP_ROOT)
            folder = str(rel_path.parent) if str(rel_path.parent) != "." else "app"
            return folder.replace("\\", "/"), rel_path.name
    except OSError:
        return None
    return None


def _get_xray_logger() -> logging.Logger:
    logger = logging.getLogger("neo.xray")
    if not logger.handlers:
        logger.setLevel(logging.ERROR)
        handler = logging.StreamHandler()  # Writes to stderr; Docker-safe
        handler.setFormatter(logging.Formatter("%(message)s"))
        logger.addHandler(handler)
        logger.propagate = False
    return logger


def _iter_exception_chain(exc: BaseException) -> list[BaseException]:
    chain: list[BaseException] = []
    seen: set[int] = set()
    curr: BaseException | None = exc
    while curr is not None and id(curr) not in seen:
        seen.add(id(curr))
        chain.append(curr)
        curr = curr.__cause__ or (curr.__context__ if not curr.__suppress_context__ else None)
    return chain


def extract_call_chain(exc: BaseException) -> dict[str, Any]:
    """Walks full __cause__/__context__ chain and extracts repo-only frames."""
    exc_chain = _iter_exception_chain(exc)
    root_exc = exc_chain[-1]
    project_chain: list[dict[str, Any]] = []

    for item in exc_chain:
        for frame in traceback.extract_tb(item.__traceback__):
            resolved = _resolve_repo_frame(frame.filename)
            if resolved is not None:
                folder, file_name = resolved
                project_chain.append(
                    {
                        "exc_type": type(item).__name__,
                        "folder": folder,
                        "file": file_name,
                        "function": frame.name,
                        "line": frame.lineno,
                        "code": (frame.line or "")[:200],
                    }
                )

    raw_tb = traceback.extract_tb(root_exc.__traceback__)
    crash_point = (
        project_chain[-1]
        if project_chain
        else (
            {
                "file": os.path.basename(raw_tb[-1].filename),
                "function": raw_tb[-1].name,
                "line": raw_tb[-1].lineno,
            }
            if raw_tb
            else {}
        )
    )

    folders_touched = list(dict.fromkeys(f["folder"] for f in project_chain))
    if len(project_chain) > _MAX_CALL_CHAIN_FRAMES:
        project_chain = project_chain[:5] + project_chain[-15:]

    return {
        "root_error_type": type(root_exc).__name__,
        "root_error_message": _redact_text(root_exc, 500),
        "crash_point": crash_point,
        "folders_touched": folders_touched,
        "call_chain": project_chain,
    }


def _check_throttle(fingerprint: tuple[str, str, str, int]) -> int | None:
    """Returns suppressed count if allowed to log, or None if throttled."""
    if _THROTTLE_SECONDS <= 0:
        return 0

    now = time.monotonic()
    with _THROTTLE_LOCK:
        if len(_SEEN_FINGERPRINTS) > 1000:
            expired = [
                k for k, (ts, _) in _SEEN_FINGERPRINTS.items() if now - ts >= _THROTTLE_SECONDS
            ]
            for k in expired:
                del _SEEN_FINGERPRINTS[k]
            while len(_SEEN_FINGERPRINTS) > 1000:
                _SEEN_FINGERPRINTS.pop(next(iter(_SEEN_FINGERPRINTS)))

        entry = _SEEN_FINGERPRINTS.get(fingerprint)
        if entry is not None:
            last_time, suppressed = entry
            if now - last_time < _THROTTLE_SECONDS:
                _SEEN_FINGERPRINTS[fingerprint] = (last_time, suppressed + 1)
                return None
            _SEEN_FINGERPRINTS[fingerprint] = (now, 0)
            return suppressed

        _SEEN_FINGERPRINTS[fingerprint] = (now, 0)
        return 0


def record_xray_error(source: str, exc: BaseException, **context: Any) -> None:
    """Fail-safe structured crash logger. Never raises."""
    try:
        trace_info = extract_call_chain(exc)
        cp = trace_info["crash_point"]
        fingerprint = (
            source,
            trace_info["root_error_type"],
            str(cp.get("file", "unknown")),
            int(cp.get("line", 0) or 0),
        )
        suppressed = _check_throttle(fingerprint)
        if suppressed is None:
            return

        record = {
            "event": "xray_error",
            "timestamp": datetime.now(UTC).isoformat(),
            "source": source,
            "error_type": type(exc).__name__,
            "error_message": _redact_text(exc, 500),
            "suppressed_since_last": suppressed,
            **trace_info,
            "context": _redact_value(context),
        }
        _get_xray_logger().error(json.dumps(record, default=str))
    except Exception:  # noqa: BLE001, S110
        # Observability must never crash the application
        pass


def register_error_xray(app: FastAPI) -> None:
    """Attach to FastAPI to log unhandled 500s while preserving Neo AI's error envelope."""

    @app.exception_handler(Exception)
    async def global_xray_handler(request: Request, exc: Exception) -> JSONResponse:
        if any(cls.__name__ in _INTERRUPT_CLASS_NAMES for cls in type(exc).__mro__):
            raise exc

        request_id = (
            getattr(request.state, "request_id", None)
            or request.headers.get("X-Request-ID")
            or "unknown"
        )
        user_id = getattr(request.state, "user_id", None)

        record_xray_error(
            "fastapi",
            exc,
            request_id=request_id,
            user_id=str(user_id) if user_id else None,
            method=request.method,
            endpoint=request.url.path,
            query_params=dict(request.query_params),
        )

        return JSONResponse(
            status_code=500,
            content={
                "error": {
                    "code": "internal_server_error",
                    "message": "Internal Server Error",
                    "request_id": request_id,
                    "details": [],
                }
            },
        )


@task_failure.connect
def celery_xray_handler(
    sender: Any = None,
    task_id: str | None = None,
    exception: BaseException | None = None,
    args: Any = None,
    kwargs: dict[str, Any] | None = None,
    **extra: Any,
) -> None:
    """Automatically captures Celery worker crashes."""
    if exception is None:
        return

    record_xray_error(
        "celery",
        exception,
        task_id=task_id,
        task_name=getattr(sender, "name", "unknown"),
        args=args,
        kwargs=kwargs or {},
    )
