import asyncio
import json
import logging
import threading
import time
import uuid

from redis.asyncio import Redis
from redis.exceptions import RedisError
from starlette.datastructures import Headers
from starlette.responses import JSONResponse
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from app.config import Settings, get_settings

_FIXED_WINDOW_SCRIPT = """
local count = redis.call("INCR", KEYS[1])
if count == 1 then
    redis.call("EXPIRE", KEYS[1], ARGV[1])
end
return {count, redis.call("TTL", KEYS[1])}
"""

_logger = logging.getLogger("app.request")


class LoopLocalRedis:
    def __init__(self, redis_url: str) -> None:
        self.redis_url = redis_url
        self._clients: dict[asyncio.AbstractEventLoop, Redis] = {}
        self._lock = threading.Lock()

    def get_client(self) -> Redis:
        loop = asyncio.get_running_loop()
        with self._lock:
            for old_loop in tuple(self._clients):
                if old_loop.is_closed():
                    self._clients.pop(old_loop, None)

            client = self._clients.get(loop)
            if client is None:
                client = Redis.from_url(
                    self.redis_url,
                    decode_responses=True,
                    socket_connect_timeout=2,
                    socket_timeout=2,
                )
                self._clients[loop] = client
            return client

    async def aclose_current_loop(self) -> None:
        loop = asyncio.get_running_loop()
        with self._lock:
            client = self._clients.pop(loop, None)
        if client is not None:
            await client.aclose()


class RequestIDMiddleware:
    def __init__(self, app: ASGIApp) -> None:
        self.app = app
        self.settings = get_settings()
        _logger.setLevel(self.settings.LOG_LEVEL)

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if scope["type"] != "http":
            await self.app(scope, receive, send)
            return

        request_id = Headers(scope=scope).get("X-Request-ID") or str(uuid.uuid4())
        scope.setdefault("state", {})["request_id"] = request_id
        started_at = time.perf_counter()
        status_code = 500
        logged = False

        async def send_with_request_id(message: Message) -> None:
            nonlocal status_code, logged
            outgoing = message
            if message["type"] == "http.response.start":
                status_code = message["status"]
                response_headers = [
                    (name, value)
                    for name, value in message.get("headers", [])
                    if name.lower() != b"x-request-id"
                ]
                response_headers.append(
                    (b"x-request-id", request_id.encode("latin-1"))
                )
                outgoing = {**message, "headers": response_headers}

            await send(outgoing)

            if (
                message["type"] == "http.response.body"
                and not message.get("more_body", False)
                and not logged
            ):
                logged = True
                _logger.info(
                    json.dumps(
                        {
                            "event": "http_request_completed",
                            "method": scope["method"],
                            "path": scope["path"],
                            "status_code": status_code,
                            "duration_ms": round(
                                (time.perf_counter() - started_at) * 1000, 3
                            ),
                            "request_id": request_id,
                        },
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                )

        try:
            await self.app(scope, receive, send_with_request_id)
        except Exception as exc:
            if not logged:
                _logger.error(
                    json.dumps(
                        {
                            "event": "http_request_failed",
                            "method": scope["method"],
                            "path": scope["path"],
                            "status_code": 500,
                            "duration_ms": round(
                                (time.perf_counter() - started_at) * 1000, 3
                            ),
                            "request_id": request_id,
                            "error_type": type(exc).__name__,
                        },
                        separators=(",", ":"),
                        sort_keys=True,
                    )
                )
            raise


class RedisRateLimitMiddleware:
    def __init__(
        self,
        app: ASGIApp,
        redis_client: LoopLocalRedis,
        settings: Settings,
    ) -> None:
        self.app = app
        self.redis_client = redis_client
        self.settings = settings

    async def __call__(self, scope: Scope, receive: Receive, send: Send) -> None:
        if (
            scope["type"] != "http"
            or not scope["path"].startswith("/api/")
            or not self.settings.RATE_LIMIT_ENABLED
        ):
            await self.app(scope, receive, send)
            return

        client = scope.get("client")
        client_id = client[0] if client else "unknown"
        key = f"neo:rate-limit:v1:{client_id}"
        try:
            redis_client = self.redis_client.get_client()
            result = await redis_client.eval(
                _FIXED_WINDOW_SCRIPT,
                1,
                key,
                self.settings.RATE_LIMIT_WINDOW_SECONDS,
            )
        except (RedisError, RuntimeError, OSError) as exc:
            _logger.warning(
                json.dumps(
                    {
                        "event": "rate_limit_backend_unavailable",
                        "path": scope["path"],
                        "error_type": type(exc).__name__,
                    },
                    separators=(",", ":"),
                    sort_keys=True,
                )
            )
            await self.app(scope, receive, send)
            return

        request_count = int(result[0])
        ttl = max(int(result[1]), 1)
        if request_count > self.settings.RATE_LIMIT_REQUESTS:
            request_id = scope.get("state", {}).get("request_id")
            response = JSONResponse(
                status_code=429,
                content={
                    "error": {
                        "code": "rate_limit_exceeded",
                        "message": "Rate limit exceeded",
                        "request_id": request_id,
                        "details": [],
                    }
                },
                headers={"Retry-After": str(ttl)},
            )
            await response(scope, receive, send)
            return

        await self.app(scope, receive, send)
