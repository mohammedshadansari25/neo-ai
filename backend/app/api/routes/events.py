import asyncio
import json
import logging
from typing import Literal

from fastapi import APIRouter, Depends, Header, Query
from fastapi.responses import StreamingResponse
from pydantic import BaseModel
from redis.asyncio import Redis
from redis.exceptions import RedisError

from app.config import get_settings
from app.core.security import get_current_user
from app.db.models import User

router = APIRouter(prefix="/api/events", tags=["events"])
_logger = logging.getLogger(__name__)


class SSEErrorDetail(BaseModel):
    code: Literal["invalid_event_payload", "event_stream_unavailable"]
    message: str


class SSEErrorEvent(BaseModel):
    event: Literal["error"] = "error"
    error: SSEErrorDetail


def _format_error_event(
    code: Literal["invalid_event_payload", "event_stream_unavailable"],
    message: str,
) -> str:
    payload = SSEErrorEvent(
        error=SSEErrorDetail(code=code, message=message),
    )
    return f"event: error\ndata: {payload.model_dump_json()}\n\n"


def _format_sse_message(msg_id: object, fields: object) -> tuple[str | None, str]:
    if not isinstance(msg_id, str) or "\r" in msg_id or "\n" in msg_id:
        return None, _format_error_event(
            "invalid_event_payload",
            "Event identifier is invalid",
        )
    if not isinstance(fields, dict):
        return msg_id, _format_error_event(
            "invalid_event_payload",
            "Event payload is invalid",
        )
    payload_str = fields.get("payload")
    if not isinstance(payload_str, str):
        return msg_id, _format_error_event(
            "invalid_event_payload",
            "Event payload is invalid",
        )
    try:
        payload = json.loads(payload_str)
    except (json.JSONDecodeError, TypeError):
        return msg_id, _format_error_event(
            "invalid_event_payload",
            "Event payload is invalid",
        )
    if not isinstance(payload, dict):
        return msg_id, _format_error_event(
            "invalid_event_payload",
            "Event payload is invalid",
        )
    event_type = payload.get("event", "message")
    if (
        not isinstance(event_type, str)
        or not event_type.strip()
        or "\r" in event_type
        or "\n" in event_type
    ):
        return msg_id, _format_error_event(
            "invalid_event_payload",
            "Event type is invalid",
        )
    data = json.dumps(payload)
    return msg_id, f"id: {msg_id}\nevent: {event_type}\ndata: {data}\n\n"


@router.get("/stream")
async def events_stream(
    current_user: User = Depends(get_current_user),
    last_event_id: str | None = Query(default=None),
    last_event_id_header: str | None = Header(default=None, alias="Last-Event-ID"),
) -> StreamingResponse:
    """
    Authenticated SSE stream scoped strictly to `current_user.id`.
    Supports Last-Event-ID replay via Redis Streams XRANGE.
    Frontend MUST connect using fetch() + ReadableStream, NOT native EventSource.
    """
    settings = get_settings()
    user_id = str(current_user.id)
    stream_key = f"neo:events:{user_id}"
    replay_from = last_event_id_header or last_event_id

    async def event_generator():
        redis_client: Redis | None = None
        try:
            redis_client = Redis.from_url(
                settings.REDIS_URL,
                decode_responses=True,
            )
            yield ": ping\n\n"
            last_id = "$"

            if (
                isinstance(replay_from, str)
                and replay_from.strip()
                and "\r" not in replay_from
                and "\n" not in replay_from
            ):
                replay_min = f"({replay_from.strip()}"
                replayed = await redis_client.xrange(
                    stream_key, min=replay_min, max="+", count=100
                )
                if isinstance(replayed, (list, tuple)):
                    for message in replayed:
                        if not isinstance(message, (list, tuple)) or len(message) != 2:
                            yield _format_error_event(
                                "invalid_event_payload",
                                "Event payload is invalid",
                            )
                            continue
                        msg_id, fields = message
                        next_id, formatted = _format_sse_message(msg_id, fields)
                        if next_id is not None:
                            last_id = next_id
                        yield formatted
                    if last_id == "$":
                        last_id = replay_from.strip()

            while True:
                raw = await redis_client.xread({stream_key: last_id}, count=50, block=5000)
                if not raw:
                    yield ": heartbeat\n\n"
                    await asyncio.sleep(0)
                    continue
                if not isinstance(raw, (list, tuple)):
                    yield _format_error_event(
                        "invalid_event_payload",
                        "Event payload is invalid",
                    )
                    return

                for entry in raw:
                    if not isinstance(entry, (list, tuple)) or len(entry) != 2:
                        yield _format_error_event(
                            "invalid_event_payload",
                            "Event payload is invalid",
                        )
                        return
                    returned_key, messages = entry
                    if returned_key != stream_key:
                        _logger.warning(
                            "Ignoring event stream result for an unexpected key"
                        )
                        yield _format_error_event(
                            "invalid_event_payload",
                            "Event payload is invalid",
                        )
                        return
                    if not isinstance(messages, (list, tuple)):
                        yield _format_error_event(
                            "invalid_event_payload",
                            "Event payload is invalid",
                        )
                        continue
                    for message in messages:
                        if not isinstance(message, (list, tuple)) or len(message) != 2:
                            yield _format_error_event(
                                "invalid_event_payload",
                                "Event payload is invalid",
                            )
                            continue
                        msg_id, fields = message
                        next_id, formatted = _format_sse_message(msg_id, fields)
                        if next_id is not None:
                            last_id = next_id
                        yield formatted
        except asyncio.CancelledError:
            pass
        except (RedisError, RuntimeError, OSError) as exc:
            _logger.warning(
                "Authenticated event stream failed (%s)",
                type(exc).__name__,
            )
            yield _format_error_event(
                "event_stream_unavailable",
                "Event stream is temporarily unavailable",
            )
        finally:
            if redis_client is not None:
                try:
                    await redis_client.aclose()
                except (RedisError, RuntimeError, OSError) as exc:
                    _logger.warning(
                        "Authenticated event stream cleanup failed (%s)",
                        type(exc).__name__,
                    )

    return StreamingResponse(
        event_generator(),
        media_type="text/event-stream",
        headers={
            "Cache-Control": "no-cache",
            "X-Accel-Buffering": "no",
            "Connection": "keep-alive",
        },
    )
