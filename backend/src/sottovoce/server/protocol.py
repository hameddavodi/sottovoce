"""WebSocket wire protocol: serialization + validation (SPEC §5, §4 WP7).

Pure module — no I/O, no asyncio. ``encode_event`` turns the shared event
dataclasses (plus a couple of dict-shaped ad-hoc server events that have no
dataclass in ``events.py``) into compact JSON strings. ``decode_command``
parses a client-sent frame into one of the six frozen command dataclasses,
raising :class:`ProtocolError` on anything malformed — the server converts
that into an ``error`` event instead of crashing the connection.
"""

import json
import logging
from dataclasses import dataclass
from typing import Any, Literal

from sottovoce.events import AudioDevice, MemoryStatus, Subtitle

logger = logging.getLogger(__name__)

_SEPARATORS = (",", ":")


class ProtocolError(ValueError):
    """Raised by :func:`decode_command` on malformed or invalid client input."""


# ---------------------------------------------------------------------------
# client -> server commands
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class StartCmd:
    """``{"type":"start","source":{"kind":"mic"}}``, ``{"kind":"device","index":N}``,
    or ``{"kind":"system"}`` (ADR-17; ``index`` is always None for mic/system)."""

    kind: Literal["mic", "device", "system"]
    index: int | None


@dataclass(frozen=True)
class StopCmd:
    """``{"type":"stop"}``."""


@dataclass(frozen=True)
class ListDevicesCmd:
    """``{"type":"list_devices"}``."""


@dataclass(frozen=True)
class DownloadModelsCmd:
    """``{"type":"download_models"}``."""


@dataclass(frozen=True)
class ReloadGlossaryCmd:
    """``{"type":"reload_glossary"}``."""


@dataclass(frozen=True)
class PingCmd:
    """``{"type":"ping"}``."""


Command = StartCmd | StopCmd | ListDevicesCmd | DownloadModelsCmd | ReloadGlossaryCmd | PingCmd


def decode_command(raw: str | bytes) -> Command:
    """Parse a client frame into a :class:`Command`. Raises :class:`ProtocolError` on junk."""
    text = _decode_text(raw)
    data = _decode_json(text)
    if not isinstance(data, dict):
        raise ProtocolError(f"expected a JSON object, got {type(data).__name__}")

    type_ = data.get("type")
    if not isinstance(type_, str):
        raise ProtocolError("missing or non-string 'type' field")

    if type_ == "start":
        return _decode_start(data)
    if type_ == "stop":
        return StopCmd()
    if type_ == "list_devices":
        return ListDevicesCmd()
    if type_ == "download_models":
        return DownloadModelsCmd()
    if type_ == "reload_glossary":
        return ReloadGlossaryCmd()
    if type_ == "ping":
        return PingCmd()
    raise ProtocolError(f"unknown command type: {type_!r}")


def _decode_text(raw: str | bytes) -> str:
    if isinstance(raw, str):
        return raw
    try:
        return raw.decode("utf-8")
    except UnicodeDecodeError as exc:
        raise ProtocolError(f"invalid UTF-8: {exc}") from exc


def _decode_json(text: str) -> object:
    try:
        return json.loads(text)
    except json.JSONDecodeError as exc:
        raise ProtocolError(f"invalid JSON: {exc}") from exc


def _decode_start(data: dict[str, Any]) -> StartCmd:
    source = data.get("source")
    if not isinstance(source, dict):
        raise ProtocolError("'start' command missing object field 'source'")
    kind = source.get("kind")
    if kind == "mic":
        return StartCmd(kind="mic", index=None)
    if kind == "system":
        # ADR-17: system-audio capture takes no index; a stray one is ignored,
        # consistent with the module's lenient dict reads.
        return StartCmd(kind="system", index=None)
    if kind == "device":
        index = source.get("index")
        if type(index) is not int or index < 0:
            raise ProtocolError("'device' source requires a non-negative integer 'index'")
        return StartCmd(kind="device", index=index)
    raise ProtocolError(f"'source.kind' must be 'mic', 'device', or 'system', got {kind!r}")


# ---------------------------------------------------------------------------
# server -> client events
# ---------------------------------------------------------------------------


def encode_event(event: Subtitle | MemoryStatus | list[AudioDevice]) -> str:
    """Encode a shared event dataclass (or a device list) as compact JSON.

    Covers the three §5 server events that already have a dataclass shape
    (``subtitle``, ``memory``, ``devices``). The remaining server events
    (``hello``, ``status``, ``download_progress``, ``error``, ``pong``) have
    no dataclass in ``events.py`` — use their dedicated builder functions
    below instead.
    """
    payload: dict[str, Any]
    if isinstance(event, Subtitle):
        payload = {
            "type": "subtitle",
            "seq": event.seq,
            "tier": event.tier,
            "it": event.it,
            "en": event.en,
            "t_start": event.t_start,
            "t_end": event.t_end,
            "speaker_energy": event.speaker_energy,
        }
    elif isinstance(event, MemoryStatus):
        payload = {"type": "memory", "rss_mb": event.rss_mb, "level": event.level}
    elif isinstance(event, list):
        payload = {
            "type": "devices",
            "devices": [{"index": d.index, "name": d.name} for d in event],
        }
    else:
        raise TypeError(f"encode_event: unsupported event type {type(event).__name__!r}")
    return json.dumps(payload, separators=_SEPARATORS)


def hello_event(version: str, models_ready: bool, state: str, system_audio: bool) -> str:
    """``{"type":"hello","version":...,"models_ready":...,"state":...,"system_audio":...}``.

    ``system_audio`` (ADR-17, plan §3.2) is a required capability flag: macOS >= 14.4
    with the bundled ``sottovoce-audiotap`` helper resolvable.
    """
    payload = {
        "type": "hello",
        "version": version,
        "models_ready": models_ready,
        "state": state,
        "system_audio": system_audio,
    }
    return json.dumps(payload, separators=_SEPARATORS)


def status_event(state: str, detail: str | None = None) -> str:
    """``{"type":"status","state":...}``; ``detail`` key omitted when ``None``."""
    payload: dict[str, Any] = {"type": "status", "state": state}
    if detail is not None:
        payload["detail"] = detail
    return json.dumps(payload, separators=_SEPARATORS)


def download_progress_event(model: str, pct: float, bytes_done: int, bytes_total: int) -> str:
    """``{"type":"download_progress","model":...,"pct":...,"bytes_done":...,"bytes_total":...}``."""
    payload = {
        "type": "download_progress",
        "model": model,
        "pct": pct,
        "bytes_done": bytes_done,
        "bytes_total": bytes_total,
    }
    return json.dumps(payload, separators=_SEPARATORS)


def error_event(code: str, message: str) -> str:
    """``{"type":"error","code":...,"message":...}``."""
    payload = {"type": "error", "code": code, "message": message}
    return json.dumps(payload, separators=_SEPARATORS)


def pong_event() -> str:
    """``{"type":"pong"}``."""
    return json.dumps({"type": "pong"}, separators=_SEPARATORS)
