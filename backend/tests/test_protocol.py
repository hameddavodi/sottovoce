"""Tests for server/protocol.py (SPEC §5): event encoding + command decoding round-trip."""

import json

import pytest

from sottovoce.events import AudioDevice, MemoryStatus, Subtitle
from sottovoce.server.protocol import (
    DownloadModelsCmd,
    ListDevicesCmd,
    PingCmd,
    ProtocolError,
    ReloadGlossaryCmd,
    StartCmd,
    StopCmd,
    decode_command,
    download_progress_event,
    encode_event,
    error_event,
    hello_event,
    pong_event,
    status_event,
)

# ---------------------------------------------------------------------------
# server -> client: table-driven encode of every §5 server event
# ---------------------------------------------------------------------------

ENCODE_CASES: list[tuple[str, str, dict[str, object]]] = [
    (
        "hello",
        hello_event("1.0.0", True, "idle", True),
        {
            "type": "hello",
            "version": "1.0.0",
            "models_ready": True,
            "state": "idle",
            "system_audio": True,
        },
    ),
    (
        "hello_system_audio_false",
        hello_event("1.0.0", False, "idle", False),
        {
            "type": "hello",
            "version": "1.0.0",
            "models_ready": False,
            "state": "idle",
            "system_audio": False,
        },
    ),
    (
        "status_no_detail",
        status_event("idle"),
        {"type": "status", "state": "idle"},
    ),
    (
        "status_with_detail",
        status_event("error", "ffmpeg missing"),
        {"type": "status", "state": "error", "detail": "ffmpeg missing"},
    ),
    (
        "download_progress",
        download_progress_event("llm", 42.1, 1, 2),
        {
            "type": "download_progress",
            "model": "llm",
            "pct": 42.1,
            "bytes_done": 1,
            "bytes_total": 2,
        },
    ),
    (
        "devices",
        encode_event([AudioDevice(index=0, name="MacBook Pro Microphone")]),
        {"type": "devices", "devices": [{"index": 0, "name": "MacBook Pro Microphone"}]},
    ),
    (
        "devices_empty",
        encode_event([]),
        {"type": "devices", "devices": []},
    ),
    (
        "subtitle",
        encode_event(
            Subtitle(
                seq=7,
                tier="raw",
                it="ciao",
                en="hello",
                t_start=12.3,
                t_end=14.8,
                speaker_energy=0.42,
            )
        ),
        {
            "type": "subtitle",
            "seq": 7,
            "tier": "raw",
            "it": "ciao",
            "en": "hello",
            "t_start": 12.3,
            "t_end": 14.8,
            "speaker_energy": 0.42,
        },
    ),
    (
        "memory",
        encode_event(MemoryStatus(rss_mb=7900, level="ok")),
        {"type": "memory", "rss_mb": 7900, "level": "ok"},
    ),
    (
        "error",
        error_event("ffmpeg_missing", "ffmpeg not found"),
        {"type": "error", "code": "ffmpeg_missing", "message": "ffmpeg not found"},
    ),
    (
        "pong",
        pong_event(),
        {"type": "pong"},
    ),
]


@pytest.mark.parametrize("raw", [c[1] for c in ENCODE_CASES], ids=[c[0] for c in ENCODE_CASES])
def test_encode_is_compact_json(raw: str) -> None:
    assert "\n" not in raw
    assert ", " not in raw
    assert ": " not in raw


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(c[1], c[2]) for c in ENCODE_CASES],
    ids=[c[0] for c in ENCODE_CASES],
)
def test_encode_produces_exact_key_set_and_values(raw: str, expected: dict[str, object]) -> None:
    decoded = json.loads(raw)
    assert decoded == expected
    assert set(decoded.keys()) == set(expected.keys())


def test_status_event_omits_detail_key_when_none() -> None:
    decoded = json.loads(status_event("running"))
    assert "detail" not in decoded


def test_status_event_includes_detail_key_when_given() -> None:
    decoded = json.loads(status_event("error", "boom"))
    assert decoded["detail"] == "boom"


def test_encode_event_rejects_unsupported_type() -> None:
    with pytest.raises(TypeError):
        encode_event("not-an-event")  # type: ignore[arg-type]


# ---------------------------------------------------------------------------
# client -> server: table-driven decode of every §5 client command
# ---------------------------------------------------------------------------

DECODE_CASES: list[tuple[str, str, object]] = [
    (
        "start_mic",
        '{"type":"start","source":{"kind":"mic"}}',
        StartCmd(kind="mic", index=None),
    ),
    (
        "start_device",
        '{"type":"start","source":{"kind":"device","index":2}}',
        StartCmd(kind="device", index=2),
    ),
    (
        "start_device_index_zero",
        '{"type":"start","source":{"kind":"device","index":0}}',
        StartCmd(kind="device", index=0),
    ),
    (
        "start_system",
        '{"type":"start","source":{"kind":"system"}}',
        StartCmd(kind="system", index=None),
    ),
    (
        "start_system_ignores_stray_index",
        '{"type":"start","source":{"kind":"system","index":2}}',
        StartCmd(kind="system", index=None),
    ),
    ("stop", '{"type":"stop"}', StopCmd()),
    ("list_devices", '{"type":"list_devices"}', ListDevicesCmd()),
    ("download_models", '{"type":"download_models"}', DownloadModelsCmd()),
    ("reload_glossary", '{"type":"reload_glossary"}', ReloadGlossaryCmd()),
    ("ping", '{"type":"ping"}', PingCmd()),
]


@pytest.mark.parametrize(
    ("raw", "expected"),
    [(c[1], c[2]) for c in DECODE_CASES],
    ids=[c[0] for c in DECODE_CASES],
)
def test_decode_command_every_spec_example(raw: str, expected: object) -> None:
    assert decode_command(raw) == expected


def test_decode_command_accepts_bytes() -> None:
    assert decode_command(b'{"type":"ping"}') == PingCmd()


# --- invalid shapes ----------------------------------------------------------

INVALID_CASES: list[tuple[str, str | bytes]] = [
    ("junk_bytes", b"\xff\xfe\x00not json"),
    ("not_json", "this is not json"),
    ("truncated_json", '{"type":"start"'),
    ("json_array_not_object", "[1,2,3]"),
    ("missing_type", '{"foo":"bar"}'),
    ("non_string_type", '{"type":42}'),
    ("unknown_type", '{"type":"reboot"}'),
    ("start_missing_source", '{"type":"start"}'),
    ("start_source_not_object", '{"type":"start","source":"mic"}'),
    ("start_wrong_kind", '{"type":"start","source":{"kind":"speaker"}}'),
    ("start_missing_kind", '{"type":"start","source":{}}'),
    ("start_device_negative_index", '{"type":"start","source":{"kind":"device","index":-1}}'),
    ("start_device_non_int_index", '{"type":"start","source":{"kind":"device","index":"2"}}'),
    ("start_device_missing_index", '{"type":"start","source":{"kind":"device"}}'),
    ("start_device_float_index", '{"type":"start","source":{"kind":"device","index":2.5}}'),
    ("start_device_bool_index", '{"type":"start","source":{"kind":"device","index":true}}'),
    ("start_mic_bad_source_type", '{"type":"start","source":null}'),
]


@pytest.mark.parametrize(
    "raw", [c[1] for c in INVALID_CASES], ids=[c[0] for c in INVALID_CASES]
)
def test_decode_command_rejects_invalid_shapes(raw: str | bytes) -> None:
    with pytest.raises(ProtocolError):
        decode_command(raw)


def test_protocol_error_is_a_value_error() -> None:
    assert issubclass(ProtocolError, ValueError)
