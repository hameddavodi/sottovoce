"""Tests for server/ws.py (SPEC §4, §5, ADR-2 WP7): real in-process WS server.

Uses a real ``SubtitleServer`` bound to an ephemeral port (port=0) and the
real ``websockets.asyncio.client.connect`` — an in-process WS client per
SPEC §7 ("fakes over mocks where practical ... in-process WS client").
"""

import asyncio
import json
import logging
from collections.abc import AsyncIterator

import pytest
from websockets.asyncio.client import ClientConnection, connect
from websockets.exceptions import ConnectionClosed, InvalidStatus

from sottovoce.server.protocol import (
    Command,
    DownloadModelsCmd,
    ListDevicesCmd,
    StartCmd,
    StopCmd,
)
from sottovoce.server.ws import SubtitleServer

TOKEN = "test-token-abc123"
TIMEOUT = 2.0


class _CommandSpy:
    """Records commands passed to ``on_command``, in call order."""

    def __init__(self) -> None:
        self.received: list[Command] = []

    async def __call__(self, cmd: Command) -> None:
        self.received.append(cmd)


@pytest.fixture
def spy() -> _CommandSpy:
    return _CommandSpy()


@pytest.fixture
async def server(spy: _CommandSpy) -> AsyncIterator[tuple[SubtitleServer, int]]:
    srv = SubtitleServer(TOKEN, spy, port=0)
    port = await srv.start()
    try:
        yield srv, port
    finally:
        await srv.stop()


def _uri(port: int, token: str | None = TOKEN) -> str:
    if token is None:
        return f"ws://127.0.0.1:{port}/"
    return f"ws://127.0.0.1:{port}/?token={token}"


async def _recv_json(ws: ClientConnection) -> dict[str, object]:
    raw = await asyncio.wait_for(ws.recv(), TIMEOUT)
    result = json.loads(raw)
    assert isinstance(result, dict)
    return result


# --- (1) valid token connects and receives hello snapshot --------------------


async def test_valid_token_connects_and_receives_hello(
    server: tuple[SubtitleServer, int],
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws:
        event = await _recv_json(ws)
        assert event == {
            "type": "hello",
            "version": "1.0.0",
            "models_ready": False,
            "state": "idle",
            "system_audio": False,
        }


async def test_hello_snapshot_reflects_latest_set_snapshot(
    server: tuple[SubtitleServer, int],
) -> None:
    srv, port = server
    srv.set_snapshot("running", True, True)
    async with connect(_uri(port)) as ws:
        event = await _recv_json(ws)
        assert event["state"] == "running"
        assert event["models_ready"] is True
        assert event["system_audio"] is True


# --- (2) wrong / absent token -> HTTP 401 -------------------------------------


async def test_wrong_token_rejected_with_401(server: tuple[SubtitleServer, int]) -> None:
    _srv, port = server
    with pytest.raises(InvalidStatus) as exc_info:
        async with connect(_uri(port, token="wrong-token")):
            pass
    assert exc_info.value.response.status_code == 401


async def test_missing_token_rejected_with_401(server: tuple[SubtitleServer, int]) -> None:
    _srv, port = server
    with pytest.raises(InvalidStatus) as exc_info:
        async with connect(_uri(port, token=None)):
            pass
    assert exc_info.value.response.status_code == 401


async def test_non_ascii_token_rejected_with_401_and_warning(
    server: tuple[SubtitleServer, int], caplog: pytest.LogCaptureFixture
) -> None:
    _srv, port = server
    # %C3%A9 percent-decodes to "é"; hmac.compare_digest(str, str) raises
    # TypeError on a non-ASCII str, so without the bytes-compare fix this would
    # abort the handshake instead of cleanly 401-ing and logging the audit line.
    uri = f"ws://127.0.0.1:{port}/?token=%C3%A9"
    with caplog.at_level(logging.WARNING), pytest.raises(InvalidStatus) as exc_info:
        async with connect(uri):
            pass
    assert exc_info.value.response.status_code == 401
    assert any("rejected WS handshake" in r.getMessage() for r in caplog.records)


# --- (3) command dispatch, in order ------------------------------------------


async def test_commands_dispatched_to_on_command_in_order(
    server: tuple[SubtitleServer, int], spy: _CommandSpy
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws:
        await _recv_json(ws)  # hello
        await ws.send('{"type":"start","source":{"kind":"mic"}}')
        await ws.send('{"type":"list_devices"}')
        await ws.send('{"type":"stop"}')
        # Messages on one connection are handled sequentially by the server;
        # a trailing ping/pong round trip guarantees the three above already
        # ran on_command before we assert, with no arbitrary sleep needed.
        await ws.send('{"type":"ping"}')
        pong = await _recv_json(ws)
        assert pong == {"type": "pong"}

    assert spy.received == [
        StartCmd(kind="mic", index=None),
        ListDevicesCmd(),
        StopCmd(),
    ]


async def test_start_device_command_carries_index(
    server: tuple[SubtitleServer, int], spy: _CommandSpy
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws:
        await _recv_json(ws)  # hello
        await ws.send('{"type":"start","source":{"kind":"device","index":3}}')
        await ws.send('{"type":"ping"}')
        await _recv_json(ws)  # pong

    assert spy.received == [StartCmd(kind="device", index=3)]


async def test_download_models_command_dispatched(
    server: tuple[SubtitleServer, int], spy: _CommandSpy
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws:
        await _recv_json(ws)  # hello
        await ws.send('{"type":"download_models"}')
        await ws.send('{"type":"ping"}')
        await _recv_json(ws)  # pong

    assert spy.received == [DownloadModelsCmd()]


async def test_on_command_exception_sends_internal_error_and_keeps_connection() -> None:
    async def _raising_on_command(cmd: Command) -> None:
        raise RuntimeError("boom")

    srv = SubtitleServer(TOKEN, _raising_on_command, port=0)
    port = await srv.start()
    try:
        async with connect(_uri(port)) as ws:
            await _recv_json(ws)  # hello
            await ws.send('{"type":"start","source":{"kind":"mic"}}')

            event = await _recv_json(ws)
            assert event == {"type": "error", "code": "internal", "message": "command failed"}

            # Connection stays usable for a subsequent command.
            await ws.send('{"type":"ping"}')
            pong = await _recv_json(ws)
            assert pong == {"type": "pong"}
    finally:
        await srv.stop()


# --- (4) ping handled internally, never forwarded -----------------------------


async def test_ping_replies_pong_without_calling_on_command(
    server: tuple[SubtitleServer, int], spy: _CommandSpy
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws:
        await _recv_json(ws)  # hello
        await ws.send('{"type":"ping"}')
        event = await _recv_json(ws)
        assert event == {"type": "pong"}
    assert spy.received == []


# --- (5) malformed JSON -> error to sender only -------------------------------


async def test_malformed_json_sends_error_to_sender_only(
    server: tuple[SubtitleServer, int], spy: _CommandSpy
) -> None:
    _srv, port = server
    async with connect(_uri(port)) as ws_a, connect(_uri(port)) as ws_b:
        await _recv_json(ws_a)  # hello
        await _recv_json(ws_b)  # hello

        await ws_a.send("not valid json")
        event = await _recv_json(ws_a)
        assert event["type"] == "error"
        assert event["code"] == "bad_command"

        # ws_b received nothing and remains fully responsive.
        await ws_b.send('{"type":"ping"}')
        pong = await _recv_json(ws_b)
        assert pong == {"type": "pong"}

    assert spy.received == []


# --- (6) broadcast reaches all connected clients ------------------------------


async def test_broadcast_reaches_two_connected_clients(
    server: tuple[SubtitleServer, int],
) -> None:
    srv, port = server
    async with connect(_uri(port)) as ws_a, connect(_uri(port)) as ws_b:
        await _recv_json(ws_a)  # hello
        await _recv_json(ws_b)  # hello

        payload = '{"type":"memory","rss_mb":7900,"level":"ok"}'
        await srv.broadcast_json(payload)

        received_a = await asyncio.wait_for(ws_a.recv(), TIMEOUT)
        received_b = await asyncio.wait_for(ws_b.recv(), TIMEOUT)
        assert received_a == payload
        assert received_b == payload


# --- (7) clean shutdown --------------------------------------------------------


async def test_stop_terminates_cleanly_and_further_connects_fail(
    spy: _CommandSpy,
) -> None:
    srv = SubtitleServer(TOKEN, spy, port=0)
    port = await srv.start()

    async with connect(_uri(port)) as ws:
        await _recv_json(ws)  # hello
        await srv.stop()
        with pytest.raises(ConnectionClosed):
            await asyncio.wait_for(ws.recv(), TIMEOUT)

    with pytest.raises(OSError):
        async with connect(_uri(port)):
            pass


async def test_stop_is_idempotent(spy: _CommandSpy) -> None:
    srv = SubtitleServer(TOKEN, spy, port=0)
    await srv.start()
    await srv.stop()
    await srv.stop()  # must not raise
