"""WebSocket server: connection lifecycle, auth, dispatch (SPEC §4, §5, ADR-2 WP7).

Binds ``127.0.0.1`` only (ADR-2). The WebView ``WebSocket`` API cannot set
headers, so the auth token travels in the URL query string
(``ws://127.0.0.1:{port}/?token={token}``) and is validated in
``process_request`` — before the opening handshake completes — via
``websockets.asyncio.server`` (the new asyncio-native API; the legacy
``websockets.server`` module is not used, per SPEC §1).

Every per-connection failure is contained: ``ProtocolError`` from a bad
client frame becomes an ``error`` event to that client only, an exception
raised by ``on_command`` becomes an ``internal`` error event to that client
only (the connection stays open), and the receive loop is wrapped so a
dropped connection never crashes the server.
"""

import hmac
import http
import logging
import urllib.parse
from collections.abc import Awaitable, Callable

from websockets.asyncio.server import Server, ServerConnection, broadcast, serve
from websockets.exceptions import ConnectionClosed
from websockets.http11 import Request, Response
from websockets.typing import Data

from sottovoce.config import VERSION
from sottovoce.server.protocol import (
    Command,
    PingCmd,
    ProtocolError,
    decode_command,
    error_event,
    hello_event,
    pong_event,
)

logger = logging.getLogger(__name__)


class SubtitleServer:
    """Owns the WS listener, live-connection set, auth, and command dispatch."""

    def __init__(
        self,
        token: str,
        on_command: Callable[[Command], Awaitable[None]],
        *,
        port: int = 0,
    ) -> None:
        self._token = token
        self._on_command = on_command
        self._port = port
        self._connections: set[ServerConnection] = set()
        self._server: Server | None = None
        # (state, models_ready, system_audio) — updated by set_snapshot(), read
        # by send_state_snapshot() on every new connection. Defaults per SPEC.
        self._snapshot: tuple[str, bool, bool] = ("idle", False, False)

    async def start(self) -> int:
        """Bind on 127.0.0.1 (settings-provided port, 0 = ephemeral); return the bound port."""
        self._server = await serve(
            self._handle_connection,
            "127.0.0.1",
            self._port,
            process_request=self._process_request,
        )
        host, bound_port = self._server.sockets[0].getsockname()[:2]
        logger.info("SubtitleServer listening on %s:%d", host, bound_port)
        return int(bound_port)

    async def stop(self) -> None:
        """Close all live connections and shut the listener down."""
        if self._server is None:
            return
        self._server.close(close_connections=True)
        await self._server.wait_closed()
        self._connections.clear()
        self._server = None

    async def broadcast_json(self, payload: str) -> None:
        """Fan a pre-encoded JSON payload out to every live connection."""
        broadcast(self._connections, payload)

    async def send_state_snapshot(self, ws: ServerConnection) -> None:
        """Send the current (state, models_ready, system_audio) snapshot as ``hello``."""
        state, models_ready, system_audio = self._snapshot
        await ws.send(hello_event(VERSION, models_ready, state, system_audio))

    def set_snapshot(self, state: str, models_ready: bool, system_audio: bool) -> None:
        """Record the latest state for future ``send_state_snapshot`` calls.

        Called by the pipeline on every status change. A plain tuple
        reassignment is atomic under the GIL, so this is safe to call from a
        non-event-loop thread without a lock.
        """
        self._snapshot = (state, models_ready, system_audio)

    async def _process_request(
        self, connection: ServerConnection, request: Request
    ) -> Response | None:
        query = urllib.parse.urlsplit(request.path).query
        supplied = urllib.parse.parse_qs(query).get("token", [None])[0]
        # Compare UTF-8 bytes: hmac.compare_digest rejects non-ASCII str inputs
        # with a TypeError, so a percent-encoded non-ASCII token (e.g. %C3%A9 ->
        # "é") must not reach the str form or it would abort instead of 401ing.
        if supplied is None or not hmac.compare_digest(
            supplied.encode("utf-8"), self._token.encode("utf-8")
        ):
            logger.warning("rejected WS handshake: bad or missing token")
            return connection.respond(http.HTTPStatus.UNAUTHORIZED, "invalid token\n")
        return None

    async def _handle_connection(self, ws: ServerConnection) -> None:
        self._connections.add(ws)
        try:
            await self.send_state_snapshot(ws)
            async for raw in ws:
                await self._dispatch(ws, raw)
        except ConnectionClosed:
            logger.debug("WS connection closed")
        finally:
            self._connections.discard(ws)

    async def _dispatch(self, ws: ServerConnection, raw: Data) -> None:
        try:
            cmd = decode_command(raw)
        except ProtocolError as exc:
            logger.info("bad command from client: %s", exc)
            await ws.send(error_event("bad_command", str(exc)))
            return
        if isinstance(cmd, PingCmd):
            await ws.send(pong_event())
            return
        try:
            await self._on_command(cmd)
        except Exception:
            logger.exception("on_command raised while handling %r", cmd)
            await ws.send(error_event("internal", "command failed"))
