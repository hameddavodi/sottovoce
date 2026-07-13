"""WS server package (SPEC §4 WP7): protocol serialization + connection lifecycle."""

from sottovoce.server.protocol import (
    Command,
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
from sottovoce.server.ws import SubtitleServer

__all__ = [
    "Command",
    "DownloadModelsCmd",
    "ListDevicesCmd",
    "PingCmd",
    "ProtocolError",
    "ReloadGlossaryCmd",
    "StartCmd",
    "StopCmd",
    "SubtitleServer",
    "decode_command",
    "download_progress_event",
    "encode_event",
    "error_event",
    "hello_event",
    "pong_event",
    "status_event",
]
