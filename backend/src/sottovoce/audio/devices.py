"""ffmpeg discovery and avfoundation audio device listing (SPEC §4, ADR-9).

``ffmpeg -f avfoundation -list_devices true -i ""`` exits non-zero by design
(it always fails to actually open the dummy input after listing); that is
treated as success here as long as the audio-devices section header shows up
in stderr. Devices are reported on stderr, never stdout.
"""

import logging
import os
import re
import shutil
import subprocess

from sottovoce.events import AudioDevice

logger = logging.getLogger(__name__)

# ADR-9 resolution order: $SOTTOVOCE_FFMPEG -> this Homebrew path -> $PATH.
_FALLBACK_FFMPEG = "/opt/homebrew/bin/ffmpeg"

_LIST_DEVICES_TIMEOUT_SECONDS = 10.0
_STDERR_LOG_TAIL = 500

# Each avfoundation log line is prefixed "[AVFoundation indev @ 0x<addr>] ".
_PREFIX_RE = re.compile(r"^\[AVFoundation indev @ 0x[0-9a-fA-F]+\]\s?")
_DEVICE_LINE_RE = re.compile(r"^\[(\d+)\]\s+(.+)$")
_AUDIO_HEADER = "AVFoundation audio devices:"


def find_ffmpeg() -> str | None:
    """Resolve the ffmpeg binary path (ADR-9).

    Order: ``$SOTTOVOCE_FFMPEG`` -> ``/opt/homebrew/bin/ffmpeg`` -> ``PATH``
    lookup via ``shutil.which``. Each candidate is validated (exists and is
    executable) before being accepted; an invalid candidate falls through to
    the next step. Returns ``None`` when nothing resolves.
    """
    env_ffmpeg = os.environ.get("SOTTOVOCE_FFMPEG")
    if env_ffmpeg and _is_executable(env_ffmpeg):
        return env_ffmpeg
    if _is_executable(_FALLBACK_FFMPEG):
        return _FALLBACK_FFMPEG
    return shutil.which("ffmpeg")


def _is_executable(path: str) -> bool:
    return os.path.isfile(path) and os.access(path, os.X_OK)


def parse_device_listing(stderr_text: str) -> list[AudioDevice]:
    """Parse ffmpeg's avfoundation ``-list_devices`` stderr into AudioDevices.

    Pure function, no subprocess involved. Reads the section starting at the
    ``AVFoundation audio devices:`` header line to EOF, extracting
    ``[index] name`` entries; the (optional, earlier) video-devices section
    and any trailing "Error opening input" lines are ignored. Returns ``[]``
    when the audio header is not present at all.
    """
    stripped_lines = [_PREFIX_RE.sub("", line) for line in stderr_text.splitlines()]

    header_index: int | None = None
    for i, line in enumerate(stripped_lines):
        if line.strip() == _AUDIO_HEADER:
            header_index = i
            break
    if header_index is None:
        return []

    devices: list[AudioDevice] = []
    for line in stripped_lines[header_index + 1 :]:
        match = _DEVICE_LINE_RE.match(line.strip())
        if match is None:
            continue
        devices.append(AudioDevice(index=int(match.group(1)), name=match.group(2).strip()))
    return devices


def list_audio_devices(ffmpeg: str) -> list[AudioDevice]:
    """Run ffmpeg's avfoundation device listing and parse the audio devices.

    Never raises: subprocess/OS failures and a missing audio-section header
    are logged and reported as an empty list, matching the daemon's
    never-crash-on-bad-input convention (SPEC §7).
    """
    command = [ffmpeg, "-hide_banner", "-f", "avfoundation", "-list_devices", "true", "-i", ""]
    try:
        result = subprocess.run(
            command,
            capture_output=True,
            text=True,
            timeout=_LIST_DEVICES_TIMEOUT_SECONDS,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired) as exc:
        logger.error("failed to run ffmpeg device listing (%s): %s", ffmpeg, exc)
        return []

    if _AUDIO_HEADER not in result.stderr:
        logger.error(
            "ffmpeg device listing missing audio section; stderr tail: %s",
            result.stderr[-_STDERR_LOG_TAIL:],
        )
        return []

    return parse_device_listing(result.stderr)
