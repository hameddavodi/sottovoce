"""ffmpeg / sottovoce-audiotap discovery and avfoundation audio device listing
(SPEC §4, ADR-9, ADR-17).

``ffmpeg -f avfoundation -list_devices true -i ""`` exits non-zero by design
(it always fails to actually open the dummy input after listing); that is
treated as success here as long as the audio-devices section header shows up
in stderr. Devices are reported on stderr, never stdout.
"""

import logging
import os
import platform
import re
import shutil
import subprocess
import sys
from collections.abc import Callable
from pathlib import Path

from sottovoce.events import AudioDevice

logger = logging.getLogger(__name__)

# ADR-9 resolution order: $SOTTOVOCE_FFMPEG -> this Homebrew path -> $PATH.
_FALLBACK_FFMPEG = "/opt/homebrew/bin/ffmpeg"

# System-audio helper (ADR-17). Env var + binary name are cross-agent contracts
# (plan §3.4); the minimum macOS release for Core Audio process taps is 14.4.
_AUDIOTAP_ENV = "SOTTOVOCE_AUDIOTAP"
_AUDIOTAP_BINARY = "sottovoce-audiotap"
_MIN_SYSTEM_AUDIO_VERSION = (14, 4)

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


def find_audiotap() -> str | None:
    """Resolve the ``sottovoce-audiotap`` helper path (ADR-17, plan D3/§3.4).

    Order (mirrors ``find_ffmpeg``): ``$SOTTOVOCE_AUDIOTAP`` ->
    ``Path(sys.executable).parent / "sottovoce-audiotap"`` (the frozen
    PyInstaller onedir; also correct under ``backend/dist/sottovoce/`` in dev)
    -> ``PATH`` lookup via ``shutil.which``. Each candidate is validated (exists
    and is executable) before being accepted; an invalid candidate falls through
    to the next step. Returns ``None`` when nothing resolves.
    """
    env_helper = os.environ.get(_AUDIOTAP_ENV)
    if env_helper and _is_executable(env_helper):
        return env_helper
    bundled = str(Path(sys.executable).parent / _AUDIOTAP_BINARY)
    if _is_executable(bundled):
        return bundled
    return shutil.which(_AUDIOTAP_BINARY)


def _current_mac_release() -> str:
    """The macOS release string, e.g. ``'14.4'`` (``platform.mac_ver()[0]``)."""
    return platform.mac_ver()[0]


def _mac_version_at_least(release: str, minimum: tuple[int, int]) -> bool:
    """Whether a ``platform.mac_ver()[0]`` release string (e.g. ``'14.4.1'``) is
    >= ``minimum`` on its (major, minor) components. A blank/unparseable release
    (e.g. off a non-macOS host) counts as below the minimum."""
    parts = release.split(".")
    try:
        major = int(parts[0])
        minor = int(parts[1]) if len(parts) > 1 else 0
    except (IndexError, ValueError):
        return False
    return (major, minor) >= minimum


def system_audio_supported(
    *,
    mac_release: Callable[[], str] = _current_mac_release,
    find_audiotap_fn: Callable[[], str | None] = find_audiotap,
) -> bool:
    """Whether native system-audio capture is available (ADR-17, plan D5).

    ``True`` iff macOS is >= 14.4 (Core Audio process-tap TCC category) AND the
    ``sottovoce-audiotap`` helper is resolvable. The version source and helper
    resolver are injectable so tests can drive both without a real macOS build.
    """
    if not _mac_version_at_least(mac_release(), _MIN_SYSTEM_AUDIO_VERSION):
        return False
    return find_audiotap_fn() is not None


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
