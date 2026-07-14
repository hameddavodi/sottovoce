"""Unit tests for sottovoce.audio.devices (SPEC §8 WP1 acceptance)."""

import logging
import subprocess
from pathlib import Path

import pytest

from sottovoce.audio import devices
from sottovoce.events import AudioDevice

# Captured verbatim via `ffmpeg -hide_banner -f avfoundation -list_devices true -i ""`
# against real ffmpeg 8.1.1 on macOS (Apple Silicon), 2026-07-12. Includes the
# video-devices section, the audio-devices section, and the expected trailing
# "Error opening input" lines from the dummy `-i ""` open attempt.
REAL_STDERR_WITH_VIDEO = """\
[AVFoundation indev @ 0x980c18140] AVFoundation video devices:
[AVFoundation indev @ 0x980c18140] [0] MacBook Pro Camera
[AVFoundation indev @ 0x980c18140] [1] OBS Virtual Camera
[AVFoundation indev @ 0x980c18140] [2] MacBook Pro Desk View Camera
[AVFoundation indev @ 0x980c18140] [3] Capture screen 0
[AVFoundation indev @ 0x980c18140] [4] Capture screen 1
[AVFoundation indev @ 0x980c18140] AVFoundation audio devices:
[AVFoundation indev @ 0x980c18140] [0] MacBook Pro Microphone
[in#0 @ 0x980c18000] Error opening input: Input/output error
Error opening input file .
Error opening input files: Input/output error
"""

# Synthetic variant: no video section (e.g. a headless/CI box with no camera),
# multiple audio devices, names containing brackets and digits.
STDERR_NO_VIDEO_BRACKETS = """\
[AVFoundation indev @ 0x7f8b1c008200] AVFoundation audio devices:
[AVFoundation indev @ 0x7f8b1c008200] [0] BlackHole 2ch
[AVFoundation indev @ 0x7f8b1c008200] [1] Aggregate Device (Built-in + BlackHole)
[AVFoundation indev @ 0x7f8b1c008200] [2] USB Audio CODEC [2ch]
[in#0 @ 0x7f8b1c008400] Error opening input: Input/output error
Error opening input file .
Error opening input files: Input/output error
"""

STDERR_NO_AUDIO_HEADER = """\
[AVFoundation indev @ 0x1] AVFoundation video devices:
[AVFoundation indev @ 0x1] [0] FaceTime HD Camera
Error opening input file .
"""


def _make_executable(tmp_path: Path, name: str) -> Path:
    path = tmp_path / name
    path.write_text("#!/bin/sh\nexit 0\n")
    path.chmod(0o755)
    return path


class TestParseDeviceListing:
    def test_real_capture_with_video_section(self) -> None:
        result = devices.parse_device_listing(REAL_STDERR_WITH_VIDEO)
        assert result == [AudioDevice(index=0, name="MacBook Pro Microphone")]

    def test_no_video_section_brackets_and_digits_in_names(self) -> None:
        result = devices.parse_device_listing(STDERR_NO_VIDEO_BRACKETS)
        assert result == [
            AudioDevice(index=0, name="BlackHole 2ch"),
            AudioDevice(index=1, name="Aggregate Device (Built-in + BlackHole)"),
            AudioDevice(index=2, name="USB Audio CODEC [2ch]"),
        ]

    def test_video_devices_are_excluded(self) -> None:
        result = devices.parse_device_listing(REAL_STDERR_WITH_VIDEO)
        names = [d.name for d in result]
        assert "MacBook Pro Camera" not in names
        assert "OBS Virtual Camera" not in names

    def test_missing_audio_header_returns_empty_list(self) -> None:
        assert devices.parse_device_listing(STDERR_NO_AUDIO_HEADER) == []

    def test_empty_input_returns_empty_list(self) -> None:
        assert devices.parse_device_listing("") == []

    def test_trailing_error_lines_are_ignored(self) -> None:
        result = devices.parse_device_listing(REAL_STDERR_WITH_VIDEO)
        assert all("Error" not in d.name for d in result)


class TestFindFfmpeg:
    def test_env_var_used_when_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _make_executable(tmp_path, "custom_ffmpeg")
        monkeypatch.setenv("SOTTOVOCE_FFMPEG", str(fake))
        assert devices.find_ffmpeg() == str(fake)

    def test_env_var_ignored_when_not_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = str(tmp_path / "does-not-exist")
        monkeypatch.setenv("SOTTOVOCE_FFMPEG", missing)
        monkeypatch.setattr(devices, "_FALLBACK_FFMPEG", missing)
        monkeypatch.setattr(devices.shutil, "which", lambda _name: None)
        assert devices.find_ffmpeg() is None

    def test_falls_back_to_homebrew_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _make_executable(tmp_path, "brew_ffmpeg")
        monkeypatch.delenv("SOTTOVOCE_FFMPEG", raising=False)
        monkeypatch.setattr(devices, "_FALLBACK_FFMPEG", str(fake))
        assert devices.find_ffmpeg() == str(fake)

    def test_falls_back_to_path_lookup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = str(tmp_path / "nope")
        monkeypatch.delenv("SOTTOVOCE_FFMPEG", raising=False)
        monkeypatch.setattr(devices, "_FALLBACK_FFMPEG", missing)
        monkeypatch.setattr(devices.shutil, "which", lambda _name: "/usr/local/bin/ffmpeg")
        assert devices.find_ffmpeg() == "/usr/local/bin/ffmpeg"

    def test_returns_none_when_nothing_resolves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = str(tmp_path / "nope")
        monkeypatch.delenv("SOTTOVOCE_FFMPEG", raising=False)
        monkeypatch.setattr(devices, "_FALLBACK_FFMPEG", missing)
        monkeypatch.setattr(devices.shutil, "which", lambda _name: None)
        assert devices.find_ffmpeg() is None

    def test_env_var_takes_precedence_over_homebrew_path(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_fake = _make_executable(tmp_path, "env_ffmpeg")
        brew_fake = _make_executable(tmp_path, "brew_ffmpeg")
        monkeypatch.setenv("SOTTOVOCE_FFMPEG", str(env_fake))
        monkeypatch.setattr(devices, "_FALLBACK_FFMPEG", str(brew_fake))
        assert devices.find_ffmpeg() == str(env_fake)


class TestFindAudiotap:
    def test_env_var_used_when_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        fake = _make_executable(tmp_path, "custom_audiotap")
        monkeypatch.setenv("SOTTOVOCE_AUDIOTAP", str(fake))
        assert devices.find_audiotap() == str(fake)

    def test_env_var_ignored_when_not_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        missing = str(tmp_path / "does-not-exist")
        monkeypatch.setenv("SOTTOVOCE_AUDIOTAP", missing)
        monkeypatch.setattr(devices.sys, "executable", str(tmp_path / "python"))
        monkeypatch.setattr(devices.shutil, "which", lambda _name: None)
        assert devices.find_audiotap() is None

    def test_falls_back_to_bundled_path_next_to_executable(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        bundled = _make_executable(tmp_path, "sottovoce-audiotap")
        monkeypatch.delenv("SOTTOVOCE_AUDIOTAP", raising=False)
        monkeypatch.setattr(devices.sys, "executable", str(tmp_path / "python"))
        assert devices.find_audiotap() == str(bundled)

    def test_falls_back_to_path_lookup(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SOTTOVOCE_AUDIOTAP", raising=False)
        monkeypatch.setattr(devices.sys, "executable", str(tmp_path / "python"))
        monkeypatch.setattr(
            devices.shutil, "which", lambda _name: "/usr/local/bin/sottovoce-audiotap"
        )
        assert devices.find_audiotap() == "/usr/local/bin/sottovoce-audiotap"

    def test_returns_none_when_nothing_resolves(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        monkeypatch.delenv("SOTTOVOCE_AUDIOTAP", raising=False)
        monkeypatch.setattr(devices.sys, "executable", str(tmp_path / "python"))
        monkeypatch.setattr(devices.shutil, "which", lambda _name: None)
        assert devices.find_audiotap() is None

    def test_env_var_takes_precedence_over_bundled(
        self, tmp_path: Path, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        env_fake = _make_executable(tmp_path, "env_audiotap")
        _make_executable(tmp_path, "sottovoce-audiotap")  # a bundled candidate exists too
        monkeypatch.setenv("SOTTOVOCE_AUDIOTAP", str(env_fake))
        monkeypatch.setattr(devices.sys, "executable", str(tmp_path / "python"))
        assert devices.find_audiotap() == str(env_fake)


class TestSystemAudioSupported:
    @pytest.mark.parametrize(
        ("release", "helper", "expected"),
        [
            ("14.4", "/x/sottovoce-audiotap", True),
            ("14.4.1", "/x/sottovoce-audiotap", True),
            ("14.5", "/x/sottovoce-audiotap", True),
            ("15.0", "/x/sottovoce-audiotap", True),
            ("14.3", "/x/sottovoce-audiotap", False),  # macOS too old
            ("14.0", "/x/sottovoce-audiotap", False),
            ("14", "/x/sottovoce-audiotap", False),  # 14.0 < 14.4
            ("13.6", "/x/sottovoce-audiotap", False),
            ("", "/x/sottovoce-audiotap", False),  # non-macOS host
            ("14.4", None, False),  # helper unresolvable
        ],
    )
    def test_gating_on_version_and_helper(
        self, release: str, helper: str | None, expected: bool
    ) -> None:
        result = devices.system_audio_supported(
            mac_release=lambda: release,
            find_audiotap_fn=lambda: helper,
        )
        assert result is expected


class TestListAudioDevices:
    def test_nonzero_exit_with_audio_section_is_treated_as_success(
        self, monkeypatch: pytest.MonkeyPatch
    ) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["ffmpeg"], returncode=251, stdout="", stderr=REAL_STDERR_WITH_VIDEO
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = devices.list_audio_devices("ffmpeg")
        assert result == [AudioDevice(index=0, name="MacBook Pro Microphone")]

    def test_missing_audio_header_returns_empty_list(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            return subprocess.CompletedProcess(
                args=["ffmpeg"], returncode=1, stdout="", stderr="garbage\n"
            )

        monkeypatch.setattr(subprocess, "run", fake_run)
        with caplog.at_level(logging.ERROR):
            result = devices.list_audio_devices("ffmpeg")
        assert result == []
        assert any("audio section" in r.message for r in caplog.records)

    def test_subprocess_failure_returns_empty_list(
        self, monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
    ) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            raise FileNotFoundError("no such file: ffmpeg")

        monkeypatch.setattr(subprocess, "run", fake_run)
        with caplog.at_level(logging.ERROR):
            result = devices.list_audio_devices("ffmpeg")
        assert result == []
        assert any("failed to run ffmpeg" in r.message for r in caplog.records)

    def test_timeout_returns_empty_list(self, monkeypatch: pytest.MonkeyPatch) -> None:
        def fake_run(*_args: object, **_kwargs: object) -> subprocess.CompletedProcess[str]:
            raise subprocess.TimeoutExpired(cmd="ffmpeg", timeout=10.0)

        monkeypatch.setattr(subprocess, "run", fake_run)
        result = devices.list_audio_devices("ffmpeg")
        assert result == []
