"""Tests for config.py (SPEC §4): on-demand paths, argv parsing, constants sanity."""

from pathlib import Path

import pytest

from sottovoce import config


@pytest.fixture
def fake_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> Path:
    monkeypatch.setattr(Path, "home", lambda: tmp_path)
    return tmp_path


def test_app_support_dir_created_on_demand(fake_home: Path) -> None:
    expected = fake_home / "Library" / "Application Support" / "SottoVoce"
    assert not expected.exists()
    result = config.app_support_dir()
    assert result == expected
    assert result.is_dir()


def test_models_dir_created_on_demand(fake_home: Path) -> None:
    result = config.models_dir()
    assert result == fake_home / "Library" / "Application Support" / "SottoVoce" / "models"
    assert result.is_dir()


def test_glossary_path_does_not_create_file(fake_home: Path) -> None:
    result = config.glossary_path()
    expected = fake_home / "Library" / "Application Support" / "SottoVoce" / "glossary.json"
    assert result == expected
    assert not result.exists()
    assert result.parent.is_dir()  # parent app-support dir is created as a side effect


def test_logs_dir_created_on_demand(fake_home: Path) -> None:
    result = config.logs_dir()
    assert result == fake_home / "Library" / "Application Support" / "SottoVoce" / "logs"
    assert result.is_dir()


def test_settings_dataclass_defaults(fake_home: Path) -> None:
    settings = config.Settings(models_dir=fake_home / "models")
    assert settings.log_level == "INFO"
    assert settings.port == 0
    assert settings.models_dir == fake_home / "models"


def test_constants_sanity() -> None:
    assert config.SAMPLE_RATE == 16000
    assert config.FRAME_SAMPLES == 512
    assert config.CONTEXT_SAMPLES == 64
    assert config.HOP_SECONDS > 0
    assert config.MAX_SEGMENT_SECONDS > 0
    assert config.MIN_SPEECH_MS > 0
    assert config.MIN_SILENCE_MS > 0
    assert config.SPEECH_PAD_MS >= 0
    assert 0.0 < config.VAD_THRESHOLD < 1.0
    assert config.RAW_WINDOW_SECONDS > 0
    assert config.CONTEXT_SEGMENTS_DEGRADED < config.CONTEXT_SEGMENTS
    assert config.RSS_SOFT_MB < config.RSS_HARD_MB
    assert config.MEMORY_CHECK_SECONDS > 0
    assert config.REFINE_QUEUE_MAX > 0
    assert config.ASR_REPO
    assert config.LLM_REPO
    assert config.LLM_FALLBACK_REPO
    assert len({config.ASR_REPO, config.LLM_REPO, config.LLM_FALLBACK_REPO}) == 3
    assert config.VERSION == "1.0.0"
