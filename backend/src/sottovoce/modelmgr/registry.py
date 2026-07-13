"""Static registry of the four on-device model assets (SPEC §1, §4).

Sizes are approximate (decimal SI bytes, matching the ~4.93 GB total quoted
in SPEC §1) and used only for progress-bar totals and the VAD exact-size
integrity check — actual byte-for-byte verification for HF repos is done by
huggingface_hub itself (ETag / xet, per the pinned-version notes).

Pure stdlib module (dataclasses + pathlib only) — deliberately does not
import huggingface_hub or modelmgr.manager. ``HF_HUB_OFFLINE`` is read at
hub-import time, so callers that must check model completeness before
deciding whether to import the hub (cli.py) need a completeness check that
itself never imports it.
"""

from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class ModelSpec:
    """One downloadable model asset."""

    name: str  # "asr" | "llm" | "llm_fallback" | "vad"
    repo: str | None  # HF repo id (None for direct-URL vad)
    url: str | None  # direct URL (vad only)
    local_dirname: str  # directory / filename under models_dir()
    approx_bytes: int
    license: str


MODELS: tuple[ModelSpec, ...] = (
    ModelSpec(
        name="asr",
        repo="mlx-community/whisper-large-v3-turbo-8bit",
        url=None,
        local_dirname="whisper-large-v3-turbo-8bit",
        approx_bytes=864_000_000,
        license="MIT",
    ),
    ModelSpec(
        name="llm",
        repo="mlx-community/Qwen3-4B-Instruct-2507-4bit",
        url=None,
        local_dirname="Qwen3-4B-Instruct-2507-4bit",
        approx_bytes=2_260_000_000,
        license="Apache-2.0",
    ),
    ModelSpec(
        name="llm_fallback",
        repo="mlx-community/Llama-3.2-3B-Instruct-4bit",
        url=None,
        local_dirname="Llama-3.2-3B-Instruct-4bit",
        approx_bytes=1_810_000_000,
        license="Llama 3.2 Community License",
    ),
    ModelSpec(
        name="vad",
        repo=None,
        url=(
            "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
            "src/silero_vad/data/silero_vad.onnx"
        ),
        local_dirname="silero_vad.onnx",
        approx_bytes=2_327_524,
        license="MIT",
    ),
)


def is_spec_complete(models_root: Path, spec: ModelSpec) -> bool:
    """Return whether ``spec``'s asset is fully present under ``models_root``.

    URL-based specs (vad): a single file, no directory to hold a marker —
    exact on-disk size against ``approx_bytes`` is authoritative. HF specs:
    a ``.complete`` marker file inside the target directory, written only
    after a verified download (see modelmgr.manager.ModelManager.ensure_all).
    """
    target = models_root / spec.local_dirname
    if spec.url is not None:
        return target.is_file() and target.stat().st_size == spec.approx_bytes
    return (target / ".complete").is_file()
