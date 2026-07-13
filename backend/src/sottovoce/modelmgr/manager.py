"""Model download orchestration: HF snapshot downloads + direct-URL VAD asset (SPEC §4).

HF models are fetched with ``huggingface_hub.snapshot_download`` (resume and
integrity verification are automatic per the pinned huggingface_hub version).
Byte-granular progress for HF downloads is obtained by polling the target
directory's on-disk size from a background thread — ``snapshot_download``'s
``tqdm_class`` hook only drives the outer "fetching N files" bar, not real
byte counts, so it cannot serve the ``ProgressCb`` contract (bytes_done,
bytes_total).

The VAD asset has no HF repo — it is streamed from a fixed URL to a ``.tmp``
file, size-verified against the registry's exact byte count, then atomically
renamed into place. HF models get a ``.complete`` marker written inside their
target directory after a verified download; the VAD asset's completeness is
the exact-size check alone (a single file has nowhere to nest a marker), so
no marker is written for it. Once every model is complete, ``HF_HUB_OFFLINE``
is set so the daemon never touches the network again.

Completeness itself (marker-file vs. exact-size logic) lives in
``registry.is_spec_complete`` — a pure-stdlib function importable without
pulling in huggingface_hub, since ``HF_HUB_OFFLINE`` is read at hub-import
time and callers (cli.py) need to check completeness before deciding
whether to import the hub at all. This module delegates to it rather than
duplicating the logic.
"""

import logging
import os
import threading
from collections.abc import Callable
from pathlib import Path
from urllib.request import urlopen

from huggingface_hub import snapshot_download

from sottovoce.modelmgr.registry import MODELS, ModelSpec, is_spec_complete

logger = logging.getLogger(__name__)

ProgressCb = Callable[[str, int, int], None]  # (model_name, bytes_done, bytes_total)

_CHUNK_SIZE = 65_536
_POLL_INTERVAL_SECONDS = 0.5


class ModelDownloadError(RuntimeError):
    """Raised when a model asset fails to download or fails verification."""

    def __init__(self, name: str, message: str) -> None:
        super().__init__(f"failed to download model {name!r}: {message}")
        self.name = name


def _dir_size_bytes(directory: Path) -> int:
    """Sum on-disk file sizes under ``directory``, tolerating a racing writer.

    ``os.walk`` never raises for a missing/unreadable directory (it just
    yields nothing); each file's ``stat`` is guarded individually since a
    file created between listing and stat-ing can vanish or be renamed by
    the concurrent download.
    """
    total = 0
    for root, _dirs, files in os.walk(directory):
        for filename in files:
            try:
                total += os.stat(os.path.join(root, filename)).st_size
            except OSError:
                continue
    return total


def _normalize_asr_weights(target_dir: Path) -> None:
    """Alias ``model.safetensors`` as ``weights.safetensors`` in ``target_dir``.

    The pinned mlx-whisper 0.4.3 only looks for ``weights.safetensors`` /
    ``weights.npz``, but current mlx-community whisper repos ship
    ``model.safetensors``. A relative symlink makes 0.4.3 load them
    unmodified. No-op if there is no ``model.safetensors`` to alias, or if
    ``weights.safetensors`` already exists (real file or a prior alias —
    idempotent, tolerates a manually-created symlink). Applying this to
    every HF model dir is harmless: repos that already ship
    ``weights.safetensors`` (or none at all) never trigger the condition.
    Never fatal — a failed repair is logged and the caller proceeds; the
    ASR engine will surface a load failure as its own protocol error.
    """
    model_file = target_dir / "model.safetensors"
    alias = target_dir / "weights.safetensors"
    if not model_file.exists() or alias.exists():
        return
    try:
        alias.symlink_to("model.safetensors")
    except OSError:
        logger.warning("Could not create weights.safetensors alias in %s", target_dir)


def _poll_progress(
    directory: Path,
    name: str,
    approx_total: int,
    progress: ProgressCb,
    stop: threading.Event,
    interval: float,
) -> None:
    """Background loop: sample ``directory``'s size and report it until ``stop`` fires.

    Never lets an exception escape — a sampling failure is logged and the
    loop continues so a flaky stat() never aborts the real download.
    """
    while True:
        try:
            on_disk = _dir_size_bytes(directory)
            progress(name, min(on_disk, approx_total), approx_total)
        except Exception:
            logger.exception("Progress sampling failed for model %s", name)
        if stop.wait(interval):
            return


class ModelManager:
    """Downloads, verifies, and locates the fixed set of on-device models."""

    def __init__(self, models_dir: Path) -> None:
        self._models_dir = models_dir
        self._models_dir.mkdir(parents=True, exist_ok=True)
        for spec in MODELS:
            if spec.repo is None:
                continue
            target_dir = self._models_dir / spec.local_dirname
            if target_dir.is_dir():
                _normalize_asr_weights(target_dir)

    def status(self) -> dict[str, bool]:
        """Return per-model completion state (name → complete)."""
        return {spec.name: self._is_complete(spec) for spec in MODELS}

    def all_ready(self) -> bool:
        return all(self.status().values())

    def ensure_all(self, progress: ProgressCb) -> None:
        """Download every incomplete model, verifying each before marking it done."""
        for spec in MODELS:
            if self._is_complete(spec):
                continue
            if spec.repo is not None:
                self._download_hf(spec, progress)
                _normalize_asr_weights(self._models_dir / spec.local_dirname)
            else:
                self._download_url(spec, progress)
            if spec.repo is not None:
                marker = self._marker_path(spec)
                marker.parent.mkdir(parents=True, exist_ok=True)
                marker.write_text("", encoding="utf-8")
        if self.all_ready():
            os.environ["HF_HUB_OFFLINE"] = "1"

    def local_path(self, name: str) -> Path:
        """Return the on-disk path for a model by registry name."""
        for spec in MODELS:
            if spec.name == name:
                return self._models_dir / spec.local_dirname
        raise KeyError(name)

    def _is_complete(self, spec: ModelSpec) -> bool:
        return is_spec_complete(self._models_dir, spec)

    def _marker_path(self, spec: ModelSpec) -> Path:
        return self._models_dir / spec.local_dirname / ".complete"

    def _download_hf(self, spec: ModelSpec, progress: ProgressCb) -> None:
        assert spec.repo is not None
        repo = spec.repo
        target_dir = self._models_dir / spec.local_dirname

        stop_event = threading.Event()
        poll_args = (
            target_dir,
            spec.name,
            spec.approx_bytes,
            progress,
            stop_event,
            _POLL_INTERVAL_SECONDS,
        )
        poller = threading.Thread(target=_poll_progress, args=poll_args, daemon=True)
        poller.start()
        try:
            snapshot_download(repo_id=repo, local_dir=target_dir)
        except Exception as exc:
            raise ModelDownloadError(spec.name, str(exc)) from exc
        finally:
            stop_event.set()
            poller.join(timeout=5)
        # Guarantee the caller sees the download reach 100%, even if the last
        # poll sample landed slightly under the true on-disk size.
        progress(spec.name, spec.approx_bytes, spec.approx_bytes)

    def _download_url(self, spec: ModelSpec, progress: ProgressCb) -> None:
        assert spec.url is not None
        url = spec.url
        target = self._models_dir / spec.local_dirname
        tmp_path = target.with_name(target.name + ".tmp")
        downloaded = 0
        try:
            with urlopen(url, timeout=30) as response, tmp_path.open("wb") as fh:
                while True:
                    chunk = response.read(_CHUNK_SIZE)
                    if not chunk:
                        break
                    fh.write(chunk)
                    downloaded += len(chunk)
                    progress(spec.name, downloaded, spec.approx_bytes)
        except OSError as exc:
            tmp_path.unlink(missing_ok=True)
            raise ModelDownloadError(spec.name, str(exc)) from exc

        actual_size = tmp_path.stat().st_size
        if actual_size != spec.approx_bytes:
            tmp_path.unlink(missing_ok=True)
            raise ModelDownloadError(
                spec.name,
                f"size mismatch: expected {spec.approx_bytes} bytes, got {actual_size}",
            )
        tmp_path.replace(target)
