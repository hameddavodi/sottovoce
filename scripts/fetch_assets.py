#!/usr/bin/env python3
"""Download the pinned Silero VAD ONNX model to the vad package directory (SPEC §1, §4 WP2).

Idempotent: skips the download when the target file already exists and matches
the hardcoded SHA-256. The URL is pinned to a specific upstream commit and the
download is gated on that SHA-256 (byte size is only a cheap pre-check) — a
moving ``master`` ref can silently change the bytes without changing the size,
which would brick a size-only integrity check. Stdlib urllib + hashlib only —
this is a direct GitHub raw-file fetch, not an HF-hosted model, so
huggingface_hub is not involved.
"""

import hashlib
import sys
import urllib.error
import urllib.request
from pathlib import Path

VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/"
    "bfdc0193023f121ea5b3cc7b176dbed570a68a59/"
    "src/silero_vad/data/silero_vad.onnx"
)
EXPECTED_SIZE = 2_327_524
EXPECTED_SHA256 = "1a153a22f4509e292a94e67d6f9b85e8deb25b4988682b7e174c65279d8788e3"
REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET = REPO_ROOT / "backend" / "src" / "sottovoce" / "vad" / "silero_vad.onnx"
CHUNK_SIZE = 64 * 1024


def _sha256(path: Path) -> str:
    """Return the hex SHA-256 of ``path``, read in chunks to bound memory."""
    digest = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(CHUNK_SIZE), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def fetch(
    target: Path = TARGET,
    url: str = VAD_URL,
    expected_size: int = EXPECTED_SIZE,
    expected_sha256: str = EXPECTED_SHA256,
) -> bool:
    """Download ``url`` to ``target`` unless it already exists with the correct SHA-256.

    Returns True when ``target`` exists with ``expected_sha256`` after the call.
    """
    if (
        target.exists()
        and target.stat().st_size == expected_size
        and _sha256(target) == expected_sha256
    ):
        _log(f"{target} already present (sha256 verified) — skipping download")
        return True

    target.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = target.with_name(target.name + ".tmp")

    _log(f"downloading {url} -> {target}")
    try:
        with urllib.request.urlopen(url, timeout=60) as response, tmp_path.open("wb") as tmp_file:
            total_header = response.headers.get("Content-Length")
            total = int(total_header) if total_header is not None else expected_size
            downloaded = 0
            while True:
                chunk = response.read(CHUNK_SIZE)
                if not chunk:
                    break
                tmp_file.write(chunk)
                downloaded += len(chunk)
                _log(f"  {downloaded}/{total} bytes")
    except (urllib.error.URLError, OSError) as exc:
        _log(f"download failed: {exc}")
        tmp_path.unlink(missing_ok=True)
        return False

    actual_size = tmp_path.stat().st_size
    if actual_size != expected_size:
        _log(f"size mismatch: expected {expected_size} bytes, got {actual_size} bytes")
        tmp_path.unlink(missing_ok=True)
        return False

    actual_sha256 = _sha256(tmp_path)
    if actual_sha256 != expected_sha256:
        _log(f"sha256 mismatch: expected {expected_sha256}, got {actual_sha256}")
        tmp_path.unlink(missing_ok=True)
        return False

    tmp_path.rename(target)
    _log(f"saved {target} ({actual_size} bytes, sha256 verified)")
    return True


def main() -> int:
    return 0 if fetch() else 1


if __name__ == "__main__":
    sys.exit(main())
