#!/usr/bin/env python3
"""Download the pinned Silero VAD ONNX model to the vad package directory (SPEC §1, §4 WP2).

Idempotent: skips the download when the target file already exists with the
exact expected size. Stdlib urllib only — this is a direct GitHub raw-file
fetch, not an HF-hosted model, so huggingface_hub is not involved.
"""

import sys
import urllib.error
import urllib.request
from pathlib import Path

VAD_URL = (
    "https://raw.githubusercontent.com/snakers4/silero-vad/master/"
    "src/silero_vad/data/silero_vad.onnx"
)
EXPECTED_SIZE = 2_327_524
REPO_ROOT = Path(__file__).resolve().parent.parent
TARGET = REPO_ROOT / "backend" / "src" / "sottovoce" / "vad" / "silero_vad.onnx"
CHUNK_SIZE = 64 * 1024


def _log(message: str) -> None:
    print(message, file=sys.stderr, flush=True)


def fetch(target: Path = TARGET, url: str = VAD_URL, expected_size: int = EXPECTED_SIZE) -> bool:
    """Download ``url`` to ``target`` unless it already exists with the correct size.

    Returns True when ``target`` exists with ``expected_size`` bytes after the call.
    """
    if target.exists() and target.stat().st_size == expected_size:
        _log(f"{target} already present ({expected_size} bytes) — skipping download")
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

    tmp_path.rename(target)
    _log(f"saved {target} ({actual_size} bytes)")
    return True


def main() -> int:
    return 0 if fetch() else 1


if __name__ == "__main__":
    sys.exit(main())
