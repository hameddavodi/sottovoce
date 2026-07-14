# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller onedir build spec for the SottoVoce backend daemon (SPEC §1, §8 WP11, ADR-4, ADR-6).

Build with (from the repo root, or anywhere -- paths below are anchored on
``SPECPATH``, the directory containing this file, which PyInstaller injects
into the spec's execution globals):

    backend/.venv/bin/pyinstaller backend/sottovoce.spec --noconfirm --distpath backend/dist

Output: onedir app at ``backend/dist/sottovoce/`` with the launcher-expected
entrypoint at ``backend/dist/sottovoce/sottovoce`` (ADR-6). Console app (this
is a daemon whose stdout carries the SOTTOVOCE_READY line, not a windowed
app) -- ``console=True``.

ADR-4 (torch ban): mlx-whisper is installed ``--no-deps``; its only
``import torch`` lives in ``mlx_whisper/torch_whisper.py`` (weight
conversion, never imported by the runtime transcribe path). ``torch`` is not
installed in the build venv and is excluded explicitly below so PyInstaller
never tries to pull it in even if some future code path references it.
"""

from pathlib import Path

import mlx  # noqa: F401 -- used to locate the Metal shader library (see below)
from PyInstaller.utils.hooks import collect_all, copy_metadata

# ``SPECPATH`` is provided by PyInstaller in the spec file's globals -- it is
# the absolute directory containing this .spec file, i.e. ``backend/``.
# Anchoring on it (rather than relying on the caller's cwd) is what makes
# these paths robust to being invoked from the repo root or from ``backend/``.
SPEC_DIR = Path(SPECPATH)  # noqa: F821 -- injected by PyInstaller
SRC_ROOT = SPEC_DIR / "src"
PACKAGE_DIR = SRC_ROOT / "sottovoce"
ENTRY_SCRIPT = PACKAGE_DIR / "__main__.py"
VAD_ONNX = PACKAGE_DIR / "vad" / "silero_vad.onnx"

APP_NAME = "sottovoce"

# Packages needing full collection: pure-Python static analysis misses their
# native .dylib/.so extensions and/or non-Python data files (mlx's .metallib
# Metal kernels, onnxruntime's native pybind extension + transitive dylibs,
# tokenizers'/mlx's Rust extensions). mlx_lm imports transformers at module
# load time (mlx_lm/generate.py, mlx_lm/tokenizer_utils.py -- verified
# empirically against the pinned venv), so transformers is a real runtime
# dependency here, not just an optional extra.
COLLECT_ALL_PACKAGES = [
    "mlx",
    "mlx_lm",
    "mlx_whisper",
    "onnxruntime",
    "tokenizers",
    "transformers",
    "huggingface_hub",
    "safetensors",
]

# Packages read via importlib.metadata at runtime (version checks, feature
# gating) -- forgetting this produces a PackageNotFoundError deep inside a
# transformers/huggingface_hub version check even though the modules import
# fine on their own.
COPY_METADATA_PACKAGES = [
    "huggingface_hub",
    "tokenizers",
    "transformers",
    "safetensors",
    "tqdm",
]

datas: list[tuple[str, str]] = []
binaries: list[tuple[str, str]] = []
hiddenimports: list[str] = []

for pkg in COLLECT_ALL_PACKAGES:
    pkg_datas, pkg_binaries, pkg_hiddenimports = collect_all(pkg)
    datas += pkg_datas
    binaries += pkg_binaries
    hiddenimports += pkg_hiddenimports

# mlx's collect_all() also drags in its dev-only C++ headers / cmake config
# (~4 MB, never read at runtime) -- strip them to keep the bundle lean.
datas = [
    (src, dest)
    for src, dest in datas
    if not (
        dest.startswith("mlx/include")
        or dest.startswith("mlx/lib/cmake")
        or dest.startswith("mlx/share")
    )
]

for pkg_name in COPY_METADATA_PACKAGES:
    datas += copy_metadata(pkg_name)

# Belt-and-suspenders per known onnxruntime PyInstaller bundling gap
# (transitive dlopen'd deps of the pybind extension missed by static
# analysis): https://github.com/microsoft/onnxruntime/issues/25193
hiddenimports += ["onnxruntime.capi", "onnxruntime.capi._pybind_state"]

# Package data: the Silero VAD onnx graph (also declared in pyproject.toml's
# [tool.setuptools.package-data], mirrored here since PyInstaller's static
# analysis does not read setuptools package-data declarations).
if VAD_ONNX.exists():
    datas.append((str(VAD_ONNX), "sottovoce/vad"))

# MLX locates its Metal shader library by dladdr() on its own dylib and looking
# for `mlx.metallib` in that SAME directory. PyInstaller flattens native dylibs
# into the bundle root (`_internal/libmlx.dylib`), while collect_all() keeps the
# metallib at its package-relative path (`_internal/mlx/lib/mlx.metallib`) -- so
# the loaded dylib and the metallib end up in different directories and MLX
# aborts the process with `Failed to load the default metallib` on the first
# GPU op. Ship a second copy next to the flattened dylib. Verified: without
# this, the frozen binary crashes (SIGABRT) as soon as inference starts.
_MLX_METALLIB = Path(next(iter(mlx.__path__))) / "lib" / "mlx.metallib"
if not _MLX_METALLIB.is_file():  # pragma: no cover - packaging-time guard
    raise SystemExit(f"mlx.metallib not found at {_MLX_METALLIB}; cannot build a working sidecar")
datas.append((str(_MLX_METALLIB), "."))

# Native system-audio capture helper (Core Audio process tap, plan WP-B). Built
# by `make audiotap` (swiftc) into native/dist/sottovoce-audiotap and bundled at
# the onedir root ("."), next to the daemon, so SystemAudioCapture resolves it
# beside sys.executable (the same env -> default-path -> PATH pattern as ADR-6).
# `make sidecar` depends on `audiotap`, so a clean build always produces it
# first; the loud guard (mirroring the metallib guard above) turns a missing
# helper into an actionable failure instead of a silently helper-less bundle.
_AUDIOTAP = SPEC_DIR.parent / "native" / "dist" / "sottovoce-audiotap"
if not _AUDIOTAP.is_file():  # pragma: no cover - packaging-time guard
    raise SystemExit(
        f"sottovoce-audiotap not found at {_AUDIOTAP}; run `make audiotap` first "
        "(or `make sidecar`, which depends on it)"
    )
binaries.append((str(_AUDIOTAP), "."))

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(SRC_ROOT)],
    datas=datas,
    binaries=binaries,
    hiddenimports=hiddenimports,
    excludes=["torch", "torchvision", "torchaudio"],
    noarchive=False,
)
pyz = PYZ(a.pure)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name=APP_NAME,
    console=True,
    target_arch="arm64",
    codesign_identity=None,
    upx=False,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.datas,
    upx=False,
    name=APP_NAME,
)
