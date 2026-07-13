"""Daemon entrypoint: argv -> Settings, HF_HUB_OFFLINE decision, READY line, signals (SPEC §4 WP9).

Import-order note (binding ruling): ``os.environ["HF_HUB_OFFLINE"]`` must be set
*before* the first import of anything that touches ``huggingface_hub`` — verified
against the installed ``huggingface_hub==1.23.0`` wheel, ``constants.py`` binds
``HF_HUB_OFFLINE`` as a module-level constant read once at import time, not
re-read per call, so setting the env var after that import has no effect for the
rest of the process. ``sottovoce.modelmgr.manager`` (and therefore
``sottovoce.pipeline``, which imports it for its default ``manager_factory``)
imports ``huggingface_hub`` at module scope. To decide the flag *before* that
import can happen, this module never imports ``sottovoce.pipeline`` (or
``sottovoce.modelmgr.manager``) at module scope — see ``_default_pipeline_factory``
and ``_models_look_ready`` below — only inside function bodies, executed after
``main()`` has already made the HF_HUB_OFFLINE decision.
"""

import argparse
import asyncio
import json
import logging
import os
import signal
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path
from typing import Protocol

from sottovoce.config import Settings, logs_dir, models_dir
from sottovoce.logging_setup import setup_logging
from sottovoce.modelmgr.registry import MODELS, is_spec_complete

logger = logging.getLogger(__name__)


class _PipelineLike(Protocol):
    async def start(self) -> int: ...
    async def shutdown(self) -> None: ...


PipelineFactory = Callable[[Settings, str, Path | None], _PipelineLike]


def _default_pipeline_factory(
    settings: Settings, token: str, wav_file: Path | None
) -> "_PipelineLike":
    # Deferred import: see the module docstring. This is the earliest point at
    # which importing sottovoce.pipeline (and transitively huggingface_hub) is safe.
    from sottovoce.pipeline import Pipeline

    return Pipeline(settings, token, wav_file=wav_file)


def _models_look_ready(base_models_dir: Path) -> bool:
    """Whether every model asset is complete under ``base_models_dir``.

    Uses ``modelmgr.registry.is_spec_complete`` -- a stdlib-only, hub-free
    completeness check WP3 added specifically so this decision can be made
    before ``sottovoce.modelmgr.manager`` (which imports ``huggingface_hub`` at
    module scope) is ever imported. See the module docstring for why that
    ordering matters.
    """
    return all(is_spec_complete(base_models_dir, spec) for spec in MODELS)


def _ready_line(port: int, token: str) -> str:
    """Exact ``SOTTOVOCE_READY {...}`` stdout line (SPEC §4 cli.py contract)."""
    payload = json.dumps({"port": port, "token": token}, separators=(",", ":"))
    return f"SOTTOVOCE_READY {payload}"


def _parse_args(argv: list[str] | None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        prog="sottovoce",
        description="SottoVoce daemon: live Italian-to-English subtitles, fully on-device.",
    )
    parser.add_argument("--models-dir", type=Path, default=None, help="Model storage directory")
    parser.add_argument(
        "--log-level",
        default="INFO",
        choices=["DEBUG", "INFO", "WARNING", "ERROR"],
        help="Logging verbosity",
    )
    parser.add_argument("--port", type=int, default=0, help="WebSocket port (0 = ephemeral)")
    parser.add_argument(
        "--wav-file",
        type=Path,
        default=None,
        help="Debug/smoke: read audio from a 16 kHz mono 16-bit WAV file instead of a mic",
    )
    return parser.parse_args(argv)


def _build_settings(args: argparse.Namespace) -> Settings:
    return Settings(
        models_dir=args.models_dir if args.models_dir is not None else models_dir(),
        log_level=args.log_level,
        port=args.port,
    )


async def _watch_parent(stop_event: "asyncio.Event", poll_seconds: float = 2.0) -> None:
    """Stop the daemon if its parent (the Tauri app) dies.

    The app normally kills the sidecar on quit, but it cannot do so when it is
    force-quit or crashes -- the daemon is then reparented to launchd (ppid 1)
    and survives, holding ~5 GB of models. A second app launch spawns another
    daemon, and on a 16 GB machine two of them thrash swap until neither can
    finish warming up. Exiting on parent death is what keeps that from
    happening; without it the orphans are invisible and the app just looks
    broken. A ppid of 1 at startup means we were launched detached (dev/CLI
    use), so the watchdog disables itself.
    """
    if os.getppid() == 1:
        return
    while not stop_event.is_set():
        if os.getppid() == 1:
            logger.warning("parent process exited; shutting down to avoid an orphaned daemon")
            stop_event.set()
            return
        await asyncio.sleep(poll_seconds)


async def _run(
    settings: Settings,
    wav_file: Path | None,
    pipeline_factory: PipelineFactory,
    *,
    stop_event: "asyncio.Event | None" = None,
) -> int:
    import secrets

    token = secrets.token_urlsafe(32)
    pipeline = pipeline_factory(settings, token, wav_file)
    port = await pipeline.start()

    sys.stdout.write(_ready_line(port, token) + "\n")
    sys.stdout.flush()

    owns_event = stop_event is None
    if stop_event is None:
        stop_event = asyncio.Event()
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.add_signal_handler(sig, stop_event.set)

    watchdog = asyncio.create_task(_watch_parent(stop_event))

    await stop_event.wait()
    watchdog.cancel()
    with suppress(asyncio.CancelledError):
        await watchdog
    if owns_event:
        loop = asyncio.get_running_loop()
        for sig in (signal.SIGTERM, signal.SIGINT):
            loop.remove_signal_handler(sig)

    await pipeline.shutdown()
    return 0


def main(
    argv: list[str] | None = None,
    *,
    pipeline_factory: PipelineFactory = _default_pipeline_factory,
    stop_event: "asyncio.Event | None" = None,
) -> int:
    args = _parse_args(argv)
    settings = _build_settings(args)
    setup_logging(settings.log_level, logs_dir())

    if _models_look_ready(settings.models_dir):
        os.environ["HF_HUB_OFFLINE"] = "1"
        logger.info("all models present on disk at startup; HF_HUB_OFFLINE=1")

    return asyncio.run(_run(settings, args.wav_file, pipeline_factory, stop_event=stop_event))
