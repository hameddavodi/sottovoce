"""Root logger configuration (SPEC §4).

stdout is reserved for the single ``SOTTOVOCE_READY`` line (cli.py) — this
module only ever attaches a stderr stream handler and a rotating file
handler. Safe to call more than once; later calls only adjust the level.
"""

import logging
import logging.handlers
from pathlib import Path

_LOG_FILENAME = "sottovoce.log"
_MAX_BYTES = 1_048_576  # 1 MB
_BACKUP_COUNT = 3
_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def setup_logging(level: str, log_dir: Path) -> None:
    """Configure the root logger with stderr + rotating file handlers.

    Idempotent: a second call only updates the level, it never attaches
    duplicate handlers.
    """
    root = logging.getLogger()
    root.setLevel(level)

    if any(isinstance(handler, logging.handlers.RotatingFileHandler) for handler in root.handlers):
        return

    formatter = logging.Formatter(_FORMAT)

    stream_handler = logging.StreamHandler()  # defaults to sys.stderr
    stream_handler.setFormatter(formatter)
    root.addHandler(stream_handler)

    log_dir.mkdir(parents=True, exist_ok=True)
    file_handler = logging.handlers.RotatingFileHandler(
        log_dir / _LOG_FILENAME, maxBytes=_MAX_BYTES, backupCount=_BACKUP_COUNT
    )
    file_handler.setFormatter(formatter)
    root.addHandler(file_handler)
