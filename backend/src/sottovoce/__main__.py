"""``python -m sottovoce`` entrypoint (SPEC §4 WP9)."""

import multiprocessing
import sys

from sottovoce.cli import main

if __name__ == "__main__":
    # Frozen (PyInstaller) builds re-execute this same binary for multiprocessing
    # helper processes -- notably semaphore/resource_tracker children started deep
    # inside the ML stack. Without freeze_support() those children re-enter main()
    # and die on argparse ("unrecognized arguments: -B -S -I -c ..."), leaking the
    # tracker. It is a no-op for a normal `python -m sottovoce` run.
    multiprocessing.freeze_support()
    sys.exit(main())
