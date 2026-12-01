"""How the Fungus App starts - the same for ``python -m apps.fungus_app`` and for the built program.

* Every run writes a log file into the ``logs`` folder next to the program (fungus/utils/applog.py): what it did, every
  error with its traceback, a crash report, and whether it ended normally.  A built program without a console has no
  stdout/stderr: they go to that log too.
* ``--selftest FILE`` runs the self-test (apps/fungus_app/selftest.py) instead of opening the window."""
from __future__ import annotations

import sys


def _start_log() -> None:
    """Opens the log of this run (fungus/utils/applog.py); a program without a console also gets its print output and
    Python's error messages there."""
    import os
    from fungus.utils import applog
    if applog.start("Fungus App"):
        from PyQt5.QtCore import qInstallMessageHandler
        qInstallMessageHandler(applog.qt_message)               # Qt's own warnings and errors go into the log too
    if sys.stdout is None or sys.stderr is None:
        log = applog.stream() or open(os.devnull, "w", encoding="utf-8")
        sys.stdout = sys.stdout or log
        sys.stderr = sys.stderr or log


def start(argv: list | None = None) -> None:
    argv = list(sys.argv if argv is None else argv)
    import multiprocessing
    multiprocessing.freeze_support()
    if "--selftest" not in argv:
        _start_log()
    if "--selftest" in argv:
        from apps.fungus_app import selftest
        rest = argv[argv.index("--selftest") + 1:]
        sys.exit(selftest.run(rest[0] if rest else None))
    from apps.fungus_app.main import main
    main()
