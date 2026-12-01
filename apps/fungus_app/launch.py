"""How the Fungus App starts - the same for ``python -m apps.fungus_app`` and for the built program.

* A built program without a console has no stdout/stderr: they go to fungus_app.log in the user's data folder, so a crash
  can be looked at afterwards (the log is also where tracebacks of the window end up).
* ``--selftest FILE`` runs the self-test (apps/fungus_app/selftest.py) instead of opening the window."""
from __future__ import annotations

import sys


def _log_to_file() -> None:
    if sys.stdout is not None and sys.stderr is not None:
        return
    import os
    from fungus.utils.paths import user_data_dir
    try:
        log = open(os.path.join(user_data_dir(), "fungus_app.log"), "a", buffering=1, encoding="utf-8")
    except OSError:
        log = open(os.devnull, "w", encoding="utf-8")
    sys.stdout = sys.stdout or log
    sys.stderr = sys.stderr or log
    try:
        import faulthandler
        faulthandler.enable(log)
    except (RuntimeError, ValueError):
        pass


def start(argv: list | None = None) -> None:
    argv = list(sys.argv if argv is None else argv)
    import multiprocessing
    multiprocessing.freeze_support()
    _log_to_file()
    if "--selftest" in argv:
        from apps.fungus_app import selftest
        rest = argv[argv.index("--selftest") + 1:]
        sys.exit(selftest.run(rest[0] if rest else None))
    from apps.fungus_app.main import main
    main()
