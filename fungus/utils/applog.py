"""A log file for every run of a program, so a crash, a hang or an unexpected quit can be looked at afterwards.

* The files are in a ``logs`` folder next to the program (when that folder cannot be written: in the user's own data
  folder), one file per run: ``fungus_app_2026-12-01_13-31-55.log``.  The newest KEEP files are kept.
* A file holds what the program did (model loaded, image measured, Measure All started ...), every error with its
  traceback (also the ones that happen in the background threads or inside Qt), and, when the program crashes hard
  (the kind of crash Python cannot catch), the place where it happened.
* The last line of a run that ended normally says ``Closed normally``.  When the next run finds a log without it, it
  says so at the top of its own log: the run before did not end normally.
* ``watch()`` / ``unwatch()`` surround a job that might hang: when it takes longer than the given seconds, what every
  thread is doing is written to the log (and again every time the same time passes), so a hang can be traced.
"""
from __future__ import annotations

import atexit
import faulthandler
import glob
import os
import platform
import sys
import threading
import traceback
from datetime import datetime

KEEP = 20                         # log files kept per program
CLOSED = "Closed normally"

_file = None                      # the open log file
_path = ""
_closed = False
_lock = threading.Lock()


def log_dir() -> str:
    from fungus.utils.paths import data_dir
    return os.path.join(data_dir(), "logs")


def stream():
    """The open log file, to give to something that wants a file (None when logging did not start)."""
    return _file


def path() -> str:
    """The log file of this run ("" when logging could not start)."""
    return _path


def write(text: str) -> None:
    """One line (or more) with the time in front; never raises."""
    if _file is None:
        return
    stamp = datetime.now().strftime("%H:%M:%S")
    try:
        with _lock:
            for line in str(text).splitlines() or [""]:
                _file.write(f"{stamp}  {line}\n")
            _file.flush()
    except (OSError, ValueError):
        pass


def error(what: str, exc: BaseException | None = None) -> None:
    """An error line, with the traceback of ``exc`` (or of the exception being handled)."""
    write(f"ERROR  {what}")
    if exc is not None and exc.__traceback__ is not None:
        write("".join(traceback.format_exception(type(exc), exc, exc.__traceback__)).rstrip())
    elif exc is not None:
        write(f"{type(exc).__name__}: {exc}")
    elif sys.exc_info()[0] is not None:
        write(traceback.format_exc().rstrip())


def watch(what: str, seconds: float = 60.0) -> None:
    """Writes what every thread is doing into the log when ``what`` is not finished after ``seconds`` (again each time
    that many seconds pass), until ``unwatch()``."""
    if _file is None:
        return
    write(f"Started: {what}")
    try:
        faulthandler.cancel_dump_traceback_later()
        faulthandler.dump_traceback_later(seconds, repeat=True, file=_file)
    except (RuntimeError, ValueError, OSError):
        pass


def unwatch(what: str = "") -> None:
    try:
        faulthandler.cancel_dump_traceback_later()
    except (RuntimeError, ValueError, OSError):
        pass
    if what:
        write(what)


def _previous_log(folder: str, prefix: str) -> str:
    files = sorted(glob.glob(os.path.join(folder, prefix + "_*.log")))
    return files[-1] if files else ""


def _ended_normally(file: str) -> bool:
    try:
        with open(file, "rb") as fh:
            fh.seek(0, os.SEEK_END)
            fh.seek(max(0, fh.tell() - 400))
            return CLOSED.encode() in fh.read()
    except OSError:
        return True                                          # cannot tell: say nothing


def qt_message(kind, _context, message) -> None:
    """A handler for Qt's own messages (a window part installs it with qInstallMessageHandler)."""
    if "propagateSizeHints" in message:                      # harmless and frequent
        return
    write(f"Qt {getattr(kind, 'name', kind)}: {message}")


def start(program: str, prefix: str = "fungus_app") -> str:
    """Opens this run's log, installs the hooks, writes the header; returns the file's path ('' if it failed).
    Calling it again does nothing."""
    global _file, _path
    if _file is not None:
        return _path
    try:
        folder = log_dir()
        os.makedirs(folder, exist_ok=True)
        previous = _previous_log(folder, prefix)
        stamp = datetime.now().strftime("%Y-%m-%d_%H-%M-%S")
        _path = os.path.join(folder, f"{prefix}_{stamp}.log")
        n = 1
        while os.path.exists(_path):                         # two starts in the same second: never share a file
            n += 1
            _path = os.path.join(folder, f"{prefix}_{stamp}_{n}.log")
        _file = open(_path, "a", buffering=1, encoding="utf-8")
    except OSError:
        _file, _path = None, ""
        return ""
    write(f"{program} started")
    write(f"Python {sys.version.split()[0]} on {platform.platform()}, "
          f"{'built program' if getattr(sys, 'frozen', False) else 'run from source'}, pid {os.getpid()}")
    write(f"Program: {sys.executable}")
    if previous and not _ended_normally(previous):
        write(f"WARNING  the run before this one ({os.path.basename(previous)}) did not end normally: "
              f"it was stopped or it crashed. Its log shows the last thing it did.")
    _prune(folder, prefix)
    try:
        faulthandler.enable(_file, all_threads=True)           # a hard crash writes where it happened into the log
    except (RuntimeError, ValueError, OSError):
        pass
    _hooks()
    atexit.register(finish)
    return _path


def _prune(folder: str, prefix: str) -> None:
    for old in sorted(glob.glob(os.path.join(folder, prefix + "_*.log")))[:-KEEP]:
        try:
            os.remove(old)
        except OSError:
            pass


def _hooks() -> None:
    previous = sys.excepthook

    def hook(kind, value, tb):
        write("ERROR  uncaught exception\n" + "".join(traceback.format_exception(kind, value, tb)).rstrip())
        previous(kind, value, tb)
    sys.excepthook = hook

    def thread_hook(args):
        write(f"ERROR  uncaught exception in thread {getattr(args.thread, 'name', '?')}\n"
              + "".join(traceback.format_exception(args.exc_type, args.exc_value, args.exc_traceback)).rstrip())
    threading.excepthook = thread_hook


def finish(code: int | None = None) -> None:
    """The closing line (once); also runs by itself when Python exits."""
    global _closed
    if _file is None or _closed:
        return
    _closed = True
    unwatch()
    write(CLOSED + ("" if code is None else f" (exit code {code})"))
    try:
        _file.flush()
    except (OSError, ValueError):
        pass

