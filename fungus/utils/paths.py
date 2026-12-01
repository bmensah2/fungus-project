"""Where things are - the same in a plain Python run and in a bundled program (PyInstaller).

project_dir()  the folder of the program: where "trained_model", "models" and the project's calibration file are looked
               for.  Plain run: the folder that holds the fungus/ and apps/ folders.  Bundled program: the folder with
               the program (on macOS the folder that holds the .app).  FUNGUS_PROJECT_DIR replaces it (for tests).
data_dir()     where the program may write its own files (the project's calibration file): project_dir() when it
               is writable, else a folder of the user's account.
resource_path  a file shipped inside the program (read-only)."""
from __future__ import annotations

import os
import sys

APP_NAME = "Fungus"


def is_frozen() -> bool:
    return bool(getattr(sys, "frozen", False))


def _source_root() -> str:
    return os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def project_dir() -> str:
    override = os.environ.get("FUNGUS_PROJECT_DIR")
    if override:
        return override
    if is_frozen():
        here = os.path.dirname(os.path.abspath(sys.executable))
        marker = ".app" + os.sep + "Contents" + os.sep + "MacOS"
        if here.endswith(marker):                              # macOS: next to the .app, not inside it
            here = os.path.dirname(os.path.dirname(os.path.dirname(here)))
        return here
    return _source_root()


def user_data_dir() -> str:
    """A folder of the user's account for files the program writes (created when asked for)."""
    if sys.platform.startswith("win"):
        base = os.environ.get("APPDATA") or os.path.expanduser("~")
    elif sys.platform == "darwin":
        base = os.path.join(os.path.expanduser("~"), "Library", "Application Support")
    else:
        base = os.environ.get("XDG_DATA_HOME") or os.path.join(os.path.expanduser("~"), ".local", "share")
    path = os.path.join(base, APP_NAME)
    os.makedirs(path, exist_ok=True)
    return path


def data_dir() -> str:
    path = project_dir()
    if os.environ.get("FUNGUS_PROJECT_DIR") or not is_frozen() or os.access(path, os.W_OK):
        return path
    return user_data_dir()


def resource_path(*parts: str) -> str:
    """A read-only file shipped with the program."""
    base = getattr(sys, "_MEIPASS", None) or _source_root()
    return os.path.join(base, *parts)
