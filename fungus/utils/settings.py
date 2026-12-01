"""The remembered settings of each program (QSettings; FUNGUS_SETTINGS_DIR puts them in a folder, for tests)."""
from __future__ import annotations

import os

from PyQt5.QtCore import QSettings

ORGANISATION = "FungusArea"


def make_settings(program: str, ini_name: str) -> QSettings:
    """``program`` names the settings of one program ("App", "Measure", "Train"); ``ini_name`` is the file the
    tests use."""
    folder = os.environ.get("FUNGUS_SETTINGS_DIR")
    if folder:
        return QSettings(os.path.join(folder, ini_name), QSettings.IniFormat)
    return QSettings(ORGANISATION, program)
