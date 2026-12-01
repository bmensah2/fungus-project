"""Console progress bars."""
from __future__ import annotations

import os
import sys


def progress_bar(total: int, desc: str, enabled: bool, unit: str = "it", leave: bool = True, position: int = 0):
    """A tqdm bar on the console (where the program was started), or a do-nothing stand-in.  The window has its own
    progress bar and Log; this is for the black console window behind it."""
    class Quiet:
        def update(self, n=1): pass
        def set_postfix(self, **kw): pass
        def close(self): pass
    if not enabled:
        return Quiet()
    try:
        from tqdm import tqdm
    except ImportError:
        return Quiet()
    stream = sys.stderr or open(os.devnull, "w")
    return tqdm(total=total, desc=desc, unit=unit, file=stream, dynamic_ncols=True, leave=leave, position=position)
