"""Worker: one background thread that runs jobs one after another and reports back to the window."""
from __future__ import annotations

import threading

from PyQt5.QtCore import QObject, QRunnable, QThreadPool, pyqtSignal


# ----------------------------------------------------------------------------------------------- plumbing
class _Task(QRunnable):
    def __init__(self, worker: "Worker", token: int, fn, args):
        super().__init__()
        self.setAutoDelete(True)
        self.worker, self.token, self.fn, self.args = worker, token, fn, args

    def run(self):
        self.worker.last_thread = threading.get_ident()
        try:
            result = self.fn(*self.args)
        except BaseException as exc:                       # delivered to the GUI thread, never swallowed
            self.worker._err.emit(self.token, exc)
            return
        self.worker._ok.emit(self.token, result)


class Worker(QObject):
    """One background thread.  ``submit`` returns a token; ``finished``/``failed`` deliver (token, result)."""
    finished = pyqtSignal(int, object)
    failed = pyqtSignal(int, object)
    _ok = pyqtSignal(int, object)
    _err = pyqtSignal(int, object)

    def __init__(self, name: str, parent=None):
        super().__init__(parent)
        self.name = name
        self.pool = QThreadPool(self)
        self.pool.setMaxThreadCount(1)
        self.last_thread = None                            # ident of the thread that ran the latest job
        self._token = 0
        self._pending = 0
        self._closed = False
        self._ok.connect(self._on_ok)
        self._err.connect(self._on_err)

    def submit(self, fn, *args) -> int:
        if self._closed:                                   # the window is gone: no new work may start on its pool
            return -1
        self._token += 1
        self._pending += 1
        self.pool.start(_Task(self, self._token, fn, args))
        return self._token

    def _on_ok(self, token: int, result):
        self._pending -= 1
        self.finished.emit(token, result)

    def _on_err(self, token: int, exc):
        self._pending -= 1
        self.failed.emit(token, exc)

    @property
    def idle(self) -> bool:
        return self._pending == 0

    def shutdown(self, wait_ms: int = 3000):
        self._closed = True
        self.pool.clear()
        self.pool.waitForDone(wait_ms)
