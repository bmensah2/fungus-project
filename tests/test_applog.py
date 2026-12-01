"""The log file of every run (fungus/utils/applog.py)."""
import os
import sys
import time

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from fungus.utils import applog


@pytest.fixture
def log(tmp_path, monkeypatch):
    """A fresh log in tmp_path/logs, without the global hooks (excepthook, atexit, faulthandler)."""
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(applog, "_file", None)
    monkeypatch.setattr(applog, "_path", "")
    monkeypatch.setattr(applog, "_closed", False)
    monkeypatch.setattr(applog, "_hooks", lambda: None)
    monkeypatch.setattr("faulthandler.enable", lambda *_a, **_k: None)
    monkeypatch.setattr("atexit.register", lambda *_a, **_k: None)
    yield tmp_path / "logs"
    if applog._file is not None:
        applog._file.close()


def text(path) -> str:
    return open(path, encoding="utf-8").read()


def test_a_run_gets_its_own_log_file_in_a_logs_folder(log):
    path = applog.start("Fungus App")
    assert os.path.dirname(path) == str(log) and os.path.basename(path).startswith("fungus_app_")
    applog.write("Model loaded")
    content = text(path)
    assert "Fungus App started" in content and "Python " in content and "Model loaded" in content
    assert applog.start("Fungus App") == path                 # a second call changes nothing


def test_the_end_of_a_run_is_marked_and_a_run_that_did_not_end_normally_is_reported(log):
    first = applog.start("Fungus App")
    applog.finish(0)
    assert applog.CLOSED + " (exit code 0)" in text(first)
    applog._file.close()
    applog._file, applog._closed = None, False

    second = applog.start("Fungus App")                       # the run before ended normally: no warning
    assert "did not end normally" not in text(second)
    applog._file.close()
    applog._file, applog._closed = None, False

    third = applog.start("Fungus App")                        # the newest run has no closing line
    assert "did not end normally" in text(third)


def test_an_error_is_logged_with_its_traceback(log):
    path = applog.start("Fungus App")
    try:
        raise ValueError("the image could not be read")
    except ValueError as exc:
        applog.error("A background job failed", exc)
    content = text(path)
    assert "ERROR  A background job failed" in content and "Traceback" in content and "the image could not be read" in content


def test_only_the_newest_logs_are_kept(log):
    log.mkdir()
    for n in range(applog.KEEP + 5):
        (log / f"fungus_app_2020-01-01_00-00-{n:02d}.log").write_text("old", encoding="utf-8")
    applog.start("Fungus App")
    files = sorted(os.listdir(log))
    assert len(files) == applog.KEEP and "fungus_app_2020-01-01_00-00-00.log" not in files


def test_a_job_that_takes_too_long_gets_a_report_of_what_every_thread_does(log):
    path = applog.start("Fungus App")
    applog.watch("Measure IMG_0001.JPG", 0.2)
    time.sleep(0.7)
    applog.unwatch("Measured IMG_0001.JPG")
    content = text(path)
    assert "Started: Measure IMG_0001.JPG" in content and "Thread 0x" in content or "Current thread" in content
    assert "Measured IMG_0001.JPG" in content


def test_without_a_log_nothing_breaks(monkeypatch):
    monkeypatch.setattr(applog, "_file", None)
    applog.write("nobody is listening")
    applog.error("still fine")
    applog.watch("x")
    applog.unwatch("y")
    applog.finish(0)
