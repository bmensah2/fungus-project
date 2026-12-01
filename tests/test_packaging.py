"""The parts of the packaging that can be tested without building: the self-test, the launcher and the spec."""
import os
import sys

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

import pytest

from apps.fungus_app import launch, selftest

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def test_the_selftest_passes_and_reports_in_a_file(tmp_path, monkeypatch):
    pytest.importorskip("torch")
    monkeypatch.setenv("FUNGUS_SETTINGS_DIR", str(tmp_path))
    out = tmp_path / "result.txt"
    assert selftest.run(str(out)) == 0
    text = out.read_text(encoding="utf-8")
    assert text.startswith("OK") and "model ok" in text and "window ok" in text


def test_the_selftest_reports_a_failure(tmp_path, monkeypatch):
    def broken(_tmp):
        raise RuntimeError("something is missing")

    monkeypatch.setattr(selftest, "_check", broken)
    out = tmp_path / "result.txt"
    assert selftest.run(str(out)) == 1
    assert "FAILED" in out.read_text(encoding="utf-8") and "something is missing" in out.read_text(encoding="utf-8")


def test_the_launcher_runs_the_selftest_when_asked(tmp_path, monkeypatch):
    seen = {}
    monkeypatch.setattr(selftest, "run", lambda out=None: seen.setdefault("out", out) and 0)
    with pytest.raises(SystemExit) as stop:
        launch.start(["FungusApp", "--selftest", str(tmp_path / "r.txt")])
    assert stop.value.code == 0 and seen["out"] == str(tmp_path / "r.txt")


def test_a_program_without_a_console_writes_to_a_log_file(tmp_path, monkeypatch):
    from fungus.utils import applog
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path))
    monkeypatch.setattr(applog, "_file", None)
    monkeypatch.setattr(applog, "_closed", False)
    monkeypatch.setattr(applog, "_hooks", lambda: None)
    monkeypatch.setattr("faulthandler.enable", lambda *_a, **_k: None)
    monkeypatch.setattr("atexit.register", lambda *_a, **_k: None)
    monkeypatch.setattr(sys, "stdout", None)
    monkeypatch.setattr(sys, "stderr", None)
    launch._start_log()
    print("hello from a windowed program")
    sys.stdout.flush()
    logs = list((tmp_path / "logs").glob("fungus_app_*.log"))
    assert len(logs) == 1 and "hello from a windowed program" in logs[0].read_text(encoding="utf-8")
    applog._file.close()


def _build_script():
    import importlib.util
    spec = importlib.util.spec_from_file_location("build_fungus_app", os.path.join(ROOT, "packaging", "build_fungus_app.py"))
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


@pytest.mark.parametrize("platform, exe", [("windows", "FungusApp.exe"), ("linux", "FungusApp"),
                                           ("macos", os.path.join("Fungus App.app", "Contents", "MacOS", "FungusApp"))])
def test_the_program_is_found_beside_the_folder_that_gets_trained_model(platform, exe, monkeypatch):
    build = _build_script()
    monkeypatch.setattr(build, "PLATFORM", platform)
    assert build.executable() == os.path.join(build.extras_target(), exe)        # trained_model goes where the app looks


def test_the_spec_leaves_out_training_code_and_keeps_a_small_set_of_files():
    text = open(os.path.join(ROOT, "packaging", "fungus_app.spec"), encoding="utf-8").read()
    for name in ("matplotlib", "torchvision", "sam2"):
        assert f'"{name}"' in text
    for name in ("icon.ico", "icon.png", "icon.icns"):
        assert os.path.isfile(os.path.join(ROOT, "packaging", name)), name
    with open(os.path.join(ROOT, "packaging", "icon.icns"), "rb") as fh:
        assert fh.read(4) == b"icns"                       # a real macOS icon file: PyInstaller needs no conversion
    assert 'sys.platform == "darwin"' in text and "icon.icns" in text


def test_the_workflow_builds_all_three_systems():
    text = open(os.path.join(ROOT, "packaging", "build-fungus-app.yml"), encoding="utf-8").read()
    for name in ("windows", "linux", "mac"):
        assert f"name: {name}" in text
    assert "packaging/build_fungus_app.py" in text
    for artifact in ("fungus-windows", "fungus-linux", "fungus-mac"):
        assert artifact in text.replace("fungus-${{ matrix.name }}", "fungus-windows fungus-linux fungus-mac")
    assert "dist/fungus-*" in text
