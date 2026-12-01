"""Where the program looks for its folders - in a plain run and in a bundled program (PyInstaller)."""
import os
import sys

from fungus.utils import paths


def test_the_project_folder_is_the_one_with_the_fungus_and_apps_folders(monkeypatch):
    monkeypatch.delenv("FUNGUS_PROJECT_DIR", raising=False)
    root = paths.project_dir()
    assert os.path.isdir(os.path.join(root, "fungus")) and os.path.isdir(os.path.join(root, "apps"))


def test_an_environment_variable_replaces_it_for_tests(monkeypatch, tmp_path):
    monkeypatch.setenv("FUNGUS_PROJECT_DIR", str(tmp_path))
    assert paths.project_dir() == str(tmp_path) and paths.data_dir() == str(tmp_path)


def test_a_bundled_program_looks_next_to_the_executable(monkeypatch, tmp_path):
    monkeypatch.delenv("FUNGUS_PROJECT_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "FungusApp.exe"))
    assert paths.is_frozen() and paths.project_dir() == str(tmp_path)


def test_a_mac_bundle_looks_next_to_the_app_not_inside_it(monkeypatch, tmp_path):
    monkeypatch.delenv("FUNGUS_PROJECT_DIR", raising=False)
    exe = tmp_path / "Fungus App.app" / "Contents" / "MacOS" / "Fungus App"
    exe.parent.mkdir(parents=True)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(exe))
    assert paths.project_dir() == str(tmp_path)


def test_a_read_only_program_folder_writes_into_the_users_own_folder(monkeypatch, tmp_path):
    monkeypatch.delenv("FUNGUS_PROJECT_DIR", raising=False)
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "executable", str(tmp_path / "FungusApp"))
    monkeypatch.setattr(os, "access", lambda path, mode: False)
    monkeypatch.setenv("XDG_DATA_HOME", str(tmp_path / "data"))
    monkeypatch.setenv("APPDATA", str(tmp_path / "data"))
    monkeypatch.setenv("HOME", str(tmp_path / "data"))                  # macOS: ~/Library/Application Support
    assert paths.data_dir().startswith(str(tmp_path / "data"))


def test_resource_path_points_into_the_project_in_a_plain_run():
    assert os.path.isdir(os.path.dirname(paths.resource_path("fungus", "core")))
