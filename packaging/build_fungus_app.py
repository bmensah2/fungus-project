"""Builds the Fungus App on THIS computer (PyInstaller cannot build for another operating system).

    python packaging/build_fungus_app.py                 build, check it works, make the archive
    python packaging/build_fungus_app.py --no-check      build only

Needs, in the Python you build with:  pyinstaller, PyQt5, opencv-python-headless, numpy, torch (torchvision is not needed).
(use opencv-python-HEADLESS: the normal opencv-python brings its own Qt, which stops PyQt5 from starting).

Result in dist/:
    Windows   dist/FungusApp/FungusApp.exe                 + dist/fungus-windows.zip
    Linux     dist/FungusApp/FungusApp                     + dist/fungus-linux.tar.gz
    macOS     dist/FungusApp/Fungus App.app                + dist/fungus-mac.zip
Beside the program (on macOS: beside the .app) the build puts fungus_calibration.json and, when the project has one, the
trained_model folder."""
from __future__ import annotations

import argparse
import os
import shutil
import subprocess
import sys
import tarfile
import tempfile
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DIST = os.path.join(ROOT, "dist")
WORK = os.path.join(ROOT, "build")
PLATFORM = "windows" if sys.platform.startswith("win") else "macos" if sys.platform == "darwin" else "linux"
ARCHIVE_NAME = {"windows": "fungus-windows.zip", "linux": "fungus-linux.tar.gz", "macos": "fungus-mac.zip"}
EXTRAS = ["fungus_calibration.json", "trained_model"]          # copied next to the program when they exist


def executable() -> str:
    if PLATFORM == "macos":
        return os.path.join(DIST, "FungusApp", "Fungus App.app", "Contents", "MacOS", "FungusApp")
    return os.path.join(DIST, "FungusApp", "FungusApp" + (".exe" if PLATFORM == "windows" else ""))


def extras_target() -> str:
    """The folder the program looks in for trained_model: the one holding the program (on macOS: holding the .app)."""
    return os.path.join(DIST, "FungusApp")


def pyinstaller() -> None:
    for folder in (DIST, WORK):
        shutil.rmtree(folder, ignore_errors=True)
    spec = os.path.join(ROOT, "packaging", "fungus_app.spec")
    subprocess.check_call([sys.executable, "-m", "PyInstaller", "--noconfirm", "--clean", "--distpath", DIST,
                           "--workpath", WORK, spec], cwd=ROOT)
    if PLATFORM == "macos":                                       # one folder holding the .app and what goes beside it
        folder = os.path.join(DIST, "FungusApp")
        shutil.rmtree(folder, ignore_errors=True)                 # (PyInstaller's plain folder: only the .app is used)
        os.makedirs(folder)
        shutil.move(os.path.join(DIST, "Fungus App.app"), os.path.join(folder, "Fungus App.app"))


def copy_extras() -> list:
    copied = []
    for name in EXTRAS:
        src = os.path.join(ROOT, name)
        if not os.path.exists(src):
            continue
        dst = os.path.join(extras_target(), name)
        if os.path.isdir(src):
            shutil.copytree(src, dst, dirs_exist_ok=True)
        else:
            shutil.copy2(src, dst)
        copied.append(name)
    return copied


def selftest() -> None:
    """Starts the built program in a mode that opens no window on screen and checks that everything inside works."""
    with tempfile.TemporaryDirectory() as tmp:
        out = os.path.join(tmp, "selftest.txt")
        env = dict(os.environ, QT_QPA_PLATFORM="offscreen")
        subprocess.run([executable(), "--selftest", out], env=env, timeout=600)
        text = open(out, encoding="utf-8").read() if os.path.isfile(out) else "no result file (the program did not start)"
    print("Self-test:", text.strip())
    if not text.startswith("OK"):
        raise SystemExit("The built program failed its self-test.")


def archive() -> str:
    if PLATFORM == "linux":
        path = os.path.join(DIST, ARCHIVE_NAME["linux"])
        with tarfile.open(path, "w:gz") as tar:
            tar.add(os.path.join(DIST, "FungusApp"), arcname="FungusApp")
        return path
    path = os.path.join(DIST, ARCHIVE_NAME[PLATFORM])
    if PLATFORM == "macos":                                       # ditto keeps the links and permissions inside a .app
        subprocess.check_call(["ditto", "-c", "-k", "--keepParent", os.path.join(DIST, "FungusApp"), path])
        return path
    with zipfile.ZipFile(path, "w", zipfile.ZIP_DEFLATED) as zf:
        base = os.path.join(DIST, "FungusApp")
        for folder, _dirs, files in os.walk(base):
            for f in files:
                full = os.path.join(folder, f)
                zf.write(full, os.path.join("FungusApp", os.path.relpath(full, base)))
    return path


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--no-check", action="store_true", help="skip the self-test of the built program")
    args = ap.parse_args()
    pyinstaller()
    print("Copied next to the program:", ", ".join(copy_extras()) or "nothing (no calibration file or trained_model)")
    if not args.no_check:
        selftest()
    path = archive()
    print(f"Done: {path}  ({os.path.getsize(path) / 2 ** 20:.0f} MB)")


if __name__ == "__main__":
    main()
