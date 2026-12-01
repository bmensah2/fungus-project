# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller recipe for the Fungus App (a folder with the program in it; on macOS a .app).

Build it with   python packaging/build_fungus_app.py   (see packaging/README.md).  Do not run it from another folder
by hand unless you know PyInstaller: the build script also copies the calibration file and the trained_model folder next
to the program and makes the archive."""
import os
import sys

ROOT = os.path.abspath(os.path.join(SPECPATH, ".."))
# One ready-made icon file per system (PyInstaller would need Pillow to convert the PNG, and a build machine may not have it).
ICON = os.path.join(SPECPATH, "icon.ico" if sys.platform.startswith("win") else
                    "icon.icns" if sys.platform == "darwin" else "icon.png")

# What the Fungus App never needs (training code, SAM, plots): left out to keep the download smaller.
EXCLUDES = ["matplotlib", "tkinter", "sam2", "IPython", "jupyter", "notebook", "pytest", "pkg_resources", "setuptools", "jaraco", "torchvision",
            "torch.utils.tensorboard", "tensorboard", "caffe2", "torchaudio", "scipy", "pandas"]

a = Analysis(
    [os.path.join(SPECPATH, "run_fungus_app.py")],
    pathex=[ROOT],
    binaries=[],
    datas=[],
    hiddenimports=[],
    hookspath=[],
    runtime_hooks=[],
    excludes=EXCLUDES,
    noarchive=False,
)
pyz = PYZ(a.pure)
exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="FungusApp",
    debug=False,
    strip=False,
    upx=False,                                  # UPX makes antivirus tools suspicious and saves little here
    console=False,                              # no black window; problems are written to fungus_app.log
    icon=ICON if os.path.isfile(ICON) else None,
)
coll = COLLECT(exe, a.binaries, a.datas, strip=False, upx=False, name="FungusApp")

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="Fungus App.app",
        icon=ICON if os.path.isfile(ICON) else None,
        bundle_identifier="org.fungusarea.fungusapp",
        info_plist={"CFBundleName": "Fungus App", "CFBundleDisplayName": "Fungus App",
                    "NSHighResolutionCapable": True, "LSMinimumSystemVersion": "11.0"},
    )
