"""The structure that keeps each program separate (so each can become its own executable):

    apps/<program>/   imports only from fungus/ - never from another program
    fungus/           imports nothing from apps/, and its parts only from the parts below them:

        utils            (nothing)
        core             utils                      no windows, no PyTorch
        ml               core, utils                running a model; no training code
        train            ml, core, utils
        sam              core, utils
        ui               core, utils
        workers          core, utils
"""
import ast
import os
import subprocess
import sys

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))

ALLOWED = {
    "utils": set(),
    "core": {"utils"},
    "ml": {"core", "utils"},
    "train": {"ml", "core", "utils"},
    "sam": {"core", "utils"},
    "ui": {"core", "utils"},
    "workers": {"core", "utils"},
}
NO_QT = {"core", "ml", "train", "sam", "utils"}          # (utils.settings is the one small exception, listed below)
APP_MAY_USE = {
    "fungus_app": {"core", "ml", "ui", "utils", "workers"},                       # no training code, no SAM
    "area_measure": {"core", "sam", "ui", "utils", "workers"},
    "training_studio": {"core", "ml", "train", "ui", "utils"},
}


def py_files(folder):
    for base, _dirs, files in os.walk(os.path.join(ROOT, folder)):
        if "__pycache__" in base:
            continue
        for name in files:
            if name.endswith(".py"):
                yield os.path.join(base, name)


def imports_of(path):
    """Every module the file imports (also inside functions), as dotted names."""
    found = []
    for node in ast.walk(ast.parse(open(path, encoding="utf-8").read())):
        if isinstance(node, ast.Import):
            found += [a.name for a in node.names]
        elif isinstance(node, ast.ImportFrom) and node.module and node.level == 0:
            found.append(node.module)
            found += [f"{node.module}.{a.name}" for a in node.names]
    return found


def parts_used(path, prefix="fungus."):
    return {m.split(".")[1] for m in imports_of(path) if m.startswith(prefix) and m.count(".") >= 1 and
            m.split(".")[1] in ALLOWED}


def test_the_shared_package_never_imports_a_program():
    for path in py_files("fungus"):
        bad = [m for m in imports_of(path) if m == "apps" or m.startswith("apps.")]
        assert not bad, f"{os.path.relpath(path, ROOT)} imports {bad}"


def test_each_part_of_the_shared_package_imports_only_from_the_parts_below_it():
    for path in py_files("fungus"):
        rel = os.path.relpath(path, ROOT).split(os.sep)
        if len(rel) < 3:
            continue                                                  # fungus/__init__.py
        part = rel[1]
        used = parts_used(path) - {part}
        assert used <= ALLOWED[part], f"{os.path.relpath(path, ROOT)} ({part}) imports {sorted(used - ALLOWED[part])}"


def test_core_ml_train_sam_have_no_windows():
    for part in NO_QT:
        for path in py_files(os.path.join("fungus", part)):
            if path.endswith(os.path.join("utils", "settings.py")):
                continue
            bad = [m for m in imports_of(path) if m.split(".")[0] in ("PyQt5", "PyQt6", "PySide2", "PySide6")]
            assert not bad, f"{os.path.relpath(path, ROOT)} imports {bad}"


def test_core_does_not_need_pytorch():
    for path in py_files(os.path.join("fungus", "core")):
        bad = [m for m in imports_of(path) if m.split(".")[0] in ("torch", "torchvision", "sam2")]
        assert not bad, f"{os.path.relpath(path, ROOT)} imports {bad}"


def test_a_program_never_imports_another_program():
    programs = [d for d in os.listdir(os.path.join(ROOT, "apps")) if os.path.isdir(os.path.join(ROOT, "apps", d))
                and not d.startswith("__")]
    assert set(APP_MAY_USE) <= set(programs)
    for program in programs:
        for path in py_files(os.path.join("apps", program)):
            for module in imports_of(path):
                if module.startswith("apps."):
                    assert module.split(".")[1] == program, f"{os.path.relpath(path, ROOT)} imports {module}"


def test_each_program_uses_only_the_parts_it_needs():
    for program, allowed in APP_MAY_USE.items():
        for path in py_files(os.path.join("apps", program)):
            used = parts_used(path)
            assert used <= allowed, f"{os.path.relpath(path, ROOT)} imports fungus.{sorted(used - allowed)}"


def test_the_fungus_app_loads_without_the_training_code_or_sam():
    code = ("import sys; import apps.fungus_app.main; "
            "bad = [m for m in sys.modules if m.startswith(('fungus.train', 'fungus.sam', 'apps.area_measure', "
            "'apps.training_studio', 'matplotlib'))]; print('ok' if not bad else bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip() == "ok", out.stdout + out.stderr


def test_the_measuring_program_loads_without_the_training_code():
    code = ("import sys; import apps.area_measure.main; "
            "bad = [m for m in sys.modules if m.startswith(('fungus.train', 'fungus.ml', 'apps.fungus_app', "
            "'apps.training_studio'))]; print('ok' if not bad else bad)")
    out = subprocess.run([sys.executable, "-c", code], cwd=ROOT, capture_output=True, text=True,
                         env={**os.environ, "QT_QPA_PLATFORM": "offscreen"})
    assert out.stdout.strip() == "ok", out.stdout + out.stderr
