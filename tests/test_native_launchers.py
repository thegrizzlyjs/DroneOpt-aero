"""Regression tests for the standalone backend and native Studio launchers."""

from __future__ import annotations

import ast
import os
import subprocess
import sys
import tomllib
from pathlib import Path

from packaging.requirements import Requirement
from packaging.utils import canonicalize_name

ROOT = Path(__file__).resolve().parents[1]
LEGACY_IMPORTS = {"stpyvista", "plotly", "bokeh"}


def test_native_imports_ast() -> None:
    """Reject legacy imports anywhere in the application and test suite."""
    violations: list[str] = []
    for directory in ("droneopt", "tests"):
        for path in sorted((ROOT / directory).rglob("*.py")):
            tree = ast.parse(path.read_bytes(), filename=str(path))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    names = [alias.name for alias in node.names]
                elif isinstance(node, ast.ImportFrom) and node.level == 0:
                    names = [node.module or ""]
                else:
                    continue
                violations.extend(
                    f"{path.relative_to(ROOT)}:{node.lineno}: {name}"
                    for name in names
                    if name.startswith("stream") or name.partition(".")[0] in LEGACY_IMPORTS
                )
    assert not violations, "\n".join(violations)


def test_clean_dependency_manifests() -> None:
    """Check all manifest dependency lists and the native runtime requirements."""
    requirements = [
        line
        for raw in (ROOT / "requirements.txt").read_text(encoding="utf-8").splitlines()
        if (line := raw.split("#", 1)[0].strip())
    ]
    manifest = tomllib.loads((ROOT / "pyproject.toml").read_text(encoding="utf-8"))
    project = manifest["project"]
    optional = project["optional-dependencies"]
    for lines in (requirements, project["dependencies"], *optional.values(), *manifest["dependency-groups"].values()):
        names = {canonicalize_name(Requirement(line).name) for line in lines}
        assert not {name for name in names if name.startswith("stream") or name in LEGACY_IMPORTS}

    native = {"pyside6", "pyvistaqt", "pyqtgraph", "pydantic", "pint", "pyyaml"}
    for lines in (requirements, project["dependencies"]):
        parsed: dict[str, Requirement] = {canonicalize_name(req.name): req for req in map(Requirement, lines)}
        assert native <= parsed.keys()
        assert "2.0" in parsed["pydantic"].specifier
        assert "3.0" not in parsed["pydantic"].specifier
    assert {canonicalize_name(Requirement(line).name) for line in optional["pdf"]} & {"pypdf", "pdfplumber"}


def test_headless_backend_and_pyside6_entrypoint(tmp_path: Path) -> None:
    """Evaluate the default design in pure Python and open the real Studio offscreen."""
    evaluation = """
import math
import sys

from droneopt.config import JobConfig
from droneopt.service import evaluate_start_design

result = evaluate_start_design(JobConfig())
assert result["valid"], result
for key in ("CL_cruise", "CD", "mass_kg", "endurance_min"):
    assert math.isfinite(result[key]) and result[key] > 0, (key, result)
assert result["g"].size > 0
assert not any(name.startswith("stream") for name in sys.modules)
assert not {name.partition(".")[0] for name in sys.modules} & {
    "PySide6", "pyvistaqt", "stpyvista", "plotly", "bokeh"
}
"""
    studio = '''
import runpy
import sys

from PySide6.QtWidgets import QApplication

from droneopt.desktop.workspaces import StudioWorkspaceManager

opened_studio = False


def check_visible_studio():
    """Inspect the real window before exiting the event loop."""
    global opened_studio
    assert QApplication.platformName() == "offscreen"
    windows = [window for window in QApplication.topLevelWidgets() if window.isVisible()]
    studio, = [window for window in windows if isinstance(window, StudioWorkspaceManager)]
    assert studio.viewport_studio is not None
    studio.close()
    opened_studio = True
    return 0

QApplication.exec = staticmethod(check_visible_studio)
entrypoint = sys.argv.pop()
try:
    if entrypoint == "droneopt":
        runpy.run_module(entrypoint, run_name="__main__")
    else:
        runpy.run_path(entrypoint, run_name="__main__")
except SystemExit as exc:
    assert exc.code == 0 and opened_studio, (exc.code, opened_studio)
else:
    raise AssertionError("The launcher must exit with the Qt event loop result")
'''
    env = {
        **os.environ,
        "QT_QPA_PLATFORM": "offscreen",
        "DRONEOPT_WORKSPACE_STATE": str(tmp_path / "workspace_state.json"),
        "MPLCONFIGDIR": str(tmp_path / "matplotlib"),
    }
    for args in ([evaluation], [studio, "droneopt"], [studio, "run_desktop.py"]):
        result = subprocess.run(
            [sys.executable, "-c", *args],
            cwd=ROOT,
            env=env,
            capture_output=True,
            text=True,
            timeout=90,
        )
        assert result.returncode == 0, result.stdout + result.stderr
