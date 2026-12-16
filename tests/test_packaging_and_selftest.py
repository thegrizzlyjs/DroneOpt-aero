"""Public CLI, bundled resources and single-file packaging contracts."""

import ast
import hashlib
import os
import runpy
import subprocess
import sys
from pathlib import Path

import pytest

from droneopt import __version__, solvers_manager
from droneopt.resources import get_resource_path

ROOT = Path(__file__).resolve().parents[1]


def test_resources(tmp_path, monkeypatch):
    """Check independent roots and prevent missing or escaping asset paths."""
    monkeypatch.chdir(tmp_path)
    assert get_resource_path("config_materiel.json").is_file()
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    sample = tmp_path / "test.svg"
    sample.write_text("<svg/>", encoding="utf-8")
    assert get_resource_path(Path("test.svg")) == sample.resolve()
    with pytest.raises(FileNotFoundError, match="absent"):
        get_resource_path("absent")
    for path in (sample, "../file", r"..\file", "C:/sandbox/file"):
        with pytest.raises(ValueError):
            get_resource_path(path)


def test_selftest_offscreen(tmp_path):
    """Exercise all checks in a fresh interpreter, without external provisioning."""
    env = {
        **os.environ,
        "TMPDIR": str(tmp_path),
        "TEMP": str(tmp_path),
        "TMP": str(tmp_path),
        "DRONEOPT_SELFTEST_BUDGET_S": os.environ.get("DRONEOPT_SELFTEST_BUDGET_S", "20"),
    }
    for key in (
        "DISPLAY",
        "WAYLAND_DISPLAY",
        "QT_QPA_PLATFORM",
        "COV_CORE_SOURCE",
        "COV_CORE_CONFIG",
        "COV_CORE_DATAFILE",
        "COVERAGE_PROCESS_START",
    ):
        env.pop(key, None)
    for flag in ("--version", "--self-test"):
        result = subprocess.run(
            [sys.executable, "-m", "droneopt", flag], cwd=ROOT, env=env, capture_output=True, timeout=60
        )
        output = result.stdout.decode(errors="replace")
        assert result.returncode == 0, (output, result.stderr)
        if flag == "--version":
            assert output.strip() == __version__
        else:
            assert all(s in output for s in ("VLM + BEMT", "STL", "Studio", "SU2", "OpenFOAM", "SELF-TEST OK"))
    assert not list(tmp_path.glob("droneopt-check-*"))


def test_offline_inventory(monkeypatch):
    """Missing native executables do not trigger downloads or external tools."""
    monkeypatch.setattr(solvers_manager, "environment_dirs", lambda: [])
    monkeypatch.setattr(solvers_manager, "installed_dirs", lambda: [])
    monkeypatch.setattr(os, "get_exec_path", lambda: [])
    inventory = solvers_manager.quick_inventory()
    assert set(inventory) == {"SU2", "OpenFOAM"}
    assert not any(probe.ready for probe in inventory.values())


def test_onefile_spec_and_manifest(tmp_path):
    """Import the build script without starting PyInstaller and verify SHA-256."""
    spec = ROOT / "packaging/droneopt.spec"
    calls = [node for node in ast.walk(ast.parse(spec.read_bytes())) if isinstance(node, ast.Call)]
    executables = [node for node in calls if ast.unparse(node.func) == "EXE"]
    assert len(executables) == 1 and not any(ast.unparse(node.func) in {"COLLECT", "BUNDLE"} for node in calls)
    flags = {kw.arg: ast.literal_eval(kw.value) for kw in executables[0].keywords if kw.arg in {"console", "upx"}}
    assert flags == {"console": False, "upx": False}
    script = ROOT / "packaging/build_onefile.py"
    ast.parse(script.read_bytes())
    build = runpy.run_path(str(script))
    binary = tmp_path / "droneopt"
    binary.write_bytes(b"fixture")
    assert build["checksum"](binary) == hashlib.sha256(b"fixture").hexdigest() + "  droneopt\n"


def test_verification_rejects_timeout_and_cleans_workspace(monkeypatch, tmp_path):
    """A failed time budget blocks publication while preserving worker diagnostics."""
    build = runpy.run_path(str(ROOT / "packaging/build_onefile.py"))
    workspaces = []

    def launch(args, *, cwd, env, **kwargs):
        """Simulate a slow self-test and successful version and worker commands."""
        assert "PYTHONPATH" not in env and "VIRTUAL_ENV" not in env
        assert cwd != ROOT and Path(env["HOME"]) == cwd
        workspaces.append(cwd)
        if args[1] == "--self-test":
            return subprocess.CompletedProcess(args, 1, "", "Budget de 10 s dépassé")
        if args[1] == "--version":
            return subprocess.CompletedProcess(args, 0, __version__, "")
        assert args[1:3] == ["-m", "droneopt.run"]
        (cwd / "run").mkdir()
        (cwd / "run/history.csv").write_text("valid\n" + "True\n" * 8, encoding="utf-8")
        return subprocess.CompletedProcess(args, 0, "", "")

    monkeypatch.setenv("PYTHONPATH", str(ROOT))
    monkeypatch.setattr(subprocess, "run", launch)
    with pytest.raises(RuntimeError, match="--self-test"):
        build["verify"](tmp_path / "binary")
    assert len(workspaces) == 3 and not workspaces[0].exists()


@pytest.mark.parametrize("module", ["droneopt.desktop", "droneopt.desktop.smoke", "droneopt.geometry_3d"])
def test_deferred_rendering_imports(module):
    """Importing non-rendering entry points must not load a renderer or mesher."""
    command = f"""
import importlib, sys
importlib.import_module({module!r})
loaded = set(sys.modules) & {{"gmsh", "pyvista", "vtkmodules", "pyvistaqt", "droneopt.cfd_runner"}}
assert not loaded, loaded
"""
    subprocess.run([sys.executable, "-c", command], cwd=ROOT, check=True, timeout=60)


def test_native_manifest_cannot_escape_bundle(tmp_path, monkeypatch):
    """No entry outside the application may be opened by the native loader."""
    from droneopt import native_check

    (tmp_path / "native-check.txt").write_text("../outside.so\n", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    monkeypatch.setattr(sys, "platform", "darwin")
    with pytest.raises(ValueError, match="Invalid extension"):
        native_check.check_group(0)
