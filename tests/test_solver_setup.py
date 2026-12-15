"""Hierarchical discovery, cancellation, trusted sources and Studio integration."""

import hashlib
import io
import os
import zipfile
from concurrent.futures import CancelledError
from pathlib import Path
from threading import Event

import pytest

from droneopt import solvers_manager as mgr
from droneopt.cancellation import cancellation_scope
from droneopt.errors import SolverNotFoundError


def test_environment_precedence_and_version(monkeypatch, tmp_path):
    exe = "SU2_CFD.exe" if os.name == "nt" else "SU2_CFD"
    home = tmp_path / "home"
    folder = home / "bin"
    folder.mkdir(parents=True)
    (folder / exe).touch()
    (tmp_path / exe).touch()
    monkeypatch.delenv("SU2_RUN", raising=False)
    monkeypatch.setenv("SU2_HOME", str(home))
    monkeypatch.setenv("PATH", str(tmp_path))
    calls = []

    def command(args):
        calls.append(args)
        return 'SU2 v8.6.0 "Harrier"'

    monkeypatch.setattr(mgr, "_command", command)
    result = mgr.discover("SU2")
    assert result.ready and calls == [[str(folder / exe), "--help"]]
    assert "Harrier" in result.version
    monkeypatch.setattr(mgr, "_command", lambda args: "SU2 v7.5.0" if Path(args[0]).parent == folder else "SU2 v8.6.0")
    assert mgr.discover("SU2").executable == str(tmp_path / exe)


def test_native_foam(monkeypatch, tmp_path):
    for key in ("SU2_RUN", "SU2_HOME", "FOAM_APPBIN"):
        monkeypatch.delenv(key, raising=False)
    monkeypatch.setenv("WM_PROJECT_DIR", str(tmp_path))
    folder = tmp_path / "platforms" / "linux64" / "bin"
    folder.mkdir(parents=True)
    path = folder / ("simpleFoam.exe" if os.name == "nt" else "simpleFoam")
    path.touch()

    def help_output(args):
        assert args == [str(path), "-help"]
        return "Usage: simpleFoam\nOpenFOAM-v2412"

    monkeypatch.setattr(mgr, "_command", help_output)
    assert mgr.discover("OpenFOAM").version == "OpenFOAM-v2412"


def test_invalid_pin_before_network(monkeypatch):
    monkeypatch.setattr(mgr.urllib.request, "urlopen", lambda *a, **k: pytest.fail("unexpected download"))
    with pytest.raises(ValueError, match="approuvée"):
        mgr.provision("SU2", "https://example.invalid", "0" * 64, lambda n: None)


@pytest.mark.parametrize("reason", ["cancel", "invalid"])
def test_failed_stage_never_published(tmp_path, monkeypatch, reason):
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("bin/SU2_CFD" + (".exe" if os.name == "nt" else ""), b"fixture")
    url = "https://example.invalid/fixture.zip"
    digest = hashlib.sha256(data.getvalue()).hexdigest()
    data.seek(0)
    data.headers = {}
    data.geturl = lambda: url
    monkeypatch.setattr(mgr, "ROOT", tmp_path)
    monkeypatch.setattr(mgr.urllib.request, "urlopen", lambda *a, **kw: data)
    monkeypatch.setattr(mgr, "probe_native", lambda *a: mgr.Probe("SU2", error="incompatible"))
    stop = Event()

    def progress(n):
        if reason == "cancel":
            stop.set()

    with pytest.raises(CancelledError if reason == "cancel" else SolverNotFoundError), cancellation_scope(stop):
        mgr.install("SU2", url, digest, progress, validate=True)
    assert not list(tmp_path.iterdir())


def test_studio_missing_then_verified(qtbot, monkeypatch):
    from PySide6.QtWidgets import QWidget

    from droneopt.desktop.dialogs import solver_setup_dialog as ui
    from droneopt.desktop.workspaces import StudioWorkspaceManager

    studio = StudioWorkspaceManager(viewport=QWidget(), auto_persist_state=False, auto_eval_vlm_on_start=False)
    qtbot.addWidget(studio)
    dialog = studio.cfd_drawer.setup_dialog
    monkeypatch.setattr(ui, "register", lambda result: None)
    monkeypatch.setattr(ui, "discover", lambda key: mgr.Probe(key, error="absent"))
    studio.check_solvers()
    qtbot.waitUntil(dialog.isVisible)
    assert dialog.isModal() and dialog.url.isReadOnly() and dialog.digest.isReadOnly()
    dialog.reject()
    assert "VLM" in studio.cfd_drawer.solver_indicator.text()
    assert not studio.cfd_drawer.btn_launch_batch.isEnabled()
    monkeypatch.setattr(
        ui,
        "discover",
        lambda key: (
            mgr.Probe(key, "/bin/SU2_CFD", "SU2 v8.6.0", "natif") if key == "SU2" else mgr.Probe(key, error="absent")
        ),
    )
    studio.check_solvers()
    qtbot.waitUntil(lambda: dialog.worker is None)
    assert studio.cfd_drawer.btn_launch_batch.isEnabled()
    assert studio.properties_editor.combo_cfd_solver.currentText() == "su2"
    assert not dialog.isVisible()


def test_docker_log_and_probe(monkeypatch):
    commands = []

    class Process:
        stdout = ("layer: downloading\n", "digest: confirmed\n")

        def __enter__(self):
            return self

        def __exit__(self, *args):
            pass

        def wait(self, timeout):
            return 0

        def poll(self):
            return 0

    def start(args, **kwargs):
        commands.append(args)
        return Process()

    def probe(args, timeout):
        commands.append(args)
        return "Usage: simpleFoam\nOpenFOAM-v2412"

    monkeypatch.setattr(mgr.shutil, "which", lambda name: "/docker")
    monkeypatch.setattr(mgr.subprocess, "Popen", start)
    monkeypatch.setattr(mgr, "_command", probe)
    messages = []
    progress = []
    result = mgr.setup("OpenFOAM", progress.append, messages.append)
    assert result.ready and result.backend == "Docker"
    assert commands[0] == ["/docker", "pull", mgr.FOAM_IMAGE]
    assert mgr.FOAM_IMAGE in commands[1] and "--pull=never" in commands[1]
    assert "layer: downloading" in messages and progress[-1] == 100


def test_wsl_ubuntu2_selection(monkeypatch):
    monkeypatch.setattr(mgr.sys, "platform", "win32")
    monkeypatch.setattr(mgr.os, "get_exec_path", lambda: [])
    for source in ("environment_dirs", "installed_dirs", "system_dirs", "default_standard_binary_dirs", "_packages"):
        monkeypatch.setattr(mgr, source, lambda *a: [])
    monkeypatch.setattr(mgr.shutil, "which", lambda name: "wsl.exe")

    def command(args, *a):
        if "--list" in args:
            return "* Debian Running 2\n  Ubuntu-20.04 Stopped 1\n Ubuntu-24.04 Running 2"
        assert args[1:3] == ["-d", "Ubuntu-24.04"]
        return "Usage: simpleFoam\nOpenFOAM-v2412"

    monkeypatch.setattr(mgr, "_command", command)
    result = mgr.discover("OpenFOAM")
    assert result.ready and result.distribution == "Ubuntu-24.04"


def test_registration_scoped_to_session(tmp_path, monkeypatch):
    from droneopt.cfd_runner import detect_cfd_solvers

    monkeypatch.setenv("PATH", str(tmp_path))
    monkeypatch.delenv("SU2_RUN", raising=False)
    folder = tmp_path / "verified"
    folder.mkdir()
    exe = folder / ("SU2_CFD.exe" if os.name == "nt" else "SU2_CFD")
    exe.touch(mode=0o755)
    result = mgr.Probe("SU2", str(exe), "SU2 v8.6.0", "natif")
    mgr.register(result)
    mgr.register(result)
    assert os.environ["SU2_RUN"] == str(folder)
    assert os.get_exec_path().count(str(folder)) == 1
    assert Path(detect_cfd_solvers().su2_cfd) == exe


def test_cancel_dialog_discards_late_probe(qtbot, monkeypatch):
    from PySide6.QtWidgets import QWidget

    from droneopt.desktop.dialogs import solver_setup_dialog as ui

    parent = QWidget()
    qtbot.addWidget(parent)
    dialog = ui.SolverSetupDialog(parent)
    entered, release = Event(), Event()

    def probe(key):
        entered.set()
        release.wait(2)
        return mgr.Probe(key, "/late", "SU2 v8.6.0", "natif")

    monkeypatch.setattr(ui, "discover", probe)
    dialog.refresh(prompt=True)
    qtbot.waitUntil(entered.is_set)
    dialog.reject()
    release.set()
    qtbot.waitUntil(lambda: dialog.worker is None)
    assert not dialog.inventory and not dialog.isVisible()
