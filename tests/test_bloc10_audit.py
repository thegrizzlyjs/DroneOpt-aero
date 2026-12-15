"""Reproducibility, physical limits, Qt and source audit."""

import ast
import json
from pathlib import Path
from threading import Event

import pytest

from droneopt.aero import dynamic_pressure
from droneopt.desktop.theme_studio import STUDIO_DARK_TOKENS
from droneopt.desktop.workers import WorkerRunnable
from droneopt.desktop.workspace_state import SCHEMA_VERSION, WorkspaceState, load_workspace_state, save_workspace_state
from droneopt.errors import DroneOptPhysicsError
from droneopt.optimizer import run_job
from droneopt.presets import fpv_blended_pusher


def test_source_boundaries():
    for path in (Path(__file__).parents[1] / "droneopt").rglob("*.py"):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.ExceptHandler):
                assert node.type is not None, path
                assert not any(
                    isinstance(n, ast.Name) and n.id in {"BaseException", "Exception"} for n in ast.walk(node.type)
                ), path
            if isinstance(node, ast.ImportFrom):
                assert (node.module or "").split(".")[0] != "streamlit", path
            if isinstance(node, ast.Import):
                assert all(alias.name.split(".")[0] != "streamlit" for alias in node.names), path


def test_seeded_history(tmp_path):
    job = fpv_blended_pusher()
    job.algo.n_workers, job.algo.pop_size, job.algo.n_gen = 1, 4, 2
    for name in ("first", "second"):
        run_job(job, tmp_path / name)
        assert json.loads((tmp_path / name / "progress.json").read_text())["status"] == "done"
        assert set(json.loads((tmp_path / name / "seeds.json").read_text()).values()) == {job.algo.seed}
    assert (tmp_path / "first/history.csv").read_bytes() == (tmp_path / "second/history.csv").read_bytes()


def test_migration(tmp_path):
    state, fallback = WorkspaceState.from_dict(
        {"schema_version": 1, "workspace": "Optimization", "window_size": [1500, 900]}
    )
    assert not fallback and state.schema_version == SCHEMA_VERSION and state.active_workspace == "Optimization"
    target = save_workspace_state(state, tmp_path / "workspace_state.json")
    assert load_workspace_state(target) == (state, False)
    assert list(tmp_path.iterdir()) == [target]


def test_worker_cancel(qtbot):
    called = Event()
    worker = WorkerRunnable(called.set)
    worker.cancel()
    with qtbot.waitSignal(worker.signals.sig_finished):
        worker.run()
    assert not called.is_set()


def test_pressure_domain():
    assert dynamic_pressure(1.2, 10) == pytest.approx(60)
    for v in [0, -1, 1e-12, float("nan"), float("inf")]:
        with pytest.raises(DroneOptPhysicsError):
            dynamic_pressure(1.2, v)


def test_dark_text_contrast():
    def luminance(color):
        channels = [v / 255 for v in bytes.fromhex(color[1:])]
        linear = [v / 12.92 if v <= 0.04045 else ((v + 0.055) / 1.055) ** 2.4 for v in channels]
        return sum(a * b for a, b in zip(linear, (0.2126, 0.7152, 0.0722), strict=True))

    theme = STUDIO_DARK_TOKENS
    for fg in (theme.text_primary, theme.text_secondary, theme.status_ok, theme.status_warn, theme.status_error):
        for bg in ("#303030", "#242424"):
            assert (luminance(fg) + 0.05) / (luminance(bg) + 0.05) >= 4.5, fg


def test_module_import_graph():
    """Reject cycles during module initialization, including relative imports."""
    from graphlib import TopologicalSorter
    from importlib.util import resolve_name

    root = Path(__file__).parents[1]
    files = {
        ".".join(p.relative_to(root).with_suffix("").parts).removesuffix(".__init__"): p
        for p in (root / "droneopt").rglob("*.py")
    }
    graph: dict[str, set[str]] = {}
    for module, path in files.items():
        package = module if path.stem == "__init__" else module.rpartition(".")[0]
        deps = set()
        for node in ast.parse(path.read_text(encoding="utf-8")).body:
            if isinstance(node, ast.Import):
                deps.update(a.name for a in node.names)
            elif isinstance(node, ast.ImportFrom):
                target = resolve_name("." * node.level + (node.module or ""), package)
                if node.level:
                    assert target in files, (path, target)
                deps.add(target)
                deps.update(f"{target}.{a.name}" for a in node.names)
        graph[module] = deps.intersection(files) - {module}
    assert len(list(TopologicalSorter(graph).static_order())) == len(files)


def test_cancel_active_worker(qtbot):
    from PySide6.QtCore import QThreadPool

    started = Event()
    results = []

    def work(cancel_event):
        started.set()
        cancel_event.wait(3)
        return "late"

    worker = WorkerRunnable(work)
    worker.signals.sig_result.connect(results.append)
    with qtbot.waitSignal(worker.signals.sig_finished, timeout=2000):
        QThreadPool.globalInstance().start(worker)
        qtbot.waitUntil(started.is_set, timeout=1000)
        worker.cancel()
    assert not results


def test_cancel_gmsh_child(monkeypatch, tmp_path):
    import subprocess
    import sys
    from concurrent.futures import CancelledError

    from droneopt import geometry_3d
    from droneopt.cancellation import cancellation_scope

    flag = Event()
    launched = []
    real_popen = subprocess.Popen

    def start(args, **kw):
        child = real_popen([sys.executable, "-c", "import time; time.sleep(20)"], **kw)
        launched.append(child)
        flag.set()
        return child

    monkeypatch.setattr(geometry_3d.subprocess, "Popen", start)
    monkeypatch.setattr(geometry_3d.tempfile, "tempdir", str(tmp_path))
    with pytest.raises(CancelledError), cancellation_scope(flag):
        geometry_3d._run_gmsh_subprocess_job({})
    assert launched[0].poll() is not None
    assert not list(tmp_path.iterdir())


def test_step_button_dispatches_off_main_thread(qtbot, monkeypatch, tmp_path):
    from threading import get_ident

    from droneopt.desktop import workspaces

    threads = []
    panel = workspaces.ExportFabPanel(fpv_blended_pusher())
    qtbot.addWidget(panel)
    panel.edit_output_dir.setText(str(tmp_path))

    def export(job, target, **kwargs):
        threads.append(get_ident())
        return target

    monkeypatch.setattr(workspaces, "export_assembly_step", export)
    with qtbot.waitSignal(panel.exportCompleted, timeout=5000):
        panel.btn_export_step.click()
    qtbot.waitUntil(panel.isEnabled)
    assert len(threads) == 1 and threads[0] != get_ident()
    assert panel.last_exported_path == tmp_path / "FPV Blended Pusher.step"
