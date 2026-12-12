"""Tests unitaires Qt6 (pytest-qt) des fondations de l'application desktop native DroneOpt."""

from __future__ import annotations

import ast
import os
import sys
import threading
import time
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).parents[1]))

from PySide6.QtCore import Qt, QThreadPool
from PySide6.QtWidgets import QApplication

from droneopt.desktop.main_window import (
    DRONE_PRESETS,
    DroneOptMainWindow,
    classify_static_margin_status,
)
from droneopt.desktop.tabs import (
    ExportTab,
    OptimizerTab,
    ParetoCfdTab,
    PostProc3DTab,
    ProjectTab,
)
from droneopt.desktop.theme import DARK_PALETTE, LIGHT_PALETTE
from droneopt.desktop.workers import WorkerRunnable


def test_main_window_instantiation(qtbot) -> None:
    """Instancie DroneOptMainWindow headless et vérifie les 5 onglets, le header et les KPI."""
    window = DroneOptMainWindow()
    qtbot.addWidget(window)
    window.show()

    assert window.tab_widget.count() == 5
    expected_tabs = (
        ProjectTab,
        OptimizerTab,
        ParetoCfdTab,
        PostProc3DTab,
        ExportTab,
    )
    for idx, tab_cls in enumerate(expected_tabs):
        assert isinstance(window.tab_widget.widget(idx), tab_cls)

    assert window.header_bar is not None
    assert window.version_badge.text().startswith("v")
    assert window.preset_combo.count() == len(DRONE_PRESETS)
    assert len(window.kpi_badges) == 4
    assert window.badge_solver.value_text == "IDLE"
    assert "cœurs" in window.badge_mpi.value_text
    assert window.wind_tunnel_dock is not None
    assert window.log_dock is not None


def test_theme_toggle(qtbot) -> None:
    """Simule un clic sur le bouton de thème et vérifie le basculement QSS sombre -> clair -> sombre."""
    window = DroneOptMainWindow()
    qtbot.addWidget(window)
    app = QApplication.instance()
    assert isinstance(app, QApplication)

    dark_qss = app.styleSheet()
    assert window.dark_mode is True
    assert app.property("dark_mode") is True
    assert "/* droneopt-theme: dark */" in dark_qss
    assert DARK_PALETTE.bg_window in dark_qss
    assert DARK_PALETTE.bg_surface in dark_qss
    assert DARK_PALETTE.accent in dark_qss

    qtbot.mouseClick(window.theme_toggle_btn, Qt.MouseButton.LeftButton)

    light_qss = app.styleSheet()
    assert window.dark_mode is False
    assert app.property("dark_mode") is False
    assert "/* droneopt-theme: light */" in light_qss
    assert LIGHT_PALETTE.bg_window in light_qss
    assert LIGHT_PALETTE.bg_surface in light_qss
    assert LIGHT_PALETTE.border in light_qss
    assert LIGHT_PALETTE.text_primary in light_qss

    qtbot.mouseClick(window.theme_toggle_btn, Qt.MouseButton.LeftButton)

    assert window.dark_mode is True
    assert "/* droneopt-theme: dark */" in app.styleSheet()


def test_worker_async_execution(qtbot) -> None:
    """Exécute un worker dans QThreadPool et vérifie sig_progress, sig_log, sig_result et sig_error."""
    main_tid = threading.get_ident()
    events: list[tuple[str, object]] = []
    worker_tids: list[int] = []

    def simulated_cfd_task(progress_callback=None, log_callback=None) -> dict[str, object]:
        """Emit progress and logs from a background thread."""
        worker_tids.append(threading.get_ident())
        progress_callback(0.25, "Maillage")
        log_callback("[SU2] Iter 10: Res -3.1")
        time.sleep(0.01)
        progress_callback(1.0, "Terminé")
        log_callback("[SU2] Iter 50: Res -6.2")
        return {"converged": True, "iter": 50}

    pool = QThreadPool()
    worker = WorkerRunnable(simulated_cfd_task)
    worker.signals.sig_progress.connect(lambda fraction, message: events.append(("progress", (fraction, message))))
    worker.signals.sig_log.connect(lambda line: events.append(("log", line)))
    worker.signals.sig_result.connect(lambda payload: events.append(("result", payload)))

    with qtbot.waitSignal(worker.signals.sig_finished, timeout=5000):
        pool.start(worker)

    QApplication.processEvents()

    assert worker_tids and worker_tids[0] != main_tid
    assert events == [
        ("progress", (0.25, "Maillage")),
        ("log", "[SU2] Iter 10: Res -3.1"),
        ("progress", (1.0, "Terminé")),
        ("log", "[SU2] Iter 50: Res -6.2"),
        ("result", {"converged": True, "iter": 50}),
    ]

    # Vérification du routage propre des exceptions via sig_error
    captured_errors: list[tuple[str, str]] = []

    def failing_task() -> None:
        raise RuntimeError("Divergence CFL détectée")

    err_worker = WorkerRunnable(failing_task)
    err_worker.signals.sig_error.connect(lambda msg, tb: captured_errors.append((msg, tb)))
    with qtbot.waitSignal(err_worker.signals.sig_finished, timeout=5000):
        pool.start(err_worker)
    QApplication.processEvents()

    assert len(captured_errors) == 1
    assert "Divergence CFL détectée" in captured_errors[0][0]
    assert "RuntimeError" in captured_errors[0][1]

    # Vérification de l'intégration submit_worker sur DroneOptMainWindow
    window = DroneOptMainWindow()
    qtbot.addWidget(window)
    window.submit_worker(lambda log_callback: (log_callback("[Test] Run OK"), "done")[1])
    qtbot.waitUntil(lambda: window.badge_solver.value_text == "CONVERGED", timeout=5000)
    assert "[Test] Run OK" in window.log_console.toPlainText()


def test_dock_widget_floating(qtbot) -> None:
    """Vérifie le détachement (setFloating(True)) et le rattachement du dock Soufflerie 3D."""
    window = DroneOptMainWindow()
    qtbot.addWidget(window)
    window.show()
    qtbot.waitExposed(window)

    dock = window.wind_tunnel_dock
    assert dock.isFloating() is False

    dock.setFloating(True)
    QApplication.processEvents()
    assert dock.isFloating() is True

    dock.setFloating(False)
    QApplication.processEvents()
    assert dock.isFloating() is False

    # Vérifie également l'action de bascule via le bouton de l'onglet PostProc3DTab
    window.postproc_3d_tab.btn_toggle_detach.click()
    QApplication.processEvents()
    assert dock.isFloating() is True
    window.postproc_3d_tab.btn_toggle_detach.click()
    QApplication.processEvents()
    assert dock.isFloating() is False


def test_kpi_badges_and_preset_reactivity(qtbot) -> None:
    """Vérifie la logique de couleur du badge SM ([3%, 8%]) et la réactivité aux presets."""
    assert classify_static_margin_status(5.0) == "ok"
    assert classify_static_margin_status(3.0) == "ok"
    assert classify_static_margin_status(8.0) == "ok"
    assert classify_static_margin_status(2.4) == "warn"
    assert classify_static_margin_status(10.5) == "warn"
    assert classify_static_margin_status(-1.0) == "error"
    assert classify_static_margin_status(None) == "error"
    assert classify_static_margin_status(float("nan")) == "error"

    window = DroneOptMainWindow()
    qtbot.addWidget(window)

    # Preset par défaut (1.6 m équilibrée) -> SM dans [3%, 8%] => statut ok (vert)
    assert window.badge_sm.status == "ok"
    assert "kg" in window.badge_mass.value_text

    # Bascule vers le preset avec hélice propulsive arrière + double dérive
    prop_idx = window.preset_combo.findText("Propulsion Arrière & Double Dérive (1.5 m)")
    assert prop_idx >= 0
    window.preset_combo.setCurrentIndex(prop_idx)
    QApplication.processEvents()
    assert window.job.propeller.enabled is True
    assert window.job.fins.enabled is True
    assert window.badge_sm.status == "ok"
    assert "Activée" in window.project_tab.lbl_propeller.text()

    # Bascule vers le preset 2.0 m longue endurance (SM hors plage -> warn)
    endurance_idx = window.preset_combo.findText("Longue Endurance (2.0 m)")
    assert endurance_idx >= 0
    window.preset_combo.setCurrentIndex(endurance_idx)
    QApplication.processEvents()
    assert window.badge_sm.status in {"warn", "error"}


def test_architecture_separation_and_portability() -> None:
    """Vérifie l'absence totale de PySide6 dans le backend et d'os.path dans l'UI desktop."""
    root = Path(__file__).parents[1]
    backend_dir = root / "droneopt"
    desktop_dir = backend_dir / "desktop"

    forbidden_ui_pkgs = {"PySide6", "pyvistaqt", "pyqtgraph", "qtawesome"}
    for py_file in sorted(backend_dir.glob("*.py")):
        tree = ast.parse(py_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    assert alias.name.split(".")[0] not in forbidden_ui_pkgs, (
                        f"Import UI interdit dans backend {py_file.name}: {alias.name}"
                    )
            elif isinstance(node, ast.ImportFrom) and node.module:
                assert node.module.split(".")[0] not in forbidden_ui_pkgs, (
                    f"Import UI interdit dans backend {py_file.name}: {node.module}"
                )

    ui_files = [*sorted(desktop_dir.rglob("*.py")), root / "run_desktop.py"]
    for ui_file in ui_files:
        tree = ast.parse(ui_file.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "os.path" for alias in node.names), f"os.path import in {ui_file}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "os.path", f"os.path from-import in {ui_file}"
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr == "path"
            ):
                raise AssertionError(f"os.path usage found in {ui_file}")
