"""Tests d'homologation finale : persistance JSON workspace_state, portabilité OS et repli d'usine."""
from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from droneopt.config import Algo, JobConfig
from droneopt.desktop.platform_graphics import (
    configure_qt_platform_graphics,
    detect_platform_graphics_profile,
    graphics_profile_summary,
    platform_font_family,
)
from droneopt.desktop.theme_blender import build_blender_stylesheet
from droneopt.desktop.workspace_state import (
    DEFAULT_SHORTCUTS,
    MAX_RECENT_PROJECTS,
    SCHEMA_VERSION,
    WorkspaceState,
    default_workspace_state_path,
    load_workspace_state,
    save_workspace_state,
)
from droneopt.desktop.workspaces import StudioWorkspaceManager


class _PersistenceViewportStub(QWidget):
    """Duck-typed viewport stub tracking T/N panel visibility, widths, shading, and CFD field."""

    probePointSelected = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.shading_mode: str = "Solid Clay"
        self.active_cfd_field: str = "Cp"
        self.t_panel_visible: bool = True
        self.n_panel_visible: bool = False
        self.t_panel = QFrame(self)
        self.t_panel.setFixedWidth(42)
        self.t_panel.setVisible(True)
        self.n_panel = QFrame(self)
        self.n_panel.setFixedWidth(220)
        self.n_panel.setVisible(False)

    def set_shading_mode(self, mode: str) -> None:
        self.shading_mode = mode

    def update_hud_metrics(self, metrics: dict[str, Any]) -> None:
        self.last_hud_metrics = dict(metrics)

    def set_cfd_scalar_field(self, field_name: str) -> str:
        self.active_cfd_field = field_name
        return field_name

    def toggle_t_panel(self) -> None:
        self.t_panel_visible = not self.t_panel_visible
        self.t_panel.setVisible(self.t_panel_visible)

    def toggle_n_panel(self) -> None:
        self.n_panel_visible = not self.n_panel_visible
        self.n_panel.setVisible(self.n_panel_visible)


def test_workspace_state_roundtrip_persistence(qtbot, tmp_path: Path) -> None:
    """Sérialise à la fermeture puis restaure splitters, T/N panels, ombrage, raccourcis et MRU."""
    state_file = tmp_path / "config" / "workspace_state.json"

    vp1 = _PersistenceViewportStub()
    studio1 = StudioWorkspaceManager(viewport=vp1, state_path=state_file)
    qtbot.addWidget(studio1)
    studio1.resize(1320, 820)
    studio1.show()
    qtbot.waitExposed(studio1)

    assert studio1.used_state_fallback is False
    studio1.set_workspace("Modeling")
    QApplication.processEvents()

    # Personnalisation de l'espace de travail
    studio1.main_splitter.setSizes([720, 600])
    studio1.modeling_right_splitter.setSizes([210, 490])
    vp1.t_panel.setFixedWidth(54)
    vp1.toggle_t_panel()  # Masqué
    vp1.n_panel.setFixedWidth(265)
    vp1.toggle_n_panel()  # Affiché
    vp1.set_shading_mode("X-Ray")
    vp1.set_cfd_scalar_field("Mach")
    studio1.set_custom_shortcut("pie_menu", "Shift+Z")
    studio1.add_recent_project("/tmp/alpha_wing/job.json")
    studio1.add_recent_project("/tmp/beta_wing/job.json")
    QApplication.processEvents()

    # Fermeture => sauvegarde JSON automatique
    studio1.close()
    QApplication.processEvents()
    assert state_file.is_file()

    saved_raw = json.loads(state_file.read_text(encoding="utf-8"))
    assert saved_raw["schema_version"] == SCHEMA_VERSION
    assert saved_raw["active_workspace"] == "Modeling"
    assert saved_raw["t_panel_visible"] is False
    assert saved_raw["t_panel_width"] == 54
    assert saved_raw["n_panel_visible"] is True
    assert saved_raw["n_panel_width"] == 265
    assert saved_raw["shading_mode"] == "X-Ray"
    assert saved_raw["cfd_scalar_field"] == "Mach"
    assert saved_raw["custom_shortcuts"]["pie_menu"] == "Shift+Z"
    assert saved_raw["recent_projects"] == [
        "/tmp/beta_wing/job.json",
        "/tmp/alpha_wing/job.json",
    ]

    # Réouverture => restauration intégrale
    vp2 = _PersistenceViewportStub()
    studio2 = StudioWorkspaceManager(viewport=vp2, state_path=state_file)
    qtbot.addWidget(studio2)
    studio2.show()
    qtbot.waitExposed(studio2)
    try:
        assert studio2.used_state_fallback is False
        assert studio2.active_workspace == "Modeling"
        assert studio2.width() == 1320
        assert studio2.height() == 820
        assert vp2.t_panel_visible is False
        assert vp2.t_panel.isVisible() is False
        assert vp2.t_panel.maximumWidth() == 54
        assert vp2.n_panel_visible is True
        assert vp2.n_panel.isVisible() is True
        assert vp2.n_panel.maximumWidth() == 265
        assert vp2.shading_mode == "X-Ray"
        assert vp2.active_cfd_field == "Mach"
        assert studio2.top_bar.shading_buttons["X-Ray"].isChecked() is True
        assert studio2.custom_shortcuts["pie_menu"] == "Shift+Z"
        assert studio2.recent_projects == [
            "/tmp/beta_wing/job.json",
            "/tmp/alpha_wing/job.json",
        ]

        restored_sizes = studio2.main_splitter.sizes()
        assert restored_sizes[0] == pytest.approx(720, abs=20)
        assert restored_sizes[1] == pytest.approx(600, abs=20)
    finally:
        studio2.close_resources()


def test_workspace_state_corrupt_and_incompatible_fallback(qtbot, tmp_path: Path) -> None:
    """Vérifie le repli robuste vers les réglages d'usine sur JSON corrompu ou schéma incompatible."""
    # 1. JSON syntaxiquement invalide
    corrupt_path = tmp_path / "corrupt.json"
    corrupt_path.write_text("{invalid json:::", encoding="utf-8")
    state_corrupt, fb_corrupt = load_workspace_state(corrupt_path)
    assert fb_corrupt is True
    assert state_corrupt == WorkspaceState.factory_defaults()

    # 2. Racine JSON non-dictionnaire
    list_path = tmp_path / "list_root.json"
    list_path.write_text("[1, 2, 3]", encoding="utf-8")
    state_list, fb_list = load_workspace_state(list_path)
    assert fb_list is True
    assert state_list == WorkspaceState.factory_defaults()

    # 3. Version de schéma incompatible
    incompat_path = tmp_path / "incompat.json"
    incompat_path.write_text(
        json.dumps({"schema_version": 999, "active_workspace": "CFD Tunnel"}),
        encoding="utf-8",
    )
    state_incompat, fb_incompat = load_workspace_state(incompat_path)
    assert fb_incompat is True
    assert state_incompat == WorkspaceState.factory_defaults()

    # 4. Version booléenne piégeuse (isinstance(True, int) == True en Python)
    bool_ver_path = tmp_path / "bool_ver.json"
    bool_ver_path.write_text(json.dumps({"schema_version": True}), encoding="utf-8")
    state_bool, fb_bool = load_workspace_state(bool_ver_path)
    assert fb_bool is True
    assert state_bool == WorkspaceState.factory_defaults()

    # 5. Chemin pointant vers un répertoire
    dir_path = tmp_path / "not_a_file"
    dir_path.mkdir()
    state_dir, fb_dir = load_workspace_state(dir_path)
    assert fb_dir is True
    assert state_dir == WorkspaceState.factory_defaults()

    # 6. Champs corrompus dans un schéma v1 => assainissement borné sans exception
    dirty = {
        "schema_version": SCHEMA_VERSION,
        "active_workspace": "UnknownRoom",
        "window_size": [100, 100],
        "splitters": {"main_splitter": [-5, 0]},
        "t_panel_width": 9999,
        "n_panel_width": 10,
        "shading_mode": "UnknownShader",
        "recent_projects": [f"proj_{i}.json" for i in range(25)] + ["proj_0.json"],
    }
    sanitized, fb_san = WorkspaceState.from_dict(dirty)
    assert fb_san is False
    assert sanitized.active_workspace == "Modeling"
    assert sanitized.window_size == (900, 560)
    assert sanitized.splitters["main_splitter"] == [980, 420]
    assert sanitized.t_panel_width == 120
    assert sanitized.n_panel_width == 140
    assert sanitized.shading_mode == "Solid Clay"
    assert len(sanitized.recent_projects) == MAX_RECENT_PROJECTS

    # 7. Intégration dans StudioWorkspaceManager avec fichier corrompu
    vp = _PersistenceViewportStub()
    studio = StudioWorkspaceManager(viewport=vp, state_path=corrupt_path)
    qtbot.addWidget(studio)
    try:
        assert studio.used_state_fallback is True
        assert studio.active_workspace == "Modeling"
        assert vp.shading_mode == "Solid Clay"
        assert studio.custom_shortcuts == DEFAULT_SHORTCUTS
    finally:
        studio.close_resources()


def test_cross_platform_graphics_profiles_macos_linux_windows() -> None:
    """Valide les profils natifs macOS Metal/Retina, Linux X11/Wayland/Offscreen et Windows WGL."""
    # 1. macOS Metal + Cocoa + Retina HiDPI
    mac = detect_platform_graphics_profile(platform_name="darwin", env={})
    assert mac.display_server == "metal_cocoa"
    assert mac.vtk_pipeline == "vtkCocoaRenderWindow"
    assert mac.qt_platform == "cocoa"
    assert mac.hidpi_enabled is True
    assert mac.env_overrides["QT_MAC_WANTS_LAYER"] == "1"
    assert mac.render_backend is not None and "Metal" in mac.render_backend.gpu_backend

    # 2. Linux X11
    linux_x11 = detect_platform_graphics_profile(platform_name="linux", env={"DISPLAY": ":0"})
    assert linux_x11.display_server == "x11"
    assert linux_x11.qt_platform == "xcb"
    assert linux_x11.vtk_pipeline == "vtkXOpenGLRenderWindow"

    # 3. Linux Wayland
    linux_wl = detect_platform_graphics_profile(
        platform_name="linux",
        env={"WAYLAND_DISPLAY": "wayland-0"},
    )
    assert linux_wl.display_server == "wayland"
    assert linux_wl.qt_platform == "wayland"

    # 4. Linux Headless Offscreen (CI/CD)
    linux_off = detect_platform_graphics_profile(
        platform_name="linux",
        env={"QT_QPA_PLATFORM": "offscreen"},
        find_library_fn=lambda lib: "/usr/lib/libEGL.so" if lib == "EGL" else None,
        which_fn=lambda _b: None,
        nvidia_smi_output="",
    )
    assert linux_off.display_server == "offscreen"
    assert linux_off.qt_platform == "offscreen"
    assert linux_off.vtk_pipeline == "vtkEGLRenderWindow"

    # 5. Windows DirectX/OpenGL WGL + Segoe UI calibrée
    win = detect_platform_graphics_profile(
        platform_name="win32",
        env={},
        nvidia_smi_output="NVIDIA GeForce RTX 5080",
    )
    assert win.display_server == "windows_wgl"
    assert win.vtk_pipeline == "vtkWin32OpenGLRenderWindow"
    assert win.qt_platform == "windows"
    assert win.env_overrides["QT_OPENGL"] == "desktop"
    assert "Segoe UI" in win.font_family
    assert win.font_size_px == 12
    assert "Segoe UI" in platform_font_family("win32")

    qss_win = build_blender_stylesheet(dark_mode=True, platform_name="win32")
    assert '"Segoe UI"' in qss_win
    assert "font-size: 12px;" in qss_win

    # Application non-destructive des variables d'environnement
    mock_env: dict[str, str] = {}
    configured = configure_qt_platform_graphics(
        platform_name="darwin",
        env=mock_env,
        apply_qt_attributes=False,
    )
    assert mock_env["QT_MAC_WANTS_LAYER"] == "1"
    summary: dict[str, Any] = graphics_profile_summary(configured)
    assert summary["vtk_pipeline"] == "vtkCocoaRenderWindow"


def test_workspace_state_default_paths_cross_os(tmp_path: Path) -> None:
    """Vérifie la résolution pathlib.Path de workspace_state.json sur macOS, Linux, Windows et override."""
    mac_path = default_workspace_state_path(platform_name="darwin", env={})
    assert isinstance(mac_path, Path)
    assert mac_path.parts[-3:] == ("Application Support", "droneopt", "workspace_state.json")

    win_path = default_workspace_state_path(
        platform_name="win32",
        env={"APPDATA": str(tmp_path / "AppData" / "Roaming")},
    )
    assert win_path == tmp_path / "AppData" / "Roaming" / "droneopt" / "workspace_state.json"

    linux_path = default_workspace_state_path(
        platform_name="linux",
        env={"XDG_CONFIG_HOME": str(tmp_path / "xdg")},
    )
    assert linux_path == tmp_path / "xdg" / "droneopt" / "workspace_state.json"

    override_path = default_workspace_state_path(
        platform_name="linux",
        env={"DRONEOPT_WORKSPACE_STATE": str(tmp_path / "custom_state.json")},
    )
    assert override_path == tmp_path / "custom_state.json"

    # Sauvegarde atomique directe sans fichier résiduel .tmp
    written = save_workspace_state(WorkspaceState(active_workspace="Optimization"), override_path)
    assert written == override_path
    assert list(tmp_path.glob(".*.tmp")) == []
    loaded, fb = load_workspace_state(override_path)
    assert fb is False
    assert loaded.active_workspace == "Optimization"


def test_real_viewport_studio_state_persistence_and_entrypoint(qtbot, tmp_path: Path) -> None:
    """Vérifie la persistance réelle avec AerodynamicViewportStudio et le point d'entrée run_desktop.py."""
    state_file = tmp_path / "real_studio_state.json"

    studio1 = StudioWorkspaceManager(state_path=state_file)
    qtbot.addWidget(studio1)
    studio1.resize(1280, 800)
    studio1.show()
    qtbot.waitExposed(studio1)

    studio1.set_workspace("Optimization")
    studio1.viewport_studio.set_shading_mode("Wireframe")
    studio1.viewport_studio.toggle_n_panel()  # visible=True
    studio1.add_recent_project("/tmp/mission_real/job.json")
    QApplication.processEvents()
    studio1.close_resources()
    assert state_file.is_file()

    studio2 = StudioWorkspaceManager(state_path=state_file)
    qtbot.addWidget(studio2)
    studio2.show()
    qtbot.waitExposed(studio2)
    try:
        assert studio2.used_state_fallback is False
        assert studio2.active_workspace == "Optimization"
        assert studio2.viewport_studio.shading_mode == "Wireframe"
        assert studio2.viewport_studio.n_panel.isVisible() is True
        assert studio2.recent_projects == ["/tmp/mission_real/job.json"]
    finally:
        studio2.close_resources()

    import run_desktop

    assert callable(run_desktop.main)


def test_studio_solver_launch_buttons_and_vlm_nsga2_cfd_wiring(qtbot, tmp_path: Path) -> None:
    """Vérifie la présence et le câblage réel des boutons VLM, NSGA-II et CFD dans le Studio."""
    job = JobConfig(algo=Algo(pop_size=4, n_gen=2, n_workers=1, seed=42))
    vp = _PersistenceViewportStub()
    vp.last_hud_metrics = {}
    studio = StudioWorkspaceManager(job=job, viewport=vp)
    qtbot.addWidget(studio)
    studio.resize(1360, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # 1. Bouton permanent dans la TopBar + onglet Solveurs de PropertiesEditor
        assert studio.top_bar.height() == 32
        assert studio.top_bar.btn_run_solver.isVisible() is True
        assert "Lancer" in studio.top_bar.btn_run_solver.text()

        studio.properties_editor.set_active_tab("solvers")
        QApplication.processEvents()
        assert studio.properties_editor.btn_eval_vlm.isVisible() is True
        assert studio.properties_editor.btn_run_nsga2.isVisible() is True
        assert studio.properties_editor.btn_run_cfd.isVisible() is True

        # 2. Évaluation VLM asynchrone via bouton PropertiesEditor
        vlm_events: list[dict[str, Any]] = []
        studio.vlmEvaluated.connect(vlm_events.append)
        studio.properties_editor.btn_eval_vlm.click()
        qtbot.waitUntil(lambda: len(vlm_events) >= 1, timeout=15000)
        QApplication.processEvents()
        assert len(vlm_events) == 1
        assert vlm_events[0]["valid"] is True
        assert vlm_events[0]["finesse"] > 0.0
        assert vp.last_hud_metrics.get("CL_cruise") == pytest.approx(vlm_events[0]["CL_cruise"])

        # 3. Bascule vers Optimization => barre solveur dans AnalyticsDrawer + exécution NSGA-II réelle
        studio.set_workspace("Optimization")
        QApplication.processEvents()
        assert studio.analytics_drawer.btn_run_nsga2.isVisible() is True
        assert studio.analytics_drawer.btn_stop_nsga2.isVisible() is True
        assert studio.analytics_drawer.btn_stop_nsga2.isEnabled() is False

        states: list[str] = []
        studio.solverStateChanged.connect(states.append)
        run_dir = tmp_path / "studio_nsga_run"
        worker = studio.start_nsga2_optimization(output_dir=run_dir)
        assert worker is not None
        assert studio.analytics_drawer.btn_run_nsga2.isEnabled() is False
        assert studio.analytics_drawer.btn_stop_nsga2.isEnabled() is True
        assert "Arrêter" in studio.top_bar.btn_run_solver.text()

        qtbot.waitUntil(lambda: studio._solver_state != "RUNNING", timeout=30000)
        QApplication.processEvents()
        assert studio._solver_state == "CONVERGED"
        assert "Lancer" in studio.top_bar.btn_run_solver.text()
        assert (run_dir / "history.csv").is_file()
        assert studio.timeline_editor.history_count >= 1
        assert len(studio.analytics_drawer.pareto_scatter.points()) >= 1
        assert str(run_dir / "job.json") in studio.recent_projects

        # 4. Vérification du déclenchement arrêt propre (sans lancer de pool supplémentaire)
        stop_dir = tmp_path / "studio_stop_test"
        studio.start_nsga2_optimization(output_dir=stop_dir, launch_worker=False)
        studio.analytics_drawer.btn_stop_nsga2.click()
        QApplication.processEvents()
        assert (stop_dir / "STOP").is_file()
        assert studio._solver_state == "STOPPED"

        # 5. Workspace CFD Tunnel => bouton d'audit Top N visible et actif
        studio.launch_cfd_audit(launch_worker=False)
        QApplication.processEvents()
        assert studio.active_workspace == "CFD Tunnel"
        assert studio.cfd_drawer.btn_launch_batch.isVisible() is True
        assert studio.cfd_drawer.table.rowCount() >= 1
        assert states[0] == "RUNNING"
    finally:
        studio.close_resources()

