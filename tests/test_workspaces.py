"""Tests unitaires Qt6 (pytest-qt) des Workspaces Studio et du Tiroir Analytique PyQtGraph."""

from __future__ import annotations

import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtCore import QEvent, QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from droneopt.config import default_vector
from droneopt.desktop.editors.analytics_drawer import AnalyticsDrawer
from droneopt.desktop.workspaces import WORKSPACE_RATIOS, StudioWorkspaceManager


class StubAerodynamicViewportStudio(QWidget):
    """Lightweight Qt stub implementing Agent A's frozen AerodynamicViewportStudio contract."""

    probePointSelected = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("StubAerodynamicViewportStudio")
        self.shading_mode: str = "Solid Clay"
        self.shading_calls: list[str] = []
        self.aligned_axes: list[str] = []
        self.hud_metrics_history: list[dict[str, Any]] = []
        self.loaded_candidates: list[dict[str, Any]] = []
        self.t_panel_toggles: int = 0
        self.n_panel_toggles: int = 0
        self.t_panel_visible: bool = False
        self.n_panel_visible: bool = False

        self.t_panel = QFrame(self)
        self.t_panel.setFixedWidth(42)
        self.t_panel.setVisible(False)
        self.n_panel = QFrame(self)
        self.n_panel.setFixedWidth(220)
        self.n_panel.setVisible(False)

    def set_shading_mode(self, mode: str) -> None:
        self.shading_mode = mode
        self.shading_calls.append(mode)

    def toggle_t_panel(self) -> None:
        self.t_panel_visible = not self.t_panel_visible
        self.t_panel.setVisible(self.t_panel_visible)
        self.t_panel_toggles += 1

    def toggle_n_panel(self) -> None:
        self.n_panel_visible = not self.n_panel_visible
        self.n_panel.setVisible(self.n_panel_visible)
        self.n_panel_toggles += 1

    def align_view(self, axis: str) -> None:
        self.aligned_axes.append(axis)

    def update_hud_metrics(self, metrics: dict[str, Any]) -> None:
        self.hud_metrics_history.append(dict(metrics))

    def load_candidate_geometry(self, params: dict[str, Any]) -> None:
        self.loaded_candidates.append(dict(params))


class MinimalPureContractViewportStub(QWidget):
    """Strict minimal stub exposing ONLY the frozen contract (no t_panel widget, no close_resources)."""

    probePointSelected = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.shading_mode: str = "Solid Clay"
        self.t_panel_visible: bool = False
        self.n_panel_visible: bool = False
        self.loaded_candidates: list[dict[str, Any]] = []
        self.hud_metrics_history: list[dict[str, Any]] = []

    def set_shading_mode(self, mode: str) -> None:
        self.shading_mode = mode

    def toggle_t_panel(self) -> None:
        self.t_panel_visible = not self.t_panel_visible

    def toggle_n_panel(self) -> None:
        self.n_panel_visible = not self.n_panel_visible

    def align_view(self, axis: str) -> None:
        del axis

    def update_hud_metrics(self, metrics: dict[str, Any]) -> None:
        self.hud_metrics_history.append(dict(metrics))

    def load_candidate_geometry(self, params: dict[str, Any]) -> None:
        self.loaded_candidates.append(dict(params))


class LegacyUpdateFromVectorStub(QWidget):
    """Stub mimicking legacy Viewport3DStudio without load_candidate_geometry."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.vector_calls: list[tuple[list[float], dict[str, Any] | None]] = []

    def update_from_vector(
        self,
        vector: list[float],
        job: Any = None,
        *,
        metrics: dict[str, Any] | None = None,
    ) -> None:
        del job
        self.vector_calls.append((list(vector), dict(metrics) if metrics is not None else None))


def test_workspace_transition_geometry(qtbot) -> None:
    """Enchaîne les 4 workspaces et valide les proportions relatives des QSplitter principaux."""
    stub_vp = StubAerodynamicViewportStudio()
    studio = StudioWorkspaceManager(viewport=stub_vp)
    qtbot.addWidget(studio)
    studio.resize(1400, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # Vérifie la TopBar unifiée 32 px (titre, statut CPU/RAM, 4 boutons workspace)
        assert studio.top_bar.height() == 32
        assert "droneopt" in studio.top_bar.lbl_project_title.text().lower()
        assert "CPU:" in studio.top_bar.lbl_system_status.text()
        assert "RAM:" in studio.top_bar.lbl_system_status.text()
        assert set(studio.top_bar.workspace_buttons.keys()) == set(WORKSPACE_RATIOS.keys())

        for ws_name, (exp_left, exp_right) in WORKSPACE_RATIOS.items():
            studio.set_workspace(ws_name)
            QApplication.processEvents()

            assert studio.active_workspace == ws_name
            assert studio.top_bar.workspace_buttons[ws_name].isChecked() is True
            sizes = studio.main_splitter.sizes()
            total = sum(sizes)
            assert total > 500
            ratio_left = sizes[0] / total
            ratio_right = sizes[1] / total
            assert ratio_left == pytest.approx(exp_left, abs=0.04), (
                f"Workspace {ws_name}: gauche={ratio_left:.3f} vs attendu {exp_left:.2f}"
            )
            assert ratio_right == pytest.approx(exp_right, abs=0.04), (
                f"Workspace {ws_name}: droite={ratio_right:.3f} vs attendu {exp_right:.2f}"
            )

            if ws_name == "CFD Tunnel":
                assert studio.cfd_drawer_host.isVisible() is True
                assert stub_vp.t_panel_visible is True
                assert stub_vp.t_panel.isVisible() is True
                assert stub_vp.t_panel_toggles >= 1
            else:
                assert studio.cfd_drawer_host.isVisible() is False

        # Vérifie le pilotage duck-typed des modes d'ombrage depuis la TopBar
        studio.top_bar.shading_buttons["X-Ray"].click()
        QApplication.processEvents()
        assert stub_vp.shading_mode == "X-Ray"
        assert "X-Ray" in stub_vp.shading_calls
    finally:
        studio.close_resources()


def test_pareto_point_hover_triggers_3d_update(qtbot) -> None:
    """Simule le survol/clic d'un point Pareto dans PyQtGraph et vérifie les signaux dict + MAJ 3D."""
    stub_vp = StubAerodynamicViewportStudio()
    studio = StudioWorkspaceManager(viewport=stub_vp)
    qtbot.addWidget(studio)
    studio.resize(1400, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.set_workspace("Optimization")
        QApplication.processEvents()

        vec_a = [float(v) for v in default_vector("smooth")]
        vec_a[0] = 1.35  # span = 1.35 m
        vec_b = [float(v) for v in default_vector("smooth")]
        vec_b[0] = 2.25  # span = 2.25 m

        candidates = [
            {"id": "#001", "CD": 0.0180, "CL_cruise": 0.410, "mass_kg": 1.85, "x": vec_a},
            {"id": "#002", "CD": 0.0225, "CL_cruise": 0.560, "mass_kg": 2.35, "x": vec_b},
        ]
        studio.analytics_drawer.update_convergence(
            [
                {"gen": 1, "mean_fitness": 14.2, "best_ld": 16.0},
                {"gen": 2, "mean_fitness": 16.5, "best_ld": 18.4},
                {"gen": 3, "mean_fitness": 18.1, "best_ld": 21.2},
            ]
        )
        studio.analytics_drawer.update_pareto_front(candidates)
        QApplication.processEvents()

        hovered_payloads: list[dict[str, Any]] = []
        selected_payloads: list[dict[str, Any]] = []
        triggered_vectors: list[list[float]] = []
        rebuilt_3d: list[dict[str, Any]] = []

        studio.analytics_drawer.candidateHovered.connect(hovered_payloads.append)
        studio.analytics_drawer.candidateSelected.connect(selected_payloads.append)
        studio.analytics_drawer.paretoCandidateTriggered.connect(triggered_vectors.append)
        studio.pareto3dUpdated.connect(rebuilt_3d.append)

        # Survol réel du second point Pareto dans le canvas PyQtGraph
        pt_px = studio.analytics_drawer.point_widget_position(1)
        qtbot.mouseMove(studio.analytics_drawer.pareto_plot.viewport(), pt_px)
        QApplication.processEvents()

        # Fallback déterministe si QGraphicsScene ignore le hover offscreen sans curseur actif
        if not hovered_payloads:
            spots = studio.analytics_drawer.pareto_scatter.points()
            studio.analytics_drawer.pareto_scatter.sigHovered.emit(
                studio.analytics_drawer.pareto_scatter, [spots[1]], None
            )
            QApplication.processEvents()

        assert len(hovered_payloads) >= 1
        hov = hovered_payloads[-1]
        assert isinstance(hov, dict)
        assert hov["id"] == "#002"
        assert hov["CD"] == pytest.approx(0.0225)
        assert hov["CL_cruise"] == pytest.approx(0.560)
        assert isinstance(hov["x"], list) and hov["x"][0] == pytest.approx(2.25, abs=1e-6)

        assert len(triggered_vectors) >= 1
        assert triggered_vectors[-1][0] == pytest.approx(2.25, abs=1e-6)

        assert len(stub_vp.loaded_candidates) >= 1
        assert stub_vp.loaded_candidates[-1]["id"] == "#002"
        assert stub_vp.loaded_candidates[-1]["x"][0] == pytest.approx(2.25, abs=1e-6)
        assert len(rebuilt_3d) >= 1
        assert rebuilt_3d[-1]["x"][0] == pytest.approx(2.25, abs=1e-6)

        # Clic sur le premier point => émission candidateSelected(dict) + MAJ 3D immédiate (span = 1.35 m)
        pt0_px = studio.analytics_drawer.point_widget_position(0)
        qtbot.mouseClick(
            studio.analytics_drawer.pareto_plot.viewport(),
            Qt.MouseButton.LeftButton,
            pos=pt0_px,
        )
        QApplication.processEvents()

        if not selected_payloads:
            spots = studio.analytics_drawer.pareto_scatter.points()
            studio.analytics_drawer.pareto_scatter.sigClicked.emit(
                studio.analytics_drawer.pareto_scatter, [spots[0]], None
            )
            QApplication.processEvents()

        assert len(selected_payloads) >= 1
        sel = selected_payloads[-1]
        assert isinstance(sel, dict)
        assert sel["id"] == "#001"
        assert sel["x"][0] == pytest.approx(1.35, abs=1e-6)
        assert stub_vp.loaded_candidates[-1]["id"] == "#001"
        assert stub_vp.loaded_candidates[-1]["x"][0] == pytest.approx(1.35, abs=1e-6)
    finally:
        studio.close_resources()


def test_editor_detach_and_reattach(qtbot) -> None:
    """Détache un éditeur en fenêtre indépendante (setParent(None)) puis le réintègre proprement."""
    stub_vp = StubAerodynamicViewportStudio()
    studio = StudioWorkspaceManager(viewport=stub_vp)
    qtbot.addWidget(studio)
    studio.resize(1400, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.set_workspace("Optimization")
        QApplication.processEvents()

        drawer = studio.analytics_drawer
        host = studio.analytics_host
        assert drawer.parentWidget() is host
        assert drawer.isWindow() is False

        # Déclenchement par Ctrl + Clic sur l'en-tête du Tiroir Analytique
        hdr_center = drawer.header_frame.rect().center()
        ctrl_press = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(hdr_center),
            QPointF(drawer.header_frame.mapToGlobal(hdr_center)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.ControlModifier,
        )
        QApplication.sendEvent(drawer.header_frame, ctrl_press)
        QApplication.processEvents()

        assert host.is_detached is True
        assert drawer.parentWidget() is None
        assert drawer.isWindow() is True
        assert drawer.isVisible() is True

        # Réintégration contrôlée dans l'arbre hôte
        studio.reattach_editor(drawer)
        QApplication.processEvents()

        assert host.is_detached is False
        assert drawer.parentWidget() is host
        assert drawer.isWindow() is False
        assert drawer.isVisible() is True

        # Vérifie aussi le détachement/réintégration via icône d'un panneau hôte (Outliner)
        studio.set_workspace("Modeling")
        QApplication.processEvents()
        studio.outliner_host.btn_detach.click()
        QApplication.processEvents()
        assert studio.outliner_host.is_detached is True
        assert studio.outliner_editor.parentWidget() is None
        assert studio.outliner_editor.isWindow() is True

        studio.reattach_editor("outliner")
        QApplication.processEvents()
        assert studio.outliner_host.is_detached is False
        assert studio.outliner_editor.parentWidget() is studio.outliner_host
        assert studio.outliner_editor.isWindow() is False
    finally:
        studio.close_resources()


def test_analytics_drawer_contract_methods_and_signals(qtbot) -> None:
    """Valide explicitement update_convergence, update_pareto_front, candidateHovered(dict), candidateSelected(dict)."""
    drawer = AnalyticsDrawer()
    qtbot.addWidget(drawer)
    drawer.resize(700, 600)
    drawer.show()
    qtbot.waitExposed(drawer)

    # 1. update_convergence avec liste de dicts (clés standard et alias flexibles)
    drawer.update_convergence(
        [
            {"gen": 1, "mean_fitness": 12.0, "best_ld": 15.5},
            {"generation": 2, "fitness_mean": 14.5, "best_finesse": 17.8},
            {"iter": 3, "mean": 16.0, "ld": 19.2},
        ]
    )
    gx, gy_mean = drawer.curve_mean_fitness.getData()
    _, gy_ld = drawer.curve_best_ld.getData()
    assert list(gx) == [1.0, 2.0, 3.0]
    assert list(gy_mean) == pytest.approx([12.0, 14.5, 16.0])
    assert list(gy_ld) == pytest.approx([15.5, 17.8, 19.2])

    # 2. update_convergence avec tuples/listes (gen, mean_fitness, best_ld)
    drawer.update_convergence([(10, 18.0, 22.0), [11, 19.5, 24.5]])
    gx, gy_mean = drawer.curve_mean_fitness.getData()
    _, gy_ld = drawer.curve_best_ld.getData()
    assert list(gx) == [10.0, 11.0]
    assert list(gy_mean) == pytest.approx([18.0, 19.5])
    assert list(gy_ld) == pytest.approx([22.0, 24.5])

    # 3. Compatibilité ascendante append_convergence_point & set_convergence_history
    drawer.append_convergence_point(12, 20.0, 25.0)
    gx, _ = drawer.curve_mean_fitness.getData()
    assert list(gx) == [10.0, 11.0, 12.0]

    drawer.update_convergence([])
    gx, _ = drawer.curve_mean_fitness.getData()
    assert gx is None or len(gx) == 0

    # 4. update_pareto_front avec clés courtes + bascule d'axes CD vs CL / Masse vs L/D
    drawer.update_pareto_front(
        [
            {"id": "cand_A", "CD": 0.019, "CL": 0.44, "m_tot": 1.9, "span": 1.75, "chord_root": 0.34},
            {"id": "cand_B", "CD": 0.024, "CL": 0.62, "m_tot": 2.4, "span": 2.10, "chord_root": 0.40},
        ]
    )
    assert len(drawer.pareto_scatter.points()) == 2

    drawer.combo_axes.setCurrentText("Masse vs L/D")
    QApplication.processEvents()
    assert len(drawer.pareto_scatter.points()) == 2
    drawer.combo_axes.setCurrentText("CD vs CL")
    QApplication.processEvents()

    # 5. Vérifie les signaux Qt Signal(dict) avec vecteur ADN "x"
    hovered: list[dict[str, Any]] = []
    selected: list[dict[str, Any]] = []
    drawer.candidateHovered.connect(hovered.append)
    drawer.candidateSelected.connect(selected.append)

    drawer.activate_candidate(0, hover=True)
    drawer.activate_candidate(1, hover=False)

    assert len(hovered) == 1
    assert isinstance(hovered[0], dict)
    assert hovered[0]["id"] == "cand_A"
    assert hovered[0]["x"][0] == pytest.approx(1.75)
    assert hovered[0]["x"][1] == pytest.approx(0.34)

    assert len(selected) == 1
    assert isinstance(selected[0], dict)
    assert selected[0]["id"] == "cand_B"
    assert selected[0]["x"][0] == pytest.approx(2.10)
    assert selected[0]["x"][1] == pytest.approx(0.40)


def test_duck_typed_minimal_viewport_stub_and_legacy_fallback(qtbot) -> None:
    """Vérifie le duck-typing strict (stub contrat minimal sans t_panel widget + fallback update_from_vector)."""
    minimal_vp = MinimalPureContractViewportStub()
    studio = StudioWorkspaceManager(viewport=minimal_vp)
    qtbot.addWidget(studio)
    studio.resize(1280, 800)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        for ws in WORKSPACE_RATIOS:
            studio.set_workspace(ws)
            QApplication.processEvents()
        assert minimal_vp.t_panel_visible is True

        studio.top_bar.shading_buttons["CFD Physics"].click()
        QApplication.processEvents()
        assert minimal_vp.shading_mode == "CFD Physics"

        probes: list[dict[str, Any]] = []
        studio.probePointReceived.connect(probes.append)
        minimal_vp.probePointSelected.emit({"xyz": (0.1, 0.2, 0.0), "Cp": -0.42, "delta": 0.003})
        assert len(probes) == 1
        assert probes[0]["Cp"] == pytest.approx(-0.42)

        vec = [float(v) for v in default_vector("smooth")]
        vec[0] = 1.95
        studio.analytics_drawer.update_pareto_front([{"id": "min_1", "CD": 0.02, "CL": 0.5, "x": vec}])
        studio.analytics_drawer.activate_candidate(0, hover=True)
        assert len(minimal_vp.loaded_candidates) == 1
        assert minimal_vp.loaded_candidates[0]["x"][0] == pytest.approx(1.95)
    finally:
        studio.close_resources()

    # Fallback gracieux sur update_from_vector si load_candidate_geometry est absent
    legacy_vp = LegacyUpdateFromVectorStub()
    legacy_studio = StudioWorkspaceManager(viewport=legacy_vp)
    qtbot.addWidget(legacy_studio)
    try:
        vec = [float(v) for v in default_vector("smooth")]
        vec[0] = 1.88
        legacy_studio.analytics_drawer.update_pareto_front([{"id": "leg_1", "CD": 0.021, "CL": 0.48, "x": vec}])
        legacy_studio.analytics_drawer.activate_candidate(0, hover=False)
        assert len(legacy_vp.vector_calls) == 1
        called_vec, called_metrics = legacy_vp.vector_calls[0]
        assert called_vec[0] == pytest.approx(1.88)
        assert called_metrics is not None and called_metrics["id"] == "leg_1"
    finally:
        legacy_studio.close_resources()


def test_profile_selection_in_studio(qtbot, tmp_path):
    """Both selectors affect only the next worker, with or without a front."""
    from droneopt.config import JobConfig

    viewport = StubAerodynamicViewportStudio()
    studio = StudioWorkspaceManager(viewport=viewport, auto_eval_vlm_on_start=False)
    qtbot.addWidget(studio)
    selector = studio.top_bar.preset_selector
    selector.setCurrentIndex(1)
    selector.textActivated.emit(selector.currentText())
    assert selector.currentText() == "Drone à deux réacteurs intégrés"
    assert studio._job.jet.enabled and not studio._job.propeller.enabled
    original = studio._job.to_dict()
    top = studio.top_bar.profiles
    drawer = studio.analytics_drawer
    loads = len(viewport.loaded_candidates)
    top.buttons["Docile"].click()
    assert drawer.profiles.buttons["Docile"].isChecked()
    assert studio._job.to_dict() == original
    vec = list(default_vector("smooth"))
    front = [{"x": vec, "CD": 0.04, "CL_cruise": 0.4, "v_cruise": speed} for speed in (12, 24)]
    studio._last_pareto_candidates = front
    drawer.update_pareto_front(front)
    index = drawer.active_candidate_index
    for name in ("Autonomie", "Équilibré", "Vitesse"):
        drawer.profiles.buttons[name].click()
        assert top.buttons[name].isChecked()
        assert drawer.active_candidate_index == index
        assert studio._job.to_dict() == original
        assert selector.currentIndex() == 1
        assert len(viewport.loaded_candidates) == loads
    studio.start_nsga2_optimization(output_dir=tmp_path, launch_worker=False)
    top.buttons["Docile"].click()
    snapshot = JobConfig.from_json(str(tmp_path / "job.json"))
    assert snapshot.algo.profile == "Vitesse"
    assert snapshot.jet.lateral_centers == (-0.09, 0.09)
    assert studio._job.to_dict() == original
    studio.close_resources()
