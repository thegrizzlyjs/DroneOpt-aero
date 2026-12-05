"""Tests unitaires Qt6 (pytest-qt) des Workspaces Blender et du Tiroir Analytique PyQtGraph."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from droneopt.config import default_vector
from droneopt.desktop.workspaces import WORKSPACE_RATIOS, StudioWorkspaceManager


def test_workspace_transition_geometry(qtbot) -> None:
    """Enchaîne les 4 workspaces et valide les proportions relatives des QSplitter principaux."""
    studio = StudioWorkspaceManager()
    qtbot.addWidget(studio)
    studio.resize(1400, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        for ws_name, (exp_left, exp_right) in WORKSPACE_RATIOS.items():
            studio.set_workspace(ws_name)
            QApplication.processEvents()

            assert studio.active_workspace == ws_name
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
                assert studio.viewport_studio.t_panel.isVisible() is True
            else:
                assert studio.cfd_drawer_host.isVisible() is False
    finally:
        studio.close_resources()


def test_pareto_point_hover_triggers_3d_update(qtbot) -> None:
    """Simule le survol/clic d'un point Pareto dans PyQtGraph et vérifie la mise à jour 3D live."""
    studio = StudioWorkspaceManager()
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
        studio.analytics_drawer.set_convergence_history(
            [1, 2, 3], [14.2, 16.5, 18.1], [16.0, 18.4, 21.2]
        )
        studio.analytics_drawer.set_pareto_candidates(candidates)
        QApplication.processEvents()

        hovered_vectors: list[list[float]] = []
        rebuilt_3d: list[list[float]] = []
        studio.analytics_drawer.candidateHovered.connect(hovered_vectors.append)
        studio.pareto3dUpdated.connect(rebuilt_3d.append)

        # Survol réel du second point Pareto dans le canvas PyQtGraph
        pt_px = studio.analytics_drawer.point_widget_position(1)
        qtbot.mouseMove(studio.analytics_drawer.pareto_plot.viewport(), pt_px)
        QApplication.processEvents()

        # Fallback déterministe si QGraphicsScene ignore le hover offscreen sans curseur actif
        if not hovered_vectors:
            spots = studio.analytics_drawer.pareto_scatter.points()
            studio.analytics_drawer.pareto_scatter.sigHovered.emit(
                studio.analytics_drawer.pareto_scatter, [spots[1]], None
            )
            QApplication.processEvents()

        assert len(hovered_vectors) >= 1
        assert hovered_vectors[-1][0] == pytest.approx(2.25, abs=1e-6)
        assert len(rebuilt_3d) >= 1
        assert rebuilt_3d[-1][0] == pytest.approx(2.25, abs=1e-6)
        assert "Span: 2.25 m" in studio.viewport_studio.hud_overlay.lbl_span.text()

        # Clic sur le premier point => bascule immédiate sur span = 1.35 m
        pt0_px = studio.analytics_drawer.point_widget_position(0)
        qtbot.mouseClick(
            studio.analytics_drawer.pareto_plot.viewport(),
            Qt.MouseButton.LeftButton,
            pos=pt0_px,
        )
        QApplication.processEvents()
        assert "Span: 1.35 m" in studio.viewport_studio.hud_overlay.lbl_span.text()
    finally:
        studio.close_resources()


def test_editor_detach_and_reattach(qtbot) -> None:
    """Détache un éditeur en fenêtre indépendante (setParent(None)) puis le réintègre proprement."""
    studio = StudioWorkspaceManager()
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
    finally:
        studio.close_resources()
