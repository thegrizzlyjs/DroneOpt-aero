"""Tests unitaires Qt6/PyVista du Viewport 3D Studio Blender 4.x, HUD et Pie Menu."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication

from droneopt.desktop.editors import Viewport3DStudio
from droneopt.desktop.widgets import HudOverlayWidget, PieMenuOverlay


def test_shading_modes_execution(qtbot) -> None:
    """Appelle chaque mode (Wireframe, Solid Clay, X-Ray, CFD) et valide les paramètres VTK."""
    studio = Viewport3DStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # 1. Wireframe
        studio.set_shading_mode("Wireframe")
        QApplication.processEvents()
        assert studio.shading_mode == "Wireframe"
        assert studio.main_surface_actor.GetProperty().GetRepresentation() == 1
        assert studio.main_surface_actor.GetProperty().GetOpacity() == pytest.approx(1.0)
        assert studio.main_surface_actor.mapper.scalar_visibility is False

        # 2. Solid Clay
        studio.set_shading_mode("Solid Clay")
        QApplication.processEvents()
        assert studio.shading_mode == "Solid Clay"
        assert studio.main_surface_actor.GetProperty().GetRepresentation() == 2
        assert studio.main_surface_actor.GetProperty().GetOpacity() == pytest.approx(1.0)
        assert studio.main_surface_actor.mapper.scalar_visibility is False
        assert studio.internal_spars_actor.GetVisibility() in (0, False)

        # 3. X-Ray (opacité 30 % + ossature interne visible)
        studio.set_shading_mode("X-Ray")
        QApplication.processEvents()
        assert studio.shading_mode == "X-Ray"
        assert studio.main_surface_actor.GetProperty().GetRepresentation() == 2
        assert studio.main_surface_actor.GetProperty().GetOpacity() == pytest.approx(0.30, abs=1e-6)
        assert bool(studio.internal_spars_actor.GetVisibility()) is True

        # 4. CFD Physics (coloration scalaire active)
        studio.set_shading_mode("CFD Physics")
        QApplication.processEvents()
        assert studio.shading_mode == "CFD Physics"
        assert studio.main_surface_actor.GetProperty().GetRepresentation() == 2
        assert studio.main_surface_actor.GetProperty().GetOpacity() == pytest.approx(1.0)
        assert studio.main_surface_actor.mapper.scalar_visibility is True
    finally:
        studio.close_resources()


def test_toggle_panels_shortcuts(qtbot) -> None:
    """Envoie les raccourcis T et N et vérifie le basculement de visibilité des T/N-Panels."""
    studio = Viewport3DStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        assert studio.t_panel.isVisible() is True
        assert studio.n_panel.isVisible() is True

        # Touche T => masque puis réaffiche T-Panel
        qtbot.keyClick(studio, Qt.Key.Key_T)
        QApplication.processEvents()
        assert studio.t_panel.isVisible() is False

        qtbot.keyClick(studio, Qt.Key.Key_T)
        QApplication.processEvents()
        assert studio.t_panel.isVisible() is True

        # Touche N => masque puis réaffiche N-Panel
        qtbot.keyClick(studio, Qt.Key.Key_N)
        QApplication.processEvents()
        assert studio.n_panel.isVisible() is False

        qtbot.keyClick(studio, Qt.Key.Key_N)
        QApplication.processEvents()
        assert studio.n_panel.isVisible() is True
    finally:
        studio.close_resources()


def test_numpad_view_alignments(qtbot) -> None:
    """Simule les raccourcis 1, 3, 7, 5, '.' et vérifie l'orientation caméra et la projection."""
    studio = Viewport3DStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # Vue de face (+Y -> direction ~ (0, -1, 0))
        qtbot.keyClick(studio, Qt.Key.Key_1)
        QApplication.processEvents()
        dir_front = np.asarray(studio.camera_direction(), dtype=float)
        assert abs(dir_front[1]) > 0.9

        # Vue arrière (-Y -> direction opposée)
        qtbot.keyClick(studio, Qt.Key.Key_1, modifier=Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        dir_back = np.asarray(studio.camera_direction(), dtype=float)
        assert np.dot(dir_front, dir_back) < -0.9

        # Vue de profil droit (+X -> direction ~ (-1, 0, 0))
        qtbot.keyClick(studio, Qt.Key.Key_3)
        QApplication.processEvents()
        dir_right = np.asarray(studio.camera_direction(), dtype=float)
        assert abs(dir_right[0]) > 0.9

        # Vue de dessus (+Z -> direction ~ (0, 0, -1))
        qtbot.keyClick(studio, Qt.Key.Key_7)
        QApplication.processEvents()
        dir_top = np.asarray(studio.camera_direction(), dtype=float)
        assert abs(dir_top[2]) > 0.9

        # Bascule Perspective <-> Orthographique (touche 5)
        assert studio.plotter.camera.parallel_projection is False
        qtbot.keyClick(studio, Qt.Key.Key_5)
        QApplication.processEvents()
        assert studio.plotter.camera.parallel_projection is True

        qtbot.keyClick(studio, Qt.Key.Key_5)
        QApplication.processEvents()
        assert studio.plotter.camera.parallel_projection is False

        # Cadrage sélection (touche '.')
        qtbot.keyClick(studio, Qt.Key.Key_Period)
        QApplication.processEvents()
    finally:
        studio.close_resources()


def test_pie_menu_quadrant_geometry(qtbot) -> None:
    """Vérifie le repérage géométrique à 90° (Solid Clay) et l'émission du signal au relâchement."""
    pie = PieMenuOverlay()
    qtbot.addWidget(pie)
    pie.display_at(QPoint(200, 200))
    QApplication.processEvents()

    # Deadzone centrale -> -1
    assert pie._get_quadrant_under_mouse(QPoint(120, 120)) == -1
    # 90° Haut -> Solid Clay (0)
    assert pie._get_quadrant_under_mouse(QPoint(120, 50)) == 0
    # 0° Droite -> CFD Physics (1)
    assert pie._get_quadrant_under_mouse(QPoint(190, 120)) == 1
    # 270° Bas -> X-Ray (2)
    assert pie._get_quadrant_under_mouse(QPoint(120, 190)) == 2
    # 180° Gauche -> Wireframe (3)
    assert pie._get_quadrant_under_mouse(QPoint(50, 120)) == 3

    selected: list[str] = []
    pie.modeSelected.connect(selected.append)

    # Déplacement vers le quadrant haut (90° = Solid Clay) puis relâchement souris
    top_pt = QPoint(120, 50)
    move_ev = QMouseEvent(
        QEvent.Type.MouseMove,
        QPointF(top_pt),
        QPointF(pie.mapToGlobal(top_pt)),
        Qt.MouseButton.NoButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(pie, move_ev)
    assert pie.hovered_index == 0

    rel_ev = QMouseEvent(
        QEvent.Type.MouseButtonRelease,
        QPointF(top_pt),
        QPointF(pie.mapToGlobal(top_pt)),
        Qt.MouseButton.LeftButton,
        Qt.MouseButton.NoButton,
        Qt.KeyboardModifier.NoModifier,
    )
    QApplication.sendEvent(pie, rel_ev)
    QApplication.processEvents()

    assert selected == ["Solid Clay"]
    assert pie.isVisible() is False


def test_hud_overlay_data_refresh(qtbot) -> None:
    """Injecte un dictionnaire de télémétrie et valide l'affichage L/D et Marge Statique."""
    hud = HudOverlayWidget()
    qtbot.addWidget(hud)
    hud.show()

    hud.update_telemetry(
        {
            "span": 2.40,
            "area": 0.82,
            "mass": 4.12,
            "static_margin_pct": 6.40,
            "CL_cruise": 0.420,
            "CD": 0.0210,
        }
    )
    QApplication.processEvents()

    txt = hud.to_text()
    assert "Span: 2.40 m" in txt
    assert "Area: 0.82 m²" in txt
    assert "Mass: 4.12 kg" in txt
    assert "SM: 6.40 %" in txt
    assert "L/D: 20.00" in txt
    assert "#6BBF4E" in hud.lbl_sm.styleSheet()

    # Mise à jour sur cas critique (SM < 0) => rouge
    hud.update_telemetry({"static_margin_pct": -1.50, "ld": 14.25})
    assert "SM: -1.50 %" in hud.lbl_sm.text()
    assert "L/D: 14.25" in hud.lbl_ld.text()
    assert "#E05252" in hud.lbl_sm.styleSheet()
