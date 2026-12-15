"""Tests unitaires Qt6/PyVista du Viewport 3D Studio, HUD et Pie Menu."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from droneopt.config import default_vector
from droneopt.desktop.editors import Viewport3DStudio
from droneopt.desktop.editors.viewport_3d_studio import (
    AerodynamicViewportStudio,
    OrientationGizmoWidget,
)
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
        assert studio.t_panel.width() == 42
        assert studio.n_panel.width() == 220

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

        # Vue de profil gauche (-X -> direction opposée)
        qtbot.keyClick(studio, Qt.Key.Key_3, modifier=Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        dir_left = np.asarray(studio.camera_direction(), dtype=float)
        assert np.dot(dir_right, dir_left) < -0.9

        # Vue de dessus (+Z -> direction ~ (0, 0, -1))
        qtbot.keyClick(studio, Qt.Key.Key_7)
        QApplication.processEvents()
        dir_top = np.asarray(studio.camera_direction(), dtype=float)
        assert abs(dir_top[2]) > 0.9

        # Vue de dessous (-Z -> direction opposée)
        qtbot.keyClick(studio, Qt.Key.Key_7, modifier=Qt.KeyboardModifier.ControlModifier)
        QApplication.processEvents()
        dir_bottom = np.asarray(studio.camera_direction(), dtype=float)
        assert np.dot(dir_top, dir_bottom) < -0.9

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
    assert pie.mode_for_point(QPoint(120, 120)) is None
    # 90° Haut -> Solid Clay (0)
    assert pie._get_quadrant_under_mouse(QPoint(120, 50)) == 0
    assert pie.mode_for_point(QPoint(120, 50)) == "Solid Clay"
    # 0° Droite -> CFD Physics (1)
    assert pie._get_quadrant_under_mouse(QPoint(190, 120)) == 1
    assert pie.mode_for_point(QPoint(190, 120)) == "CFD Physics"
    # 270° Bas -> X-Ray (2)
    assert pie._get_quadrant_under_mouse(QPoint(120, 190)) == 2
    assert pie.mode_for_point(QPoint(120, 190)) == "X-Ray"
    # 180° Gauche -> Wireframe (3)
    assert pie._get_quadrant_under_mouse(QPoint(50, 120)) == 3
    assert pie.mode_for_point(QPoint(50, 120)) == "Wireframe"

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


def test_frozen_contract_export_and_shading_details(qtbot) -> None:
    """Vérifie AerodynamicViewportStudio, éclairage 3 points, X-Ray complet et champs CFD SU2."""
    assert AerodynamicViewportStudio is Viewport3DStudio

    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # 3-point studio lighting (Key > Fill/Rim)
        assert len(studio.studio_lights) == 3
        assert studio.studio_lights[0].intensity > studio.studio_lights[1].intensity
        assert studio.studio_lights[0].intensity > studio.studio_lights[2].intensity

        # X-Ray reveals carbon spars, aileron servos, battery, propulsion motor + CG/NP spheres
        studio.set_shading_mode("X-Ray")
        QApplication.processEvents()
        assert len(studio.internal_structure_actors) == 4
        assert bool(studio.internal_spars_actor.GetVisibility()) is True
        assert bool(studio.internal_servos_actor.GetVisibility()) is True
        assert bool(studio.internal_battery_actor.GetVisibility()) is True
        assert bool(studio.internal_motor_actor.GetVisibility()) is True
        assert bool(studio.cg_actor.GetVisibility()) is True
        assert bool(studio.cg_band_actor.GetVisibility()) is True
        assert bool(studio.np_actor.GetVisibility()) is True

        # Solid Clay hides all internal structure actors and applies #CFCFCF
        studio.set_shading_mode("Solid Clay")
        QApplication.processEvents()
        for actor in studio.internal_structure_actors:
            assert actor.GetVisibility() in (0, False)
        r, g, b = studio.main_surface_actor.GetProperty().GetColor()
        assert (r, g, b) == pytest.approx((0.8118, 0.8118, 0.8118), abs=1e-3)

        # CFD Physics supports Cp, Mach, Velocity_Magnitude, y+ with perceptually uniform colormaps
        studio.set_shading_mode("CFD Physics")
        for field_label, expected_array in (
            ("Cp", "Pressure_Coefficient"),
            ("Mach", "Mach"),
            ("Velocity_Magnitude", "Velocity_Magnitude"),
            ("y+", "Y_Plus"),
        ):
            resolved = studio.set_cfd_scalar_field(field_label)
            assert resolved == expected_array
            assert studio.active_cfd_field == expected_array
            assert studio.main_surface_actor.mapper.scalar_visibility is True
    finally:
        studio.close_resources()


def test_align_view_all_six_contract_axes(qtbot) -> None:
    """Valide align_view sur les 6 axes du contrat (+X, -X, +Y, -Y, +Z, -Z) et les alias."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    aligned_events: list[str] = []
    studio.viewAligned.connect(aligned_events.append)

    try:
        directions: dict[str, np.ndarray] = {}
        for axis in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
            d = np.asarray(studio.align_view(axis), dtype=float)
            directions[axis] = d

        assert aligned_events == ["+X", "-X", "+Y", "-Y", "+Z", "-Z"]
        assert directions["+X"][0] < -0.95
        assert directions["-X"][0] > 0.95
        assert directions["+Y"][1] < -0.95
        assert directions["-Y"][1] > 0.95
        assert directions["+Z"][2] < -0.95
        assert directions["-Z"][2] > 0.95

        assert np.dot(directions["+X"], directions["-X"]) < -0.95
        assert np.dot(directions["+Y"], directions["-Y"]) < -0.95
        assert np.dot(directions["+Z"], directions["-Z"]) < -0.95

        # Legacy aliases continue to work
        studio.align_view("right")
        studio.align_view("front")
        studio.align_view("top")
        assert aligned_events[-3:] == ["+X", "+Y", "+Z"]
    finally:
        studio.close_resources()


def test_orientation_gizmo_axis_clicks(qtbot) -> None:
    """Vérifie que le gizmo 3D projette les 6 axes (+X/-X/+Y/-Y/+Z/-Z) et verrouille la vue au clic."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        gizmo: OrientationGizmoWidget = studio.gizmo
        assert gizmo.axis_names == ("+X", "-X", "+Y", "-Y", "+Z", "-Z")

        # Set an isometric-like view so all 6 axis endpoints are cleanly separated
        gizmo.set_camera_direction((-0.6, -0.5, -0.62))
        QApplication.processEvents()

        clicked_axes: list[str] = []
        gizmo.axisClicked.connect(clicked_axes.append)

        for target_axis in ("+X", "-X", "+Y", "-Y", "+Z", "-Z"):
            pt = gizmo.axis_target_point(target_axis)
            assert pt is not None
            ev = QMouseEvent(
                QEvent.Type.MouseButtonRelease,
                pt,
                QPointF(gizmo.mapToGlobal(pt.toPoint())),
                Qt.MouseButton.LeftButton,
                Qt.MouseButton.NoButton,
                Qt.KeyboardModifier.NoModifier,
            )
            QApplication.sendEvent(gizmo, ev)
            QApplication.processEvents()
            assert clicked_axes[-1] == target_axis
            # Reset gizmo direction so next axis endpoint is cleanly separated
            gizmo.set_camera_direction((-0.6, -0.5, -0.62))
    finally:
        studio.close_resources()


def test_update_hud_metrics_short_and_long_keys(qtbot) -> None:
    """Valide update_hud_metrics avec les clés courtes (b, S, m_tot, SM, CL, CD, L/D) et longues."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.update_hud_metrics(
            {
                "b": 2.15,
                "S": 0.74,
                "m_tot": 3.85,
                "SM": 5.50,
                "CL": 0.450,
                "CD": 0.0225,
                "L/D": 20.00,
            }
        )
        QApplication.processEvents()
        txt = studio.hud_overlay.to_text()
        assert "Span: 2.15 m" in txt
        assert "Area: 0.74 m²" in txt
        assert "Mass: 3.85 kg" in txt
        assert "SM: 5.50 %" in txt
        assert "CL: 0.450" in txt
        assert "CD: 0.0225" in txt
        assert "L/D: 20.00" in txt

        # Long keys + auto L/D computation
        studio.update_hud_metrics(
            {
                "span": 1.90,
                "area": 0.62,
                "mass": 2.95,
                "static_margin_pct": 7.20,
                "CL_cruise": 0.360,
                "CD": 0.0200,
            }
        )
        QApplication.processEvents()
        txt2 = studio.hud_overlay.to_text()
        assert "Span: 1.90 m" in txt2
        assert "Area: 0.62 m²" in txt2
        assert "Mass: 2.95 kg" in txt2
        assert "SM: 7.20 %" in txt2
        assert "L/D: 18.00" in txt2
    finally:
        studio.close_resources()


def test_load_candidate_geometry_vector_and_flat_params(qtbot) -> None:
    """Valide load_candidate_geometry(params) depuis vecteur 'x' (AnalyticsDrawer) et dict plat."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # 1. Payload style AnalyticsDrawer (avec 'x' + métriques aéro et alias mass_kg / static_margin_pct)
        vec = [float(v) for v in default_vector("smooth")]
        vec[0] = 2.20  # span
        studio.load_candidate_geometry(
            {
                "x": vec,
                "CL": 0.480,
                "CD": 0.0240,
                "L/D": 20.00,
                "mass_kg": 2.40,
                "static_margin_pct": 6.20,
                "area_m2": 0.78,
            }
        )
        QApplication.processEvents()
        assert studio.viewport_3d.mesh_surface is not None
        b = studio.viewport_3d.mesh_surface.bounds
        mesh_span = float(b[3] - b[2])
        assert mesh_span == pytest.approx(2.20, abs=0.15)
        txt = studio.hud_overlay.to_text()
        assert "Span: 2.20 m" in txt
        assert "Area: 0.78 m²" in txt
        assert "Mass: 2.40 kg" in txt
        assert "SM: 6.20 %" in txt
        assert "CL: 0.480" in txt
        assert "L/D: 20.00" in txt

        # 2. Dict plat avec alias (span, chord_root, sweep)
        studio.load_candidate_geometry(
            {
                "span": 1.45,
                "chord_root": 0.40,
                "sweep": 28.0,
                "CL": 0.390,
                "CD": 0.0195,
            }
        )
        QApplication.processEvents()
        assert studio.viewport_3d.mesh_surface is not None
        b2 = studio.viewport_3d.mesh_surface.bounds
        mesh_span_2 = float(b2[3] - b2[2])
        assert mesh_span_2 == pytest.approx(1.45, abs=0.15)
        txt2 = studio.hud_overlay.to_text()
        assert "Span: 1.45 m" in txt2
        assert "L/D: 20.00" in txt2
    finally:
        studio.close_resources()


def test_probe_point_selected_signal_and_boundary_layer(qtbot) -> None:
    """Valide l'outil Point Probe, le signal probePointSelected(dict) et l'affichage de Cp & δ."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    selected_payloads: list[dict] = []
    legacy_payloads: list[dict] = []
    studio.probePointSelected.connect(selected_payloads.append)
    studio.probeSampled.connect(legacy_payloads.append)

    try:
        studio.set_active_tool("probe")
        assert studio.active_tool == "probe"
        assert studio.viewport_3d.probe_enabled is True

        mesh = studio.viewport_3d.mesh_surface
        assert mesh is not None
        p_mid = mesh.points[mesh.n_points // 2]
        mid_pt = (float(p_mid[0]), float(p_mid[1]), float(p_mid[2]))
        result = studio.probe_point(mid_pt)

        assert result is not None
        assert len(selected_payloads) == 1
        assert len(legacy_payloads) == 1
        payload = selected_payloads[0]
        assert "xyz" in payload and len(payload["xyz"]) == 3
        assert math.isfinite(payload["Cp"])
        assert math.isfinite(payload["delta"]) and payload["delta"] > 0.0
        assert math.isfinite(payload["delta_mm"]) and payload["delta_mm"] > 0.0

        probe_txt = studio.hud_overlay.lbl_probe_info.text()
        assert studio.hud_overlay.lbl_probe_info.isVisible() is True
        assert "Cp=" in probe_txt
        assert "δ=" in probe_txt
    finally:
        studio.close_resources()


def test_z_key_pie_menu_integration(qtbot) -> None:
    """Valide l'ouverture du Pie Menu sur touche Z, survol d'un quadrant et sélection au relâchement Z."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        assert studio.pie_menu.isVisible() is False

        press_z = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(studio, press_z)
        QApplication.processEvents()
        assert studio.pie_menu.isVisible() is True

        # Déplacement vers le quadrant bas (270° = X-Ray)
        bot_pt = QPoint(120, 190)
        move_ev = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(bot_pt),
            QPointF(studio.pie_menu.mapToGlobal(bot_pt)),
            Qt.MouseButton.NoButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(studio.pie_menu, move_ev)
        assert studio.pie_menu.hovered_index == 2

        # Relâchement de la touche Z => applique X-Ray et masque le Pie Menu
        rel_z = QKeyEvent(QEvent.Type.KeyRelease, Qt.Key.Key_Z, Qt.KeyboardModifier.NoModifier)
        QApplication.sendEvent(studio.pie_menu, rel_z)
        QApplication.processEvents()

        assert studio.shading_mode == "X-Ray"
        assert studio.pie_menu.isVisible() is False
    finally:
        studio.close_resources()


def test_n_panel_camera_and_t_panel_tools(qtbot) -> None:
    """Valide la synchronisation focale/FOV, plan de coupe, lignes de courant et règle 3D."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # Synchronisation Focale (mm) -> FOV (°) & caméra VTK
        studio.slider_focal_mm.set_value(24.0, emit=True)
        QApplication.processEvents()
        assert studio.slider_fov_deg.value > 45.0
        assert studio.plotter.camera.view_angle == pytest.approx(studio.slider_fov_deg.value, abs=0.5)

        # Outil Plan de coupe + changement d'axe N-Panel
        studio.set_active_tool("slice")
        studio.combo_clip_axis.setCurrentText("Y")
        studio.slider_clip_pos.set_value(0.10, emit=True)
        QApplication.processEvents()

        # Outil Peigne de lignes de courant (ne doit pas lever d'exception sur maillage preview)
        studio.set_active_tool("streamlines")
        QApplication.processEvents()

        # Règle métrique 3D
        distances: list[float] = []
        studio.rulerMeasured.connect(distances.append)
        dist = studio.measure_distance((0.0, 0.0, 0.0), (0.0, 1.5, 0.0))
        assert dist == pytest.approx(1.5, abs=1e-6)
        assert distances == [pytest.approx(1.5, abs=1e-6)]
        assert "1.500 m" in studio.hud_overlay.lbl_probe_info.text()
    finally:
        studio.close_resources()


def test_integrated_edf_studio_skin(qtbot) -> None:
    from droneopt.presets import integrated_twin_edf, pure_glider

    studio = Viewport3DStudio()
    qtbot.addWidget(studio)
    try:
        job = integrated_twin_edf()
        original = job.to_dict()
        studio.set_job_config(job)
        assert studio._part_meshes["wing"].n_open_edges == 0
        wing = studio._part_meshes["wing"]
        tips = studio._part_meshes["winglets"]
        exits = studio._part_meshes["jet_nacelle"]
        assert exits.n_open_edges == 0
        assert exits.bounds[1] > wing.bounds[1]
        for side in (-1, 1):
            y = side * wing.bounds[3]
            boundary = wing.points[np.isclose(wing.points[:, 1], y)]
            root = tips.points[np.isclose(tips.points[:, 1], y)]
            assert len(boundary) > 10
            for point in boundary:
                assert np.min(np.linalg.norm(root - point, axis=1)) < 1e-7
            assert np.min(tips.points[:, 2]) >= boundary[:, 2].min() - 1e-7
            assert (side * exits.points[:, 1] > 0).any()
        for mode in ("X-Ray", "Solid Clay", "CFD Physics", "Wireframe"):
            studio.set_shading_mode(mode)
            assert bool(studio._propulsion_overlays["engine_envelope"].GetVisibility()) == (mode == "X-Ray")
            assert studio.jet_nacelle_actor is not None
            assert set(studio._propulsion_overlays) == {"engine_envelope"}
        assert job.to_dict() == original
        studio.set_job_config(pure_glider())
        assert "engine_envelope" not in studio._propulsion_overlays
    finally:
        studio.close_resources()


def test_twin_fin_mount_feedback(qtbot):
    from droneopt.config import FinConfig
    from droneopt.presets import integrated_twin_edf

    studio = Viewport3DStudio()
    qtbot.addWidget(studio)
    try:
        job = integrated_twin_edf()
        job.fins = FinConfig(enabled=True, layout="twin", span_fraction=0.85, x_offset_fraction=0.96)
        studio.set_job_config(job)
        assert "ajustées" in studio.hud_overlay.lbl_fin_mount.text()
        assert studio._part_meshes["fins"].n_open_edges == 0
        job.fins.root_chord_m = 1.2
        studio.set_job_config(job)
        assert "trop longue" in studio.hud_overlay.lbl_fin_mount.text()
        assert studio._part_meshes["fins"] is None
        studio.set_job_config(integrated_twin_edf())
        assert studio.hud_overlay.lbl_fin_mount.isHidden()
    finally:
        studio.close_resources()
