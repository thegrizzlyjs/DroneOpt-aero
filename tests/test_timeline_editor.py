"""Tests unitaires Qt6 (pytest-qt) de la Dope Sheet / Timeline Interactive."""
from __future__ import annotations

import csv
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import QApplication, QFrame, QWidget

from droneopt.config import default_vector
from droneopt.desktop.editors import TimelineEditor, TimelineKeyframe, Viewport3DStudio
from droneopt.desktop.editors.timeline_editor import (
    KEYFRAME_COLOR_MUTATION,
    KEYFRAME_COLOR_PARETO,
    MODE_CFD_PARTICLES,
    MODE_EVOLUTION,
    PLAYHEAD_COLOR,
    TIMELINE_HEIGHT_PX,
)
from droneopt.desktop.workspaces import StudioWorkspaceManager


class _TimelineViewportStub(QWidget):
    """Lightweight duck-typed viewport stub capturing morphing & CFD particle steps."""

    probePointSelected = Signal(dict)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.shading_mode: str = "Solid Clay"
        self.t_panel_visible: bool = False
        self.n_panel_visible: bool = False
        self.t_panel = QFrame(self)
        self.t_panel.setVisible(False)
        self.n_panel = QFrame(self)
        self.n_panel.setVisible(False)
        self.loaded_geometries: list[dict[str, Any]] = []
        self.particle_steps: list[dict[str, float | None]] = []

    def set_shading_mode(self, mode: str) -> None:
        self.shading_mode = mode

    def toggle_t_panel(self) -> None:
        self.t_panel_visible = not self.t_panel_visible
        self.t_panel.setVisible(self.t_panel_visible)

    def toggle_n_panel(self) -> None:
        self.n_panel_visible = not self.n_panel_visible
        self.n_panel.setVisible(self.n_panel_visible)

    def load_candidate_geometry(self, params: dict[str, Any]) -> None:
        self.loaded_geometries.append(dict(params))

    def step_cfd_particles(
        self,
        *,
        phase: float | None = None,
        delta_phase: float | None = None,
    ) -> None:
        self.particle_steps.append({"phase": phase, "delta_phase": delta_phase})


def _build_50_gen_archive() -> list[dict[str, Any]]:
    """Generate a synthetic 50-generation NSGA-II optimization history with Pareto & mutation jumps."""
    base = [float(v) for v in default_vector("smooth")]
    records: list[dict[str, Any]] = []
    for gen in range(50):
        vec = list(base)
        # Progressive morphing of span, root chord, twist, camber, and reflex
        vec[0] = 1.40 + 0.015 * gen  # span: 1.40 -> 2.135 m
        vec[1] = 0.38 - 0.001 * gen  # c0
        vec[6] = 22.0 + (8.0 if gen >= 22 else 0.0)  # sweep_inner structural jump at gen 22
        vec[7] = 22.0 + (10.0 if gen >= 22 else 0.0)  # sweep_outer structural jump at gen 22
        vec[8] = -2.0 - 0.08 * gen  # tw_tip
        vec[9] = 1.2 + 0.03 * gen  # camber
        vec[10] = 1.0 + 0.02 * gen  # reflex

        cl = 0.36 + 0.003 * gen
        cd = max(0.014, 0.024 - 0.00016 * gen)
        ld = cl / cd
        records.append(
            {
                "gen": gen,
                "id": f"gen_{gen:03d}",
                "x": vec,
                "CL_cruise": cl,
                "CD": cd,
                "finesse": ld,
                "mass_kg": 1.95 + 0.008 * gen,
                "static_margin_pct": 5.2 + 0.02 * gen,
            }
        )
    return records


def test_timeline_scrubber_bounds(qtbot) -> None:
    """Vérifie la hauteur 95 px, les bornes [0, max_frames] et les boutons de transport."""
    timeline = TimelineEditor(max_frames=100)
    qtbot.addWidget(timeline)
    timeline.resize(960, TIMELINE_HEIGHT_PX)
    timeline.show()
    qtbot.waitExposed(timeline)

    try:
        assert timeline.height() == 95
        assert PLAYHEAD_COLOR == "#4772B3"
        assert KEYFRAME_COLOR_PARETO == "#E5B567"
        assert KEYFRAME_COLOR_MUTATION == "#4C8EDA"

        # Bornes via API directe
        assert timeline.set_frame(-25) == 0
        assert timeline.current_frame == 0
        assert timeline.set_frame(250) == 100
        assert timeline.current_frame == 100
        assert timeline.set_position(-5.5) == pytest.approx(0.0)
        assert timeline.set_position(142.8) == pytest.approx(100.0)

        # Compteur central exact
        timeline.set_frame(48)
        assert timeline.lbl_frame_counter.text() == "Frame: 0048 / 0100"

        # Boutons de transport (>, <, >|, |<)
        timeline.btn_step_forward.click()
        assert timeline.current_frame == 49
        timeline.btn_step_back.click()
        assert timeline.current_frame == 48
        timeline.btn_jump_end.click()
        assert timeline.current_frame == 100
        timeline.btn_jump_start.click()
        assert timeline.current_frame == 0

        # Glissement souris hors limites gauche et droite sur le rail gradué
        track = timeline.track
        y_mid = track.height() // 2
        press_pt = QPoint(int(round(track.frame_to_x(20))), y_mid)
        qtbot.mousePress(track, Qt.MouseButton.LeftButton, pos=press_pt)
        assert timeline.current_frame == 20

        # Débordement au-delà du bord droit -> borné à max_frames (100)
        beyond_right = QPoint(track.width() + 250, y_mid)
        move_right = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(beyond_right),
            QPointF(track.mapToGlobal(beyond_right)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(track, move_right)
        assert timeline.current_frame == 100
        assert 0 <= timeline.current_frame <= timeline.max_frames

        # Débordement au-delà du bord gauche -> borné à 0
        beyond_left = QPoint(-200, y_mid)
        move_left = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(beyond_left),
            QPointF(track.mapToGlobal(beyond_left)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(track, move_left)
        assert timeline.current_frame == 0

        # Glissement vers frame 48
        pt_48 = QPoint(int(round(track.frame_to_x(48))), y_mid)
        move_48 = QMouseEvent(
            QEvent.Type.MouseMove,
            QPointF(pt_48),
            QPointF(track.mapToGlobal(pt_48)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.LeftButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(track, move_48)
        rel_ev = QMouseEvent(
            QEvent.Type.MouseButtonRelease,
            QPointF(pt_48),
            QPointF(track.mapToGlobal(pt_48)),
            Qt.MouseButton.LeftButton,
            Qt.MouseButton.NoButton,
            Qt.KeyboardModifier.NoModifier,
        )
        QApplication.sendEvent(track, rel_ev)
        assert timeline.current_frame == 48
        assert timeline.lbl_frame_counter.text() == "Frame: 0048 / 0100"
    finally:
        timeline.stop()


def test_spacebar_play_toggle(qtbot) -> None:
    """Émet la touche Espace pour démarrer le QTimer 30/60 FPS puis l'arrêter au second appui."""
    timeline = TimelineEditor(max_frames=60, fps=30)
    qtbot.addWidget(timeline)
    timeline.resize(900, TIMELINE_HEIGHT_PX)
    timeline.show()
    qtbot.waitExposed(timeline)

    playback_events: list[bool] = []
    timeline.playbackStateChanged.connect(playback_events.append)

    try:
        timeline.setFocus()
        QApplication.processEvents()
        assert timeline.is_playing is False
        assert timeline.playback_timer.isActive() is False

        # Premier appui Espace => lance la lecture à 30 FPS (33 ms)
        qtbot.keyClick(timeline, Qt.Key.Key_Space)
        QApplication.processEvents()
        assert timeline.is_playing is True
        assert timeline.playback_timer.isActive() is True
        assert timeline.playback_timer.interval() == 33

        # Vérifie l'avancement temporel réel piloté par le QTimer interne
        qtbot.waitUntil(lambda: timeline.current_frame >= 2, timeout=1500)

        # Bascule à 60 FPS (17 ms) pendant la lecture
        timeline.set_fps(60)
        assert timeline.fps == 60
        assert timeline.playback_timer.interval() == 17

        # Second appui Espace => arrêt net du QTimer
        qtbot.keyClick(timeline, Qt.Key.Key_Space)
        QApplication.processEvents()
        assert timeline.is_playing is False
        assert timeline.playback_timer.isActive() is False
        assert playback_events == [True, False]
    finally:
        timeline.stop()


def test_timeline_scrub_signals_geometry_morph(qtbot) -> None:
    """Balaie une archive de 50 générations et valide les keyframes et signaux de morphing 3D."""
    timeline = TimelineEditor()
    vp_stub = _TimelineViewportStub()
    qtbot.addWidget(timeline)
    qtbot.addWidget(vp_stub)
    timeline.resize(960, TIMELINE_HEIGHT_PX)
    timeline.show()
    qtbot.waitExposed(timeline)

    timeline.bind_viewport(vp_stub)
    morph_payloads: list[dict[str, Any]] = []
    morph_vectors: list[list[float]] = []
    timeline.geometryMorphRequested.connect(morph_payloads.append)
    timeline.designVectorMorphed.connect(morph_vectors.append)

    try:
        archive = _build_50_gen_archive()
        count = timeline.load_history(archive)
        assert count == 50
        assert timeline.history_count == 50
        assert timeline.max_frames == 49
        assert timeline.lbl_frame_counter.text() == "Frame: 0000 / 0049"

        # Vérifie la détection des losanges dorés (#E5B567) et bleu ciel (#4C8EDA)
        pareto_kfs = timeline.keyframes_of_kind("pareto")
        mutation_kfs = timeline.keyframes_of_kind("mutation")
        assert len(pareto_kfs) >= 2
        assert all(isinstance(k, TimelineKeyframe) and k.color == "#E5B567" for k in pareto_kfs)
        assert len(mutation_kfs) >= 1
        assert any(k.frame == 22 for k in mutation_kfs)
        assert all(k.color == "#4C8EDA" for k in mutation_kfs)

        # Scrubbing interactif sur la génération 25 via le rail temporel
        track = timeline.track
        pt_25 = QPoint(int(round(track.frame_to_x(25))), track.height() // 2)
        qtbot.mouseClick(track, Qt.MouseButton.LeftButton, pos=pt_25)
        QApplication.processEvents()

        assert len(morph_payloads) >= 1
        assert len(morph_vectors) >= 1
        assert len(vp_stub.loaded_geometries) >= 1

        last_payload = morph_payloads[-1]
        expected_span_25 = archive[25]["x"][0]
        assert last_payload["frame"] == pytest.approx(timeline.current_frame, abs=1)
        assert last_payload["x"][0] == pytest.approx(
            archive[timeline.current_frame]["x"][0], abs=0.02
        )
        assert vp_stub.loaded_geometries[-1]["x"][0] == pytest.approx(last_payload["x"][0])
        assert abs(last_payload["x"][0] - expected_span_25) <= 0.02

        # Morphing continu inter-générations (position fractionnaire 10.5 : profils, envergure, vrillage)
        morph_payloads.clear()
        vp_stub.loaded_geometries.clear()
        timeline.set_position(10.5)
        QApplication.processEvents()

        assert len(morph_payloads) == 1
        mid_state = morph_payloads[0]
        expected_mid_span = 0.5 * (archive[10]["x"][0] + archive[11]["x"][0])
        expected_mid_twist = 0.5 * (archive[10]["x"][8] + archive[11]["x"][8])
        expected_mid_camber = 0.5 * (archive[10]["x"][9] + archive[11]["x"][9])
        expected_mid_reflex = 0.5 * (archive[10]["x"][10] + archive[11]["x"][10])
        assert mid_state["span"] == pytest.approx(expected_mid_span, abs=1e-6)
        assert mid_state["tw_tip"] == pytest.approx(expected_mid_twist, abs=1e-6)
        assert mid_state["camber"] == pytest.approx(expected_mid_camber, abs=1e-6)
        assert mid_state["reflex"] == pytest.approx(expected_mid_reflex, abs=1e-6)
        assert vp_stub.loaded_geometries[-1]["x"][0] == pytest.approx(expected_mid_span, abs=1e-6)

        # Scrubbing bidirectionnel (retour en arrière vers la génération 5)
        timeline.set_frame(5)
        QApplication.processEvents()
        assert morph_payloads[-1]["x"][0] == pytest.approx(archive[5]["x"][0], abs=1e-6)
        assert vp_stub.loaded_geometries[-1]["x"][0] == pytest.approx(archive[5]["x"][0], abs=1e-6)
    finally:
        timeline.stop()


def test_cfd_particle_mode_and_workspace_sync(qtbot) -> None:
    """Valide le mode particules CFD et la synchronisation avec StudioWorkspaceManager."""
    vp_stub = _TimelineViewportStub()
    studio = StudioWorkspaceManager(viewport=vp_stub)
    qtbot.addWidget(studio)
    studio.resize(1360, 860)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        tl = studio.timeline_editor
        assert tl.height() == 95
        assert tl.mode == MODE_EVOLUTION

        # Passage au workspace CFD Tunnel => mode CFD Particules automatique
        studio.set_workspace("CFD Tunnel")
        QApplication.processEvents()
        assert tl.mode == MODE_CFD_PARTICLES

        phases: list[float] = []
        tl.cfdParticleStepRequested.connect(phases.append)
        tl.set_frame(25)
        QApplication.processEvents()

        assert len(phases) == 1
        assert 0.0 <= phases[0] < 1.0
        assert len(vp_stub.particle_steps) >= 1
        assert vp_stub.particle_steps[-1]["phase"] == pytest.approx(0.25, abs=1e-6)

        # Retour au workspace Optimization => morphing génétique vers viewport
        studio.set_workspace("Optimization")
        QApplication.processEvents()
        assert tl.mode == MODE_EVOLUTION

        morph_events: list[dict[str, Any]] = []
        studio.timelineMorphUpdated.connect(morph_events.append)
        archive = _build_50_gen_archive()[:10]
        tl.load_history(archive)
        tl.set_frame(7)
        QApplication.processEvents()

        assert len(morph_events) == 1
        assert morph_events[0]["x"][0] == pytest.approx(archive[7]["x"][0], abs=1e-6)
        assert vp_stub.loaded_geometries[-1]["x"][0] == pytest.approx(archive[7]["x"][0], abs=1e-6)
    finally:
        studio.close_resources()


def test_history_csv_loading(qtbot, tmp_path: Path) -> None:
    """Vérifie le chargement d'un fichier history.csv multi-générations et la sélection Pareto."""
    csv_path = tmp_path / "history.csv"
    fieldnames = [
        "span",
        "c0",
        "r1",
        "r2",
        "r3",
        "r4",
        "sweep_inner",
        "sweep_outer",
        "tw_tip",
        "camber",
        "reflex",
        "CL_cruise",
        "CD",
        "finesse",
        "valid",
        "feasible",
        "gen",
        "gmax",
    ]
    rows = [
        {
            "span": 1.50,
            "c0": 0.36,
            "r1": 0.85,
            "r2": 0.80,
            "r3": 0.78,
            "r4": 0.75,
            "sweep_inner": 22.0,
            "sweep_outer": 22.0,
            "tw_tip": -3.0,
            "camber": 1.5,
            "reflex": 1.0,
            "CL_cruise": 0.35,
            "CD": 0.024,
            "finesse": 14.58,
            "valid": True,
            "feasible": True,
            "gen": 0,
            "gmax": 0.0,
        },
        {
            "span": 1.70,
            "c0": 0.35,
            "r1": 0.85,
            "r2": 0.80,
            "r3": 0.78,
            "r4": 0.75,
            "sweep_inner": 24.0,
            "sweep_outer": 24.0,
            "tw_tip": -3.2,
            "camber": 1.8,
            "reflex": 1.1,
            "CL_cruise": 0.40,
            "CD": 0.021,
            "finesse": 19.05,
            "valid": True,
            "feasible": True,
            "gen": 1,
            "gmax": 0.0,
        },
        {
            "span": 1.95,
            "c0": 0.34,
            "r1": 0.85,
            "r2": 0.80,
            "r3": 0.78,
            "r4": 0.75,
            "sweep_inner": 25.0,
            "sweep_outer": 25.0,
            "tw_tip": -3.8,
            "camber": 2.1,
            "reflex": 1.2,
            "CL_cruise": 0.44,
            "CD": 0.019,
            "finesse": 23.16,
            "valid": True,
            "feasible": True,
            "gen": 2,
            "gmax": 0.0,
        },
    ]
    with csv_path.open("w", encoding="utf-8", newline="") as handle:
        writer = csv.DictWriter(handle, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)

    timeline = TimelineEditor()
    qtbot.addWidget(timeline)
    try:
        n_loaded = timeline.load_history_csv(csv_path)
        assert n_loaded == 3
        assert timeline.max_frames == 2
        assert len(timeline.keyframes_of_kind("pareto")) >= 2
        state_end = timeline.interpolated_state_at(2.0)
        assert state_end["span"] == pytest.approx(1.95)
        assert state_end["finesse"] == pytest.approx(23.16)
    finally:
        timeline.stop()


def test_real_viewport_cfd_particle_advection(qtbot) -> None:
    """Vérifie l'advection réelle de particules le long des lignes de courant sur Viewport3DStudio."""
    studio = Viewport3DStudio()
    timeline = TimelineEditor(max_frames=100)
    qtbot.addWidget(studio)
    qtbot.addWidget(timeline)
    studio.resize(720, 480)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # Grille volumique CFD synthétique avec champ Velocity SU2
        grid = pv.ImageData(
            dimensions=(8, 8, 6),
            spacing=(0.15, 0.25, 0.15),
            origin=(-0.2, -0.8, -0.3),
        ).cast_to_unstructured_grid()
        pts = grid.points
        grid.point_data["Velocity"] = np.column_stack(
            [np.full(len(pts), 18.0), -0.4 * pts[:, 1], 0.5 * np.sin(pts[:, 0])]
        )
        studio.viewport_3d.mesh_volume = grid

        timeline.bind_viewport(studio)
        timeline.set_mode(MODE_CFD_PARTICLES)
        timeline.set_frame(20)
        QApplication.processEvents()

        assert studio.viewport_3d.current_streamlines_raw is not None
        assert studio.viewport_3d.current_streamlines_raw.n_cells > 0
        assert studio.viewport_3d.current_particles_actor is not None
        assert studio.viewport_3d._particle_phase == pytest.approx(0.20, abs=1e-6)

        timeline.set_frame(65)
        QApplication.processEvents()
        assert studio.viewport_3d._particle_phase == pytest.approx(0.65, abs=1e-6)
    finally:
        timeline.stop()
        studio.close_resources()
