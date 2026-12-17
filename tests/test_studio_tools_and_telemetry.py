"""Comprehensive Qt offscreen tests for Studio telemetry, T-Panel tools, and Tail/Jet/Twin-Fin UI."""

from __future__ import annotations

import os
from types import SimpleNamespace
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import QEvent, QPointF, Qt
from PySide6.QtGui import QKeyEvent, QMouseEvent
from PySide6.QtWidgets import QApplication

from droneopt.config import FinConfig, JobConfig, PropellerConfig, TailConfig, WingletConfig
from droneopt.desktop.editors.viewport_3d_studio import AerodynamicViewportStudio
from droneopt.desktop.main_window import DRONE_PRESETS, DroneOptMainWindow
from droneopt.desktop.workspaces import (
    StudioWorkspaceManager,
    SystemTelemetrySampler,
)


def _make_sample_cfd_volume(job: JobConfig) -> pv.ImageData:
    """Create a small synthetic 3D ImageData CFD volume for streamline/slice tests."""
    grid = pv.ImageData(dimensions=(14, 14, 10), spacing=(0.12, 0.14, 0.08), origin=(-0.2, -0.9, -0.35))
    pts = np.asarray(grid.points, dtype=float)
    v_inf = float(job.mission.v_cruise)
    cp = -0.75 * np.exp(-8.0 * (pts[:, 2] ** 2)) * np.exp(-3.0 * (pts[:, 0] - 0.15) ** 2)
    vel = np.column_stack(
        [
            np.full(len(pts), v_inf, dtype=float),
            -0.6 * pts[:, 1] * np.exp(-4.0 * pts[:, 0] ** 2),
            1.4 * np.exp(-6.0 * pts[:, 2] ** 2),
        ]
    )
    vmag = np.linalg.norm(vel, axis=1)
    grid.point_data["Pressure_Coefficient"] = cp
    grid.point_data["Velocity"] = vel
    grid.point_data["Velocity_Magnitude"] = vmag
    grid.point_data["Mach"] = vmag / 340.3
    return grid


def test_telemetry_sampler_aggregates_descendant_processes_and_stops_cleanly(
    qapp: QApplication,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify process-tree CPU/RAM aggregation, 1.2s timer interval, and clean QTimer stop."""
    assert qapp is not None
    sampler = SystemTelemetrySampler()
    native_snap = sampler.sample()
    assert float(native_snap["ram_total_gb"]) > 0.0
    assert float(native_snap["proc_rss_gb"]) > 0.0
    assert "CPU:" in str(native_snap["text"])
    assert "RAM:" in str(native_snap["text"])

    cpu_tick = {"step": 0}
    wall_t = {"now": 100.0}

    class _FakeChild:
        def __init__(self, pid: int, name: str, rate_s: float, rss: int) -> None:
            self.pid = pid
            self._name = name
            self._rate = rate_s
            self._rss = rss

        def name(self) -> str:
            return self._name

        def create_time(self) -> float:
            return 10.0

        def cpu_times(self) -> SimpleNamespace:
            return SimpleNamespace(user=cpu_tick["step"] * self._rate, system=0.0)

        def memory_info(self) -> SimpleNamespace:
            return SimpleNamespace(rss=self._rss)

    class _FakeRootProc:
        def __init__(self, pid: int) -> None:
            self.pid = pid
            self._children = [
                _FakeChild(1001, "SU2_CFD", 1.18, 420 * 1024 * 1024),
                _FakeChild(1002, "mpirun", 0.14, 120 * 1024 * 1024),
            ]

        def create_time(self) -> float:
            return 5.0

        def cpu_times(self) -> SimpleNamespace:
            return SimpleNamespace(user=cpu_tick["step"] * 0.085, system=0.0)

        def memory_info(self) -> SimpleNamespace:
            return SimpleNamespace(rss=200 * 1024 * 1024)

        def children(self, recursive: bool = True) -> list[_FakeChild]:
            assert recursive is True
            return list(self._children)

    fake_psutil = SimpleNamespace(
        cpu_percent=lambda interval=None: 44.0,
        virtual_memory=lambda: SimpleNamespace(used=12 * (1024**3), total=32 * (1024**3), percent=37.5),
        Process=_FakeRootProc,
    )
    monkeypatch.setattr("droneopt.desktop.workspaces.time.monotonic", lambda: wall_t["now"])
    monkeypatch.setattr(sampler, "_get_psutil", lambda: fake_psutil)
    sampler.sample()  # baseline snapshot
    cpu_tick["step"] = 1
    wall_t["now"] = 101.0
    snap = sampler.sample()
    assert snap["child_count"] == 2
    assert float(snap["tree_cpu_pct"]) == pytest.approx(140.5, rel=1e-2)
    assert float(snap["tree_rss_gb"]) == pytest.approx((420 + 120 + 200) / 1024.0, rel=1e-3)
    assert "+2:" in str(snap["text"])
    assert "SU2_CFD" in str(snap["tooltip"])
    assert "mpirun" in str(snap["tooltip"])

    ws = StudioWorkspaceManager()
    assert 1000 <= ws._telemetry_timer.interval() <= 1500
    assert ws._telemetry_timer.isActive()
    ws.top_bar.refresh_telemetry()
    assert "CPU:" in ws.top_bar.lbl_system_status.text()
    ws.close()
    assert not ws._telemetry_timer.isActive()

    win = DroneOptMainWindow()
    assert 1000 <= win._telemetry_timer.interval() <= 1500
    assert win._telemetry_timer.isActive()
    win.refresh_telemetry()
    assert "RAM:" in win.lbl_system_telemetry.text()
    win.close()
    assert not win._telemetry_timer.isActive()


def test_t_panel_tool_exclusivity_orange_highlight_and_clean_actor_lifecycle(qapp: QApplication) -> None:
    """Ensure T-Panel tools are mutually exclusive, orange-highlighted, and leave zero orphan actors."""
    assert qapp is not None
    studio = AerodynamicViewportStudio()
    try:
        assert studio.active_tool == "select"
        assert studio.tool_buttons["select"].isChecked()
        for btn in studio.tool_buttons.values():
            assert "#E87D0D" in btn.styleSheet()

        for tool in ("ruler", "streamlines", "probe", "slice"):
            studio.tool_buttons[tool].click()
            assert studio.active_tool == tool
            for k, btn in studio.tool_buttons.items():
                assert btn.isChecked() is (k == tool)

        # Populate actors from ruler, streamlines, probe, and slice, then reset to select
        studio.set_active_tool("ruler")
        studio.add_ruler_point((0.0, 0.0, 0.0))
        studio.add_ruler_point((0.25, 0.25, 0.0))
        assert len(studio.ruler_actors) >= 3

        studio.set_active_tool("streamlines")
        studio.update_streamline_rake(x_pos=0.05, visible=True)
        assert studio.rake_bar_actor is not None
        assert studio.rake_seeds_actor is not None

        studio.set_active_tool("slice")
        studio.apply_slice("X", 0.5, visible=True)
        assert studio.slice_plane_actor is not None
        assert studio.slice_frame_actor is not None

        studio.set_active_tool("select")
        assert studio.ruler_actors == []
        assert studio.rake_bar_actor is None
        assert studio.rake_seeds_actor is None
        assert studio.rake_vectors_actor is None
        assert studio.slice_plane_actor is None
        assert studio.slice_frame_actor is None
        assert studio.viewport_3d.current_probe_actor is None
        assert studio.viewport_3d.current_slice_actor is None
        assert studio.viewport_3d.current_streamlines_actor is None
        actor_names = set(studio.plotter.renderer.actors.keys())
        for orphan in (
            "studio_ruler_line",
            "studio_ruler_ticks",
            "studio_ruler_label",
            "studio_rake_bar",
            "studio_rake_seeds",
            "studio_rake_vectors",
            "studio_slice_plane",
            "studio_slice_frame",
        ):
            assert orphan not in actor_names
    finally:
        studio.close()


def test_t_panel_ruler_graduations_deltas_right_click_esc_and_metric_grid(qapp: QApplication) -> None:
    """Test 3D metric ruler graduations, HUD/N-Panel ΔX/ΔY/ΔZ readout, Right-Click/Esc reset, and grid."""
    assert qapp is not None
    studio = AerodynamicViewportStudio()
    try:
        studio.set_active_tool("ruler")
        studio._on_ruler_point_picked((0.0, 0.0, 0.0))
        assert len(studio.ruler_actors) >= 1

        dist = studio._on_ruler_point_picked((0.30, 0.40, 0.0))
        assert dist == pytest.approx(0.50, rel=1e-4)
        actor_names = set(studio.plotter.renderer.actors.keys())
        assert "studio_ruler_line" in actor_names
        assert "studio_ruler_ticks" in actor_names
        assert len(studio.ruler_actors) >= 4

        n_text = studio.lbl_ruler_readout.text()
        hud_text = studio.hud_overlay.lbl_probe_info.text()
        assert "500.0 mm" in n_text and "0.500 m" in n_text
        assert "ΔX=0.300" in n_text and "ΔY=0.400" in n_text and "ΔZ=0.000" in n_text
        assert "500.0 mm" in hud_text and "0.500 m" in hud_text
        assert "0.300, 0.400, 0.000" in hud_text

        # Right-click resets measurement while staying in ruler mode
        rmb = QMouseEvent(
            QEvent.Type.MouseButtonPress,
            QPointF(20.0, 20.0),
            QPointF(20.0, 20.0),
            Qt.MouseButton.RightButton,
            Qt.MouseButton.RightButton,
            Qt.KeyboardModifier.NoModifier,
        )
        studio.mousePressEvent(rmb)
        assert studio.active_tool == "ruler"
        assert studio.ruler_actors == []
        assert "studio_ruler_ticks" not in studio.plotter.renderer.actors

        # Escape exits ruler mode and removes fresh ruler measurement
        studio.add_ruler_point((0.1, 0.0, 0.0))
        studio.add_ruler_point((0.1, 0.2, 0.0))
        assert len(studio.ruler_actors) >= 3
        esc = QKeyEvent(QEvent.Type.KeyPress, Qt.Key.Key_Escape, Qt.KeyboardModifier.NoModifier)
        studio.keyPressEvent(esc)
        assert studio.active_tool == "select"
        assert studio.ruler_actors == []

        # Metric grid show/hide toggle synchronization
        assert studio.set_metric_grid_visible(False) is False
        assert studio.chk_metric_grid.isChecked() is False
        assert studio.set_metric_grid_visible(True) is True
        assert studio.chk_metric_grid.isChecked() is True
    finally:
        studio.close()


def test_t_panel_peigne_vlm_fallback_and_cfd_volume_streamlines(qapp: QApplication) -> None:
    """Test Peigne streamline rake in VLM-fallback mode and real 3D CFD volume mode."""
    assert qapp is not None
    studio = AerodynamicViewportStudio()
    try:
        studio.update_vlm_solution(
            {
                "spanwise": {
                    "y_m": np.linspace(-0.7, 0.7, 9),
                    "cl_local": np.linspace(0.25, 0.55, 9),
                }
            }
        )
        studio.set_active_tool("streamlines")
        assert studio.chk_rake_visible.isChecked()
        assert studio.rake_bar_actor is not None
        assert studio.rake_seeds_actor is not None
        assert studio.rake_vectors_actor is not None
        assert "studio_rake_vectors" in studio.plotter.renderer.actors
        assert "VLM" in studio.hud_overlay.lbl_probe_info.text()

        # Live N-Panel parameter updates keep single active actors cleanly
        studio.slider_rake_x.set_value(0.12)
        studio.slider_rake_n_seeds.set_value(16.0)
        assert studio.rake_bar_actor is not None
        assert studio.rake_vectors_actor is not None

        # Inject synthetic 3D CFD volume and verify CFD streamline mode
        studio.viewport_3d.mesh_volume = _make_sample_cfd_volume(studio.job_config)
        tubes = studio.update_streamline_rake(x_pos=0.05, z_pos=0.0, span_fraction=0.7, n_seeds=12, visible=True)
        assert tubes is not None
        assert studio.viewport_3d.current_streamlines_actor is not None
        assert "CFD 3D" in studio.hud_overlay.lbl_probe_info.text()

        studio.clear_streamlines()
        assert studio.rake_bar_actor is None
        assert studio.rake_seeds_actor is None
        assert studio.rake_vectors_actor is None
        assert studio.viewport_3d.current_streamlines_actor is None
    finally:
        studio.close()


def test_t_panel_point_probe_safe_empty_click_and_hud_scalars(qapp: QApplication) -> None:
    """Test Point Probe tolerates empty background clicks and formats XYZ + Cp/Mach/|V|/VLM scalars."""
    assert qapp is not None
    studio = AerodynamicViewportStudio()
    try:
        vlm_panels = {
            "front_left": np.array([[0.0, -0.2, 0.0], [0.0, 0.0, 0.0]]),
            "front_right": np.array([[0.0, 0.0, 0.0], [0.0, 0.2, 0.0]]),
            "back_right": np.array([[0.3, 0.0, 0.0], [0.3, 0.2, 0.0]]),
            "back_left": np.array([[0.3, -0.2, 0.0], [0.3, 0.0, 0.0]]),
            "delta_cp": np.array([0.42, 0.38]),
        }
        studio.update_vlm_solution(
            {"spanwise": {"y_m": np.array([-0.2, 0.0, 0.2]), "cl_local": np.array([0.35, 0.45, 0.35])}},
            vlm_panels=vlm_panels,
        )
        studio.set_active_tool("probe")
        assert studio.viewport_3d.point_pick_callback is None  # Point probe uses AerodynamicViewport3D internal probe

        # Empty background pick must never throw
        studio._on_probe_missed()
        assert "hors géométrie" in studio.hud_overlay.lbl_probe_info.text().lower()

        emitted: list[dict[str, Any]] = []
        studio.probePointSelected.connect(emitted.append)
        assert studio.viewport_3d.mesh_surface is not None
        raw_c = studio.viewport_3d.mesh_surface.center
        center = (float(raw_c[0]), float(raw_c[1]), float(raw_c[2]))
        payload = studio.probe_point(center)
        assert payload is not None
        assert studio.viewport_3d.current_probe_actor is not None
        assert len(emitted) == 1
        hud_text = studio.hud_overlay.lbl_probe_info.text()
        assert "Sonde (" in hud_text and ") m" in hud_text
        assert "Cp=" in hud_text
        assert "Mach=" in hud_text
        assert "|V|=" in hud_text
        assert "ΔCp_VLM=" in hud_text

        studio.clear_probe()
        assert studio.viewport_3d.current_probe_actor is None
    finally:
        studio.close()


def test_t_panel_dynamic_slice_geometry_and_cfd_no_orphan_actors(qapp: QApplication) -> None:
    """Test Dynamic Slice across geometric wing/tail/fins and 3D CFD volumes with zero duplicate actors."""
    assert qapp is not None
    job = JobConfig(
        tail=TailConfig(enabled=True, style="cone", length_m=0.35, mount_fins_on_tail=True),
        fins=FinConfig(enabled=True, layout="twin", span_fraction=0.45),
        propeller=PropellerConfig(enabled=True),
    )
    studio = AerodynamicViewportStudio(job=job)
    try:
        studio.set_active_tool("slice")
        assert studio.chk_clip_visible.isChecked()
        for axis in ("X", "Y", "Z"):
            studio.apply_slice(axis, 0.50, visible=True)
            studio.apply_slice(axis, 0.40, visible=True)
            assert studio.slice_plane_actor is not None
            assert studio.slice_frame_actor is not None
            assert studio.viewport_3d.current_slice_actor is not None

        # Verify N-Panel axis & slider controls do not leak duplicate slice actors
        before_count = len(studio.plotter.renderer.actors)
        studio.combo_clip_axis.setCurrentText("Y")
        for pos in (-0.20, 0.0, 0.20):
            studio.slider_clip_pos.set_value(pos)
        assert len(studio.plotter.renderer.actors) == before_count

        # Switch to 3D CFD volume slice
        studio.viewport_3d.mesh_volume = _make_sample_cfd_volume(job)
        slice_actor = studio.apply_slice("X", 0.5, visible=True)
        assert slice_actor is not None
        assert studio.viewport_3d.current_slice_actor is not None

        studio.clear_slice()
        assert studio.chk_clip_visible.isChecked() is False
        assert studio.slice_plane_actor is None
        assert studio.slice_frame_actor is None
        assert studio.viewport_3d.current_slice_actor is None
    finally:
        studio.close()


def test_properties_to_outliner_to_viewport_fins_tail_jet_pipeline(qapp: QApplication) -> None:
    """Verify full Properties -> Outliner -> Studio 3D actor & Eye/Wireframe wiring for Twin-Fin/Tail/Jet."""
    job = JobConfig(winglets=WingletConfig(enabled=True), propeller=PropellerConfig(enabled=True))
    ws = StudioWorkspaceManager(job=job)
    ws.resize(1280, 780)
    pe = ws.properties_editor
    oe = ws.outliner_editor
    vp = ws.viewport_studio
    try:
        # 1. Fin mode transitions: Aucune -> Simple dérive -> Double dérive
        pe.set_active_tab("appendages")
        pe.combo_fin_mode.setCurrentText("Aucune")
        qapp.processEvents()
        assert ws.job_config.fins.enabled is False
        assert vp.fins_actor is None
        fins_item = oe.find_item("fins")
        assert fins_item is not None and "(Aucune)" in fins_item.text(0)

        pe.combo_fin_mode.setCurrentText("Simple dérive")
        qapp.processEvents()
        assert ws.job_config.fins.enabled is True
        assert ws.job_config.fins.is_single is True
        assert vp.fins_actor is not None
        assert pe.sliders["fin_y_offset_m"].isHidden()
        assert "(Simple)" in oe.find_item("fins").text(0)

        pe.combo_fin_mode.setCurrentText("Double dérive")
        pe.sliders["fin_span_frac"].set_value(0.55)
        qapp.processEvents()
        assert ws.job_config.fins.enabled is True
        assert ws.job_config.fins.is_twin is True
        assert not pe.sliders["fin_y_offset_m"].isHidden()
        assert vp.fins_actor is not None
        fin_bounds = vp._part_meshes["fins"].bounds
        assert fin_bounds[2] < -0.10 and fin_bounds[3] > 0.10
        assert "(Double)" in oe.find_item("fins").text(0)

        # 2. TailConfig cone & boom_pod + mount_fins_on_tail
        pe.set_active_tab("propulsion")
        pe.sec_tail.set_section_enabled(True)
        pe.combo_tail_style.setCurrentText("boom_pod")
        pe.chk_mount_fins_on_tail.setChecked(True)
        qapp.processEvents()
        assert ws.job_config.tail.enabled is True
        assert ws.job_config.tail.style == "boom_pod"
        assert vp.tail_cone_actor is not None
        assert oe.find_item("tail_cone") is not None

        # 3. Propulsion switching: Jet (micro_turbine / edf) -> Propeller -> Glider ('none')
        idx_jet = pe.combo_propulsion_mode.findData("jet")
        assert idx_jet >= 0
        pe.combo_propulsion_mode.setCurrentIndex(idx_jet)
        qapp.processEvents()
        assert ws.job_config.active_propulsion_mode == "jet"
        assert vp.jet_nacelle_actor is not None
        assert vp.prop_hub_actor is None
        assert vp.prop_blades_actor is None
        assert not pe.sec_jet.isHidden()
        assert pe.sec_prop.isHidden()
        assert oe.find_item("jet_nacelle") is not None

        pe.combo_jet_subtype.setCurrentText("edf")
        pe.sliders["jet_thrust"].set_value(24.0)
        qapp.processEvents()
        assert ws.job_config.jet.subtype == "edf"
        assert vp.jet_nacelle_actor is not None

        idx_prop = pe.combo_propulsion_mode.findData("propeller")
        pe.combo_propulsion_mode.setCurrentIndex(idx_prop)
        qapp.processEvents()
        assert ws.job_config.active_propulsion_mode == "propeller"
        assert vp.jet_nacelle_actor is None
        assert vp.prop_hub_actor is not None
        assert vp.prop_blades_actor is not None

        # 4. Individual Outliner Eye & Wireframe toggles affect exact VTK actors
        for key, actor_attr in (
            ("winglets", "winglets_actor"),
            ("fins", "fins_actor"),
            ("tail_cone", "tail_cone_actor"),
            ("prop_hub", "prop_hub_actor"),
            ("prop_blades", "prop_blades_actor"),
        ):
            actor = getattr(vp, actor_attr)
            assert actor is not None
            oe.set_item_visibility(key, False)
            assert bool(actor.GetVisibility()) is False
            oe.set_item_visibility(key, True)
            assert bool(actor.GetVisibility()) is True

            assert oe.toggle_item_wireframe(key) is True
            assert actor.GetProperty().GetRepresentation() == 1
            assert oe.toggle_item_wireframe(key) is False
            assert actor.GetProperty().GetRepresentation() == 2

        idx_none = pe.combo_propulsion_mode.findData("none")
        pe.combo_propulsion_mode.setCurrentIndex(idx_none)
        qapp.processEvents()
        assert ws.job_config.active_propulsion_mode == "none"
        assert vp.prop_hub_actor is None
        assert vp.prop_blades_actor is None
        assert vp.jet_nacelle_actor is None

        # Also test Jet Eye & Wireframe toggle via the new jet+tail+twin-fin preset
        jet_preset_job = DRONE_PRESETS["Micro-Réacteur & Queue Double Dérive (1.6 m)"]()
        vp.set_job_config(jet_preset_job)
        assert vp.jet_nacelle_actor is not None
        vp.set_actor_visibility("jet_nacelle", False)
        assert bool(vp.jet_nacelle_actor.GetVisibility()) is False
        vp.set_actor_wireframe("jet_nacelle", True)
        assert vp.jet_nacelle_actor.GetProperty().GetRepresentation() == 1
    finally:
        ws.close()


def test_preview_flow_volume_has_physical_downwash_and_tip_vortex_rollup() -> None:
    """Verify _build_preview_flow_volume yields aft downwash, outboard upwash, and inward upper tip roll-up."""
    import math

    from droneopt.config import decode, planform
    from droneopt.desktop.editors.viewport_3d_studio import _build_preview_flow_volume

    job = JobConfig(winglets=WingletConfig(enabled=False))
    design = decode(job.start(), job.param_mode)
    pf = planform(design)
    xmin, xmax = float(np.min(pf.x_le)), float(np.max(pf.x_le + pf.c))
    half_span = 0.5 * float(pf.span)
    wing_box = pv.Box(bounds=(xmin, xmax, -half_span, half_span, -0.02, 0.02))

    v_inf = 18.0
    alpha_deg = 4.0
    vz_inf = v_inf * math.sin(math.radians(alpha_deg))
    grid = _build_preview_flow_volume(
        wing_box,
        v_cruise=v_inf,
        alpha_deg=alpha_deg,
        planform_data=pf,
        winglets=job.winglets,
        dihedral_deg=0.0,
        cl_target=0.55,
    )

    x_aft = xmax + 0.35
    probes = pv.PolyData(
        np.array(
            [
                [x_aft, 0.0, 0.0],  # Center wake: downwash expected
                [x_aft, half_span + 0.14, 0.0],  # Outboard of right tip core: upwash expected
                [x_aft, half_span, 0.08],  # Above right tip: inward vy < 0
                [x_aft, half_span, -0.08],  # Below right tip: outward vy > 0
            ],
            dtype=float,
        )
    )
    sampled = probes.sample(grid)
    vel = np.asarray(sampled.point_data["Velocity"], dtype=float)
    assert np.all(np.isfinite(vel))
    assert vel[0, 2] < vz_inf, f"Expected aft downwash at centerline, got vz={vel[0, 2]} vs vz_inf={vz_inf}"
    assert vel[1, 2] > vz_inf, f"Expected outboard upwash, got vz={vel[1, 2]} vs vz_inf={vz_inf}"
    assert vel[2, 1] < 0.0, f"Expected inward roll-up above right tip, got vy={vel[2, 1]}"
    assert vel[3, 1] > 0.0, f"Expected outward flow below right tip, got vy={vel[3, 1]}"
