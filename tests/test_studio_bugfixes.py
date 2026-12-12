"""Tests unitaires et d'intégration pour télémétrie CPU/RAM, outils T-Panel et correctifs SU2_CFD."""

from __future__ import annotations

import math
import os
import sys
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.cfd_runner import (
    CFDConfig,
    CfdOptions,
    _effective_su2_mpi_procs,
    _render_su2_config,
    compute_rans_boundary_conditions,
    extract_su2_cfg_markers,
    extract_su2_error_summary,
    run_su2_simulation,
    validate_su2_cfg_markers,
)
from droneopt.config import JobConfig, PropellerConfig
from droneopt.desktop.editors.analytics_drawer import AnalyticsDrawer
from droneopt.desktop.editors.viewport_3d_studio import AerodynamicViewportStudio
from droneopt.desktop.tabs.pareto_cfd_tab import ParetoCfdTab
from droneopt.desktop.workspaces import StudioWorkspaceManager, SystemTelemetrySampler


def _create_mock_script(path: Path, body: str) -> Path:
    """Create an executable mock CLI script backed by the active Python interpreter."""
    if sys.platform == "win32":
        py_path = path.with_suffix(".py")
        py_path.write_text(body, encoding="utf-8", newline="\n")
        cmd_path = path.with_suffix(".cmd")
        cmd_path.write_text(
            f'@echo off\r\n"{sys.executable}" "{py_path}" %*\r\n',
            encoding="utf-8",
        )
        return cmd_path
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8", newline="\n")
    os.chmod(path, 0o755)
    return path


def _write_minimal_valid_su2(path: Path, *, include_actdisk: bool = False) -> Path:
    """Write a minimal positive-volume 1-tetrahedron ASCII SU2 mesh for fast unit tests."""
    markers = [
        "MARKER_TAG= WALL\nMARKER_ELEMS= 1\n5 0 1 2\n",
        "MARKER_TAG= FARFIELD\nMARKER_ELEMS= 1\n5 0 3 1\n",
    ]
    if include_actdisk:
        markers.extend(
            [
                "MARKER_TAG= actdisk_inlet\nMARKER_ELEMS= 1\n5 0 2 3\n",
                "MARKER_TAG= actdisk_outlet\nMARKER_ELEMS= 1\n5 1 3 2\n",
                "MARKER_TAG= actdisk_rim\nMARKER_ELEMS= 1\n5 0 1 2\n",
            ]
        )
    content = (
        "NDIME= 3\n"
        "NELEM= 1\n"
        "10 0 1 2 3 0\n"
        "NPOIN= 4\n"
        "0.0 0.0 0.0 0\n"
        "1.0 0.0 0.0 1\n"
        "0.0 1.0 0.0 2\n"
        "0.0 0.0 1.0 3\n"
        f"NMARK= {len(markers)}\n" + "".join(markers)
    )
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(content, encoding="utf-8")
    return path


# --------------------------------------------------------------------------- #
# 1. Télémétrie temps réel CPU / RAM (QTimer + cycle de vie closeEvent)
# --------------------------------------------------------------------------- #
def test_system_telemetry_sampler_and_realtime_timer_lifecycle(qtbot, monkeypatch: pytest.MonkeyPatch) -> None:
    """Valide l'échantillonneur CPU/RAM non bloquant, le QTimer actif et son arrêt dans closeEvent."""
    sampler = SystemTelemetrySampler()
    snap1 = sampler.sample()
    snap2 = sampler.sample()
    assert "CPU:" in snap1["text"] and "RAM:" in snap1["text"]
    assert "CPU:" in snap2["text"] and "RAM:" in snap2["text"]
    assert snap2["tooltip"]

    studio = StudioWorkspaceManager(
        job=JobConfig(name="telemetry_test"),
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        # Le timer de télémétrie doit être démarré automatiquement avec un intervalle 1–2 s
        assert studio._telemetry_timer.isActive() is True
        assert 1000 <= studio._telemetry_timer.interval() <= 2000

        # Simuler une variation en temps réel (ex. pic CPU/RAM pendant NSGA-II / SU2_CFD)
        ticks = iter(
            [
                {
                    "cpu_pct": 12.0,
                    "ram_used_gb": 8.0,
                    "ram_total_gb": 32.0,
                    "proc_rss_gb": 0.4,
                    "text": "CPU: 12%  RAM: 8.0/32G",
                    "tooltip": "tick 1",
                },
                {
                    "cpu_pct": 87.0,
                    "ram_used_gb": 11.4,
                    "ram_total_gb": 32.0,
                    "proc_rss_gb": 0.6,
                    "text": "CPU: 87%  RAM: 11.4/32G",
                    "tooltip": "tick 2",
                },
            ]
        )
        observed: list[str] = []

        def fake_sample() -> dict[str, Any]:
            """Return deterministic sequential telemetry ticks for timer verification."""
            snap = next(
                ticks,
                {
                    "cpu_pct": 87.0,
                    "ram_used_gb": 11.4,
                    "ram_total_gb": 32.0,
                    "proc_rss_gb": 0.6,
                    "text": "CPU: 87%  RAM: 11.4/32G",
                    "tooltip": "tick 2",
                },
            )
            observed.append(str(snap["text"]))
            return snap

        monkeypatch.setattr(studio.top_bar._telemetry_sampler, "sample", fake_sample)
        studio._telemetry_timer.setInterval(40)
        qtbot.waitUntil(lambda: len(observed) >= 2, timeout=3000)
        QApplication.processEvents()
        assert studio.top_bar.lbl_system_status.text() == "CPU: 87%  RAM: 11.4/32G"
        assert studio.top_bar.lbl_system_status.toolTip() == "tick 2"
    finally:
        # Fermeture via close() => closeEvent doit stopper proprement _telemetry_timer
        studio.close()
        QApplication.processEvents()

    assert studio._telemetry_timer.isActive() is False


# --------------------------------------------------------------------------- #
# 2. Outils T-Panel : Règle métrique, Peigne, Sonde ponctuelle, Plan de coupe
# --------------------------------------------------------------------------- #
def test_t_panel_metric_ruler_interaction_and_cleanup(qtbot) -> None:
    """Valide l'état actif #E87D0D, la mesure 2 points 3D, le clic vide et le nettoyage VTK."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        ruler_btn = studio.tool_buttons["ruler"]
        assert "#E87D0D" in ruler_btn.styleSheet()

        ruler_btn.click()
        QApplication.processEvents()
        assert studio.active_tool == "ruler"
        assert ruler_btn.isChecked() is True
        assert studio.viewport_3d.point_pick_callback is not None

        # Clic dans le vide => aucun crash, message HUD explicite
        assert studio._on_ruler_point_picked(None) is None
        assert "hors géométrie" in studio.hud_overlay.lbl_probe_info.text().lower()

        # Pose de 2 points 3D => création des acteurs VTK et émission du signal
        measured: list[float] = []
        studio.rulerMeasured.connect(measured.append)
        assert studio.add_ruler_point((0.0, -0.5, 0.0)) is None
        assert "studio_ruler_p1" in studio.plotter.actors

        dist = studio.add_ruler_point((0.0, 0.5, 0.0))
        assert dist == pytest.approx(1.0, abs=1e-6)
        assert measured == [pytest.approx(1.0, abs=1e-6)]
        assert "studio_ruler_p1" in studio.plotter.actors
        assert "studio_ruler_p2" in studio.plotter.actors
        assert "studio_ruler_line" in studio.plotter.actors
        assert "1.000 m" in studio.hud_overlay.lbl_probe_info.text()
        assert "1.000 m" in studio.lbl_ruler_readout.text()

        # Quitter l'outil via Escape => retour à select + suppression propre des acteurs VTK
        qtbot.keyClick(studio, Qt.Key.Key_Escape)
        QApplication.processEvents()
        assert studio.active_tool == "select"
        assert studio.ruler_actors == []
        for actor_name in ("studio_ruler_p1", "studio_ruler_p2", "studio_ruler_line"):
            assert actor_name not in studio.plotter.actors
    finally:
        studio.close_resources()


def test_t_panel_peigne_streamlines_controls_and_cleanup(qtbot) -> None:
    """Valide l'outil Peigne (rake + streamlines preview 3D), les réglages N-Panel et le nettoyage."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.tool_buttons["streamlines"].click()
        QApplication.processEvents()

        assert studio.active_tool == "streamlines"
        assert studio.rake_bar_actor is not None
        assert studio.rake_seeds_actor is not None
        assert studio.viewport_3d.current_streamlines_actor is not None
        assert studio.viewport_3d.current_streamlines_raw is not None
        assert studio.viewport_3d.current_streamlines_raw.n_cells > 0
        assert "studio_rake_bar" in studio.plotter.actors
        assert "studio_rake_seeds" in studio.plotter.actors
        assert "cfd_streamlines" in studio.plotter.actors

        # Ajuster paramètres N-Panel (position X/Z, largeur, nombre de sondes, visibilité)
        studio.slider_rake_x.set_value(0.15, emit=True)
        studio.slider_rake_z.set_value(0.02, emit=True)
        studio.slider_rake_n_seeds.set_value(16.0, emit=True)
        QApplication.processEvents()
        assert "16 lignes" in studio.hud_overlay.lbl_probe_info.text()

        # Masquage explicite via case de visibilité
        studio.chk_rake_visible.setChecked(False)
        QApplication.processEvents()
        assert studio.rake_bar_actor is None
        assert studio.viewport_3d.current_streamlines_actor is None
        assert "studio_rake_bar" not in studio.plotter.actors
        assert "cfd_streamlines" not in studio.plotter.actors

        # Ré-affichage puis changement d'outil => nettoyage complet
        studio.chk_rake_visible.setChecked(True)
        QApplication.processEvents()
        assert studio.viewport_3d.current_streamlines_actor is not None

        studio.set_active_tool("select")
        QApplication.processEvents()
        assert studio.rake_bar_actor is None
        assert studio.rake_seeds_actor is None
        assert studio.viewport_3d.current_streamlines_actor is None
        for actor_name in ("studio_rake_bar", "studio_rake_seeds", "cfd_streamlines"):
            assert actor_name not in studio.plotter.actors
    finally:
        studio.close_resources()


def test_t_panel_point_probe_empty_click_and_cleanup(qtbot) -> None:
    """Valide la Sonde ponctuelle : clic dans le vide sans crash, lecture Cp/|V|/δ et nettoyage."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.tool_buttons["probe"].click()
        QApplication.processEvents()
        assert studio.active_tool == "probe"
        assert studio.viewport_3d.probe_enabled is True

        # Clic dans le vide (coin haut-gauche hors maillage) => None sans exception
        miss = studio.viewport_3d.pick_display_point(2, 2, qt_coords=True)
        assert miss is None

        # Sonde sur un point valide de l'aile => Cp, |V|, δ affichés dans le HUD sans probe_osd VTK
        mesh = studio.viewport_3d.mesh_surface
        assert mesh is not None
        raw_pt = mesh.points[mesh.n_points // 2]
        pt = (float(raw_pt[0]), float(raw_pt[1]), float(raw_pt[2]))
        res = studio.probe_point(pt)
        assert res is not None
        assert math.isfinite(res["Cp"])
        assert math.isfinite(res["Velocity_Magnitude"])
        assert "probe_marker" in studio.plotter.actors
        assert "probe_osd" not in studio.plotter.actors
        assert "|V|=" in studio.hud_overlay.lbl_probe_info.text()

        # Changement d'outil => marqueur sonde et HUD nettoyés
        studio.set_active_tool("select")
        QApplication.processEvents()
        assert studio.viewport_3d.probe_enabled is False
        assert studio.viewport_3d.current_probe_actor is None
        assert "probe_marker" not in studio.plotter.actors
        assert studio.hud_overlay.lbl_probe_info.isVisible() is False

        # Tolérance complète quand aucun maillage n'est chargé
        studio.viewport_3d.clear_scene()
        studio.set_active_tool("probe")
        assert studio.viewport_3d.pick_display_point(100, 100, qt_coords=True) is None
        assert studio.probe_point((0.1, 0.0, 0.0)) is None
    finally:
        studio.close_resources()


def test_t_panel_dynamic_slice_controls_empty_mesh_and_cleanup(qtbot) -> None:
    """Valide le Plan de coupe dynamique : gizmo translucide, axes X/Y/Z, scène vide et nettoyage."""
    studio = AerodynamicViewportStudio()
    qtbot.addWidget(studio)
    studio.resize(960, 620)
    studio.show()
    qtbot.waitExposed(studio)

    try:
        studio.tool_buttons["slice"].click()
        QApplication.processEvents()
        assert studio.active_tool == "slice"
        assert studio.chk_clip_visible.isChecked() is True
        assert studio.slice_plane_actor is not None
        assert "studio_slice_plane" in studio.plotter.actors

        for axis in ("X", "Y", "Z"):
            studio.combo_clip_axis.setCurrentText(axis)
            mid = 0.5 * (studio.slider_clip_pos.min_val + studio.slider_clip_pos.max_val)
            studio.slider_clip_pos.set_value(mid, emit=True)
            QApplication.processEvents()
            assert studio.slice_plane_actor is not None
            assert f"Plan de coupe : {axis} =" in studio.hud_overlay.lbl_probe_info.text()

        # Changement d'outil => retrait propre du plan de coupe et du contour
        studio.set_active_tool("select")
        QApplication.processEvents()
        assert studio.slice_plane_actor is None
        assert studio.slice_frame_actor is None
        assert studio.viewport_3d.current_slice_actor is None
        for actor_name in ("cfd_slice", "studio_slice_plane", "studio_slice_frame"):
            assert actor_name not in studio.plotter.actors

        # Scène sans maillage ni champ scalaire => aucun plantage
        studio.viewport_3d.clear_scene()
        studio.set_active_tool("slice")
        studio.slider_clip_pos.set_value(0.25, emit=True)
        assert studio.apply_slice("X", 0.5, visible=True) is None
    finally:
        studio.close_resources()


# --------------------------------------------------------------------------- #
# 3. SU2_CFD : configuration disque actuateur, marqueurs, MPI et logs d'erreur
# --------------------------------------------------------------------------- #
def test_su2_config_uses_nts_ducros_with_actuator_disk_and_fd_without() -> None:
    """Actuator disk selects stable NTS_DUCROS at low Mach while clean wing keeps FD."""
    cfg = CFDConfig(design_id="actdisk_stab", v_inf_ms=16.0, alpha_deg=3.0)
    bc = compute_rans_boundary_conditions(cfg, ref_chord_m=0.25)
    assert bc.mach < 0.3

    cfg_clean = _render_su2_config(cfg, bc, s_ref=0.32, c_ref=0.25, x_cg_m=0.18, propeller=None)
    assert "ROE_LOW_DISSIPATION= FD" in cfg_clean
    assert "MARKER_ACTDISK=" not in cfg_clean

    prop = PropellerConfig(enabled=True, diameter_m=0.254, hub_diameter_m=0.035)
    cfg_prop = _render_su2_config(cfg, bc, s_ref=0.32, c_ref=0.25, x_cg_m=0.18, propeller=prop, cd_vlm=0.025)
    assert "ROE_LOW_DISSIPATION= NTS_DUCROS" in cfg_prop
    assert "ROE_LOW_DISSIPATION= FD" not in cfg_prop
    assert "MARKER_ACTDISK=" in cfg_prop
    assert "ACTDISK_DOUBLE_SURFACE= YES" in cfg_prop


def test_su2_cfg_marker_validation_catches_missing_markers(tmp_path: Path) -> None:
    """validate_su2_cfg_markers detects missing or empty markers before launching SU2_CFD."""
    cfg_path = tmp_path / "su2_config.cfg"
    cfg_path.write_text(
        "MARKER_HEATFLUX= ( WALL, 0.0 )\n"
        "MARKER_FAR= ( FARFIELD )\n"
        "MARKER_EULER= ( actdisk_rim )\n"
        "MARKER_ACTDISK= ( actdisk_inlet, actdisk_outlet, 0.0, 0.0, 0.0, 26.0, 0.0, 0.0 )\n",
        encoding="utf-8",
    )
    parsed = extract_su2_cfg_markers(cfg_path)
    assert parsed == {"WALL", "FARFIELD", "actdisk_rim", "actdisk_inlet", "actdisk_outlet"}

    # Maillage sans marqueurs actdisk => RuntimeError explicite
    with pytest.raises(RuntimeError, match="actdisk_inlet"):
        validate_su2_cfg_markers(cfg_path, {"markers": {"WALL": 100, "FARFIELD": 50}})

    # Maillage complet => valide sans exception
    validate_su2_cfg_markers(
        cfg_path,
        {
            "markers": {
                "WALL": 100,
                "FARFIELD": 50,
                "actdisk_inlet": 20,
                "actdisk_outlet": 20,
                "actdisk_rim": 10,
            }
        },
    )


def test_su2_error_log_extraction_strips_mpi_abort_boilerplate(tmp_path: Path) -> None:
    """extract_su2_error_summary surfaces the real SU2 divergence error instead of MPI_ABORT footer."""
    sample_log = """
|          70|    1.089337|    2.025628|-1335.074017| -393.959706|  307.470920|
|          71|    1.111777|    2.035674|-1550.195878| -434.579067|  370.522441|


Error in "void CSolver::SetResidual_RMS(const CGeometry *, const CConfig *, bool)":
-------------------------------------------------------------------------
SU2 has diverged (NaN detected).
------------------------------ Error Exit -------------------------------


--------------------------------------------------------------------------
MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD
  Proc: [[52793,0],0]
  Errorcode: 1

NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.
You may or may not see output from other processes, depending on
exactly when Open MPI kills them.
--------------------------------------------------------------------------
"""
    log_path = tmp_path / "solver.log"
    log_path.write_text(sample_log, encoding="utf-8")

    summary = extract_su2_error_summary(sample_log, log_path=log_path)
    assert "SU2 has diverged (NaN detected)." in summary
    assert "SetResidual_RMS" in summary
    assert "71" in summary
    assert "NOTE: invoking MPI_ABORT" not in summary
    assert "You may or may not see output" not in summary
    assert "solver.log" in summary


def test_run_su2_simulation_surfaces_real_error_and_caps_mpi_ranks(tmp_path: Path) -> None:
    """run_su2_simulation surfaces SU2 root-cause logs on exit 1 and falls back on PMIx crash."""
    assert _effective_su2_mpi_procs(4, nelem=5000, mpirun_executable="/usr/bin/mpirun") == 1
    assert _effective_su2_mpi_procs(4, nelem=100000, mpirun_executable="/usr/bin/mpirun") >= 2

    # 1. Mock SU2_CFD qui échoue avec erreur réelle + bannière MPI_ABORT
    case_dir = tmp_path / "fail_case"
    _write_minimal_valid_su2(case_dir / "geometry" / "volume_mesh.su2")
    cfg_file = case_dir / "0" / "su2_config.cfg"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("SOLVER= RANS\nMARKER_HEATFLUX= ( WALL, 0.0 )\nMARKER_FAR= ( FARFIELD )\n", encoding="utf-8")

    mock_fail = tmp_path / "mock_su2_fail.py"
    mock_fail.write_text(
        """import sys
print('|           5|   -1.200000|    0.500000|    0.410000|    0.030000|   -0.010000|')
print('Error in "void CSolver::SetResidual_RMS(...)":')
print('-------------------------------------------------------------------------')
print('SU2 has diverged (NaN detected).')
print('------------------------------ Error Exit -------------------------------')
print('--------------------------------------------------------------------------')
print('MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD')
print('  Errorcode: 1')
print('NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.')
print('You may or may not see output from other processes, depending on')
print('exactly when Open MPI kills them.')
print('--------------------------------------------------------------------------')
sys.exit(1)
""",
        encoding="utf-8",
    )

    with pytest.raises(RuntimeError) as exc_info:
        run_su2_simulation(
            case_dir,
            cfg_file,
            cfd_options=CfdOptions(
                max_iterations=10,
                preferred_solver="su2",
                solver_executable=str(mock_fail),
                n_procs=1,
            ),
        )
    err_str = str(exc_info.value)
    assert "SU2 has diverged (NaN detected)." in err_str
    assert "NOTE: invoking MPI_ABORT" not in err_str

    # 2. Mock mpirun qui plante au démarrage (PMIx segfault) => bascule automatique en série SU2_CFD
    bin_dir = tmp_path / "mock_mpi_bin"
    bin_dir.mkdir()
    _create_mock_script(
        bin_dir / "mpirun",
        """import sys
print('[host:123] Signal: Segmentation fault: 11 (11)', file=sys.stderr)
print('[host:123] [1] libpmix.2.dylib _iofdeliver', file=sys.stderr)
print('prterun detected that one or more processes exited with non-zero status', file=sys.stderr)
sys.exit(139)
""",
    )
    _create_mock_script(
        bin_dir / "SU2_CFD",
        """from pathlib import Path
Path('results').mkdir(parents=True, exist_ok=True)
print('|           1|   -3.500000|   -2.100000|    0.350000|    0.022000|   -0.010000|')
print('All convergence criteria satisfied.')
""",
    )

    case_mpi = tmp_path / "mpi_fallback_case"
    _write_minimal_valid_su2(case_mpi / "geometry" / "volume_mesh.su2")
    cfg_mpi = case_mpi / "0" / "su2_config.cfg"
    cfg_mpi.parent.mkdir(parents=True, exist_ok=True)
    cfg_mpi.write_text("SOLVER= RANS\nMARKER_HEATFLUX= ( WALL, 0.0 )\nMARKER_FAR= ( FARFIELD )\n", encoding="utf-8")

    # Simuler un grand maillage pour forcer eff_procs > 1 avant le fallback série
    from droneopt import cfd_runner

    orig_inspect = cfd_runner.inspect_su2_mesh

    def fake_large_inspect(path: Path | str, **kwargs: Any) -> dict[str, Any]:
        """Simulate a large mesh element count so MPI rank allocation selects 2 ranks."""
        info = orig_inspect(path, **kwargs)
        info["nelem"] = 90000
        return info

    monkeypatch_ctx = pytest.MonkeyPatch()
    monkeypatch_ctx.setattr(cfd_runner, "inspect_su2_mesh", fake_large_inspect)
    try:
        logs: list[str] = []
        out = run_su2_simulation(
            case_mpi,
            cfg_mpi,
            cfd_options=CfdOptions(
                max_iterations=10,
                preferred_solver="su2",
                solver_search_path=str(bin_dir),
                n_procs=2,
            ),
            log_callback=logs.append,
        )
        assert out["returncode"] == 0
        assert any("bascule automatique en exécution série" in ln for ln in logs)
    finally:
        monkeypatch_ctx.undo()


def test_analytics_drawer_scatter_hover_and_click_handle_numpy_arrays(qtbot) -> None:
    """Vérifie que sigHovered/sigClicked et update_vlm_polar gèrent des ndarray vides ou multi-éléments."""
    drawer = AnalyticsDrawer()
    qtbot.addWidget(drawer)
    candidates = [
        {"id": "#001", "CD": 0.018, "CL_cruise": 0.48, "mass_kg": 1.8},
        {"id": "#002", "CD": 0.022, "CL_cruise": 0.56, "mass_kg": 2.1},
    ]
    drawer.set_pareto_candidates(candidates)
    QApplication.processEvents()

    hovered: list[dict[str, Any]] = []
    clicked: list[dict[str, Any]] = []
    drawer.candidateHovered.connect(hovered.append)
    drawer.candidateSelected.connect(clicked.append)

    spots = drawer.pareto_scatter.points()
    assert len(spots) == 2

    # PyQtGraph émet un ndarray vide quand la souris quitte un point : ne doit pas lever ValueError
    drawer._on_scatter_hovered(drawer.pareto_scatter, np.array([], dtype=object))
    drawer._on_scatter_clicked(drawer.pareto_scatter, np.array([], dtype=object))
    assert hovered == []
    assert clicked == []

    # Un ndarray à 1 élément ou plusieurs éléments ne doit pas lever ValueError non plus
    drawer._on_scatter_hovered(drawer.pareto_scatter, np.array([spots[0]], dtype=object))
    assert len(hovered) == 1 and hovered[-1]["id"] == "#001"

    # Sortir puis re-survoler le même point réactive bien le hover
    drawer._on_scatter_hovered(drawer.pareto_scatter, np.array([], dtype=object))
    drawer._on_scatter_hovered(drawer.pareto_scatter, np.array([spots[0], spots[1]], dtype=object))
    assert len(hovered) == 2 and hovered[-1]["id"] == "#001"

    drawer._on_scatter_clicked(drawer.pareto_scatter, np.array([spots[1], spots[0]], dtype=object))
    assert len(clicked) == 1 and clicked[-1]["id"] == "#002"

    # Vérifier également update_vlm_polar avec des ndarray numpy
    drawer.update_vlm_polar(
        {
            "alphas_deg": np.array([-2.0, 0.0, 4.0]),
            "CL": np.array([0.05, 0.25, 0.65]),
            "Cm": np.array([0.01, 0.0, -0.02]),
            "CD": np.array([0.015, 0.018, 0.028]),
            "LD": np.array([3.3, 13.8, 23.2]),
            "spanwise": {
                "y": np.array([0.0, 0.5, 1.0]),
                "cl": np.array([0.5, 0.45, 0.2]),
                "cl_max": np.array([1.1, 1.1, 1.0]),
            },
        }
    )

    # Vérifier le même garde-fou dans l'onglet classique ParetoCfdTab
    tab = ParetoCfdTab()
    qtbot.addWidget(tab)
    tab.populate_pareto_results(candidates)
    tab._on_scatter_clicked(tab.scatter_item, np.array([], dtype=object))
    tab_spots = tab.scatter_item.points()
    tab._on_scatter_clicked(tab.scatter_item, np.array([tab_spots[1], tab_spots[0]], dtype=object))
    assert tab.selected_candidate is not None
    assert tab.selected_candidate["id"] == "#002"
