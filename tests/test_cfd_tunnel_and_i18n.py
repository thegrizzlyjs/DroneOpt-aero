"""Regression tests for CFD Tunnel Twin-Boom propeller, streamline/slice scale, and i18n."""

from __future__ import annotations

import json
import os
import subprocess
import sys
from dataclasses import asdict
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.config import decode, planform
from droneopt.desktop.dialogs.language_dialog import LanguageSelectionDialog
from droneopt.desktop.i18n import get_language, set_language
from droneopt.desktop.launcher import _extract_cli_language
from droneopt.desktop.workspace_state import WorkspaceState, load_workspace_state, save_workspace_state
from droneopt.desktop.workspaces import WORKSPACES, StudioWorkspaceManager
from droneopt.presets import CIVIL_PRESETS
from droneopt.selection import PROFILE_WEIGHTS


def _write_synthetic_audited_case(case_dir: Path, *, x_te_root_m: float = 0.49144) -> tuple[Path, Path]:
    """Create a realistic 31 m farfield flow.vtu + 1.57 m aircraft surface_flow.vtu + metadata."""
    job = CIVIL_PRESETS["Endurance Twin-Boom"]()
    results_dir = case_dir / "results"
    results_dir.mkdir(parents=True, exist_ok=True)

    # 31.4 m farfield sphere-like hexahedral grid containing genuine 3D cells.
    grid = pv.ImageData(
        dimensions=(17, 17, 13),
        spacing=(31.4 / 16.0, 31.4 / 16.0, 31.4 / 12.0),
        origin=(-15.19, -15.70, -15.64),
    ).cast_to_unstructured_grid()
    pts = np.asarray(grid.points, dtype=float)
    vel = np.column_stack(
        [
            np.full(len(pts), 18.0),
            0.2 * np.sin(pts[:, 1]),
            0.8 * np.exp(-((pts[:, 0] - 0.3) ** 2 + pts[:, 2] ** 2)),
        ]
    )
    grid.point_data["Velocity"] = vel
    grid.point_data["Pressure_Coefficient"] = -0.35 * np.exp(-0.5 * (pts[:, 0] ** 2 + pts[:, 2] ** 2))
    grid.point_data["Mach"] = np.linalg.norm(vel, axis=1) / 340.3
    flow_path = results_dir / "flow.vtu"
    grid.save(str(flow_path))

    # Physical Twin-Boom surface mesh (wing + central pod + booms + H-tail extending to x=1.167 m).
    wing_box = pv.Box(bounds=(-0.189, x_te_root_m, -0.785, 0.785, -0.02, 0.04))
    pod_end = x_te_root_m + float(job.tail.length_m)
    pod_box = pv.Box(bounds=(x_te_root_m - 0.02, pod_end, -0.04, 0.04, -0.051, 0.06))
    htail_box = pv.Box(bounds=(1.02, 1.16744, -0.32, 0.32, 0.04, 0.163))
    surf = pv.merge([wing_box, pod_box, htail_box], merge_points=False).extract_surface(algorithm="dataset_surface")
    surf.point_data["Pressure_Coefficient"] = np.linspace(-0.8, 0.4, surf.n_points)
    surf.point_data["Mach"] = np.full(surf.n_points, 0.053)
    surf.point_data["Velocity_Magnitude"] = np.full(surf.n_points, 18.0)
    surf_path = results_dir / "surface_flow.vtu"
    surf.cast_to_unstructured_grid().save(str(surf_path))

    meta = {
        "propulsion_mode": "propeller",
        "reference": {"x_te_root_m": float(x_te_root_m)},
        "tail": asdict(job.tail),
        "propeller": asdict(job.propeller),
        "design": {"x": [float(v) for v in job.start()]},
    }
    (case_dir / "case_metadata.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    return flow_path, surf_path


def test_twin_boom_propeller_attached_to_pod_in_cfd_tunnel_with_slice(qtbot, tmp_path: Path) -> None:
    """Twin-Boom pusher propeller must stay attached to the central pod when loading CFD VTU + slice."""
    set_language("fr")
    job = CIVIL_PRESETS["Endurance Twin-Boom"]()
    flow_path, _surf_path = _write_synthetic_audited_case(tmp_path / "design_cfd_01", x_te_root_m=0.49144)

    studio = StudioWorkspaceManager(
        job=job,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        studio.set_workspace("CFD Tunnel")
        info = studio._load_vtu_into_viewport(flow_path)
        assert info is not None
        assert studio.viewport_studio.viewport_3d.propeller_mesh is not None

        studio.chk_slice.setChecked(True)
        QApplication.processEvents()

        pb = studio.viewport_studio.viewport_3d.propeller_mesh.bounds
        pod_end = 0.49144 + float(job.tail.length_m)
        assert 0.64 <= pb[0] <= pod_end + 0.05, f"Propeller detached from pod: bounds={pb}, pod_end={pod_end}"
        assert pb[1] <= 0.85, f"Propeller floated behind H-tail: bounds={pb}"
        z_center = 0.5 * (pb[4] + pb[5])
        assert z_center == pytest.approx(float(job.tail.z_offset_m), abs=0.04)

        # Verify Outliner visibility controls the attached CFD propeller actor
        assert studio.viewport_studio.prop_blades_actor is not None
        studio.viewport_studio.set_actor_visibility("prop_blades", False)
        assert studio.viewport_studio.prop_blades_actor.GetVisibility() == 0
        studio.viewport_studio.set_actor_visibility("prop_blades", True)
        assert studio.viewport_studio.prop_blades_actor.GetVisibility() == 1
    finally:
        studio.close_resources()


def test_audited_candidate_slice_and_streamlines_together_stay_aircraft_scale(qtbot, tmp_path: Path) -> None:
    """Slice plane and streamlines enabled together on an audited farfield candidate stay aircraft-scaled."""
    set_language("fr")
    job = CIVIL_PRESETS["Endurance Twin-Boom"]()
    flow_path, _surf_path = _write_synthetic_audited_case(tmp_path / "design_cfd_02", x_te_root_m=0.49144)

    studio = StudioWorkspaceManager(
        job=job,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        studio.set_workspace("CFD Tunnel")
        vp = studio.viewport_studio
        studio._last_cfd_rows = [{"id": "#CFD01", "x": [float(v) for v in job.start()]}]
        studio._last_cfd_vtu_paths = [flow_path]

        # Order A: load audited candidate, then enable slice and streamlines together
        studio._on_cfd_table_row_selected(0)
        studio.chk_slice.setChecked(True)
        studio.chk_streamlines.setChecked(True)
        QApplication.processEvents()

        def _assert_aircraft_scale() -> None:
            bounds = vp._active_scene_bounds()
            assert bounds is not None
            assert (bounds[3] - bounds[2]) < 2.5, f"Scene bounds exploded to farfield: {bounds}"

            sl = vp.viewport_3d.current_streamlines_mesh
            assert sl is not None and sl.n_cells > 0
            sl_b = sl.bounds
            assert (sl_b[3] - sl_b[2]) < 3.0, f"Streamlines y-span too large: {sl_b}"
            assert (sl_b[1] - sl_b[0]) < 4.5, f"Streamlines x-extent too large: {sl_b}"

            rake_actor = vp.plotter.renderer.actors.get("studio_rake_bar")
            assert rake_actor is not None
            rake_b = rake_actor.GetBounds()
            assert (rake_b[3] - rake_b[2]) < 2.0, f"Rake bar exploded: {rake_b}"

            slc = vp.viewport_3d.current_slice_mesh
            assert slc is not None and slc.n_cells > 0
            slc_b = slc.bounds
            assert (slc_b[3] - slc_b[2]) < 3.5, f"Slice y-span not clipped to aircraft window: {slc_b}"
            assert (slc_b[5] - slc_b[4]) < 3.5, f"Slice z-span not clipped to aircraft window: {slc_b}"
            assert "Pressure_Coefficient" in slc.point_data
            assert "Mach" in slc.point_data
            assert "Velocity_Magnitude" in slc.point_data

            plane_actor = vp.plotter.renderer.actors.get("studio_slice_plane")
            assert plane_actor is not None
            plane_b = plane_actor.GetBounds()
            assert (plane_b[3] - plane_b[2]) < 3.5, f"Slice gizmo plane exploded: {plane_b}"

        _assert_aircraft_scale()

        # Order B: reload audited candidate while both checkboxes are ALREADY checked
        studio._on_cfd_table_row_selected(0)
        QApplication.processEvents()
        _assert_aircraft_scale()

        # Also check fallback bounds guard when only a raw farfield surface exists
        vp.viewport_3d.mesh_surface = vp.viewport_3d.mesh_volume.extract_surface(algorithm="dataset_surface")
        guarded = vp._active_scene_bounds()
        pf = planform(decode(vp._current_vector, job.param_mode, job.mission))
        assert guarded is not None and (guarded[3] - guarded[2]) < 2.5 * float(pf.span)
    finally:
        studio.close_resources()


def test_startup_language_dialog_and_english_french_ui_switching(qtbot, tmp_path: Path) -> None:
    """Verify startup LanguageSelectionDialog, WorkspaceState persistence, CLI flag, and full EN/FR UI."""
    prev_lang = get_language()
    try:
        # 1. Dialog selection & pre-selection
        dlg_fr = LanguageSelectionDialog(initial_language="fr")
        qtbot.addWidget(dlg_fr)
        assert dlg_fr.selected_language == "fr"
        qtbot.mouseClick(dlg_fr.btn_en, Qt.MouseButton.LeftButton)
        assert dlg_fr.selected_language == "en"

        dlg_en = LanguageSelectionDialog(initial_language="en")
        qtbot.addWidget(dlg_en)
        assert dlg_en.selected_language == "en"

        # 2. WorkspaceState persistence roundtrip (schema_version unchanged)
        state_file = tmp_path / "workspace_state.json"
        st = WorkspaceState(language="en")
        save_workspace_state(st, state_file)
        loaded, used_fallback = load_workspace_state(state_file)
        assert used_fallback is False
        assert loaded.language == "en"

        # 3. CLI flag stripping
        cleaned, cli_lang = _extract_cli_language(["run_desktop.py", "--lang", "en", "-style", "Fusion"])
        assert cli_lang == "en"
        assert cleaned == ["run_desktop.py", "-style", "Fusion"]
        cleaned2, cli_lang2 = _extract_cli_language(["run_desktop.py", "--lang=fr"])
        assert cli_lang2 == "fr"
        assert cleaned2 == ["run_desktop.py"]

        # 4. Studio UI rendered in English while canonical keys stay intact
        set_language("en")
        studio_en = StudioWorkspaceManager(auto_persist_state=False, auto_eval_vlm_on_start=False)
        qtbot.addWidget(studio_en)
        try:
            assert studio_en.top_bar.btn_open_project.text() == "Open"
            assert studio_en.top_bar.btn_save_project.text() == "Save"
            assert studio_en.top_bar.btn_run_solver.text() == "▶ Run Solver"
            assert studio_en.top_bar.preset_selector.itemText(0) == "Presets"
            assert studio_en.top_bar.preset_selector.itemText(1) in CIVIL_PRESETS
            assert set(studio_en.top_bar.workspace_buttons.keys()) == set(WORKSPACES)
            assert set(studio_en.analytics_drawer.profiles.buttons.keys()) == set(PROFILE_WEIGHTS.keys())
            assert studio_en.analytics_drawer.profiles.buttons["Équilibré"].text() == "Balanced"
            assert studio_en.analytics_drawer.view_tabs.tabText(0) == "Optimization & Pareto"
            assert studio_en.analytics_drawer.view_tabs.tabText(1) == "2D/3D VLM Polars"
            assert studio_en.outliner_editor.find_item("collection_wing").text(0) == "Main Wing Collection"
            assert studio_en.outliner_editor.find_item("Collection Aile Principale") is not None
            assert studio_en.properties_editor.btn_run_nsga2.text() == "Run NSGA-II Optimization"
            assert "Airspeed V∞" in studio_en.properties_editor.sliders["v_cruise"].formatted_text()
            assert "Fins & Empennage" in studio_en.properties_editor.sec_fins.toggle_btn.text()
            assert studio_en.properties_editor.set_fin_mode("Twin Fins") == "Twin Fins"
            assert studio_en.properties_editor.job_config.fins.is_twin is True
            assert studio_en.chk_slice.text() == "Slice Plane"
            assert studio_en.cfd_drawer.btn_rerank_cfd.text() == "Re-rank Pareto (CFD)"
            assert studio_en.cfd_drawer.table.horizontalHeaderItem(0).text() == "Candidate"
            assert studio_en.timeline_editor.btn_loop.text() == "Loop"
        finally:
            studio_en.close_resources()

        # 5. Subprocess launcher honors DRONEOPT_LANG=en cleanly in offscreen mode without hanging
        env = {
            **os.environ,
            "QT_QPA_PLATFORM": "offscreen",
            "DRONEOPT_LANG": "en",
            "DRONEOPT_WORKSPACE_STATE": str(tmp_path / "launch_state.json"),
            "MPLCONFIGDIR": "/tmp/mpl",
        }
        script = (
            "from PySide6.QtWidgets import QApplication\n"
            "from droneopt.desktop import launcher\n"
            "from droneopt.desktop.i18n import get_language\n"
            "from droneopt.desktop.workspaces import StudioWorkspaceManager\n"
            "def _check():\n"
            "    wins = [w for w in QApplication.topLevelWidgets() if isinstance(w, StudioWorkspaceManager)]\n"
            "    assert wins and get_language() == 'en'\n"
            "    assert wins[0].top_bar.btn_open_project.text() == 'Open'\n"
            "    wins[0].close()\n"
            "    return 0\n"
            "QApplication.exec = staticmethod(_check)\n"
            "assert launcher.main(['run_desktop.py']) == 0\n"
        )
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=Path(__file__).resolve().parents[1],
            env=env,
            capture_output=True,
            text=True,
            timeout=60,
        )
        assert proc.returncode == 0, proc.stdout + proc.stderr
    finally:
        set_language(prev_lang)
