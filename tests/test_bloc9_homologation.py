"""End-to-end integration checks for the civil Studio configurations."""

from __future__ import annotations

import json
import math
import shutil
from pathlib import Path

from droneopt.cfd_runner import CfdOptions
from droneopt.cfd_su2_mesh import validate_su2_cfg_markers
from droneopt.config import JobConfig
from droneopt.desktop.workspaces import StudioWorkspaceManager
from droneopt.geometry_3d import inspect_su2_mesh
from droneopt.presets import CIVIL_PRESETS


def test_civil_collections_and_shading(qtbot) -> None:
    """Control individual tail and actuator surfaces across all four modes."""
    studio = StudioWorkspaceManager(
        CIVIL_PRESETS["Endurance Twin-Boom"](),
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        viewport, outliner = studio.viewport_studio, studio.outliner_editor
        assert viewport.tail_booms_actor is not None
        assert viewport.tail_empennage_actor is not None
        for mode in ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics"):
            viewport.set_shading_mode(mode)
            assert viewport.tail_booms_actor is not None
            assert viewport.tail_empennage_actor is not None
        outliner.set_item_visibility("tail_booms", False)
        assert not viewport.tail_booms_actor.GetVisibility()
        assert viewport.tail_empennage_actor.GetVisibility()
        outliner.toggle_item_wireframe("tail_empennage")
        assert viewport.tail_empennage_actor.GetProperty().GetRepresentationAsString() == "Wireframe"
        viewport.set_shading_mode("X-Ray")
        (disk,) = viewport._resolve_actors_for_key("actuator_disk")
        assert disk.GetVisibility()
        outliner.set_item_visibility("actuator_disk", False)
        assert not disk.GetVisibility()
        assert viewport.prop_blades_actor.GetVisibility()
    finally:
        studio.close()


def test_civil_import_vlm_fab_and_cfd(qtbot, tmp_path: Path) -> None:
    """Inject a small civil EDF, validate VLM, export, and check its powered SU2 case."""
    studio = StudioWorkspaceManager(auto_persist_state=False, auto_eval_vlm_on_start=False)
    qtbot.addWidget(studio)
    try:
        studio.top_bar.preset_selector.textActivated.emit("Planeur Pur")
        sheet = tmp_path / "civil.json"
        sheet.write_text(
            json.dumps(
                {
                    "kind": "motor",
                    "motor": {"family": "edf", "static_thrust_n": "8 N", "dry_mass_kg": "90 g", "power_w": "460 W"},
                }
            ),
            encoding="utf-8",
        )
        studio.open_import_datasheet(sheet)
        editor = studio.properties_editor.import_advanced_editor
        viewport = studio.viewport_studio
        editor.ghost_checkbox.setChecked(True)
        assert viewport._resolve_actors_for_key("import_ghost")
        editor.apply_button.click()
        assert not viewport._resolve_actors_for_key("import_ghost")
        studio._vlm_debounce_timer.stop()
        studio.top_bar.shadingSelected.emit("X-Ray")
        (enclosure,) = viewport._resolve_actors_for_key("engine_envelope")
        assert enclosure.GetVisibility()
        result = studio.evaluate_vlm(synchronous=True)
        assert isinstance(result, dict) and result["valid"]
        assert math.isfinite(result["x_cg_m"])
        studio.set_workspace("Export & Fab")
        exported = studio.export_panel.export_project_json(tmp_path / "project.v2.json")
        assert json.loads(exported.read_text(encoding="utf-8"))["schema_version"] == "2.0"
        assert JobConfig.from_json(str(exported)).to_dict() == studio.properties_editor.job_config.to_dict()
        assert studio.export_panel.export_stl(tmp_path / "civil.stl").stat().st_size > 84
        assert (
            "ISO-10303-21"
            in studio.export_panel.export_step(tmp_path / "civil.step").read_text(encoding="utf-8", errors="replace")[
                :100
            ]
        )

        solver = shutil.which("SU2_CFD")
        if solver is None:
            return
        opts = CfdOptions(
            solver_executable=solver,
            n_procs=1,
            max_iterations=5,
            farfield_radius=4.5,
            wall_mesh_size=0.06,
            farfield_mesh_size=1.5,
            output_paraview=False,
        )
        worker = studio.launch_cfd_audit(mode="current", output_dir=tmp_path / "audit", cfd_options=opts)
        assert worker is not None
        qtbot.waitUntil(lambda: bool(studio._last_cfd_results), timeout=120000)
        native = studio._last_cfd_results[0]
        assert native.status == "SUCCESS", native.error_message
        case = tmp_path / "audit" / "design_cfd_01"
        info = inspect_su2_mesh(case / "geometry" / "volume_mesh.su2", check_orientation=True)
        assert info["n_negative_volume_tets"] == info["n_misoriented_boundary_faces"] == 0
        assert {"jet_inlet", "jet_outlet"} <= info["markers"].keys()
        cfg = case / "0" / "su2_config.cfg"
        validate_su2_cfg_markers(cfg, info)
        assert {"SYSTEM_MEASUREMENTS= SI", "CONV_FIELD= DRAG"} <= set(cfg.read_text().splitlines())
    finally:
        studio.close()
