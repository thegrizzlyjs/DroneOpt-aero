"""Qt regression checks for the advanced civil mapping editor."""

from __future__ import annotations

import json

import pytest
from PySide6.QtWidgets import QWidget

from droneopt.config import JobConfig
from droneopt.desktop.editors.properties_editor import PropertiesEditor
from droneopt.desktop.workspaces import StudioWorkspaceManager


def _cell(editor, row, column):
    """Return one populated cell of the mapping table under test."""
    item = editor.mapping_table.item(row, column)
    assert item is not None
    return item


def test_import_tab_registered_in_properties_editor(qtbot) -> None:
    """Open the seventh rail icon and check the stacked page."""
    props = PropertiesEditor(JobConfig())
    qtbot.addWidget(props)
    props.tab_buttons["import_advanced"].click()
    assert props.stacked_layout.currentIndex() == 6
    assert props.active_tab_key == "import_advanced"


def test_mapping_table_live_unit_conversion(qtbot, tmp_path) -> None:
    """Change original imperial quantities without converting an SI value twice."""
    props = PropertiesEditor(JobConfig())
    qtbot.addWidget(props)
    editor = props.import_advanced_editor
    path = tmp_path / "civil.csv"
    path.write_text(
        "kind,motor.family,motor.length_m,motor.static_thrust_n,motor.dry_mass_kg\nmotor,edf,5 in,4 lbf,3 oz\n"
    )
    editor.load_file(path)
    row = editor.row_for_source("motor.length_m")
    assert float(_cell(editor, row, 3).text()) == pytest.approx(0.127)
    _cell(editor, row, 2).setText("cm")
    assert float(_cell(editor, row, 3).text()) == pytest.approx(0.05)


def test_atomic_injection_and_rollback(qtbot, tmp_path) -> None:
    """Apply a civil EDF datasheet via the workspace and restore the exact job."""
    studio = StudioWorkspaceManager(viewport=QWidget(), auto_persist_state=False, auto_eval_vlm_on_start=False)
    qtbot.addWidget(studio)
    before = studio.properties_editor.job_config.to_dict()
    path = tmp_path / "civil.json"
    path.write_text(
        json.dumps({"kind": "motor", "motor": {"family": "edf", "static_thrust_n": "4 lbf", "dry_mass_kg": "3 oz"}})
    )
    studio.open_import_datasheet(path)
    editor = studio.properties_editor.import_advanced_editor
    editor.apply_button.click()
    job = studio.properties_editor.job_config
    assert job.active_propulsion_mode == "jet" and job.jet.subtype == "edf"
    assert job.jet.thrust_static_n == pytest.approx(17.79288646)
    assert job.jet.dry_mass_kg == pytest.approx(0.08504857)
    assert studio.properties_editor.sliders["jet_thrust"].value == pytest.approx(job.jet.thrust_static_n)
    editor.rollback_button.click()
    assert studio.properties_editor.job_config.to_dict() == before
    studio.close()


def test_ghost_overlay_actor_lifecycle(qtbot) -> None:
    """Replace and remove the named ghost actor without touching the model actors."""
    import pyvista as pv

    from droneopt.desktop.editors.viewport_3d_studio import AerodynamicViewportStudio

    viewport = AerodynamicViewportStudio()
    qtbot.addWidget(viewport)
    assert viewport.plotter is not None
    plotter = viewport.plotter
    before = set(plotter.renderer.actors)
    mesh = pv.Sphere(radius=0.05)
    viewport.set_import_ghost(True, {"mesh": mesh})
    actor = plotter.renderer.actors["studio_import_ghost"]
    assert actor.GetProperty().GetOpacity() == pytest.approx(0.35)
    viewport.set_import_ghost(True, {"mesh": mesh, "warning": True})
    assert set(plotter.renderer.actors) == before | {"studio_import_ghost"}
    viewport.set_import_ghost(False, None)
    assert set(plotter.renderer.actors) == before
    viewport.close()


def test_mapping_profile_applies_to_next_file(qtbot, tmp_path) -> None:
    """Save units and locks, then load the profile before opening its next source."""
    props = PropertiesEditor(JobConfig())
    qtbot.addWidget(props)
    first = props.import_advanced_editor
    source = tmp_path / "source.json"
    source.write_text(json.dumps({"kind": "motor", "motor": {"family": "edf", "length_m": "5 in"}}))
    first.load_file(source)
    row = first.row_for_source("motor.length_m")
    _cell(first, row, 2).setText("cm")
    profile = tmp_path / "civil.mapping.json"
    first.save_profile(profile)
    next_props = PropertiesEditor(JobConfig())
    qtbot.addWidget(next_props)
    second = next_props.import_advanced_editor
    second.load_profile(profile)
    second.load_file(source)
    assert float(_cell(second, second.row_for_source("motor.length_m"), 3).text()) == pytest.approx(0.05)
