"""Regression coverage for the Studio installed mass inventory."""

from pathlib import Path

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QDialogButtonBox, QPushButton

from droneopt.config import JobConfig, MassBreakdown, MassInventoryItem, decode, planform
from droneopt.desktop.editors.mass_inventory_editor import MassInventoryEditor
from droneopt.desktop.workspaces import StudioWorkspaceManager
from droneopt.evaluate import evaluate_design
from droneopt.presets import CIVIL_PRESETS
from droneopt.service import (
    build_certification_report_markdown,
    export_hardware_config_json,
    import_hardware_config_bytes,
)
from droneopt.structure import compute_mass_and_cg
from droneopt.validation import validate_design


def test_installed_mass_inventory_drives_vlm_and_exports() -> None:
    """Installed lots alone determine mass, moments, inertia and report rows."""
    job = CIVIL_PRESETS["FPV Blended Pusher"]()
    items = [
        MassInventoryItem("airframe", "Voilure", 0.80, 0.10, provisional=False),
        MassInventoryItem("controls", "Servos", 0.10, 0.30, 0.10, 0.05, quantity=2, provisional=False),
        MassInventoryItem("variable", "Batterie de rechange", 0.60, 0.30, installed=False),
    ]
    job.mass_breakdown = MassBreakdown(enabled=True, detailed=True, items=items)
    assert job.mass_breakdown.category_totals_kg()["variable"] == 0
    assert job.mass_breakdown.category_totals_kg()["controls"] == pytest.approx(0.20)
    assert JobConfig.from_dict(job.to_dict()).mass_breakdown == job.mass_breakdown

    imported = JobConfig()
    import_hardware_config_bytes(imported, export_hardware_config_json(job).encode(), "hardware.json")
    assert imported.mass_breakdown.uses_detailed_inventory
    assert imported.mass_breakdown.items == items

    x = job.start()
    pf = planform(decode(x, job.param_mode, job.mission))
    balance = compute_mass_and_cg(pf, job)
    assert balance.total_mass == pytest.approx(1.0)
    assert (balance.x_cg, balance.y_cg, balance.z_cg) == pytest.approx((0.14, 0.02, 0.01))
    assert balance.i_xx == pytest.approx(0.002)
    assert balance.i_yy == pytest.approx(0.0068)
    assert balance.i_zz == pytest.approx(0.008)
    assert balance.i_xz == pytest.approx(0.0016)

    result = evaluate_design(x, job)
    assert result["valid"], result.get("error")
    assert result["mass_kg"] == pytest.approx(balance.total_mass)
    assert result["physical_cg_x_m"] == pytest.approx(balance.x_cg)
    assert result["Ixx_kg_m2"] == pytest.approx(balance.i_xx)
    assert not result["mass_data_provisional"]
    check = validate_design(x, job, balance.total_mass, alpha_step_deg=2.0)
    assert check["cg_mass_balance"]["achieved_cg_m"] == pytest.approx(balance.x_cg)
    assert check["mass_inventory"]["inertia_kg_m2"]["Ixx_kg_m2"] == pytest.approx(balance.i_xx)
    report = build_certification_report_markdown(job, metrics=result)
    assert "| Commandes | Servos | 2 | 0.200000 |" in report
    assert "Batterie de rechange" not in report


def test_mass_inventory_dialog_commits_valid_draft_only(qtbot, monkeypatch, tmp_path: Path) -> None:
    """Apply a valid draft from the UI through VLM, the viewport and project export."""
    studio = StudioWorkspaceManager(auto_persist_state=False, auto_eval_vlm_on_start=False)
    qtbot.addWidget(studio)
    editor = studio.properties_editor

    def edit_inventory(dialog: MassInventoryEditor) -> int:
        """Supply one valid component, correcting an invalid weight first."""
        dialog.use_detailed.setChecked(True)
        add = next(button for button in dialog.findChildren(QPushButton) if button.text() == "Ajouter un composant")
        add.click()
        save = dialog.buttons.button(QDialogButtonBox.StandardButton.Save)
        assert not save.isEnabled()
        dialog._cell(0, 3).setText("800,25")
        dialog._cell(0, 4).setText("123,4")
        dialog._cell(0, 5).setText("-45,6")
        dialog._cell(0, 6).setText("12,5")
        dialog._cell(0, 8).setCheckState(Qt.CheckState.Unchecked)
        assert save.isEnabled()
        assert "Total installé 800.250 g" in dialog.summary.text()
        dialog.accept()
        return dialog.result()

    monkeypatch.setattr(MassInventoryEditor, "exec", edit_inventory)
    edit = next(button for button in editor.findChildren(QPushButton) if button.text() == "Modifier l’inventaire par composant…")
    with qtbot.waitSignal(editor.jobChanged):
        edit.click()
    inventory = editor.job_config.mass_breakdown
    assert inventory.uses_detailed_inventory
    assert inventory.items[0].mass_kg == pytest.approx(0.80025)
    assert "123.4 mm" in editor.lbl_xcg.text()
    studio._vlm_debounce_timer.stop()
    expected_cg = pytest.approx((0.1234, -0.0456, 0.0125))
    assert studio.viewport_studio.cg_position == expected_cg
    evaluated = studio.evaluate_vlm(synchronous=True)
    assert isinstance(evaluated, dict) and evaluated["valid"]
    assert evaluated["mass_kg"] == pytest.approx(0.80025)
    assert studio.viewport_studio.cg_position == expected_cg
    exported = studio.export_panel.export_project_json(tmp_path / "inventory.v2.json")
    assert JobConfig.from_json(str(exported)).mass_breakdown == inventory

    def cancel_inventory(dialog: MassInventoryEditor) -> int:
        """Discard an edit after changing the mass."""
        dialog._cell(0, 3).setText("500")
        dialog.reject()
        return dialog.result()

    monkeypatch.setattr(MassInventoryEditor, "exec", cancel_inventory)
    edit.click()
    assert editor.job_config.mass_breakdown == inventory

    hardware_job = JobConfig(mass_breakdown=MassBreakdown(
        enabled=True, detailed=True,
        items=[MassInventoryItem("airframe", "Cellule de rechange", 1.0, 0.25)],
    ))
    hardware_path = tmp_path / "hardware.json"
    hardware_path.write_text(export_hardware_config_json(hardware_job), encoding="utf-8")
    studio.open_import_datasheet(hardware_path)
    advanced = editor.import_advanced_editor
    assert advanced.apply_button.isEnabled()
    advanced.apply_button.click()
    assert editor.job_config.mass_breakdown.items == hardware_job.mass_breakdown.items
    advanced.rollback_button.click()
    assert editor.job_config.mass_breakdown == inventory
    studio.close()
