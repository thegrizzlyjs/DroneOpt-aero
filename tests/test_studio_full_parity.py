"""Tests end-to-end de parité fonctionnelle complète entre le backend métier et le Studio 3D."""

from __future__ import annotations

import json
import os
import sys
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import numpy as np
import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.config import JobConfig, keys_for
from droneopt.desktop.workspaces import StudioWorkspaceManager
from droneopt.evaluate import evaluate_design


def test_vlm_evaluation_updates_hud_and_polars(qtbot) -> None:
    """Vérifie que l'évaluation VLM met à jour le HUD (CL, CD, L/D), les polaires 2D/3D et le maillage 3D."""
    studio = StudioWorkspaceManager(
        job=JobConfig(name="vlm_parity_test"),
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        studio.show()
        QApplication.processEvents()

        hud = studio.viewport_studio.hud_overlay
        assert "—" in hud.lbl_cl.text()
        assert "—" in hud.lbl_cd.text()
        assert "—" in hud.lbl_ld.text()

        events: list[dict[str, Any]] = []
        studio.vlmEvaluated.connect(events.append)

        # Déclenchement explicite depuis l'onglet Mission
        studio.properties_editor.btn_eval_vlm_mission.click()
        qtbot.waitUntil(lambda: len(events) >= 1, timeout=20000)
        QApplication.processEvents()

        payload = events[-1]
        assert payload["valid"] is True
        assert float(payload["CL_cruise"]) > 0.0
        assert float(payload["CD"]) > 0.0
        assert float(payload["finesse"]) > 1.0

        assert "—" not in hud.lbl_cl.text()
        assert "—" not in hud.lbl_cd.text()
        assert "—" not in hud.lbl_ld.text()
        assert "VLM :" in studio.properties_editor.lbl_vlm_summary.text()

        # Vérification des polaires 2D/3D dans AnalyticsDrawer
        polar_x, polar_y = studio.analytics_drawer.curve_polar_cl.getData()
        span_x, span_cl = studio.analytics_drawer.curve_spanwise_cl.getData()
        assert polar_x is not None and len(polar_x) >= 5
        assert polar_y is not None and np.any(np.abs(polar_y) > 0.0)
        assert span_x is not None and len(span_x) >= 10
        assert span_cl is not None and np.any(np.abs(span_cl) > 0.0)
        assert studio.viewport_studio.vlm_mesh_actor is not None

        # Vérification du déclenchement debounced (300 ms) sur édition géométrique
        prev_count = len(events)
        studio.properties_editor.sliders["span"].set_value(1.85, emit=True)
        qtbot.waitUntil(lambda: len(events) > prev_count, timeout=20000)
        assert events[-1]["span_m"] == pytest.approx(1.85, rel=1e-2)
    finally:
        studio.close_resources()


def test_cfd_audit_on_current_design_and_pareto(qtbot, tmp_path: Path) -> None:
    """Vérifie l'audit CFD (courant + Top N Pareto), les statuts, le tableau 7 colonnes, le reclassement et le .vtu."""
    studio = StudioWorkspaceManager(
        job=JobConfig(name="cfd_parity_test"),
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        studio.show()
        QApplication.processEvents()

        # Utiliser le mode fallback (Gmsh réel + estimation RANS calibrée + VTU complet)
        studio.properties_editor.combo_cfd_solver.setCurrentText("fallback")
        studio.properties_editor.sliders["cfd_max_iter"].set_value(20.0)

        # Partie A : Audit direct de la géométrie courante sans Pareto en mémoire
        cfd_events: list[dict[str, Any]] = []
        studio.cfdAuditFinished.connect(cfd_events.append)
        studio.launch_cfd_audit(mode="current", output_dir=tmp_path / "cfd_current")
        qtbot.waitUntil(lambda: len(cfd_events) >= 1 and studio._solver_state != "RUNNING", timeout=60000)
        QApplication.processEvents()

        assert studio.active_workspace == "CFD Tunnel"
        assert studio.cfd_drawer.table.columnCount() == 7
        assert studio.cfd_drawer.table.rowCount() == 1
        status_item = studio.cfd_drawer.table.item(0, 1)
        assert status_item is not None and status_item.text() == "Convergé"
        for col in (2, 3, 4, 5, 6):
            cell_item = studio.cfd_drawer.table.item(0, col)
            assert cell_item is not None
            cell_txt = cell_item.text()
            assert cell_txt != "—", f"Colonne CFD {col} non renseignée : {cell_txt!r}"

        # Le VTU généré doit être automatiquement chargé en mode CFD Physics
        vp = studio.viewport_studio
        assert vp.shading_mode == "CFD Physics"
        assert vp.last_cfd_path is not None and vp.last_cfd_path.endswith(".vtu")
        point_keys = set(vp.viewport_3d.mesh_surface.point_data.keys())
        assert "Pressure_Coefficient" in point_keys
        assert "Mach" in point_keys
        assert "Velocity_Magnitude" in point_keys

        # Partie B : Audit Top N sur front de Pareto + Reclassement CFD
        job = studio.job_config
        var_keys = keys_for(job.param_mode)
        x1 = np.array(job.start(), dtype=float)
        x2 = np.array(job.start(), dtype=float)
        x2[0] = min(float(job.upper()[0]), float(x2[0]) + 0.15)
        m1 = evaluate_design(x1, job)
        m2 = evaluate_design(x2, job)
        c1: dict[str, Any] = {k: float(v) for k, v in zip(var_keys, x1)}
        c1.update({"id": "#P01", "x": x1.tolist(), **m1})
        c2: dict[str, Any] = {k: float(v) for k, v in zip(var_keys, x2)}
        c2.update({"id": "#P02", "x": x2.tolist(), **m2})
        studio._last_pareto_candidates = [c1, c2]
        studio.analytics_drawer.update_pareto_front([c1, c2])
        studio.cfd_drawer.spin_top_n.setValue(2)

        prev_n = len(cfd_events)
        studio.launch_cfd_audit(mode="pareto", output_dir=tmp_path / "cfd_pareto")
        qtbot.waitUntil(lambda: len(cfd_events) > prev_n and studio._solver_state != "RUNNING", timeout=90000)
        QApplication.processEvents()

        assert studio.cfd_drawer.table.rowCount() == 2
        assert studio.cfd_drawer.btn_rerank_cfd.isEnabled() is True

        rerank_events: list[Any] = []
        studio.paretoReranked.connect(rerank_events.append)
        studio.cfd_drawer.btn_rerank_cfd.click()
        QApplication.processEvents()
        assert len(rerank_events) == 1
        ranked = rerank_events[0]
        assert len(ranked) == 2
        assert "cfd_rank" in ranked[0]
        assert "aero_fidelity_score" in ranked[0]
    finally:
        studio.close_resources()


def test_all_properties_propagate_to_config(qtbot) -> None:
    """Vérifie la propagation bidirectionnelle de chacun des 6 onglets de PropertiesEditor vers JobConfig."""
    studio = StudioWorkspaceManager(
        job=JobConfig(name="props_parity"),
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        pe = studio.properties_editor

        # 1. Mission
        pe.set_active_tab("mission")
        pe.sliders["v_cruise"].set_value(21.5)
        pe.sliders["alpha_deg"].set_value(4.5)
        pe.sliders["altitude_m"].set_value(350.0)
        pe.sliders["fixed_mass_kg"].set_value(1.75)
        pe.sliders["eta_total"].set_value(0.68)
        pe.sliders["p_avionics_w"].set_value(12.0)
        pe.sliders["extra_cda_m2"].set_value(0.0012)
        pe.combo_endurance_mode.setCurrentText("optimal")

        # 2. Aile & Profils
        pe.set_active_tab("wing")
        pe.sliders["span"].set_value(1.90)
        pe.sliders["c0"].set_value(0.42)
        pe.combo_wing_profile.setCurrentText("PW51 (Auto-stable)")
        pe.combo_tip_profile.setCurrentText("HS522 (Polyvalent)")
        pe.sliders["laminar_fraction"].set_value(0.35)
        pe.sliders["oswald_efficiency"].set_value(0.86)

        # 3. Appendages (WingletConfig + FinConfig)
        pe.set_active_tab("appendages")
        pe.sec_winglets.set_section_enabled(True)
        pe.sliders["winglet_height"].set_value(0.11)
        pe.sec_fins.set_section_enabled(True)
        pe.combo_fin_layout.setCurrentText("twin")
        pe.sliders["fin_height"].set_value(0.18)
        pe.sliders["fin_span_frac"].set_value(0.65)
        pe.combo_fin_airfoil.setCurrentText("naca0012")
        pe.chk_optimize_fins.setChecked(True)

        # 4. Propulsion Arrière (PropellerConfig)
        pe.set_active_tab("propulsion")
        pe.sec_prop.set_section_enabled(True)
        pe.sliders["prop_diameter"].set_value(0.30)
        pe.sliders["prop_pitch"].set_value(0.20)
        pe.combo_prop_blades.setCurrentText("3")
        pe.sliders["prop_x_clearance"].set_value(0.045)
        pe.sliders["motor_mass"].set_value(0.18)

        # 5. Structure & Contraintes
        pe.set_active_tab("structure")
        pe.sliders["skin_density"].set_value(0.75)
        pe.sliders["load_factor"].set_value(6.5)
        pe.sliders["cap_sigma_mpa"].set_value(850.0)
        pe.chk_mass_breakdown.setChecked(True)
        pe.sliders["battery_mass_kg"].set_value(0.95)
        pe.sliders["sm_min"].set_value(7.0)
        pe.sliders["mass_max_kg"].set_value(4.5)
        pe.chk_check_directional.setChecked(True)

        # 6. Solveurs & Bornes NSGA-II
        pe.set_active_tab("solvers")
        pe.sliders["vlm_spanwise"].set_value(10.0)
        pe.sliders["vlm_chordwise"].set_value(5.0)
        pe.sliders["pop_size"].set_value(80.0)
        pe.sliders["n_gen"].set_value(45.0)
        pe.sliders["n_workers"].set_value(4.0)
        pe.sliders["time_limit_min"].set_value(15.0)
        pe.objective_checks["mass"].setChecked(True)
        bound_item = pe.bounds_table.item(0, 1)
        chk_item = pe.bounds_table.item(1, 3)
        assert bound_item is not None and chk_item is not None
        bound_item.setText("0.95")
        chk_item.setCheckState(Qt.CheckState.Unchecked)
        pe.sliders["cfd_max_iter"].set_value(120.0)
        pe.sliders["cfd_cfl"].set_value(1.5)
        pe.combo_cfd_solver.setCurrentText("fallback")
        QApplication.processEvents()

        cfg = pe.job_config
        assert cfg.mission.v_cruise == pytest.approx(21.5)
        assert cfg.mission.alpha_deg == pytest.approx(4.5)
        assert cfg.mission.altitude_m == pytest.approx(350.0)
        assert cfg.mission.payload_mass_kg == pytest.approx(1.75)
        assert cfg.mission.eta_total == pytest.approx(0.68)
        assert cfg.mission.p_avionics_w == pytest.approx(12.0)
        assert cfg.mission.endurance_speed_mode == "optimal"
        assert cfg.root_profile == "PW51 (Auto-stable)"
        assert cfg.tip_profile == "HS522 (Polyvalent)"
        assert cfg.bounds_for("span")[0] == pytest.approx(0.95)
        assert cfg.bounds_for("span")[2] == pytest.approx(1.90)
        assert cfg.bounds_for("c0")[3] is True

        assert cfg.winglets.enabled is True
        assert cfg.winglets.height_m == pytest.approx(0.11)
        assert cfg.fins.enabled is True
        assert cfg.fins.layout == "twin"
        assert cfg.fins.height_m == pytest.approx(0.18)
        assert cfg.fins.airfoil_name == "naca0012"
        assert cfg.fins.optimize_fins is True

        assert cfg.propeller.enabled is True
        assert cfg.propeller.diameter_m == pytest.approx(0.30)
        assert cfg.propeller.num_blades == 3
        assert cfg.propeller.motor_mass_kg == pytest.approx(0.18)

        assert cfg.mission.cap_sigma_pa == pytest.approx(850e6)
        assert cfg.mass_breakdown.enabled is True
        assert cfg.mass_breakdown.battery.mass_kg == pytest.approx(0.95)
        assert cfg.constraints.sm_min == pytest.approx(0.07)
        assert cfg.constraints.mass_max_kg == pytest.approx(4.5)

        assert cfg.resolution.spanwise == 10
        assert cfg.algo.pop_size == 80
        assert cfg.algo.n_workers == 4
        assert "mass" in cfg.objectives
        cfd_opts = pe.get_cfd_options()
        assert cfd_opts.preferred_solver == "fallback"
        assert cfd_opts.max_iterations == 120
        assert cfd_opts.cfl_number == pytest.approx(1.5)
    finally:
        studio.close_resources()


def test_exports_and_project_persistence(qtbot, tmp_path: Path) -> None:
    """Vérifie sauvegarde/chargement JSON projet et génération STL, STEP, package SU2 (.zip) et rapport."""
    job = JobConfig(name="homologation_export")
    job.propeller.enabled = True
    job.fins.enabled = True
    studio = StudioWorkspaceManager(
        job=job,
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    try:
        studio.properties_editor.sliders["v_cruise"].set_value(19.0)
        studio.properties_editor.sliders["alpha_deg"].set_value(4.0)
        QApplication.processEvents()

        proj_path = tmp_path / "drone_project.json"
        saved = studio.save_project(proj_path)
        assert saved == proj_path
        assert proj_path.is_file()
        raw = json.loads(proj_path.read_text(encoding="utf-8"))
        assert raw["mission"]["v_cruise"] == pytest.approx(19.0)

        # Modifier en mémoire puis recharger depuis disque
        studio.properties_editor.sliders["v_cruise"].set_value(14.0)
        loaded = studio.load_project(proj_path)
        assert loaded is not None
        assert studio.job_config.mission.v_cruise == pytest.approx(19.0)
        assert studio.properties_editor.sliders["v_cruise"].value == pytest.approx(19.0)

        # Basculer vers Export & Fab et générer les livrables
        studio.set_workspace("Export & Fab")
        out_dir = tmp_path / "exports"
        ep = studio.export_panel
        ep.edit_output_dir.setText(str(out_dir))

        stl_path = ep.export_stl(out_dir / "assembly.stl")
        assert stl_path.is_file() and stl_path.stat().st_size > 200

        step_path = ep.export_step(out_dir / "assembly.step")
        assert step_path.is_file() and step_path.stat().st_size > 200

        su2_zip = ep.export_su2_package(out_dir / "su2_case.zip")
        assert su2_zip.is_file() and su2_zip.stat().st_size > 200
        with zipfile.ZipFile(su2_zip, "r") as zf:
            names = zf.namelist()
            assert any(n.endswith(".cfg") for n in names)
            assert any(n.endswith(".su2") for n in names)

        md_path = ep.export_markdown_report(out_dir / "report.md")
        assert md_path.is_file()
        assert "homologation_export" in md_path.read_text(encoding="utf-8")

        pdf_path = ep.export_pdf_report(out_dir / "report.pdf")
        assert pdf_path.is_file() and pdf_path.stat().st_size > 200
    finally:
        studio.close_resources()
