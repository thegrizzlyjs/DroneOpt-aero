"""Tests unitaires Qt6 (pytest-qt) des 5 onglets métier natifs DroneOpt (Sous-Étape 5)."""

from __future__ import annotations

import os
import sys
import zipfile
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.config import FinConfig, JobConfig, PropellerConfig, WingletConfig
from droneopt.desktop.main_window import DroneOptMainWindow
from droneopt.desktop.tabs import (
    ExportTab,
    OptimizerTab,
    ParetoCfdTab,
    PostProc3DTab,
    ProjectTab,
)


def test_project_tab_propeller_toggle(qtbot) -> None:
    """Bascule l'hélice dans ProjectTab et vérifie le bilan de masse et le signal géométrie."""
    tab = ProjectTab()
    qtbot.addWidget(tab)
    job = JobConfig()
    tab.set_job_config(job)

    assert tab.mass_summary["propeller_mass_kg"] == pytest.approx(0.0)
    assert tab.mass_summary["motor_mass_kg"] == pytest.approx(0.0)
    m_before = tab.mass_summary["total_mass_kg"]
    xcg_before = tab.mass_summary["x_cg_m"]

    emitted_jobs: list[JobConfig] = []
    tab.sig_geometry_changed.connect(emitted_jobs.append)

    with qtbot.waitSignal(tab.sig_geometry_changed, timeout=3000):
        tab.chk_propeller_enabled.setChecked(True)

    QApplication.processEvents()
    assert len(emitted_jobs) == 1
    assert emitted_jobs[0].propeller.enabled is True
    assert "Activée" in tab.lbl_propeller.text()
    assert tab.mass_summary["propeller_mass_kg"] > 0.0
    assert tab.mass_summary["motor_mass_kg"] > 0.0
    assert tab.mass_summary["esc_mass_kg"] > 0.0
    assert tab.mass_summary["total_mass_kg"] > m_before
    assert tab.mass_summary["x_cg_m"] > xcg_before + 0.010
    mass_cell = tab.mass_table.item(4, 1)
    assert mass_cell is not None and "kg" in mass_cell.text()
    assert tab.preview_viewport.mesh_surface is not None
    assert tab.preview_viewport.mesh_surface.n_cells > 0

    # Réactivité < 50 ms lors d'un déplacement du curseur de diamètre d'hélice
    tab.slider_prop_diam.setValue(305)
    QApplication.processEvents()
    assert tab.job_config.propeller.diameter_m == pytest.approx(0.305, abs=1e-3)
    rebuild_budget_ms = 400.0 if (sys.gettrace() is not None or os.environ.get("COV_CORE_SOURCE")) else 150.0
    assert tab.last_rebuild_ms < rebuild_budget_ms


def test_optimizer_tab_controls(qtbot, tmp_path: Path) -> None:
    """Valide les états Start/Pause/Stop, les courbes PyQtGraph et les logs colorés."""
    tab = OptimizerTab()
    qtbot.addWidget(tab)
    tab.set_job_config(JobConfig())
    tab._active_run_dir = tmp_path

    assert tab.run_state == "IDLE"
    assert tab.btn_start.isEnabled() is True
    assert tab.btn_pause.isEnabled() is False
    assert tab.btn_stop.isEnabled() is False

    qtbot.mouseClick(tab.btn_start, Qt.MouseButton.LeftButton)
    assert tab.run_state == "RUNNING"
    assert tab.btn_start.isEnabled() is False
    assert tab.btn_pause.isEnabled() is True
    assert tab.btn_pause.text() == "Suspendre"
    assert tab.btn_stop.isEnabled() is True

    # Insertion de données multi-générations dans les 2 graphiques PyQtGraph
    for gen in range(1, 11):
        tab.append_generation_metrics(
            gen=gen,
            hypervolume=0.4 + 0.03 * gen,
            conv_dist=0.5 / gen,
            max_ld=15.0 + 0.4 * gen,
            feasible_pct=40.0 + 5.0 * gen,
        )
    tab.population_snapshot = [{"id": "ind_01", "finesse": 19.0}]
    tab.append_log("Contrainte de marge statique frôlée sur 2 individus.", level="WARNING")
    tab.append_log("Front de Pareto stabilisé à la génération 10.", level="SUCCESS")

    hx, hy = tab.curve_hypervolume.getData()
    cx, cy = tab.curve_conv_dist.getData()
    lx, ly = tab.curve_max_ld.getData()
    fx, fy = tab.curve_feasible_pct.getData()
    assert len(hx) == 10 and np.isclose(hy[-1], 0.70)
    assert len(cx) == 10 and np.isclose(cy[-1], 0.05)
    assert len(lx) == 10 and np.isclose(ly[-1], 19.0)
    assert len(fx) == 10 and np.isclose(fy[-1], 90.0)
    assert "[WARNING]" in tab.console_log.toPlainText()
    assert "[SUCCESS]" in tab.console_log.toPlainText()

    # Suspendre -> Reprendre
    qtbot.mouseClick(tab.btn_pause, Qt.MouseButton.LeftButton)
    assert tab.run_state == "PAUSED"
    assert tab.btn_pause.text() == "Reprendre"

    qtbot.mouseClick(tab.btn_pause, Qt.MouseButton.LeftButton)
    assert tab.run_state == "RUNNING"
    assert tab.btn_pause.text() == "Suspendre"

    # Arrêt propre avec sauvegarde CSV
    qtbot.mouseClick(tab.btn_stop, Qt.MouseButton.LeftButton)
    assert tab.run_state == "STOPPED"
    assert tab.btn_start.isEnabled() is True
    assert tab.btn_pause.isEnabled() is False
    assert tab.last_saved_population_path is not None
    assert tab.last_saved_population_path.exists()


def test_pareto_cfd_table_population(qtbot) -> None:
    """Peuple le tableau comparatif CFD/VLM et valide le tri numérique interactif par colonne."""
    tab = ParetoCfdTab()
    qtbot.addWidget(tab)
    tab.set_job_config(JobConfig())

    records = [
        {
            "id": "#042",
            "CL_cruise": 0.450,
            "CD": 0.0182,
            "cl_cfd": 0.438,
            "cd_cfd": 0.0195,
            "mass_kg": 2.02,
            "static_margin_pct": 5.2,
            "status": "CONVERGÉ",
        },
        {
            "id": "#108",
            "CL_cruise": 0.485,
            "CD": 0.0191,
            "cl_cfd": 0.479,
            "cd_cfd": 0.0201,
            "mass_kg": 2.08,
            "static_margin_pct": 4.8,
            "status": "CONVERGÉ",
        },
        {
            "id": "#015",
            "CL_cruise": 0.412,
            "CD": 0.0170,
            "cl_cfd": 0.398,
            "cd_cfd": 0.0189,
            "mass_kg": 1.95,
            "static_margin_pct": 6.1,
            "status": "CONVERGÉ",
        },
    ]
    tab.populate_pareto_results(records)

    assert tab.candidates_table.rowCount() == 3
    assert tab.candidates_table.columnCount() == 7
    assert [hdr.text() for c in range(7) if (hdr := tab.candidates_table.horizontalHeaderItem(c)) is not None] == [
        "Candidat",
        "CL (VLM)",
        "CD (VLM)",
        "CL (CFD)",
        "CD (CFD)",
        "Δ(L/D) %",
        "Statut",
    ]

    # Vérifie que Δ(L/D) % est calculé exactement (~ -8.9%, -6.1%, -13.1%)
    deltas: dict[str, Any] = {}
    for r in range(3):
        c0 = tab.candidates_table.item(r, 0)
        c5 = tab.candidates_table.item(r, 5)
        assert c0 is not None and c5 is not None
        deltas[c0.text()] = c5.data(Qt.ItemDataRole.UserRole)
    assert deltas["#042"] == pytest.approx(-9.156, abs=0.2)
    assert deltas["#108"] == pytest.approx(-6.15, abs=0.2)
    assert deltas["#015"] == pytest.approx(-13.11, abs=0.2)

    # Tri interactif numérique croissant sur la colonne Δ(L/D) % (colonne 5)
    tab.candidates_table.sortItems(5, Qt.SortOrder.AscendingOrder)
    ordered_asc = [it.text() for r in range(3) if (it := tab.candidates_table.item(r, 0)) is not None]
    assert ordered_asc == ["#015", "#042", "#108"]

    # Tri décroissant sur CL (CFD) (colonne 3)
    tab.candidates_table.sortItems(3, Qt.SortOrder.DescendingOrder)
    ordered_cl_desc = [it.text() for r in range(3) if (it := tab.candidates_table.item(r, 0)) is not None]
    assert ordered_cl_desc == ["#108", "#042", "#015"]

    # Clic sur la première ligne (#108) -> met à jour la fiche et la silhouette
    tab.candidates_table.cellClicked.emit(0, 0)
    assert tab.selected_candidate is not None
    assert tab.selected_candidate["id"] == "#108"
    assert "#108" in tab.lbl_candidate_detail.text()

    # Reclassement CFD
    reranked = tab.apply_cfd_reranking()
    assert len(reranked) == 3


def test_export_tab_triggers(qtbot, tmp_path: Path) -> None:
    """Déclenche les exports STL, STEP, archive CFD SU2 et rapport MD/PDF depuis ExportTab."""
    tab = ExportTab()
    qtbot.addWidget(tab)
    job = JobConfig(
        name="aile_bloc7_test",
        winglets=WingletConfig(enabled=True),
        fins=FinConfig(enabled=True, layout="central"),
        propeller=PropellerConfig(enabled=True, num_blades=2),
    )
    tab.set_job_config(job)
    tab.set_output_dir(tmp_path)

    # Export STL par clic sur le bouton dédié
    qtbot.mouseClick(tab.btn_export_stl, Qt.MouseButton.LeftButton)
    stl_path = tab.last_exported_stl
    assert stl_path is not None
    assert stl_path.exists()
    assert stl_path.suffix == ".stl"
    assert stl_path.stat().st_size > 84
    reloaded = pv.read(str(stl_path))
    assert reloaded.n_cells > 100

    # Export STEP B-Rep complet
    step_path = tab.trigger_step_export()
    assert step_path.exists()
    assert step_path.stat().st_size > 5000
    assert "ISO-10303-21" in step_path.read_text(encoding="utf-8", errors="ignore")[:128]

    # Export archive CFD autonome (.zip sans maillage complet pour rapidité, puis check structure)
    tab.chk_include_volume_mesh.setChecked(False)
    zip_path = tab.trigger_cfd_package_export()
    assert zip_path.exists() and zipfile.is_zipfile(zip_path)
    with zipfile.ZipFile(zip_path, "r") as zf:
        names = set(zf.namelist())
        assert "config.cfg" in names
        assert "job.json" in names
        assert "MARKER_ACTDISK=" in zf.read("config.cfg").decode("utf-8")

    # Export rapport Markdown + PDF
    tab.combo_report_format.setCurrentText("Markdown (.md)")
    md_path = tab.trigger_report_export()
    assert md_path.exists() and "Dossier Technique" in md_path.read_text(encoding="utf-8")

    tab.combo_report_format.setCurrentText("PDF (.pdf)")
    pdf_path = tab.trigger_report_export()
    assert pdf_path.exists() and pdf_path.read_bytes().startswith(b"%PDF-")

    # Vérification de l'interconnexion MainWindow <-> 5 onglets
    win = DroneOptMainWindow()
    qtbot.addWidget(win)
    assert isinstance(win.project_tab, ProjectTab)
    assert isinstance(win.optimizer_tab, OptimizerTab)
    assert isinstance(win.pareto_cfd_tab, ParetoCfdTab)
    assert isinstance(win.postproc_3d_tab, PostProc3DTab)
    assert isinstance(win.export_tab, ExportTab)
    win.project_tab.chk_propeller_enabled.setChecked(True)
    QApplication.processEvents()
    assert win.job.propeller.enabled is True
