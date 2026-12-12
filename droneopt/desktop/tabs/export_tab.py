"""Onglet 5 : Export CAO STL/STEP, Package CFD SU2 autonome et Rapport d'Homologation."""

from __future__ import annotations

import importlib.util
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Signal
from PySide6.QtGui import QPageSize, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QLineEdit,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig
from droneopt.service import (
    build_certification_report_markdown,
    export_assembly_step,
    export_assembly_stl,
    export_standalone_cfd_package,
)

if TYPE_CHECKING:
    from droneopt.desktop.viewport_3d import AerodynamicViewport3D


class ExportTab(QWidget):
    """Tab 5 providing STL/STEP CAD export, standalone SU2 archives, and PDF/MD certification dossiers."""

    sig_export_completed = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the CAD, CFD package, and Certification Report generation panel."""
        super().__init__(parent)
        self.setObjectName("ExportTab")

        self._job: JobConfig = JobConfig()
        self._metrics: dict[str, Any] | None = None
        self._mass_summary: dict[str, Any] | None = None
        self._cfd_rows: list[dict[str, Any]] = []
        self._viewport: AerodynamicViewport3D | None = None
        self._gmsh_available: bool = True

        self.last_exported_stl: Path | None = None
        self.last_exported_step: Path | None = None
        self.last_exported_cfd_zip: Path | None = None
        self.last_exported_report: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(14, 14, 14, 14)
        root.setSpacing(12)

        title = QLabel("Export CAO STL/STEP, Cas SU2 & Fiches d'Homologation", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        # -- Résumé & Dossier Cible -------------------------------------- #
        dest_card = QFrame(self)
        dest_card.setProperty("card", True)
        dest_layout = QVBoxLayout(dest_card)
        dest_layout.setContentsMargins(12, 10, 12, 10)
        dest_layout.setSpacing(8)

        self.lbl_export_summary = QLabel("Prêt pour l'export STL binaire / STEP / maillage Gmsh.", dest_card)
        self.lbl_export_summary.setProperty("muted", True)
        dest_layout.addWidget(self.lbl_export_summary)

        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Dossier d'export :", dest_card))
        self.edit_output_dir = QLineEdit(str(Path("runs") / "exports"), dest_card)
        self.edit_output_dir.setObjectName("ExportOutputDirEdit")
        self.btn_browse_dir = QPushButton("Parcourir...", dest_card)
        self.btn_browse_dir.clicked.connect(self._on_browse_dir)
        dir_row.addWidget(self.edit_output_dir, stretch=1)
        dir_row.addWidget(self.btn_browse_dir)
        dest_layout.addLayout(dir_row)
        root.addWidget(dest_card)

        # -- 1. Générateur d'Exports CAO STL / STEP ---------------------- #
        cad_box = QGroupBox("Générateur d'Exports CAO (Impression 3D & B-Rep)", self)
        cad_layout = QVBoxLayout(cad_box)
        self.chk_include_propeller = QCheckBox(
            "Inclure les pales et le spinner d'hélice 3D (décocher pour impression aile seule)",
            cad_box,
        )
        self.chk_include_propeller.setObjectName("IncludePropellerExportCheck")
        self.chk_include_propeller.setChecked(True)
        cad_layout.addWidget(self.chk_include_propeller)

        cad_btns = QHBoxLayout()
        self.btn_export_stl = QPushButton("Exporter STL Haute Résolution (.stl)", cad_box)
        self.btn_export_stl.setObjectName("ExportStlButton")
        self.btn_export_stl.setProperty("accent", True)
        self.btn_export_stl.clicked.connect(lambda: self.trigger_stl_export())

        self.btn_export_step = QPushButton("Exporter Assemblage STEP B-Rep (.step)", cad_box)
        self.btn_export_step.setObjectName("ExportStepButton")
        self.btn_export_step.clicked.connect(lambda: self.trigger_step_export())

        cad_btns.addWidget(self.btn_export_stl)
        cad_btns.addWidget(self.btn_export_step)
        cad_btns.addStretch(1)
        cad_layout.addLayout(cad_btns)
        root.addWidget(cad_box)

        # -- 2. Package CFD SU2 Autonome --------------------------------- #
        cfd_box = QGroupBox("Package de Simulation CFD Autonome (Cluster HPC SU2)", self)
        cfd_layout = QHBoxLayout(cfd_box)
        self.chk_include_volume_mesh = QCheckBox("Inclure maillage tétraédrique (mesh.su2)", cfd_box)
        self.chk_include_volume_mesh.setChecked(True)
        self.btn_export_cfd_package = QPushButton("Exporter Archive CFD SU2 (.zip)", cfd_box)
        self.btn_export_cfd_package.setObjectName("ExportCfdZipButton")
        self.btn_export_cfd_package.clicked.connect(lambda: self.trigger_cfd_package_export())
        cfd_layout.addWidget(self.chk_include_volume_mesh)
        cfd_layout.addWidget(self.btn_export_cfd_package)
        cfd_layout.addStretch(1)
        root.addWidget(cfd_box)

        # -- 3. Générateur de Rapport d'Homologation --------------------- #
        rep_box = QGroupBox("Générateur de Dossier Technique d'Homologation", self)
        rep_form = QFormLayout(rep_box)
        rep_row = QHBoxLayout()
        self.combo_report_format = QComboBox(rep_box)
        self.combo_report_format.setObjectName("ReportFormatCombo")
        self.combo_report_format.addItems(["Markdown (.md)", "PDF (.pdf)"])
        self.btn_export_report = QPushButton("Générer Dossier Technique", rep_box)
        self.btn_export_report.setObjectName("ExportReportButton")
        self.btn_export_report.clicked.connect(lambda: self.trigger_report_export())
        rep_row.addWidget(self.combo_report_format)
        rep_row.addWidget(self.btn_export_report)
        rep_row.addStretch(1)
        rep_form.addRow("Format :", rep_row)
        root.addWidget(rep_box)

        self.lbl_export_status = QLabel("Aucun export généré dans cette session.", self)
        self.lbl_export_status.setObjectName("ExportStatusLabel")
        self.lbl_export_status.setProperty("muted", True)
        root.addWidget(self.lbl_export_status)
        root.addStretch(1)

    def apply_solver_availability(
        self,
        availability: Any,
        *,
        python_gmsh_available: bool | None = None,
    ) -> None:
        """Gracefully disable Gmsh meshing / STEP B-Rep export when no Gmsh runtime exists."""
        if isinstance(availability, Mapping):
            gmsh_cli = availability.get("gmsh")
        elif availability is None:
            gmsh_cli = None
        else:
            gmsh_cli = getattr(availability, "gmsh", None)

        py_gmsh = (
            importlib.util.find_spec("gmsh") is not None
            if python_gmsh_available is None
            else bool(python_gmsh_available)
        )
        can_mesh = bool(gmsh_cli) or py_gmsh
        self._gmsh_available = can_mesh

        if can_mesh:
            self.chk_include_volume_mesh.setEnabled(True)
            self.chk_include_volume_mesh.setToolTip(
                "Générer et inclure le maillage tétraédrique Gmsh (mesh.su2) dans l'archive."
            )
            self.btn_export_step.setEnabled(True)
            self.btn_export_step.setToolTip("Exporter l'assemblage solide B-Rep au format ISO-10303-21 STEP (.step).")
        else:
            self.chk_include_volume_mesh.setChecked(False)
            self.chk_include_volume_mesh.setEnabled(False)
            self.chk_include_volume_mesh.setToolTip(
                "Mailleur Gmsh non détecté : archive SU2 limitée à config.cfg et job.json."
            )
            self.btn_export_step.setEnabled(False)
            self.btn_export_step.setToolTip(
                "Noyau OpenCASCADE/Gmsh requis pour l'export STEP ; export STL et rapports actifs."
            )

    def bind_viewport(self, viewport: AerodynamicViewport3D) -> None:
        """Bind active 3D viewport so HD post-processing captures embed into certification reports."""
        self._viewport = viewport

    def set_output_dir(self, path: str | Path) -> None:
        """Set target export directory programmatically."""
        self.edit_output_dir.setText(str(Path(path)))

    def output_dir(self) -> Path:
        """Return resolved target export directory."""
        raw = self.edit_output_dir.text().strip()
        return Path(raw) if raw else Path("runs") / "exports"

    def _on_browse_dir(self) -> None:
        selected = QFileDialog.getExistingDirectory(
            self,
            "Choisir le dossier d'export",
            str(self.output_dir()),
        )
        if selected:
            self.set_output_dir(selected)

    def set_context_data(
        self,
        *,
        mass_summary: Mapping[str, Any] | None = None,
        cfd_rows: Sequence[Mapping[str, Any]] | None = None,
    ) -> None:
        """Store latest live mass balance and CFD audit rows for report inclusion."""
        if mass_summary is not None:
            self._mass_summary = dict(mass_summary)
        if cfd_rows is not None:
            self._cfd_rows = [dict(r) for r in cfd_rows]

    def trigger_stl_export(self, filepath: Path | str | None = None) -> Path:
        """Export watertight binary STL of the current design and optional propeller."""
        out_path = Path(filepath) if filepath is not None else self.output_dir() / f"{self._job.name or 'drone'}.stl"
        res = export_assembly_stl(
            self._job,
            out_path,
            include_propeller=self.chk_include_propeller.isChecked(),
        )
        self.last_exported_stl = res
        self.lbl_export_status.setText(f"STL exporté : {res} ({res.stat().st_size} octets)")
        self.sig_export_completed.emit(str(res))
        return res

    def trigger_step_export(self, filepath: Path | str | None = None) -> Path:
        """Export ISO-10303-21 STEP B-Rep assembly of wing, winglets, fins, and hub."""
        out_path = Path(filepath) if filepath is not None else self.output_dir() / f"{self._job.name or 'drone'}.step"
        res = export_assembly_step(
            self._job,
            out_path,
            include_propeller_blades=self.chk_include_propeller.isChecked(),
        )
        self.last_exported_step = res
        self.lbl_export_status.setText(f"STEP exporté : {res} ({res.stat().st_size} octets)")
        self.sig_export_completed.emit(str(res))
        return res

    def trigger_cfd_package_export(
        self,
        filepath: Path | str | None = None,
        *,
        source_case_dir: Path | str | None = None,
    ) -> Path:
        """Export standalone SU2 cluster simulation archive (.zip)."""
        out_path = (
            Path(filepath) if filepath is not None else self.output_dir() / f"{self._job.name or 'drone'}_su2.zip"
        )
        res = export_standalone_cfd_package(
            self._job,
            out_path,
            source_case_dir=source_case_dir,
            include_volume_mesh=self.chk_include_volume_mesh.isChecked(),
        )
        self.last_exported_cfd_zip = res
        self.lbl_export_status.setText(f"Archive CFD exportée : {res} ({res.stat().st_size} octets)")
        self.sig_export_completed.emit(str(res))
        return res

    def trigger_report_export(self, filepath: Path | str | None = None) -> Path:
        """Export technical certification dossier as Markdown (.md) or PDF (.pdf)."""
        out_dir = self.output_dir()
        out_dir.mkdir(parents=True, exist_ok=True)
        is_pdf = "PDF" in self.combo_report_format.currentText()
        default_name = f"{self._job.name or 'drone'}_homologation.{'pdf' if is_pdf else 'md'}"
        out_path = Path(filepath) if filepath is not None else out_dir / default_name

        screenshot_name: str | None = None
        if self._viewport is not None and (
            self._viewport.mesh_surface is not None or self._viewport.mesh_volume is not None
        ):
            shot_path = out_dir / "capture_3d_homologation.png"
            try:
                self._viewport.capture_screenshot(shot_path, scale=1, transparent_background=True)
                screenshot_name = shot_path.name
            except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError):
                screenshot_name = None

        md_text = build_certification_report_markdown(
            self._job,
            metrics=self._metrics,
            mass_summary=self._mass_summary,
            cfd_rows=self._cfd_rows,
            screenshot_filename=screenshot_name,
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        if is_pdf:
            writer = QPdfWriter(str(out_path))
            writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
            doc = QTextDocument()
            doc.setMarkdown(md_text)
            doc.print_(writer)
        else:
            out_path.write_text(md_text, encoding="utf-8")

        self.last_exported_report = out_path
        self.lbl_export_status.setText(f"Rapport exporté : {out_path} ({out_path.stat().st_size} octets)")
        self.sig_export_completed.emit(str(out_path))
        return out_path

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Update export readiness summary based on active geometry options."""
        self._job = job
        self._metrics = dict(metrics) if metrics is not None else None
        prop = getattr(job, "propeller", None)
        extras = []
        if job.winglets.enabled:
            extras.append("winglets")
        if job.fins.enabled:
            extras.append(f"dérives ({job.fins.layout})")
        if prop is not None and prop.enabled:
            extras.append(f"hélice arrière ({prop.num_blades} pales)")
        extras_txt = ", ".join(extras) if extras else "aile de base"
        self.lbl_export_summary.setText(f"Assemblage CAO exportable : {extras_txt}.")
