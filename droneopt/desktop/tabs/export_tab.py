"""Onglet 5 : Export CAO STL/STEP et fiches d'homologation."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from droneopt.config import JobConfig


class ExportTab(QWidget):
    """Tab 5 providing CAD STL/STEP exports, SU2 deck exports, and certification sheets."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the CAD Export and Certification panel."""
        super().__init__(parent)
        self.setObjectName("ExportTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Export CAO STL/STEP, Cas SU2 & Fiches d'Homologation", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        self.lbl_export_summary = QLabel("Prêt pour l'export STL binaire / maillage Gmsh.", card)
        self.lbl_export_summary.setProperty("muted", True)
        card_layout.addWidget(self.lbl_export_summary)

        root.addWidget(card)
        root.addStretch(1)

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Update export readiness summary based on active geometry options."""
        del metrics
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
