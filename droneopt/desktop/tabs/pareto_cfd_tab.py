"""Onglet 3 : Nuage de Pareto interactif et audit CFD multi-candidats."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtWidgets import QFrame, QLabel, QTableWidget, QVBoxLayout, QWidget

from droneopt.config import JobConfig


class ParetoCfdTab(QWidget):
    """Tab 3 managing Pareto front filtering and SU2 CFD candidate batch ranking."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the interactive Pareto & CFD multi-candidate audit panel."""
        super().__init__(parent)
        self.setObjectName("ParetoCfdTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Nuage de Pareto Interactif & Audit CFD Multi-Candidats", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        self.lbl_cfd_summary = QLabel("Critères CFD : —", card)
        self.lbl_cfd_summary.setProperty("muted", True)
        card_layout.addWidget(self.lbl_cfd_summary)

        self.candidates_table = QTableWidget(0, 5, card)
        self.candidates_table.setObjectName("ParetoCfdTable")
        self.candidates_table.setHorizontalHeaderLabels(
            ["Rang", "Finesse VLM", "Finesse CFD", "Marge Statique", "Statut"]
        )
        card_layout.addWidget(self.candidates_table, stretch=1)

        root.addWidget(card, stretch=1)

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Synchronize active CFD selection guardrails from JobConfig."""
        del metrics
        crit = job.cfd_criteria
        self.lbl_cfd_summary.setText(
            f"Décrochage max autorisé : {crit.max_cl_drop_pct:.1f}% | "
            f"Plage SM CFD : [{crit.sm_min * 100:.1f}%, {crit.sm_max * 100:.1f}%] | "
            f"Recalibrage hybride : {'Oui' if crit.apply_delta_calibration else 'Non'}"
        )
