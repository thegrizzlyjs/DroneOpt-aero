"""Onglet 1 : Paramètres du Drone, Mission et Bilan de Centrage."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtWidgets import QFormLayout, QFrame, QLabel, QVBoxLayout, QWidget

from droneopt.config import JobConfig


class ProjectTab(QWidget):
    """Tab 1 displaying active airframe, propulsion, mission, and mass-balance summary."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the Project, Mission, and Center-of-Gravity summary panel."""
        super().__init__(parent)
        self.setObjectName("ProjectTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Paramètres du Drone, Mission & Bilan de Centrage", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        form = QFormLayout(card)
        form.setContentsMargins(16, 16, 16, 16)
        form.setSpacing(10)

        self.lbl_span = QLabel("—", card)
        self.lbl_root_chord = QLabel("—", card)
        self.lbl_fins = QLabel("—", card)
        self.lbl_propeller = QLabel("—", card)
        self.lbl_static_margin = QLabel("—", card)
        self.lbl_mass_cg = QLabel("—", card)

        form.addRow("Envergure de référence :", self.lbl_span)
        form.addRow("Corde d'emplanture :", self.lbl_root_chord)
        form.addRow("Dérives verticales :", self.lbl_fins)
        form.addRow("Hélice propulsive arrière :", self.lbl_propeller)
        form.addRow("Marge statique estimée :", self.lbl_static_margin)
        form.addRow("Masse & position CG :", self.lbl_mass_cg)

        root.addWidget(card)
        root.addStretch(1)

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Refresh displayed aircraft, propulsion, and CG metrics from JobConfig."""
        _, _, span_val, _ = job.bounds_for("span")
        _, _, c0_val, _ = job.bounds_for("c0")
        self.lbl_span.setText(f"{span_val:.3f} m")
        self.lbl_root_chord.setText(f"{c0_val:.3f} m")

        if job.fins.enabled:
            self.lbl_fins.setText(f"Activées ({job.fins.layout}, h={job.fins.height_m:.2f} m)")
        else:
            self.lbl_fins.setText("Désactivées")

        prop = getattr(job, "propeller", None)
        if prop is not None and prop.enabled:
            self.lbl_propeller.setText(
                f"Activée ({prop.num_blades} pales, D={prop.diameter_m * 1e3:.0f} mm)"
            )
        else:
            self.lbl_propeller.setText("Désactivée (mode planeur pur)")

        if metrics and metrics.get("valid"):
            sm = float(metrics.get("static_margin_pct", 0.0))
            mass = float(metrics.get("mass_kg", 0.0))
            xcg = float(metrics.get("x_cg_m", 0.0))
            self.lbl_static_margin.setText(f"{sm:.2f} %")
            self.lbl_mass_cg.setText(f"{mass:.3f} kg @ X_cg = {xcg * 1e3:.1f} mm")
        else:
            self.lbl_static_margin.setText("N/A")
            self.lbl_mass_cg.setText(f"{job.mission.fixed_mass_kg:.3f} kg (fixe)")
