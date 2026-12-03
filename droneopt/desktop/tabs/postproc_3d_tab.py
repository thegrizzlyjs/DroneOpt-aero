"""Onglet 4 : Soufflerie Numérique 3D native."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import QFrame, QHBoxLayout, QLabel, QPushButton, QVBoxLayout, QWidget

from droneopt.config import JobConfig


class PostProc3DTab(QWidget):
    """Tab 4 controlling native 3D CFD post-processing and wind-tunnel dock state."""

    detach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the 3D Wind Tunnel inspection control tab."""
        super().__init__(parent)
        self.setObjectName("PostProc3DTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Soufflerie Numérique 3D Native & Post-Traitement VTK", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        self.lbl_scene_status = QLabel("Scène active : géométrie de référence", card)
        self.lbl_scene_status.setProperty("muted", True)
        card_layout.addWidget(self.lbl_scene_status)

        actions = QHBoxLayout()
        self.btn_toggle_detach = QPushButton("Détacher / Rattacher la Soufflerie 3D", card)
        self.btn_toggle_detach.setObjectName("ToggleWindTunnelDockButton")
        self.btn_toggle_detach.clicked.connect(self.detach_requested.emit)
        actions.addWidget(self.btn_toggle_detach)
        actions.addStretch(1)
        card_layout.addLayout(actions)

        root.addWidget(card)
        root.addStretch(1)

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Update displayed 3D wind-tunnel scene metadata from active JobConfig."""
        del metrics
        prop = getattr(job, "propeller", None)
        prop_state = "avec disque actuateur + spinner" if (prop and prop.enabled) else "sans hélice"
        fins_state = f"dérives {job.fins.layout}" if job.fins.enabled else "aile pure"
        self.lbl_scene_status.setText(
            f"Configuration 3D prête : {fins_state}, {prop_state} "
            f"(résolution {job.resolution.spanwise}x{job.resolution.chordwise})."
        )
