"""Onglet 4 : Soufflerie Numérique 3D native."""
from __future__ import annotations

from collections.abc import Mapping
from typing import TYPE_CHECKING, Any

from PySide6.QtCore import Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig
from droneopt.desktop.viewport_3d import AerodynamicControlPanel

if TYPE_CHECKING:
    from droneopt.desktop.viewport_3d import AerodynamicViewport3D


class PostProc3DTab(QWidget):
    """Tab 4 controlling native 3D CFD post-processing and wind-tunnel dock state."""

    detach_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the 3D Wind Tunnel inspection control tab with aerodynamic toolbox."""
        super().__init__(parent)
        self.setObjectName("PostProc3DTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        title = QLabel("Soufflerie Numérique 3D Native & Post-Traitement VTK", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 12, 12, 12)
        card_layout.setSpacing(8)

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

        scroll = QScrollArea(self)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.control_panel = AerodynamicControlPanel(parent=scroll)
        scroll.setWidget(self.control_panel)
        root.addWidget(scroll, stretch=1)

    def bind_viewport(self, viewport: AerodynamicViewport3D) -> None:
        """Bind tab aerodynamic controls to the active AerodynamicViewport3D widget."""
        self.control_panel.bind_viewport(viewport)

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
