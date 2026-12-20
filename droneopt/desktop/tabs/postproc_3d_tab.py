"""Onglet 4 : Soufflerie Numérique 3D native et barres d'outils VTK rétractables."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QDoubleSpinBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPushButton,
    QScrollArea,
    QSplitter,
    QToolBar,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig
from droneopt.desktop.viewport_3d import AerodynamicControlPanel, AerodynamicViewport3D


class PostProc3DTab(QWidget):
    """Tab 4 embedding AerodynamicViewport3D controls and dockable VTK toolbars."""

    detach_requested = Signal()

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        create_embedded_viewport: bool = True,
    ) -> None:
        """Build the 3D wind-tunnel tab with retractable toolbars and integrated control panel."""
        super().__init__(parent)
        self.setObjectName("PostProc3DTab")

        self._viewport: AerodynamicViewport3D | None = None
        self.embedded_viewport: AerodynamicViewport3D | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(10, 10, 10, 10)
        root.setSpacing(8)

        # -- Header + bascule visibilité barres rétractables ------------- #
        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(12, 10, 12, 10)
        card_layout.setSpacing(6)

        hdr_row = QHBoxLayout()
        title = QLabel("Soufflerie Numérique 3D Native & Post-Traitement VTK", card)
        title.setProperty("sectionTitle", True)
        self.lbl_scene_status = QLabel("Scène active : géométrie de référence", card)
        self.lbl_scene_status.setProperty("muted", True)
        hdr_row.addWidget(title)
        hdr_row.addStretch(1)
        hdr_row.addWidget(self.lbl_scene_status)
        card_layout.addLayout(hdr_row)

        actions = QHBoxLayout()
        self.btn_toggle_detach = QPushButton("Détacher / Rattacher la Soufflerie 3D", card)
        self.btn_toggle_detach.setObjectName("ToggleWindTunnelDockButton")
        self.btn_toggle_detach.clicked.connect(self.detach_requested.emit)
        actions.addWidget(self.btn_toggle_detach)
        actions.addStretch(1)
        card_layout.addLayout(actions)
        root.addWidget(card)

        # -- Cadre dockable avec QToolBar rétractables ------------------- #
        self.toolbar_host = QMainWindow(self)
        self.toolbar_host.setWindowFlags(Qt.WindowType.Widget)
        self.toolbar_host.setObjectName("PostProc3DToolbarHost")

        self.toolbar_slice = QToolBar("Plan de Coupe", self.toolbar_host)
        self.toolbar_slice.setObjectName("ToolbarSlice")
        self.toolbar_slice.setMovable(True)
        self.toolbar_slice.setFloatable(True)
        self.tb_slice_axis = QComboBox(self.toolbar_slice)
        self.tb_slice_axis.addItems(["X", "Y", "Z"])
        self.tb_slice_pos = QDoubleSpinBox(self.toolbar_slice)
        self.tb_slice_pos.setRange(-2.0, 3.0)
        self.tb_slice_pos.setValue(0.4)
        self.tb_slice_pos.setSuffix(" m")
        self.tb_btn_slice = QPushButton("Coupe", self.toolbar_slice)
        self.tb_btn_slice.clicked.connect(self._on_toolbar_slice)
        self.toolbar_slice.addWidget(QLabel(" Coupe:", self.toolbar_slice))
        self.toolbar_slice.addWidget(self.tb_slice_axis)
        self.toolbar_slice.addWidget(self.tb_slice_pos)
        self.toolbar_slice.addWidget(self.tb_btn_slice)
        self.toolbar_host.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar_slice)

        self.toolbar_streamlines = QToolBar("Filets de Courant", self.toolbar_host)
        self.toolbar_streamlines.setObjectName("ToolbarStreamlines")
        self.toolbar_streamlines.setMovable(True)
        self.toolbar_streamlines.setFloatable(True)
        self.tb_btn_streams = QPushButton("Générer Filets RK45", self.toolbar_streamlines)
        self.tb_btn_streams.clicked.connect(self._on_toolbar_streamlines)
        self.toolbar_streamlines.addWidget(self.tb_btn_streams)
        self.toolbar_host.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar_streamlines)

        self.toolbar_isosurface = QToolBar("Iso-Surfaces", self.toolbar_host)
        self.toolbar_isosurface.setObjectName("ToolbarIsosurface")
        self.toolbar_isosurface.setMovable(True)
        self.toolbar_isosurface.setFloatable(True)
        self.tb_iso_scalar = QComboBox(self.toolbar_isosurface)
        self.tb_iso_scalar.addItems(["Pressure_Coefficient", "Q_Criterion"])
        self.tb_iso_val = QDoubleSpinBox(self.toolbar_isosurface)
        self.tb_iso_val.setRange(-100000.0, 100000.0)
        self.tb_iso_val.setValue(-1.0)
        self.tb_btn_iso = QPushButton("Iso-Surface", self.toolbar_isosurface)
        self.tb_btn_iso.clicked.connect(self._on_toolbar_iso)
        self.toolbar_isosurface.addWidget(QLabel(" Iso:", self.toolbar_isosurface))
        self.toolbar_isosurface.addWidget(self.tb_iso_scalar)
        self.toolbar_isosurface.addWidget(self.tb_iso_val)
        self.toolbar_isosurface.addWidget(self.tb_btn_iso)
        self.toolbar_host.addToolBar(Qt.ToolBarArea.TopToolBarArea, self.toolbar_isosurface)

        # Toggle buttons for retractable toolbars
        for label, tb in (
            ("Barre Coupes", self.toolbar_slice),
            ("Barre Streamlines", self.toolbar_streamlines),
            ("Barre Iso-Surfaces", self.toolbar_isosurface),
        ):
            tbtn = QPushButton(label, card)
            tbtn.setCheckable(True)
            tbtn.setChecked(True)
            tbtn.toggled.connect(tb.setVisible)
            actions.addWidget(tbtn)

        # -- Contenu principal de toolbar_host --------------------------- #
        body_splitter = QSplitter(Qt.Orientation.Horizontal, self.toolbar_host)
        scroll = QScrollArea(body_splitter)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        self.control_panel = AerodynamicControlPanel(parent=scroll)
        scroll.setWidget(self.control_panel)
        body_splitter.addWidget(scroll)

        if create_embedded_viewport:
            self.embedded_viewport = AerodynamicViewport3D(body_splitter)
            body_splitter.addWidget(self.embedded_viewport)
            body_splitter.setStretchFactor(0, 4)
            body_splitter.setStretchFactor(1, 6)
            self.bind_viewport(self.embedded_viewport)

        self.toolbar_host.setCentralWidget(body_splitter)
        root.addWidget(self.toolbar_host, stretch=1)

    def bind_viewport(self, viewport: AerodynamicViewport3D) -> None:
        """Bind tab aerodynamic controls and dockable toolbars to AerodynamicViewport3D."""
        self._viewport = viewport
        self.control_panel.bind_viewport(viewport)

    def _on_toolbar_slice(self) -> None:
        if self._viewport is not None:
            self._viewport.update_orthogonal_slice(
                self.tb_slice_axis.currentText(),
                float(self.tb_slice_pos.value()),
            )

    def _on_toolbar_streamlines(self) -> None:
        if self._viewport is None or self._viewport.mesh_volume is None:
            return
        b = self._viewport._reference_scene_bounds() or self._viewport.mesh_volume.bounds
        seed = (float(b[0] + 0.15 * (b[1] - b[0])), 0.5 * float(b[2] + b[3]), 0.5 * float(b[4] + b[5]))
        self._viewport.generate_streamlines(seed_point=seed, radius=0.20, n_points=50)

    def _on_toolbar_iso(self) -> None:
        if self._viewport is not None:
            self._viewport.update_isosurface(
                self.tb_iso_scalar.currentText(),
                float(self.tb_iso_val.value()),
            )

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

    def close_resources(self) -> None:
        """Close the optional embedded viewport cleanly during window teardown."""
        if self.embedded_viewport is not None:
            self.embedded_viewport.close_plotter()
