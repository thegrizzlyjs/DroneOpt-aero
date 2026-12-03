"""Onglet 2 : Moteur Génétique NSGA-II et convergence en direct."""
from __future__ import annotations

from collections.abc import Mapping
from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtWidgets import QFrame, QLabel, QProgressBar, QVBoxLayout, QWidget

from droneopt.config import JobConfig
from droneopt.desktop.theme import get_palette


class OptimizerTab(QWidget):
    """Tab 2 hosting NSGA-II optimization controls and live convergence plots."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the NSGA-II monitoring tab with progress bar and PyQtGraph canvas."""
        super().__init__(parent)
        self.setObjectName("OptimizerTab")

        root = QVBoxLayout(self)
        root.setContentsMargins(16, 16, 16, 16)
        root.setSpacing(12)

        title = QLabel("Moteur Génétique NSGA-II & Convergence Temps Réel", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        card = QFrame(self)
        card.setProperty("card", True)
        card_layout = QVBoxLayout(card)
        card_layout.setContentsMargins(14, 14, 14, 14)
        card_layout.setSpacing(10)

        self.lbl_algo_summary = QLabel("Population : — | Générations : —", card)
        self.lbl_algo_summary.setProperty("muted", True)
        card_layout.addWidget(self.lbl_algo_summary)

        self.progress_bar = QProgressBar(card)
        self.progress_bar.setObjectName("OptimizerProgressBar")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        card_layout.addWidget(self.progress_bar)

        self.convergence_plot = pg.PlotWidget(title="Convergence Hypervolume / Finesse")
        self.convergence_plot.setObjectName("OptimizerConvergencePlot")
        self.convergence_plot.showGrid(x=True, y=True, alpha=0.25)
        self.convergence_plot.setLabel("left", "Objectif")
        self.convergence_plot.setLabel("bottom", "Génération")
        card_layout.addWidget(self.convergence_plot, stretch=1)

        root.addWidget(card, stretch=1)

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Update displayed NSGA-II budget parameters from JobConfig."""
        del metrics
        self.lbl_algo_summary.setText(
            f"Population : {job.algo.pop_size} individus | "
            f"Générations : {job.algo.n_gen} | "
            f"Objectifs : {', '.join(job.objectives)}"
        )

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Update PyQtGraph plot canvas colors when switching dark/light themes."""
        palette = get_palette(dark_mode)
        self.convergence_plot.setBackground(palette.bg_surface)
        for axis_name in ("left", "bottom"):
            axis = self.convergence_plot.getPlotItem().getAxis(axis_name)
            axis.setPen(palette.border)
            axis.setTextPen(palette.text_secondary)
