"""Onglet 2 : Moteur Génétique NSGA-II, graphiques PyQtGraph 60 FPS et console colorée."""
from __future__ import annotations

import html
import threading
import time
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import QThreadPool, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSpinBox,
    QSplitter,
    QTextEdit,
    QVBoxLayout,
    QWidget,
)
from PySide6.QtCore import Qt

from droneopt.config import JobConfig
from droneopt.desktop.theme import get_palette
from droneopt.desktop.workers import WorkerRunnable
from droneopt.optimizer import run_job


class OptimizerTab(QWidget):
    """Tab 2 hosting NSGA-II cycle controls, dual high-FPS PyQtGraph plots, and colored logs."""

    sig_state_changed = Signal(str)
    sig_start_requested = Signal()
    sig_stop_requested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build action bar, dual convergence/dispersion PyQtGraph widgets, and log console."""
        super().__init__(parent)
        self.setObjectName("OptimizerTab")

        self._job: JobConfig = JobConfig()
        self._thread_pool: QThreadPool | None = None
        self._auto_launch_worker: bool = False
        self._active_run_dir: Path | None = None
        self.last_saved_population_path: Path | None = None
        self.run_state: str = "IDLE"
        self._pause_event = threading.Event()
        self._pause_event.set()
        self._stop_requested: bool = False

        self._generations: list[int] = []
        self._hypervolumes: list[float] = []
        self._conv_distances: list[float] = []
        self._max_lds: list[float] = []
        self._feasible_pcts: list[float] = []
        self.population_snapshot: list[dict[str, Any]] = []

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # -- Barre d'actions & budget NSGA-II ---------------------------- #
        action_card = QFrame(self)
        action_card.setProperty("card", True)
        action_outer = QVBoxLayout(action_card)
        action_outer.setContentsMargins(12, 10, 12, 10)
        action_outer.setSpacing(8)

        top_row = QHBoxLayout()
        title = QLabel("Moteur Génétique NSGA-II & Convergence Temps Réel", action_card)
        title.setProperty("sectionTitle", True)
        top_row.addWidget(title)
        top_row.addStretch(1)

        self.lbl_algo_summary = QLabel("Population : — | Générations : —", action_card)
        self.lbl_algo_summary.setProperty("muted", True)
        top_row.addWidget(self.lbl_algo_summary)
        action_outer.addLayout(top_row)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Pop :", action_card))
        self.spin_pop_size = QSpinBox(action_card)
        self.spin_pop_size.setRange(10, 1000)
        self.spin_pop_size.setValue(120)
        ctrl_row.addWidget(self.spin_pop_size)

        ctrl_row.addWidget(QLabel("Gén :", action_card))
        self.spin_n_gen = QSpinBox(action_card)
        self.spin_n_gen.setRange(5, 2000)
        self.spin_n_gen.setValue(150)
        ctrl_row.addWidget(self.spin_n_gen)

        ctrl_row.addSpacing(12)
        self.btn_start = QPushButton("Démarrer", action_card)
        self.btn_start.setObjectName("OptimizerStartButton")
        self.btn_start.setProperty("accent", True)
        self.btn_start.clicked.connect(self.start_optimization)

        self.btn_pause = QPushButton("Suspendre", action_card)
        self.btn_pause.setObjectName("OptimizerPauseButton")
        self.btn_pause.setEnabled(False)
        self.btn_pause.clicked.connect(self.toggle_pause)

        self.btn_stop = QPushButton("Arrêt Propre", action_card)
        self.btn_stop.setObjectName("OptimizerStopButton")
        self.btn_stop.setEnabled(False)
        self.btn_stop.clicked.connect(lambda: self.stop_cleanly())

        ctrl_row.addWidget(self.btn_start)
        ctrl_row.addWidget(self.btn_pause)
        ctrl_row.addWidget(self.btn_stop)
        ctrl_row.addStretch(1)

        self.lbl_state = QLabel("État : IDLE", action_card)
        self.lbl_state.setObjectName("OptimizerStateLabel")
        ctrl_row.addWidget(self.lbl_state)
        action_outer.addLayout(ctrl_row)

        self.progress_bar = QProgressBar(action_card)
        self.progress_bar.setObjectName("OptimizerProgressBar")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        action_outer.addWidget(self.progress_bar)
        root.addWidget(action_card)

        # -- Deux Graphiques Haute Fréquence PyQtGraph (60 FPS) ---------- #
        plots_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        plots_splitter.setObjectName("OptimizerPlotsSplitter")

        self.hypervolume_plot = pg.PlotWidget(title="Hypervolume & Distance de Convergence")
        self.hypervolume_plot.setObjectName("OptimizerConvergencePlot")
        self.convergence_plot = self.hypervolume_plot
        self.hypervolume_plot.showGrid(x=True, y=True, alpha=0.25)
        self.hypervolume_plot.addLegend()
        self.hypervolume_plot.setLabel("left", "Indice / Distance")
        self.hypervolume_plot.setLabel("bottom", "Génération")
        self.curve_hypervolume = self.hypervolume_plot.plot(
            [], [], pen=pg.mkPen("#38BDF8", width=2), name="Hypervolume"
        )
        self.curve_conv_dist = self.hypervolume_plot.plot(
            [], [], pen=pg.mkPen("#A855F7", width=2), name="Dist. Convergence"
        )

        self.finesse_plot = pg.PlotWidget(title="Finesse Max (L/D) & Respect Contraintes")
        self.finesse_plot.setObjectName("OptimizerFinessePlot")
        self.finesse_plot.showGrid(x=True, y=True, alpha=0.25)
        self.finesse_plot.addLegend()
        self.finesse_plot.setLabel("left", "L/D & Contraintes (%)")
        self.finesse_plot.setLabel("bottom", "Génération")
        self.curve_max_ld = self.finesse_plot.plot(
            [], [], pen=pg.mkPen("#22C55E", width=2), name="Finesse Max L/D"
        )
        self.curve_feasible_pct = self.finesse_plot.plot(
            [], [], pen=pg.mkPen("#F59E0B", width=2), name="Contraintes OK (%)"
        )

        plots_splitter.addWidget(self.hypervolume_plot)
        plots_splitter.addWidget(self.finesse_plot)
        root.addWidget(plots_splitter, stretch=3)

        # -- Console d'ingénierie colorée (INFO / WARNING / SUCCESS) ----- #
        log_card = QFrame(self)
        log_card.setProperty("card", True)
        log_layout = QVBoxLayout(log_card)
        log_layout.setContentsMargins(10, 8, 10, 8)
        log_layout.setSpacing(4)
        log_hdr = QLabel("Console d'Ingénierie NSGA-II", log_card)
        log_hdr.setProperty("sectionTitle", True)
        log_layout.addWidget(log_hdr)

        self.console_log = QTextEdit(log_card)
        self.console_log.setObjectName("OptimizerConsoleLog")
        self.console_log.setReadOnly(True)
        self.console_log.setMaximumHeight(175)
        log_layout.addWidget(self.console_log)
        root.addWidget(log_card, stretch=1)

    def bind_thread_pool(self, thread_pool: QThreadPool, *, auto_launch: bool = True) -> None:
        """Bind a QThreadPool for background NSGA-II job dispatch."""
        self._thread_pool = thread_pool
        self._auto_launch_worker = bool(auto_launch)

    def _set_run_state(self, state: str) -> None:
        """Update cycle state and Start/Pause/Stop button availability atomically."""
        self.run_state = str(state)
        self.lbl_state.setText(f"État : {self.run_state}")

        running = self.run_state == "RUNNING"
        paused = self.run_state == "PAUSED"
        active = running or paused

        self.btn_start.setEnabled(not active)
        self.btn_pause.setEnabled(active)
        self.btn_pause.setText("Reprendre" if paused else "Suspendre")
        self.btn_stop.setEnabled(active)
        self.sig_state_changed.emit(self.run_state)

    def start_optimization(self, *, output_dir: Path | str | None = None) -> WorkerRunnable | None:
        """Transition cycle to RUNNING and dispatch NSGA-II asynchronously when bound."""
        self._stop_requested = False
        self._pause_event.set()
        self.clear_metrics()
        self.progress_bar.setValue(0)
        self._set_run_state("RUNNING")
        self.append_log(
            f"Optimisation NSGA-II démarrée (Pop={self.spin_pop_size.value()}, "
            f"Gen={self.spin_n_gen.value()}).",
            level="INFO",
        )
        self.sig_start_requested.emit()

        if self._auto_launch_worker and self._thread_pool is not None:
            return self.run_async_optimization(self._thread_pool, output_dir=output_dir)
        return None

    def toggle_pause(self) -> str:
        """Toggle between RUNNING and PAUSED states without losing population data."""
        if self.run_state == "RUNNING":
            self._pause_event.clear()
            self._set_run_state("PAUSED")
            self.append_log("Optimisation suspendue par l'utilisateur.", level="WARNING")
        elif self.run_state == "PAUSED":
            self._pause_event.set()
            self._set_run_state("RUNNING")
            self.append_log("Reprise du moteur génétique NSGA-II.", level="INFO")
        return self.run_state

    def stop_cleanly(self, *, save_dir: Path | str | None = None) -> Path | None:
        """Request clean termination and persist the current population snapshot on disk."""
        self._stop_requested = True
        self._pause_event.set()
        if self._active_run_dir is not None and self._active_run_dir.exists():
            (self._active_run_dir / "STOP").write_text("stop", encoding="utf-8")

        saved_path: Path | None = None
        target_dir = Path(save_dir) if save_dir is not None else self._active_run_dir
        if target_dir is not None and self.population_snapshot:
            target_dir.mkdir(parents=True, exist_ok=True)
            saved_path = target_dir / "population_saved.csv"
            pd.DataFrame(self.population_snapshot).to_csv(saved_path, index=False)
            self.last_saved_population_path = saved_path

        self._set_run_state("STOPPED")
        self.append_log("Arrêt propre demandé — population courante sauvegardée.", level="SUCCESS")
        self.sig_stop_requested.emit()
        return saved_path

    def run_async_optimization(
        self,
        thread_pool: QThreadPool,
        *,
        output_dir: Path | str | None = None,
    ) -> WorkerRunnable:
        """Launch droneopt.optimizer.run_job on a worker thread with progress polling."""
        run_root = Path(output_dir) if output_dir is not None else Path("runs") / f"desktop-{time.strftime('%Y%m%d-%H%M%S')}"
        run_root.mkdir(parents=True, exist_ok=True)
        self._active_run_dir = run_root

        job_copy = JobConfig.from_dict(self._job.to_dict())
        job_copy.algo.pop_size = int(self.spin_pop_size.value())
        job_copy.algo.n_gen = int(self.spin_n_gen.value())

        def _worker_fn(log_callback=None) -> str:
            if log_callback is not None:
                log_callback(f"[NSGA-II] Dossier run : {run_root}")
            run_job(job_copy, run_root)
            return str(run_root)

        worker = WorkerRunnable(_worker_fn)
        worker.signals.sig_result.connect(lambda _res: self._on_async_finished(True))
        worker.signals.sig_error.connect(lambda msg, _tb: self._on_async_finished(False, msg))
        thread_pool.start(worker)
        return worker

    def _on_async_finished(self, ok: bool, err: str = "") -> None:
        """Finalize UI state after background NSGA-II job ends."""
        if ok:
            self.progress_bar.setValue(100)
            self._set_run_state("COMPLETED")
            self.append_log("Optimisation NSGA-II convergée et archivée.", level="SUCCESS")
        else:
            self._set_run_state("STOPPED")
            self.append_log(f"Erreur solveur : {err}", level="ERROR")

    def clear_metrics(self) -> None:
        """Reset cached convergence curves for a fresh optimization run."""
        self._generations.clear()
        self._hypervolumes.clear()
        self._conv_distances.clear()
        self._max_lds.clear()
        self._feasible_pcts.clear()
        for curve in (
            self.curve_hypervolume,
            self.curve_conv_dist,
            self.curve_max_ld,
            self.curve_feasible_pct,
        ):
            curve.setData([], [])

    def append_generation_metrics(
        self,
        gen: int,
        hypervolume: float,
        conv_dist: float,
        max_ld: float,
        feasible_pct: float,
    ) -> None:
        """Append one generation point to both PyQtGraph vector plots and progress bar."""
        self._generations.append(int(gen))
        self._hypervolumes.append(float(hypervolume))
        self._conv_distances.append(float(conv_dist))
        self._max_lds.append(float(max_ld))
        self._feasible_pcts.append(float(feasible_pct))

        gx = np.asarray(self._generations, dtype=float)
        self.curve_hypervolume.setData(gx, np.asarray(self._hypervolumes, dtype=float))
        self.curve_conv_dist.setData(gx, np.asarray(self._conv_distances, dtype=float))
        self.curve_max_ld.setData(gx, np.asarray(self._max_lds, dtype=float))
        self.curve_feasible_pct.setData(gx, np.asarray(self._feasible_pcts, dtype=float))

        n_gen = max(1, int(self.spin_n_gen.value()))
        pct = min(100, max(0, int(round(100.0 * float(gen) / float(n_gen)))))
        self.progress_bar.setValue(pct)

    def append_log(self, message: str, *, level: str | None = None) -> None:
        """Append a syntax-highlighted log entry (INFO, WARNING, SUCCESS, ERROR)."""
        raw = str(message)
        resolved = level
        if resolved is None:
            upper = raw.upper()
            if "WARNING" in upper:
                resolved = "WARNING"
            elif "SUCCESS" in upper or "CONVERG" in upper:
                resolved = "SUCCESS"
            elif "ERROR" in upper or "ERREUR" in upper:
                resolved = "ERROR"
            else:
                resolved = "INFO"

        level_u = str(resolved).upper()
        colors = {
            "INFO": "#38BDF8",
            "WARNING": "#F59E0B",
            "SUCCESS": "#22C55E",
            "ERROR": "#EF4444",
        }
        color = colors.get(level_u, "#94A3B8")
        safe_msg = html.escape(raw)
        self.console_log.append(
            f'<span style="color:{color}; font-weight:700;">[{level_u}]</span> '
            f'<span>{safe_msg}</span>'
        )

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Update displayed NSGA-II budget parameters from JobConfig."""
        del metrics
        self._job = job
        self.spin_pop_size.setValue(int(job.algo.pop_size))
        self.spin_n_gen.setValue(int(job.algo.n_gen))
        self.lbl_algo_summary.setText(
            f"Population : {job.algo.pop_size} individus | "
            f"Générations : {job.algo.n_gen} | "
            f"Objectifs : {', '.join(job.objectives)}"
        )

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Update PyQtGraph plot canvas colors when switching dark/light themes."""
        palette = get_palette(dark_mode)
        for plot in (self.hypervolume_plot, self.finesse_plot):
            plot.setBackground(palette.bg_surface)
            for axis_name in ("left", "bottom"):
                axis = plot.getPlotItem().getAxis(axis_name)
                axis.setPen(palette.border)
                axis.setTextPen(palette.text_secondary)
