"""Tiroir analytique PyQtGraph 60 FPS et rétrolien 2D -> 3D pour Workspace Optimization."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np
import pyqtgraph as pg
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, QTimer, Signal
from PySide6.QtGui import QMouseEvent
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QProgressBar,
    QPushButton,
    QSplitter,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import default_vector, keys_for
from droneopt.desktop.i18n import tr, translate_widget_tree
from droneopt.desktop.theme_studio import studio_icon
from droneopt.desktop.widgets.profile_selector_bar import ProfileSelectorBar


class _HeaderDetachFilter(QObject):
    """Detect Ctrl+Click on editor headers to trigger multi-monitor window detachment."""

    def __init__(self, drawer: AnalyticsDrawer) -> None:
        super().__init__(drawer)
        self._drawer = drawer

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Emit detachRequested on Ctrl/Cmd + LeftButton click in header."""
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
            and (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        ):
            QTimer.singleShot(0, self._drawer.detachRequested.emit)
            return True
        return super().eventFilter(watched, event)


def _finite_float(val: Any, fallback: float = 0.0) -> float:
    """Convert raw numeric metric to finite float with safe fallback."""
    if val is None or isinstance(val, bool):
        return fallback
    try:
        out = float(val)
    except (TypeError, ValueError):
        return fallback
    return out if math.isfinite(out) else fallback


def _pick_metric(rec: Mapping[str, Any], keys: Sequence[str], fallback: float = 0.0) -> float:
    """Return the first present finite float value among candidate alias keys."""
    for key in keys:
        if key in rec and rec[key] is not None:
            val = _finite_float(rec[key], float("nan"))
            if math.isfinite(val):
                return val
    return fallback


class AnalyticsDrawer(QFrame):
    """Dual PyQtGraph convergence + interactive Pareto drawer with live 2D -> 3D hover linking."""

    candidateHovered = Signal(dict)
    candidateSelected = Signal(dict)
    paretoCandidateTriggered = Signal(object)
    candidateRecordActivated = Signal(dict)
    detachRequested = Signal()
    runOptimizationRequested = Signal()
    stopOptimizationRequested = Signal()
    evaluateVlmRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the header bar, coordinated vertical splitter, and 60 FPS PyQtGraph canvases."""
        super().__init__(parent)
        self.setObjectName("AnalyticsDrawer")
        self.setProperty("studioEditor", True)
        self.setStyleSheet(
            "QFrame#AnalyticsDrawer { background-color: #303030; border: 1px solid #222222; border-radius: 4px; }"
        )

        self._gens: list[int] = []
        self._mean_fitness: list[float] = []
        self._best_ld: list[float] = []
        self._candidates: list[dict[str, Any]] = []
        self._candidate_vectors: list[list[float]] = []
        self._last_hovered_idx: int | None = None
        self.active_candidate_index: int | None = None
        self._last_vlm_polar: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # -- En-tête compact 24 px (Ctrl+Clic ou bouton détachement) ---- #
        self.header_frame = QFrame(self)
        self.header_frame.setObjectName("AnalyticsHeader")
        self.header_frame.setFixedHeight(24)
        self.header_frame.setStyleSheet(
            "QFrame#AnalyticsHeader { background-color: #242424; border-bottom: 1px solid #222222; }"
        )
        hdr_layout = QHBoxLayout(self.header_frame)
        hdr_layout.setContentsMargins(8, 0, 6, 0)
        hdr_layout.setSpacing(6)

        lbl_title = QLabel("Tiroir Analytique — Convergence & Pareto", self.header_frame)
        lbl_title.setStyleSheet("color: #E6E6E6; font-size: 11px; font-weight: 700;")
        hdr_layout.addWidget(lbl_title)
        hdr_layout.addStretch(1)

        self.combo_axes = QComboBox(self.header_frame)
        self.combo_axes.setObjectName("ParetoAxesCombo")
        self.combo_axes.addItems(["CD vs CL", "Masse vs L/D"])
        self.combo_axes.setFixedHeight(20)
        self.combo_axes.currentTextChanged.connect(lambda _t: self._refresh_pareto_scatter())
        hdr_layout.addWidget(self.combo_axes)

        self.btn_detach = QPushButton(self.header_frame)
        self.btn_detach.setObjectName("AnalyticsDetachButton")
        self.btn_detach.setFixedSize(20, 20)
        self.btn_detach.setToolTip("Détacher en fenêtre indépendante (ou Ctrl + Clic)")
        ico = studio_icon("fa5s.external-link-alt", "#CCCCCC")
        if not ico.isNull():
            self.btn_detach.setIcon(ico)
        else:
            self.btn_detach.setText("↗")
        self.btn_detach.clicked.connect(self.detachRequested.emit)
        hdr_layout.addWidget(self.btn_detach)

        self._header_filter = _HeaderDetachFilter(self)
        self.header_frame.installEventFilter(self._header_filter)
        root.addWidget(self.header_frame)

        # -- Bandeau de pilotage solveur (NSGA-II / VLM) ---------------- #
        self.solver_bar = QFrame(self)
        self.solver_bar.setObjectName("AnalyticsSolverBar")
        self.solver_bar.setFixedHeight(30)
        self.solver_bar.setStyleSheet(
            "QFrame#AnalyticsSolverBar { background-color: #2A2A2A; border-bottom: 1px solid #222222; }"
        )
        solver_layout = QHBoxLayout(self.solver_bar)
        solver_layout.setContentsMargins(8, 3, 8, 3)
        solver_layout.setSpacing(6)

        self.btn_run_nsga2 = QPushButton("Lancer NSGA-II", self.solver_bar)
        self.btn_run_nsga2.setObjectName("AnalyticsRunNsga2Btn")
        self.btn_run_nsga2.setFixedHeight(22)
        run_ico = studio_icon("fa5s.play", "#1A1A1A")
        if not run_ico.isNull():
            self.btn_run_nsga2.setIcon(run_ico)
        self.btn_run_nsga2.setStyleSheet(
            "QPushButton { background-color: #E87D0D; color: #1A1A1A; border: 1px solid #E87D0D;"
            " border-radius: 4px; padding: 1px 10px; font-size: 11px; font-weight: 700; }"
            "QPushButton:hover { background-color: #F59E0B; }"
            "QPushButton:disabled { background-color: #3D3D3D; border-color: #222222; color: #7A7A7A; }"
        )
        self.btn_run_nsga2.clicked.connect(self.runOptimizationRequested.emit)
        solver_layout.addWidget(self.btn_run_nsga2)

        self.btn_stop_nsga2 = QPushButton("Arrêter", self.solver_bar)
        self.btn_stop_nsga2.setObjectName("AnalyticsStopNsga2Btn")
        self.btn_stop_nsga2.setFixedHeight(22)
        self.btn_stop_nsga2.setEnabled(False)
        self.btn_stop_nsga2.setStyleSheet(
            "QPushButton { background-color: #2B2B2B; color: #E6E6E6; border: 1px solid #222222;"
            " border-radius: 4px; padding: 1px 8px; font-size: 11px; }"
            "QPushButton:hover { background-color: #E05252; border-color: #E05252; color: #FFFFFF; }"
            "QPushButton:disabled { color: #6E6E6E; }"
        )
        self.btn_stop_nsga2.clicked.connect(self.stopOptimizationRequested.emit)
        solver_layout.addWidget(self.btn_stop_nsga2)

        self.btn_eval_vlm = QPushButton("VLM", self.solver_bar)
        self.btn_eval_vlm.setObjectName("AnalyticsEvalVlmBtn")
        self.btn_eval_vlm.setFixedHeight(22)
        self.btn_eval_vlm.setToolTip("Évaluer instantanément le design courant avec le solveur VLM")
        self.btn_eval_vlm.setStyleSheet(
            "QPushButton { background-color: #2B2B2B; color: #E6E6E6; border: 1px solid #222222;"
            " border-radius: 4px; padding: 1px 8px; font-size: 11px; }"
            "QPushButton:hover { background-color: #3D3D3D; }"
        )
        self.btn_eval_vlm.clicked.connect(self.evaluateVlmRequested.emit)
        solver_layout.addWidget(self.btn_eval_vlm)

        self.progress_bar = QProgressBar(self.solver_bar)
        self.progress_bar.setObjectName("AnalyticsSolverProgress")
        self.progress_bar.setRange(0, 100)
        self.progress_bar.setValue(0)
        self.progress_bar.setTextVisible(False)
        self.progress_bar.setFixedHeight(14)
        self.progress_bar.setStyleSheet(
            "QProgressBar { background-color: #1D1D1D; border: 1px solid #222222; border-radius: 3px; }"
            "QProgressBar::chunk { background-color: #4772B3; border-radius: 2px; }"
        )
        solver_layout.addWidget(self.progress_bar, stretch=1)

        self.lbl_solver_status = QLabel("Prêt", self.solver_bar)
        self.lbl_solver_status.setObjectName("AnalyticsSolverStatus")
        self.lbl_solver_status.setStyleSheet("color: #9E9E9E; font-size: 11px; font-weight: 600;")
        solver_layout.addWidget(self.lbl_solver_status)

        root.addWidget(self.solver_bar)
        self.profiles = ProfileSelectorBar(self)
        root.addWidget(self.profiles)

        # -- Double Graphique Coordonné ---------------------------------- #
        self.plots_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.plots_splitter.setObjectName("AnalyticsPlotsSplitter")

        # 1. Graphique supérieur : Historique de convergence
        self.convergence_plot = pg.PlotWidget(title="Convergence Fitness Moyenne & Meilleure Finesse L/D")
        self.convergence_plot.setObjectName("AnalyticsConvergencePlot")
        self.convergence_plot.setBackground("#242424")
        self.convergence_plot.showGrid(x=True, y=True, alpha=0.22)
        self.convergence_plot.addLegend(offset=(8, 8))
        self.convergence_plot.setLabel("bottom", tr("Génération"))
        self.convergence_plot.setLabel("left", tr("Fitness / L/D"))
        self.curve_mean_fitness = self.convergence_plot.plot(
            [],
            [],
            pen=pg.mkPen("#4772B3", width=2),
            name="Fitness moyenne",
        )
        self.curve_best_ld = self.convergence_plot.plot(
            [],
            [],
            pen=pg.mkPen("#E87D0D", width=2),
            name="Meilleure finesse L/D",
        )
        self.plots_splitter.addWidget(self.convergence_plot)

        # 2. Graphique inférieur : Nuage Pareto 2D interactif
        self.pareto_plot = pg.PlotWidget(title="Front de Pareto 2D (Survol / Clic → Maquette 3D)")
        self.pareto_plot.setObjectName("AnalyticsParetoPlot")
        self.pareto_plot.setBackground("#242424")
        self.pareto_plot.showGrid(x=True, y=True, alpha=0.22)
        self.pareto_scatter = pg.ScatterPlotItem(
            size=11,
            hoverable=True,
            hoverSize=15,
            pen=pg.mkPen("#E6E6E6", width=1),
            brush=pg.mkBrush("#4772B3"),
            hoverPen=pg.mkPen("#FFFFFF", width=2),
            hoverBrush=pg.mkBrush("#E87D0D"),
        )
        self.pareto_scatter.sigHovered.connect(self._on_scatter_hovered)
        self.pareto_scatter.sigClicked.connect(self._on_scatter_clicked)
        self.pareto_plot.addItem(self.pareto_scatter)
        self.pareto_plot.scene().sigMouseMoved.connect(self._on_scene_mouse_moved)
        self.plots_splitter.addWidget(self.pareto_plot)

        self.plots_splitter.setStretchFactor(0, 4)
        self.plots_splitter.setStretchFactor(1, 6)

        # -- Onglet 2 : Polaires VLM 2D/3D (CL(α), CD/L/D, Répartition cl(y)) -- #
        self.polar_splitter = QSplitter(Qt.Orientation.Vertical, self)
        self.polar_splitter.setObjectName("AnalyticsPolarSplitter")

        self.polar_cl_plot = pg.PlotWidget(title="Polaire VLM : CL(α) & Cm(α)")
        self.polar_cl_plot.setObjectName("AnalyticsPolarClPlot")
        self.polar_cl_plot.setBackground("#242424")
        self.polar_cl_plot.showGrid(x=True, y=True, alpha=0.22)
        self.polar_cl_plot.addLegend(offset=(8, 8))
        self.polar_cl_plot.setLabel("bottom", tr("Incidence α (°)"))
        self.polar_cl_plot.setLabel("left", tr("CL / Cm"))
        self.curve_polar_cl = self.polar_cl_plot.plot(
            [], [], pen=pg.mkPen("#4A90E2", width=2), symbol="o", symbolSize=5, name="CL(α)"
        )
        self.curve_polar_cm = self.polar_cl_plot.plot(
            [], [], pen=pg.mkPen("#E87D0D", width=2, style=Qt.PenStyle.DashLine), name="Cm(α)"
        )
        self.polar_splitter.addWidget(self.polar_cl_plot)

        self.polar_drag_plot = pg.PlotWidget(title="Finesse L/D(α) & Traînée CD(α)")
        self.polar_drag_plot.setObjectName("AnalyticsPolarDragPlot")
        self.polar_drag_plot.setBackground("#242424")
        self.polar_drag_plot.showGrid(x=True, y=True, alpha=0.22)
        self.polar_drag_plot.addLegend(offset=(8, 8))
        self.polar_drag_plot.setLabel("bottom", tr("Incidence α (°)"))
        self.polar_drag_plot.setLabel("left", tr("L/D / 100·CD"))
        self.curve_polar_ld = self.polar_drag_plot.plot(
            [], [], pen=pg.mkPen("#6BBF4E", width=2), symbol="t", symbolSize=5, name="L/D(α)"
        )
        self.curve_polar_cd = self.polar_drag_plot.plot(
            [], [], pen=pg.mkPen("#F59E0B", width=2, style=Qt.PenStyle.DotLine), name="100·CD(α)"
        )
        self.polar_splitter.addWidget(self.polar_drag_plot)

        self.spanwise_plot = pg.PlotWidget(title="Distribution de Portance en Envergure cl(y)")
        self.spanwise_plot.setObjectName("AnalyticsSpanwisePlot")
        self.spanwise_plot.setBackground("#242424")
        self.spanwise_plot.showGrid(x=True, y=True, alpha=0.22)
        self.spanwise_plot.addLegend(offset=(8, 8))
        self.spanwise_plot.setLabel("bottom", tr("Demi-envergure y (m)"))
        self.spanwise_plot.setLabel("left", tr("cl local"))
        self.curve_spanwise_cl = self.spanwise_plot.plot(
            [], [], pen=pg.mkPen("#38BDF8", width=2), name="cl(y) croisière"
        )
        self.curve_spanwise_clmax = self.spanwise_plot.plot(
            [], [], pen=pg.mkPen("#E05252", width=1.8, style=Qt.PenStyle.DashLine), name="clmax(y)"
        )
        self.polar_splitter.addWidget(self.spanwise_plot)
        self.polar_splitter.setStretchFactor(0, 1)
        self.polar_splitter.setStretchFactor(1, 1)
        self.polar_splitter.setStretchFactor(2, 1)

        self.view_tabs = QTabWidget(self)
        self.view_tabs.setObjectName("AnalyticsViewTabs")
        self.view_tabs.setDocumentMode(True)
        self.view_tabs.setStyleSheet(
            "QTabWidget::pane { border: 0px; background-color: #242424; }"
            "QTabBar::tab { background: #2B2B2B; color: #CCCCCC; padding: 4px 10px; font-size: 11px; border-bottom: 1px solid #222222; }"
            "QTabBar::tab:selected { background: #4772B3; color: #FFFFFF; font-weight: 700; }"
        )
        self.view_tabs.addTab(self.plots_splitter, "Optimisation & Pareto")
        self.view_tabs.addTab(self.polar_splitter, "Polaires VLM 2D/3D")
        root.addWidget(self.view_tabs, stretch=1)

        # Barre d'état compacte du candidat survolé / sélectionné
        self.lbl_active_candidate = QLabel("Aucun candidat Pareto actif.", self)
        self.lbl_active_candidate.setObjectName("AnalyticsActiveCandidateLabel")
        self.lbl_active_candidate.setStyleSheet(
            "background-color: #242424; color: #9E9E9E; border-top: 1px solid #222222;"
            " padding: 3px 8px; font-size: 11px;"
        )
        root.addWidget(self.lbl_active_candidate)
        translate_widget_tree(self)

    def set_solver_state(
        self,
        state: str,
        *,
        progress: int | None = None,
        message: str | None = None,
    ) -> None:
        """Update solver button availability, progress bar, and status indicator."""
        norm = str(state).strip().upper()
        running = norm == "RUNNING"
        self.btn_run_nsga2.setEnabled(not running)
        self.btn_stop_nsga2.setEnabled(running)
        if progress is not None:
            self.progress_bar.setValue(max(0, min(100, int(progress))))
        if message is not None:
            self.lbl_solver_status.setText(str(message))
        else:
            self.lbl_solver_status.setText(norm)

        color_map = {
            "RUNNING": "#E87D0D",
            "CONVERGED": "#6BBF4E",
            "ERROR": "#E05252",
            "STOPPED": "#9E9E9E",
        }
        col = color_map.get(norm, "#9E9E9E")
        self.lbl_solver_status.setStyleSheet(f"color: {col}; font-size: 11px; font-weight: 600;")

    # ------------------------------------------------------------------ #
    # Polaires VLM 2D/3D
    # ------------------------------------------------------------------ #
    def update_vlm_polar(self, payload: Mapping[str, Any] | None) -> None:
        """Populate CL(α), Cm(α), CD/L/D(α), and spanwise cl(y) plots from VLM polar output."""
        if not payload:
            return
        polar = payload.get("polar") if isinstance(payload.get("polar"), Mapping) else payload
        if not isinstance(polar, Mapping):
            return
        alphas = np.asarray([] if polar.get("alphas_deg") is None else polar.get("alphas_deg"), dtype=float)
        cl = np.asarray([] if polar.get("CL") is None else polar.get("CL"), dtype=float)
        cm = np.asarray([] if polar.get("Cm") is None else polar.get("Cm"), dtype=float)
        cd = np.asarray([] if polar.get("CD") is None else polar.get("CD"), dtype=float)
        ld = np.asarray([] if polar.get("LD") is None else polar.get("LD"), dtype=float)
        if alphas.size > 0 and cl.size == alphas.size:
            self.curve_polar_cl.setData(alphas, cl)
            if cm.size == alphas.size:
                self.curve_polar_cm.setData(alphas, cm)
            if ld.size == alphas.size:
                self.curve_polar_ld.setData(alphas, ld)
            if cd.size == alphas.size:
                self.curve_polar_cd.setData(alphas, cd * 100.0)

        spanwise = payload.get("spanwise") if isinstance(payload.get("spanwise"), Mapping) else polar.get("spanwise")
        if isinstance(spanwise, Mapping):
            y_arr = np.asarray([] if spanwise.get("y") is None else spanwise.get("y"), dtype=float)
            cl_arr = np.asarray([] if spanwise.get("cl") is None else spanwise.get("cl"), dtype=float)
            clmax_arr = np.asarray([] if spanwise.get("cl_max") is None else spanwise.get("cl_max"), dtype=float)
            if y_arr.size > 0 and cl_arr.size == y_arr.size:
                self.curve_spanwise_cl.setData(y_arr, cl_arr)
                if clmax_arr.size == y_arr.size:
                    self.curve_spanwise_clmax.setData(y_arr, clmax_arr)

        self._last_vlm_polar = dict(polar)

    # ------------------------------------------------------------------ #
    # Courbes de convergence
    # ------------------------------------------------------------------ #
    def clear_convergence(self) -> None:
        """Clear all convergence history points from the top plot."""
        self._gens.clear()
        self._mean_fitness.clear()
        self._best_ld.clear()
        self.curve_mean_fitness.setData([], [])
        self.curve_best_ld.setData([], [])

    def append_convergence_point(
        self,
        gen: int,
        mean_fitness: float,
        best_ld: float,
    ) -> None:
        """Append one generation point to the 60 FPS convergence chart."""
        self._gens.append(int(gen))
        self._mean_fitness.append(float(mean_fitness))
        self._best_ld.append(float(best_ld))
        gx = np.asarray(self._gens, dtype=float)
        self.curve_mean_fitness.setData(gx, np.asarray(self._mean_fitness, dtype=float))
        self.curve_best_ld.setData(gx, np.asarray(self._best_ld, dtype=float))

    def set_convergence_history(
        self,
        generations: Sequence[int],
        mean_fitness: Sequence[float],
        best_ld: Sequence[float],
    ) -> None:
        """Replace the full convergence curves efficiently in a single batch."""
        self._gens = [int(g) for g in generations]
        self._mean_fitness = [float(v) for v in mean_fitness]
        self._best_ld = [float(v) for v in best_ld]
        gx = np.asarray(self._gens, dtype=float)
        self.curve_mean_fitness.setData(gx, np.asarray(self._mean_fitness, dtype=float))
        self.curve_best_ld.setData(gx, np.asarray(self._best_ld, dtype=float))

    def update_convergence(self, history: Sequence[Any]) -> None:
        """Update convergence curves from a list of history dicts or (gen, mean_fitness, best_ld) tuples."""
        if history is None or len(history) == 0:
            self.clear_convergence()
            return

        gens: list[int] = []
        mean_fit: list[float] = []
        best_lds: list[float] = []

        for idx, item in enumerate(history):
            if isinstance(item, Mapping):
                gen_raw = _pick_metric(
                    item,
                    ("gen", "generation", "iter", "iteration", "step"),
                    float(idx + 1),
                )
                mean_val = _pick_metric(
                    item,
                    ("mean_fitness", "fitness_mean", "mean", "avg_fitness", "fitness"),
                    0.0,
                )
                ld_val = _pick_metric(
                    item,
                    ("best_ld", "best_finesse", "ld", "L/D", "finesse", "max_ld"),
                    0.0,
                )
                gens.append(round(gen_raw))
                mean_fit.append(mean_val)
                best_lds.append(ld_val)
            elif isinstance(item, Sequence) and not isinstance(item, (str, bytes)):
                if len(item) >= 3:
                    gens.append(round(_finite_float(item[0], float(idx + 1))))
                    mean_fit.append(_finite_float(item[1], 0.0))
                    best_lds.append(_finite_float(item[2], 0.0))
                elif len(item) == 2:
                    gens.append(idx + 1)
                    mean_fit.append(_finite_float(item[0], 0.0))
                    best_lds.append(_finite_float(item[1], 0.0))
                elif len(item) == 1:
                    val = _finite_float(item[0], 0.0)
                    gens.append(idx + 1)
                    mean_fit.append(val)
                    best_lds.append(val)
            else:
                val = _finite_float(item, 0.0)
                gens.append(idx + 1)
                mean_fit.append(val)
                best_lds.append(val)

        self.set_convergence_history(gens, mean_fit, best_lds)

    # ------------------------------------------------------------------ #
    # Front de Pareto & Rétrolien 2D -> 3D
    # ------------------------------------------------------------------ #
    @staticmethod
    def _extract_dna_vector(rec: Mapping[str, Any]) -> list[float]:
        """Extract or reconstruct the 11-variable smooth DNA vector from a Pareto record."""
        smooth_keys = keys_for("smooth")
        raw_x = rec.get("x", rec.get("vector"))
        if isinstance(raw_x, (list, tuple, np.ndarray)) and len(raw_x) == len(smooth_keys):
            return [float(v) for v in raw_x]

        key_aliases: dict[str, tuple[str, ...]] = {
            "span": ("span", "span_m", "b"),
            "c0": ("c0", "chord_root", "root_chord"),
            "sweep_inner": ("sweep_inner", "sweep"),
            "sweep_outer": ("sweep_outer", "sweep"),
            "tw_tip": ("tw_tip", "twist_tip", "twist"),
        }
        base = [float(v) for v in default_vector("smooth")]
        for idx, k in enumerate(smooth_keys):
            aliases = key_aliases.get(k, (k,))
            for alias in aliases:
                if alias in rec and rec[alias] is not None:
                    base[idx] = _finite_float(rec[alias], base[idx])
                    break
        return base

    def set_pareto_candidates(self, candidates: Sequence[Mapping[str, Any]]) -> None:
        """Populate the interactive 2D Pareto scatter plot with candidate DNA vectors."""
        self._candidates = [dict(c) for c in candidates]
        self._candidate_vectors = [self._extract_dna_vector(c) for c in self._candidates]
        self._last_hovered_idx = None
        self.active_candidate_index = None
        self._refresh_pareto_scatter()

    def update_pareto_front(self, candidates: Sequence[Mapping[str, Any]]) -> None:
        """Update the 2D Pareto front scatter plot from a list of candidate dicts."""
        self.set_pareto_candidates(candidates)

    def _candidate_xy(self, rec: Mapping[str, Any], axes_mode: str) -> tuple[float, float]:
        cl = _pick_metric(rec, ("CL_cruise", "CL", "cl_vlm", "cl_cfd", "cl"), 0.45)
        cd = _pick_metric(rec, ("CD", "cd_vlm", "cd_cfd", "cd"), 0.02)
        mass = _pick_metric(rec, ("mass_kg", "m_tot", "mass"), 2.0)
        ld_default = cl / max(cd, 1e-6)
        ld = _pick_metric(rec, ("finesse", "L/D", "ld", "best_ld"), ld_default)
        if axes_mode == "Masse vs L/D":
            return (mass, ld)
        return (cd, cl)

    def _refresh_pareto_scatter(self) -> None:
        axes_mode = self.combo_axes.currentText() or "CD vs CL"
        if axes_mode == "Masse vs L/D":
            self.pareto_plot.setLabel("bottom", tr("Masse Totale (kg)"))
            self.pareto_plot.setLabel("left", tr("Finesse (L/D)"))
        else:
            self.pareto_plot.setLabel("bottom", tr("Traînée CD"))
            self.pareto_plot.setLabel("left", tr("Portance CL"))

        if not self._candidates:
            self.pareto_scatter.setData([])
            return

        spots: list[dict[str, Any]] = []
        xs: list[float] = []
        ys: list[float] = []
        for idx, rec in enumerate(self._candidates):
            px, py = self._candidate_xy(rec, axes_mode)
            xs.append(px)
            ys.append(py)
            is_active = idx == self.active_candidate_index
            brush = pg.mkBrush("#E87D0D" if is_active else "#4772B3")
            spots.append({"pos": (px, py), "data": idx, "brush": brush})

        self.pareto_scatter.setData(spots)
        if len(xs) >= 1:
            x_min, x_max = min(xs), max(xs)
            y_min, y_max = min(ys), max(ys)
            dx = max(1e-4, (x_max - x_min) * 0.15)
            dy = max(1e-3, (y_max - y_min) * 0.15)
            self.pareto_plot.getPlotItem().setRange(
                xRange=(x_min - dx, x_max + dx),
                yRange=(y_min - dy, y_max + dy),
                padding=0.0,
            )

    def point_widget_position(self, index: int) -> QPoint:
        """Map Pareto point view coordinates into pareto_plot viewport widget pixels."""
        if not (0 <= index < len(self._candidates)):
            raise IndexError(f"Indice candidat Pareto hors plage : {index}")
        axes_mode = self.combo_axes.currentText() or "CD vs CL"
        px, py = self._candidate_xy(self._candidates[index], axes_mode)
        scene_pt = self.pareto_plot.getPlotItem().vb.mapViewToScene(QPointF(px, py))
        return cast(QPoint, self.pareto_plot.mapFromScene(scene_pt))

    def activate_candidate(self, index: int, *, hover: bool = False) -> dict[str, Any] | None:
        """Activate a candidate by index and emit 2D -> 3D synchronization signals."""
        if not (0 <= index < len(self._candidates)):
            return None
        self.active_candidate_index = index
        rec = dict(self._candidates[index])
        vec = list(self._candidate_vectors[index])
        payload: dict[str, Any] = dict(rec)
        payload["x"] = vec
        if vec:
            payload.setdefault("span", float(vec[0]))

        cid = str(payload.get("id") or payload.get("design_id") or f"#{index + 1:03d}")
        span_val = float(vec[0]) if vec else _pick_metric(payload, ("span", "span_m", "b"), 0.0)
        cl = _pick_metric(payload, ("CL_cruise", "CL", "cl_vlm", "cl_cfd", "cl"), 0.0)
        cd = _pick_metric(payload, ("CD", "cd_vlm", "cd_cfd", "cd"), 0.0)
        ld_default = cl / max(cd, 1e-6) if cd > 0.0 else 0.0
        ld = _pick_metric(payload, ("finesse", "L/D", "ld", "best_ld"), ld_default)

        self.lbl_active_candidate.setText(
            f"Candidat {cid} | Envergure: {span_val:.2f} m | CL: {cl:.3f} | CD: {cd:.4f} | L/D: {ld:.2f}"
        )
        self.lbl_active_candidate.setStyleSheet(
            "background-color: #242424; color: #E6E6E6; border-top: 1px solid #222222;"
            " padding: 3px 8px; font-size: 11px;"
        )

        if hover:
            self.candidateHovered.emit(payload)
        else:
            self.candidateSelected.emit(payload)
        self.paretoCandidateTriggered.emit(vec)
        self.candidateRecordActivated.emit(payload)
        return payload

    def _on_scatter_hovered(self, _scatter: Any, points: Any, *_args: Any) -> None:
        """Handle PyQtGraph scatter hover events safely for both Python lists and NumPy arrays."""
        if points is None or len(points) == 0:
            self._last_hovered_idx = None
            return
        idx = points[0].data()
        if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
            idx_int = int(idx)
            if idx_int != self._last_hovered_idx:
                self._last_hovered_idx = idx_int
                self.activate_candidate(idx_int, hover=True)

    def _on_scatter_clicked(self, _scatter: Any, points: Any, *_args: Any) -> None:
        """Handle PyQtGraph scatter click events safely for both Python lists and NumPy arrays."""
        if points is None or len(points) == 0:
            return
        idx = points[0].data()
        if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
            idx_int = int(idx)
            self._last_hovered_idx = idx_int
            self.activate_candidate(idx_int, hover=False)

    def _on_scene_mouse_moved(self, scene_pos: QPointF) -> None:
        """Fallback scene hover detector mapping cursor position onto Pareto scatter points."""
        if not self._candidates:
            return
        vb = self.pareto_plot.getPlotItem().vb
        if not vb.sceneBoundingRect().contains(scene_pos):
            return
        view_pos = vb.mapSceneToView(scene_pos)
        hits = self.pareto_scatter.pointsAt(view_pos)
        if hits is not None and len(hits) > 0:
            idx = hits[0].data()
            if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
                idx_int = int(idx)
                if idx_int != self._last_hovered_idx:
                    self._last_hovered_idx = idx_int
                    self.activate_candidate(idx_int, hover=True)
