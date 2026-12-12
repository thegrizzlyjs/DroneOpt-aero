"""Fenêtre principale native PySide6 de l'atelier DroneOpt."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from typing import Any

from PySide6.QtCore import Qt, QThreadPool, QTimer
from PySide6.QtGui import QCloseEvent
from PySide6.QtWidgets import (
    QApplication,
    QComboBox,
    QDockWidget,
    QFrame,
    QHBoxLayout,
    QLabel,
    QMainWindow,
    QPlainTextEdit,
    QPushButton,
    QTabWidget,
    QVBoxLayout,
    QWidget,
)

import droneopt
from droneopt.cfd_runner import SolverAvailability, detect_cfd_solvers
from droneopt.config import (
    FinConfig,
    JetConfig,
    JobConfig,
    PropellerConfig,
    TailConfig,
    WingletConfig,
    decode,
    planform,
)
from droneopt.service import allocate_cfd_cpu_cores, evaluate_start_design

from .tabs import ExportTab, OptimizerTab, ParetoCfdTab, PostProc3DTab, ProjectTab
from .theme import apply_theme, badge_stylesheet
from .viewport_3d import AerodynamicControlPanel, AerodynamicViewport3D, Viewport3DWidget
from .workers import WorkerRunnable, WorkerSignals
from .workspaces import SystemTelemetrySampler

__all__ = [
    "DRONE_PRESETS",
    "AerodynamicControlPanel",
    "AerodynamicViewport3D",
    "DroneOptMainWindow",
    "KpiBadgeWidget",
    "Viewport3DWidget",
    "WorkerRunnable",
    "WorkerSignals",
]


def _preset_standard() -> JobConfig:
    """Build the balanced 1.6 m standard flying-wing preset (SM in [3%, 8%])."""
    job = JobConfig(name="standard_mh60")
    lo, hi, _, frozen = job.bounds_for("reflex")
    job.bounds["reflex"] = [lo, hi, 1.3, frozen]
    return job


def _preset_compact_recon() -> JobConfig:
    """Build the compact 1.2 m reconnaissance wing preset with a central vertical fin."""
    job = JobConfig(
        name="compact_recon",
        fins=FinConfig(enabled=True, layout="central"),
    )
    lo_s, hi_s, _, fr_s = job.bounds_for("span")
    lo_c, hi_c, _, fr_c = job.bounds_for("c0")
    job.bounds["span"] = [lo_s, hi_s, 1.2, fr_s]
    job.bounds["c0"] = [lo_c, hi_c, 0.30, fr_c]
    return job


def _preset_long_endurance() -> JobConfig:
    """Build the 2.0 m long-endurance flying-wing preset with wingtip winglets."""
    job = JobConfig(
        name="long_endurance",
        winglets=WingletConfig(enabled=True),
    )
    lo_s, hi_s, _, fr_s = job.bounds_for("span")
    lo_r, hi_r, _, fr_r = job.bounds_for("reflex")
    job.bounds["span"] = [lo_s, hi_s, 2.0, fr_s]
    job.bounds["reflex"] = [lo_r, hi_r, 1.8, fr_r]
    return job


def _preset_pusher_twin_fins() -> JobConfig:
    """Build the 1.5 m rear pusher-propeller + twin vertical fins preset."""
    job = JobConfig(
        name="pusher_twin_fins",
        propeller=PropellerConfig(enabled=True, num_blades=3),
        fins=FinConfig(enabled=True, layout="twin", span_fraction=0.65),
    )
    lo_s, hi_s, _, fr_s = job.bounds_for("span")
    lo_r, hi_r, _, fr_r = job.bounds_for("reflex")
    job.bounds["span"] = [lo_s, hi_s, 1.5, fr_s]
    job.bounds["reflex"] = [lo_r, hi_r, 1.3, fr_r]
    return job


def _preset_jet_tail_twin_fins() -> JobConfig:
    """Build the 1.6 m micro-turbine jet + rear tail boom + twin vertical fins preset."""
    job = JobConfig(
        name="jet_tail_twin_fins",
        tail=TailConfig(enabled=True, style="boom_pod", length_m=0.35, mount_fins_on_tail=True),
        jet=JetConfig(enabled=True, subtype="micro_turbine", thrust_static_n=18.0),
        fins=FinConfig(enabled=True, layout="twin", span_fraction=0.35, cant_deg=15.0),
    )
    job.set_propulsion_mode("jet")
    lo_s, hi_s, _, fr_s = job.bounds_for("span")
    lo_r, hi_r, _, fr_r = job.bounds_for("reflex")
    job.bounds["span"] = [lo_s, hi_s, 1.6, fr_s]
    job.bounds["reflex"] = [lo_r, hi_r, 1.4, fr_r]
    return job


DRONE_PRESETS: dict[str, Callable[[], JobConfig]] = {
    "Aile Standard Équilibrée (1.6 m)": _preset_standard,
    "Reconnaissance Compacte (1.2 m)": _preset_compact_recon,
    "Longue Endurance (2.0 m)": _preset_long_endurance,
    "Propulsion Arrière & Double Dérive (1.5 m)": _preset_pusher_twin_fins,
    "Micro-Réacteur & Queue Double Dérive (1.6 m)": _preset_jet_tail_twin_fins,
}


def classify_static_margin_status(sm_pct: float | None) -> str:
    """Classify static margin percentage into 'ok' ([3%, 8%]), 'warn', or 'error'."""
    if sm_pct is None or math.isnan(sm_pct):
        return "error"
    if 3.0 <= sm_pct <= 8.0:
        return "ok"
    if 0.0 <= sm_pct < 3.0 or 8.0 < sm_pct <= 12.0:
        return "warn"
    return "error"


class KpiBadgeWidget(QFrame):
    """Compact header badge displaying a live KPI title, value, and semantic color."""

    def __init__(
        self,
        title: str,
        initial_value: str = "—",
        *,
        status: str = "idle",
        dark_mode: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize the KPI badge frame with title, value label, and initial state."""
        super().__init__(parent)
        self.setObjectName("KpiBadge")
        self._status = status
        self._dark_mode = bool(dark_mode)

        layout = QVBoxLayout(self)
        layout.setContentsMargins(8, 3, 8, 3)
        layout.setSpacing(1)

        self.title_label = QLabel(title, self)
        self.title_label.setObjectName("KpiTitle")
        self.value_label = QLabel(initial_value, self)
        self.value_label.setObjectName("KpiValue")

        layout.addWidget(self.title_label)
        layout.addWidget(self.value_label)

        self._refresh_style()

    @property
    def status(self) -> str:
        """Return the current semantic status ('ok', 'warn', 'error', 'info', 'idle')."""
        return self._status

    @property
    def value_text(self) -> str:
        """Return the displayed KPI text value."""
        return self.value_label.text()

    def set_value(self, value: str, status: str | None = None) -> None:
        """Update displayed value and optionally transition semantic status color."""
        self.value_label.setText(str(value))
        if status is not None:
            self._status = str(status)
        self._refresh_style()

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Refresh badge colors after a global dark/light theme change."""
        self._dark_mode = bool(dark_mode)
        self._refresh_style()

    def _refresh_style(self) -> None:
        """Apply semantic status property and QSS rules to the badge."""
        self.setProperty("kpiStatus", self._status)
        self.setStyleSheet(badge_stylesheet(self._status, dark_mode=self._dark_mode))


class DroneOptMainWindow(QMainWindow):
    """Main native PySide6 CAD/CFD studio window for DroneOpt."""

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        dark_mode: bool = True,
        solver_availability: SolverAvailability | Mapping[str, Any] | None = None,
    ) -> None:
        """Build the unified header, 5 native tabs, detachable docks, and QThreadPool."""
        super().__init__(parent)
        self.setObjectName("DroneOptMainWindow")
        self.setWindowTitle("droneopt — Autonomous Wing Studio")
        self.resize(1480, 920)
        self.setMinimumSize(1080, 680)

        self._dark_mode = bool(dark_mode)
        self._solver_state = "IDLE"
        self._cfd_binaries_available: bool = True
        self.solver_availability: SolverAvailability | Mapping[str, Any] | None = None
        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: set[WorkerRunnable] = set()

        preset_names = list(DRONE_PRESETS.keys())
        self.job: JobConfig = DRONE_PRESETS[preset_names[0]]()
        self.current_metrics: dict[str, Any] = {}

        # Ensure QApplication (including offscreen pytest-qt sessions) receives active theme QSS.
        app = QApplication.instance()
        apply_theme(app if app is not None else self, dark_mode=self._dark_mode)

        self._build_ui(preset_names)
        self._telemetry_sampler = SystemTelemetrySampler()
        self.last_telemetry_snapshot: dict[str, Any] = {}
        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1200)
        self._telemetry_timer.timeout.connect(self.refresh_telemetry)
        self.refresh_telemetry()
        self._telemetry_timer.start()
        self.apply_solver_availability(solver_availability)
        self._apply_preset(preset_names[0])

    @property
    def cfd_binaries_available(self) -> bool:
        """Return True when at least one external Navier-Stokes CFD solver is available."""
        return self._cfd_binaries_available

    def apply_solver_availability(
        self,
        availability: SolverAvailability | Mapping[str, Any] | None = None,
        *,
        python_gmsh_available: bool | None = None,
    ) -> SolverAvailability | Mapping[str, Any]:
        """Propagate external binary detection across tabs for graceful degradation."""
        avail = detect_cfd_solvers() if availability is None else availability
        self.solver_availability = avail

        if isinstance(avail, Mapping):
            cfd_ok = bool(avail.get("su2_cfd")) or bool(avail.get("has_native_solver"))
        else:
            cfd_ok = bool(getattr(avail, "su2_cfd", None)) or bool(getattr(avail, "has_native_solver", False))

        self._cfd_binaries_available = cfd_ok
        self.pareto_cfd_tab.apply_solver_availability(avail)
        self.export_tab.apply_solver_availability(avail, python_gmsh_available=python_gmsh_available)
        self.update_kpi_badges(solver_status=self._solver_state)
        if not cfd_ok:
            self.append_log(
                "[INFO] Binaires CFD (SU2_CFD) non détectés : mode VLM, dimensionnement "
                "structural, NSGA-II et affichage 3D 100 % opérationnels."
            )
        return avail

    @property
    def dark_mode(self) -> bool:
        """Return True when dark industrial theme is currently active."""
        return self._dark_mode

    def _build_ui(self, preset_names: list[str]) -> None:
        """Construct the header, 5-tab workspace, and detachable docks."""
        central = QWidget(self)
        central_layout = QVBoxLayout(central)
        central_layout.setContentsMargins(0, 0, 0, 0)
        central_layout.setSpacing(0)

        # -- Header Unifié ------------------------------------------------ #
        self.header_bar = QFrame(central)
        self.header_bar.setObjectName("HeaderBar")
        header_layout = QHBoxLayout(self.header_bar)
        header_layout.setContentsMargins(14, 8, 14, 8)
        header_layout.setSpacing(10)

        brand_box = QVBoxLayout()
        brand_box.setSpacing(0)
        self.title_label = QLabel("droneopt", self.header_bar)
        self.title_label.setObjectName("AppTitle")
        self.subtitle_label = QLabel("Autonomous Wing Studio", self.header_bar)
        self.subtitle_label.setObjectName("AppSubtitle")
        brand_box.addWidget(self.title_label)
        brand_box.addWidget(self.subtitle_label)
        header_layout.addLayout(brand_box)

        self.version_badge = QLabel(f"v{droneopt.__version__}", self.header_bar)
        self.version_badge.setObjectName("VersionBadge")
        header_layout.addWidget(self.version_badge)

        header_layout.addSpacing(8)
        preset_lbl = QLabel("Configuration :", self.header_bar)
        preset_lbl.setProperty("muted", True)
        header_layout.addWidget(preset_lbl)

        self.preset_combo = QComboBox(self.header_bar)
        self.preset_combo.setObjectName("PresetSelector")
        self.preset_combo.addItems(preset_names)
        self.preset_combo.currentTextChanged.connect(self._apply_preset)
        header_layout.addWidget(self.preset_combo)

        header_layout.addStretch(1)

        # 4 Badges KPI temps réel
        self.badge_sm = KpiBadgeWidget(
            "Marge Statique", "—", status="idle", dark_mode=self._dark_mode, parent=self.header_bar
        )
        self.badge_sm.setObjectName("KpiBadge")
        self.badge_mass = KpiBadgeWidget(
            "Masse Totale", "—", status="info", dark_mode=self._dark_mode, parent=self.header_bar
        )
        self.badge_mass.setObjectName("KpiBadge")
        self.badge_solver = KpiBadgeWidget(
            "Solveur", "IDLE", status="idle", dark_mode=self._dark_mode, parent=self.header_bar
        )
        self.badge_solver.setObjectName("KpiBadge")
        self.badge_mpi = KpiBadgeWidget(
            "Cœurs MPI",
            f"{allocate_cfd_cpu_cores(0)}",
            status="info",
            dark_mode=self._dark_mode,
            parent=self.header_bar,
        )
        self.badge_mpi.setObjectName("KpiBadge")

        self.kpi_badges = (
            self.badge_sm,
            self.badge_mass,
            self.badge_solver,
            self.badge_mpi,
        )
        for badge in self.kpi_badges:
            header_layout.addWidget(badge)

        self.lbl_system_telemetry = QLabel("CPU: —  RAM: —", self.header_bar)
        self.lbl_system_telemetry.setObjectName("MainHeaderSystemTelemetry")
        self.lbl_system_telemetry.setProperty("muted", True)
        self.lbl_system_telemetry.setStyleSheet("font-size: 11px; padding: 0px 4px;")
        header_layout.addWidget(self.lbl_system_telemetry)

        self.theme_toggle_btn = QPushButton(self._theme_button_text(), self.header_bar)
        self.theme_toggle_btn.setObjectName("ThemeToggleButton")
        self.theme_toggle_btn.clicked.connect(self.toggle_theme)
        header_layout.addWidget(self.theme_toggle_btn)

        central_layout.addWidget(self.header_bar)

        # -- Système d'Onglets Principaux (5 vues) ----------------------- #
        tab_container = QWidget(central)
        tab_layout = QVBoxLayout(tab_container)
        tab_layout.setContentsMargins(10, 10, 10, 10)
        tab_layout.setSpacing(0)

        self.tab_widget = QTabWidget(tab_container)
        self.tab_widget.setObjectName("MainTabWidget")
        self.tabs = self.tab_widget

        self.project_tab = ProjectTab(self.tab_widget)
        self.optimizer_tab = OptimizerTab(self.tab_widget)
        self.pareto_cfd_tab = ParetoCfdTab(self.tab_widget)
        self.postproc_3d_tab = PostProc3DTab(self.tab_widget, create_embedded_viewport=False)
        self.export_tab = ExportTab(self.tab_widget)

        self.tab_widget.addTab(self.project_tab, "1. Projet & Centrage")
        self.tab_widget.addTab(self.optimizer_tab, "2. Optimisation NSGA-II")
        self.tab_widget.addTab(self.pareto_cfd_tab, "3. Pareto & Audit CFD")
        self.tab_widget.addTab(self.postproc_3d_tab, "4. Soufflerie 3D")
        self.tab_widget.addTab(self.export_tab, "5. Export CAO")

        self.project_tab.sig_geometry_changed.connect(self._on_project_geometry_changed)
        self.optimizer_tab.bind_thread_pool(self.thread_pool, auto_launch=True)
        self.pareto_cfd_tab.bind_thread_pool(self.thread_pool)
        self.postproc_3d_tab.detach_requested.connect(self.toggle_wind_tunnel_floating)

        tab_layout.addWidget(self.tab_widget)
        central_layout.addWidget(tab_container, stretch=1)
        self.setCentralWidget(central)

        # -- Docks Détachables (Soufflerie 3D & Moniteur de Logs) -------- #
        dock_features = (
            QDockWidget.DockWidgetFeature.DockWidgetMovable
            | QDockWidget.DockWidgetFeature.DockWidgetFloatable
            | QDockWidget.DockWidgetFeature.DockWidgetClosable
        )

        self.wind_tunnel_dock = QDockWidget("Soufflerie 3D", self)
        self.wind_tunnel_dock.setObjectName("WindTunnelDock")
        self.dock_3d = self.wind_tunnel_dock
        self.wind_tunnel_dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.wind_tunnel_dock.setFeatures(dock_features)
        self.wind_tunnel_dock.setMinimumWidth(380)

        self.viewport_3d = AerodynamicViewport3D(self.wind_tunnel_dock, dark_mode=self._dark_mode)
        self.wind_tunnel_dock.setWidget(self.viewport_3d)
        self.addDockWidget(Qt.DockWidgetArea.RightDockWidgetArea, self.wind_tunnel_dock)
        self.postproc_3d_tab.bind_viewport(self.viewport_3d)
        self.export_tab.bind_viewport(self.viewport_3d)

        self.log_dock = QDockWidget("Moniteur de Logs Temps Réel", self)
        self.log_dock.setObjectName("LogMonitorDock")
        self.log_dock.setAllowedAreas(Qt.DockWidgetArea.AllDockWidgetAreas)
        self.log_dock.setFeatures(dock_features)

        self.log_console = QPlainTextEdit(self.log_dock)
        self.log_console.setObjectName("LogConsole")
        self.log_console.setReadOnly(True)
        self.log_console.setMaximumBlockCount(1000)
        self.log_dock.setWidget(self.log_console)
        self.addDockWidget(Qt.DockWidgetArea.BottomDockWidgetArea, self.log_dock)

    def _theme_button_text(self) -> str:
        """Return label reflecting the theme to switch to next."""
        return "Thème Clair" if self._dark_mode else "Thème Sombre"

    def toggle_theme(self) -> bool:
        """Toggle between Dark Industrial and High-Visibility Light QSS themes."""
        self._dark_mode = not self._dark_mode
        app = QApplication.instance()
        apply_theme(app if app is not None else self, dark_mode=self._dark_mode)
        self.theme_toggle_btn.setText(self._theme_button_text())
        for badge in self.kpi_badges:
            badge.set_dark_mode(self._dark_mode)
        self.optimizer_tab.set_dark_mode(self._dark_mode)
        self.pareto_cfd_tab.set_dark_mode(self._dark_mode)
        self.project_tab.preview_viewport.set_dark_mode(self._dark_mode)
        self.viewport_3d.set_dark_mode(self._dark_mode)
        return self._dark_mode

    def _apply_preset(self, preset_name: str) -> None:
        """Load the selected preset JobConfig and refresh KPI badges and all 5 tabs."""
        factory = DRONE_PRESETS.get(preset_name)
        if factory is None:
            return
        self.job = factory()
        try:
            self.current_metrics = evaluate_start_design(self.job)
        except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError) as exc:
            self.current_metrics = {"valid": False, "error": str(exc)}
            self.append_log(f"[Erreur évaluation] {exc}")

        self.update_kpi_badges(metrics=self.current_metrics, solver_status=self._solver_state)
        self._sync_propeller_camera_focus()
        for tab in (
            self.project_tab,
            self.optimizer_tab,
            self.pareto_cfd_tab,
            self.postproc_3d_tab,
            self.export_tab,
        ):
            tab.set_job_config(self.job, self.current_metrics)
        self.export_tab.set_context_data(mass_summary=self.project_tab.mass_summary)

    def _on_project_geometry_changed(self, updated_job: JobConfig) -> None:
        """Propagate live ProjectTab edits across header KPI badges and auxiliary tabs."""
        self.job = updated_job
        summary = self.project_tab.mass_summary
        live_metrics = {
            "valid": True,
            "mass_kg": summary.get("total_mass_kg", self.job.mission.fixed_mass_kg),
            "static_margin_pct": summary.get("static_margin_pct", 0.0),
        }
        self.update_kpi_badges(metrics=live_metrics, solver_status=self._solver_state)
        self._sync_propeller_camera_focus()
        for tab in (
            self.optimizer_tab,
            self.pareto_cfd_tab,
            self.postproc_3d_tab,
            self.export_tab,
        ):
            tab.set_job_config(self.job, live_metrics)
        self.export_tab.set_context_data(mass_summary=summary)

    def _sync_propeller_camera_focus(self) -> None:
        """Align rear propulsion camera target with trailing edge, tail boom, and propeller/jet plane."""
        try:
            pf = planform(decode(self.job.start(), self.job.param_mode))
            x_te_root = float(pf.x_le[0]) + float(pf.c[0])
        except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError):
            _, _, c0, _ = self.job.bounds_for("c0")
            x_te_root = float(c0)
        tail = getattr(self.job, "tail", None)
        tail_ext = float(tail.length_m) if (tail is not None and tail.enabled) else 0.0
        tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0
        mode = getattr(self.job, "active_propulsion_mode", "none")
        if mode == "jet":
            jet = getattr(self.job, "jet", None)
            x_off = float(jet.x_offset_m) if jet is not None else 0.0
            z_off = float(jet.z_offset_m) if jet is not None else 0.0
            self.viewport_3d.propeller_focus_xyz = (x_te_root + tail_ext + x_off, 0.0, tail_z + z_off)
            return
        prop = getattr(self.job, "propeller", None)
        x_clear = float(prop.x_clearance_m) if prop is not None else 0.03
        z_off = float(prop.z_offset_m) if prop is not None else 0.0
        self.viewport_3d.propeller_focus_xyz = (x_te_root + tail_ext + x_clear, 0.0, tail_z + z_off)

    def update_kpi_badges(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        solver_status: str | None = None,
        mpi_cores: int | None = None,
    ) -> None:
        """Refresh the 4 real-time KPI header badges from aircraft metrics and runtime state."""
        if metrics is not None:
            valid = bool(metrics.get("valid", True))
            sm_raw = metrics.get("static_margin_pct")
            sm_val = float(sm_raw) if (valid and sm_raw is not None) else None
            sm_status = classify_static_margin_status(sm_val)
            sm_text = f"{sm_val:.2f} %" if sm_val is not None else "N/A"
            self.badge_sm.set_value(sm_text, status=sm_status)

            mass_raw = metrics.get("mass_kg")
            if valid and mass_raw is not None:
                self.badge_mass.set_value(f"{float(mass_raw):.2f} kg", status="info")
            else:
                self.badge_mass.set_value(f"{self.job.mission.fixed_mass_kg:.2f} kg", status="warn")

        if solver_status is not None:
            normalized = str(solver_status).strip().upper()
            self._solver_state = normalized
            status_map = {
                "IDLE": "idle",
                "RUNNING": "warn",
                "CONVERGED": "ok",
                "ERROR": "error",
            }
            self.badge_solver.set_value(normalized, status=status_map.get(normalized, "info"))

        cores = int(mpi_cores) if mpi_cores is not None else int(allocate_cfd_cpu_cores(0))
        if not self._cfd_binaries_available and mpi_cores is None:
            self.badge_mpi.set_value("0 cœurs (VLM)", status="warn")
        else:
            self.badge_mpi.set_value(f"{cores} cœurs", status="info")

    def toggle_wind_tunnel_floating(self) -> bool:
        """Toggle floating/docked state of the 3D Wind Tunnel QDockWidget."""
        floating = not self.wind_tunnel_dock.isFloating()
        self.wind_tunnel_dock.setFloating(floating)
        return self.wind_tunnel_dock.isFloating()

    def detach_wind_tunnel_fullscreen(self) -> None:
        """Detach the 3D Wind Tunnel dock and maximize it on an auxiliary display."""
        self.wind_tunnel_dock.setFloating(True)
        self.wind_tunnel_dock.showMaximized()

    def append_log(self, line: str) -> None:
        """Append one log line cleanly to the real-time log monitor."""
        self.log_console.appendPlainText(str(line))

    def submit_worker(
        self,
        fn: Callable[..., Any],
        *args: Any,
        **kwargs: Any,
    ) -> WorkerRunnable:
        """Dispatch a callable onto QThreadPool and wire signals to the header and log monitor."""
        worker = WorkerRunnable(fn, *args, **kwargs)
        self._active_workers.add(worker)
        self.update_kpi_badges(solver_status="RUNNING")

        worker.signals.sig_log.connect(self.append_log)
        worker.signals.sig_result.connect(lambda _res: self.update_kpi_badges(solver_status="CONVERGED"))
        worker.signals.sig_error.connect(self._on_worker_error)
        worker.signals.sig_finished.connect(lambda w=worker: self._active_workers.discard(w))

        self.thread_pool.start(worker)
        return worker

    def _on_worker_error(self, message: str, stacktrace: str) -> None:
        """Record worker failures in the log dock and switch the solver badge to ERROR."""
        self.update_kpi_badges(solver_status="ERROR")
        self.append_log(f"[ERREUR WORKER] {message}")
        if stacktrace:
            self.append_log(stacktrace.rstrip())

    def refresh_telemetry(self) -> str:
        """Refresh real-time system and process-tree CPU/RAM readout in the header bar."""
        snapshot = self._telemetry_sampler.sample()
        self.last_telemetry_snapshot = snapshot
        text = str(snapshot["text"])
        self.lbl_system_telemetry.setText(text)
        self.lbl_system_telemetry.setToolTip(str(snapshot["tooltip"]))
        return text

    def closeEvent(self, event: QCloseEvent) -> None:
        """Cleanly stop telemetry timers, close 3D viewports, and await short worker teardown before exit."""
        if hasattr(self, "_telemetry_timer") and self._telemetry_timer.isActive():
            self._telemetry_timer.stop()
        self.project_tab.close_resources()
        self.postproc_3d_tab.close_resources()
        self.viewport_3d.close_plotter()
        for worker in tuple(self._active_workers):
            worker.cancel()
        super().closeEvent(event)
