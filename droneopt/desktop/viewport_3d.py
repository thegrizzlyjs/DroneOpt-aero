"""Moteur de post-traitement 3D haute mobilité basé sur PyVistaQt et VTK."""

from __future__ import annotations

import inspect
import json
import math
import os
from collections.abc import Callable, Mapping
from pathlib import Path
from typing import TYPE_CHECKING, Any, TypeVar, cast

import numpy as np
from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QGuiApplication, QMouseEvent, QResizeEvent
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFormLayout,
    QFrame,
    QGridLayout,
    QGroupBox,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QSlider,
    QSpinBox,
    QVBoxLayout,
    QWidget,
)

from droneopt.geometry_3d import (
    _resolve_propeller_config,
    _resolve_tail_config,
    build_propeller_3d_assembly,
)
from droneopt.service import select_cfd_result_file, select_render_backend

from .i18n import tr
from .theme import get_palette

_TVData = TypeVar("_TVData", bound="pv.DataSet")

if TYPE_CHECKING:
    import pyvista as pv

    from droneopt.config import PropellerConfig, TailConfig

    from .offscreen import _HeadlessQtPlotter

ALLOWED_SCALAR_FIELDS: tuple[str, ...] = (
    "Pressure_Coefficient",
    "Cp",
    "Mach",
    "Velocity_Magnitude",
    "|V|",
    "Pressure",
    "TKE",
    "Y_Plus",
    "y+",
    "Q_Criterion",
)
ALLOWED_COLORMAPS: tuple[str, ...] = ("coolwarm", "jet", "turbo", "viridis")
ALLOWED_CAMERA_PRESETS: tuple[str, ...] = (
    "isometric",
    "profile",
    "top",
    "front",
    "rear_propeller",
)

_SCALAR_ALIASES: dict[str, tuple[str, ...]] = {
    "Pressure_Coefficient": ("Pressure_Coefficient", "Cp", "cp", "C_p"),
    "Cp": ("Cp", "Pressure_Coefficient", "cp", "C_p"),
    "Mach": ("Mach", "mach", "Ma", "M"),
    "Velocity_Magnitude": ("Velocity_Magnitude", "|V|", "U_mag"),
    "|V|": ("|V|", "Velocity_Magnitude", "U_mag"),
    "Pressure": ("Pressure", "p", "pressure", "Static_Pressure", "p_static"),
    "p": ("p", "Pressure", "pressure", "Static_Pressure", "p_static"),
    "TKE": ("TKE", "Turb_Kin_Energy", "Turbulent_Kinetic_Energy", "k", "Nu_tilde"),
    "Y_Plus": ("Y_Plus", "y+", "yPlus", "y_plus"),
    "y+": ("y+", "Y_Plus", "yPlus", "y_plus"),
    "y⁺": ("y+", "Y_Plus", "yPlus", "y_plus"),
    "Pression": ("Pressure", "p"),
    "Q_Criterion": ("Q_Criterion", "qcriterion", "Q"),
}

_SCALAR_DISPLAY_LABELS: dict[str, str] = {
    "Pressure_Coefficient": "Cp [-]",
    "Cp": "Cp [-]",
    "Mach": "Mach [-]",
    "Velocity_Magnitude": "|V| [m/s]",
    "|V|": "|V| [m/s]",
    "Pressure": "Pression [Pa]",
    "p": "Pression [Pa]",
    "TKE": "TKE [m²/s²]",
    "Y_Plus": "y+ [-]",
    "y+": "y+ [-]",
    "Q_Criterion": "Critère Q [s⁻²]",
}


def is_headless_qt() -> bool:
    """Return True when Qt runs with an offscreen or minimal platform plugin."""
    env_platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if env_platform in {"offscreen", "minimal", "minimalegl"}:
        return True
    app = QGuiApplication.instance()
    return bool(
        isinstance(app, QGuiApplication)
        and app.platformName().strip().lower() in {"offscreen", "minimal", "minimalegl"}
    )


def compute_scalar_clim(
    values: np.ndarray,
    *,
    auto_percentile: bool = True,
    manual_clim: tuple[float, float] | None = None,
) -> tuple[float, float]:
    """Compute display scalar bounds using robust 2%-98% percentiles or manual limits."""
    if not auto_percentile and manual_clim is not None:
        lo, hi = float(manual_clim[0]), float(manual_clim[1])
        if np.isfinite(lo) and np.isfinite(hi):
            if hi <= lo:
                return (lo - 1e-6, lo + 1e-6)
            return (lo, hi)

    arr = np.asarray(values, dtype=float).ravel()
    finite = arr[np.isfinite(arr)]
    if finite.size == 0:
        return (-1.0, 1.0)
    lo, hi = (float(v) for v in np.percentile(finite, [2.0, 98.0]))
    if not np.isfinite(lo) or not np.isfinite(hi):
        return (-1.0, 1.0)
    if hi <= lo:
        delta = max(1e-6, abs(lo) * 1e-4)
        return (lo - delta, lo + delta)
    return (lo, hi)


def _pick_array(attrs: Any, names: tuple[str, ...]) -> np.ndarray | None:
    """Return a float ndarray copy of the first matching data array."""
    for name in names:
        if name in attrs:
            return np.asarray(attrs[name], dtype=float)
    return None


def _normalize_aerodynamic_dataset(
    dataset: _TVData,
    *,
    p_inf_pa: float = 101325.0,
    rho_inf_kg_m3: float = 1.225,
    u_inf_ms: float = 18.0,
    a_inf_ms: float = 340.3,
) -> _TVData:
    """Normalize CFD point-data scalars and vectors with SU2/OpenFOAM compatibility aliases."""
    ds = dataset.copy(deep=True)
    if ds.n_cells > 0 and ds.cell_data.keys():
        missing_cell_fields = [k for k in ds.cell_data if k not in ds.point_data]
        if missing_cell_fields:
            ds = ds.cell_data_to_point_data(pass_cell_data=True)

    q_inf = max(1e-6, 0.5 * float(rho_inf_kg_m3) * float(u_inf_ms) ** 2)

    # Pressure & Cp
    p_arr = _pick_array(ds.point_data, _SCALAR_ALIASES["Pressure"])
    cp_arr = _pick_array(ds.point_data, _SCALAR_ALIASES["Pressure_Coefficient"])
    if cp_arr is None and p_arr is not None:
        cp_arr = (p_arr - float(p_inf_pa)) / q_inf
    if p_arr is None and cp_arr is not None:
        p_arr = float(p_inf_pa) + cp_arr * q_inf
    if p_arr is not None:
        ds.point_data["Pressure"] = p_arr
        ds.point_data["p"] = p_arr
    if cp_arr is not None:
        ds.point_data["Pressure_Coefficient"] = cp_arr
        ds.point_data["Cp"] = cp_arr

    # Velocity vector & magnitude
    vel_arr = _pick_array(ds.point_data, ("Velocity", "U", "velocity"))
    if vel_arr is None and "Momentum" in ds.point_data and "Density" in ds.point_data:
        rho = np.clip(np.asarray(ds.point_data["Density"], dtype=float), 1e-6, None)
        vel_arr = np.asarray(ds.point_data["Momentum"], dtype=float) / rho[:, None]
    if vel_arr is not None and vel_arr.ndim == 2 and vel_arr.shape[1] == 3:
        ds.point_data["Velocity"] = vel_arr
        ds.point_data["U"] = vel_arr
        vel_mag = np.linalg.norm(vel_arr, axis=1)
        ds.point_data["Velocity_Magnitude"] = vel_mag
        ds.point_data["|V|"] = vel_mag
        ds.point_data["U_mag"] = vel_mag

    # Mach
    mach_arr = _pick_array(ds.point_data, _SCALAR_ALIASES["Mach"])
    if mach_arr is None and "Velocity_Magnitude" in ds.point_data and float(a_inf_ms) > 1.0:
        mach_arr = np.asarray(ds.point_data["Velocity_Magnitude"], dtype=float) / float(a_inf_ms)
    if mach_arr is not None:
        ds.point_data["Mach"] = mach_arr

    # TKE & y+
    tke_arr = _pick_array(ds.point_data, _SCALAR_ALIASES["TKE"])
    if tke_arr is not None:
        ds.point_data["TKE"] = tke_arr

    yplus_arr = _pick_array(ds.point_data, _SCALAR_ALIASES["Y_Plus"])
    if yplus_arr is not None:
        ds.point_data["Y_Plus"] = yplus_arr
        ds.point_data["y+"] = yplus_arr

    return ds


def _resolve_scalar_key(requested: str, dataset: pv.DataSet | None) -> str | None:
    """Resolve user/UI scalar label or alias onto an array name inside dataset."""
    if dataset is None:
        return None
    clean = str(requested).strip()
    if clean in dataset.point_data or clean in dataset.cell_data:
        return clean
    for candidate in _SCALAR_ALIASES.get(clean, ()):
        if candidate in dataset.point_data or candidate in dataset.cell_data:
            return candidate
    if dataset.point_data.keys():
        return str(next(iter(dataset.point_data.keys())))
    return None


def load_cfd_case_metadata(vtu_path: str | Path) -> dict[str, Any] | None:
    """Load adjacent SU2 case_metadata.json from a case directory or VTU path when available."""
    raw = Path(vtu_path)
    candidates = (
        (raw / "case_metadata.json", raw.parent / "case_metadata.json")
        if raw.is_dir()
        else (raw.parent / "case_metadata.json", raw.parent.parent / "case_metadata.json")
    )
    for meta_path in candidates:
        try:
            if meta_path.is_file():
                parsed = json.loads(meta_path.read_text(encoding="utf-8"))
                if isinstance(parsed, dict):
                    return parsed
        except (OSError, ValueError, TypeError):
            continue
    return None


def _streamlines_with_compat(
    dataset: pv.DataSet,
    *,
    vectors: str,
    source: pv.DataSet | None = None,
    source_center: tuple[float, float, float] | None = None,
    source_radius: float = 0.15,
    n_points: int = 40,
    max_length: float = 2.0,
    integration_direction: str = "both",
    initial_step_length: float = 0.05,
    max_step_length: float = 0.25,
    terminal_speed: float = 1e-4,
    max_steps: int = 2000,
) -> pv.PolyData:
    """Run PyVista RK45 streamline integration cleanly across PyVista 0.43..0.49+ APIs."""
    import pyvista as pv

    sig_params = inspect.signature(dataset.streamlines_from_source).parameters
    kwargs: dict[str, Any] = {
        "vectors": vectors,
        "integrator_type": 45,
        "integration_direction": integration_direction,
        "progress_bar": False,
    }
    if "max_length" in sig_params:
        kwargs["max_length"] = float(max_length)
    elif "max_time" in sig_params:
        kwargs["max_time"] = float(max_length)
    optional_numeric: dict[str, Any] = {
        "initial_step_length": float(initial_step_length),
        "max_step_length": float(max_step_length),
        "terminal_speed": float(terminal_speed),
        "max_steps": int(max_steps),
    }
    for opt_key, opt_val in optional_numeric.items():
        if opt_key in sig_params:
            kwargs[opt_key] = opt_val

    if source is not None:
        return cast(pv.PolyData, dataset.streamlines_from_source(source, **kwargs))
    return cast(
        pv.PolyData,
        dataset.streamlines(
            source_center=source_center,
            source_radius=float(source_radius),
            n_points=int(n_points),
            **kwargs,
        ),
    )


class _OffscreenInteractorWidget(QFrame):
    """Qt event-aware widget backing _HeadlessQtPlotter.interactor in offscreen runs."""

    event_count: int = 0
    last_event_type: QEvent.Type | None = None
    last_mouse_pos: tuple[int, int] | None = None

    def __init__(
        self,
        parent: QWidget | None,
        *,
        plotter: _HeadlessQtPlotter,
        viewport: AerodynamicViewport3D,
    ) -> None:
        self._plotter = plotter
        self._viewport = viewport
        self.event_count = 0
        self.last_event_type = None
        self.last_mouse_pos = None
        super().__init__(parent)
        self.setObjectName("PyVistaOffscreenInteractor")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)
        self.setMinimumSize(160, 120)

    def event(self, ev: QEvent) -> bool:
        """Record dispatched Qt events so test suites can verify interactor responsiveness."""
        self.event_count = getattr(self, "event_count", 0) + 1
        self.last_event_type = ev.type()
        return super().event(ev)

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Keep the headless VTK render window synchronized with Qt widget geometry."""
        w = max(64, int(event.size().width()))
        h = max(64, int(event.size().height()))
        plotter = getattr(self, "_plotter", None)
        if plotter is not None:
            try:
                plotter.window_size = (w, h)
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
                pass
        super().resizeEvent(event)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle mouse clicks for interactive point probing or ruler picking when enabled."""
        pos = event.position()
        px, py = round(pos.x()), round(pos.y())
        self.last_mouse_pos = (px, py)
        viewport = getattr(self, "_viewport", None)
        if viewport is not None and event.button() == Qt.MouseButton.LeftButton:
            if viewport.point_pick_callback is not None:
                viewport.handle_display_click(px, py, qt_coords=True)
            elif viewport.probe_enabled:
                viewport.pick_display_point(px, py, qt_coords=True)
        super().mousePressEvent(event)


class _ProbeClickFilter(QObject):
    """Event filter intercepting non-drag left-clicks on QtInteractor for probe or ruler tools."""

    def __init__(self, viewport: AerodynamicViewport3D) -> None:
        super().__init__(viewport)
        self._viewport = viewport
        self._press_pos: tuple[int, int] | None = None

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Dispatch crisp left-clicks (without camera orbit drag) to the 3D picker."""
        active_pick = self._viewport.probe_enabled or (self._viewport.point_pick_callback is not None)
        if not active_pick:
            self._press_pos = None
            return super().eventFilter(watched, event)

        etype = event.type()
        if (
            etype == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
        ):
            pos = event.position()
            self._press_pos = (round(pos.x()), round(pos.y()))
        elif (
            etype == QEvent.Type.MouseButtonRelease
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
            and self._press_pos is not None
        ):
            pos = event.position()
            px, py = round(pos.x()), round(pos.y())
            sx, sy = self._press_pos
            self._press_pos = None
            if abs(px - sx) + abs(py - sy) <= 5:
                self._viewport.handle_display_click(px, py, qt_coords=True)
        return super().eventFilter(watched, event)


class AerodynamicViewport3D(QWidget):
    """High-mobility 3D CFD post-processing viewport using PyVistaQt / VTK."""

    sig_scene_loaded = Signal(dict)
    sig_probe_updated = Signal(dict)
    sig_probe_missed = Signal()

    def __init__(self, parent: QWidget | None = None, *, dark_mode: bool = True) -> None:
        """Initialize the 3D plotter, camera manager, filters state, and OSD overlay."""

        super().__init__(parent)
        self.setObjectName("AerodynamicViewport3D")
        self._dark_mode = bool(dark_mode)
        self.is_offscreen = is_headless_qt()
        self.render_backend = select_render_backend(
            interactive=not self.is_offscreen,
            force_off_screen=self.is_offscreen,
        )

        # Avoid shadowing QWidget.layout() method in PySide6!
        self.main_layout = QVBoxLayout(self)
        self.main_layout.setContentsMargins(0, 0, 0, 0)
        self.main_layout.setSpacing(4)

        self.mesh_volume: pv.DataSet | None = None
        self.mesh_surface: pv.PolyData | None = None
        self.propeller_mesh: pv.PolyData | None = None
        self.propeller_focus_xyz: tuple[float, float, float] = (0.40, 0.0, 0.0)

        self.current_surface_actor: Any = None
        self.current_propeller_actor: Any = None
        self.current_slice_actor: Any = None
        self.current_slice_glyphs_actor: Any = None
        self.current_slice_mesh: pv.PolyData | None = None
        self.current_streamlines_actor: Any = None
        self.current_streamlines_mesh: pv.PolyData | None = None
        self.current_streamlines_raw: pv.PolyData | None = None
        self.current_particles_actor: Any = None
        self.current_isosurface_actor: Any = None
        self.current_isosurface_mesh: pv.PolyData | None = None
        self.current_probe_actor: Any = None

        self.active_scalar: str = "Pressure_Coefficient"
        self.active_cmap: str = "turbo"
        self.active_clim: tuple[float, float] = (-1.0, 1.0)
        self.auto_percentile: bool = True
        self.surface_opacity: float = 1.0
        self.projection_mode: str = "perspective"
        self.probe_enabled: bool = False
        self.show_vtk_probe_osd: bool = True
        self.point_pick_callback: Callable[[tuple[float, float, float] | None], Any] | None = None
        self.last_probe_result: dict[str, Any] | None = None

        self._particle_phase: float = 0.0
        self._particle_speed: float = 1.0
        self._particle_fps: int = 60
        self.particle_timer = QTimer(self)
        self.particle_timer.timeout.connect(self._on_particle_tick)

        self._build_camera_bar()
        self.plotter: Any = self._create_plotter()
        self.main_layout.addWidget(self.plotter.interactor, stretch=1)

        self.osd_label = QLabel(
            "Prêt — chargez un résultat CFD (.vtu) ou une géométrie 3D.",
            self,
        )
        self.osd_label.setObjectName("ViewportOsdLabel")
        self.osd_label.setProperty("muted", True)
        self.osd_label.setWordWrap(True)
        self.main_layout.addWidget(self.osd_label)

        self._configure_scene_chrome()

    def _build_camera_bar(self) -> None:
        """Create quick camera preset and perspective/orthographic projection toolbar."""
        self.camera_bar = QFrame(self)
        self.camera_bar.setObjectName("ViewportCameraBar")
        cam_layout = QHBoxLayout(self.camera_bar)
        cam_layout.setContentsMargins(6, 4, 6, 4)
        cam_layout.setSpacing(4)

        preset_specs = (
            ("Iso", "isometric"),
            ("Profil", "profile"),
            ("Dessus", "top"),
            ("Face", "front"),
            ("Hélice Arrière", "rear_propeller"),
        )
        self.camera_buttons: dict[str, QPushButton] = {}
        for label, preset_key in preset_specs:
            btn = QPushButton(label, self.camera_bar)
            btn.setObjectName(f"CameraBtn_{preset_key}")
            btn.clicked.connect(lambda _checked=False, k=preset_key: self.set_camera_preset(k))
            cam_layout.addWidget(btn)
            self.camera_buttons[preset_key] = btn

        cam_layout.addStretch(1)
        self.btn_projection = QPushButton("Proj: Perspective", self.camera_bar)
        self.btn_projection.setObjectName("ToggleProjectionButton")
        self.btn_projection.setCheckable(True)
        self.btn_projection.toggled.connect(self.set_parallel_projection)
        cam_layout.addWidget(self.btn_projection)

        self.main_layout.addWidget(self.camera_bar)

    def _create_plotter(self) -> Any:
        """Instantiate hardware QtInteractor on live displays or safe _HeadlessQtPlotter offscreen."""
        if not self.is_offscreen:
            try:
                from pyvistaqt import QtInteractor

                interactor = QtInteractor(self, auto_update=False, multi_samples=4)
                interactor.setObjectName("PyVistaQtInteractor")
                self._probe_filter = _ProbeClickFilter(self)
                interactor.installEventFilter(self._probe_filter)
                return interactor
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
                self.is_offscreen = True

        from .offscreen import _HeadlessQtPlotter

        return _HeadlessQtPlotter(self, viewport=self)

    def _configure_scene_chrome(self) -> None:
        """Configure background gradient, interactive axes trihedron, and bounding grid."""
        self._apply_plotter_theme()
        try:
            self.plotter.add_axes(interactive=not self.is_offscreen)
        except (RuntimeError, ValueError, AttributeError, KeyError):
            pass
        try:
            self.plotter.show_grid(color="#334155")
        except (RuntimeError, ValueError, AttributeError, KeyError):
            pass

    def _apply_plotter_theme(self) -> None:
        """Apply dark aerospace gradient or high-visibility light background to the plotter."""
        if self.plotter is None:
            return
        if self._dark_mode:
            self.plotter.set_background("#0F1319", top="#1B222E")
        else:
            palette = get_palette(False)
            self.plotter.set_background(palette.bg_window, top="#E2E8F0")

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Update viewport background palette to match application dark/light mode."""
        self._dark_mode = bool(dark_mode)
        self._apply_plotter_theme()
        if self.mesh_surface is not None:
            self._render_surface_actor(reset_camera=False)

    # ------------------------------------------------------------------ #
    # Gestionnaire de caméra
    # ------------------------------------------------------------------ #
    def set_parallel_projection(self, enabled: bool) -> None:
        """Switch camera between perspective and parallel orthographic projection."""
        self.projection_mode = "orthographic" if enabled else "perspective"
        if hasattr(self, "btn_projection"):
            self.btn_projection.blockSignals(True)
            self.btn_projection.setChecked(bool(enabled))
            self.btn_projection.setText("Proj: Orthographique" if enabled else "Proj: Perspective")
            self.btn_projection.blockSignals(False)
        if self.plotter is not None:
            if enabled:
                self.plotter.enable_parallel_projection()
            else:
                self.plotter.disable_parallel_projection()
            self.plotter.render()

    def set_projection_mode(self, mode: str) -> None:
        """Set projection mode explicitly ('perspective' or 'orthographic')."""
        norm = str(mode).strip().lower()
        if norm not in {"perspective", "orthographic", "parallel"}:
            raise ValueError(f"Mode de projection invalide : {mode!r}")
        self.set_parallel_projection(norm in {"orthographic", "parallel"})

    def set_camera_preset(
        self,
        preset: str,
        *,
        prop_center: tuple[float, float, float] | None = None,
    ) -> None:
        """Apply one of the 5 predefined aerodynamic inspection camera viewpoints."""
        key = str(preset).strip().lower()
        if key not in ALLOWED_CAMERA_PRESETS:
            raise ValueError(f"Vue caméra invalide : {preset!r} (attendu {ALLOWED_CAMERA_PRESETS}).")
        if self.plotter is None:
            return

        if key == "isometric":
            self.plotter.view_isometric()
            self.plotter.reset_camera()
        elif key == "profile":
            self.plotter.view_xz()
            self.plotter.reset_camera()
        elif key == "top":
            self.plotter.view_xy()
            self.plotter.reset_camera()
        elif key == "front":
            self.plotter.view_yz(negative=True)
            self.plotter.reset_camera()
        elif key == "rear_propeller":
            cx, cy, cz = prop_center if prop_center is not None else self.propeller_focus_xyz
            span_hint = 0.6
            if self.propeller_mesh is not None and self.propeller_mesh.n_cells > 0:
                b = self.propeller_mesh.bounds
                cx = 0.5 * (b[0] + b[1])
                cy = 0.5 * (b[2] + b[3])
                cz = 0.5 * (b[4] + b[5])
                span_hint = max(0.35, float(max(b[3] - b[2], b[5] - b[4])) * 2.4)
            elif self.mesh_surface is not None and self.mesh_surface.n_cells > 0:
                b = self.mesh_surface.bounds
                cx = float(b[1]) + 0.03
                cy = 0.5 * (b[2] + b[3])
                cz = 0.5 * (b[4] + b[5])
                span_hint = max(0.45, float(b[3] - b[2]) * 0.55)
            self.plotter.camera_position = [
                (float(cx) + span_hint, float(cy), float(cz) + 0.08 * span_hint),
                (float(cx), float(cy), float(cz)),
                (0.0, 0.0, 1.0),
            ]
        self.plotter.render()

    # ------------------------------------------------------------------ #
    # Chargement intelligent CFD & fusion hélice 3D
    # ------------------------------------------------------------------ #
    def _clear_analysis_overlays(self) -> None:
        """Clear slice, streamlines, particle, isosurface, and probe state."""
        self.stop_particle_animation()
        self.current_slice_actor = None
        self.current_slice_glyphs_actor = None
        self.current_slice_mesh = None
        self.current_streamlines_actor = None
        self.current_streamlines_mesh = None
        self.current_streamlines_raw = None
        self.current_particles_actor = None
        self.current_isosurface_actor = None
        self.current_isosurface_mesh = None
        self.current_probe_actor = None
        self.last_probe_result = None

    def _reference_scene_bounds(self) -> tuple[float, float, float, float, float, float] | None:
        """Return aircraft-scale bounds by preferring mesh_surface over farfield mesh_volume."""
        ds = (
            self.mesh_surface
            if (self.mesh_surface is not None and self.mesh_surface.n_points > 0)
            else self.mesh_volume
        )
        if ds is None or ds.n_points == 0:
            return None
        bounds = tuple(float(v) for v in ds.bounds)
        if len(bounds) != 6 or not all(math.isfinite(v) for v in bounds):
            return None
        return bounds

    def load_flow_results(
        self,
        vtu_path: str | Path,
        *,
        companion_surface_path: str | Path | None = None,
        propeller_cfg: PropellerConfig | None = None,
        tail: TailConfig | None = None,
        propeller_mesh: pv.PolyData | None = None,
        x_te_root: float | None = None,
        scalar: str | None = None,
        cmap: str = "turbo",
        auto_percentile: bool = True,
    ) -> dict[str, Any]:
        """Load volumetric/surface SU2 VTU results, prioritizing flow.vtu + surface_flow.vtu."""
        import pyvista as pv

        raw_target = Path(vtu_path)
        if not raw_target.exists():
            raise FileNotFoundError(f"Résultat CFD introuvable : {raw_target}")

        comp_path = Path(companion_surface_path) if companion_surface_path is not None else None
        source_kind = "surface"
        if raw_target.is_dir():
            picked = select_cfd_result_file(raw_target)
            if picked is None:
                raise FileNotFoundError(f"Aucun fichier .vtu/.vtk trouvé dans : {raw_target}")
            resolved_path = Path(picked["path"])
            source_kind = str(picked["kind"])
            if comp_path is None and picked.get("companion_surface_path") is not None:
                comp_path = Path(picked["companion_surface_path"])
        else:
            resolved_path = raw_target
            if (
                comp_path is None
                and resolved_path.name == "flow.vtu"
                and (resolved_path.parent / "surface_flow.vtu").is_file()
                and (resolved_path.parent / "surface_flow.vtu").stat().st_size > 0
            ):
                comp_path = resolved_path.parent / "surface_flow.vtu"

        raw_ds = pv.read(str(resolved_path))
        if isinstance(raw_ds, pv.MultiBlock):
            blocks = [blk for blk in raw_ds if blk is not None and blk.n_cells > 0]
            if not blocks:
                raise ValueError(f"Le MultiBlock {resolved_path} est vide.")
            raw_ds = pv.merge(blocks, merge_points=False)

        if raw_ds.n_points == 0 or raw_ds.n_cells == 0:
            raise ValueError(f"Le maillage VTU {resolved_path} ne contient aucune cellule.")

        norm_ds = _normalize_aerodynamic_dataset(raw_ds)
        self._clear_analysis_overlays()
        self.plotter.clear()
        self._configure_scene_chrome()

        if "region_id" in norm_ds.cell_data:
            source_kind = "hybrid"
            region_ids = np.asarray(norm_ds.cell_data["region_id"], dtype=int)
            skin_mask = region_ids == 1
            surf_raw = (
                norm_ds.extract_cells(skin_mask).extract_surface(algorithm="dataset_surface")
                if np.any(skin_mask)
                else norm_ds.extract_surface(algorithm="dataset_surface")
            )
            self.mesh_surface = _normalize_aerodynamic_dataset(surf_raw)
            self.mesh_volume = norm_ds
        else:
            cell_types = getattr(norm_ds, "celltypes", np.empty(0))
            has_3d = bool(len(cell_types) > 0 and np.any(np.asarray(cell_types) >= 10))
            if has_3d:
                source_kind = "volume"
                self.mesh_volume = norm_ds
                if comp_path is not None and comp_path.is_file() and comp_path.stat().st_size > 0:
                    comp_raw = pv.read(str(comp_path)).extract_surface(algorithm="dataset_surface")
                    self.mesh_surface = _normalize_aerodynamic_dataset(comp_raw)
                else:
                    self.mesh_surface = _normalize_aerodynamic_dataset(
                        norm_ds.extract_surface(algorithm="dataset_surface")
                    )
            else:
                source_kind = "surface"
                self.mesh_volume = norm_ds
                self.mesh_surface = (
                    norm_ds
                    if isinstance(norm_ds, pv.PolyData)
                    else norm_ds.extract_surface(algorithm="dataset_surface")
                )

        if cmap not in ALLOWED_COLORMAPS:
            cmap = "turbo"
        self.active_cmap = cmap
        self.auto_percentile = bool(auto_percentile)

        if self.mesh_surface is not None and "Pressure_Coefficient" in self.mesh_surface.point_data:
            default_scalar = "Pressure_Coefficient"
        elif self.mesh_surface is not None and "Cp" in self.mesh_surface.point_data:
            default_scalar = "Cp"
        elif self.mesh_surface is not None and self.mesh_surface.point_data.keys():
            default_scalar = str(next(iter(self.mesh_surface.point_data.keys())))
        else:
            default_scalar = "Cp"
        desired = scalar or default_scalar
        self.set_scalar_field(desired, cmap=self.active_cmap, auto_percentile=self.auto_percentile)

        meta = load_cfd_case_metadata(resolved_path)
        eff_x_te_root = x_te_root
        eff_tail = tail
        eff_prop_cfg = propeller_cfg
        if isinstance(meta, Mapping):
            ref_meta = meta.get("reference")
            if eff_x_te_root is None and isinstance(ref_meta, Mapping) and ref_meta.get("x_te_root_m") is not None:
                try:
                    cand_x = float(ref_meta["x_te_root_m"])
                    if math.isfinite(cand_x):
                        eff_x_te_root = cand_x
                except (TypeError, ValueError):
                    pass
            if eff_tail is None and isinstance(meta.get("tail"), Mapping):
                try:
                    eff_tail = _resolve_tail_config(meta["tail"])
                except (TypeError, ValueError, KeyError):
                    eff_tail = None
            meta_mode = str(meta.get("propulsion_mode") or "").strip().lower()
            if meta_mode in {"none", "jet"} and propeller_mesh is None:
                eff_prop_cfg = None
            elif meta_mode == "propeller" and isinstance(meta.get("propeller"), Mapping) and eff_prop_cfg is not None:
                try:
                    eff_prop_cfg = _resolve_propeller_config(meta["propeller"])
                except (TypeError, ValueError, KeyError):
                    pass

        if propeller_mesh is not None or (eff_prop_cfg is not None and eff_prop_cfg.enabled):
            te_x = (
                float(eff_x_te_root)
                if eff_x_te_root is not None
                else (float(self.mesh_surface.bounds[1]) if self.mesh_surface is not None else 0.0)
            )
            self.attach_propeller_mesh(
                eff_prop_cfg,
                x_te_root=te_x,
                tail=eff_tail,
                propeller_mesh=propeller_mesh,
                fuse_into_surface=False,
            )

        self.plotter.reset_camera()
        self.plotter.render()

        info = {
            "path": str(resolved_path),
            "kind": source_kind,
            "companion_surface_path": str(comp_path) if comp_path is not None else None,
            "active_scalar": self.active_scalar,
            "n_points": int(self.mesh_surface.n_points) if self.mesh_surface is not None else 0,
            "n_cells": int(self.mesh_volume.n_cells) if self.mesh_volume is not None else 0,
            "scalars": list(self.mesh_surface.point_data.keys()) if self.mesh_surface is not None else [],
        }
        self.osd_label.setText(
            tr(
                f"Chargé ({source_kind}) : {resolved_path.name} — champ {self.active_scalar} "
                f"[{self.active_clim[0]:.3f}, {self.active_clim[1]:.3f}]"
            )
        )
        self.sig_scene_loaded.emit(info)
        return info

    def load_mesh(
        self,
        mesh: Any,
        *,
        scalars: str | None = None,
        reset_camera: bool = True,
    ) -> None:
        """Load an in-memory PyVista dataset into the viewport for quick inspection."""
        import pyvista as pv

        norm = _normalize_aerodynamic_dataset(mesh)
        self._clear_analysis_overlays()
        self.plotter.clear()
        self._configure_scene_chrome()

        cell_types = getattr(norm, "celltypes", np.empty(0))
        has_3d = bool(len(cell_types) > 0 and np.any(np.asarray(cell_types) >= 10))
        self.mesh_volume = norm
        self.mesh_surface = (
            norm if isinstance(norm, pv.PolyData) and not has_3d else norm.extract_surface(algorithm="dataset_surface")
        )
        if scalars is not None and scalars in self.mesh_surface.point_data:
            self.set_scalar_field(scalars, cmap=self.active_cmap, auto_percentile=True)
        else:
            self.current_surface_actor = self.plotter.add_mesh(
                self.mesh_surface,
                color="#38BDF8",
                smooth_shading=True,
                opacity=self.surface_opacity,
                name="flow_surface",
            )
            if reset_camera:
                self.plotter.reset_camera()
            self.plotter.render()

    def attach_propeller_mesh(
        self,
        propeller_cfg: PropellerConfig | None = None,
        *,
        x_te_root: float = 0.36,
        tail: TailConfig | None = None,
        propeller_mesh: pv.PolyData | None = None,
        fuse_into_surface: bool = False,
    ) -> pv.PolyData | None:
        """Attach or fuse a 3D propeller assembly (spinner + blades) seamlessly with the wing."""
        mesh = propeller_mesh
        if mesh is None and propeller_cfg is not None and propeller_cfg.enabled:
            mesh = build_propeller_3d_assembly(propeller_cfg, x_te_root=float(x_te_root), tail=tail)
        if mesh is None or mesh.n_cells == 0:
            return None

        self.propeller_mesh = mesh.copy(deep=True)
        b = self.propeller_mesh.bounds
        self.propeller_focus_xyz = (
            0.5 * float(b[0] + b[1]),
            0.5 * float(b[2] + b[3]),
            0.5 * float(b[4] + b[5]),
        )

        if fuse_into_surface and self.mesh_surface is not None:
            wing_tri = self.mesh_surface.extract_surface(algorithm="dataset_surface")
            prop_tri = self.propeller_mesh.extract_surface(algorithm="dataset_surface")
            self.mesh_surface = wing_tri.merge(prop_tri, merge_points=False)

        self.current_propeller_actor = self.plotter.add_mesh(
            self.propeller_mesh,
            color="#94A3B8",
            metallic=0.35,
            roughness=0.4,
            smooth_shading=True,
            show_scalar_bar=False,
            reset_camera=False,
            name="propeller_assembly",
        )
        self.plotter.render()
        return self.propeller_mesh

    def clear_scene(self) -> None:
        """Clear all meshes, overlays, and probe markers from the viewport."""
        self._clear_analysis_overlays()
        self.mesh_volume = None
        self.mesh_surface = None
        self.propeller_mesh = None
        self.current_surface_actor = None
        self.current_propeller_actor = None
        if self.plotter is not None:
            self.plotter.clear()
            self._configure_scene_chrome()
            self.plotter.render()
        self.osd_label.setText("Scène réinitialisée.")

    # ------------------------------------------------------------------ #
    # Sélecteur de champ & colormap
    # ------------------------------------------------------------------ #
    def _render_surface_actor(self, *, reset_camera: bool = False) -> None:
        """Render or refresh the main surface actor with current scalar, cmap, clim, and opacity."""
        if self.mesh_surface is None or self.plotter is None:
            return
        has_active_scalar = bool(self.active_scalar) and (
            self.active_scalar in self.mesh_surface.point_data or self.active_scalar in self.mesh_surface.cell_data
        )
        if has_active_scalar:
            text_color = "#F8FAFC" if self._dark_mode else "#0F172A"
            title = _SCALAR_DISPLAY_LABELS.get(self.active_scalar, self.active_scalar)
            self.current_surface_actor = self.plotter.add_mesh(
                self.mesh_surface,
                scalars=self.active_scalar,
                cmap=self.active_cmap,
                clim=self.active_clim,
                opacity=self.surface_opacity,
                smooth_shading=True,
                show_scalar_bar=True,
                scalar_bar_args={"title": title, "color": text_color},
                name="flow_surface",
            )
        else:
            self.current_surface_actor = self.plotter.add_mesh(
                self.mesh_surface,
                color="#38BDF8",
                opacity=self.surface_opacity,
                smooth_shading=True,
                show_scalar_bar=False,
                name="flow_surface",
            )
        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

    def set_scalar_field(
        self,
        scalar_name: str,
        *,
        cmap: str | None = None,
        auto_percentile: bool | None = None,
        clim: tuple[float, float] | None = None,
    ) -> tuple[float, float]:
        """Activate a scalar array on the meshes and update colormap and color limits."""
        if self.mesh_surface is None and self.mesh_volume is None:
            return self.active_clim

        if scalar_name in {"Q_Criterion", "qcriterion", "Q"}:
            self.compute_q_criterion()

        target_ds = self.mesh_surface if self.mesh_surface is not None else self.mesh_volume
        resolved = _resolve_scalar_key(scalar_name, target_ds)
        if resolved is None:
            return self.active_clim

        if cmap is not None:
            if cmap not in ALLOWED_COLORMAPS:
                raise ValueError(f"Colormap invalide : {cmap!r} (attendu {ALLOWED_COLORMAPS}).")
            self.active_cmap = cmap
        if auto_percentile is not None:
            self.auto_percentile = bool(auto_percentile)

        if self.mesh_surface is not None and resolved in self.mesh_surface.point_data:
            self.mesh_surface.set_active_scalars(resolved, preference="point")
            vals = np.asarray(self.mesh_surface.point_data[resolved], dtype=float)
        elif self.mesh_volume is not None and resolved in self.mesh_volume.point_data:
            self.mesh_volume.set_active_scalars(resolved, preference="point")
            vals = np.asarray(self.mesh_volume.point_data[resolved], dtype=float)
        else:
            vals = np.array([-1.0, 1.0])

        if self.mesh_volume is not None and resolved in self.mesh_volume.point_data:
            self.mesh_volume.set_active_scalars(resolved, preference="point")

        self.active_scalar = resolved
        self.active_clim = compute_scalar_clim(
            vals,
            auto_percentile=self.auto_percentile if clim is None else False,
            manual_clim=clim,
        )
        self._render_surface_actor(reset_camera=False)
        self.osd_label.setText(
            f"Champ : {self.active_scalar} | Palette : {self.active_cmap} | "
            f"Échelle : [{self.active_clim[0]:.3f}, {self.active_clim[1]:.3f}]"
        )
        return self.active_clim

    # ------------------------------------------------------------------ #
    # Plans de coupe interactifs (Slicing X/Y/Z + glyphes)
    # ------------------------------------------------------------------ #
    def _safe_remove_actor(self, actor_or_name: Any) -> None:
        """Remove a VTK actor or named actor cleanly without raising if already removed."""
        if actor_or_name is None or self.plotter is None:
            return
        try:
            self.plotter.remove_actor(actor_or_name)
        except (RuntimeError, ValueError, AttributeError, KeyError):
            pass

    def clear_slice(self) -> None:
        """Remove orthogonal slice and velocity glyph actors cleanly from the scene."""
        self._safe_remove_actor(self.current_slice_actor)
        self._safe_remove_actor("cfd_slice")
        self._safe_remove_actor(self.current_slice_glyphs_actor)
        self._safe_remove_actor("cfd_slice_vectors")
        self.current_slice_actor = None
        self.current_slice_glyphs_actor = None
        self.current_slice_mesh = None
        if self.plotter is not None:
            self.plotter.render()

    def clear_streamlines(self) -> None:
        """Remove streamline tubes and animated particles cleanly from the scene."""
        self.stop_particle_animation(clear_actor=True)
        self._safe_remove_actor(self.current_streamlines_actor)
        self._safe_remove_actor("cfd_streamlines")
        self.current_streamlines_actor = None
        self.current_streamlines_mesh = None
        self.current_streamlines_raw = None
        if self.plotter is not None:
            self.plotter.render()

    def clear_probe(self) -> None:
        """Remove point-probe sphere marker and VTK OSD text cleanly from the scene."""
        self._safe_remove_actor(self.current_probe_actor)
        self._safe_remove_actor("probe_marker")
        self._safe_remove_actor("probe_osd")
        self.current_probe_actor = None
        self.last_probe_result = None
        if self.plotter is not None:
            self.plotter.render()

    def update_orthogonal_slice(
        self,
        normal: str,
        position: float,
        scalar: str | None = None,
        *,
        cmap: str = "coolwarm",
        show_vectors: bool = False,
        glyph_factor: float = 0.015,
        clip_bounds: tuple[float, float, float, float, float, float] | None = None,
    ) -> pv.PolyData | None:
        """Slice the CFD volume along an X/Y/Z (or XYZ) plane and optionally show velocity vectors."""
        import pyvista as pv

        if self.mesh_volume is None or self.plotter is None or self.mesh_volume.n_cells == 0:
            return None

        self._safe_remove_actor(self.current_slice_actor)
        self._safe_remove_actor("cfd_slice")
        self.current_slice_actor = None
        self._safe_remove_actor(self.current_slice_glyphs_actor)
        self._safe_remove_actor("cfd_slice_vectors")
        self.current_slice_glyphs_actor = None

        xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in self.mesh_volume.bounds)
        cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)

        axis = str(normal).strip().upper()
        if axis == "X":
            slice_poly = self.mesh_volume.slice(normal=[1, 0, 0], origin=[float(position), cy, cz])
        elif axis == "Y":
            slice_poly = self.mesh_volume.slice(normal=[0, 1, 0], origin=[cx, float(position), cz])
        elif axis == "Z":
            slice_poly = self.mesh_volume.slice(normal=[0, 0, 1], origin=[cx, cy, float(position)])
        elif axis == "XYZ":
            slice_poly = self.mesh_volume.slice_orthogonal(x=float(position), y=cy, z=cz)
        else:
            raise ValueError(f"Normale de coupe invalide : {normal!r} ('X', 'Y', 'Z' ou 'XYZ' attendu).")

        if clip_bounds is not None and slice_poly.n_cells > 0:
            bx0, bx1, by0, by1, bz0, bz1 = (float(v) for v in clip_bounds)
            if axis == "X":
                bx0, bx1 = min(bx0, float(position) - 0.05), max(bx1, float(position) + 0.05)
            elif axis == "Y":
                by0, by1 = min(by0, float(position) - 0.05), max(by1, float(position) + 0.05)
            elif axis == "Z":
                bz0, bz1 = min(bz0, float(position) - 0.05), max(bz1, float(position) + 0.05)
            sb = slice_poly.bounds
            exceeds = (
                float(sb[0]) < bx0 - 1e-4
                or float(sb[1]) > bx1 + 1e-4
                or float(sb[2]) < by0 - 1e-4
                or float(sb[3]) > by1 + 1e-4
                or float(sb[4]) < bz0 - 1e-4
                or float(sb[5]) > bz1 + 1e-4
            )
            if exceeds:
                clipped = slice_poly.clip_box((bx0, bx1, by0, by1, bz0, bz1), invert=False).extract_surface(
                    algorithm="dataset_surface"
                )
                if clipped.n_cells > 0:
                    slice_poly = clipped

        self.current_slice_mesh = slice_poly
        if slice_poly.n_cells == 0:
            self.plotter.render()
            return slice_poly

        resolved_scalar = _resolve_scalar_key(scalar or self.active_scalar, slice_poly)
        slice_cmap = cmap if cmap in ALLOWED_COLORMAPS else "coolwarm"
        is_contour_only = bool(
            isinstance(slice_poly, pv.PolyData)
            and slice_poly.GetNumberOfLines() > 0
            and slice_poly.GetNumberOfStrips() == 0
            and slice_poly.GetNumberOfPolys() == 0
        )
        add_kw: dict[str, Any] = {
            "lighting": False,
            "show_scalar_bar": False,
            "reset_camera": False,
            "name": "cfd_slice",
        }
        if is_contour_only:
            add_kw["line_width"] = 4.0
        if resolved_scalar is not None and (
            resolved_scalar in slice_poly.point_data or resolved_scalar in slice_poly.cell_data
        ):
            add_kw["scalars"] = resolved_scalar
            add_kw["cmap"] = slice_cmap
        else:
            add_kw["color"] = "#E87D0D"
        self.current_slice_actor = self.plotter.add_mesh(slice_poly, **add_kw)

        if show_vectors and "Velocity" in slice_poly.point_data and slice_poly.n_points > 0:
            step = max(1, slice_poly.n_points // 300)
            pts_sub = np.asarray(slice_poly.points, dtype=float)[::step]
            vel_sub = np.asarray(slice_poly.point_data["Velocity"], dtype=float)[::step]
            cloud = pv.PolyData(pts_sub)
            cloud["Velocity"] = vel_sub
            max_v = float(np.max(np.linalg.norm(vel_sub, axis=1))) if len(vel_sub) else 0.0
            if max_v > 1e-6:
                scale_factor = float(glyph_factor) / max_v
                glyphs = cloud.glyph(orient="Velocity", scale="Velocity", factor=scale_factor)
                if glyphs.n_cells > 0:
                    self.current_slice_glyphs_actor = self.plotter.add_mesh(
                        glyphs,
                        color="#FACC15",
                        show_scalar_bar=False,
                        reset_camera=False,
                        name="cfd_slice_vectors",
                    )

        self.plotter.render()
        return slice_poly

    # ------------------------------------------------------------------ #
    # Filets de courant RK45 & animation de particules 30/60 FPS
    # ------------------------------------------------------------------ #
    def generate_streamlines(
        self,
        seed_point: tuple[float, float, float],
        radius: float = 0.15,
        n_points: int = 60,
        *,
        tube_radius: float = 0.002,
        max_length: float = 2.0,
        source_mode: str = "sphere",
        line_end: tuple[float, float, float] | None = None,
        cmap: str = "turbo",
        dataset: pv.DataSet | None = None,
        opacity: float = 0.88,
        n_sides: int = 10,
        smooth_shading: bool = True,
        integration_direction: str = "both",
    ) -> pv.PolyData | None:
        """Integrate RK45 streamlines along Velocity from a sphere or upstream injection line."""
        import pyvista as pv

        target_ds = dataset if dataset is not None else self.mesh_volume
        if target_ds is None or self.plotter is None or target_ds.n_cells == 0:
            return None
        vec_key = "Velocity" if "Velocity" in target_ds.point_data else ("U" if "U" in target_ds.point_data else None)
        if vec_key is None:
            return None

        self._safe_remove_actor(self.current_streamlines_actor)
        self._safe_remove_actor("cfd_streamlines")
        self.current_streamlines_actor = None

        n_pts = max(2, min(300, int(n_points)))
        mode = str(source_mode).strip().lower()
        if mode == "line":
            p0 = tuple(float(v) for v in seed_point)
            p1 = (
                tuple(float(v) for v in line_end)
                if line_end is not None
                else (p0[0], p0[1] + max(0.1, float(radius)), p0[2])
            )
            src = pv.Line(p0, p1, resolution=max(2, n_pts - 1))
            raw_sl = _streamlines_with_compat(
                target_ds,
                vectors=vec_key,
                source=src,
                max_length=max_length,
                integration_direction=integration_direction,
            )
        else:
            raw_sl = _streamlines_with_compat(
                target_ds,
                vectors=vec_key,
                source_center=(float(seed_point[0]), float(seed_point[1]), float(seed_point[2])),
                source_radius=max(1e-3, float(radius)),
                n_points=n_pts,
                max_length=max_length,
                integration_direction=integration_direction,
            )

        if raw_sl.n_points > 0 and vec_key in raw_sl.point_data:
            vel_vals = np.asarray(raw_sl.point_data[vec_key], dtype=float)
            vel_vals = np.nan_to_num(vel_vals, nan=0.0, posinf=0.0, neginf=0.0)
            raw_sl.point_data[vec_key] = vel_vals
            raw_sl.point_data["Velocity"] = vel_vals
            raw_sl.point_data["Velocity_Magnitude"] = np.linalg.norm(vel_vals, axis=1)

        self.current_streamlines_raw = raw_sl
        if raw_sl.n_cells == 0:
            self.current_streamlines_mesh = raw_sl
            self.plotter.render()
            return raw_sl

        tubes = raw_sl.tube(radius=max(0.0005, float(tube_radius)), n_sides=max(6, int(n_sides)))
        self.current_streamlines_mesh = tubes
        color_scalar = "Velocity_Magnitude" if "Velocity_Magnitude" in tubes.point_data else vec_key
        clim: tuple[float, float] | None = None
        if color_scalar in tubes.point_data:
            arr = np.asarray(tubes.point_data[color_scalar], dtype=float)
            if arr.ndim == 2:
                arr = np.linalg.norm(arr, axis=1)
            finite = arr[np.isfinite(arr)]
            if finite.size >= 4:
                lo, hi = (float(v) for v in np.percentile(finite, [2.0, 98.0]))
                if hi - lo > 1e-6:
                    clim = (lo, hi)
        sl_cmap = cmap if cmap in ALLOWED_COLORMAPS else "turbo"
        self.current_streamlines_actor = self.plotter.add_mesh(
            tubes,
            scalars=color_scalar,
            cmap=sl_cmap,
            clim=clim,
            opacity=float(np.clip(opacity, 0.1, 1.0)),
            smooth_shading=bool(smooth_shading),
            specular=0.35,
            specular_power=24.0,
            show_scalar_bar=False,
            reset_camera=False,
            name="cfd_streamlines",
        )
        self.plotter.render()
        return cast(pv.PolyData | None, tubes)

    def _extract_streamline_polylines(self) -> list[np.ndarray]:
        """Extract individual coordinate arrays for each streamline polyline."""
        sl = self.current_streamlines_raw
        if sl is None or sl.n_cells == 0:
            return []
        lines_conn = np.asarray(sl.lines, dtype=int)
        pts = np.asarray(sl.points, dtype=float)
        polylines: list[np.ndarray] = []
        idx = 0
        while idx < lines_conn.size:
            count = int(lines_conn[idx])
            idx += 1
            if count >= 2 and idx + count <= lines_conn.size:
                poly_pts = pts[lines_conn[idx : idx + count]]
                if np.all(np.isfinite(poly_pts)):
                    polylines.append(poly_pts)
            idx += count
        return polylines

    def step_particles(self, delta_phase: float | None = None) -> pv.PolyData | None:
        """Advance particle markers one step along active streamlines and re-render."""
        import pyvista as pv

        polylines = self._extract_streamline_polylines()
        if not polylines:
            return None

        dp = (
            float(delta_phase)
            if delta_phase is not None
            else (0.025 * self._particle_speed * (60.0 / max(15, self._particle_fps)))
        )
        self._particle_phase = (self._particle_phase + dp) % 1.0

        marker_coords: list[np.ndarray] = []
        for poly in polylines[:60]:
            n_pts = len(poly)
            for phase_offset in (0.0, 0.5):
                frac = (self._particle_phase + phase_offset) % 1.0
                f_idx = frac * (n_pts - 1)
                i0 = int(np.floor(f_idx))
                i1 = min(n_pts - 1, i0 + 1)
                alpha = f_idx - i0
                pos = (1.0 - alpha) * poly[i0] + alpha * poly[i1]
                marker_coords.append(pos)

        cloud = pv.PolyData(np.vstack(marker_coords))
        b = self.current_streamlines_raw.bounds if self.current_streamlines_raw is not None else (0, 1, 0, 1, 0, 1)
        scale_len = max(0.05, float(max(b[1] - b[0], b[3] - b[2])))
        ref_b = self._reference_scene_bounds()
        if ref_b is not None:
            ref_span = max(0.05, float(max(ref_b[1] - ref_b[0], ref_b[3] - ref_b[2])))
            scale_len = min(scale_len, 1.5 * ref_span)
        sphere_glyphs = cloud.glyph(geom=pv.Sphere(radius=0.008 * scale_len), scale=False, orient=False)
        self.current_particles_actor = self.plotter.add_mesh(
            sphere_glyphs,
            color="#38BDF8",
            show_scalar_bar=False,
            reset_camera=False,
            name="streamline_particles",
        )
        self.plotter.render()
        return cloud

    def _on_particle_tick(self) -> None:
        """Timer callback advancing streamline particles smoothly."""
        self.step_particles()

    def start_particle_animation(self, *, fps: int = 60, speed: float = 1.0) -> None:
        """Start the 30/60 FPS QTimer animating spherical flow tracer particles."""
        self._particle_fps = 30 if int(fps) <= 30 else 60
        self._particle_speed = max(0.1, float(speed))
        interval_ms = max(10, round(1000.0 / self._particle_fps))
        self.particle_timer.start(interval_ms)

    def stop_particle_animation(self, *, clear_actor: bool = False) -> None:
        """Stop the streamline particle animation timer cleanly."""
        if self.particle_timer.isActive():
            self.particle_timer.stop()
        if clear_actor and self.current_particles_actor is not None and self.plotter is not None:
            self.plotter.remove_actor(self.current_particles_actor)
            self.current_particles_actor = None
            self.plotter.render()

    # ------------------------------------------------------------------ #
    # Iso-surfaces, Critère Q & opacité du solide
    # ------------------------------------------------------------------ #
    def compute_q_criterion(self) -> np.ndarray | None:
        """Compute VTK Q-criterion vortex field on mesh_volume from Velocity gradient."""
        if self.mesh_volume is None:
            return None
        if "Q_Criterion" in self.mesh_volume.point_data:
            return np.asarray(self.mesh_volume.point_data["Q_Criterion"], dtype=float)
        vec_key = (
            "Velocity"
            if "Velocity" in self.mesh_volume.point_data
            else ("U" if "U" in self.mesh_volume.point_data else None)
        )
        if vec_key is None or self.mesh_volume.n_cells == 0:
            return None

        deriv = self.mesh_volume.compute_derivative(scalars=vec_key, qcriterion=True)
        q_arr = np.asarray(deriv.point_data["qcriterion"], dtype=float)
        self.mesh_volume.point_data["Q_Criterion"] = q_arr
        self.mesh_volume.point_data["qcriterion"] = q_arr
        return q_arr

    def set_surface_opacity(self, opacity: float) -> None:
        """Set main solid model opacity between 0.0 (transparent) and 1.0 (opaque)."""
        self.surface_opacity = float(np.clip(opacity, 0.0, 1.0))
        if self.mesh_surface is not None:
            self._render_surface_actor(reset_camera=False)

    def update_isosurface(
        self,
        scalar: str = "Pressure_Coefficient",
        iso_value: float = -1.0,
        *,
        surface_opacity: float | None = None,
        cmap: str = "coolwarm",
        opacity: float = 0.75,
    ) -> pv.PolyData | None:
        """Extract and display a VTK iso-surface (Cp depression lobe or Q-criterion vortex core)."""
        import pyvista as pv

        if self.mesh_volume is None:
            return None

        if surface_opacity is not None:
            self.surface_opacity = float(np.clip(surface_opacity, 0.0, 1.0))
            if self.mesh_surface is not None:
                self._render_surface_actor(reset_camera=False)

        if self.current_isosurface_actor is not None:
            self.plotter.remove_actor(self.current_isosurface_actor)
            self.current_isosurface_actor = None

        if scalar in {"Q_Criterion", "qcriterion", "Q"}:
            self.compute_q_criterion()

        resolved = _resolve_scalar_key(scalar, self.mesh_volume)
        if resolved is None:
            return None

        iso_mesh = self.mesh_volume.contour(isosurfaces=[float(iso_value)], scalars=resolved)
        self.current_isosurface_mesh = iso_mesh
        if iso_mesh.n_cells > 0:
            iso_cmap = cmap if cmap in ALLOWED_COLORMAPS else "coolwarm"
            self.current_isosurface_actor = self.plotter.add_mesh(
                iso_mesh,
                color="#38BDF8" if resolved == "Q_Criterion" else None,
                scalars=None if resolved == "Q_Criterion" else resolved,
                cmap=iso_cmap,
                opacity=float(np.clip(opacity, 0.05, 1.0)),
                smooth_shading=True,
                show_scalar_bar=False,
                name="cfd_isosurface",
            )
        self.plotter.render()
        return cast(pv.PolyData | None, iso_mesh)

    # ------------------------------------------------------------------ #
    # Point Probe (vtkPointPicker + OSD)
    # ------------------------------------------------------------------ #
    def enable_point_probe(self, enabled: bool = True) -> None:
        """Enable or disable interactive click-to-probe mode on the 3D scene."""
        self.probe_enabled = bool(enabled)

    def _evaluate_probe_at_dataset(self, xyz: tuple[float, float, float]) -> dict[str, Any] | None:
        """Sample exact point coordinates, Cp, Mach, Pressure, and Velocity nearest to xyz."""
        import pyvista as pv

        if self.plotter is None:
            return None
        if len(xyz) != 3 or not all(np.isfinite(float(v)) for v in xyz):
            return None
        target = (
            self.mesh_surface
            if (self.mesh_surface is not None and self.mesh_surface.n_points > 0)
            else self.mesh_volume
        )
        if target is None or target.n_points == 0:
            return None

        pt_idx = int(target.find_closest_point(xyz))
        if pt_idx < 0 or pt_idx >= target.n_points:
            return None
        actual_xyz = tuple(float(v) for v in target.points[pt_idx])

        cp_val = (
            float(target.point_data["Pressure_Coefficient"][pt_idx])
            if "Pressure_Coefficient" in target.point_data
            else (float(target.point_data["Cp"][pt_idx]) if "Cp" in target.point_data else float("nan"))
        )
        mach_val = float(target.point_data["Mach"][pt_idx]) if "Mach" in target.point_data else float("nan")
        pressure_val = (
            float(target.point_data["Pressure"][pt_idx])
            if "Pressure" in target.point_data
            else (float(target.point_data["p"][pt_idx]) if "p" in target.point_data else float("nan"))
        )
        if "Velocity" in target.point_data:
            vel_vec = tuple(float(v) for v in target.point_data["Velocity"][pt_idx])
            vel_mag = float(np.linalg.norm(vel_vec)) if all(np.isfinite(v) for v in vel_vec) else float("nan")
        elif "Velocity_Magnitude" in target.point_data:
            vel_mag = float(target.point_data["Velocity_Magnitude"][pt_idx])
            vel_vec = (vel_mag, 0.0, 0.0)
        else:
            vel_vec = (float("nan"), float("nan"), float("nan"))
            vel_mag = float("nan")

        result = {
            "point_id": pt_idx,
            "xyz": actual_xyz,
            "Cp": cp_val,
            "Mach": mach_val,
            "Pressure": pressure_val,
            "Velocity": vel_vec,
            "Velocity_Magnitude": vel_mag,
        }
        self.last_probe_result = result

        bounds = target.bounds
        diag = max(0.2, float(np.linalg.norm([bounds[1] - bounds[0], bounds[3] - bounds[2], bounds[5] - bounds[4]])))
        self.current_probe_actor = self.plotter.add_mesh(
            pv.Sphere(radius=0.012 * diag, center=actual_xyz),
            color="#F43F5E",
            show_scalar_bar=False,
            name="probe_marker",
        )
        osd_text = (
            f"Sonde (X={actual_xyz[0]:.3f}, Y={actual_xyz[1]:.3f}, Z={actual_xyz[2]:.3f}) m | "
            f"Cp={cp_val:.3f} | Mach={mach_val:.4f} | "
            f"V=({vel_vec[0]:.2f}, {vel_vec[1]:.2f}, {vel_vec[2]:.2f}) m/s"
        )
        self.osd_label.setText(osd_text)
        if self.show_vtk_probe_osd:
            try:
                self.plotter.add_text(
                    osd_text,
                    position="upper_left",
                    font_size=10,
                    color="#F8FAFC" if self._dark_mode else "#0F172A",
                    name="probe_osd",
                )
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
                pass
        self.plotter.render()
        self.sig_probe_updated.emit(result)
        return result

    def probe_point(self, xyz: tuple[float, float, float]) -> dict[str, Any] | None:
        """Probe CFD fields directly at world coordinates (X, Y, Z)."""
        return self._evaluate_probe_at_dataset((float(xyz[0]), float(xyz[1]), float(xyz[2])))

    def pick_world_point(
        self,
        x_px: int,
        y_px: int,
        *,
        qt_coords: bool = False,
    ) -> tuple[float, float, float] | None:
        """Pick world 3D coordinates under screen pixel (x_px, y_px) with HiDPI scaling."""
        if self.plotter is None or self.plotter.renderer is None:
            return None
        target = (
            self.mesh_surface
            if (self.mesh_surface is not None and self.mesh_surface.n_points > 0)
            else self.mesh_volume
        )
        if target is None or target.n_points == 0:
            return None

        x_vtk = float(x_px)
        y_vtk = float(y_px)
        if qt_coords:
            interactor = getattr(self.plotter, "interactor", None)
            w_qt = max(1, int(interactor.width())) if interactor is not None else 1
            h_qt = max(1, int(interactor.height())) if interactor is not None else 1
            ren_win = getattr(self.plotter, "ren_win", None)
            win_size = ren_win.GetSize() if ren_win is not None else getattr(self.plotter, "window_size", (w_qt, h_qt))
            w_vtk = max(1, int(win_size[0])) if win_size else w_qt
            h_vtk = max(1, int(win_size[1])) if win_size else h_qt
            sx = float(w_vtk) / float(w_qt)
            sy = float(h_vtk) / float(h_qt)
            x_vtk = float(x_px) * sx
            y_vtk = float(max(0.0, float(h_vtk) - 1.0 - float(y_px) * sy))

        try:
            from vtkmodules.vtkRenderingCore import vtkCellPicker, vtkPointPicker

            cell_picker = vtkCellPicker()
            cell_picker.SetTolerance(0.015)
            hit_cell = int(cell_picker.Pick(x_vtk, y_vtk, 0.0, self.plotter.renderer))
            if hit_cell and cell_picker.GetCellId() >= 0:
                p_pos = cell_picker.GetPickPosition()
                picked = (float(p_pos[0]), float(p_pos[1]), float(p_pos[2]))
                if all(np.isfinite(v) for v in picked):
                    return picked

            pt_picker = vtkPointPicker()
            pt_picker.SetTolerance(0.03)
            hit_pt = int(pt_picker.Pick(x_vtk, y_vtk, 0.0, self.plotter.renderer))
            if hit_pt and pt_picker.GetPointId() >= 0:
                p_pos = pt_picker.GetPickPosition()
                picked = (float(p_pos[0]), float(p_pos[1]), float(p_pos[2]))
                if all(np.isfinite(v) for v in picked):
                    return picked
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
            return None
        return None

    def handle_display_click(
        self,
        x_px: int,
        y_px: int,
        *,
        qt_coords: bool = True,
    ) -> Any:
        """Dispatch a 3D viewport click to either the active pick callback or point probe."""
        if self.point_pick_callback is not None:
            picked_xyz = self.pick_world_point(x_px, y_px, qt_coords=qt_coords)
            return self.point_pick_callback(picked_xyz)
        if self.probe_enabled:
            return self.pick_display_point(x_px, y_px, qt_coords=qt_coords)
        return None

    def pick_display_point(
        self,
        x_px: int,
        y_px: int,
        *,
        qt_coords: bool = False,
    ) -> dict[str, Any] | None:
        """Pick a 3D surface/volume location from display coordinates via VTK cell/point pickers."""
        picked_xyz = self.pick_world_point(x_px, y_px, qt_coords=qt_coords)
        if picked_xyz is not None:
            return self._evaluate_probe_at_dataset(picked_xyz)
        self.osd_label.setText("Sonde : clic hors géométrie.")
        self.sig_probe_missed.emit()
        return None

    # ------------------------------------------------------------------ #
    # Capture d'écran Haute Définition (1x, 2x, 4x)
    # ------------------------------------------------------------------ #
    def capture_screenshot(
        self,
        filepath: str | Path | None = None,
        *,
        scale: int = 1,
        transparent_background: bool = True,
    ) -> np.ndarray:
        """Render and return an RGBA screenshot scaled at 1x, 2x, or 4x resolution."""
        if self.plotter is None:
            raise RuntimeError("Plotter 3D indisponible pour la capture.")
        factor = int(scale)
        if factor < 1 or factor > 4:
            raise ValueError(f"Le facteur d'échelle HD doit être compris entre 1 et 4 (reçu {scale!r}).")

        out_str: str | None = None
        if filepath is not None:
            out_path = Path(filepath)
            out_path.parent.mkdir(parents=True, exist_ok=True)
            out_str = str(out_path)

        self.plotter.render()
        img = self.plotter.screenshot(
            filename=out_str,
            transparent_background=bool(transparent_background),
            return_img=True,
            scale=factor,
        )
        return np.asarray(img)

    # ------------------------------------------------------------------ #
    # Cycle de vie Qt
    # ------------------------------------------------------------------ #
    def close_plotter(self) -> None:
        """Stop timers cleanly and close PyVistaQt / VTK render windows."""
        self.stop_particle_animation()
        if self.plotter is not None:
            interactor = getattr(self.plotter, "interactor", None)
            if interactor is not None:
                try:
                    interactor._plotter = None
                    interactor._viewport = None
                except (
                    RuntimeError,
                    ValueError,
                    TypeError,
                    AttributeError,
                    KeyError,
                    IndexError,
                    OSError,
                    ImportError,
                ):
                    pass
            try:
                self.plotter.close()
            except (RuntimeError, ValueError, AttributeError, KeyError):
                pass
            self.plotter = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release VTK resources cleanly when closing the viewport widget."""
        self.close_plotter()
        super().closeEvent(event)


class AerodynamicControlPanel(QFrame):
    """Integrated aerodynamic post-processing control toolbox bound to AerodynamicViewport3D."""

    def __init__(
        self,
        viewport: AerodynamicViewport3D | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build controls for scalar selection, slicing, streamlines, particles, Q-iso, probe, and HD export."""
        super().__init__(parent)
        self.setObjectName("AerodynamicControlPanel")
        self.setProperty("card", True)
        self._viewport: AerodynamicViewport3D | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # -- 1. Chargement VTU & Fusion Hélice --------------------------- #
        file_row = QHBoxLayout()
        self.btn_load_vtu = QPushButton("Charger résultat CFD (.vtu / dossier)", self)
        self.btn_load_vtu.setObjectName("LoadVtuButton")
        self.btn_load_vtu.clicked.connect(self._on_browse_vtu)
        file_row.addWidget(self.btn_load_vtu)
        root.addLayout(file_row)

        # -- 2. Champ scalaire & Palette --------------------------------- #
        scalar_box = QGroupBox("Champ Scalaire & Colormap", self)
        scalar_form = QFormLayout(scalar_box)

        self.combo_scalar = QComboBox(scalar_box)
        self.combo_scalar.setObjectName("ScalarFieldCombo")
        self.combo_scalar.addItems(["Pressure_Coefficient", "Mach", "|V|", "Pressure", "TKE", "y+"])
        self.combo_scalar.currentTextChanged.connect(self._on_scalar_changed)
        scalar_form.addRow("Champ :", self.combo_scalar)

        self.combo_cmap = QComboBox(scalar_box)
        self.combo_cmap.setObjectName("ColormapCombo")
        self.combo_cmap.addItems(list(ALLOWED_COLORMAPS))
        self.combo_cmap.setCurrentText("turbo")
        self.combo_cmap.currentTextChanged.connect(self._on_scalar_changed)
        scalar_form.addRow("Palette :", self.combo_cmap)

        self.chk_auto_percentile = QCheckBox("Domaine adaptatif (centiles 2 % – 98 %)", scalar_box)
        self.chk_auto_percentile.setChecked(True)
        self.chk_auto_percentile.toggled.connect(self._on_scalar_changed)
        scalar_form.addRow(self.chk_auto_percentile)

        clim_row = QHBoxLayout()
        self.spin_clim_min = QDoubleSpinBox(scalar_box)
        self.spin_clim_min.setRange(-1e7, 1e7)
        self.spin_clim_min.setValue(-1.5)
        self.spin_clim_max = QDoubleSpinBox(scalar_box)
        self.spin_clim_max.setRange(-1e7, 1e7)
        self.spin_clim_max.setValue(1.0)
        self.spin_clim_min.valueChanged.connect(self._on_scalar_changed)
        self.spin_clim_max.valueChanged.connect(self._on_scalar_changed)
        clim_row.addWidget(self.spin_clim_min)
        clim_row.addWidget(self.spin_clim_max)
        scalar_form.addRow("Bornes manuelles :", clim_row)
        root.addWidget(scalar_box)

        # -- 3. Plans de coupe (Slicing) --------------------------------- #
        slice_box = QGroupBox("Plans de Coupe Orthogonaux", self)
        slice_form = QFormLayout(slice_box)

        self.combo_slice_axis = QComboBox(slice_box)
        self.combo_slice_axis.addItems(["X", "Y", "Z", "XYZ"])
        slice_form.addRow("Axe normal :", self.combo_slice_axis)

        slider_row = QHBoxLayout()
        self.slider_slice_mm = QSlider(Qt.Orientation.Horizontal, slice_box)
        self.slider_slice_mm.setRange(-1000, 1500)
        self.slider_slice_mm.setValue(400)
        self.lbl_slice_mm = QLabel("400 mm", slice_box)
        self.slider_slice_mm.valueChanged.connect(lambda v: self.lbl_slice_mm.setText(f"{int(v)} mm"))
        slider_row.addWidget(self.slider_slice_mm)
        slider_row.addWidget(self.lbl_slice_mm)
        slice_form.addRow("Position :", slider_row)

        self.chk_slice_vectors = QCheckBox("Afficher vecteurs vitesse (Glyphes)", slice_box)
        slice_form.addRow(self.chk_slice_vectors)

        self.btn_apply_slice = QPushButton("Appliquer Coupe", slice_box)
        self.btn_apply_slice.clicked.connect(self._on_apply_slice)
        slice_form.addRow(self.btn_apply_slice)
        root.addWidget(slice_box)

        # -- 4. Streamlines & Particules 60 FPS -------------------------- #
        stream_box = QGroupBox("Streamlines RK45 & Animation Particules", self)
        stream_form = QFormLayout(stream_box)

        self.combo_seed_source = QComboBox(stream_box)
        self.combo_seed_source.addItems(["sphere", "line"])
        stream_form.addRow("Source d'injection :", self.combo_seed_source)

        self.spin_n_tubes = QSpinBox(stream_box)
        self.spin_n_tubes.setRange(20, 300)
        self.spin_n_tubes.setValue(60)
        stream_form.addRow("Nombre de tubes :", self.spin_n_tubes)

        self.spin_tube_radius_mm = QDoubleSpinBox(stream_box)
        self.spin_tube_radius_mm.setRange(0.5, 20.0)
        self.spin_tube_radius_mm.setValue(2.0)
        self.spin_tube_radius_mm.setSuffix(" mm")
        stream_form.addRow("Rayon des tubes :", self.spin_tube_radius_mm)

        stream_btns = QHBoxLayout()
        self.btn_streamlines = QPushButton("Générer Filets", stream_box)
        self.btn_streamlines.clicked.connect(self._on_generate_streamlines)
        self.btn_particles = QPushButton("Animer Particules", stream_box)
        self.btn_particles.setCheckable(True)
        self.btn_particles.toggled.connect(self._on_toggle_particles)
        stream_btns.addWidget(self.btn_streamlines)
        stream_btns.addWidget(self.btn_particles)
        stream_form.addRow(stream_btns)

        part_row = QHBoxLayout()
        self.combo_fps = QComboBox(stream_box)
        self.combo_fps.addItems(["60 FPS", "30 FPS"])
        self.spin_speed = QDoubleSpinBox(stream_box)
        self.spin_speed.setRange(0.2, 5.0)
        self.spin_speed.setValue(1.0)
        part_row.addWidget(self.combo_fps)
        part_row.addWidget(self.spin_speed)
        stream_form.addRow("Cadence & Vitesse :", part_row)
        root.addWidget(stream_box)

        # -- 5. Iso-Surfaces, Sonde & Capture HD ------------------------- #
        iso_box = QGroupBox("Iso-Surfaces, Sonde Ponctuelle & Capture HD", self)
        iso_grid = QGridLayout(iso_box)

        self.combo_iso_scalar = QComboBox(iso_box)
        self.combo_iso_scalar.addItems(["Pressure_Coefficient", "Q_Criterion"])
        self.spin_iso_val = QDoubleSpinBox(iso_box)
        self.spin_iso_val.setRange(-100000.0, 100000.0)
        self.spin_iso_val.setValue(-1.0)

        self.slider_opacity = QSlider(Qt.Orientation.Horizontal, iso_box)
        self.slider_opacity.setRange(0, 100)
        self.slider_opacity.setValue(100)
        self.slider_opacity.valueChanged.connect(self._on_opacity_changed)

        self.btn_apply_iso = QPushButton("Extraire Iso-Surface", iso_box)
        self.btn_apply_iso.clicked.connect(self._on_apply_iso)

        self.btn_probe = QPushButton("Mode Sonde Ponctuelle (Laser)", iso_box)
        self.btn_probe.setCheckable(True)
        self.btn_probe.toggled.connect(self._on_toggle_probe)

        self.combo_scale = QComboBox(iso_box)
        self.combo_scale.addItems(["1x", "2x", "4x"])
        self.btn_screenshot = QPushButton("Capture HD Transparente", iso_box)
        self.btn_screenshot.clicked.connect(self._on_capture_screenshot)

        iso_grid.addWidget(QLabel("Critère :", iso_box), 0, 0)
        iso_grid.addWidget(self.combo_iso_scalar, 0, 1)
        iso_grid.addWidget(QLabel("Seuil :", iso_box), 0, 2)
        iso_grid.addWidget(self.spin_iso_val, 0, 3)
        iso_grid.addWidget(QLabel("Opacité solide (%) :", iso_box), 1, 0)
        iso_grid.addWidget(self.slider_opacity, 1, 1, 1, 2)
        iso_grid.addWidget(self.btn_apply_iso, 1, 3)
        iso_grid.addWidget(self.btn_probe, 2, 0, 1, 2)
        iso_grid.addWidget(self.combo_scale, 2, 2)
        iso_grid.addWidget(self.btn_screenshot, 2, 3)
        root.addWidget(iso_box)

        if viewport is not None:
            self.bind_viewport(viewport)

    def bind_viewport(self, viewport: AerodynamicViewport3D) -> None:
        """Connect this control panel directly to a live AerodynamicViewport3D instance."""
        self._viewport = viewport

    def _on_browse_vtu(self) -> None:
        if self._viewport is None:
            return
        file_path, _ = QFileDialog.getOpenFileName(
            self,
            "Sélectionner un fichier CFD (.vtu / .vtk)",
            "",
            "Fichiers VTK (*.vtu *.vtk)",
        )
        if file_path:
            self._viewport.load_flow_results(file_path)

    def _on_scalar_changed(self) -> None:
        if self._viewport is None or (self._viewport.mesh_surface is None and self._viewport.mesh_volume is None):
            return
        auto = self.chk_auto_percentile.isChecked()
        self.spin_clim_min.setEnabled(not auto)
        self.spin_clim_max.setEnabled(not auto)
        manual_clim = None if auto else (float(self.spin_clim_min.value()), float(self.spin_clim_max.value()))
        self._viewport.set_scalar_field(
            self.combo_scalar.currentText(),
            cmap=self.combo_cmap.currentText(),
            auto_percentile=auto,
            clim=manual_clim,
        )

    def _on_apply_slice(self) -> None:
        if self._viewport is None:
            return
        pos_m = float(self.slider_slice_mm.value()) * 1e-3
        self._viewport.update_orthogonal_slice(
            self.combo_slice_axis.currentText(),
            pos_m,
            self.combo_scalar.currentText(),
            show_vectors=self.chk_slice_vectors.isChecked(),
        )

    def _on_generate_streamlines(self) -> None:
        if self._viewport is None or self._viewport.mesh_volume is None:
            return
        b = self._viewport._reference_scene_bounds() or self._viewport.mesh_volume.bounds
        cx = float(b[0] + 0.15 * (b[1] - b[0]))
        cy = 0.5 * float(b[2] + b[3])
        cz = 0.5 * float(b[4] + b[5])
        span = max(0.2, float(b[3] - b[2]))
        mode = self.combo_seed_source.currentText()
        seed = (cx, float(b[2] + 0.1 * span) if mode == "line" else cy, cz)
        line_end = (cx, float(b[3] - 0.1 * span), cz) if mode == "line" else None
        self._viewport.generate_streamlines(
            seed_point=seed,
            radius=0.25 * span,
            n_points=int(self.spin_n_tubes.value()),
            tube_radius=float(self.spin_tube_radius_mm.value()) * 1e-3,
            source_mode=mode,
            line_end=line_end,
        )

    def _on_toggle_particles(self, checked: bool) -> None:
        if self._viewport is None:
            return
        if checked:
            fps = 30 if "30" in self.combo_fps.currentText() else 60
            self._viewport.start_particle_animation(fps=fps, speed=float(self.spin_speed.value()))
        else:
            self._viewport.stop_particle_animation(clear_actor=True)

    def _on_opacity_changed(self, value: int) -> None:
        if self._viewport is not None:
            self._viewport.set_surface_opacity(float(value) / 100.0)

    def _on_apply_iso(self) -> None:
        if self._viewport is None:
            return
        self._viewport.update_isosurface(
            self.combo_iso_scalar.currentText(),
            float(self.spin_iso_val.value()),
            surface_opacity=float(self.slider_opacity.value()) / 100.0,
        )

    def _on_toggle_probe(self, checked: bool) -> None:
        if self._viewport is not None:
            self._viewport.enable_point_probe(checked)

    def _on_capture_screenshot(self) -> None:
        if self._viewport is None:
            return
        scale = int(self.combo_scale.currentText().rstrip("x"))
        out_path, _ = QFileDialog.getSaveFileName(
            self,
            "Enregistrer la capture 3D HD",
            "capture_cfd_hd.png",
            "Image PNG (*.png)",
        )
        if out_path:
            self._viewport.capture_screenshot(out_path, scale=scale, transparent_background=True)


# Rétrocompatibilité avec la Sous-Étape 3
Viewport3DWidget = AerodynamicViewport3D

__all__ = [
    "ALLOWED_CAMERA_PRESETS",
    "ALLOWED_COLORMAPS",
    "ALLOWED_SCALAR_FIELDS",
    "AerodynamicControlPanel",
    "AerodynamicViewport3D",
    "Viewport3DWidget",
    "compute_scalar_clim",
    "is_headless_qt",
]
