"""Viewport 3D omniprésent style Blender 4.x : modes d'ombrage, T/N-Panels, Gizmo, HUD & Pie Menu."""
from __future__ import annotations

import copy
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyvista as pv
from PySide6.QtCore import QEvent, QObject, QPoint, QPointF, Qt, Signal
from PySide6.QtGui import (
    QCloseEvent,
    QColor,
    QCursor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig, decode, default_vector, keys_for, planform
from droneopt.desktop.theme_blender import blender_icon
from droneopt.desktop.viewport_3d import AerodynamicViewport3D
from droneopt.desktop.widgets import (
    BlenderDragSlider,
    CollapsibleSection,
    HudOverlayWidget,
    PieMenuOverlay,
)
from droneopt.service import build_fast_aircraft_preview_mesh, compute_mass_and_cg

SHADING_MODES: tuple[str, ...] = ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics")
_SHADING_ALIASES: dict[str, str] = {
    "wireframe": "Wireframe",
    "solid": "Solid Clay",
    "solid clay": "Solid Clay",
    "clay": "Solid Clay",
    "xray": "X-Ray",
    "x-ray": "X-Ray",
    "cfd": "CFD Physics",
    "cfd physics": "CFD Physics",
}

CFD_SCALAR_FIELDS: tuple[str, ...] = ("Cp", "Pressure_Coefficient", "Mach", "Velocity_Magnitude", "Pressure", "y+")
_CFD_FIELD_SPECS: dict[str, tuple[str, str, tuple[float, float]]] = {
    "cp": ("Pressure_Coefficient", "Cp [-]", (-1.20, 0.60)),
    "pressure_coefficient": ("Pressure_Coefficient", "Cp [-]", (-1.20, 0.60)),
    "mach": ("Mach", "Mach [-]", (0.00, 0.12)),
    "velocity_magnitude": ("Velocity_Magnitude", "|V| [m/s]", (0.00, 30.00)),
    "|v|": ("Velocity_Magnitude", "|V| [m/s]", (0.00, 30.00)),
    "velocity": ("Velocity_Magnitude", "|V| [m/s]", (0.00, 30.00)),
    "pressure": ("Pressure", "Pression [Pa]", (98000.0, 102000.0)),
    "p": ("Pressure", "Pression [Pa]", (98000.0, 102000.0)),
    "y+": ("Y_Plus", "y+ [-]", (0.00, 2.00)),
    "y_plus": ("Y_Plus", "y+ [-]", (0.00, 2.00)),
}

_AXIS_ALIASES: dict[str, str] = {
    "+x": "+X",
    "x": "+X",
    "right": "+X",
    "-x": "-X",
    "left": "-X",
    "+y": "+Y",
    "y": "+Y",
    "front": "+Y",
    "-y": "-Y",
    "back": "-Y",
    "rear": "-Y",
    "+z": "+Z",
    "z": "+Z",
    "top": "+Z",
    "-z": "-Z",
    "bottom": "-Z",
}

_METRIC_KEYS: tuple[str, ...] = (
    "CL",
    "cl",
    "CL_cruise",
    "cl_cruise",
    "CD",
    "cd",
    "CD_cruise",
    "CD_total",
    "cd_total",
    "L/D",
    "ld",
    "LD",
    "L_D",
    "finesse",
    "best_ld",
    "SM",
    "sm",
    "static_margin_pct",
    "m_tot",
    "m_total",
    "mass",
    "mass_kg",
    "total_mass_kg",
    "S",
    "area",
    "area_m2",
    "s_ref",
)


def _to_finite(value: Any) -> float | None:
    """Convert raw numeric value to finite float or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


def _focal_mm_to_fov_deg(focal_mm: float, sensor_height_mm: float = 24.0) -> float:
    """Convert 35 mm equivalent focal length (mm) to vertical camera FOV (degrees)."""
    f = max(8.0, float(focal_mm))
    fov = 2.0 * math.degrees(math.atan(sensor_height_mm / (2.0 * f)))
    return float(np.clip(fov, 10.0, 75.0))


def _fov_deg_to_focal_mm(fov_deg: float, sensor_height_mm: float = 24.0) -> float:
    """Convert vertical camera FOV (degrees) to 35 mm equivalent focal length (mm)."""
    half_rad = math.radians(float(np.clip(fov_deg, 5.0, 120.0)) * 0.5)
    focal = sensor_height_mm / max(1e-6, 2.0 * math.tan(half_rad))
    return float(np.clip(focal, 18.0, 135.0))


class OrientationGizmoWidget(QWidget):
    """Interactive top-right 3D axis trihedron (+X/-X, +Y/-Y, +Z/-Z) aligning camera views."""

    axisClicked = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("OrientationGizmoWidget")
        self.setFixedSize(96, 96)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self._hovered_view: str | None = None
        # (axis_key, label, projected_pt, color, depth, is_positive)
        self._axis_targets: list[tuple[str, str, QPointF, QColor, float, bool]] = []
        self._camera_dir: tuple[float, float, float] = (-0.577, -0.577, -0.577)
        self._recompute_projected_axes()

    @property
    def axis_names(self) -> tuple[str, ...]:
        """Return all 6 clickable orientation axis identifiers."""
        return ("+X", "-X", "+Y", "-Y", "+Z", "-Z")

    def axis_target_point(self, axis: str) -> QPointF | None:
        """Return the projected widget coordinates for a given axis key (e.g. '+X', '-Z')."""
        norm = _AXIS_ALIASES.get(str(axis).strip().lower())
        if norm is None:
            return None
        for axis_key, _lbl, pt, _col, _depth, _is_pos in self._axis_targets:
            if axis_key == norm:
                return QPointF(pt)
        return None

    def set_camera_direction(self, direction: Sequence[float]) -> None:
        """Update gizmo orientation from the active 3D camera direction vector."""
        if len(direction) != 3:
            return
        dx, dy, dz = (float(direction[0]), float(direction[1]), float(direction[2]))
        norm = math.hypot(dx, math.hypot(dy, dz))
        if norm > 1e-9:
            self._camera_dir = (dx / norm, dy / norm, dz / norm)
            self._recompute_projected_axes()
            self.update()

    def _recompute_projected_axes(self) -> None:
        cx, cy = 48.0, 48.0
        radius = 30.0
        # Orthonormal camera basis from view direction (fwd points from camera -> target)
        fwd = np.array(self._camera_dir, dtype=float)
        world_up = np.array([0.0, 0.0, 1.0], dtype=float)
        right = np.cross(fwd, world_up)
        r_norm = float(np.linalg.norm(right))
        if r_norm < 1e-6:
            right = np.array([0.0, 1.0, 0.0], dtype=float)
        else:
            right = right / r_norm
        up = np.cross(right, fwd)
        up_norm = float(np.linalg.norm(up))
        if up_norm > 1e-6:
            up = up / up_norm
        else:
            up = np.array([1.0, 0.0, 0.0], dtype=float)

        specs = (
            ("+X", "+X", np.array([1.0, 0.0, 0.0]), QColor("#E05252"), True),
            ("-X", "-X", np.array([-1.0, 0.0, 0.0]), QColor("#E05252"), False),
            ("+Y", "+Y", np.array([0.0, 1.0, 0.0]), QColor("#6BBF4E"), True),
            ("-Y", "-Y", np.array([0.0, -1.0, 0.0]), QColor("#6BBF4E"), False),
            ("+Z", "+Z", np.array([0.0, 0.0, 1.0]), QColor("#4C8EDA"), True),
            ("-Z", "-Z", np.array([0.0, 0.0, -1.0]), QColor("#4C8EDA"), False),
        )
        targets: list[tuple[str, str, QPointF, QColor, float, bool]] = []
        for axis_key, label, vec, col, is_pos in specs:
            px = cx + float(np.dot(vec, right)) * radius
            py = cy - float(np.dot(vec, up)) * radius
            # Smaller dot(vec, fwd) means closer to the camera
            depth = float(np.dot(vec, fwd))
            targets.append((axis_key, label, QPointF(px, py), col, depth, is_pos))
        # Draw back-to-front so frontmost axes render on top and pick first
        targets.sort(key=lambda item: item[4], reverse=True)
        self._axis_targets = targets

    def _pick_axis_at(self, pos: QPointF) -> str | None:
        # Check front-to-back
        for axis_key, _lbl, pt, _col, _depth, _is_pos in reversed(self._axis_targets):
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 11.0:
                return axis_key
        return None

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        hit = self._pick_axis_at(event.position())
        if hit != self._hovered_view:
            self._hovered_view = hit
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._pick_axis_at(event.position())
            if hit is not None:
                self.axisClicked.emit(hit)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        center = QPointF(48.0, 48.0)
        painter.setBrush(QColor(24, 24, 24, 150))
        painter.setPen(QPen(QColor(65, 65, 65, 160), 1))
        painter.drawEllipse(center, 42.0, 42.0)

        painter.setFont(QFont("Inter", 7, QFont.Weight.Bold))
        for axis_key, label, pt, col, _depth, is_pos in self._axis_targets:
            is_hov = axis_key == self._hovered_view
            if is_pos:
                painter.setPen(QPen(col, 2.0))
                painter.drawLine(center, pt)
                r_node = 9.0 if is_hov else 7.5
                painter.setBrush(col)
                painter.setPen(QPen(QColor("#FFFFFF") if is_hov else col, 1.2))
                painter.drawEllipse(pt, r_node, r_node)
                painter.setPen(QColor("#111111"))
                painter.drawText(QPointF(pt.x() - 3.5, pt.y() + 3.0), label[1:])
            else:
                r_node = 8.5 if is_hov else 6.0
                fill_col = QColor(col.red(), col.green(), col.blue(), 190 if is_hov else 75)
                painter.setBrush(fill_col)
                painter.setPen(QPen(QColor("#FFFFFF") if is_hov else col, 1.2))
                painter.drawEllipse(pt, r_node, r_node)
                if is_hov:
                    painter.setPen(QColor("#FFFFFF"))
                    painter.drawText(QPointF(pt.x() - 5.5, pt.y() + 3.0), label)


class _ViewportShortcutFilter(QObject):
    """Intercept keyboard shortcuts T, N, Z and Numpad camera keys on the 3D interactor."""

    def __init__(self, studio: AerodynamicViewportStudio) -> None:
        super().__init__(studio)
        self._studio = studio

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if self._studio._handle_shortcut_key(event):
                return True
        elif event.type() == QEvent.Type.KeyRelease and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key.Key_Z and not event.isAutoRepeat() and self._studio.pie_menu.isVisible():
                self._studio.pie_menu.keyReleaseEvent(event)
                return True
        return super().eventFilter(watched, event)


def _synthesize_preview_cp(mesh: pv.PolyData) -> np.ndarray:
    """Compute smooth chordwise preview Cp field when no external SU2 VTU is loaded."""
    if mesh.n_points == 0:
        return np.empty(0, dtype=float)
    pts = np.asarray(mesh.points, dtype=float)
    x_min, x_max = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
    span_x = max(1e-4, x_max - x_min)
    xi = (pts[:, 0] - x_min) / span_x
    z_sign = np.where(pts[:, 2] >= 0.0, -1.0, 0.35)
    cp = z_sign * (1.25 * np.exp(-3.2 * xi)) + 0.25 * (xi - 0.3)
    return np.asarray(cp, dtype=float)


def _populate_preview_cfd_fields(mesh: pv.PolyData, v_cruise: float = 18.0) -> None:
    """Populate preview SU2-compatible fields (Cp, Mach, |V|, Velocity, y+) when absent."""
    if mesh.n_points == 0:
        return
    if "Pressure_Coefficient" not in mesh.point_data:
        if "Cp" in mesh.point_data:
            cp_arr = np.asarray(mesh.point_data["Cp"], dtype=float)
            mesh.point_data["Pressure_Coefficient"] = cp_arr
        else:
            cp_arr = _synthesize_preview_cp(mesh)
            mesh.point_data["Pressure_Coefficient"] = cp_arr
            mesh.point_data["Cp"] = cp_arr
    else:
        cp_arr = np.asarray(mesh.point_data["Pressure_Coefficient"], dtype=float)
        if "Cp" not in mesh.point_data:
            mesh.point_data["Cp"] = cp_arr

    v_inf = max(5.0, float(v_cruise))
    vel_mag = (
        np.asarray(mesh.point_data["Velocity_Magnitude"], dtype=float)
        if "Velocity_Magnitude" in mesh.point_data
        else (
            np.asarray(mesh.point_data["U_mag"], dtype=float)
            if "U_mag" in mesh.point_data
            else v_inf * np.sqrt(np.clip(1.0 - cp_arr, 0.08, 2.5))
        )
    )
    if "Velocity_Magnitude" not in mesh.point_data:
        mesh.point_data["Velocity_Magnitude"] = vel_mag
        mesh.point_data["|V|"] = vel_mag
    if "Velocity" not in mesh.point_data:
        vel_vec = np.column_stack(
            [vel_mag, np.zeros_like(vel_mag), -0.05 * vel_mag * cp_arr]
        )
        mesh.point_data["Velocity"] = vel_vec
    if "Mach" not in mesh.point_data:
        mesh.point_data["Mach"] = vel_mag / 340.3
    if "Y_Plus" not in mesh.point_data:
        pts = np.asarray(mesh.points, dtype=float)
        x_min, x_max = float(np.min(pts[:, 0])), float(np.max(pts[:, 0]))
        xi = (pts[:, 0] - x_min) / max(1e-4, x_max - x_min)
        yplus = 0.60 + 0.85 * xi
        mesh.point_data["Y_Plus"] = yplus
        mesh.point_data["y+"] = yplus


class AerodynamicViewportStudio(QWidget):
    """Central Blender-style 3D Studio Viewport with 4 shading modes, T/N-Panels, HUD, and Pie Menu."""

    shadingModeChanged = Signal(str)
    toolChanged = Signal(str)
    viewAligned = Signal(str)
    probePointSelected = Signal(dict)
    probeSampled = Signal(dict)
    rulerMeasured = Signal(float)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
        *,
        dark_mode: bool = True,
    ) -> None:
        """Build the unified 3D studio viewport, overlays, contextual panels, and shortcut wiring."""
        super().__init__(parent)
        self.setObjectName("Viewport3DStudio")
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self._dark_mode = bool(dark_mode)

        self._job: JobConfig = copy.deepcopy(job) if job is not None else JobConfig()
        self._current_vector: list[float] = [float(v) for v in self._job.start()]
        self._shading_mode: str = "Solid Clay"
        self._active_tool: str = "select"
        self._active_cfd_field: str = "Pressure_Coefficient"
        self._last_ruler_point: tuple[float, float, float] | None = None
        self.last_probe_result: dict[str, Any] | None = None
        self._syncing_camera_sliders: bool = False

        self.main_surface_actor: Any = None
        self.internal_spars_actor: Any = None
        self.internal_servos_actor: Any = None
        self.internal_battery_actor: Any = None
        self.internal_motor_actor: Any = None
        self.internal_structure_actors: list[Any] = []
        self.cg_actor: Any = None
        self.cg_band_actor: Any = None
        self.np_actor: Any = None
        self.cg_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.np_position: tuple[float, float, float] = (0.0, 0.0, 0.0)
        self.propeller_actor: Any = None
        self.vlm_mesh_actor: Any = None
        self.last_cfd_info: dict[str, Any] | None = None
        self.last_cfd_path: str | None = None
        self.studio_lights: list[Any] = []

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # -- T-Panel gauche (42 px, bascule touche T) -------------------- #
        self._build_t_panel()
        root.addWidget(self.t_panel)

        # -- Canvas 3D central (PyVistaQt / Offscreen) ------------------- #
        self.viewport_host = QWidget(self)
        host_layout = QVBoxLayout(self.viewport_host)
        host_layout.setContentsMargins(0, 0, 0, 0)
        host_layout.setSpacing(0)

        self.viewport_3d = AerodynamicViewport3D(self.viewport_host, dark_mode=self._dark_mode)
        self.viewport_3d.camera_bar.hide()
        self.viewport_3d.osd_label.hide()
        host_layout.addWidget(self.viewport_3d)
        root.addWidget(self.viewport_host, stretch=1)

        self.plotter = self.viewport_3d.plotter
        self.interactor = self.plotter.interactor if self.plotter is not None else None
        self.viewport_3d.sig_probe_updated.connect(self._on_probe_updated)

        # -- N-Panel droit (220 px, bascule touche N) -------------------- #
        self._build_n_panel()
        root.addWidget(self.n_panel)

        # -- Overlays flottants sur le canvas 3D ------------------------- #
        self.hud_overlay = HudOverlayWidget(self.viewport_host)
        self.gizmo = OrientationGizmoWidget(self.viewport_host)
        self.gizmo.axisClicked.connect(self.align_view)

        self.pie_menu = PieMenuOverlay(self)
        self.pie_menu.modeSelected.connect(self.set_shading_mode)

        self._shortcut_filter = _ViewportShortcutFilter(self)
        if self.interactor is not None:
            self.interactor.installEventFilter(self._shortcut_filter)

        self.set_job_config(self._job)
        self._reposition_overlays()

    @property
    def shading_mode(self) -> str:
        """Return active studio shading mode name."""
        return self._shading_mode

    @property
    def active_tool(self) -> str:
        """Return active T-Panel tool identifier."""
        return self._active_tool

    @property
    def active_cfd_field(self) -> str:
        """Return active SU2 scalar field array name for CFD Physics mode."""
        return self._active_cfd_field

    @property
    def job_config(self) -> JobConfig:
        """Return active JobConfig displayed in the viewport."""
        return self._job

    def _build_t_panel(self) -> None:
        self.t_panel = QFrame(self)
        self.t_panel.setObjectName("BlenderTPanel")
        self.t_panel.setFixedWidth(42)
        self.t_panel.setStyleSheet(
            "QFrame#BlenderTPanel { background-color: #242424; border-right: 1px solid #222222; }"
        )
        t_layout = QVBoxLayout(self.t_panel)
        t_layout.setContentsMargins(4, 8, 4, 8)
        t_layout.setSpacing(6)

        self.tool_group = QButtonGroup(self.t_panel)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QPushButton] = {}

        tool_specs = (
            ("select", "Sélection / Orbite Caméra", "fa5s.mouse-pointer"),
            ("probe", "Sonde Ponctuelle (Cp & Couche limite δ)", "fa5s.crosshairs"),
            ("slice", "Plan de Coupe Dynamique X/Y/Z", "fa5s.cut"),
            ("streamlines", "Peigne d'Injection de Lignes de Courant", "fa5s.wind"),
            ("ruler", "Règle Métrique 3D", "fa5s.ruler"),
        )
        for key, tip, icon_name in tool_specs:
            btn = QPushButton(self.t_panel)
            btn.setObjectName(f"TPanelBtn_{key}")
            btn.setCheckable(True)
            btn.setFixedSize(32, 32)
            btn.setToolTip(tip)
            ico = blender_icon(icon_name, "#E6E6E6")
            if not ico.isNull():
                btn.setIcon(ico)
            else:
                btn.setText(key[:1].upper())
            btn.setStyleSheet(
                "QPushButton { background-color: #303030; border: 1px solid #222222; border-radius: 4px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _c=False, k=key: self.set_active_tool(k))
            self.tool_group.addButton(btn)
            t_layout.addWidget(btn)
            self.tool_buttons[key] = btn

        self.tool_buttons["select"].setChecked(True)
        t_layout.addStretch(1)

    def _build_n_panel(self) -> None:
        self.n_panel = QFrame(self)
        self.n_panel.setObjectName("BlenderNPanel")
        self.n_panel.setFixedWidth(220)
        self.n_panel.setStyleSheet(
            "QFrame#BlenderNPanel { background-color: #2A2A2A; border-left: 1px solid #222222; }"
        )
        n_layout = QVBoxLayout(self.n_panel)
        n_layout.setContentsMargins(6, 6, 6, 6)
        n_layout.setSpacing(6)

        hdr = QLabel("N-Panel — Propriétés Vue", self.n_panel)
        hdr.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 11px;")
        n_layout.addWidget(hdr)

        # Caméra & Focale
        sec_cam = CollapsibleSection("Caméra & Projection", expanded=True, parent=self.n_panel)
        self.slider_focal_mm = BlenderDragSlider("Focale", 45.0, 18.0, 135.0, step=1.0, unit="mm", decimals=0)
        self.slider_fov_deg = BlenderDragSlider("Angle FOV", 30.0, 10.0, 75.0, step=1.0, unit="°", decimals=0)
        self.slider_focal_mm.valueChanged.connect(self._on_focal_changed)
        self.slider_fov_deg.valueChanged.connect(self._on_fov_changed)
        self.lbl_cam_matrix = QLabel("Dir: (-0.58, -0.58, -0.58)", sec_cam.content_widget)
        self.lbl_cam_matrix.setStyleSheet("color: #9E9E9E; font-size: 10px;")
        self.lbl_cam_matrix.setWordWrap(True)
        sec_cam.add_widget(self.slider_focal_mm)
        sec_cam.add_widget(self.slider_fov_deg)
        sec_cam.add_widget(self.lbl_cam_matrix)
        n_layout.addWidget(sec_cam)

        # Plan de coupe actif
        sec_clip = CollapsibleSection("Plan de Coupe Actif", expanded=True, parent=self.n_panel)
        self.combo_clip_axis = QComboBox(sec_clip.content_widget)
        self.combo_clip_axis.addItems(["X", "Y", "Z"])
        self.combo_clip_axis.currentTextChanged.connect(self._on_clip_axis_changed)
        self.slider_clip_pos = BlenderDragSlider("Position", 0.20, -1.50, 2.00, step=0.02, unit="m")
        self.slider_clip_pos.valueChanged.connect(self._on_clip_slider_changed)
        sec_clip.add_widget(self.combo_clip_axis)
        sec_clip.add_widget(self.slider_clip_pos)
        n_layout.addWidget(sec_clip)

        # Saturation Colormap CFD
        sec_cmap = CollapsibleSection("Saturation Colormap CFD", expanded=True, parent=self.n_panel)
        self.combo_scalar_field = QComboBox(sec_cmap.content_widget)
        self.combo_scalar_field.addItems(list(CFD_SCALAR_FIELDS))
        self.combo_scalar_field.currentTextChanged.connect(self._on_scalar_field_changed)
        self.combo_cmap = QComboBox(sec_cmap.content_widget)
        self.combo_cmap.addItems(["viridis", "turbo", "coolwarm", "jet"])
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_changed)
        self.slider_clim_min = BlenderDragSlider("Min", -1.20, -5.0, 20.0, step=0.05, unit="")
        self.slider_clim_max = BlenderDragSlider("Max", 0.60, -2.0, 40.0, step=0.05, unit="")
        self.slider_clim_min.valueChanged.connect(self._on_clim_changed)
        self.slider_clim_max.valueChanged.connect(self._on_clim_changed)
        sec_cmap.add_widget(self.combo_scalar_field)
        sec_cmap.add_widget(self.combo_cmap)
        sec_cmap.add_widget(self.slider_clim_min)
        sec_cmap.add_widget(self.slider_clim_max)
        n_layout.addWidget(sec_cmap)

        n_layout.addStretch(1)

    def _apply_studio_chrome(self) -> None:
        """Apply Blender 4.x studio gradient (#1D1D1D -> #2B2B2B), grid (#3A3A3A), and 3-point lighting."""
        if self.plotter is None:
            return
        if self._dark_mode:
            self.plotter.set_background("#1D1D1D", top="#2B2B2B")
        else:
            self.plotter.set_background("#D6DBE2", top="#EDF0F5")

        try:
            self.plotter.add_axes(interactive=not self.viewport_3d.is_offscreen)
        except Exception:  # noqa: BLE001
            pass
        try:
            self.plotter.show_grid(color="#3A3A3A")
        except Exception:  # noqa: BLE001
            pass

        # Éclairage studio 3 points (Key frontal fort, Fill latéral doux, Rim rétro-rasant)
        try:
            if hasattr(self.plotter, "remove_all_lights"):
                self.plotter.remove_all_lights()
            key_light = pv.Light(position=(2.5, -2.5, 3.0), focal_point=(0.2, 0.0, 0.0), intensity=0.95)
            fill_light = pv.Light(position=(-2.0, 2.5, 1.2), focal_point=(0.2, 0.0, 0.0), intensity=0.45)
            rim_light = pv.Light(position=(-2.5, 0.0, -2.0), focal_point=(0.2, 0.0, 0.0), intensity=0.55)
            self.studio_lights = [key_light, fill_light, rim_light]
            for light in self.studio_lights:
                self.plotter.add_light(light)
        except Exception:  # noqa: BLE001
            pass

    def _build_internal_structure_meshes(self, design: Any, pf: Any) -> dict[str, pv.PolyData]:
        """Construct X-Ray internal structure meshes: carbon spars, aileron servos, battery, motor."""
        del design
        y_arr = np.asarray(pf.y, dtype=float)
        x_le_arr = np.asarray(pf.x_le, dtype=float)
        c_arr = np.asarray(pf.c, dtype=float)
        half_span = max(0.2, float(y_arr[-1]))
        c0 = float(c_arr[0])
        x0 = float(x_le_arr[0])

        # 1. Longerons carbone principal (25% corde) et secondaire (65% corde)
        spar_parts: list[pv.PolyData] = []
        for frac, radius in ((0.25, 0.006), (0.65, 0.004)):
            pts_pos = np.column_stack([x_le_arr + frac * c_arr, y_arr, np.zeros_like(y_arr)])
            pts_neg = np.column_stack(
                [x_le_arr[:0:-1] + frac * c_arr[:0:-1], -y_arr[:0:-1], np.zeros_like(y_arr[:0:-1])]
            )
            full_pts = np.vstack([pts_neg, pts_pos])
            if len(full_pts) >= 2:
                line = pv.lines_from_points(full_pts)
                spar_parts.append(line.tube(radius=radius, n_sides=10).triangulate())
        spars_mesh = pv.merge(spar_parts, merge_points=False).extract_surface(algorithm="dataset_surface")

        # 2. Servos d'ailerons gauche / droit (~45 % demi-envergure, ~68 % corde locale)
        y_servo = 0.45 * half_span
        x_le_s = float(np.interp(y_servo, y_arr, x_le_arr))
        c_s = float(np.interp(y_servo, y_arr, c_arr))
        x_servo = x_le_s + 0.68 * c_s
        servo_parts = [
            pv.Box(
                bounds=(x_servo - 0.012, x_servo + 0.012, sy - 0.016, sy + 0.016, -0.007, 0.007)
            ).triangulate()
            for sy in (-y_servo, y_servo)
        ]
        servos_mesh = pv.merge(servo_parts, merge_points=False).extract_surface(algorithm="dataset_surface")

        # 3. Batterie LiPo centrale dans la baie avant/centrale
        battery_mesh = pv.Box(
            bounds=(
                x0 + 0.10 * c0,
                x0 + 0.50 * c0,
                -0.032,
                0.032,
                -0.015,
                0.015,
            )
        ).triangulate()

        # 4. Moteur de propulsion arrière au bord de fuite emplanture
        motor_mesh = pv.Cylinder(
            center=(x0 + c0 - 0.010, 0.0, 0.0),
            direction=(1.0, 0.0, 0.0),
            radius=0.015,
            height=0.036,
            resolution=16,
        ).triangulate()

        return {
            "spars": spars_mesh,
            "servos": servos_mesh,
            "battery": battery_mesh,
            "motor": motor_mesh,
        }

    def _build_internal_spars_polydata(self, design: Any, pf: Any) -> pv.PolyData:
        """Construct merged internal carbon spars, servos, battery, and propulsion motor polydata."""
        parts = list(self._build_internal_structure_meshes(design, pf).values())
        return pv.merge(parts, merge_points=False).extract_surface(algorithm="dataset_surface")

    def set_job_config(
        self,
        job: JobConfig,
        metrics: Mapping[str, Any] | None = None,
        *,
        reset_camera: bool = True,
    ) -> None:
        """Rebuild the 3D scene and HUD from an updated JobConfig."""
        self._job = copy.deepcopy(job)
        self._current_vector = [float(v) for v in self._job.start()]
        self._rebuild_from_design_vector(self._current_vector, metrics=metrics, reset_camera=reset_camera)

    def update_from_vector(
        self,
        vector: Sequence[float],
        job: JobConfig | None = None,
        metrics: Mapping[str, Any] | None = None,
    ) -> None:
        """Reconstruct 3D geometry live from a candidate parameter vector (Pareto hover / morphing)."""
        if job is not None:
            self._job = copy.deepcopy(job)
        keys = keys_for(self._job.param_mode)
        vec = [float(v) for v in vector]
        if len(vec) == len(keys):
            for k, val in zip(keys, vec):
                lo, hi, _, fr = self._job.bounds_for(k)
                self._job.bounds[k] = [min(lo, val), max(hi, val), val, fr]
            self._current_vector = vec
        self._rebuild_from_design_vector(self._current_vector, metrics=metrics, reset_camera=False)

    def update_hud_metrics(self, metrics: Mapping[str, Any]) -> None:
        """Update top-left HUD overlay metrics (b/span, S/area, m_tot/mass, SM, CL, CD, L/D)."""
        self.hud_overlay.update_telemetry(metrics)

    def _extract_candidate_vector(self, params: Mapping[str, Any]) -> list[float]:
        """Resolve a valid design vector from a candidate params dict (vector or flat keys)."""
        mode = self._job.param_mode
        keys = keys_for(mode)

        # 1. Explicit DNA vector in params["x"] or params["vector"]
        raw_x = params.get("x", params.get("vector"))
        if isinstance(raw_x, (list, tuple, np.ndarray)):
            if len(raw_x) == len(keys):
                return [float(v) for v in raw_x]
            if len(raw_x) == len(keys_for("smooth")):
                self._job.set_param_mode("smooth")
                return [float(v) for v in raw_x]
            if len(raw_x) == len(keys_for("legacy")):
                self._job.set_param_mode("legacy")
                return [float(v) for v in raw_x]

        # 2. Nested params / design dictionary fallback
        source: dict[str, Any] = dict(params)
        for nested_key in ("params", "design"):
            nested = params.get(nested_key)
            if isinstance(nested, Mapping):
                for k, v in nested.items():
                    source.setdefault(k, v)

        # 3. Start from current vector (or defaults) and apply flat parameter aliases
        vec = (
            list(self._current_vector)
            if len(self._current_vector) == len(keys)
            else [float(v) for v in default_vector(mode)]
        )
        key_idx = {k: i for i, k in enumerate(keys)}

        alias_map: dict[str, tuple[str, ...]] = {
            "span": ("span", "span_m", "b"),
            "c0": ("c0", "chord_root", "root_chord", "c_root"),
            "r1": ("r1",),
            "r2": ("r2",),
            "r3": ("r3",),
            "r4": ("r4",),
            "sweep_inner": ("sweep_inner", "sweep", "sweep_deg"),
            "sweep_outer": ("sweep_outer", "sweep", "sweep_deg"),
            "tw_tip": ("tw_tip", "twist_tip", "twist"),
            "camber": ("camber",),
            "reflex": ("reflex",),
        }
        for key in keys:
            aliases = alias_map.get(key, (key,))
            for alias in aliases:
                val = _to_finite(source.get(alias))
                if val is not None:
                    vec[key_idx[key]] = val
                    break

        # Optional uniform taper ratio from chord_tip / c_tip in smooth mode
        if mode == "smooth" and not any(k in source for k in ("r1", "r2", "r3", "r4")):
            c_tip = _to_finite(source.get("chord_tip", source.get("c_tip")))
            if c_tip is not None and c_tip > 0.0 and vec[key_idx["c0"]] > 0.0:
                ratio = float(np.clip((c_tip / vec[key_idx["c0"]]) ** 0.25, 0.65, 1.0))
                for rk in ("r1", "r2", "r3", "r4"):
                    vec[key_idx[rk]] = ratio

        # Enforce decode() domain guardrails so partial dicts never fail
        vec[key_idx["span"]] = max(0.20, vec[key_idx["span"]])
        if "c0" in key_idx:
            vec[key_idx["c0"]] = max(0.05, vec[key_idx["c0"]])
        for rk in ("r1", "r2", "r3", "r4"):
            if rk in key_idx:
                vec[key_idx[rk]] = float(np.clip(vec[key_idx[rk]], 0.65, 1.0))
        for sk in ("sweep_inner", "sweep_outer", "sw1", "sw2", "sw3", "sw4"):
            if sk in key_idx:
                vec[key_idx[sk]] = float(np.clip(vec[key_idx[sk]], -80.0, 80.0))
        for tk in ("tw_tip", "tw1", "tw2", "tw3", "tw4"):
            if tk in key_idx:
                vec[key_idx[tk]] = float(np.clip(vec[key_idx[tk]], -45.0, 45.0))
        if "camber" in key_idx:
            vec[key_idx["camber"]] = float(np.clip(vec[key_idx["camber"]], 0.0, 10.0))
        if "reflex" in key_idx:
            vec[key_idx["reflex"]] = float(np.clip(vec[key_idx["reflex"]], 0.0, 10.0))

        return vec

    def load_candidate_geometry(self, params: Mapping[str, Any]) -> None:
        """Load/rebuild 3D aircraft geometry and refresh HUD metrics from a candidate params dict."""
        if not isinstance(params, Mapping):
            raise TypeError(f"params doit être un Mapping/dict, reçu {type(params).__name__}")
        vec = self._extract_candidate_vector(params)
        extra_metrics = {
            k: params[k]
            for k in _METRIC_KEYS
            if k in params and _to_finite(params[k]) is not None
        }
        self.update_from_vector(vec, metrics=extra_metrics or None)

    def _rebuild_from_design_vector(
        self,
        vector: Sequence[float],
        *,
        metrics: Mapping[str, Any] | None = None,
        reset_camera: bool = False,
    ) -> None:
        if self.plotter is None:
            return
        vec = np.asarray(vector, dtype=float)
        design = decode(vec, self._job.param_mode)
        pf = planform(design)
        mb = compute_mass_and_cg(
            pf,
            self._job.fins,
            self._job.mission,
            propeller=self._job.propeller,
        )
        x_np_est = float(pf.x_mac_le + 0.25 * pf.mac)
        sm_est = float((x_np_est - mb.x_cg) / max(pf.mac, 1e-6) * 100.0)

        mesh = build_fast_aircraft_preview_mesh(
            design,
            mission=self._job.mission,
            winglets=self._job.winglets,
            fins=self._job.fins,
            propeller=self._job.propeller,
        )
        _populate_preview_cfd_fields(mesh, v_cruise=float(self._job.mission.v_cruise))

        self.viewport_3d.mesh_surface = mesh
        self.viewport_3d.mesh_volume = mesh
        self.viewport_3d.active_scalar = (
            self._active_cfd_field if self._active_cfd_field in mesh.point_data else "Pressure_Coefficient"
        )
        self.viewport_3d.active_cmap = self.combo_cmap.currentText() or "viridis"

        self.plotter.clear()
        self.vlm_mesh_actor = None
        self._apply_studio_chrome()

        self.main_surface_actor = self.plotter.add_mesh(
            mesh,
            color="#CFCFCF",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_wing_surface",
        )

        # Ossature interne X-Ray : longerons carbone, servos d'ailerons, batterie, moteur
        internal_meshes = self._build_internal_structure_meshes(design, pf)
        xray_visible = self._shading_mode == "X-Ray"
        self.internal_spars_actor = self.plotter.add_mesh(
            internal_meshes["spars"],
            color="#3B82F6",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_internal_spars",
        )
        self.internal_servos_actor = self.plotter.add_mesh(
            internal_meshes["servos"],
            color="#22C55E",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_internal_servos",
        )
        self.internal_battery_actor = self.plotter.add_mesh(
            internal_meshes["battery"],
            color="#F59E0B",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_internal_battery",
        )
        self.internal_motor_actor = self.plotter.add_mesh(
            internal_meshes["motor"],
            color="#94A3B8",
            metallic=0.35,
            roughness=0.4,
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_internal_motor",
        )
        self.internal_structure_actors = [
            self.internal_spars_actor,
            self.internal_servos_actor,
            self.internal_battery_actor,
            self.internal_motor_actor,
        ]
        for actor in self.internal_structure_actors:
            actor.SetVisibility(xray_visible)

        # Sphères normalisées CG (X_cg jaune/noir) et Foyer Neutre (X_np rouge brillant)
        marker_r = max(0.010, 0.014 * float(pf.span))
        self.cg_position = (float(mb.x_cg), 0.0, float(mb.z_cg))
        self.np_position = (float(x_np_est), 0.0, 0.0)
        self.cg_actor = self.plotter.add_mesh(
            pv.Sphere(radius=marker_r, center=self.cg_position),
            color="#FACC15",
            show_scalar_bar=False,
            name="studio_cg_marker",
        )
        self.cg_band_actor = self.plotter.add_mesh(
            pv.Cylinder(
                center=self.cg_position,
                direction=(0.0, 0.0, 1.0),
                radius=marker_r * 1.04,
                height=marker_r * 0.36,
                resolution=20,
            ),
            color="#111111",
            show_scalar_bar=False,
            name="studio_cg_band",
        )
        self.np_actor = self.plotter.add_mesh(
            pv.Sphere(radius=marker_r, center=self.np_position),
            color="#FF2E2E",
            ambient=0.45,
            diffuse=0.80,
            specular=0.55,
            show_scalar_bar=False,
            name="studio_np_marker",
        )

        self.set_shading_mode(self._shading_mode, emit_signal=False)
        if reset_camera:
            self.plotter.reset_camera()
        self.plotter.render()

        telemetry: dict[str, Any] = {
            "span": float(pf.span),
            "area": float(pf.S),
            "mass": float(mb.total_mass),
            "sm": sm_est,
        }
        self.update_hud_metrics(telemetry)
        if metrics:
            self.update_hud_metrics(metrics)
        self._update_camera_telemetry()

    def update_vlm_solution(
        self,
        metrics: Mapping[str, Any],
        *,
        vlm_panels: Mapping[str, Any] | None = None,
    ) -> None:
        """Apply evaluated VLM telemetry, CG/NP positions, and vortex-lattice mesh overlay."""
        self.update_hud_metrics(metrics)

        if self.plotter is None:
            return

        x_cg_raw = _to_finite(metrics.get("x_cg_m"))
        x_np_raw = _to_finite(metrics.get("x_np_m"))
        span_raw = _to_finite(metrics.get("span")) or 1.6
        marker_r = max(0.010, 0.014 * span_raw)
        changed_scene = False

        if x_cg_raw is not None:
            self.cg_position = (x_cg_raw, 0.0, self.cg_position[2])
            self.cg_actor = self.plotter.add_mesh(
                pv.Sphere(radius=marker_r, center=self.cg_position),
                color="#FACC15",
                show_scalar_bar=False,
                name="studio_cg_marker",
            )
            self.cg_band_actor = self.plotter.add_mesh(
                pv.Cylinder(
                    center=self.cg_position,
                    direction=(0.0, 0.0, 1.0),
                    radius=marker_r * 1.04,
                    height=marker_r * 0.36,
                    resolution=20,
                ),
                color="#111111",
                show_scalar_bar=False,
                name="studio_cg_band",
            )
            changed_scene = True

        if x_np_raw is not None:
            self.np_position = (x_np_raw, 0.0, 0.0)
            self.np_actor = self.plotter.add_mesh(
                pv.Sphere(radius=marker_r, center=self.np_position),
                color="#FF2E2E",
                ambient=0.45,
                diffuse=0.80,
                specular=0.55,
                show_scalar_bar=False,
                name="studio_np_marker",
            )
            changed_scene = True

        if vlm_panels and all(
            k in vlm_panels for k in ("front_left", "front_right", "back_right", "back_left")
        ):
            fl = np.asarray(vlm_panels["front_left"], dtype=float)
            fr = np.asarray(vlm_panels["front_right"], dtype=float)
            br = np.asarray(vlm_panels["back_right"], dtype=float)
            bl = np.asarray(vlm_panels["back_left"], dtype=float)
            n_panels = min(len(fl), len(fr), len(br), len(bl))
            if n_panels > 0:
                pts = np.empty((n_panels * 4, 3), dtype=float)
                pts[0::4] = fl[:n_panels]
                pts[1::4] = fr[:n_panels]
                pts[2::4] = br[:n_panels]
                pts[3::4] = bl[:n_panels]
                faces = np.column_stack(
                    [
                        np.full(n_panels, 4, dtype=np.int64),
                        np.arange(0, n_panels * 4, 4, dtype=np.int64),
                        np.arange(1, n_panels * 4, 4, dtype=np.int64),
                        np.arange(2, n_panels * 4, 4, dtype=np.int64),
                        np.arange(3, n_panels * 4, 4, dtype=np.int64),
                    ]
                ).ravel()
                vlm_mesh = pv.PolyData(pts, faces)
                dcp = np.asarray(
                    vlm_panels.get("delta_cp", vlm_panels.get("vortex_strengths", np.zeros(n_panels))),
                    dtype=float,
                ).reshape(-1)[:n_panels]
                vlm_mesh.cell_data["delta_cp"] = dcp
                self.vlm_mesh_actor = self.plotter.add_mesh(
                    vlm_mesh,
                    scalars="delta_cp",
                    cmap="coolwarm",
                    opacity=0.42,
                    show_edges=True,
                    edge_color="#6699CC",
                    line_width=1.0,
                    show_scalar_bar=False,
                    name="studio_vlm_mesh",
                )
                changed_scene = True

        if changed_scene:
            self.plotter.render()

    def load_cfd_results(self, vtu_path: str | Path) -> dict[str, Any]:
        """Load an external SU2 VTU dataset and switch viewport into CFD Physics mode."""
        prop_cfg = self._job.propeller if self._job.propeller.enabled else None
        info = self.viewport_3d.load_flow_results(
            vtu_path,
            propeller_cfg=prop_cfg,
            cmap=self.combo_cmap.currentText() or "viridis",
        )
        if self.plotter is not None:
            try:
                self.plotter.remove_actor("flow_surface")
            except Exception:  # noqa: BLE001
                pass
        self.last_cfd_info = dict(info)
        self.last_cfd_path = str(vtu_path)
        self.main_surface_actor = self.viewport_3d.current_surface_actor
        active_scalar = str(info.get("active_scalar") or "Pressure_Coefficient")
        self._active_cfd_field = active_scalar

        self.combo_scalar_field.blockSignals(True)
        try:
            idx = self.combo_scalar_field.findText(active_scalar)
            if idx < 0 and active_scalar == "Pressure_Coefficient":
                idx = self.combo_scalar_field.findText("Cp")
            if idx >= 0:
                self.combo_scalar_field.setCurrentIndex(idx)
        finally:
            self.combo_scalar_field.blockSignals(False)

        s_range = info.get("scalar_range")
        if (
            isinstance(s_range, (tuple, list))
            and len(s_range) == 2
            and math.isfinite(float(s_range[0]))
            and math.isfinite(float(s_range[1]))
            and float(s_range[1]) > float(s_range[0])
        ):
            self.slider_clim_min.set_value(float(s_range[0]), emit=False)
            self.slider_clim_max.set_value(float(s_range[1]), emit=False)

        self.set_shading_mode("CFD Physics")
        return info

    def apply_slice(self, axis: str, fraction: float, visible: bool = True) -> Any:
        """Slice the loaded CFD volume mesh along X/Y/Z at normalized fraction in [0, 1]."""
        if self.viewport_3d.mesh_volume is None:
            return None
        if not visible:
            if self.viewport_3d.current_slice_actor is not None:
                self.viewport_3d.current_slice_actor.SetVisibility(False)
                if self.plotter is not None:
                    self.plotter.render()
            return None
        b = self.viewport_3d.mesh_volume.bounds
        ax = str(axis).strip().upper()
        ax_idx = {"X": 0, "Y": 2, "Z": 4}.get(ax, 0)
        lo, hi = float(b[ax_idx]), float(b[ax_idx + 1])
        pos = lo + float(np.clip(fraction, 0.0, 1.0)) * (hi - lo)
        return self.viewport_3d.update_orthogonal_slice(
            ax if ax in {"X", "Y", "Z"} else "X",
            pos,
            scalar=self._active_cfd_field,
            cmap=self.combo_cmap.currentText() or "coolwarm",
        )

    def trigger_streamlines(self, n_seeds: int = 24, visible: bool = True) -> Any:
        """Generate 3D wake streamlines over the loaded CFD volume mesh."""
        if self.viewport_3d.mesh_volume is None:
            return None
        if not visible:
            if self.viewport_3d.current_streamlines_actor is not None:
                self.viewport_3d.current_streamlines_actor.SetVisibility(False)
                if self.plotter is not None:
                    self.plotter.render()
            return None
        b = self.viewport_3d.mesh_volume.bounds
        x_rake = float(b[0] + 0.10 * (b[1] - b[0]))
        z_mid = 0.5 * float(b[4] + b[5])
        return self.viewport_3d.generate_streamlines(
            seed_point=(x_rake, float(b[2]) * 0.7, z_mid),
            line_end=(x_rake, float(b[3]) * 0.7, z_mid),
            source_mode="line",
            n_points=max(4, int(n_seeds)),
            cmap=self.combo_cmap.currentText() or "coolwarm",
        )

    def apply_isosurface(self, field: str, iso_value: float, visible: bool = True) -> Any:
        """Extract and show/hide an iso-surface contour in the CFD volume."""
        if self.viewport_3d.mesh_volume is None:
            return None
        if not visible:
            if self.viewport_3d.current_isosurface_actor is not None:
                self.viewport_3d.current_isosurface_actor.SetVisibility(False)
                if self.plotter is not None:
                    self.plotter.render()
            return None
        spec = _CFD_FIELD_SPECS.get(str(field).strip().lower())
        scalar_name = spec[0] if spec is not None else str(field).strip()
        return self.viewport_3d.update_isosurface(
            scalar=scalar_name,
            iso_value=float(iso_value),
            cmap=self.combo_cmap.currentText() or "coolwarm",
        )

    def set_actor_visibility(self, key: str, visible: bool) -> None:
        """Toggle visibility of a scene object/overlay keyed by Outliner item key."""
        k = str(key).strip().lower()
        vis = bool(visible)
        mapping = {
            "wing": [self.main_surface_actor],
            "wing_surfaces": [self.main_surface_actor, self.vlm_mesh_actor],
            "collection_wing": [
                self.main_surface_actor,
                self.vlm_mesh_actor,
                *self.internal_structure_actors,
                self.cg_actor,
                self.cg_band_actor,
                self.np_actor,
            ],
            "propulsion": [self.propeller_actor],
            "propeller": [self.propeller_actor],
            "collection_propulsion": [self.propeller_actor],
            "prop_hub": [self.propeller_actor],
            "prop_blades": [self.propeller_actor],
            "actuator_disk": [self.propeller_actor],
            "structure": list(self.internal_structure_actors),
            "internal_structure": list(self.internal_structure_actors),
            "spars": [self.internal_spars_actor],
            "servos": [self.internal_servos_actor],
            "battery": [self.internal_battery_actor],
            "motor": [self.internal_motor_actor],
            "cg": [self.cg_actor, self.cg_band_actor],
            "np": [self.np_actor],
            "cg_np": [self.cg_actor, self.cg_band_actor, self.np_actor],
            "cg_markers": [self.cg_actor, self.cg_band_actor, self.np_actor],
            "vlm_mesh": [self.vlm_mesh_actor],
            "collection_appendages": [self.main_surface_actor],
            "winglets": [self.main_surface_actor],
            "fins": [self.main_surface_actor],
            "cfd": [
                self.viewport_3d.current_slice_actor,
                self.viewport_3d.current_streamlines_actor,
                self.viewport_3d.current_isosurface_actor,
            ],
            "collection_cfd": [
                self.viewport_3d.current_slice_actor,
                self.viewport_3d.current_streamlines_actor,
                self.viewport_3d.current_isosurface_actor,
                self.vlm_mesh_actor,
            ],
            "slice": [self.viewport_3d.current_slice_actor],
            "cfd_slices": [self.viewport_3d.current_slice_actor],
            "streamlines": [self.viewport_3d.current_streamlines_actor],
            "cfd_streamlines": [self.viewport_3d.current_streamlines_actor],
            "isosurface": [self.viewport_3d.current_isosurface_actor],
            "cfd_volume_mesh": [self.viewport_3d.current_isosurface_actor, self.vlm_mesh_actor],
        }
        actors = mapping.get(k, [])
        changed = False
        for actor in actors:
            if actor is not None:
                actor.SetVisibility(vis)
                changed = True
        if changed and self.plotter is not None:
            self.plotter.render()

    def set_cfd_scalar_field(self, field_name: str) -> str:
        """Select active SU2 scalar field (Cp, Mach, Velocity_Magnitude, y+) for CFD Physics mode."""
        key = str(field_name).strip().lower()
        spec = _CFD_FIELD_SPECS.get(key)
        if spec is None:
            resolved_array = str(field_name).strip()
            default_clim = (float(self.slider_clim_min.value), float(self.slider_clim_max.value))
        else:
            resolved_array, _title, default_clim = spec
            self.slider_clim_min.set_value(default_clim[0], emit=False)
            self.slider_clim_max.set_value(default_clim[1], emit=False)

        self._active_cfd_field = resolved_array
        self.viewport_3d.active_scalar = resolved_array
        if self._shading_mode == "CFD Physics":
            self.set_shading_mode("CFD Physics", emit_signal=False)
        return resolved_array

    def _set_internal_structure_visibility(self, visible: bool) -> None:
        for actor in self.internal_structure_actors:
            if actor is not None:
                actor.SetVisibility(bool(visible))

    def set_shading_mode(self, mode: str, *, emit_signal: bool = True) -> str:
        """Apply Wireframe, Solid Clay, X-Ray, or CFD Physics VTK properties to main actor."""
        norm = _SHADING_ALIASES.get(str(mode).strip().lower())
        if norm is None:
            raise ValueError(f"Mode d'ombrage inconnu : {mode!r} (attendu {SHADING_MODES})")
        self._shading_mode = norm

        actor = self.main_surface_actor
        if actor is not None and self.plotter is not None:
            if norm == "Wireframe":
                try:
                    self.plotter.remove_scalar_bar()
                except Exception:  # noqa: BLE001
                    pass
                prop = actor.GetProperty()
                prop.SetRepresentationToWireframe()
                prop.SetOpacity(1.0)
                prop.SetColor(0.83, 0.83, 0.83)
                actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(False)

            elif norm == "Solid Clay":
                try:
                    self.plotter.remove_scalar_bar()
                except Exception:  # noqa: BLE001
                    pass
                prop = actor.GetProperty()
                prop.SetRepresentationToSurface()
                prop.SetInterpolationToPhong()
                prop.SetOpacity(1.0)
                prop.SetColor(0.8118, 0.8118, 0.8118)  # #CFCFCF
                actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(False)

            elif norm == "X-Ray":
                try:
                    self.plotter.remove_scalar_bar()
                except Exception:  # noqa: BLE001
                    pass
                prop = actor.GetProperty()
                prop.SetRepresentationToSurface()
                prop.SetOpacity(0.30)
                prop.SetColor(0.60, 0.72, 0.88)
                actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(True)
                if self.cg_actor is not None:
                    self.cg_actor.SetVisibility(True)
                if self.cg_band_actor is not None:
                    self.cg_band_actor.SetVisibility(True)
                if self.np_actor is not None:
                    self.np_actor.SetVisibility(True)

            elif norm == "CFD Physics":
                mesh = self.viewport_3d.mesh_surface
                if mesh is not None:
                    _populate_preview_cfd_fields(mesh, v_cruise=float(self._job.mission.v_cruise))
                    scalar_key = (
                        self._active_cfd_field
                        if self._active_cfd_field in mesh.point_data
                        else (
                            self.viewport_3d.active_scalar
                            if self.viewport_3d.active_scalar in mesh.point_data
                            else "Pressure_Coefficient"
                        )
                    )
                    if scalar_key not in mesh.point_data:
                        mesh.point_data[scalar_key] = _synthesize_preview_cp(mesh)
                    title_spec = _CFD_FIELD_SPECS.get(scalar_key.lower())
                    bar_title = title_spec[1] if title_spec is not None else scalar_key
                    cmap = self.combo_cmap.currentText() or "viridis"
                    clim = (
                        float(self.slider_clim_min.value),
                        max(float(self.slider_clim_min.value) + 1e-3, float(self.slider_clim_max.value)),
                    )
                    self.main_surface_actor = self.plotter.add_mesh(
                        mesh,
                        scalars=scalar_key,
                        cmap=cmap,
                        clim=clim,
                        n_colors=16,
                        opacity=1.0,
                        smooth_shading=True,
                        show_scalar_bar=True,
                        scalar_bar_args={"title": bar_title, "color": "#E6E6E6", "n_labels": 5},
                        name="studio_wing_surface",
                    )
                    self.main_surface_actor.GetProperty().SetRepresentationToSurface()
                    self.main_surface_actor.GetProperty().SetOpacity(1.0)
                    self.main_surface_actor.mapper.scalar_visibility = True
                self._set_internal_structure_visibility(False)

            self.plotter.render()

        if emit_signal:
            self.shadingModeChanged.emit(norm)
        return norm

    def set_active_tool(self, tool_key: str) -> str:
        """Select active T-Panel interactive tool (select, probe, slice, streamlines, ruler)."""
        key = str(tool_key).strip().lower()
        self._active_tool = key
        if key in self.tool_buttons and not self.tool_buttons[key].isChecked():
            self.tool_buttons[key].setChecked(True)
        self.viewport_3d.enable_point_probe(key == "probe")
        if key == "slice":
            self._on_clip_slider_changed(self.slider_clip_pos.value)
        elif key == "streamlines" and self.viewport_3d.mesh_volume is not None:
            b = self.viewport_3d.mesh_volume.bounds
            x_rake = float(b[0] + 0.10 * (b[1] - b[0]))
            z_mid = 0.5 * float(b[4] + b[5])
            p0 = (x_rake, float(b[2]) * 0.7, z_mid)
            p1 = (x_rake, float(b[3]) * 0.7, z_mid)
            self.viewport_3d.generate_streamlines(
                seed_point=p0,
                line_end=p1,
                source_mode="line",
                n_points=24,
            )
        self.toolChanged.emit(key)
        return key

    def step_cfd_particles(
        self,
        *,
        phase: float | None = None,
        delta_phase: float | None = None,
    ) -> Any:
        """Advance CFD tracer particles along active (or auto-seeded) SU2/wake streamlines."""
        if (
            self.viewport_3d.current_streamlines_raw is None
            or self.viewport_3d.current_streamlines_raw.n_cells == 0
        ) and self.viewport_3d.mesh_volume is not None:
            b = self.viewport_3d.mesh_volume.bounds
            x_rake = float(b[0] + 0.10 * (b[1] - b[0]))
            z_mid = 0.5 * float(b[4] + b[5])
            if getattr(self._job, "propeller", None) is not None and self._job.propeller.enabled:
                x_rake = float(b[0] + 0.75 * (b[1] - b[0]))
                z_mid = float(self._job.propeller.z_offset_m)
            self.viewport_3d.generate_streamlines(
                seed_point=(x_rake, float(b[2]) * 0.7, z_mid),
                line_end=(x_rake, float(b[3]) * 0.7, z_mid),
                source_mode="line",
                n_points=24,
            )

        if phase is not None:
            self.viewport_3d._particle_phase = float(phase) % 1.0
            return self.viewport_3d.step_particles(delta_phase=0.0)
        return self.viewport_3d.step_particles(delta_phase=delta_phase)

    def measure_distance(
        self,
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
    ) -> float:
        """Compute Euclidean 3D distance in meters between p1 and p2 and display on HUD."""
        dist = float(math.dist(p1, p2))
        self.hud_overlay.set_probe_text(f"Règle 3D : {dist:.3f} m ({dist * 1e3:.1f} mm)")
        self.rulerMeasured.emit(dist)
        return dist

    def _estimate_boundary_layer_thickness(self, xyz: tuple[float, float, float]) -> float:
        """Estimate local aerodynamic boundary layer thickness delta (m) at 3D point xyz."""
        x_le = 0.0
        if self.viewport_3d.mesh_surface is not None and self.viewport_3d.mesh_surface.n_points > 0:
            x_le = float(self.viewport_3d.mesh_surface.bounds[0])
        x_run = max(5e-3, float(xyz[0]) - x_le)
        v_inf = max(5.0, float(self._job.mission.v_cruise))
        nu_air = 1.5e-5
        re_x = max(1e3, v_inf * x_run / nu_air)
        if re_x < 5e5:
            return float(5.0 * x_run / math.sqrt(re_x))
        return float(0.37 * x_run / (re_x ** 0.2))

    def probe_point(self, xyz: tuple[float, float, float]) -> dict[str, Any] | None:
        """Probe local aerodynamic fields (Cp, boundary layer delta) at 3D coordinates."""
        raw = self.viewport_3d.probe_point(xyz)
        if raw is None:
            return None
        return self.last_probe_result or raw

    def _on_probe_updated(self, payload: dict[str, Any]) -> None:
        enriched = dict(payload)
        raw_xyz = enriched.get("xyz", (0.0, 0.0, 0.0))
        xyz = (float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2]))
        enriched["xyz"] = xyz

        cp_val = _to_finite(enriched.get("Cp"))
        cp_display = cp_val if cp_val is not None else float("nan")

        delta_val = _to_finite(enriched.get("delta", enriched.get("boundary_layer_thickness")))
        if delta_val is None:
            delta_val = self._estimate_boundary_layer_thickness(xyz)
        enriched["delta"] = delta_val
        enriched["boundary_layer_thickness"] = delta_val
        enriched["delta_mm"] = delta_val * 1e3

        self.last_probe_result = enriched
        self.hud_overlay.set_probe_text(
            f"Sonde ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m | "
            f"Cp={cp_display:.3f} | δ={delta_val * 1e3:.2f} mm"
        )
        self.probePointSelected.emit(enriched)
        self.probeSampled.emit(enriched)

    def toggle_t_panel(self) -> bool:
        """Toggle visibility of left T-Panel tools sidebar (key T)."""
        new_vis = not self.t_panel.isVisible()
        self.t_panel.setVisible(new_vis)
        self._reposition_overlays()
        return new_vis

    def toggle_n_panel(self) -> bool:
        """Toggle visibility of right N-Panel view properties sidebar (key N)."""
        new_vis = not self.n_panel.isVisible()
        self.n_panel.setVisible(new_vis)
        self._reposition_overlays()
        return new_vis

    def set_orthographic_projection(self, enabled: bool) -> bool:
        """Switch camera between perspective and orthographic parallel projection (key 5)."""
        self.viewport_3d.set_parallel_projection(bool(enabled))
        self._update_camera_telemetry()
        return bool(self.plotter.camera.parallel_projection)

    def toggle_orthographic_projection(self) -> bool:
        """Toggle between perspective and orthographic parallel projection."""
        current = bool(self.plotter.camera.parallel_projection) if self.plotter is not None else False
        return self.set_orthographic_projection(not current)

    def frame_selection(self) -> None:
        """Center and frame the camera cleanly onto the active 3D aircraft model (key '.')."""
        if self.plotter is not None:
            self.plotter.reset_camera()
            self.plotter.render()
            self._update_camera_telemetry()

    def align_view(self, axis: str) -> tuple[float, float, float]:
        """Align the 3D camera onto an exact orthogonal axis ('+X', '-X', '+Y', '-Y', '+Z', '-Z' or legacy names)."""
        if self.plotter is None:
            return (0.0, 0.0, -1.0)
        canonical = _AXIS_ALIASES.get(str(axis).strip().lower())
        if canonical is None:
            raise ValueError(f"Axe de vue invalide : {axis!r}")

        if self.viewport_3d.mesh_surface is not None and self.viewport_3d.mesh_surface.n_cells > 0:
            b = self.viewport_3d.mesh_surface.bounds
            cx = 0.5 * float(b[0] + b[1])
            cy = 0.5 * float(b[2] + b[3])
            cz = 0.5 * float(b[4] + b[5])
            dist = max(1.2, 1.8 * float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4])))
        else:
            cx, cy, cz, dist = 0.2, 0.0, 0.0, 3.0

        views: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
            "+X": ((cx + dist, cy, cz), (0.0, 0.0, 1.0)),
            "-X": ((cx - dist, cy, cz), (0.0, 0.0, 1.0)),
            "+Y": ((cx, cy + dist, cz), (0.0, 0.0, 1.0)),
            "-Y": ((cx, cy - dist, cz), (0.0, 0.0, 1.0)),
            "+Z": ((cx, cy, cz + dist), (-1.0, 0.0, 0.0)),
            "-Z": ((cx, cy, cz - dist), (-1.0, 0.0, 0.0)),
        }

        cam_pos, view_up = views[canonical]
        self.plotter.camera_position = [cam_pos, (cx, cy, cz), view_up]
        self.plotter.render()
        self._update_camera_telemetry()
        self.viewAligned.emit(canonical)
        return self.camera_direction()

    def camera_direction(self) -> tuple[float, float, float]:
        """Return normalized active camera view direction vector."""
        if self.plotter is None:
            return (0.0, 0.0, -1.0)
        d = self.plotter.camera.direction
        return (float(d[0]), float(d[1]), float(d[2]))

    def _update_camera_telemetry(self) -> None:
        direction = self.camera_direction()
        self.gizmo.set_camera_direction(direction)
        pos_str = ""
        if self.plotter is not None:
            pos = self.plotter.camera.position
            pos_str = f"\nPos: ({float(pos[0]):+.2f}, {float(pos[1]):+.2f}, {float(pos[2]):+.2f})"
        self.lbl_cam_matrix.setText(
            f"Dir: ({direction[0]:+.2f}, {direction[1]:+.2f}, {direction[2]:+.2f}){pos_str}"
        )

    def _on_focal_changed(self, focal_mm: float) -> None:
        if self._syncing_camera_sliders:
            return
        self._syncing_camera_sliders = True
        try:
            fov_deg = _focal_mm_to_fov_deg(focal_mm)
            self.slider_fov_deg.set_value(fov_deg, emit=False)
            if self.plotter is not None:
                self.plotter.camera.view_angle = float(fov_deg)
                self.plotter.render()
        finally:
            self._syncing_camera_sliders = False

    def _on_fov_changed(self, fov_deg: float) -> None:
        if self._syncing_camera_sliders:
            return
        self._syncing_camera_sliders = True
        try:
            focal_mm = _fov_deg_to_focal_mm(fov_deg)
            self.slider_focal_mm.set_value(focal_mm, emit=False)
            if self.plotter is not None:
                self.plotter.camera.view_angle = float(fov_deg)
                self.plotter.render()
        finally:
            self._syncing_camera_sliders = False

    def _on_clip_axis_changed(self, _axis: str) -> None:
        self._on_clip_slider_changed(self.slider_clip_pos.value)

    def _on_clip_slider_changed(self, pos_m: float) -> None:
        if self.viewport_3d.mesh_volume is not None:
            self.viewport_3d.update_orthogonal_slice(
                self.combo_clip_axis.currentText() or "X",
                float(pos_m),
            )

    def _on_scalar_field_changed(self, field_name: str) -> None:
        self.set_cfd_scalar_field(field_name)

    def _on_cmap_changed(self, _cmap: str) -> None:
        if self._shading_mode == "CFD Physics":
            self.set_shading_mode("CFD Physics", emit_signal=False)

    def _on_clim_changed(self, _val: float) -> None:
        if self._shading_mode == "CFD Physics":
            self.set_shading_mode("CFD Physics", emit_signal=False)

    def _handle_shortcut_key(self, event: QKeyEvent) -> bool:
        key = event.key()
        mods = event.modifiers()
        ctrl_held = bool(mods & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))

        if key == Qt.Key.Key_T:
            self.toggle_t_panel()
            event.accept()
            return True
        if key == Qt.Key.Key_N:
            self.toggle_n_panel()
            event.accept()
            return True
        if key == Qt.Key.Key_Z and not event.isAutoRepeat():
            cursor_local = self.mapFromGlobal(QCursor.pos())
            if self.viewport_host.geometry().contains(cursor_local):
                self.pie_menu.display_at_local(cursor_local)
            else:
                center_local = self.viewport_host.mapTo(self, self.viewport_host.rect().center())
                self.pie_menu.display_at_local(center_local)
            event.accept()
            return True
        if key == Qt.Key.Key_1:
            self.align_view("-Y" if ctrl_held else "+Y")
            event.accept()
            return True
        if key == Qt.Key.Key_3:
            self.align_view("-X" if ctrl_held else "+X")
            event.accept()
            return True
        if key == Qt.Key.Key_7:
            self.align_view("-Z" if ctrl_held else "+Z")
            event.accept()
            return True
        if key == Qt.Key.Key_5:
            self.toggle_orthographic_projection()
            event.accept()
            return True
        if key == Qt.Key.Key_Period:
            self.frame_selection()
            event.accept()
            return True
        return False

    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Dispatch T, N, Z, and Numpad studio shortcuts."""
        if self._handle_shortcut_key(event):
            return
        super().keyPressEvent(event)

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        """Forward Z key release to PieMenuOverlay if visible."""
        if event.key() == Qt.Key.Key_Z and not event.isAutoRepeat() and self.pie_menu.isVisible():
            self.pie_menu.keyReleaseEvent(event)
            event.accept()
            return
        super().keyReleaseEvent(event)

    def _reposition_overlays(self) -> None:
        margin = 10
        self.hud_overlay.move(margin, margin)
        self.hud_overlay.raise_()
        gw = self.gizmo.width()
        gx = max(margin, self.viewport_host.width() - gw - margin)
        self.gizmo.move(gx, margin)
        self.gizmo.raise_()

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        super().resizeEvent(event)
        self._reposition_overlays()

    def showEvent(self, event) -> None:  # type: ignore[override]
        super().showEvent(event)
        self._reposition_overlays()

    def close_resources(self) -> None:
        """Release underlying PyVistaQt / VTK plotter cleanly."""
        self.viewport_3d.close_plotter()
        self.plotter = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure VTK render windows are released on close."""
        self.close_resources()
        super().closeEvent(event)


# Backward-compatible exact alias for existing imports across desktop modules
Viewport3DStudio = AerodynamicViewportStudio
