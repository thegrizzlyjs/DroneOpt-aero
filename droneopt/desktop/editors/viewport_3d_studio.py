"""Viewport 3D omniprésent Studio : modes d'ombrage, T/N-Panels, Gizmo, HUD & Pie Menu."""

from __future__ import annotations

import copy
import inspect
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any, cast

import numpy as np
from PySide6.QtCore import QEvent, QObject, QPointF, Qt, Signal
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
    QResizeEvent,
    QShowEvent,
)
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QVBoxLayout,
    QWidget,
)

from droneopt import geometry_3d as _geometry_3d
from droneopt.aero import fin_thickness_ratio
from droneopt.config import (
    JetConfig,
    JobConfig,
    PropellerConfig,
    TailConfig,
    WingletConfig,
    decode,
    default_vector,
    keys_for,
    planform,
)
from droneopt.desktop.i18n import tr, translate_widget_tree
from droneopt.desktop.theme_studio import studio_icon
from droneopt.desktop.viewport_3d import AerodynamicViewport3D, load_cfd_case_metadata
from droneopt.desktop.widgets import (
    CollapsibleSection,
    HudOverlayWidget,
    PieMenuOverlay,
    StudioDragSlider,
)
from droneopt.errors import DroneOptPhysicsError
from droneopt.geometry import _fin_section_points_3d
from droneopt.geometry_3d import (
    _resolve_propeller_config,
    _resolve_tail_config,
    build_afterbody_preview_parts,
    build_fins_preview_mesh,
    naca4412_modified_coordinates,
    propeller_blade_chord,
    propeller_blade_pitch_rad,
)
from droneopt.service import build_fast_aircraft_preview_mesh, compute_mass_and_cg

if TYPE_CHECKING:
    import pyvista as pv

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
        """Highlight the camera axis under the pointer."""
        hit = self._pick_axis_at(event.position())
        if hit != self._hovered_view:
            self._hovered_view = hit
            self.update()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Select a camera view on left-button release."""
        if event.button() == Qt.MouseButton.LeftButton:
            hit = self._pick_axis_at(event.position())
            if hit is not None:
                self.axisClicked.emit(hit)
                event.accept()
                return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Draw the camera axes in logical pixels."""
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
        """Route Studio shortcuts without consuming unrelated Qt events."""
        if event.type() == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if self._studio._handle_shortcut_key(event):
                return True
        elif event.type() == QEvent.Type.KeyRelease and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key.Key_Z and not event.isAutoRepeat() and self._studio.pie_menu.isVisible():
                self._studio.pie_menu.keyReleaseEvent(event)
                return True
        elif (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and (event.button() == Qt.MouseButton.RightButton and self._studio.active_tool == "ruler")
        ):
            self._studio._reset_ruler_on_right_click()
            event.accept()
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
        vel_vec = np.column_stack([vel_mag, np.zeros_like(vel_mag), -0.05 * vel_mag * cp_arr])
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


def _naca00xx_xy(airfoil_name: str = "naca0009", n_half: int = 16) -> np.ndarray:
    """Compute a closed symmetric NACA 00xx 2D airfoil loop (TE upper -> LE -> TE lower)."""
    t = fin_thickness_ratio(airfoil_name)
    beta = np.linspace(0.0, math.pi, max(6, int(n_half)))
    x = 0.5 * (1.0 - np.cos(beta))
    yt = (
        5.0
        * t
        * (0.2969 * np.sqrt(np.maximum(x, 0.0)) - 0.1260 * x - 0.3516 * (x**2) + 0.2843 * (x**3) - 0.1015 * (x**4))
    )
    yt = np.maximum(yt, 0.0008 * x)
    x_up = x[::-1]
    y_up = yt[::-1]
    x_lo = x[1:-1]
    y_lo = -yt[1:-1]
    return np.column_stack([np.concatenate([x_up, x_lo]), np.concatenate([y_up, y_lo])])


def _loft_closed_airfoil_section(pts0: np.ndarray, pts1: np.ndarray) -> pv.PolyData:
    """Build a watertight triangulated loft between two aligned closed airfoil point rings."""
    import pyvista as pv

    n_sec = len(pts0)
    c0 = np.mean(pts0, axis=0, keepdims=True)
    c1 = np.mean(pts1, axis=0, keepdims=True)
    pts = np.vstack([pts0, pts1, c0, c1])
    i_c0 = 2 * n_sec
    i_c1 = 2 * n_sec + 1
    faces: list[int] = []
    for j in range(n_sec):
        jn = (j + 1) % n_sec
        faces.extend([3, j, n_sec + j, n_sec + jn, 3, j, n_sec + jn, jn])
        faces.extend([3, i_c0, jn, j])
        faces.extend([3, i_c1, n_sec + j, n_sec + jn])
    return cast(pv.PolyData, pv.PolyData(pts, faces).clean())


def _revolve_profile_mesh(
    x_vals: np.ndarray,
    radii: np.ndarray,
    *,
    z_center: float = 0.0,
    n_theta: int = 24,
    cap_ends: bool = True,
) -> pv.PolyData:
    """Build a triangulated body-of-revolution PolyData from axial x and radius samples."""
    import pyvista as pv

    thetas = np.linspace(0.0, 2.0 * math.pi, max(8, int(n_theta)), endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)
    n_u = len(x_vals)
    n_t = len(thetas)
    rings = [
        np.column_stack(
            [
                np.full(n_t, float(xv), dtype=float),
                float(r) * cos_t,
                float(z_center) + float(r) * sin_t,
            ]
        )
        for xv, r in zip(x_vals, radii)
    ]
    pts = np.vstack(rings)
    faces: list[int] = []
    for i in range(n_u - 1):
        off0 = i * n_t
        off1 = (i + 1) * n_t
        for j in range(n_t):
            jn = (j + 1) % n_t
            faces.extend([3, off0 + j, off1 + j, off1 + jn, 3, off0 + j, off1 + jn, off0 + jn])
    if cap_ends:
        i_f = len(pts)
        i_b = len(pts) + 1
        pts = np.vstack(
            [pts, np.array([[float(x_vals[0]), 0.0, float(z_center)], [float(x_vals[-1]), 0.0, float(z_center)]])]
        )
        off_last = (n_u - 1) * n_t
        for j in range(n_t):
            jn = (j + 1) % n_t
            faces.extend([3, i_f, jn, j])
            faces.extend([3, i_b, off_last + j, off_last + jn])
    return pv.PolyData(pts, faces)


def _build_winglet_preview_mesh(
    pf: Any,
    winglets: WingletConfig | None,
    *,
    wing: pv.PolyData,
    dihedral_deg: float,
) -> pv.PolyData | None:
    """Build separate watertight left/right winglet PolyData when winglets are enabled."""
    import pyvista as pv

    if winglets is None or not winglets.enabled:
        return None
    half_span = 0.5 * float(pf.span)
    tip_chord = float(pf.c[-1])
    tip_x_le = float(pf.x_le[-1])
    tip_z = half_span * math.tan(math.radians(float(dihedral_deg)))
    cant_rad = math.radians(float(winglets.cant_angle_deg))
    dy = float(winglets.height_m) / max(math.tan(cant_rad), 1e-4)
    tip_wl_chord = tip_chord * float(winglets.taper_ratio)
    parts: list[pv.PolyData] = []
    # Vertical/canted winglet sections mapped with normal facing inboard
    cant_from_vert = 90.0 - float(winglets.cant_angle_deg)
    for side in (-1.0, 1.0):
        # Reuse the wing boundary including actual washout, camber and thickness.
        pts0 = np.asarray(wing.points)[np.isclose(wing.points[:, 1], side * half_span, atol=1e-8)]
        if len(pts0) < 3:
            return None
        section = _naca00xx_xy("naca0009", n_half=len(pts0) // 2 + 1)
        if len(section) < len(pts0):
            section = np.vstack((section, [1.0, -section[0, 1]]))
        section[:, 1] *= -side
        p1 = (tip_x_le, side * (half_span + dy), tip_z + float(winglets.height_m))
        pts1 = _fin_section_points_3d(
            section,
            p1,
            tip_wl_chord,
            side=side,
            cant_deg=cant_from_vert,
            toe_in_deg=float(winglets.toe_in_deg),
        )
        parts.append(_loft_closed_airfoil_section(pts0, pts1))
    merged = pv.merge(parts, merge_points=False).extract_surface(algorithm="dataset_surface")
    return cast(pv.PolyData | None, merged.triangulate() if not merged.is_all_triangles else merged)


def _build_tail_preview_mesh(pf: Any, tail: TailConfig | None) -> pv.PolyData | None:
    """Build 3D preview PolyData for TailConfig ('cone' or 'boom_pod'), preferring geometry_3d when merged."""
    import pyvista as pv

    if tail is None or not tail.enabled:
        return None
    ext_fn = getattr(_geometry_3d, "build_tail_preview_mesh", None)
    if callable(ext_fn):
        try:
            sig = inspect.signature(ext_fn)
            if len(sig.parameters) >= 2:
                x_te_root = float(pf.x_le[0]) + float(pf.c[0])
                second_name = list(sig.parameters.keys())[1]
                res = ext_fn(tail, x_te_root) if "x" in second_name.lower() else ext_fn(tail, pf)
                if isinstance(res, pv.PolyData) and res.n_cells > 0:
                    return res
        except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
            pass

    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    u = np.linspace(0.0, 1.0, 28)
    x_vals = x_te_root + u * float(tail.length_m)
    radii = np.maximum(tail.radius_profile(u), 1e-4)
    mesh = _revolve_profile_mesh(x_vals, radii, z_center=float(tail.z_offset_m), n_theta=24, cap_ends=True)
    return mesh.triangulate() if not mesh.is_all_triangles else mesh


def _build_propeller_split_meshes(
    pf: Any,
    prop_cfg: PropellerConfig | None,
    *,
    tail: TailConfig | None = None,
) -> tuple[pv.PolyData | None, pv.PolyData | None]:
    """Build separate (hub_spinner_mesh, blades_mesh) for pusher propeller mounted behind root or tail."""
    import pyvista as pv

    if prop_cfg is None or not prop_cfg.enabled:
        return None, None
    x_anchor = float(pf.x_le[0]) + float(pf.c[0])
    z_tail = 0.0
    if tail is not None and tail.enabled:
        x_anchor += float(tail.length_m)
        z_tail = float(tail.z_offset_m)

    r_tip = 0.5 * float(prop_cfg.diameter_m)
    r_hub = 0.5 * float(prop_cfg.hub_diameter_m)
    l_spin = float(prop_cfg.spinner_length_m)
    x_prop = x_anchor + float(prop_cfg.x_clearance_m)
    z_off = z_tail + float(prop_cfg.z_offset_m)
    n_blades = int(prop_cfg.num_blades)

    x_hub0, x_base = prop_cfg.hub_extent(x_prop, tail)
    l_hub = x_base - x_hub0

    hub_parts: list[pv.PolyData] = [
        pv.Cylinder(
            center=(x_hub0 + 0.5 * l_hub, 0.0, z_off),
            direction=(1.0, 0.0, 0.0),
            radius=r_hub,
            height=l_hub,
            resolution=18,
        ).triangulate()
    ]
    if l_spin > 1e-6:
        spinner = pv.ParametricEllipsoid(
            xradius=l_spin,
            yradius=r_hub,
            zradius=r_hub,
            max_u=0.5 * math.pi,
            u_res=10,
            v_res=18,
        )
        spinner = spinner.clip(normal="-x", origin=(0.0, 0.0, 0.0)).extract_surface(algorithm="dataset_surface")
        if spinner.n_cells > 0:
            hub_parts.append(spinner.translate([x_base, 0.0, z_off], inplace=False).triangulate())

    hub_mesh = pv.merge(hub_parts, merge_points=False).extract_surface(algorithm="dataset_surface")
    if not hub_mesh.is_all_triangles:
        hub_mesh = hub_mesh.triangulate()

    af = naca4412_modified_coordinates(n_points=10, te_thickness=0.018)
    n_sec = len(af)
    r_root = max(0.35 * r_hub, r_hub - 0.003)
    r_stations = np.linspace(r_root, r_tip, 5)
    blade_parts: list[pv.PolyData] = []
    for k in range(n_blades):
        theta_k = math.radians(k * (360.0 / n_blades))
        er = np.array([0.0, math.cos(theta_k), math.sin(theta_k)], dtype=float)
        et = np.array([0.0, -math.sin(theta_k), math.cos(theta_k)], dtype=float)
        ex = np.array([1.0, 0.0, 0.0], dtype=float)
        ring_pts: list[np.ndarray] = []
        for r_val in r_stations:
            chord = propeller_blade_chord(float(r_val), prop_cfg)
            beta = propeller_blade_pitch_rad(float(r_val), prop_cfg)
            ec = math.sin(beta) * ex - math.cos(beta) * et
            en = -math.cos(beta) * ex - math.sin(beta) * et
            p_qc = np.array([x_prop, 0.0, z_off], dtype=float) + float(r_val) * er
            ring = p_qc[None, :] + np.outer((af[:, 0] - 0.25) * chord, ec) + np.outer(af[:, 1] * chord, en)
            ring_pts.append(ring)
        pts = np.vstack(ring_pts)
        faces: list[int] = []
        for i in range(len(r_stations) - 1):
            off0 = i * n_sec
            off1 = (i + 1) * n_sec
            for j in range(n_sec):
                jn = (j + 1) % n_sec
                p00, p01 = off0 + j, off0 + jn
                p10, p11 = off1 + j, off1 + jn
                faces.extend([3, p00, p10, p11, 3, p00, p11, p01])
        blade_parts.append(pv.PolyData(pts, faces))

    blades_mesh = pv.merge(blade_parts, merge_points=False).extract_surface(algorithm="dataset_surface")
    if not blades_mesh.is_all_triangles:
        blades_mesh = blades_mesh.triangulate()

    if abs(float(prop_cfg.thrust_tilt_deg)) > 1e-9:
        hub_mesh = hub_mesh.rotate_y(-float(prop_cfg.thrust_tilt_deg), point=(x_prop, 0.0, z_off), inplace=False)
        blades_mesh = blades_mesh.rotate_y(-float(prop_cfg.thrust_tilt_deg), point=(x_prop, 0.0, z_off), inplace=False)
    return hub_mesh, blades_mesh


def _build_jet_preview_mesh(
    pf: Any,
    jet: JetConfig | None,
    *,
    tail: TailConfig | None = None,
) -> pv.PolyData | None:
    """Build 3D preview PolyData for micro-turbine or EDF jet nacelle mounted at rear or tail."""
    if jet is None or not jet.enabled:
        return None
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    return _geometry_3d.build_jet_preview_mesh(jet, x_te_root, tail=tail)


_TOOL_ALIASES: dict[str, str] = {
    "select": "select",
    "orbit": "select",
    "probe": "probe",
    "sonde": "probe",
    "sonde ponctuelle": "probe",
    "point probe": "probe",
    "slice": "slice",
    "coupe": "slice",
    "plan de coupe": "slice",
    "plan de coupe dynamique": "slice",
    "streamlines": "streamlines",
    "peigne": "streamlines",
    "rake": "streamlines",
    "ruler": "ruler",
    "regle": "ruler",
    "règle": "ruler",
    "reglage metrique": "ruler",
    "réglage métrique": "ruler",
    "metric": "ruler",
}


def _has_3d_volume_cells(dataset: pv.DataSet | None) -> bool:
    """Return True when dataset contains genuine 3D volumetric cells (VTK type >= 10 or 3D structured grid)."""
    import pyvista as pv

    if dataset is None or getattr(dataset, "n_cells", 0) == 0:
        return False
    if isinstance(dataset, (pv.ImageData, pv.RectilinearGrid, pv.StructuredGrid)):
        dims = getattr(dataset, "dimensions", ())
        return len(dims) == 3 and all(int(d) > 1 for d in dims)
    cell_types = getattr(dataset, "celltypes", None)
    if cell_types is None or len(cell_types) == 0:
        return False
    return bool(np.any(np.asarray(cell_types) >= 10))


def _extract_vlm_spanwise_cl(vlm_spanwise: Mapping[str, Any] | None) -> tuple[np.ndarray, np.ndarray] | None:
    """Extract sorted spanwise |y| stations and section lift coefficients from VLM metrics."""
    if not isinstance(vlm_spanwise, Mapping):
        return None
    y_raw = vlm_spanwise.get("y") if vlm_spanwise.get("y") is not None else vlm_spanwise.get("y_m")
    cl_raw = vlm_spanwise.get("cl") if vlm_spanwise.get("cl") is not None else vlm_spanwise.get("cl_local")
    if y_raw is None or cl_raw is None:
        return None
    y_sp = np.asarray(y_raw, dtype=float).ravel()
    cl_sp = np.asarray(cl_raw, dtype=float).ravel()
    if y_sp.size < 2 or cl_sp.size != y_sp.size:
        return None
    order = np.argsort(np.abs(y_sp))
    return np.abs(y_sp[order]), cl_sp[order]


def _build_preview_flow_volume(
    mesh: pv.PolyData,
    *,
    v_cruise: float = 18.0,
    alpha_deg: float = 3.0,
    vlm_spanwise: Mapping[str, Any] | None = None,
    planform_data: Any | None = None,
    winglets: WingletConfig | None = None,
    dihedral_deg: float = 0.0,
    cl_target: float | None = None,
) -> pv.ImageData:
    """Build a 3D aerodynamic preview velocity field around a wing surface for Peigne streamlines."""
    import pyvista as pv

    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in mesh.bounds)
    span_val = _to_finite(getattr(planform_data, "span", None))
    span = max(0.4, span_val if span_val is not None and span_val > 0.0 else (ymax - ymin))
    chord = max(0.15, xmax - xmin)
    mac_val = _to_finite(getattr(planform_data, "mac", None))
    mac = max(0.12, mac_val if mac_val is not None and mac_val > 0.0 else (0.55 * chord))
    half_span = 0.5 * span
    x_mid = 0.5 * (xmin + xmax)
    z_mid = 0.5 * (zmin + zmax)

    ox0, ox1 = xmin - 0.55 * chord, xmax + 1.15 * span
    oy0, oy1 = ymin - 0.30 * span, ymax + 0.30 * span
    oz0, oz1 = zmin - 0.55 * span - 0.15, zmax + 0.55 * span + 0.15

    nx, ny, nz = 32, 40, 24
    grid = pv.ImageData(
        dimensions=(nx, ny, nz),
        spacing=((ox1 - ox0) / (nx - 1), (oy1 - oy0) / (ny - 1), (oz1 - oz0) / (nz - 1)),
        origin=(ox0, oy0, oz0),
    )
    pts = np.asarray(grid.points, dtype=float)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    v_inf = max(5.0, float(v_cruise))
    alpha_rad = math.radians(float(np.clip(alpha_deg, -20.0, 20.0)))
    vx = np.full_like(x, v_inf * math.cos(alpha_rad))
    vy = np.zeros_like(x)
    vz = np.full_like(x, v_inf * math.sin(alpha_rad))

    spanwise = _extract_vlm_spanwise_cl(vlm_spanwise)
    span_weight = np.ones_like(y)
    if spanwise is not None:
        y_sp, cl_sp = spanwise
        cl_abs = np.abs(cl_sp)
        cl_mean = float(np.mean(cl_abs))
        if math.isfinite(cl_mean) and cl_mean > 1e-4:
            span_weight = np.clip(np.interp(np.abs(y), y_sp, cl_abs) / cl_mean, 0.35, 1.85)

    # Quarter-chord swept lifting line & bound circulation producing upwash ahead, suction above, downwash aft
    dihedral_tan = math.tan(math.radians(float(dihedral_deg)))
    y_abs = np.clip(np.abs(y), 0.0, half_span)
    pf_y = np.asarray(getattr(planform_data, "y", []), dtype=float).ravel() if planform_data is not None else np.array([])
    pf_x = (
        np.asarray(getattr(planform_data, "x_le", []), dtype=float).ravel()
        if planform_data is not None
        else np.array([])
    )
    pf_c = (
        np.asarray(getattr(planform_data, "c", []), dtype=float).ravel() if planform_data is not None else np.array([])
    )
    if pf_y.size >= 2 and pf_x.size == pf_y.size and pf_c.size == pf_y.size:
        x_v = np.interp(y_abs, pf_y, pf_x) + 0.25 * np.interp(y_abs, pf_y, pf_c)
        z_v = y_abs * dihedral_tan
        tip_x_q = float(pf_x[-1]) + 0.25 * float(pf_c[-1])
        tip_z_base = half_span * dihedral_tan
    else:
        x_v = xmin + 0.25 * chord + 0.35 * (y_abs / max(0.1, half_span)) * chord
        z_v = z_mid + y_abs * dihedral_tan
        tip_x_q = xmin + 0.60 * chord
        tip_z_base = z_mid + half_span * dihedral_tan

    cl_eff = (
        float(np.clip(abs(float(cl_target)), 0.20, 1.6))
        if cl_target is not None and math.isfinite(float(cl_target))
        else float(np.clip(2.0 * math.pi * math.sin(alpha_rad) + 0.24, 0.25, 1.4))
    )
    gamma_bound = 0.5 * v_inf * mac * cl_eff
    dx_v = x - x_v
    dz_v = z - z_v
    r2_bound = dx_v**2 + dz_v**2 + (0.08 * mac) ** 2
    span_decay = np.exp(-(np.maximum(0.0, np.abs(y) - half_span) ** 2) / max(1e-6, (0.08 * span) ** 2))
    vx += (gamma_bound / (2.0 * math.pi)) * (dz_v / r2_bound) * span_weight * span_decay
    vz += -(gamma_bound / (2.0 * math.pi)) * (dx_v / r2_bound) * span_weight * span_decay

    # Lamb-Oseen wingtip / winglet vortices rolling down inboard and up outboard in the wake
    if winglets is not None and bool(getattr(winglets, "enabled", False)):
        h_wl = float(getattr(winglets, "height_m", 0.08) or 0.08)
        cant_rad = math.radians(max(5.0, float(getattr(winglets, "cant_angle_deg", 80.0) or 80.0)))
        tip_y = half_span + h_wl / math.tan(cant_rad)
        tip_z = tip_z_base + h_wl
    else:
        tip_y = half_span
        tip_z = tip_z_base

    rc2 = (0.055 * span) ** 2
    gamma_tip = 0.65 * gamma_bound
    wake_gate = 0.5 * (1.0 + np.tanh((x - tip_x_q) / max(0.04, 0.15 * mac)))
    dy_r, dz_r = y - tip_y, z - tip_z
    r2_r = dy_r**2 + dz_r**2 + rc2
    dy_l, dz_l = y + tip_y, z - tip_z
    r2_l = dy_l**2 + dz_l**2 + rc2

    vy += wake_gate * (gamma_tip / (2.0 * math.pi)) * (-dz_r / r2_r + dz_l / r2_l)
    vz += wake_gate * (gamma_tip / (2.0 * math.pi)) * (dy_r / r2_r - dy_l / r2_l)

    # Gentle suction acceleration near the upper wing surface
    dz_m = z - z_mid
    in_span = np.exp(-((y / max(0.1, half_span * 1.05)) ** 4))
    suction_bump = np.exp(-(((x - x_mid) / max(0.08, 0.6 * chord)) ** 2) - (dz_m / max(0.04, 0.20 * chord)) ** 2)
    vx += 0.06 * v_inf * span_weight * in_span * suction_bump * np.where(dz_m >= 0.0, 1.0, -0.4)

    vel = np.column_stack([vx, vy, vz])
    vel_mag = np.linalg.norm(vel, axis=1)
    cp = 1.0 - (vel_mag / v_inf) ** 2
    grid.point_data["Velocity"] = vel
    grid.point_data["Velocity_Magnitude"] = vel_mag
    grid.point_data["Pressure_Coefficient"] = cp
    grid.point_data["Cp"] = cp
    grid.point_data["Mach"] = vel_mag / 340.3
    return grid


class AerodynamicViewportStudio(QWidget):
    """Central 3D Studio Viewport with 4 shading modes, T/N-Panels, HUD, and Pie Menu."""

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
        self._ruler_points: list[tuple[float, float, float]] = []
        self.last_probe_result: dict[str, Any] | None = None
        self._syncing_camera_sliders: bool = False
        self._syncing_tool_controls: bool = False
        self._metric_grid_visible: bool = True
        self._preview_flow_volume: pv.ImageData | None = None
        self._last_vlm_metrics: dict[str, Any] | None = None
        self._last_vlm_panels: dict[str, Any] | None = None

        self.main_surface_actor: Any = None
        self.winglets_actor: Any = None
        self.fins_actor: Any = None
        self.tail_cone_actor: Any = None
        self.prop_hub_actor: Any = None
        self.prop_blades_actor: Any = None
        self.tail_booms_actor: Any = None
        self.tail_empennage_actor: Any = None
        self._propulsion_overlays: dict[str, Any] = {}
        self.propeller_actor: Any = None
        self.jet_nacelle_actor: Any = None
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
        self.vlm_mesh_actor: Any = None
        self.ruler_actors: list[Any] = []
        self.rake_bar_actor: Any = None
        self.rake_seeds_actor: Any = None
        self.rake_vectors_actor: Any = None
        self.slice_plane_actor: Any = None
        self.slice_frame_actor: Any = None
        self.last_cfd_info: dict[str, Any] | None = None
        self.last_cfd_path: str | None = None
        self.studio_lights: list[Any] = []
        self._part_meshes: dict[str, pv.PolyData | None] = {
            "wing": None,
            "winglets": None,
            "fins": None,
            "tail_cone": None,
            "prop_hub": None,
            "prop_blades": None,
            "jet_nacelle": None,
        }
        self._outliner_visibility: dict[str, bool] = {}
        self._outliner_wireframe: dict[str, bool] = {}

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
        self.viewport_3d.show_vtk_probe_osd = False
        self.viewport_3d.camera_bar.hide()
        self.viewport_3d.osd_label.hide()
        host_layout.addWidget(self.viewport_3d)
        root.addWidget(self.viewport_host, stretch=1)

        self.plotter = self.viewport_3d.plotter
        self.interactor = self.plotter.interactor if self.plotter is not None else None
        self.viewport_3d.sig_probe_updated.connect(self._on_probe_updated)
        self.viewport_3d.sig_probe_missed.connect(self._on_probe_missed)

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
        translate_widget_tree(self)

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
        self.t_panel.setObjectName("StudioTPanel")
        self.t_panel.setFixedWidth(42)
        self.t_panel.setStyleSheet(
            "QFrame#StudioTPanel { background-color: #242424; border-right: 1px solid #222222; }"
        )
        t_layout = QVBoxLayout(self.t_panel)
        t_layout.setContentsMargins(4, 8, 4, 8)
        t_layout.setSpacing(6)

        self.tool_group = QButtonGroup(self.t_panel)
        self.tool_group.setExclusive(True)
        self.tool_buttons: dict[str, QPushButton] = {}

        tool_specs = (
            ("select", tr("Sélection / Orbite Caméra (Échap)"), "fa5s.mouse-pointer"),
            ("probe", tr("Sonde Ponctuelle — Cp, |V|, δ (P)"), "fa5s.crosshairs"),
            ("slice", tr("Plan de Coupe Dynamique X/Y/Z (C)"), "fa5s.cut"),
            ("streamlines", tr("Peigne d'Injection de Lignes de Courant (S)"), "fa5s.wind"),
            ("ruler", tr("Réglage Métrique / Règle 3D (M)"), "fa5s.ruler"),
        )
        for key, tip, icon_name in tool_specs:
            btn = QPushButton(self.t_panel)
            btn.setObjectName(f"TPanelBtn_{key}")
            btn.setCheckable(True)
            btn.setFixedSize(32, 32)
            btn.setToolTip(tip)
            ico = studio_icon(icon_name, "#E6E6E6")
            if not ico.isNull():
                btn.setIcon(ico)
            else:
                btn.setText(key[:1].upper())
            btn.setStyleSheet(
                "QPushButton { background-color: #303030; border: 1px solid #222222; border-radius: 4px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #E87D0D; border-color: #E87D0D; color: #1A1A1A; }"
            )
            btn.clicked.connect(lambda _c=False, k=key: self.set_active_tool(k))
            self.tool_group.addButton(btn)
            t_layout.addWidget(btn)
            self.tool_buttons[key] = btn

        self.tool_buttons["select"].setChecked(True)
        t_layout.addStretch(1)

    def _build_n_panel(self) -> None:
        self.n_panel = QFrame(self)
        self.n_panel.setObjectName("StudioNPanel")
        self.n_panel.setFixedWidth(220)
        self.n_panel.setStyleSheet("QFrame#StudioNPanel { background-color: #2A2A2A; border-left: 1px solid #222222; }")
        n_outer = QVBoxLayout(self.n_panel)
        n_outer.setContentsMargins(6, 6, 6, 6)
        n_outer.setSpacing(6)

        hdr = QLabel("N-Panel — Propriétés Vue", self.n_panel)
        hdr.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 11px;")
        n_outer.addWidget(hdr)

        scroll = QScrollArea(self.n_panel)
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_body = QWidget(scroll)
        n_layout = QVBoxLayout(scroll_body)
        n_layout.setContentsMargins(0, 0, 2, 0)
        n_layout.setSpacing(6)

        # Caméra & Focale
        self.sec_cam = CollapsibleSection("Caméra & Projection", expanded=True, parent=scroll_body)
        self.slider_focal_mm = StudioDragSlider("Focale", 45.0, 18.0, 135.0, step=1.0, unit="mm", decimals=0)
        self.slider_fov_deg = StudioDragSlider("Angle FOV", 30.0, 10.0, 75.0, step=1.0, unit="°", decimals=0)
        self.slider_focal_mm.valueChanged.connect(self._on_focal_changed)
        self.slider_fov_deg.valueChanged.connect(self._on_fov_changed)
        self.lbl_cam_matrix = QLabel("Dir: (-0.58, -0.58, -0.58)", self.sec_cam.content_widget)
        self.lbl_cam_matrix.setStyleSheet("color: #9E9E9E; font-size: 10px;")
        self.lbl_cam_matrix.setWordWrap(True)
        self.sec_cam.add_widget(self.slider_focal_mm)
        self.sec_cam.add_widget(self.slider_fov_deg)
        self.sec_cam.add_widget(self.lbl_cam_matrix)
        n_layout.addWidget(self.sec_cam)

        # Plan de coupe actif
        self.sec_clip = CollapsibleSection("Plan de Coupe Actif", expanded=True, parent=scroll_body)
        self.chk_clip_visible = QCheckBox("Afficher plan de coupe", self.sec_clip.content_widget)
        self.chk_clip_visible.setObjectName("NPanelClipVisibleChk")
        self.chk_clip_visible.setChecked(False)
        self.chk_clip_visible.toggled.connect(self._on_clip_visibility_toggled)
        self.combo_clip_axis = QComboBox(self.sec_clip.content_widget)
        self.combo_clip_axis.addItems(["X", "Y", "Z"])
        self.combo_clip_axis.currentTextChanged.connect(self._on_clip_axis_changed)
        self.slider_clip_pos = StudioDragSlider("Position", 0.20, -1.50, 2.00, step=0.02, unit="m")
        self.slider_clip_pos.valueChanged.connect(self._on_clip_slider_changed)
        self.btn_clear_clip = QPushButton("Masquer plan", self.sec_clip.content_widget)
        self.btn_clear_clip.setFixedHeight(22)
        self.btn_clear_clip.clicked.connect(self.clear_slice)
        self.sec_clip.add_widget(self.chk_clip_visible)
        self.sec_clip.add_widget(self.combo_clip_axis)
        self.sec_clip.add_widget(self.slider_clip_pos)
        self.sec_clip.add_widget(self.btn_clear_clip)
        n_layout.addWidget(self.sec_clip)

        # Peigne d'injection de lignes de courant
        self.sec_rake = CollapsibleSection("Peigne Lignes de Courant", expanded=False, parent=scroll_body)
        self.chk_rake_visible = QCheckBox("Afficher peigne & filets", self.sec_rake.content_widget)
        self.chk_rake_visible.setObjectName("NPanelRakeVisibleChk")
        self.chk_rake_visible.setChecked(False)
        self.chk_rake_visible.toggled.connect(self._on_rake_visibility_toggled)
        self.slider_rake_x = StudioDragSlider("Position X", 0.05, -0.50, 1.50, step=0.02, unit="m")
        self.slider_rake_z = StudioDragSlider("Hauteur Z", 0.00, -0.40, 0.40, step=0.01, unit="m")
        self.slider_rake_span = StudioDragSlider("Largeur", 0.95, 0.15, 1.00, step=0.05, unit="b")
        self.slider_rake_n_seeds = StudioDragSlider("Sondes", 24.0, 4.0, 60.0, step=2.0, unit="", decimals=0)
        for sl in (self.slider_rake_x, self.slider_rake_z, self.slider_rake_span, self.slider_rake_n_seeds):
            sl.valueChanged.connect(self._on_rake_param_changed)
        self.sec_rake.add_widget(self.chk_rake_visible)
        self.sec_rake.add_widget(self.slider_rake_x)
        self.sec_rake.add_widget(self.slider_rake_z)
        self.sec_rake.add_widget(self.slider_rake_span)
        self.sec_rake.add_widget(self.slider_rake_n_seeds)
        n_layout.addWidget(self.sec_rake)

        # Réglage métrique / Règle 3D
        self.sec_ruler = CollapsibleSection("Réglage Métrique 3D", expanded=False, parent=scroll_body)
        self.chk_metric_grid = QCheckBox("Grille métrique 3D", self.sec_ruler.content_widget)
        self.chk_metric_grid.setObjectName("NPanelMetricGridChk")
        self.chk_metric_grid.setChecked(True)
        self.chk_metric_grid.toggled.connect(self.set_metric_grid_visible)
        self.lbl_ruler_readout = QLabel("Distance : —", self.sec_ruler.content_widget)
        self.lbl_ruler_readout.setStyleSheet("color: #CCCCCC; font-size: 10px;")
        self.lbl_ruler_readout.setWordWrap(True)
        self.btn_reset_ruler = QPushButton("Effacer mesure", self.sec_ruler.content_widget)
        self.btn_reset_ruler.setFixedHeight(22)
        self.btn_reset_ruler.clicked.connect(self.clear_ruler)
        self.sec_ruler.add_widget(self.chk_metric_grid)
        self.sec_ruler.add_widget(self.lbl_ruler_readout)
        self.sec_ruler.add_widget(self.btn_reset_ruler)
        n_layout.addWidget(self.sec_ruler)

        # Saturation Colormap CFD
        self.sec_cmap = CollapsibleSection("Saturation Colormap CFD", expanded=True, parent=scroll_body)
        self.combo_scalar_field = QComboBox(self.sec_cmap.content_widget)
        self.combo_scalar_field.addItems(list(CFD_SCALAR_FIELDS))
        self.combo_scalar_field.currentTextChanged.connect(self._on_scalar_field_changed)
        self.combo_cmap = QComboBox(self.sec_cmap.content_widget)
        self.combo_cmap.addItems(["viridis", "turbo", "coolwarm", "jet"])
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_changed)
        self.slider_clim_min = StudioDragSlider("Min", -1.20, -5.0, 20.0, step=0.05, unit="")
        self.slider_clim_max = StudioDragSlider("Max", 0.60, -2.0, 40.0, step=0.05, unit="")
        self.slider_clim_min.valueChanged.connect(self._on_clim_changed)
        self.slider_clim_max.valueChanged.connect(self._on_clim_changed)
        self.sec_cmap.add_widget(self.combo_scalar_field)
        self.sec_cmap.add_widget(self.combo_cmap)
        self.sec_cmap.add_widget(self.slider_clim_min)
        self.sec_cmap.add_widget(self.slider_clim_max)
        n_layout.addWidget(self.sec_cmap)

        n_layout.addStretch(1)
        scroll.setWidget(scroll_body)
        n_outer.addWidget(scroll, stretch=1)

    def _apply_studio_chrome(self) -> None:
        """Apply Studio viewport gradient (#1D1D1D -> #2B2B2B), grid (#3A3A3A), and 3-point lighting."""
        import pyvista as pv

        if self.plotter is None:
            return
        if self._dark_mode:
            self.plotter.set_background("#1D1D1D", top="#2B2B2B")
        else:
            self.plotter.set_background("#D6DBE2", top="#EDF0F5")

        try:
            self.plotter.add_axes(interactive=not self.viewport_3d.is_offscreen)
        except (RuntimeError, ValueError, AttributeError, KeyError):
            pass
        try:
            if self._metric_grid_visible:
                self.plotter.show_grid(color="#3A3A3A")
            elif hasattr(self.plotter, "remove_bounds_axes"):
                self.plotter.remove_bounds_axes()
        except (RuntimeError, ValueError, AttributeError, KeyError):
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
        except (RuntimeError, ValueError, AttributeError, KeyError):
            pass

    def _build_internal_structure_meshes(self, design: Any, pf: Any) -> dict[str, pv.PolyData]:
        """Construct X-Ray internal structure meshes: carbon spars, aileron servos, battery, motor."""
        import pyvista as pv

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
            pv.Box(bounds=(x_servo - 0.012, x_servo + 0.012, sy - 0.016, sy + 0.016, -0.007, 0.007)).triangulate()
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
        extra_metrics = {k: params[k] for k in _METRIC_KEYS if k in params and _to_finite(params[k]) is not None}
        self.update_from_vector(vec, metrics=extra_metrics or None)

    def _compute_mass_and_cg_compat(self, pf: Any) -> tuple[float, float, float]:
        """Compute (total_mass_kg, x_cg_m, z_cg_m) compatible before and after Phase-2 merge."""
        mode = self._job.active_propulsion_mode
        prop_arg = self._job.propeller if mode == "propeller" else None
        sig = inspect.signature(compute_mass_and_cg)
        kwargs: dict[str, Any] = {"propeller": prop_arg}
        supports_tail = "tail" in sig.parameters
        supports_jet = "jet" in sig.parameters
        if supports_tail:
            kwargs["tail"] = self._job.tail
        if supports_jet:
            kwargs["jet"] = self._job.jet if mode == "jet" else None
        if "propulsion" in sig.parameters:
            kwargs["propulsion"] = self._job.propulsion

        mb = compute_mass_and_cg(pf, self._job.fins, self._job.mission, **kwargs)
        total_mass = float(mb.total_mass)
        x_cg = float(mb.x_cg)
        z_cg = float(mb.z_cg)

        if not supports_tail and self._job.tail.enabled:
            tail_mp = self._job.tail.mass_properties(pf)
            m_tail = float(tail_mp["mass_kg"])
            if m_tail > 0.0 and total_mass + m_tail > 0.0:
                x_cg = (total_mass * x_cg + m_tail * float(tail_mp["x_cg_m"])) / (total_mass + m_tail)
                z_cg = (total_mass * z_cg + m_tail * float(tail_mp["z_cg_m"])) / (total_mass + m_tail)
                total_mass += m_tail

        if not supports_jet and mode == "jet" and self._job.jet.enabled:
            jet_mp = self._job.jet.mass_properties(pf, tail=self._job.tail)
            m_dry = float(jet_mp["dry_mass_kg"])
            m_fuel = float(jet_mp["fuel_mass_kg"])
            x_fuel = float(pf.x_le[0]) + 0.45 * float(pf.c[0])
            m_add = m_dry + m_fuel
            if m_add > 0.0 and total_mass + m_add > 0.0:
                x_cg = (total_mass * x_cg + m_dry * float(jet_mp["x_jet_m"]) + m_fuel * x_fuel) / (total_mass + m_add)
                z_cg = (total_mass * z_cg + m_dry * float(jet_mp["z_jet_m"])) / (total_mass + m_add)
                total_mass += m_add

        return total_mass, x_cg, z_cg

    def _component_actor_specs(self) -> list[tuple[str, str, str, str, dict[str, Any]]]:
        """Return (part_key, actor_attr, actor_name, default_color, material_kwargs) tuples."""
        return [
            ("wing", "main_surface_actor", "studio_wing_surface", "#CFCFCF", {}),
            ("winglets", "winglets_actor", "studio_winglets", "#D4D8DF", {}),
            ("fins", "fins_actor", "studio_fins", "#D6DCE5", {}),
            ("tail_cone", "tail_cone_actor", "studio_tail_cone", "#B8C1CE", {}),
            ("tail_booms", "tail_booms_actor", "studio_tail_booms", "#7C8BA0", {}),
            ("tail_empennage", "tail_empennage_actor", "studio_tail_empennage", "#D6DCE5", {}),
            ("prop_hub", "prop_hub_actor", "studio_prop_hub", "#94A3B8", {"metallic": 0.35, "roughness": 0.4}),
            ("prop_blades", "prop_blades_actor", "studio_prop_blades", "#475569", {}),
            ("jet_nacelle", "jet_nacelle_actor", "studio_jet_nacelle", "#64748B", {"metallic": 0.4, "roughness": 0.35}),
        ]

    def _rebuild_from_design_vector(
        self,
        vector: Sequence[float],
        *,
        metrics: Mapping[str, Any] | None = None,
        reset_camera: bool = False,
    ) -> None:
        import pyvista as pv

        if self.plotter is None:
            return
        vec = np.asarray(vector, dtype=float)
        design = decode(vec, self._job.param_mode, self._job.mission)
        pf = planform(design)
        if self._job.mass_breakdown.uses_detailed_inventory or self._job.mission.edf_spacing_m:
            balance = compute_mass_and_cg(pf, self._job)
            total_mass = balance.total_mass
            x_cg_val, y_cg_val, z_cg_val = balance.x_cg, balance.y_cg, balance.z_cg
        else:
            total_mass, x_cg_val, z_cg_val = self._compute_mass_and_cg_compat(pf)
            y_cg_val = 0.0
        x_np_est = float(pf.x_mac_le + 0.25 * pf.mac)
        sm_est = float((x_np_est - x_cg_val) / max(pf.mac, 1e-6) * 100.0)

        dihedral = float(getattr(design, "dihedral_deg", 0.0) or 0.0)
        v_cruise = float(self._job.mission.v_cruise)
        mode = self._job.active_propulsion_mode

        wing_mesh = build_fast_aircraft_preview_mesh(
            design,
            mission=self._job.mission,
            winglets=None,
            fins=None,
            propeller=None,
        )
        winglets_mesh = _build_winglet_preview_mesh(pf, self._job.winglets, wing=wing_mesh, dihedral_deg=dihedral)
        tail = self._job.tail
        tail_parts = (
            build_afterbody_preview_parts(tail, float(pf.x_le[0] + pf.c[0]))
            if tail.enabled and tail.afterbody is not None
            else {"tail_cone": _build_tail_preview_mesh(pf, tail)}
        )
        fins_mesh = None
        fin_warning = ""
        if self._job.fins.enabled:
            try:
                fins_mesh = build_fins_preview_mesh(
                    design, self._job.fins, self._job.mission.thickness_ratio, dihedral, tail
                )
            except DroneOptPhysicsError as exc:
                fin_warning = str(exc)
            else:
                fins = self._job.fins
                if fins.is_twin and (mount := fins.twin_mount(pf)) is not None:
                    x, y = mount
                    requested_x = np.interp(y, pf.y, pf.x_le + fins.x_offset_fraction * pf.c)
                    if abs(y - fins.resolve_y_offset_m(pf.span / 2)) > 1e-6 or abs(x - requested_x) > 1e-6:
                        fin_warning = f"Dérives ajustées · X {x:.3f} m · Y ±{y:.3f} m"
        self.hud_overlay.lbl_fin_mount.setText(fin_warning)
        self.hud_overlay.lbl_fin_mount.setVisible(bool(fin_warning))
        self.hud_overlay.adjustSize()
        if mode == "propeller":
            prop_hub_mesh, prop_blades_mesh = _build_propeller_split_meshes(
                pf,
                self._job.propeller,
                tail=self._job.tail,
            )
            jet_mesh = None
        elif mode == "jet":
            prop_hub_mesh, prop_blades_mesh = None, None
            jet_mesh = _build_jet_preview_mesh(pf, self._job.jet, tail=self._job.tail)
        else:
            prop_hub_mesh, prop_blades_mesh, jet_mesh = None, None, None

        part_meshes: dict[str, pv.PolyData | None] = {
            "wing": wing_mesh,
            "winglets": winglets_mesh,
            "fins": fins_mesh,
            **tail_parts,
            "prop_hub": prop_hub_mesh,
            "prop_blades": prop_blades_mesh,
            "jet_nacelle": jet_mesh,
        }
        active_parts: list[pv.PolyData] = []
        for part_mesh in part_meshes.values():
            if part_mesh is not None and part_mesh.n_points > 0:
                _populate_preview_cfd_fields(part_mesh, v_cruise=v_cruise)
                active_parts.append(part_mesh)
        self._part_meshes = part_meshes

        if len(active_parts) > 1:
            merged_mesh = pv.merge(active_parts, merge_points=False).extract_surface(algorithm="dataset_surface")
            if not merged_mesh.is_all_triangles:
                merged_mesh = merged_mesh.triangulate()
        else:
            merged_mesh = wing_mesh.copy()
        _populate_preview_cfd_fields(merged_mesh, v_cruise=v_cruise)

        self.last_cfd_path = None
        self.viewport_3d.mesh_surface = merged_mesh
        self.viewport_3d.mesh_volume = merged_mesh
        self._preview_flow_volume = None
        self.viewport_3d.active_scalar = (
            self._active_cfd_field if self._active_cfd_field in merged_mesh.point_data else "Pressure_Coefficient"
        )
        self.viewport_3d.active_cmap = self.combo_cmap.currentText() or "viridis"

        self.viewport_3d._clear_analysis_overlays()
        self._reset_tool_actor_refs()
        self.plotter.clear()
        self._propulsion_overlays.clear()
        self.vlm_mesh_actor = None
        self.winglets_actor = None
        self.fins_actor = None
        self.tail_cone_actor = None
        self.prop_hub_actor = None
        self.prop_blades_actor = None
        self.propeller_actor = None
        self.jet_nacelle_actor = None
        self._apply_studio_chrome()
        self._sync_tool_slider_bounds()

        for part_key, actor_attr, actor_name, default_col, mat_kw in self._component_actor_specs():
            pm = part_meshes.get(part_key)
            if pm is not None and pm.n_cells > 0:
                actor = self.plotter.add_mesh(
                    pm,
                    color=default_col,
                    smooth_shading=True,
                    show_scalar_bar=False,
                    name=actor_name,
                    **mat_kw,
                )
            else:
                actor = None
            setattr(self, actor_attr, actor)
        self.propeller_actor = self.prop_blades_actor

        self._build_propulsion_overlays(pf, mode)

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
        self.cg_position = (float(x_cg_val), float(y_cg_val), float(z_cg_val))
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
            "mass": float(total_mass),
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
        import pyvista as pv

        self._last_vlm_metrics = dict(metrics)
        self._last_vlm_panels = dict(vlm_panels) if vlm_panels is not None else None
        self._preview_flow_volume = None
        self.update_hud_metrics(metrics)

        if self.plotter is None:
            return

        x_cg_raw = _to_finite(metrics.get("x_cg_m"))
        y_cg, z_cg = 0.0, self.cg_position[2]
        if self._job.mass_breakdown.uses_detailed_inventory or self._job.mission.edf_spacing_m:
            x_cg_raw = _to_finite(metrics.get("physical_cg_x_m"))
            y_cg, z_cg = self.cg_position[1:]
        x_np_raw = _to_finite(metrics.get("x_np_m"))
        span_raw = _to_finite(metrics.get("span_m")) or _to_finite(metrics.get("span")) or 1.6
        marker_r = max(0.010, 0.014 * span_raw)
        changed_scene = False

        if x_cg_raw is not None:
            self.cg_position = (x_cg_raw, y_cg, z_cg)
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

        if vlm_panels and all(k in vlm_panels for k in ("front_left", "front_right", "back_right", "back_left")):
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
        fallback_x_te: float | None = None
        try:
            design = decode(self._current_vector, self._job.param_mode, self._job.mission)
            pf = planform(design)
            fallback_x_te = float(pf.x_le[0]) + float(pf.c[0])
        except (ValueError, TypeError, KeyError, IndexError):
            fallback_x_te = None
        fallback_tail = self._job.tail if self._job.tail.enabled else None
        fallback_prop = (
            self._job.propeller
            if (self._job.active_propulsion_mode == "propeller" and self._job.propeller.enabled)
            else None
        )

        meta = load_cfd_case_metadata(vtu_path)
        resolved_x_te = fallback_x_te
        resolved_tail = fallback_tail
        prop_cfg = fallback_prop
        if isinstance(meta, Mapping):
            ref_meta = meta.get("reference")
            if isinstance(ref_meta, Mapping) and ref_meta.get("x_te_root_m") is not None:
                cand_x = _to_finite(ref_meta.get("x_te_root_m"))
                if cand_x is not None:
                    resolved_x_te = cand_x
            if isinstance(meta.get("tail"), Mapping):
                try:
                    resolved_tail = _resolve_tail_config(meta["tail"])
                except (ValueError, TypeError, KeyError):
                    resolved_tail = fallback_tail
            meta_mode = str(meta.get("propulsion_mode") or "").strip().lower()
            if meta_mode in {"none", "jet"}:
                prop_cfg = None
            elif meta_mode == "propeller" and isinstance(meta.get("propeller"), Mapping):
                try:
                    resolved_prop = _resolve_propeller_config(meta["propeller"])
                    prop_cfg = resolved_prop if (resolved_prop is not None and resolved_prop.enabled) else None
                except (ValueError, TypeError, KeyError):
                    prop_cfg = fallback_prop

        info = self.viewport_3d.load_flow_results(
            vtu_path,
            propeller_cfg=prop_cfg,
            tail=resolved_tail,
            x_te_root=resolved_x_te,
            cmap=self.combo_cmap.currentText() or "viridis",
        )
        if self.plotter is not None:
            try:
                self.plotter.remove_actor("flow_surface")
            except (RuntimeError, ValueError, AttributeError, KeyError):
                pass
        self.last_cfd_info = dict(info)
        self.last_cfd_path = str(vtu_path)
        self._preview_flow_volume = None
        self._part_meshes = dict.fromkeys(self._part_meshes)
        self.winglets_actor = None
        self.fins_actor = None
        self.tail_cone_actor = None
        self.prop_hub_actor = None
        self.tail_booms_actor = None
        self.tail_empennage_actor = None
        for overlay in self._propulsion_overlays.values():
            self._safe_remove_actor(overlay)
        self._propulsion_overlays.clear()
        self.prop_blades_actor = self.viewport_3d.current_propeller_actor
        self.propeller_actor = self.viewport_3d.current_propeller_actor
        self.jet_nacelle_actor = None
        self._reset_tool_actor_refs()
        self._sync_tool_slider_bounds(force_reset=True)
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

    def _build_propulsion_overlays(self, pf: Any, mode: str) -> None:
        """Create display-only propeller disk or civil EDF body marker."""
        import pyvista as pv

        if self.plotter is None:
            return
        if mode == "propeller":
            prop = self._job.propeller
            placement = prop.mass_properties(pf, tail=self._job.tail)
            angle = np.radians(prop.thrust_tilt_deg)
            mesh = pv.Disc(
                center=(placement["x_prop_m"], 0, placement["z_offset_m"]),
                inner=prop.hub_diameter_m / 2,
                outer=prop.diameter_m / 2,
                normal=(float(np.cos(angle)), 0, float(np.sin(angle))),
                c_res=64,
            )
            key, color = "actuator_disk", "#70A8E8"
        elif mode == "jet" and self._job.jet.subtype == "edf":
            jet = self._job.jet
            placement = jet.mass_properties(pf, tail=self._job.tail)
            center = (placement["x_jet_m"], 0, placement["z_jet_m"])
            mesh = pv.Cylinder(
                center=center,
                direction=(1, 0, 0),
                radius=0.45 * jet.inlet_diameter_m,
                height=0.65 * jet.nacelle_length_m,
            )
            mesh.rotate_y(-jet.thrust_tilt_deg, point=center, inplace=True)
            if jet.pair_spacing_m:
                left, right = jet.lateral_centers
                mesh = mesh.translate((0, left, 0), inplace=False).merge(mesh.translate((0, right, 0), inplace=False))
            key, color = "engine_envelope", "#E87D0D"
        else:
            return
        self._propulsion_overlays[key] = self.plotter.add_mesh(
            mesh,
            name=f"studio_{key}",
            color=color,
            opacity=0.4,
            pickable=False,
            reset_camera=False,
            render=False,
        )

    def set_import_ghost(self, enabled: bool, payload: object) -> None:
        """Replace only the translucent import actor and leave the primary mesh intact."""
        import pyvista as pv

        if self.plotter is None:
            return
        self._safe_remove_actor("studio_import_ghost")
        if enabled and isinstance(payload, dict) and isinstance(mesh := payload.get("mesh"), pv.PolyData):
            self.plotter.add_mesh(
                mesh,
                name="studio_import_ghost",
                color="#E87D0D" if payload.get("warning") else "#4772B3",
                opacity=0.35,
                pickable=False,
                reset_camera=False,
                render=False,
            )
        self._apply_import_ghost_shading()
        self._apply_outliner_overrides()
        self.plotter.render()

    def _apply_import_ghost_shading(self) -> None:
        """Match global representation while preserving the ghost material and opacity."""
        for actor in self._resolve_actors_for_key("import_ghost"):
            prop = actor.GetProperty()
            if self._shading_mode == "Wireframe":
                prop.SetRepresentationToWireframe()
            else:
                prop.SetRepresentationToSurface()

    def _safe_remove_actor(self, actor_or_name: Any) -> None:
        """Remove a studio VTK actor cleanly without raising if absent."""
        self.viewport_3d._safe_remove_actor(actor_or_name)

    def _reset_tool_actor_refs(self) -> None:
        """Reset cached references to transient tool VTK actors after plotter.clear()."""
        self.ruler_actors = []
        self._ruler_points = []
        self._last_ruler_point = None
        self.rake_bar_actor = None
        self.rake_seeds_actor = None
        self.rake_vectors_actor = None
        self.slice_plane_actor = None
        self.slice_frame_actor = None
        if hasattr(self, "chk_clip_visible"):
            self._syncing_tool_controls = True
            try:
                self.chk_clip_visible.setChecked(False)
                self.chk_rake_visible.setChecked(False)
                self.lbl_ruler_readout.setText(tr("Distance : —"))
            finally:
                self._syncing_tool_controls = False

    def _active_scene_bounds(self) -> tuple[float, float, float, float, float, float] | None:
        """Return aircraft-scale finite 3D bounds, preferring surface over farfield volume."""
        ds = (
            self.viewport_3d.mesh_surface
            if (self.viewport_3d.mesh_surface is not None and self.viewport_3d.mesh_surface.n_points > 0)
            else self.viewport_3d.mesh_volume
        )
        if ds is None or ds.n_points == 0:
            return None
        bounds = tuple(float(v) for v in ds.bounds)
        if len(bounds) != 6 or not all(math.isfinite(v) for v in bounds):
            return None

        # Guard against farfield-only datasets where mesh_surface itself is the outer boundary.
        if _has_3d_volume_cells(self.viewport_3d.mesh_volume):
            try:
                pf = planform(decode(self._current_vector, self._job.param_mode, self._job.mission))
                span_pf = max(0.4, float(pf.span))
                if (bounds[3] - bounds[2]) > 4.0 * span_pf:
                    x0 = float(np.min(pf.x_le))
                    x_te = float(pf.x_le[0]) + float(pf.c[0])
                    tail = self._job.tail
                    if tail.enabled and tail.afterbody is not None:
                        ab = tail.afterbody
                        if ab.architecture in {"single_boom", "twin_boom"}:
                            tail_len = max(float(ab.length_m), float(ab.boom_length_m) + float(ab.panel_chord_m))
                        else:
                            tail_len = float(ab.length_m)
                    elif tail.enabled:
                        tail_len = float(tail.length_m)
                    else:
                        tail_len = 0.0
                    bounds = (
                        x0,
                        max(float(np.max(pf.x_le + pf.c)), x_te + tail_len),
                        -0.5 * span_pf,
                        0.5 * span_pf,
                        -0.10 * span_pf,
                        0.15 * span_pf,
                    )
            except (ValueError, TypeError, KeyError, IndexError):
                pass

        prop_mesh = self.viewport_3d.propeller_mesh
        if prop_mesh is not None and prop_mesh.n_points > 0:
            pb = tuple(float(v) for v in prop_mesh.bounds)
            if len(pb) == 6 and all(math.isfinite(v) for v in pb):
                bounds = (
                    min(bounds[0], pb[0]),
                    max(bounds[1], pb[1]),
                    min(bounds[2], pb[2]),
                    max(bounds[3], pb[3]),
                    min(bounds[4], pb[4]),
                    max(bounds[5], pb[5]),
                )
        return bounds

    def _slice_window_bounds(
        self,
        bounds: tuple[float, float, float, float, float, float],
    ) -> tuple[float, float, float, float, float, float]:
        """Compute a local wind-tunnel cutting window matched to aircraft bounds."""
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
        dx = max(0.25, (xmax - xmin) * 1.20)
        dy = max(0.25, (ymax - ymin) * 1.18)
        dz = max(0.22, max((zmax - zmin) * 1.50, 0.30 * (ymax - ymin)))
        return (
            cx - 0.5 * dx,
            cx + 0.5 * dx,
            cy - 0.5 * dy,
            cy + 0.5 * dy,
            cz - 0.5 * dz,
            cz + 0.5 * dz,
        )

    def _sync_tool_slider_bounds(self, *, force_reset: bool = False) -> None:
        """Align N-Panel slice and rake slider bounds with the active 3D scene bounds."""
        bounds = self._active_scene_bounds()
        if bounds is None or not hasattr(self, "slider_clip_pos"):
            return
        xmin, xmax, ymin, ymax, zmin, zmax = bounds
        span_x = max(0.05, xmax - xmin)
        span_z = max(0.05, zmax - zmin)
        has_3d_cfd = _has_3d_volume_cells(self.viewport_3d.mesh_volume)

        axis = (self.combo_clip_axis.currentText() or "X").strip().upper()
        ax_map = {"X": (xmin, xmax), "Y": (ymin, ymax), "Z": (zmin, zmax)}
        lo, hi = ax_map.get(axis, (xmin, xmax))
        pad = max(0.02, 0.05 * (hi - lo))

        self._syncing_tool_controls = True
        try:
            self.slider_clip_pos.set_range(lo - pad, hi + pad)
            if force_reset or not (lo - pad <= self.slider_clip_pos.value <= hi + pad):
                self.slider_clip_pos.set_value_silent(0.5 * (lo + hi))

            self.slider_rake_x.set_range(xmin - 0.35 * span_x, xmax + 0.50 * span_x)
            default_x = (xmin - 0.08 * span_x) if has_3d_cfd else (xmin + 0.10 * span_x)
            if force_reset or not (self.slider_rake_x.min_val <= self.slider_rake_x.value <= self.slider_rake_x.max_val):
                self.slider_rake_x.set_value_silent(default_x)

            self.slider_rake_z.set_range(zmin - 0.60 * span_z - 0.15, zmax + 0.60 * span_z + 0.15)
            z_mid = 0.5 * (zmin + zmax)
            if force_reset or not (self.slider_rake_z.min_val <= self.slider_rake_z.value <= self.slider_rake_z.max_val):
                self.slider_rake_z.set_value_silent(z_mid)
        finally:
            self._syncing_tool_controls = False

    def _resolve_streamline_dataset(self) -> pv.DataSet | None:
        """Return real 3D CFD volume when loaded, or a lightweight preview flow volume around the wing."""
        if _has_3d_volume_cells(self.viewport_3d.mesh_volume):
            return self.viewport_3d.mesh_volume
        surf = self.viewport_3d.mesh_surface
        if surf is None or surf.n_points == 0:
            return None
        if self._preview_flow_volume is None:
            v_inf = float(getattr(self._job.mission, "v_cruise", 16.0) or 16.0)
            alpha_deg = float(getattr(self._job.mission, "alpha_deg", 3.0) or 3.0)
            metrics = self._last_vlm_metrics if isinstance(self._last_vlm_metrics, Mapping) else {}
            vlm_span = metrics.get("spanwise") if isinstance(metrics.get("spanwise"), Mapping) else None
            cl_target = _to_finite(metrics.get("CL_cruise"))
            if cl_target is None:
                cl_target = _to_finite(metrics.get("CL"))
            try:
                design = decode(self._current_vector, self._job.param_mode)
                pf = planform(design)
                dihedral_deg = float(getattr(design, "dihedral_deg", 0.0) or 0.0)
            except (ValueError, TypeError, KeyError, IndexError):
                pf = None
                dihedral_deg = 0.0
            self._preview_flow_volume = _build_preview_flow_volume(
                surf,
                v_cruise=v_inf,
                alpha_deg=alpha_deg,
                vlm_spanwise=vlm_span,
                planform_data=pf,
                winglets=self._job.winglets,
                dihedral_deg=dihedral_deg,
                cl_target=cl_target,
            )
        return self._preview_flow_volume

    def _render_slice_plane_gizmo(self, axis: str, pos_m: float) -> None:
        """Render a translucent cutting-plane quad and orange border outline at the active slice."""
        import pyvista as pv

        if self.plotter is None:
            return
        self._safe_remove_actor(self.slice_plane_actor)
        self._safe_remove_actor("studio_slice_plane")
        self._safe_remove_actor(self.slice_frame_actor)
        self._safe_remove_actor("studio_slice_frame")
        self.slice_plane_actor = None
        self.slice_frame_actor = None

        bounds = self._active_scene_bounds()
        if bounds is None:
            return
        wx0, wx1, wy0, wy1, wz0, wz1 = self._slice_window_bounds(bounds)
        cx, cy, cz = 0.5 * (wx0 + wx1), 0.5 * (wy0 + wy1), 0.5 * (wz0 + wz1)
        dx, dy, dz = wx1 - wx0, wy1 - wy0, wz1 - wz0

        ax = str(axis).strip().upper()
        if ax == "Y":
            plane = pv.Plane(
                center=(cx, float(pos_m), cz), direction=(0, 1, 0), i_size=dz, j_size=dx, i_resolution=1, j_resolution=1
            )
        elif ax == "Z":
            plane = pv.Plane(
                center=(cx, cy, float(pos_m)), direction=(0, 0, 1), i_size=dx, j_size=dy, i_resolution=1, j_resolution=1
            )
        else:
            plane = pv.Plane(
                center=(float(pos_m), cy, cz), direction=(1, 0, 0), i_size=dz, j_size=dy, i_resolution=1, j_resolution=1
            )

        self.slice_plane_actor = self.plotter.add_mesh(
            plane,
            color="#E87D0D",
            opacity=0.14,
            lighting=False,
            show_scalar_bar=False,
            pickable=False,
            reset_camera=False,
            name="studio_slice_plane",
        )
        border = plane.extract_feature_edges(boundary_edges=True, feature_edges=False, manifold_edges=False)
        if border.n_cells > 0:
            self.slice_frame_actor = self.plotter.add_mesh(
                border,
                color="#E87D0D",
                line_width=2.0,
                lighting=False,
                show_scalar_bar=False,
                pickable=False,
                reset_camera=False,
                name="studio_slice_frame",
            )

    def clear_slice(self) -> None:
        """Remove dynamic slice contour, glyphs, and translucent plane gizmo cleanly."""
        self.viewport_3d.clear_slice()
        self._safe_remove_actor(self.slice_plane_actor)
        self._safe_remove_actor("studio_slice_plane")
        self._safe_remove_actor(self.slice_frame_actor)
        self._safe_remove_actor("studio_slice_frame")
        self.slice_plane_actor = None
        self.slice_frame_actor = None
        if hasattr(self, "chk_clip_visible"):
            self._syncing_tool_controls = True
            try:
                self.chk_clip_visible.setChecked(False)
            finally:
                self._syncing_tool_controls = False
        if self._active_tool not in {"probe", "ruler"}:
            self.hud_overlay.set_probe_text("")
        if self.plotter is not None:
            self.plotter.render()

    def clear_streamlines(self) -> None:
        """Remove Peigne rake geometry, seed markers, VLM vectors, and streamline tubes cleanly."""
        self.viewport_3d.clear_streamlines()
        self._safe_remove_actor(self.rake_bar_actor)
        self._safe_remove_actor("studio_rake_bar")
        self._safe_remove_actor(self.rake_seeds_actor)
        self._safe_remove_actor("studio_rake_seeds")
        self._safe_remove_actor(self.rake_vectors_actor)
        self._safe_remove_actor("studio_rake_vectors")
        self.rake_bar_actor = None
        self.rake_seeds_actor = None
        self.rake_vectors_actor = None
        if hasattr(self, "chk_rake_visible"):
            self._syncing_tool_controls = True
            try:
                self.chk_rake_visible.setChecked(False)
            finally:
                self._syncing_tool_controls = False
        if self._active_tool not in {"probe", "ruler"}:
            self.hud_overlay.set_probe_text("")
        if self.plotter is not None:
            self.plotter.render()

    def clear_probe(self) -> None:
        """Remove point-probe VTK marker and clear HUD probe readout."""
        self.viewport_3d.enable_point_probe(False)
        self.viewport_3d.clear_probe()
        self.last_probe_result = None
        if self._active_tool != "ruler":
            self.hud_overlay.set_probe_text("")

    def clear_ruler(self) -> None:
        """Remove all 3D metric ruler spheres, ticks, line tubes, 3D label, and HUD readout cleanly."""
        for actor in list(self.ruler_actors):
            self._safe_remove_actor(actor)
        for name in (
            "studio_ruler_p1",
            "studio_ruler_p2",
            "studio_ruler_line",
            "studio_ruler_ticks",
            "studio_ruler_label",
        ):
            self._safe_remove_actor(name)
        self.ruler_actors = []
        self._ruler_points = []
        self._last_ruler_point = None
        if hasattr(self, "lbl_ruler_readout"):
            self.lbl_ruler_readout.setText(tr("Distance : —"))
        if self._active_tool != "probe":
            self.hud_overlay.set_probe_text("")
        if self.plotter is not None:
            self.plotter.render()

    def _reset_ruler_on_right_click(self) -> None:
        """Reset active ruler measurement on right-click while keeping the ruler tool armed."""
        self.clear_ruler()
        self.hud_overlay.set_probe_text(tr("Règle 3D : mesure réinitialisée — cliquez P1 (Échap pour quitter)"))

    def clear_tool_overlays(self, *, keep_tool: str | None = None) -> None:
        """Cleanly remove/hide VTK overlays for all T-Panel tools other than keep_tool."""
        if keep_tool != "ruler":
            self.clear_ruler()
        if keep_tool != "probe":
            self.clear_probe()
        if keep_tool != "slice":
            self.clear_slice()
        if keep_tool != "streamlines":
            self.clear_streamlines()
        if keep_tool != "ruler":
            self.viewport_3d.point_pick_callback = None
        if keep_tool in (None, "select"):
            self.hud_overlay.set_probe_text("")

    def set_metric_grid_visible(self, visible: bool) -> bool:
        """Show or hide the 3D metric coordinate grid and keep N-Panel checkbox synchronized."""
        self._metric_grid_visible = bool(visible)
        if hasattr(self, "chk_metric_grid") and self.chk_metric_grid.isChecked() != self._metric_grid_visible:
            self.chk_metric_grid.blockSignals(True)
            self.chk_metric_grid.setChecked(self._metric_grid_visible)
            self.chk_metric_grid.blockSignals(False)
        if self.plotter is not None:
            try:
                if self._metric_grid_visible:
                    self.plotter.show_grid(color="#3A3A3A")
                elif hasattr(self.plotter, "remove_bounds_axes"):
                    self.plotter.remove_bounds_axes()
                self.plotter.render()
            except (RuntimeError, ValueError, AttributeError, KeyError):
                pass
        return self._metric_grid_visible

    def apply_slice(self, axis: str, fraction: float, visible: bool = True) -> Any:
        """Slice the loaded CFD volume or assembled surface mesh along X/Y/Z at fraction in [0, 1]."""
        if not visible:
            self.clear_slice()
            return None
        if self.viewport_3d.mesh_volume is None and self.viewport_3d.mesh_surface is not None:
            self.viewport_3d.mesh_volume = self.viewport_3d.mesh_surface
        bounds = self._active_scene_bounds()
        if bounds is None or (self.viewport_3d.mesh_volume is None and self.viewport_3d.mesh_surface is None):
            return None
        ax = str(axis).strip().upper()
        if ax not in {"X", "Y", "Z"}:
            ax = "X"
        ax_idx = {"X": 0, "Y": 2, "Z": 4}[ax]
        lo, hi = float(bounds[ax_idx]), float(bounds[ax_idx + 1])
        pos = lo + float(np.clip(fraction, 0.0, 1.0)) * (hi - lo)

        self._syncing_tool_controls = True
        try:
            self.combo_clip_axis.setCurrentText(ax)
            pad = max(0.02, 0.05 * (hi - lo))
            self.slider_clip_pos.set_range(lo - pad, hi + pad)
            self.slider_clip_pos.set_value_silent(pos)
            self.chk_clip_visible.setChecked(True)
        finally:
            self._syncing_tool_controls = False

        return self._apply_slice_at_position(ax, pos)

    def _apply_slice_at_position(self, axis: str, pos_m: float) -> Any:
        """Update orthogonal slice contour and translucent plane gizmo at pos_m along axis."""
        if self.viewport_3d.mesh_volume is None and self.viewport_3d.mesh_surface is not None:
            self.viewport_3d.mesh_volume = self.viewport_3d.mesh_surface
        if self.plotter is None or self.viewport_3d.mesh_volume is None:
            return None
        ax = str(axis).strip().upper()
        if ax not in {"X", "Y", "Z"}:
            ax = "X"
        bounds = self._active_scene_bounds()
        has_3d_cfd = _has_3d_volume_cells(self.viewport_3d.mesh_volume)
        clip_box = self._slice_window_bounds(bounds) if (bounds is not None and has_3d_cfd) else None
        self._render_slice_plane_gizmo(ax, float(pos_m))
        res = self.viewport_3d.update_orthogonal_slice(
            ax,
            float(pos_m),
            scalar=self._active_cfd_field,
            cmap=self.combo_cmap.currentText() or "coolwarm",
            clip_bounds=clip_box,
        )
        mode_tag = "CFD" if has_3d_cfd else "coupe"
        self.hud_overlay.set_probe_text(
            tr(f"Plan de coupe : {ax} = {float(pos_m):.3f} m ({float(pos_m) * 1e3:.0f} mm, {mode_tag})")
        )
        return res

    def _render_vlm_spanwise_rake_vectors(
        self,
        seed_points: np.ndarray,
        span_y: float,
    ) -> Any:
        """Render spanwise aerodynamic lift/velocity vector arrows along the Peigne rake when no CFD volume exists."""
        import pyvista as pv

        if self.plotter is None or seed_points.size == 0:
            return None
        self._safe_remove_actor(self.rake_vectors_actor)
        self._safe_remove_actor("studio_rake_vectors")
        self.rake_vectors_actor = None

        y_vals = seed_points[:, 1]
        half_span = max(0.1, 0.5 * float(span_y))
        vlm_span = self._last_vlm_metrics.get("spanwise") if isinstance(self._last_vlm_metrics, Mapping) else None
        v_inf = max(5.0, float(getattr(self._job.mission, "v_cruise", 16.0) or 16.0))
        alpha_rad = math.radians(float(getattr(self._job.mission, "alpha_deg", 3.0) or 3.0))

        cl_local: np.ndarray | None = None
        spanwise = _extract_vlm_spanwise_cl(vlm_span)
        if spanwise is not None:
            y_sp, cl_sp = spanwise
            cl_local = np.interp(np.abs(y_vals), y_sp, cl_sp)

        if cl_local is None:
            # Elliptical preview lift profile modulated by flight incidence
            cl_scale = max(0.20, 0.45 + 0.08 * math.degrees(alpha_rad))
            cl_local = cl_scale * np.sqrt(np.clip(1.0 - (y_vals / (half_span * 1.02)) ** 2, 0.05, 1.0))

        vx = np.full(len(y_vals), 0.35 * v_inf)
        vy = np.zeros(len(y_vals))
        vz = np.maximum(0.15, np.abs(cl_local)) * v_inf * 0.45
        vec = np.column_stack([vx, vy, vz])

        cloud = pv.PolyData(seed_points)
        cloud["VLM_Vector"] = vec
        cloud["VLM_CL"] = cl_local
        max_mag = float(np.max(np.linalg.norm(vec, axis=1))) if len(vec) else 1.0
        scale = (0.10 * max(0.4, span_y)) / max(max_mag, 1e-6)
        arrows = cloud.glyph(orient="VLM_Vector", scale="VLM_Vector", factor=scale)
        if arrows.n_cells > 0:
            self.rake_vectors_actor = self.plotter.add_mesh(
                arrows,
                scalars="VLM_CL",
                cmap=self.combo_cmap.currentText() or "turbo",
                show_scalar_bar=False,
                pickable=False,
                reset_camera=False,
                name="studio_rake_vectors",
            )
        return self.rake_vectors_actor

    def update_streamline_rake(
        self,
        *,
        x_pos: float | None = None,
        z_pos: float | None = None,
        span_fraction: float | None = None,
        n_seeds: int | None = None,
        visible: bool = True,
    ) -> Any:
        """Render the 3D injection rake (Peigne) and integrate velocity streamlines or VLM vector rake."""
        import pyvista as pv

        if not visible:
            self.clear_streamlines()
            return None
        if self.plotter is None:
            return None
        bounds = self._active_scene_bounds()
        if bounds is None:
            return None
        xmin, xmax, ymin, ymax, _zmin, _zmax = bounds
        span_y = max(0.20, ymax - ymin)
        y_mid = 0.5 * (ymin + ymax)
        x_val = float(self.slider_rake_x.value) if x_pos is None else float(x_pos)
        z_val = float(self.slider_rake_z.value) if z_pos is None else float(z_pos)
        frac = float(np.clip(self.slider_rake_span.value if span_fraction is None else span_fraction, 0.10, 1.0))
        seeds = max(4, min(120, round(self.slider_rake_n_seeds.value) if n_seeds is None else int(n_seeds)))

        self._syncing_tool_controls = True
        try:
            self.chk_rake_visible.setChecked(True)
            self.slider_rake_x.set_value_silent(x_val)
            self.slider_rake_z.set_value_silent(z_val)
            self.slider_rake_span.set_value_silent(frac)
            self.slider_rake_n_seeds.set_value_silent(float(seeds))
        finally:
            self._syncing_tool_controls = False

        half_w = 0.5 * span_y * frac
        p0 = (x_val, y_mid - half_w, z_val)
        p1 = (x_val, y_mid + half_w, z_val)

        # Render physical Peigne rake bar and injection seed spheres
        self._safe_remove_actor(self.rake_bar_actor)
        self._safe_remove_actor("studio_rake_bar")
        self._safe_remove_actor(self.rake_seeds_actor)
        self._safe_remove_actor("studio_rake_seeds")
        self._safe_remove_actor(self.rake_vectors_actor)
        self._safe_remove_actor("studio_rake_vectors")
        self.rake_vectors_actor = None

        rake_line = pv.Line(p0, p1, resolution=max(2, seeds - 1))
        bar_r = max(0.002, 0.0025 * span_y)
        self.rake_bar_actor = self.plotter.add_mesh(
            rake_line.tube(radius=bar_r),
            color="#E87D0D",
            show_scalar_bar=False,
            pickable=False,
            reset_camera=False,
            name="studio_rake_bar",
        )
        seed_coords = np.asarray(rake_line.points, dtype=float)
        seed_pts = pv.PolyData(seed_coords)
        seed_glyphs = seed_pts.glyph(geom=pv.Sphere(radius=bar_r * 2.0), scale=False, orient=False)
        self.rake_seeds_actor = self.plotter.add_mesh(
            seed_glyphs,
            color="#38BDF8",
            show_scalar_bar=False,
            pickable=False,
            reset_camera=False,
            name="studio_rake_seeds",
        )

        has_3d_cfd = _has_3d_volume_cells(self.viewport_3d.mesh_volume)
        flow_ds = self._resolve_streamline_dataset()
        if flow_ds is None:
            self.plotter.render()
            return None

        span_x = max(0.20, xmax - xmin)
        if has_3d_cfd:
            integration_dir = "forward" if x_val <= (xmin + 0.15 * span_x) else "both"
            max_len = max(1.2, 1.65 * max(span_x, span_y))
        else:
            integration_dir = "both"
            max_len = max(1.5, 2.2 * max(span_x, span_y))
        tubes = self.viewport_3d.generate_streamlines(
            seed_point=p0,
            line_end=p1,
            source_mode="line",
            n_points=seeds,
            tube_radius=max(0.0010, 0.0012 * span_y),
            max_length=max_len,
            cmap=self.combo_cmap.currentText() or "turbo",
            dataset=flow_ds,
            opacity=0.88,
            n_sides=10,
            smooth_shading=True,
            integration_direction=integration_dir,
        )
        if not has_3d_cfd:
            self._render_vlm_spanwise_rake_vectors(seed_coords, span_y)
            self.plotter.render()

        has_vlm = isinstance(self._last_vlm_metrics, Mapping) and bool(self._last_vlm_metrics.get("spanwise"))
        source_tag = "CFD 3D" if has_3d_cfd else ("VLM + flux" if has_vlm else "flux aperçu")
        self.hud_overlay.set_probe_text(tr(f"Peigne ({source_tag}) : {seeds} lignes | X={x_val:.2f} m, Z={z_val:.2f} m"))
        return tubes

    def trigger_streamlines(self, n_seeds: int = 24, visible: bool = True) -> Any:
        """Generate or clear 3D wake streamlines over the active CFD or preview flow volume."""
        return self.update_streamline_rake(n_seeds=n_seeds, visible=visible)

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

    def _resolve_actors_for_key(self, key: str) -> list[Any]:
        """Resolve all scene VTK actors matching an Outliner key or collection key."""
        k = str(key).strip().lower()
        ghost = self.plotter.renderer.actors.get("studio_import_ghost") if self.plotter is not None else None
        afterbody = [self.tail_cone_actor, self.tail_booms_actor, self.tail_empennage_actor]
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
            "propulsion": [
                self.tail_cone_actor,
                self.prop_hub_actor,
                self.prop_blades_actor,
                self.jet_nacelle_actor,
            ],
            "propeller": [self.prop_hub_actor, self.prop_blades_actor],
            "collection_propulsion": [
                *self._propulsion_overlays.values(),
                self.prop_hub_actor,
                self.prop_blades_actor,
                self.jet_nacelle_actor,
            ],
            "tail_cone": [self.tail_cone_actor],
            "tail": afterbody,
            "collection_afterbody": afterbody,
            "tail_booms": [self.tail_booms_actor],
            "tail_empennage": [self.tail_empennage_actor],
            "collection_import": [ghost],
            "import_ghost": [ghost],
            "engine_envelope": [self._propulsion_overlays.get("engine_envelope")],
            "prop_hub": [self.prop_hub_actor],
            "prop_blades": [self.prop_blades_actor],
            "jet_nacelle": [self.jet_nacelle_actor],
            "jet": [self.jet_nacelle_actor],
            "actuator_disk": [self._propulsion_overlays.get("actuator_disk")],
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
            "collection_appendages": [self.winglets_actor, self.fins_actor],
            "winglets": [self.winglets_actor],
            "fins": [self.fins_actor],
            "cfd": [
                self.viewport_3d.current_slice_actor,
                self.slice_plane_actor,
                self.slice_frame_actor,
                self.viewport_3d.current_streamlines_actor,
                self.rake_bar_actor,
                self.rake_seeds_actor,
                self.rake_vectors_actor,
                self.viewport_3d.current_isosurface_actor,
            ],
            "collection_cfd": [
                self.viewport_3d.current_slice_actor,
                self.slice_plane_actor,
                self.slice_frame_actor,
                self.viewport_3d.current_streamlines_actor,
                self.rake_bar_actor,
                self.rake_seeds_actor,
                self.rake_vectors_actor,
                self.viewport_3d.current_isosurface_actor,
                self.vlm_mesh_actor,
            ],
            "slice": [
                self.viewport_3d.current_slice_actor,
                self.slice_plane_actor,
                self.slice_frame_actor,
            ],
            "cfd_slices": [
                self.viewport_3d.current_slice_actor,
                self.slice_plane_actor,
                self.slice_frame_actor,
            ],
            "streamlines": [
                self.viewport_3d.current_streamlines_actor,
                self.rake_bar_actor,
                self.rake_seeds_actor,
                self.rake_vectors_actor,
            ],
            "cfd_streamlines": [
                self.viewport_3d.current_streamlines_actor,
                self.rake_bar_actor,
                self.rake_seeds_actor,
                self.rake_vectors_actor,
            ],
            "isosurface": [self.viewport_3d.current_isosurface_actor],
            "cfd_volume_mesh": [self.viewport_3d.current_isosurface_actor, self.vlm_mesh_actor],
        }
        return [a for a in mapping.get(k, []) if a is not None]

    def set_actor_visibility(self, key: str, visible: bool) -> None:
        """Toggle visibility of a scene object/overlay keyed by Outliner item key."""
        k = str(key).strip().lower()
        vis = bool(visible)
        leaf_children = {
            "collection_appendages": ("winglets", "fins"),
            "collection_propulsion": ("prop_hub", "prop_blades", "jet_nacelle", "engine_envelope", "actuator_disk"),
            "collection_afterbody": ("tail_cone", "tail_booms", "tail_empennage"),
            "collection_import": ("import_ghost",),
            "collection_wing": ("wing_surfaces", "internal_structure", "cg_markers"),
            "collection_cfd": ("cfd_volume_mesh", "cfd_slices", "cfd_streamlines"),
        }
        if k in leaf_children:
            for child_k in leaf_children[k]:
                self._outliner_visibility[child_k] = vis
        elif k in {
            "wing",
            "wing_surfaces",
            "winglets",
            "fins",
            "tail_cone",
            "tail_booms",
            "tail_empennage",
            "engine_envelope",
            "actuator_disk",
            "import_ghost",
            "prop_hub",
            "prop_blades",
            "jet_nacelle",
            "internal_structure",
            "cg_markers",
        }:
            self._outliner_visibility[k] = vis

        actors = self._resolve_actors_for_key(k)
        changed = False
        for actor in actors:
            actor.SetVisibility(vis)
            changed = True
        if changed and self.plotter is not None:
            self.plotter.render()

    def set_actor_wireframe(self, key: str, wireframe: bool) -> None:
        """Toggle surface vs wireframe representation of a scene component keyed by Outliner item key."""
        k = str(key).strip().lower()
        wf = bool(wireframe)
        leaf_children = {
            "collection_appendages": ("winglets", "fins"),
            "collection_propulsion": ("prop_hub", "prop_blades", "jet_nacelle", "engine_envelope", "actuator_disk"),
            "collection_afterbody": ("tail_cone", "tail_booms", "tail_empennage"),
            "collection_import": ("import_ghost",),
            "collection_wing": ("wing_surfaces",),
        }
        if k in leaf_children:
            for child_k in leaf_children[k]:
                self._outliner_wireframe[child_k] = wf
        else:
            self._outliner_wireframe[k] = wf

        changed = False
        for actor in self._resolve_actors_for_key(k):
            prop = actor.GetProperty()
            if wf:
                prop.SetRepresentationToWireframe()
            elif self._shading_mode != "Wireframe":
                prop.SetRepresentationToSurface()
            changed = True
        if changed and self.plotter is not None:
            self.plotter.render()

    def _apply_outliner_overrides(self) -> None:
        """Re-apply persisted Outliner visibility and wireframe overrides onto active component actors."""
        for k, vis in list(self._outliner_visibility.items()):
            for actor in self._resolve_actors_for_key(k):
                actor.SetVisibility(bool(vis))
        for k, wf in list(self._outliner_wireframe.items()):
            if wf:
                for actor in self._resolve_actors_for_key(k):
                    actor.GetProperty().SetRepresentationToWireframe()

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
        """Apply Wireframe, Solid Clay, X-Ray, or CFD Physics VTK properties to all airframe actors."""
        norm = _SHADING_ALIASES.get(str(mode).strip().lower())
        if norm is None:
            raise ValueError(f"Mode d'ombrage inconnu : {mode!r} (attendu {SHADING_MODES})")
        self._shading_mode = norm

        specs = self._component_actor_specs()
        component_actors = [
            (part_key, actor_attr, actor_name, default_col, mat_kw, getattr(self, actor_attr, None))
            for part_key, actor_attr, actor_name, default_col, mat_kw in specs
        ]
        if self.main_surface_actor is not None and self.plotter is not None:
            if norm == "Wireframe":
                if self.plotter.scalar_bars:
                    self.plotter.remove_scalar_bar()
                for _pk, _aa, _an, _col, _mk, comp_actor in component_actors:
                    if comp_actor is None:
                        continue
                    prop = comp_actor.GetProperty()
                    prop.SetRepresentationToWireframe()
                    prop.SetOpacity(1.0)
                    prop.SetColor(0.83, 0.83, 0.83)
                    comp_actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(False)

            elif norm == "Solid Clay":
                if self.plotter.scalar_bars:
                    self.plotter.remove_scalar_bar()
                for part_key, _aa, _an, default_col, _mk, comp_actor in component_actors:
                    if comp_actor is None:
                        continue
                    prop = comp_actor.GetProperty()
                    prop.SetRepresentationToSurface()
                    prop.SetInterpolationToPhong()
                    prop.SetOpacity(1.0)
                    if part_key == "wing":
                        prop.SetColor(0.8118, 0.8118, 0.8118)  # #CFCFCF
                    else:
                        qc = QColor(default_col)
                        prop.SetColor(qc.redF(), qc.greenF(), qc.blueF())
                    comp_actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(False)

            elif norm == "X-Ray":
                if self.plotter.scalar_bars:
                    self.plotter.remove_scalar_bar()
                for _pk, _aa, _an, _col, _mk, comp_actor in component_actors:
                    if comp_actor is None:
                        continue
                    prop = comp_actor.GetProperty()
                    prop.SetRepresentationToSurface()
                    prop.SetOpacity(0.30)
                    prop.SetColor(0.60, 0.72, 0.88)
                    comp_actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(True)
                if self.cg_actor is not None:
                    self.cg_actor.SetVisibility(True)
                if self.cg_band_actor is not None:
                    self.cg_band_actor.SetVisibility(True)
                if self.np_actor is not None:
                    self.np_actor.SetVisibility(True)

            elif norm == "CFD Physics":
                base_mesh = (
                    self._part_meshes.get("wing")
                    if (self.last_cfd_path is None and self._part_meshes.get("wing") is not None)
                    else self.viewport_3d.mesh_surface
                )
                if base_mesh is not None:
                    _populate_preview_cfd_fields(base_mesh, v_cruise=float(self._job.mission.v_cruise))
                    scalar_key = (
                        self._active_cfd_field
                        if self._active_cfd_field in base_mesh.point_data
                        else (
                            self.viewport_3d.active_scalar
                            if self.viewport_3d.active_scalar in base_mesh.point_data
                            else "Pressure_Coefficient"
                        )
                    )
                    if scalar_key not in base_mesh.point_data:
                        base_mesh.point_data[scalar_key] = _synthesize_preview_cp(base_mesh)
                    title_spec = _CFD_FIELD_SPECS.get(scalar_key.lower())
                    bar_title = title_spec[1] if title_spec is not None else scalar_key
                    cmap = self.combo_cmap.currentText() or "viridis"
                    clim = (
                        float(self.slider_clim_min.value),
                        max(float(self.slider_clim_min.value) + 1e-3, float(self.slider_clim_max.value)),
                    )
                    self.main_surface_actor = self.plotter.add_mesh(
                        base_mesh,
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

                    if self.last_cfd_path is None:
                        for part_key, actor_attr, actor_name, _col, _mk, _comp in component_actors:
                            if part_key == "wing":
                                continue
                            pm = self._part_meshes.get(part_key)
                            if pm is not None and pm.n_cells > 0:
                                _populate_preview_cfd_fields(pm, v_cruise=float(self._job.mission.v_cruise))
                                if scalar_key not in pm.point_data:
                                    pm.point_data[scalar_key] = _synthesize_preview_cp(pm)
                                new_actor = self.plotter.add_mesh(
                                    pm,
                                    scalars=scalar_key,
                                    cmap=cmap,
                                    clim=clim,
                                    n_colors=16,
                                    opacity=1.0,
                                    smooth_shading=True,
                                    show_scalar_bar=False,
                                    name=actor_name,
                                )
                                new_actor.GetProperty().SetRepresentationToSurface()
                                new_actor.GetProperty().SetOpacity(1.0)
                                new_actor.mapper.scalar_visibility = True
                                setattr(self, actor_attr, new_actor)
                        self.propeller_actor = self.prop_blades_actor
                    elif self.prop_blades_actor is not None:
                        prop = self.prop_blades_actor.GetProperty()
                        prop.SetRepresentationToSurface()
                        prop.SetOpacity(1.0)
                        qc = QColor("#94A3B8")
                        prop.SetColor(qc.redF(), qc.greenF(), qc.blueF())
                        self.prop_blades_actor.mapper.scalar_visibility = False
                self._set_internal_structure_visibility(False)

            for key, actor in self._propulsion_overlays.items():
                actor.SetVisibility(norm == "X-Ray" or (key == "actuator_disk" and norm == "CFD Physics"))
                if norm == "Wireframe":
                    actor.GetProperty().SetRepresentationToWireframe()
                else:
                    actor.GetProperty().SetRepresentationToSurface()

            self._apply_import_ghost_shading()
            self._apply_outliner_overrides()
            self.plotter.render()

        if emit_signal:
            self.shadingModeChanged.emit(norm)
        return norm

    def set_active_tool(self, tool_key: str) -> str:
        """Select active T-Panel interactive tool (select, probe, slice, streamlines, ruler)."""
        raw = str(tool_key).strip().lower()
        key = _TOOL_ALIASES.get(raw, raw)
        self._active_tool = key
        if key in self.tool_buttons and not self.tool_buttons[key].isChecked():
            self.tool_buttons[key].setChecked(True)

        # Clean up overlays owned by previously active T-Panel tools
        self.clear_tool_overlays(keep_tool=key)

        if key == "probe":
            self.viewport_3d.point_pick_callback = None
            self.viewport_3d.enable_point_probe(True)
            self.hud_overlay.set_probe_text("Sonde ponctuelle : cliquez sur le modèle (Cp, |V|, δ)")
        elif key == "slice":
            self.viewport_3d.enable_point_probe(False)
            self._sync_tool_slider_bounds()
            self.sec_clip.set_expanded(True)
            if not self.n_panel.isVisible():
                self.n_panel.setVisible(True)
                self._reposition_overlays()
            self._syncing_tool_controls = True
            try:
                self.chk_clip_visible.setChecked(True)
            finally:
                self._syncing_tool_controls = False
            self._apply_slice_at_position(
                self.combo_clip_axis.currentText() or "X",
                float(self.slider_clip_pos.value),
            )
        elif key == "streamlines":
            self.viewport_3d.enable_point_probe(False)
            self._sync_tool_slider_bounds()
            self.sec_rake.set_expanded(True)
            if not self.n_panel.isVisible():
                self.n_panel.setVisible(True)
                self._reposition_overlays()
            self.update_streamline_rake(visible=True)
        elif key == "ruler":
            self.viewport_3d.enable_point_probe(False)
            self.set_metric_grid_visible(self._metric_grid_visible)
            self.sec_ruler.set_expanded(True)
            self.viewport_3d.point_pick_callback = self._on_ruler_point_picked
            self.hud_overlay.set_probe_text(
                "Règle 3D : cliquez 2 points sur le modèle (Clic droit ou Échap pour effacer)"
            )
        else:
            self.viewport_3d.enable_point_probe(False)
            self.viewport_3d.point_pick_callback = None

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
            self.viewport_3d.current_streamlines_raw is None or self.viewport_3d.current_streamlines_raw.n_cells == 0
        ) and self.viewport_3d.mesh_volume is not None:
            bounds = self._active_scene_bounds()
            if bounds is not None:
                x_rake = float(bounds[0] + 0.10 * (bounds[1] - bounds[0]))
                z_mid = 0.5 * float(bounds[4] + bounds[5])
                if getattr(self._job, "propeller", None) is not None and self._job.propeller.enabled:
                    x_rake = float(bounds[0] + 0.75 * (bounds[1] - bounds[0]))
                    z_mid = float(self._job.propeller.z_offset_m)
                flow_ds = self._resolve_streamline_dataset()
                if flow_ds is not None:
                    self.viewport_3d.generate_streamlines(
                        seed_point=(x_rake, float(bounds[2]) * 0.7, z_mid),
                        line_end=(x_rake, float(bounds[3]) * 0.7, z_mid),
                        source_mode="line",
                        n_points=24,
                        dataset=flow_ds,
                    )

        if phase is not None:
            self.viewport_3d._particle_phase = float(phase) % 1.0
            return self.viewport_3d.step_particles(delta_phase=0.0)
        return self.viewport_3d.step_particles(delta_phase=delta_phase)

    def _on_ruler_point_picked(self, xyz: tuple[float, float, float] | None) -> float | None:
        """Handle interactive 3D viewport clicks while the 3D Metric Ruler tool is active."""
        if xyz is None:
            self.hud_overlay.set_probe_text("Règle 3D : clic hors géométrie — cliquez sur le modèle")
            return None
        return self.add_ruler_point(xyz)

    def add_ruler_point(self, xyz: tuple[float, float, float]) -> float | None:
        """Register one 3D point for the metric ruler; measure and render segment on 2nd point."""
        import pyvista as pv

        pt = (float(xyz[0]), float(xyz[1]), float(xyz[2]))
        if not all(math.isfinite(v) for v in pt):
            return None

        if len(self._ruler_points) >= 2:
            self.clear_ruler()

        self._ruler_points.append(pt)
        self._last_ruler_point = pt

        if len(self._ruler_points) == 1:
            if self.plotter is not None:
                bounds = self._active_scene_bounds()
                diag = (
                    max(0.2, math.dist((bounds[0], bounds[2], bounds[4]), (bounds[1], bounds[3], bounds[5])))
                    if bounds is not None
                    else 1.0
                )
                a1 = self.plotter.add_mesh(
                    pv.Sphere(radius=0.011 * diag, center=pt),
                    color="#E87D0D",
                    show_scalar_bar=False,
                    pickable=False,
                    name="studio_ruler_p1",
                )
                self.ruler_actors = [a1]
                self.plotter.render()
            msg = f"Règle 3D : P1=({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f}) m — cliquez P2"
            self.hud_overlay.set_probe_text(msg)
            if hasattr(self, "lbl_ruler_readout"):
                self.lbl_ruler_readout.setText(f"P1: ({pt[0]:.3f}, {pt[1]:.3f}, {pt[2]:.3f}) m")
            return None

        p1, p2 = self._ruler_points[0], self._ruler_points[1]
        return self.measure_distance(p1, p2)

    def _build_ruler_ticks_polydata(
        self,
        pt1: tuple[float, float, float],
        pt2: tuple[float, float, float],
        diag: float,
    ) -> pv.PolyData | None:
        """Build perpendicular metric tick marks along the 3D ruler segment [pt1, pt2]."""
        import pyvista as pv

        p1_arr = np.asarray(pt1, dtype=float)
        p2_arr = np.asarray(pt2, dtype=float)
        diff = p2_arr - p1_arr
        dist = float(np.linalg.norm(diff))
        if dist <= 1e-6:
            return None
        u = diff / dist
        ref = np.array([0.0, 0.0, 1.0], dtype=float) if abs(u[2]) < 0.9 else np.array([1.0, 0.0, 0.0], dtype=float)
        n_vec = np.cross(u, ref)
        n_norm = float(np.linalg.norm(n_vec))
        if n_norm < 1e-6:
            return None
        n_vec /= n_norm

        # Select clean metric step yielding 4..16 graduation ticks
        step = dist / 8.0
        for cand in (0.01, 0.02, 0.05, 0.10, 0.20, 0.25, 0.50, 1.0):
            if 3 <= int(dist / cand) <= 16:
                step = cand
                break

        tick_base = max(0.008, 0.014 * diag)
        pts_list: list[np.ndarray] = []
        lines_list: list[int] = []
        idx = 0
        n_ticks = max(2, math.floor(dist / step) + 1)
        for k in range(n_ticks):
            s = min(dist, k * step)
            is_major = (k % 5 == 0) or (k == n_ticks - 1)
            half_len = tick_base * (1.4 if is_major else 0.75)
            center = p1_arr + s * u
            pts_list.append(center - half_len * n_vec)
            pts_list.append(center + half_len * n_vec)
            lines_list.extend([2, idx, idx + 1])
            idx += 2

        if not pts_list:
            return None
        poly = pv.PolyData(np.vstack(pts_list))
        poly.lines = np.asarray(lines_list, dtype=np.int64)
        return poly

    def measure_distance(
        self,
        p1: tuple[float, float, float],
        p2: tuple[float, float, float],
    ) -> float:
        """Compute Euclidean 3D distance in meters between p1 and p2, render graduated 3D ruler actors, and update HUD."""
        import pyvista as pv

        pt1 = (float(p1[0]), float(p1[1]), float(p1[2]))
        pt2 = (float(p2[0]), float(p2[1]), float(p2[2]))
        dist = float(math.dist(pt1, pt2))
        dx = abs(pt2[0] - pt1[0])
        dy = abs(pt2[1] - pt1[1])
        dz = abs(pt2[2] - pt1[2])
        self._ruler_points = [pt1, pt2]
        self._last_ruler_point = pt2

        if self.plotter is not None:
            for name in (
                "studio_ruler_p1",
                "studio_ruler_p2",
                "studio_ruler_line",
                "studio_ruler_ticks",
                "studio_ruler_label",
            ):
                self._safe_remove_actor(name)
            bounds = self._active_scene_bounds()
            diag = (
                max(0.2, math.dist((bounds[0], bounds[2], bounds[4]), (bounds[1], bounds[3], bounds[5])))
                if bounds is not None
                else max(0.5, dist)
            )
            r_pt = 0.011 * diag
            a1 = self.plotter.add_mesh(
                pv.Sphere(radius=r_pt, center=pt1),
                color="#E87D0D",
                show_scalar_bar=False,
                pickable=False,
                name="studio_ruler_p1",
            )
            a2 = self.plotter.add_mesh(
                pv.Sphere(radius=r_pt, center=pt2),
                color="#E87D0D",
                show_scalar_bar=False,
                pickable=False,
                name="studio_ruler_p2",
            )
            actors: list[Any] = [a1, a2]
            if dist > 1e-6:
                seg = pv.Line(pt1, pt2, resolution=1).tube(radius=max(0.0018, 0.0035 * diag))
                a_line = self.plotter.add_mesh(
                    seg,
                    color="#E87D0D",
                    show_scalar_bar=False,
                    pickable=False,
                    name="studio_ruler_line",
                )
                actors.append(a_line)
                ticks_poly = self._build_ruler_ticks_polydata(pt1, pt2, diag)
                if ticks_poly is not None and ticks_poly.n_cells > 0:
                    a_ticks = self.plotter.add_mesh(
                        ticks_poly,
                        color="#FACC15",
                        line_width=2.0,
                        lighting=False,
                        show_scalar_bar=False,
                        pickable=False,
                        name="studio_ruler_ticks",
                    )
                    actors.append(a_ticks)
                mid_pt = np.array(
                    [[0.5 * (pt1[0] + pt2[0]), 0.5 * (pt1[1] + pt2[1]), 0.5 * (pt1[2] + pt2[2])]],
                    dtype=float,
                )
                try:
                    a_lbl = self.plotter.add_point_labels(
                        mid_pt,
                        [f"{dist:.3f} m ({dist * 1e3:.0f} mm)"],
                        font_size=11,
                        text_color="#FACC15",
                        shape_color="#1D1D1D",
                        shape_opacity=0.75,
                        show_points=False,
                        always_visible=True,
                        name="studio_ruler_label",
                    )
                    if a_lbl is not None:
                        actors.append(a_lbl)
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
            self.ruler_actors = actors
            self.plotter.render()

        hud_msg = f"Règle 3D : {dist:.3f} m ({dist * 1e3:.1f} mm) | Δ=({dx:.3f}, {dy:.3f}, {dz:.3f}) m"
        self.hud_overlay.set_probe_text(hud_msg)
        if hasattr(self, "lbl_ruler_readout"):
            self.lbl_ruler_readout.setText(
                f"Distance : {dist:.3f} m ({dist * 1e3:.1f} mm)\nΔX={dx:.3f} ΔY={dy:.3f} ΔZ={dz:.3f} m"
            )
        self.rulerMeasured.emit(dist)
        return dist

    def _on_probe_missed(self) -> None:
        """Display a clean non-crashing HUD hint when clicking empty space in Point Probe mode."""
        if self._active_tool == "probe":
            self.hud_overlay.set_probe_text("Sonde : clic hors géométrie — cliquez sur le modèle")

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
        return float(0.37 * x_run / (re_x**0.2))

    def probe_point(self, xyz: tuple[float, float, float]) -> dict[str, Any] | None:
        """Probe local aerodynamic fields (Cp, |V|, P, boundary layer delta) at 3D coordinates."""
        raw = self.viewport_3d.probe_point(xyz)
        if raw is None:
            return None
        return self.last_probe_result or raw

    def _lookup_vlm_probe_scalars(self, xyz: tuple[float, float, float]) -> tuple[float | None, float | None]:
        """Lookup nearest VLM panel ΔCp and spanwise local CL near 3D point xyz when VLM data exists."""
        vlm_dcp: float | None = None
        vlm_cl: float | None = None
        panels = self._last_vlm_panels
        if isinstance(panels, Mapping) and all(
            k in panels for k in ("front_left", "front_right", "back_right", "back_left")
        ):
            try:
                fl = np.asarray(panels["front_left"], dtype=float)
                fr = np.asarray(panels["front_right"], dtype=float)
                br = np.asarray(panels["back_right"], dtype=float)
                bl = np.asarray(panels["back_left"], dtype=float)
                n_p = min(len(fl), len(fr), len(br), len(bl))
                if n_p > 0:
                    centers = 0.25 * (fl[:n_p] + fr[:n_p] + br[:n_p] + bl[:n_p])
                    d2 = np.sum((centers - np.asarray(xyz, dtype=float)) ** 2, axis=1)
                    idx = int(np.argmin(d2))
                    dcp_arr = np.asarray(panels.get("delta_cp", []), dtype=float).ravel()
                    if idx < dcp_arr.size and math.isfinite(float(dcp_arr[idx])):
                        vlm_dcp = float(dcp_arr[idx])
            except (RuntimeError, ValueError, TypeError, AttributeError, KeyError, IndexError, OSError, ImportError):
                pass

        if isinstance(self._last_vlm_metrics, Mapping):
            spanwise = self._last_vlm_metrics.get("spanwise")
            if isinstance(spanwise, Mapping):
                try:
                    y_sp = np.asarray(spanwise.get("y", []), dtype=float).ravel()
                    cl_sp = np.asarray(spanwise.get("cl", []), dtype=float).ravel()
                    if y_sp.size >= 2 and cl_sp.size == y_sp.size:
                        val = float(np.interp(abs(float(xyz[1])), np.abs(y_sp), cl_sp))
                        if math.isfinite(val):
                            vlm_cl = val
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
        return (vlm_dcp, vlm_cl)

    def _on_probe_updated(self, payload: dict[str, Any]) -> None:
        enriched = dict(payload)
        raw_xyz = enriched.get("xyz", (0.0, 0.0, 0.0))
        xyz = (float(raw_xyz[0]), float(raw_xyz[1]), float(raw_xyz[2]))
        enriched["xyz"] = xyz

        cp_val = _to_finite(enriched.get("Cp"))
        cp_display = cp_val if cp_val is not None else float("nan")
        mach_val = _to_finite(enriched.get("Mach"))
        vel_mag = _to_finite(enriched.get("Velocity_Magnitude"))
        p_val = _to_finite(enriched.get("Pressure"))

        delta_val = _to_finite(enriched.get("delta", enriched.get("boundary_layer_thickness")))
        if delta_val is None:
            delta_val = self._estimate_boundary_layer_thickness(xyz)
        enriched["delta"] = delta_val
        enriched["boundary_layer_thickness"] = delta_val
        enriched["delta_mm"] = delta_val * 1e3

        vlm_dcp, vlm_cl = self._lookup_vlm_probe_scalars(xyz)
        if vlm_dcp is not None:
            enriched["vlm_delta_cp"] = vlm_dcp
        if vlm_cl is not None:
            enriched["vlm_cl_local"] = vlm_cl

        self.last_probe_result = enriched
        parts = [
            f"Sonde ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) m",
            f"Cp={cp_display:.3f}",
        ]
        if mach_val is not None:
            parts.append(f"Mach={mach_val:.4f}")
        if vel_mag is not None:
            parts.append(f"|V|={vel_mag:.1f} m/s")
        if p_val is not None:
            parts.append(f"P={p_val:.0f} Pa")
        if vlm_dcp is not None:
            parts.append(f"ΔCp_VLM={vlm_dcp:.3f}")
        if vlm_cl is not None:
            parts.append(f"CL_VLM={vlm_cl:.3f}")
        parts.append(f"δ={delta_val * 1e3:.2f} mm")
        self.hud_overlay.set_probe_text(" | ".join(parts))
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
        self.lbl_cam_matrix.setText(f"Dir: ({direction[0]:+.2f}, {direction[1]:+.2f}, {direction[2]:+.2f}){pos_str}")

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

    def _on_clip_visibility_toggled(self, checked: bool) -> None:
        """Toggle the dynamic clipping plane from the N-Panel checkbox."""
        if self._syncing_tool_controls:
            return
        if checked:
            self._sync_tool_slider_bounds()
            self._apply_slice_at_position(
                self.combo_clip_axis.currentText() or "X",
                float(self.slider_clip_pos.value),
            )
        else:
            self.clear_slice()

    def _on_clip_axis_changed(self, _axis: str) -> None:
        """Re-sync bounds and refresh the clipping plane when its normal axis changes."""
        if self._syncing_tool_controls:
            return
        self._sync_tool_slider_bounds()
        if self._active_tool == "slice" or self.chk_clip_visible.isChecked():
            self._apply_slice_at_position(
                self.combo_clip_axis.currentText() or "X",
                float(self.slider_clip_pos.value),
            )

    def _on_clip_slider_changed(self, pos_m: float) -> None:
        """Move the dynamic clipping plane in real time along its active normal."""
        if self._syncing_tool_controls:
            return
        if not self.chk_clip_visible.isChecked():
            self._syncing_tool_controls = True
            try:
                self.chk_clip_visible.setChecked(True)
            finally:
                self._syncing_tool_controls = False
        self._apply_slice_at_position(
            self.combo_clip_axis.currentText() or "X",
            float(pos_m),
        )

    def _on_rake_visibility_toggled(self, checked: bool) -> None:
        """Toggle visibility of the Peigne streamline rake from the N-Panel."""
        if self._syncing_tool_controls:
            return
        if checked:
            self.update_streamline_rake(visible=True)
        else:
            self.clear_streamlines()

    def _on_rake_param_changed(self, _val: float) -> None:
        """Refresh the Peigne rake and streamlines when any N-Panel parameter changes."""
        if self._syncing_tool_controls:
            return
        if self._active_tool == "streamlines" or self.chk_rake_visible.isChecked():
            self.update_streamline_rake(visible=True)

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
        if key == Qt.Key.Key_Escape:
            self.set_active_tool("select")
            event.accept()
            return True
        if key == Qt.Key.Key_M and not ctrl_held:
            self.set_active_tool("select" if self._active_tool == "ruler" else "ruler")
            event.accept()
            return True
        return False

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Handle direct right-click measurement reset when the 3D ruler tool is active."""
        if event.button() == Qt.MouseButton.RightButton and self._active_tool == "ruler":
            self._reset_ruler_on_right_click()
            event.accept()
            return
        super().mousePressEvent(event)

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

    def resizeEvent(self, event: QResizeEvent) -> None:
        """Anchor the HUD after a viewport resize."""
        super().resizeEvent(event)
        self._reposition_overlays()

    def showEvent(self, event: QShowEvent) -> None:
        """Position the HUD when the viewport becomes visible."""
        super().showEvent(event)
        self._reposition_overlays()

    def close_resources(self) -> None:
        """Release underlying PyVistaQt / VTK plotter and clear tool callbacks cleanly."""
        self.viewport_3d.point_pick_callback = None
        self.viewport_3d.enable_point_probe(False)
        self._reset_tool_actor_refs()
        self.viewport_3d.close_plotter()
        self.plotter = None

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure VTK render windows are released on close."""
        self.close_resources()
        super().closeEvent(event)


# Backward-compatible exact alias for existing imports across desktop modules
Viewport3DStudio = AerodynamicViewportStudio
