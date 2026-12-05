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
from PySide6.QtGui import QCloseEvent, QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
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

from droneopt.config import JobConfig, decode, keys_for, planform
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
        self._axis_targets: list[tuple[str, str, QPointF, QColor]] = []
        self._camera_dir: tuple[float, float, float] = (-0.577, -0.577, -0.577)
        self._recompute_projected_axes()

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
        # Orthonormal camera basis from view direction
        fx, fy, fz = self._camera_dir
        rx, ry = -fy, fx
        r_norm = math.hypot(rx, ry)
        if r_norm < 1e-6:
            right = np.array([1.0, 0.0, 0.0])
        else:
            right = np.array([rx / r_norm, ry / r_norm, 0.0])
        fwd = np.array([fx, fy, fz])
        up = np.cross(right, fwd)
        up_norm = float(np.linalg.norm(up))
        if up_norm > 1e-6:
            up = up / up_norm
        else:
            up = np.array([0.0, 0.0, 1.0])

        specs = (
            ("right", "X", np.array([1.0, 0.0, 0.0]), QColor("#E05252")),
            ("front", "Y", np.array([0.0, 1.0, 0.0]), QColor("#6BBF4E")),
            ("top", "Z", np.array([0.0, 0.0, 1.0]), QColor("#4C8EDA")),
        )
        targets: list[tuple[str, str, QPointF, QColor]] = []
        for view_key, label, vec, col in specs:
            px = cx + float(np.dot(vec, right)) * radius
            py = cy - float(np.dot(vec, up)) * radius
            targets.append((view_key, label, QPointF(px, py), col))
        self._axis_targets = targets

    def _pick_axis_at(self, pos: QPointF) -> str | None:
        for view_key, _lbl, pt, _col in self._axis_targets:
            if math.hypot(pos.x() - pt.x(), pos.y() - pt.y()) <= 12.0:
                return view_key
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

        painter.setFont(QFont("Inter", 8, QFont.Weight.Bold))
        for view_key, label, pt, col in self._axis_targets:
            painter.setPen(QPen(col, 2.0))
            painter.drawLine(center, pt)
            is_hov = view_key == self._hovered_view
            r_node = 9.0 if is_hov else 7.5
            painter.setBrush(col)
            painter.setPen(QPen(QColor("#FFFFFF") if is_hov else col, 1.2))
            painter.drawEllipse(pt, r_node, r_node)
            painter.setPen(QColor("#111111"))
            painter.drawText(
                QPointF(pt.x() - 3.5, pt.y() + 3.5),
                label,
            )


class _ViewportShortcutFilter(QObject):
    """Intercept keyboard shortcuts T, N, Z and Numpad camera keys on the 3D interactor."""

    def __init__(self, studio: Viewport3DStudio) -> None:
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


class Viewport3DStudio(QWidget):
    """Central Blender-style 3D Studio Viewport with 4 shading modes, T/N-Panels, HUD, and Pie Menu."""

    shadingModeChanged = Signal(str)
    toolChanged = Signal(str)
    viewAligned = Signal(str)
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
        self._last_ruler_point: tuple[float, float, float] | None = None

        self.main_surface_actor: Any = None
        self.internal_spars_actor: Any = None
        self.cg_actor: Any = None
        self.np_actor: Any = None
        self.propeller_actor: Any = None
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
            ("probe", "Sonde Ponctuelle (Cp & Couche limite)", "fa5s.crosshairs"),
            ("slice", "Plan de Coupe Dynamique X/Y/Z", "fa5s.cut"),
            ("streamlines", "Injection de Lignes de Courant", "fa5s.wind"),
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
        self.slider_focal_mm = BlenderDragSlider("Focale", 50.0, 18.0, 135.0, step=1.0, unit="mm", decimals=0)
        self.slider_fov_deg = BlenderDragSlider("Angle FOV", 30.0, 10.0, 75.0, step=1.0, unit="°", decimals=0)
        self.slider_fov_deg.valueChanged.connect(self._on_fov_changed)
        self.lbl_cam_matrix = QLabel("Dir: (-0.58, -0.58, -0.58)", sec_cam.content_widget)
        self.lbl_cam_matrix.setStyleSheet("color: #9E9E9E; font-size: 10px;")
        sec_cam.add_widget(self.slider_focal_mm)
        sec_cam.add_widget(self.slider_fov_deg)
        sec_cam.add_widget(self.lbl_cam_matrix)
        n_layout.addWidget(sec_cam)

        # Plan de coupe actif
        sec_clip = CollapsibleSection("Plan de Coupe Actif", expanded=True, parent=self.n_panel)
        self.combo_clip_axis = QComboBox(sec_clip.content_widget)
        self.combo_clip_axis.addItems(["X", "Y", "Z"])
        self.slider_clip_pos = BlenderDragSlider("Position", 0.20, -1.50, 2.00, step=0.02, unit="m")
        self.slider_clip_pos.valueChanged.connect(self._on_clip_slider_changed)
        sec_clip.add_widget(self.combo_clip_axis)
        sec_clip.add_widget(self.slider_clip_pos)
        n_layout.addWidget(sec_clip)

        # Saturation Colormap CFD
        sec_cmap = CollapsibleSection("Saturation Colormap CFD", expanded=True, parent=self.n_panel)
        self.combo_cmap = QComboBox(sec_cmap.content_widget)
        self.combo_cmap.addItems(["viridis", "turbo", "coolwarm", "jet"])
        self.combo_cmap.currentTextChanged.connect(self._on_cmap_changed)
        self.slider_clim_min = BlenderDragSlider("Min Cp", -1.20, -5.0, 2.0, step=0.05, unit="")
        self.slider_clim_max = BlenderDragSlider("Max Cp", 0.60, -2.0, 5.0, step=0.05, unit="")
        self.slider_clim_min.valueChanged.connect(self._on_clim_changed)
        self.slider_clim_max.valueChanged.connect(self._on_clim_changed)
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

        # Éclairage studio 3 points (Key, Fill, Rim)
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

    def _build_internal_spars_polydata(self, design: Any, pf: Any) -> pv.PolyData:
        """Construct internal primary/secondary carbon spars and central avionics bay."""
        parts: list[pv.PolyData] = []
        y_arr = np.asarray(pf.y, dtype=float)
        x_le_arr = np.asarray(pf.x_le, dtype=float)
        c_arr = np.asarray(pf.c, dtype=float)
        dih_rad = float(np.radians(0.0))

        for frac, radius in ((0.25, 0.006), (0.65, 0.004)):
            pts_pos = np.column_stack(
                [x_le_arr + frac * c_arr, y_arr, y_arr * math.tan(dih_rad)]
            )
            pts_neg = np.column_stack(
                [x_le_arr[:0:-1] + frac * c_arr[:0:-1], -y_arr[:0:-1], y_arr[:0:-1] * math.tan(dih_rad)]
            )
            full_pts = np.vstack([pts_neg, pts_pos])
            if len(full_pts) >= 2:
                line = pv.lines_from_points(full_pts)
                parts.append(line.tube(radius=radius, n_sides=8).triangulate())

        c0 = float(c_arr[0])
        bay = pv.Box(
            bounds=(
                float(x_le_arr[0]) + 0.12 * c0,
                float(x_le_arr[0]) + 0.58 * c0,
                -0.032,
                0.032,
                -0.015,
                0.015,
            )
        ).triangulate()
        parts.append(bay)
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
        if "Pressure_Coefficient" not in mesh.point_data:
            cp_arr = _synthesize_preview_cp(mesh)
            mesh.point_data["Pressure_Coefficient"] = cp_arr
            mesh.point_data["Cp"] = cp_arr

        self.viewport_3d.mesh_surface = mesh
        self.viewport_3d.mesh_volume = mesh
        self.viewport_3d.active_scalar = "Pressure_Coefficient"
        self.viewport_3d.active_cmap = self.combo_cmap.currentText() or "viridis"

        self.plotter.clear()
        self._apply_studio_chrome()

        self.main_surface_actor = self.plotter.add_mesh(
            mesh,
            color="#CFCFCF",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_wing_surface",
        )

        spars_mesh = self._build_internal_spars_polydata(design, pf)
        self.internal_spars_actor = self.plotter.add_mesh(
            spars_mesh,
            color="#3B82F6",
            smooth_shading=True,
            show_scalar_bar=False,
            name="studio_internal_spars",
        )
        self.internal_spars_actor.SetVisibility(self._shading_mode == "X-Ray")

        marker_r = max(0.010, 0.014 * float(pf.span))
        self.cg_actor = self.plotter.add_mesh(
            pv.Sphere(radius=marker_r, center=(mb.x_cg, 0.0, mb.z_cg)),
            color="#FACC15",
            show_scalar_bar=False,
            name="studio_cg_marker",
        )
        self.np_actor = self.plotter.add_mesh(
            pv.Sphere(radius=marker_r, center=(x_np_est, 0.0, 0.0)),
            color="#E05252",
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
        if metrics:
            telemetry.update(dict(metrics))
        self.hud_overlay.update_telemetry(telemetry)
        self._update_camera_telemetry()

    def load_cfd_results(self, vtu_path: str | Path) -> dict[str, Any]:
        """Load an external SU2 VTU dataset and switch viewport into CFD Physics mode."""
        info = self.viewport_3d.load_flow_results(vtu_path, cmap=self.combo_cmap.currentText() or "viridis")
        self.main_surface_actor = self.viewport_3d.current_surface_actor
        self.set_shading_mode("CFD Physics")
        return info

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
                if self.internal_spars_actor is not None:
                    self.internal_spars_actor.SetVisibility(False)

            elif norm == "Solid Clay":
                try:
                    self.plotter.remove_scalar_bar()
                except Exception:  # noqa: BLE001
                    pass
                prop = actor.GetProperty()
                prop.SetRepresentationToSurface()
                prop.SetOpacity(1.0)
                prop.SetColor(0.8118, 0.8118, 0.8118)  # #CFCFCF
                actor.mapper.scalar_visibility = False
                if self.internal_spars_actor is not None:
                    self.internal_spars_actor.SetVisibility(False)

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
                if self.internal_spars_actor is not None:
                    self.internal_spars_actor.SetVisibility(True)
                if self.cg_actor is not None:
                    self.cg_actor.SetVisibility(True)
                if self.np_actor is not None:
                    self.np_actor.SetVisibility(True)

            elif norm == "CFD Physics":
                mesh = self.viewport_3d.mesh_surface
                if mesh is not None:
                    scalar_key = (
                        self.viewport_3d.active_scalar
                        if self.viewport_3d.active_scalar in mesh.point_data
                        else "Pressure_Coefficient"
                    )
                    if scalar_key not in mesh.point_data:
                        mesh.point_data[scalar_key] = _synthesize_preview_cp(mesh)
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
                        opacity=1.0,
                        smooth_shading=True,
                        show_scalar_bar=True,
                        scalar_bar_args={"title": scalar_key, "color": "#E6E6E6"},
                        name="studio_wing_surface",
                    )
                    self.main_surface_actor.GetProperty().SetRepresentationToSurface()
                    self.main_surface_actor.GetProperty().SetOpacity(1.0)
                    self.main_surface_actor.mapper.scalar_visibility = True
                if self.internal_spars_actor is not None:
                    self.internal_spars_actor.SetVisibility(False)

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
            seed = (float(b[0] + 0.15 * (b[1] - b[0])), 0.5 * float(b[2] + b[3]), 0.5 * float(b[4] + b[5]))
            self.viewport_3d.generate_streamlines(seed_point=seed, radius=0.20, n_points=32)
        self.toolChanged.emit(key)
        return key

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

    def _on_probe_updated(self, payload: dict[str, Any]) -> None:
        xyz = payload.get("xyz", (0.0, 0.0, 0.0))
        cp = payload.get("Cp", float("nan"))
        self.hud_overlay.set_probe_text(
            f"Sonde ({xyz[0]:.2f}, {xyz[1]:.2f}, {xyz[2]:.2f}) | Cp={cp:.3f}"
        )
        self.probeSampled.emit(payload)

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

    def align_view(self, view_name: str) -> tuple[float, float, float]:
        """Align the 3D camera onto an exact orthogonal axis ('front', 'back', 'right', 'left', 'top', 'bottom')."""
        if self.plotter is None:
            return (0.0, 0.0, -1.0)
        key = str(view_name).strip().lower()

        if self.viewport_3d.mesh_surface is not None and self.viewport_3d.mesh_surface.n_cells > 0:
            b = self.viewport_3d.mesh_surface.bounds
            cx = 0.5 * float(b[0] + b[1])
            cy = 0.5 * float(b[2] + b[3])
            cz = 0.5 * float(b[4] + b[5])
            dist = max(1.2, 1.8 * float(max(b[1] - b[0], b[3] - b[2], b[5] - b[4])))
        else:
            cx, cy, cz, dist = 0.2, 0.0, 0.0, 3.0

        views: dict[str, tuple[tuple[float, float, float], tuple[float, float, float]]] = {
            "front": ((cx, cy + dist, cz), (0.0, 0.0, 1.0)),
            "back": ((cx, cy - dist, cz), (0.0, 0.0, 1.0)),
            "right": ((cx + dist, cy, cz), (0.0, 0.0, 1.0)),
            "left": ((cx - dist, cy, cz), (0.0, 0.0, 1.0)),
            "top": ((cx, cy, cz + dist), (-1.0, 0.0, 0.0)),
            "bottom": ((cx, cy, cz - dist), (-1.0, 0.0, 0.0)),
        }
        if key not in views:
            raise ValueError(f"Axe de vue invalide : {view_name!r}")

        cam_pos, view_up = views[key]
        self.plotter.camera_position = [cam_pos, (cx, cy, cz), view_up]
        self.plotter.render()
        self._update_camera_telemetry()
        self.viewAligned.emit(key)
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
        self.lbl_cam_matrix.setText(
            f"Dir: ({direction[0]:+.2f}, {direction[1]:+.2f}, {direction[2]:+.2f})"
        )

    def _on_fov_changed(self, fov_deg: float) -> None:
        if self.plotter is not None:
            self.plotter.camera.view_angle = float(fov_deg)
            self.plotter.render()

    def _on_clip_slider_changed(self, pos_m: float) -> None:
        if self.viewport_3d.mesh_volume is not None:
            self.viewport_3d.update_orthogonal_slice(
                self.combo_clip_axis.currentText() or "X",
                float(pos_m),
            )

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
            center_local = self.viewport_host.mapTo(self, self.viewport_host.rect().center())
            self.pie_menu.display_at_local(center_local)
            event.accept()
            return True
        if key == Qt.Key.Key_1:
            self.align_view("back" if ctrl_held else "front")
            event.accept()
            return True
        if key == Qt.Key.Key_3:
            self.align_view("left" if ctrl_held else "right")
            event.accept()
            return True
        if key == Qt.Key.Key_7:
            self.align_view("bottom" if ctrl_held else "top")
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
