"""Dope Sheet / Timeline interactive style Blender 4.x pour morphing NSGA-II et advection CFD."""
from __future__ import annotations

import csv
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from PySide6.QtCore import QPointF, QRectF, Qt, QTimer, Signal
from PySide6.QtGui import (
    QBrush,
    QCloseEvent,
    QColor,
    QFont,
    QKeyEvent,
    QMouseEvent,
    QPainter,
    QPaintEvent,
    QPen,
    QPolygonF,
)
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QToolTip,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import default_vector, keys_for
from droneopt.desktop.theme_blender import blender_icon

TIMELINE_HEIGHT_PX: int = 95
PLAYHEAD_COLOR: str = "#4772B3"
KEYFRAME_COLOR_PARETO: str = "#E5B567"
KEYFRAME_COLOR_MUTATION: str = "#4C8EDA"
MODE_EVOLUTION: str = "evolution"
MODE_CFD_PARTICLES: str = "cfd_particles"
ALLOWED_FPS: tuple[int, ...] = (30, 60)

_KEYFRAME_KIND_ALIASES: dict[str, str] = {
    "pareto": "pareto",
    "milestone": "pareto",
    "pareto_milestone": "pareto",
    "non_dominated": "pareto",
    "mutation": "mutation",
    "recalibration": "mutation",
    "structural": "mutation",
    "structural_mutation": "mutation",
}

_MODE_ALIASES: dict[str, str] = {
    "evolution": MODE_EVOLUTION,
    "morphing": MODE_EVOLUTION,
    "nsga-ii": MODE_EVOLUTION,
    "nsga-ii morphing": MODE_EVOLUTION,
    "nsga2": MODE_EVOLUTION,
    "cfd": MODE_CFD_PARTICLES,
    "cfd_particles": MODE_CFD_PARTICLES,
    "cfd particles": MODE_CFD_PARTICLES,
    "cfd particules": MODE_CFD_PARTICLES,
    "particles": MODE_CFD_PARTICLES,
    "particules": MODE_CFD_PARTICLES,
}

_INTERP_METRIC_KEYS: tuple[str, ...] = (
    "CL",
    "cl",
    "CL_cruise",
    "cl_cruise",
    "CD",
    "cd",
    "CD0",
    "CDi",
    "CD_cruise",
    "CD_total",
    "finesse",
    "L/D",
    "ld",
    "LD",
    "best_ld",
    "mean_fitness",
    "mass_kg",
    "m_tot",
    "total_mass_kg",
    "static_margin_pct",
    "sm",
    "SM",
    "area_m2",
    "S",
    "alpha_trim_deg",
    "power_W",
    "endurance_min",
    "vstall_ms",
    "vmax_ms",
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


def _parse_bool(value: Any) -> bool:
    """Convert CSV or dictionary boolean flags robustly."""
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "oui", "y"}
    return False


def _pick_metric(rec: Mapping[str, Any], keys: Sequence[str]) -> float | None:
    """Return the first finite float matching one of the candidate keys."""
    for key in keys:
        if key in rec:
            val = _to_finite(rec[key])
            if val is not None:
                return val
    return None


def _record_ld(rec: Mapping[str, Any]) -> float | None:
    """Resolve aerodynamic finesse L/D directly or from CL/CD."""
    ld = _pick_metric(rec, ("finesse", "L/D", "ld", "best_ld"))
    if ld is not None:
        return ld
    cl = _pick_metric(rec, ("CL_cruise", "CL", "cl_vlm", "cl_cfd", "cl"))
    cd = _pick_metric(rec, ("CD", "cd_vlm", "cd_cfd", "cd"))
    if cl is not None and cd is not None and cd > 1e-6:
        return cl / cd
    return None


def _nice_tick_step(max_frames: int, track_width_px: float) -> tuple[int, int]:
    """Choose adaptive major and minor tick steps so frame labels never overlap."""
    span = max(1, int(max_frames))
    target_labels = max(2, int(track_width_px / 64.0))
    raw_step = span / target_labels
    candidates = (1, 2, 5, 10, 20, 25, 50, 100, 200, 250, 500, 1000)
    major = candidates[-1]
    for cand in candidates:
        if cand >= raw_step:
            major = cand
            break
    if major >= 20:
        minor = max(1, major // 5)
    elif major >= 5:
        minor = 1
    else:
        minor = 1
    return (major, minor)


@dataclass(frozen=True)
class TimelineKeyframe:
    """Keyframe marker on the aeronautical Dope Sheet timeline."""

    frame: int
    kind: str
    label: str = ""
    metadata: dict[str, Any] = field(default_factory=dict)

    def __post_init__(self) -> None:
        norm_kind = _KEYFRAME_KIND_ALIASES.get(str(self.kind).strip().lower(), "pareto")
        object.__setattr__(self, "frame", max(0, int(self.frame)))
        object.__setattr__(self, "kind", norm_kind)
        object.__setattr__(self, "label", str(self.label))
        object.__setattr__(self, "metadata", dict(self.metadata))

    @property
    def color(self) -> str:
        """Return Blender-styled diamond hex color for this keyframe kind."""
        return KEYFRAME_COLOR_PARETO if self.kind == "pareto" else KEYFRAME_COLOR_MUTATION


class TimelineRulerTrack(QWidget):
    """Graduated horizontal ruler and diamond keyframe track with bidirectional scrubbing."""

    positionScrubbed = Signal(float)
    scrubStarted = Signal()
    scrubFinished = Signal()

    LEFT_PAD: float = 18.0
    RIGHT_PAD: float = 18.0
    RULER_HEIGHT: float = 22.0

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize the graduated ruler + keyframe track canvas."""
        super().__init__(parent)
        self.setObjectName("TimelineRulerTrack")
        self.setMinimumHeight(58)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.NoFocus)

        self._max_frames: int = 100
        self._position: float = 0.0
        self._keyframes: list[TimelineKeyframe] = []
        self._dragging: bool = False
        self._hovered_keyframe: TimelineKeyframe | None = None

    @property
    def max_frames(self) -> int:
        """Return upper inclusive frame bound."""
        return self._max_frames

    @property
    def position(self) -> float:
        """Return current continuous playhead position in [0, max_frames]."""
        return self._position

    def set_max_frames(self, max_frames: int) -> None:
        """Set maximum frame index and clamp current position."""
        self._max_frames = max(0, int(max_frames))
        self._position = max(0.0, min(float(self._max_frames), self._position))
        self.update()

    def set_position(self, position: float) -> None:
        """Update displayed playhead position clamped to [0, max_frames]."""
        clamped = max(0.0, min(float(self._max_frames), float(position)))
        if not math.isclose(clamped, self._position, abs_tol=1e-9):
            self._position = clamped
            self.update()

    def set_keyframes(self, keyframes: Sequence[TimelineKeyframe]) -> None:
        """Replace displayed keyframe markers along the time axis."""
        self._keyframes = list(keyframes)
        self._hovered_keyframe = None
        self.update()

    def _usable_span_px(self) -> float:
        return max(1.0, float(self.width()) - self.LEFT_PAD - self.RIGHT_PAD)

    def frame_to_x(self, frame: float) -> float:
        """Convert a frame index or continuous position into local widget X pixel coordinate."""
        if self._max_frames <= 0:
            return self.LEFT_PAD
        frac = max(0.0, min(1.0, float(frame) / float(self._max_frames)))
        return self.LEFT_PAD + frac * self._usable_span_px()

    def x_to_position(self, x: float) -> float:
        """Convert a local widget X pixel coordinate into clamped [0, max_frames] float."""
        if self._max_frames <= 0:
            return 0.0
        span = self._usable_span_px()
        frac = max(0.0, min(1.0, (float(x) - self.LEFT_PAD) / span))
        return frac * float(self._max_frames)

    def x_to_frame(self, x: float) -> int:
        """Convert a local widget X pixel coordinate into clamped integer frame index."""
        return int(round(self.x_to_position(x)))

    def _keyframe_center(self, kf: TimelineKeyframe) -> QPointF:
        x = self.frame_to_x(float(kf.frame))
        track_top = self.RULER_HEIGHT + 2.0
        track_h = max(16.0, float(self.height()) - track_top - 4.0)
        if kf.kind == "pareto":
            y = track_top + track_h * 0.34
        else:
            y = track_top + track_h * 0.68
        return QPointF(x, y)

    def _hit_test_keyframe(self, pos: QPointF) -> TimelineKeyframe | None:
        best: TimelineKeyframe | None = None
        best_dist = 9.0
        for kf in self._keyframes:
            c = self._keyframe_center(kf)
            dist = math.hypot(pos.x() - c.x(), pos.y() - c.y())
            if dist <= best_dist:
                best_dist = dist
                best = kf
        return best

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Start scrubbing when pressing the left mouse button on the ruler or track."""
        if event.button() == Qt.MouseButton.LeftButton:
            parent = self.parentWidget()
            if parent is not None:
                parent.setFocus(Qt.FocusReason.MouseFocusReason)
            self._dragging = True
            self.scrubStarted.emit()
            pos = self.x_to_position(event.position().x())
            self.positionScrubbed.emit(pos)
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update scrub position while dragging, or display keyframe tooltips on hover."""
        if self._dragging:
            pos = self.x_to_position(event.position().x())
            self.positionScrubbed.emit(pos)
            event.accept()
            return

        hit = self._hit_test_keyframe(event.position())
        if hit is not self._hovered_keyframe:
            self._hovered_keyframe = hit
            self.update()
        if hit is not None:
            kind_lbl = (
                "Jalon Pareto (Non dominé)"
                if hit.kind == "pareto"
                else "Mutation / Recalage géométrique"
            )
            tip = f"Frame {hit.frame:04d} — {kind_lbl}"
            if hit.label:
                tip = f"{tip}\n{hit.label}"
            QToolTip.showText(event.globalPosition().toPoint(), tip, self)
        else:
            QToolTip.hideText()
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Finish bidirectional scrubbing when releasing the mouse button."""
        if event.button() == Qt.MouseButton.LeftButton and self._dragging:
            pos = self.x_to_position(event.position().x())
            self._dragging = False
            self.positionScrubbed.emit(pos)
            self.scrubFinished.emit()
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Render graduated ruler, dope sheet lanes, keyframe diamonds, and blue playhead."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)

        w = float(self.width())
        h = float(self.height())
        ruler_h = min(self.RULER_HEIGHT, max(16.0, h * 0.36))
        track_top = ruler_h
        track_h = max(12.0, h - track_top)

        # 1. Backgrounds: ruler (#242424) & dope sheet track (#1E1E1E)
        painter.fillRect(QRectF(0.0, 0.0, w, ruler_h), QColor("#242424"))
        painter.fillRect(QRectF(0.0, track_top, w, track_h), QColor("#1E1E1E"))

        painter.setPen(QPen(QColor("#181818"), 1.0))
        painter.drawLine(QPointF(0.0, ruler_h), QPointF(w, ruler_h))

        # Horizontal lane guides inside dope sheet track
        lane_1_y = track_top + track_h * 0.34
        lane_2_y = track_top + track_h * 0.68
        painter.setPen(QPen(QColor("#2A2A2A"), 1.0))
        painter.drawLine(QPointF(self.LEFT_PAD, lane_1_y), QPointF(w - self.RIGHT_PAD, lane_1_y))
        painter.drawLine(QPointF(self.LEFT_PAD, lane_2_y), QPointF(w - self.RIGHT_PAD, lane_2_y))

        # 2. Graduated ruler ticks & vertical grid lines
        major_step, minor_step = _nice_tick_step(self._max_frames, self._usable_span_px())
        font = QFont("JetBrains Mono", 8)
        painter.setFont(font)

        if self._max_frames == 0:
            x0 = self.frame_to_x(0.0)
            painter.setPen(QPen(QColor("#5C5C5C"), 1.0))
            painter.drawLine(QPointF(x0, ruler_h - 8.0), QPointF(x0, ruler_h))
            painter.setPen(QColor("#9E9E9E"))
            painter.drawText(QRectF(x0 - 16.0, 1.0, 32.0, 13.0), Qt.AlignmentFlag.AlignCenter, "0")
        else:
            for f_idx in range(0, self._max_frames + 1, minor_step):
                x = self.frame_to_x(float(f_idx))
                is_major = (f_idx % major_step == 0) or (f_idx == self._max_frames)
                if is_major:
                    painter.setPen(QPen(QColor("#292929"), 1.0))
                    painter.drawLine(QPointF(x, track_top + 1.0), QPointF(x, h))
                    painter.setPen(QPen(QColor("#6E6E6E"), 1.0))
                    painter.drawLine(QPointF(x, ruler_h - 7.0), QPointF(x, ruler_h))
                    painter.setPen(QColor("#9E9E9E"))
                    painter.drawText(
                        QRectF(x - 20.0, 1.0, 40.0, 13.0),
                        Qt.AlignmentFlag.AlignCenter,
                        str(f_idx),
                    )
                else:
                    painter.setPen(QPen(QColor("#454545"), 1.0))
                    painter.drawLine(QPointF(x, ruler_h - 4.0), QPointF(x, ruler_h))

        # 3. Diamond keyframes (#E5B567 Pareto gold, #4C8EDA structural mutation sky-blue)
        current_int = int(round(self._position))
        for kf in self._keyframes:
            if kf.frame > self._max_frames:
                continue
            center = self._keyframe_center(kf)
            is_active = kf.frame == current_int or kf is self._hovered_keyframe
            radius = 5.5 if is_active else 4.5
            diamond = QPolygonF(
                [
                    QPointF(center.x(), center.y() - radius),
                    QPointF(center.x() + radius, center.y()),
                    QPointF(center.x(), center.y() + radius),
                    QPointF(center.x() - radius, center.y()),
                ]
            )
            painter.setBrush(QBrush(QColor(kf.color)))
            border_color = QColor("#FFFFFF") if is_active else QColor("#141414")
            painter.setPen(QPen(border_color, 1.4 if is_active else 1.0))
            painter.drawPolygon(diamond)

        # 4. Playhead (#4772B3) spanning ruler + track with top numeric pill
        px = self.frame_to_x(self._position)
        playhead_col = QColor(PLAYHEAD_COLOR)
        painter.setPen(QPen(playhead_col, 2.0))
        painter.drawLine(QPointF(px, ruler_h), QPointF(px, h))

        badge_w = 34.0
        badge_h = max(13.0, ruler_h - 4.0)
        badge_x = max(2.0, min(w - badge_w - 2.0, px - badge_w * 0.5))
        badge_rect = QRectF(badge_x, 2.0, badge_w, badge_h)
        painter.setBrush(QBrush(playhead_col))
        painter.setPen(Qt.PenStyle.NoPen)
        painter.drawRoundedRect(badge_rect, 3.0, 3.0)

        painter.setPen(QColor("#FFFFFF"))
        painter.setFont(QFont("JetBrains Mono", 8, QFont.Weight.Bold))
        painter.drawText(badge_rect, Qt.AlignmentFlag.AlignCenter, str(current_int))


class TimelineEditor(QFrame):
    """Blender-inspired 95 px Dope Sheet / Timeline for NSGA-II morphing and CFD particle advection."""

    frameChanged = Signal(int)
    scrubPositionChanged = Signal(float)
    playbackStateChanged = Signal(bool)
    modeChanged = Signal(str)
    geometryMorphRequested = Signal(dict)
    designVectorMorphed = Signal(object)
    cfdParticleStepRequested = Signal(float)
    cfdParticlePayloadRequested = Signal(dict)

    def __init__(
        self,
        parent: QWidget | None = None,
        *,
        max_frames: int = 100,
        fps: int = 30,
    ) -> None:
        """Build the 95 px transport bar, graduated ruler track, and 30/60 FPS playback timer."""
        super().__init__(parent)
        self.setObjectName("TimelineEditor")
        self.setProperty("blenderEditor", True)
        self.setFixedHeight(TIMELINE_HEIGHT_PX)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setStyleSheet(
            "QFrame#TimelineEditor {"
            " background-color: #242424;"
            " border-top: 1px solid #181818;"
            "}"
        )

        self._max_frames: int = max(0, int(max_frames))
        self._position: float = 0.0
        self._current_frame: int = 0
        self._fps: int = 30 if int(fps) <= 30 else 60
        self._loop: bool = True
        self._mode: str = MODE_EVOLUTION
        self._is_playing: bool = False
        self._cfd_phase: float = 0.0

        self._history: list[dict[str, Any]] = []
        self._history_vectors: list[list[float]] = []
        self._keyframes: list[TimelineKeyframe] = []
        self._bound_viewport: Any = None

        self.playback_timer = QTimer(self)
        self.playback_timer.setInterval(self._timer_interval_ms())
        self.playback_timer.timeout.connect(self._on_playback_tick)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self._build_transport_bar()
        root.addWidget(self.transport_bar)

        self.track = TimelineRulerTrack(self)
        self.track.set_max_frames(self._max_frames)
        self.track.positionScrubbed.connect(self._on_track_scrubbed)
        root.addWidget(self.track, stretch=1)

        self._refresh_counter_label()
        self._refresh_play_button_visual()

    def _build_transport_bar(self) -> None:
        self.transport_bar = QFrame(self)
        self.transport_bar.setObjectName("TimelineTransportBar")
        self.transport_bar.setFixedHeight(30)
        self.transport_bar.setStyleSheet(
            "QFrame#TimelineTransportBar {"
            " background-color: #242424;"
            " border-bottom: 1px solid #222222;"
            "}"
        )

        bar = QHBoxLayout(self.transport_bar)
        bar.setContentsMargins(8, 2, 8, 2)
        bar.setSpacing(6)

        # Left: Mode selector & FPS selector
        self.combo_mode = QComboBox(self.transport_bar)
        self.combo_mode.setObjectName("TimelineModeCombo")
        self.combo_mode.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_mode.addItem("NSGA-II Morphing", MODE_EVOLUTION)
        self.combo_mode.addItem("CFD Particules", MODE_CFD_PARTICLES)
        self.combo_mode.setFixedHeight(22)
        self.combo_mode.currentIndexChanged.connect(self._on_mode_combo_changed)
        bar.addWidget(self.combo_mode)

        self.combo_fps = QComboBox(self.transport_bar)
        self.combo_fps.setObjectName("TimelineFpsCombo")
        self.combo_fps.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.combo_fps.addItem("30 FPS", 30)
        self.combo_fps.addItem("60 FPS", 60)
        self.combo_fps.setCurrentIndex(0 if self._fps == 30 else 1)
        self.combo_fps.setFixedHeight(22)
        self.combo_fps.currentIndexChanged.connect(self._on_fps_combo_changed)
        bar.addWidget(self.combo_fps)

        bar.addStretch(1)

        # Center: Transport icon blocks (|<, <, Play/Pause, >, >|) + Frame counter
        self.btn_jump_start = self._make_transport_button(
            "TimelineJumpStartBtn", "fa5s.step-backward", "|<", "Saut au début (|<)"
        )
        self.btn_step_back = self._make_transport_button(
            "TimelineStepBackBtn", "fa5s.chevron-left", "<", "Pas arrière (<)"
        )
        self.btn_play_pause = self._make_transport_button(
            "TimelinePlayPauseBtn", "fa5s.play", "▶", "Lecture / Arrêt (Espace)", checkable=True
        )
        self.btn_step_forward = self._make_transport_button(
            "TimelineStepForwardBtn", "fa5s.chevron-right", ">", "Pas avant (>)"
        )
        self.btn_jump_end = self._make_transport_button(
            "TimelineJumpEndBtn", "fa5s.step-forward", ">|", "Saut à la fin (>|)"
        )

        self.btn_jump_start.clicked.connect(self.jump_to_start)
        self.btn_step_back.clicked.connect(lambda: self.step_backward(1))
        self.btn_play_pause.clicked.connect(self.toggle_playback)
        self.btn_step_forward.clicked.connect(lambda: self.step_forward(1))
        self.btn_jump_end.clicked.connect(self.jump_to_end)

        for btn in (
            self.btn_jump_start,
            self.btn_step_back,
            self.btn_play_pause,
            self.btn_step_forward,
            self.btn_jump_end,
        ):
            bar.addWidget(btn)

        bar.addSpacing(8)

        self.lbl_frame_counter = QLabel("Frame: 0000 / 0100", self.transport_bar)
        self.lbl_frame_counter.setObjectName("TimelineFrameCounter")
        self.lbl_frame_counter.setStyleSheet(
            "QLabel#TimelineFrameCounter {"
            " background-color: #1D1D1D;"
            " color: #E6E6E6;"
            " border: 1px solid #181818;"
            " border-radius: 4px;"
            " padding: 2px 8px;"
            " font-family: 'JetBrains Mono', 'SF Mono', monospace;"
            " font-size: 11px;"
            " font-weight: 700;"
            "}"
        )
        bar.addWidget(self.lbl_frame_counter)

        bar.addStretch(1)

        # Right: Keyframe legend & Loop toggle
        self.lbl_legend_pareto = QLabel("◆ Pareto", self.transport_bar)
        self.lbl_legend_pareto.setStyleSheet(
            f"color: {KEYFRAME_COLOR_PARETO}; font-size: 10px; font-weight: 600;"
        )
        self.lbl_legend_mutation = QLabel("◆ Mutation", self.transport_bar)
        self.lbl_legend_mutation.setStyleSheet(
            f"color: {KEYFRAME_COLOR_MUTATION}; font-size: 10px; font-weight: 600;"
        )
        bar.addWidget(self.lbl_legend_pareto)
        bar.addWidget(self.lbl_legend_mutation)

        self.btn_loop = QPushButton("Boucle", self.transport_bar)
        self.btn_loop.setObjectName("TimelineLoopBtn")
        self.btn_loop.setCheckable(True)
        self.btn_loop.setChecked(self._loop)
        self.btn_loop.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        self.btn_loop.setFixedHeight(22)
        self.btn_loop.setStyleSheet(
            "QPushButton { background-color: #2B2B2B; border: 1px solid #181818; border-radius: 4px;"
            " color: #9E9E9E; padding: 1px 7px; font-size: 10px; }"
            "QPushButton:hover { background-color: #3D3D3D; color: #E6E6E6; }"
            "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
        )
        self.btn_loop.toggled.connect(self.set_loop)
        bar.addWidget(self.btn_loop)

    def _make_transport_button(
        self,
        object_name: str,
        icon_name: str,
        fallback_text: str,
        tooltip: str,
        *,
        checkable: bool = False,
    ) -> QPushButton:
        btn = QPushButton(self.transport_bar)
        btn.setObjectName(object_name)
        btn.setFocusPolicy(Qt.FocusPolicy.NoFocus)
        btn.setCheckable(checkable)
        btn.setFixedSize(26, 22)
        btn.setToolTip(tooltip)
        ico = blender_icon(icon_name, "#E6E6E6")
        if not ico.isNull():
            btn.setIcon(ico)
        else:
            btn.setText(fallback_text)
        btn.setStyleSheet(
            "QPushButton { background-color: #2B2B2B; border: 1px solid #181818; border-radius: 4px; color: #E6E6E6; }"
            "QPushButton:hover { background-color: #3D3D3D; }"
            "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
        )
        return btn

    # ------------------------------------------------------------------ #
    # Properties & state accessors
    # ------------------------------------------------------------------ #
    @property
    def timer(self) -> QTimer:
        """Alias to internal playback QTimer."""
        return self.playback_timer

    @property
    def current_frame(self) -> int:
        """Return active integer frame clamped to [0, max_frames]."""
        return self._current_frame

    @property
    def position(self) -> float:
        """Return continuous playhead position in [0.0, max_frames]."""
        return self._position

    @property
    def max_frames(self) -> int:
        """Return maximum inclusive frame index."""
        return self._max_frames

    @property
    def fps(self) -> int:
        """Return active playback frame rate (30 or 60)."""
        return self._fps

    @property
    def is_playing(self) -> bool:
        """Return True while internal playback timer is active."""
        return self._is_playing

    @property
    def loop_enabled(self) -> bool:
        """Return True when timeline playback wraps from max_frames back to 0."""
        return self._loop

    @property
    def mode(self) -> str:
        """Return active timeline mode ('evolution' or 'cfd_particles')."""
        return self._mode

    @property
    def keyframes(self) -> tuple[TimelineKeyframe, ...]:
        """Return immutable tuple of registered keyframes sorted by frame."""
        return tuple(self._keyframes)

    def keyframes_of_kind(self, kind: str) -> list[TimelineKeyframe]:
        """Return keyframes matching 'pareto' or 'mutation'."""
        norm = _KEYFRAME_KIND_ALIASES.get(str(kind).strip().lower(), str(kind).strip().lower())
        return [kf for kf in self._keyframes if kf.kind == norm]

    @property
    def history_count(self) -> int:
        """Return number of loaded genetic history generations."""
        return len(self._history)

    # ------------------------------------------------------------------ #
    # Transport, playback & FPS controls
    # ------------------------------------------------------------------ #
    def _timer_interval_ms(self) -> int:
        return max(10, int(round(1000.0 / float(self._fps))))

    def _refresh_counter_label(self) -> None:
        self.lbl_frame_counter.setText(f"Frame: {self._current_frame:04d} / {self._max_frames:04d}")

    def _refresh_play_button_visual(self) -> None:
        self.btn_play_pause.blockSignals(True)
        self.btn_play_pause.setChecked(self._is_playing)
        self.btn_play_pause.blockSignals(False)
        icon_name = "fa5s.pause" if self._is_playing else "fa5s.play"
        ico = blender_icon(icon_name, "#FFFFFF" if self._is_playing else "#E6E6E6")
        if not ico.isNull():
            self.btn_play_pause.setIcon(ico)
        else:
            self.btn_play_pause.setText("❚❚" if self._is_playing else "▶")

    def _on_mode_combo_changed(self, idx: int) -> None:
        data = self.combo_mode.itemData(idx)
        if isinstance(data, str):
            self.set_mode(data)

    def _on_fps_combo_changed(self, idx: int) -> None:
        data = self.combo_fps.itemData(idx)
        if data is not None:
            self.set_fps(int(data))

    def set_fps(self, fps: int) -> int:
        """Set playback frame rate (30 or 60 FPS) and update QTimer interval."""
        resolved = 30 if int(fps) <= 30 else 60
        self._fps = resolved
        self.playback_timer.setInterval(self._timer_interval_ms())
        target_idx = 0 if resolved == 30 else 1
        if self.combo_fps.currentIndex() != target_idx:
            self.combo_fps.blockSignals(True)
            self.combo_fps.setCurrentIndex(target_idx)
            self.combo_fps.blockSignals(False)
        return self._fps

    def set_loop(self, enabled: bool) -> None:
        """Enable or disable wrap-around looping at max_frames."""
        self._loop = bool(enabled)
        if self.btn_loop.isChecked() != self._loop:
            self.btn_loop.blockSignals(True)
            self.btn_loop.setChecked(self._loop)
            self.btn_loop.blockSignals(False)

    def set_mode(self, mode: str) -> str:
        """Switch timeline between 'evolution' (NSGA-II morphing) and 'cfd_particles'."""
        norm = _MODE_ALIASES.get(str(mode).strip().lower())
        if norm is None:
            raise ValueError(f"Mode timeline inconnu : {mode!r}")
        if norm == self._mode:
            return self._mode
        self._mode = norm
        target_idx = 0 if norm == MODE_EVOLUTION else 1
        if self.combo_mode.currentIndex() != target_idx:
            self.combo_mode.blockSignals(True)
            self.combo_mode.setCurrentIndex(target_idx)
            self.combo_mode.blockSignals(False)
        self.modeChanged.emit(self._mode)
        return self._mode

    def play(self) -> bool:
        """Start 30/60 FPS timeline playback."""
        if self._is_playing:
            return True
        self._is_playing = True
        self.playback_timer.setInterval(self._timer_interval_ms())
        self.playback_timer.start()
        self._refresh_play_button_visual()
        self.playbackStateChanged.emit(True)
        return True

    def pause(self) -> bool:
        """Pause timeline playback while keeping the current playhead position."""
        was_playing = self._is_playing or self.playback_timer.isActive()
        if self.playback_timer.isActive():
            self.playback_timer.stop()
        self._is_playing = False
        self._refresh_play_button_visual()
        if was_playing:
            self.playbackStateChanged.emit(False)
        return False

    def stop(self) -> None:
        """Stop playback timer cleanly (safe for teardown / closeEvent)."""
        self.pause()

    def toggle_playback(self) -> bool:
        """Toggle between Play and Pause states."""
        if self._is_playing:
            return self.pause()
        return self.play()

    def jump_to_start(self) -> int:
        """Move playhead immediately to frame 0."""
        return self.set_frame(0)

    def jump_to_end(self) -> int:
        """Move playhead immediately to max_frames."""
        return self.set_frame(self._max_frames)

    def step_backward(self, steps: int = 1) -> int:
        """Step playhead backward by ``steps`` frames, clamped to 0."""
        return self.set_frame(self._current_frame - max(1, int(steps)))

    def step_forward(self, steps: int = 1) -> int:
        """Step playhead forward by ``steps`` frames, clamped to max_frames."""
        return self.set_frame(self._current_frame + max(1, int(steps)))

    def set_max_frames(self, max_frames: int) -> int:
        """Update inclusive upper frame bound and clamp active playhead."""
        self._max_frames = max(0, int(max_frames))
        self.track.set_max_frames(self._max_frames)
        self._position = max(0.0, min(float(self._max_frames), self._position))
        self._current_frame = int(round(self._position))
        self.track.set_position(self._position)
        self._refresh_counter_label()
        return self._max_frames

    def set_frame(self, frame: int, *, emit_signals: bool = True) -> int:
        """Set integer playhead frame clamped to [0, max_frames]."""
        clamped = max(0, min(self._max_frames, int(frame)))
        self.set_position(float(clamped), emit_signals=emit_signals)
        return self._current_frame

    def set_position(self, position: float, *, emit_signals: bool = True) -> float:
        """Set continuous playhead position clamped to [0.0, max_frames] and trigger morph/CFD."""
        clamped = max(0.0, min(float(self._max_frames), float(position)))
        prev_frame = self._current_frame
        self._position = clamped
        self._current_frame = int(round(clamped))
        self.track.set_position(clamped)
        self._refresh_counter_label()

        if emit_signals:
            self.scrubPositionChanged.emit(clamped)
            if self._current_frame != prev_frame:
                self.frameChanged.emit(self._current_frame)
            self._dispatch_active_mode(clamped, delta_phase=None)
        return self._position

    def _on_track_scrubbed(self, pos: float) -> None:
        self.set_position(pos, emit_signals=True)

    def _on_playback_tick(self) -> None:
        if self._max_frames <= 0:
            if self._mode == MODE_CFD_PARTICLES:
                dp = 0.025 * (60.0 / max(15, self._fps))
                self._cfd_phase = (self._cfd_phase + dp) % 1.0
                self._dispatch_active_mode(0.0, delta_phase=dp)
            else:
                self.pause()
            return

        next_pos = float(self._current_frame) + 1.0
        if next_pos > float(self._max_frames):
            if self._loop:
                next_pos = 0.0
            else:
                self.set_position(float(self._max_frames), emit_signals=True)
                self.pause()
                return
        self.set_position(next_pos, emit_signals=True)

    def _dispatch_active_mode(self, position: float, *, delta_phase: float | None) -> None:
        if self._mode == MODE_CFD_PARTICLES:
            if delta_phase is None:
                denom = max(1, self._max_frames)
                phase = (float(position) / float(denom)) % 1.0
                self._cfd_phase = phase
                dp = 0.0
            else:
                phase = self._cfd_phase
                dp = float(delta_phase)
            payload = {
                "frame": self._current_frame,
                "position": float(position),
                "phase": float(phase),
                "delta_phase": dp,
                "fps": self._fps,
                "mode": MODE_CFD_PARTICLES,
            }
            self.cfdParticleStepRequested.emit(float(phase))
            self.cfdParticlePayloadRequested.emit(payload)
            self._apply_cfd_to_bound_viewport(payload)
            return

        if not self._history:
            return
        state = self.interpolated_state_at(position)
        self.geometryMorphRequested.emit(state)
        self.designVectorMorphed.emit(list(state.get("x", [])))
        self._apply_morph_to_bound_viewport(state)

    # ------------------------------------------------------------------ #
    # Keyframes & Genetic Archive (NSGA-II Morphing)
    # ------------------------------------------------------------------ #
    def clear_keyframes(self) -> None:
        """Remove all timeline keyframe markers."""
        self._keyframes.clear()
        self.track.set_keyframes(self._keyframes)

    def add_keyframe(
        self,
        frame: int,
        kind: str = "pareto",
        label: str = "",
        metadata: Mapping[str, Any] | None = None,
    ) -> TimelineKeyframe:
        """Add or update a keyframe diamond marker at ``frame``."""
        clamped_f = max(0, min(self._max_frames, int(frame)))
        kf = TimelineKeyframe(
            frame=clamped_f,
            kind=kind,
            label=label,
            metadata=dict(metadata) if metadata is not None else {},
        )
        self._keyframes = [
            existing
            for existing in self._keyframes
            if not (existing.frame == kf.frame and existing.kind == kf.kind)
        ]
        self._keyframes.append(kf)
        self._keyframes.sort(key=lambda item: (item.frame, item.kind))
        self.track.set_keyframes(self._keyframes)
        return kf

    def set_keyframes(self, keyframes: Sequence[TimelineKeyframe | Mapping[str, Any]]) -> None:
        """Replace all keyframe markers from TimelineKeyframe instances or dicts."""
        parsed: list[TimelineKeyframe] = []
        for item in keyframes:
            if isinstance(item, TimelineKeyframe):
                kf = TimelineKeyframe(
                    frame=max(0, min(self._max_frames, item.frame)),
                    kind=item.kind,
                    label=item.label,
                    metadata=item.metadata,
                )
            elif isinstance(item, Mapping):
                kf = TimelineKeyframe(
                    frame=max(0, min(self._max_frames, int(item.get("frame", 0)))),
                    kind=str(item.get("kind", "pareto")),
                    label=str(item.get("label", "")),
                    metadata=item.get("metadata") if isinstance(item.get("metadata"), Mapping) else {},
                )
            else:
                continue
            parsed.append(kf)
        parsed.sort(key=lambda item: (item.frame, item.kind))
        self._keyframes = parsed
        self.track.set_keyframes(self._keyframes)

    @staticmethod
    def _extract_dna_vector(rec: Mapping[str, Any]) -> list[float]:
        """Extract or reconstruct a valid smooth (11) or legacy (14) DNA design vector."""
        smooth_keys = keys_for("smooth")
        legacy_keys = keys_for("legacy")
        raw_x = rec.get("x", rec.get("vector"))
        if isinstance(raw_x, Sequence) and not isinstance(raw_x, (str, bytes)):
            if len(raw_x) in (len(smooth_keys), len(legacy_keys)):
                vals = [_to_finite(v) for v in raw_x]
                if all(v is not None for v in vals):
                    return [float(v) for v in vals if v is not None]

        # Handle numpy arrays cleanly without requiring numpy import here
        if raw_x is not None and hasattr(raw_x, "tolist") and callable(raw_x.tolist):
            as_list = raw_x.tolist()
            if isinstance(as_list, list) and len(as_list) in (len(smooth_keys), len(legacy_keys)):
                vals = [_to_finite(v) for v in as_list]
                if all(v is not None for v in vals):
                    return [float(v) for v in vals if v is not None]

        source: dict[str, Any] = dict(rec)
        for nested_key in ("params", "design"):
            nested = rec.get(nested_key)
            if isinstance(nested, Mapping):
                for k, v in nested.items():
                    source.setdefault(k, v)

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
        base = [float(v) for v in default_vector("smooth")]
        for idx, k in enumerate(smooth_keys):
            for alias in alias_map.get(k, (k,)):
                val = _to_finite(source.get(alias))
                if val is not None:
                    base[idx] = val
                    break
        return base

    def _detect_keyframes_from_history(self) -> list[TimelineKeyframe]:
        """Detect Pareto milestones (#E5B567) and structural mutations (#4C8EDA)."""
        n_rec = len(self._history)
        if n_rec == 0:
            return []

        detected: list[TimelineKeyframe] = []
        rel_threshold = 1e-4 if n_rec <= 10 else 0.02

        best_ld = -math.inf
        last_pareto_ld = -math.inf
        best_cl = -math.inf
        best_cd = math.inf
        last_pareto_frame = -1

        step_norms: list[float] = []
        for idx in range(1, n_rec):
            v_prev = self._history_vectors[idx - 1]
            v_curr = self._history_vectors[idx]
            if len(v_prev) == len(v_curr) and len(v_curr) > 0:
                sq = 0.0
                for a, b in zip(v_prev, v_curr):
                    scale = max(1e-2, abs(a))
                    d = (b - a) / scale
                    sq += d * d
                step_norms.append(math.sqrt(sq / float(len(v_curr))))
            else:
                step_norms.append(0.0)

        mean_step = sum(step_norms) / len(step_norms) if step_norms else 0.0
        if len(step_norms) >= 3:
            var = sum((s - mean_step) ** 2 for s in step_norms) / len(step_norms)
            std_step = math.sqrt(var)
        else:
            std_step = 0.0
        mutation_cutoff = max(0.12, mean_step + 1.5 * std_step)

        for idx, rec in enumerate(self._history):
            # 1. Pareto milestones (gold #E5B567)
            explicit_pareto = any(
                _parse_bool(rec.get(flag))
                for flag in ("is_pareto", "pareto_milestone", "non_dominated", "is_pareto_milestone")
            )
            cl = _pick_metric(rec, ("CL_cruise", "CL", "cl_vlm", "cl_cfd", "cl"))
            cd = _pick_metric(rec, ("CD", "cd_vlm", "cd_cfd", "cd"))
            ld = _record_ld(rec)

            auto_pareto = False
            if ld is not None:
                if best_ld == -math.inf:
                    best_ld = ld
                    last_pareto_ld = ld
                    auto_pareto = True
                elif ld > best_ld:
                    best_ld = ld
                    if ld >= last_pareto_ld + rel_threshold * max(1.0, abs(last_pareto_ld)):
                        auto_pareto = True
                        last_pareto_ld = ld
            if cl is not None and cd is not None:
                if best_cl == -math.inf or best_cd == math.inf:
                    best_cl = cl
                    best_cd = cd
                elif (
                    cl > best_cl + rel_threshold * max(0.05, abs(best_cl))
                    or cd < best_cd - rel_threshold * max(1e-3, abs(best_cd))
                ):
                    auto_pareto = True
                    best_cl = max(best_cl, cl)
                    best_cd = min(best_cd, cd)

            if explicit_pareto or auto_pareto:
                ld_txt = f"L/D={ld:.2f}" if ld is not None else "Non dominé"
                detected.append(
                    TimelineKeyframe(
                        frame=idx,
                        kind="pareto",
                        label=str(rec.get("pareto_label") or ld_txt),
                        metadata={"L/D": ld},
                    )
                )
                last_pareto_frame = idx

            # 2. Structural mutations / recalibrations (sky-blue #4C8EDA)
            explicit_mut = any(
                _parse_bool(rec.get(flag))
                for flag in ("is_mutation", "structural_mutation", "recalibration", "mutation")
            )
            auto_mut = idx > 0 and step_norms[idx - 1] >= mutation_cutoff
            if explicit_mut or auto_mut:
                delta_norm = step_norms[idx - 1] if idx > 0 else 0.0
                detected.append(
                    TimelineKeyframe(
                        frame=idx,
                        kind="mutation",
                        label=str(rec.get("mutation_label") or f"Recalage Δ={delta_norm:.2f}"),
                        metadata={"delta_norm": delta_norm},
                    )
                )

        # Ensure the overall best Pareto generation is marked if not already tagged
        if best_ld > -math.inf and n_rec > 1 and last_pareto_frame != n_rec - 1:
            best_idx = max(
                range(n_rec),
                key=lambda i: _record_ld(self._history[i]) or -math.inf,
            )
            if not any(k.frame == best_idx and k.kind == "pareto" for k in detected):
                detected.append(
                    TimelineKeyframe(
                        frame=best_idx,
                        kind="pareto",
                        label=f"Optimum L/D={best_ld:.2f}",
                        metadata={"L/D": best_ld},
                    )
                )

        detected.sort(key=lambda item: (item.frame, item.kind))
        return detected

    def load_history(
        self,
        records: Sequence[Mapping[str, Any]],
        *,
        auto_detect_keyframes: bool = True,
    ) -> int:
        """Load an optimization archive for continuous bidirectional scrubbing & 3D morphing."""
        self._history = [dict(r) for r in records]
        self._history_vectors = [self._extract_dna_vector(r) for r in self._history]

        if self._history:
            self.set_max_frames(max(0, len(self._history) - 1))
        else:
            self.set_max_frames(0)

        if auto_detect_keyframes:
            self._keyframes = self._detect_keyframes_from_history()
            self.track.set_keyframes(self._keyframes)
        else:
            self.clear_keyframes()

        self.set_position(0.0, emit_signals=False)
        return len(self._history)

    load_optimization_archive = load_history
    set_archive = load_history

    def load_history_csv(self, csv_path: str | Path) -> int:
        """Load a droneopt NSGA-II history.csv archive, selecting the best individual per generation."""
        path = Path(csv_path)
        if not path.is_file():
            raise FileNotFoundError(f"Archive history.csv introuvable : {path}")

        rows_by_gen: dict[int, list[dict[str, Any]]] = {}
        sequential_rows: list[dict[str, Any]] = []
        has_gen_col = False

        with path.open("r", encoding="utf-8", newline="") as handle:
            reader = csv.DictReader(handle)
            for raw_row in reader:
                parsed: dict[str, Any] = {}
                for col, raw_val in raw_row.items():
                    if col is None:
                        continue
                    txt = str(raw_val).strip() if raw_val is not None else ""
                    if txt == "":
                        continue
                    low = txt.lower()
                    if low in {"true", "false"}:
                        parsed[col] = low == "true"
                    else:
                        num = _to_finite(txt)
                        parsed[col] = num if num is not None else txt
                if not parsed:
                    continue
                sequential_rows.append(parsed)
                gen_val = _to_finite(parsed.get("gen"))
                if gen_val is not None:
                    has_gen_col = True
                    rows_by_gen.setdefault(int(round(gen_val)), []).append(parsed)

        if has_gen_col and rows_by_gen:
            selected: list[dict[str, Any]] = []
            for gen_idx in sorted(rows_by_gen):
                candidates = rows_by_gen[gen_idx]
                best = max(
                    candidates,
                    key=lambda r: (
                        1 if _parse_bool(r.get("feasible", False)) else 0,
                        1 if _parse_bool(r.get("valid", True)) else 0,
                        _pick_metric(r, ("finesse", "L/D", "ld")) or -1e9,
                        -(_to_finite(r.get("gmax")) or 0.0),
                    ),
                )
                selected.append(best)
            return self.load_history(selected, auto_detect_keyframes=True)

        return self.load_history(sequential_rows, auto_detect_keyframes=True)

    def interpolated_state_at(self, position: float) -> dict[str, Any]:
        """Compute linearly morphed 3D geometry parameters and aerodynamic metrics at ``position``."""
        clamped = max(0.0, min(float(self._max_frames), float(position)))
        if not self._history:
            return {
                "frame": int(round(clamped)),
                "position": clamped,
                "mode": self._mode,
            }

        n_rec = len(self._history)
        i0 = max(0, min(n_rec - 1, int(math.floor(clamped))))
        i1 = max(0, min(n_rec - 1, int(math.ceil(clamped))))
        alpha = max(0.0, min(1.0, clamped - float(i0))) if i0 != i1 else 0.0

        rec0 = self._history[i0]
        rec1 = self._history[i1]
        vec0 = self._history_vectors[i0]
        vec1 = self._history_vectors[i1]

        if len(vec0) == len(vec1):
            morphed_vec = [(1.0 - alpha) * a + alpha * b for a, b in zip(vec0, vec1)]
        else:
            morphed_vec = list(vec0 if alpha < 0.5 else vec1)

        nearest = rec0 if alpha < 0.5 else rec1
        payload: dict[str, Any] = dict(nearest)
        payload["frame"] = int(round(clamped))
        payload["position"] = float(clamped)
        payload["alpha"] = float(alpha)
        payload["mode"] = self._mode
        payload["x"] = list(morphed_vec)
        payload["vector"] = list(morphed_vec)

        mode_name = "legacy" if len(morphed_vec) == len(keys_for("legacy")) else "smooth"
        for key, val in zip(keys_for(mode_name), morphed_vec):
            payload[key] = float(val)

        for mkey in _INTERP_METRIC_KEYS:
            v0 = _to_finite(rec0.get(mkey))
            v1 = _to_finite(rec1.get(mkey))
            if v0 is not None and v1 is not None:
                payload[mkey] = (1.0 - alpha) * v0 + alpha * v1
            elif v0 is not None and alpha < 0.5:
                payload[mkey] = v0
            elif v1 is not None and alpha >= 0.5:
                payload[mkey] = v1

        return payload

    # ------------------------------------------------------------------ #
    # Direct duck-typed viewport binding
    # ------------------------------------------------------------------ #
    def bind_viewport(self, viewport: Any) -> None:
        """Bind a 3D viewport (AerodynamicViewportStudio or duck-typed stub) to receive morph & CFD steps."""
        self._bound_viewport = viewport

    def _apply_morph_to_bound_viewport(self, payload: Mapping[str, Any]) -> None:
        vp = self._bound_viewport
        if vp is None:
            return
        loader = getattr(vp, "load_candidate_geometry", None)
        if callable(loader):
            loader(dict(payload))
            return
        updater = getattr(vp, "update_from_vector", None)
        raw_x = payload.get("x")
        if callable(updater) and isinstance(raw_x, Sequence):
            updater(list(raw_x), metrics=dict(payload))

    @staticmethod
    def dispatch_cfd_particle_step(viewport: Any, payload: Mapping[str, Any]) -> None:
        """Advance CFD particles on a duck-typed viewport or AerodynamicViewportStudio."""
        if viewport is None:
            return
        stepper = getattr(viewport, "step_cfd_particles", None)
        dp = _to_finite(payload.get("delta_phase"))
        phase = _to_finite(payload.get("phase"))
        if callable(stepper):
            if dp is not None and dp > 0.0:
                stepper(delta_phase=dp)
            else:
                stepper(phase=phase)
            return
        inner = getattr(viewport, "viewport_3d", None)
        inner_step = getattr(inner, "step_particles", None)
        if callable(inner_step):
            if (
                inner is not None
                and hasattr(inner, "_particle_phase")
                and phase is not None
                and (dp is None or dp <= 0.0)
            ):
                inner._particle_phase = float(phase) % 1.0
                inner_step(delta_phase=0.0)
            else:
                inner_step(delta_phase=dp if dp is not None and dp > 0.0 else None)

    def _apply_cfd_to_bound_viewport(self, payload: Mapping[str, Any]) -> None:
        self.dispatch_cfd_particle_step(self._bound_viewport, payload)

    # ------------------------------------------------------------------ #
    # Keyboard & lifecycle events
    # ------------------------------------------------------------------ #
    def keyPressEvent(self, event: QKeyEvent) -> None:
        """Handle Spacebar Play/Pause toggle and frame-step navigation keys."""
        key = event.key()
        if key == Qt.Key.Key_Space:
            if not event.isAutoRepeat():
                self.toggle_playback()
            event.accept()
            return
        if key == Qt.Key.Key_Left:
            self.step_backward(1)
            event.accept()
            return
        if key == Qt.Key.Key_Right:
            self.step_forward(1)
            event.accept()
            return
        if key == Qt.Key.Key_Home:
            self.jump_to_start()
            event.accept()
            return
        if key == Qt.Key.Key_End:
            self.jump_to_end()
            event.accept()
            return
        super().keyPressEvent(event)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Ensure internal QTimer stops cleanly on close."""
        self.stop()
        super().closeEvent(event)
