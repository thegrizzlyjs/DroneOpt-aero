"""Menu radial (Pie Menu) Studio déclenché par la touche Z."""
from __future__ import annotations

import math
from typing import ClassVar

from PySide6.QtCore import QPoint, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QFont, QKeyEvent, QMouseEvent, QPainter, QPaintEvent, QPen
from PySide6.QtWidgets import QWidget


class PieMenuOverlay(QWidget):
    """Menu radial transparent déclenché par raccourci clavier contextuel (Z)."""

    modeSelected = Signal(str)

    MODES: ClassVar[list[tuple[str, float]]] = [
        ("Solid Clay", 90.0),    # Haut
        ("CFD Physics", 0.0),    # Droite
        ("X-Ray", 270.0),        # Bas
        ("Wireframe", 180.0),    # Gauche
    ]

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize radial pie menu with 4 orthogonal shading quadrants."""
        super().__init__(parent)
        self.setObjectName("PieMenuOverlay")
        if parent is None:
            self.setWindowFlags(Qt.WindowType.FramelessWindowHint)
        else:
            self.setWindowFlags(Qt.WindowType.Widget | Qt.WindowType.FramelessWindowHint)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._radius_inner: float = 35.0
        self._radius_outer: float = 110.0
        self._center: QPoint = QPoint(120, 120)
        self.setFixedSize(240, 240)
        self._hovered_index: int = -1
        self.hide()

    @property
    def hovered_index(self) -> int:
        """Return currently highlighted quadrant index (-1 when inside deadzone)."""
        return self._hovered_index

    def display_at(self, global_pos: QPoint) -> None:
        """Center the radial pie menu at global screen coordinates."""
        parent = self.parentWidget()
        local_center = parent.mapFromGlobal(global_pos) if parent is not None else global_pos
        self.display_at_local(local_center)

    def display_at_local(self, local_pos: QPoint) -> None:
        """Center the radial pie menu at parent-local (or widget) coordinates."""
        pos = QPoint(local_pos.x() - self.width() // 2, local_pos.y() - self.height() // 2)
        parent = self.parentWidget()
        if parent is not None:
            max_x = max(0, parent.width() - self.width())
            max_y = max(0, parent.height() - self.height())
            pos = QPoint(max(0, min(max_x, pos.x())), max(0, min(max_y, pos.y())))
        self.move(pos)
        self._hovered_index = -1
        self.show()
        self.raise_()
        self.setFocus()
        self.update()

    def mode_for_point(self, mouse_pos: QPoint) -> str | None:
        """Return shading mode name for local widget coordinates, or None outside active ring."""
        idx = self._get_quadrant_under_mouse(mouse_pos)
        if 0 <= idx < len(self.MODES):
            return self.MODES[idx][0]
        return None

    def _get_quadrant_under_mouse(self, mouse_pos: QPoint) -> int:
        """Map local widget coordinates to quadrant index 0..3, or -1 outside active ring."""
        dx = float(mouse_pos.x() - self._center.x())
        dy = -float(mouse_pos.y() - self._center.y())  # Inversion repère écran Qt
        dist = math.hypot(dx, dy)
        if dist < self._radius_inner or dist > self._radius_outer + 20.0:
            return -1

        angle_deg = math.degrees(math.atan2(dy, dx)) % 360.0
        if 45.0 <= angle_deg < 135.0:
            return 0  # Solid Clay (Haut)
        if angle_deg >= 315.0 or angle_deg < 45.0:
            return 1  # CFD Physics (Droite)
        if 225.0 <= angle_deg < 315.0:
            return 2  # X-Ray (Bas)
        return 3  # Wireframe (Gauche)

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Track quadrant under cursor upon mouse press."""
        idx = self._get_quadrant_under_mouse(event.position().toPoint())
        if idx != self._hovered_index:
            self._hovered_index = idx
            self.update()
        event.accept()

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Update highlighted pie quadrant smoothly as the pointer moves."""
        idx = self._get_quadrant_under_mouse(event.position().toPoint())
        if idx != self._hovered_index:
            self._hovered_index = idx
            self.update()
        event.accept()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Confirm quadrant selection at pointer coordinates and close the overlay."""
        idx = self._get_quadrant_under_mouse(event.position().toPoint())
        if idx != -1:
            self._hovered_index = idx
        if self._hovered_index != -1:
            selected_name = self.MODES[self._hovered_index][0]
            self.modeSelected.emit(selected_name)
        self.hide()
        event.accept()

    def keyReleaseEvent(self, event: QKeyEvent) -> None:
        """Confirm hovered shading mode on Z key release or dismiss on Escape."""
        if event.isAutoRepeat():
            super().keyReleaseEvent(event)
            return
        if event.key() == Qt.Key.Key_Z:
            if self._hovered_index != -1:
                selected_name = self.MODES[self._hovered_index][0]
                self.modeSelected.emit(selected_name)
            self.hide()
            event.accept()
            return
        if event.key() == Qt.Key.Key_Escape:
            self.hide()
            event.accept()
            return
        super().keyReleaseEvent(event)

    def paintEvent(self, event: QPaintEvent) -> None:
        """Render 4 annular shading wedges, center ring, and crisp quadrant labels."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect_outer = QRectF(
            self._center.x() - self._radius_outer,
            self._center.y() - self._radius_outer,
            self._radius_outer * 2.0,
            self._radius_outer * 2.0,
        )

        # 4 secteurs annulaires alignés exactement sur 90°, 0°, 270°, 180°
        for i, (_name, center_angle) in enumerate(self.MODES):
            is_active = i == self._hovered_index
            start_angle = int((center_angle - 45.0) * 16.0)
            span_angle = 90 * 16

            bg_color = QColor(232, 125, 13, 225) if is_active else QColor(42, 42, 42, 200)
            painter.setBrush(bg_color)
            painter.setPen(QPen(QColor(80, 80, 80, 210), 1))
            painter.drawPie(rect_outer, start_angle, span_angle)

        # Évidement central avec anneau focus Studio #4772B3
        painter.setBrush(QColor(24, 24, 24, 240))
        painter.setPen(QPen(QColor(71, 114, 179), 2))
        painter.drawEllipse(
            QRectF(
                self._center.x() - self._radius_inner,
                self._center.y() - self._radius_inner,
                self._radius_inner * 2.0,
                self._radius_inner * 2.0,
            )
        )

        # Libellés des 4 quadrants
        painter.setPen(QColor(255, 255, 255))
        painter.setFont(QFont("Inter", 9, QFont.Weight.Bold))
        positions = (
            QPoint(self._center.x(), self._center.y() - 70),  # Haut : Solid Clay
            QPoint(self._center.x() + 70, self._center.y()),  # Droite : CFD Physics
            QPoint(self._center.x(), self._center.y() + 70),  # Bas : X-Ray
            QPoint(self._center.x() - 70, self._center.y()),  # Gauche : Wireframe
        )
        for (name, _), pos in zip(self.MODES, positions):
            r = QRectF(pos.x() - 42, pos.y() - 10, 84, 20)
            painter.drawText(r, Qt.AlignmentFlag.AlignCenter, name)
