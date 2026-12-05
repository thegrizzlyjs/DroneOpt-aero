"""Widget numérique interactif compact style Blender 4.x pour droneopt."""
from __future__ import annotations

import math

from PySide6.QtCore import QEvent, QObject, QRectF, Qt, Signal
from PySide6.QtGui import QColor, QKeyEvent, QMouseEvent, QPainter, QPaintEvent
from PySide6.QtWidgets import QApplication, QLineEdit, QWidget


def _infer_decimals(step: float) -> int:
    """Infer display precision from numerical step size."""
    s = abs(float(step))
    if s <= 0.0 or not math.isfinite(s):
        return 2
    if s >= 1.0 and abs(s - round(s)) < 1e-9:
        return 0
    return max(1, min(4, -math.floor(math.log10(s) + 1e-9)))


class _LineEditEventFilter(QObject):
    """Handle Escape cancellation and focus-out confirmation on the inline editor."""

    def __init__(self, slider: BlenderDragSlider) -> None:
        super().__init__(slider)
        self._slider = slider

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Intercept Escape, FocusIn, and FocusOut on the inline QLineEdit."""
        etype = event.type()
        if etype == QEvent.Type.KeyPress and isinstance(event, QKeyEvent):
            if event.key() == Qt.Key.Key_Escape:
                self._slider._cancel_text_editing()
                return True
        elif etype == QEvent.Type.FocusIn:
            self._slider._edit_had_focus = True
        elif etype == QEvent.Type.FocusOut:
            if (
                self._slider._edit_had_focus
                and not self._slider._editing_cancelled
                and self._slider._line_edit.isVisible()
            ):
                self._slider._finish_text_editing()
        return super().eventFilter(watched, event)


class BlenderDragSlider(QWidget):
    """Curseur de valeur numérique horizontal hybride (glisser / saisie directe)."""

    valueChanged = Signal(float)

    def __init__(
        self,
        label: str,
        value: float,
        min_val: float,
        max_val: float,
        step: float = 0.01,
        unit: str = "",
        parent: QWidget | None = None,
        *,
        decimals: int | None = None,
    ) -> None:
        """Initialize a compact 22 px Blender drag-slider with inline keyboard editing."""
        super().__init__(parent)
        self.setObjectName("BlenderDragSlider")
        self.label = str(label)
        self.min_val = float(min_val)
        self.max_val = float(max_val)
        if self.max_val < self.min_val:
            self.min_val, self.max_val = self.max_val, self.min_val
        self.step = max(1e-9, abs(float(step)))
        self.unit = str(unit)
        self._decimals = _infer_decimals(self.step) if decimals is None else max(0, int(decimals))

        self._value = max(self.min_val, min(self.max_val, float(value)))

        self.setFixedHeight(22)
        self.setMinimumWidth(96)
        self.setMouseTracking(True)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)

        self._dragging: bool = False
        self._drag_start_x: int = 0
        self._value_at_press: float = self._value
        self._press_modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier
        self._hovered: bool = False
        self._value_before_edit: float = self._value
        self._edit_had_focus: bool = False
        self._editing_cancelled: bool = False

        self._line_edit = QLineEdit(self)
        self._line_edit.setObjectName("BlenderDragSliderLineEdit")
        self._line_edit.setAlignment(Qt.AlignmentFlag.AlignCenter)
        self._line_edit.hide()
        self._line_edit.setStyleSheet(
            "background-color: #1A1A1A; color: #FFFFFF; border: 1px solid #4772B3; "
            "border-radius: 4px; font-size: 11px; padding: 0px 4px;"
        )
        self._line_edit.returnPressed.connect(self._finish_text_editing)
        self._edit_filter = _LineEditEventFilter(self)
        self._line_edit.installEventFilter(self._edit_filter)

    @property
    def line_edit(self) -> QLineEdit:
        """Expose the embedded inline QLineEdit for direct keyboard entry."""
        return self._line_edit

    @property
    def decimals(self) -> int:
        """Return display decimal count."""
        return self._decimals

    @property
    def value(self) -> float:
        """Return the current clamped numeric value."""
        return self._value

    @value.setter
    def value(self, val: float) -> None:
        self.set_value(val, emit=True)

    def set_value(self, val: float, *, emit: bool = True) -> None:
        """Clamp val to [min_val, max_val] and optionally emit valueChanged."""
        raw = float(val)
        if not math.isfinite(raw):
            return
        clamped = max(self.min_val, min(self.max_val, raw))
        if abs(clamped - self._value) > 1e-9:
            self._value = clamped
            if emit:
                self.valueChanged.emit(self._value)
            self.update()

    def set_value_silent(self, val: float) -> None:
        """Update the displayed value without emitting valueChanged."""
        self.set_value(val, emit=False)

    def set_range(self, min_val: float, max_val: float) -> None:
        """Update [min_val, max_val] bounds and re-clamp the current value silently."""
        lo, hi = float(min_val), float(max_val)
        if hi < lo:
            lo, hi = hi, lo
        self.min_val = lo
        self.max_val = hi
        self._value = max(self.min_val, min(self.max_val, self._value))
        self.update()

    def formatted_text(self) -> str:
        """Build the formatted label + value + unit display string."""
        val_txt = f"{self._value:.{self._decimals}f}"
        if self.label:
            core = f"{self.label}: {val_txt}"
        else:
            core = val_txt
        return f"{core} {self.unit}".strip() if self.unit else core

    def mousePressEvent(self, event: QMouseEvent) -> None:
        """Capture initial pointer X position and modifiers for scrubbing or click-edit."""
        if event.button() == Qt.MouseButton.LeftButton:
            self._dragging = False
            self._drag_start_x = int(round(event.position().x()))
            self._value_at_press = self._value
            self._press_modifiers = event.modifiers()
            event.accept()
            return
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        """Scrub value continuously on left-drag with Shift (1:10) and Ctrl (step snap)."""
        if event.buttons() & Qt.MouseButton.LeftButton:
            pos_x = int(round(event.position().x()))
            delta_x = pos_x - self._drag_start_x
            if abs(delta_x) > 3 or self._dragging:
                self._dragging = True
                total_range = self.max_val - self.min_val
                sensitivity = total_range / max(self.width(), 1)

                modifiers = event.modifiers()
                if modifiers == Qt.KeyboardModifier.NoModifier:
                    modifiers = QApplication.keyboardModifiers() | self._press_modifiers

                if modifiers & Qt.KeyboardModifier.ShiftModifier:
                    sensitivity *= 0.1

                new_val = self._value_at_press + delta_x * sensitivity
                if modifiers & (
                    Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier
                ):
                    new_val = round(new_val / self.step) * self.step

                self.value = new_val
                event.accept()
                return
        super().mouseMoveEvent(event)

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        """Open inline text editor on static click, or step on hovered edge micro-arrows."""
        if event.button() == Qt.MouseButton.LeftButton:
            pos_x = int(round(event.position().x()))
            if not self._dragging:
                if self._hovered and self.width() >= 90 and pos_x < 12:
                    self.value = self._value - self.step
                elif self._hovered and self.width() >= 90 and pos_x > self.width() - 12:
                    self.value = self._value + self.step
                else:
                    self._enter_text_editing()
            self._dragging = False
            self._press_modifiers = Qt.KeyboardModifier.NoModifier
            event.accept()
            return
        super().mouseReleaseEvent(event)

    def enterEvent(self, event: QEvent) -> None:
        """Enable hover styling and edge micro-arrows."""
        self._hovered = True
        self.update()
        super().enterEvent(event)

    def leaveEvent(self, event: QEvent) -> None:
        """Disable hover styling and edge micro-arrows."""
        self._hovered = False
        self.update()
        super().leaveEvent(event)

    def resizeEvent(self, event) -> None:  # type: ignore[override]
        """Keep inline editor aligned to widget bounds when resizing."""
        if self._line_edit.isVisible():
            self._line_edit.setGeometry(self.rect())
        super().resizeEvent(event)

    def _enter_text_editing(self) -> None:
        """Switch the slider into centered, pre-selected direct keyboard entry mode."""
        self._value_before_edit = self._value
        self._edit_had_focus = False
        self._editing_cancelled = False
        self._line_edit.setGeometry(self.rect())
        edit_decimals = max(self._decimals, 3) if self._decimals > 0 else 0
        self._line_edit.setText(f"{self._value:.{edit_decimals}f}")
        self._line_edit.show()
        self._line_edit.setFocus(Qt.FocusReason.MouseFocusReason)
        self._line_edit.selectAll()

    def _cancel_text_editing(self) -> None:
        """Abort inline editing via Escape and restore the prior value."""
        self._editing_cancelled = True
        self.set_value_silent(self._value_before_edit)
        self._line_edit.hide()
        self.update()

    def _finish_text_editing(self) -> None:
        """Parse and clamp user text on Enter or focus loss, then hide the QLineEdit."""
        if not self._line_edit.isVisible():
            return
        raw_txt = self._line_edit.text().strip().replace(",", ".")
        if self.unit and raw_txt.endswith(self.unit):
            raw_txt = raw_txt[: -len(self.unit)].strip()
        try:
            parsed = float(raw_txt)
        except ValueError:
            parsed = self._value_before_edit
        self._line_edit.hide()
        self.value = parsed
        self.update()

    def paintEvent(self, event: QPaintEvent) -> None:
        """Render the rounded Blender rail, 35% progress fill, micro-arrows, and text."""
        del event
        painter = QPainter(self)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)

        rect = self.rect()
        w = float(rect.width())
        h = float(rect.height())
        rail_rect = QRectF(0.5, 0.5, max(1.0, w - 1.0), max(1.0, h - 1.0))

        # Fond du rail (#3D3D3D au survol, #2B2B2B au repos)
        bg_col = QColor("#3D3D3D") if self._hovered else QColor("#2B2B2B")
        painter.setPen(Qt.PenStyle.NoPen)
        painter.setBrush(bg_col)
        painter.drawRoundedRect(rail_rect, 4.0, 4.0)

        # Jauge de progression (#4772B3 à 35 % d'opacité => alpha 90)
        span = self.max_val - self.min_val
        progress = (self._value - self.min_val) / max(span, 1e-9)
        progress = max(0.0, min(1.0, progress))
        if progress > 0.0:
            painter.save()
            painter.setClipRect(QRectF(0.0, 0.0, w * progress, h))
            painter.setBrush(QColor(71, 114, 179, 90))
            painter.drawRoundedRect(rail_rect, 4.0, 4.0)
            painter.restore()

        # Bordure fine 4 px
        border_col = QColor("#4772B3") if self.hasFocus() else (
            QColor("#454545") if self._hovered else QColor("#222222")
        )
        painter.setBrush(Qt.BrushStyle.NoBrush)
        painter.setPen(border_col)
        painter.drawRoundedRect(rail_rect, 4.0, 4.0)

        # Micro-flèches discrètes aux extrémités au survol uniquement
        text_rect = rect
        if self._hovered and not self._line_edit.isVisible() and rect.width() >= 60:
            painter.setPen(QColor("#BDBDBD"))
            painter.drawText(QRectF(2, 0, 10, h), Qt.AlignmentFlag.AlignCenter, "◂")
            painter.drawText(QRectF(w - 12, 0, 10, h), Qt.AlignmentFlag.AlignCenter, "▸")
            text_rect = rect.adjusted(12, 0, -12, 0)

        # Libellé et valeur centrée
        painter.setPen(QColor("#EEEEEE") if self._hovered else QColor("#CCCCCC"))
        painter.drawText(text_rect, Qt.AlignmentFlag.AlignCenter, self.formatted_text())
