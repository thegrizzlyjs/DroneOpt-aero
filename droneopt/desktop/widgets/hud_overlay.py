"""Widget HUD flottant semi-transparent affichant les métriques temps réel dans le Viewport 3D."""
from __future__ import annotations

import math
from collections.abc import Mapping
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QFrame, QGridLayout, QLabel, QWidget


def _to_finite(value: Any) -> float | None:
    """Convert raw numeric field to finite float or None."""
    if value is None or isinstance(value, bool):
        return None
    try:
        val = float(value)
    except (TypeError, ValueError):
        return None
    return val if math.isfinite(val) else None


class HudOverlayWidget(QFrame):
    """Semi-transparent Blender-style top-left HUD displaying aerodynamic & mass KPIs."""

    def __init__(self, parent: QWidget | None = None) -> None:
        """Initialize compact 2-column metric grid over translucent dark backdrop."""
        super().__init__(parent)
        self.setObjectName("HudOverlayWidget")
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setStyleSheet(
            "QFrame#HudOverlayWidget {"
            " background-color: rgba(0, 0, 0, 128);"
            " border: 1px solid rgba(255, 255, 255, 35);"
            " border-radius: 4px;"
            "}"
            "QLabel {"
            " color: #E6E6E6;"
            " font-family: 'JetBrains Mono', 'Inter', monospace;"
            " font-size: 11px;"
            " background: transparent;"
            " border: none;"
            "}"
        )

        self._telemetry: dict[str, Any] = {}

        grid = QGridLayout(self)
        grid.setContentsMargins(8, 6, 8, 6)
        grid.setHorizontalSpacing(14)
        grid.setVerticalSpacing(2)

        self.lbl_span = QLabel("Span: — m", self)
        self.lbl_area = QLabel("Area: — m²", self)
        self.lbl_mass = QLabel("Mass: — kg", self)
        self.lbl_sm = QLabel("SM: — %", self)
        self.lbl_cl = QLabel("CL: —", self)
        self.lbl_cd = QLabel("CD: —", self)
        self.lbl_ld = QLabel("L/D: —", self)
        self.lbl_probe_info = QLabel("", self)
        self.lbl_probe_info.setVisible(False)
        self.lbl_probe_info.setStyleSheet(
            "color: #E87D0D; font-family: 'JetBrains Mono', monospace; font-size: 10px;"
        )

        grid.addWidget(self.lbl_span, 0, 0)
        grid.addWidget(self.lbl_ld, 0, 1)
        grid.addWidget(self.lbl_area, 1, 0)
        grid.addWidget(self.lbl_sm, 1, 1)
        grid.addWidget(self.lbl_mass, 2, 0)
        grid.addWidget(self.lbl_cd, 2, 1)
        grid.addWidget(self.lbl_cl, 3, 0, 1, 2)
        grid.addWidget(self.lbl_probe_info, 4, 0, 1, 2)

        self.adjustSize()

    @property
    def telemetry(self) -> dict[str, Any]:
        """Return latest stored telemetry payload."""
        return dict(self._telemetry)

    def update_telemetry(self, data: Mapping[str, Any]) -> None:
        """Refresh HUD metric labels from an aircraft or CFD evaluation dictionary."""
        self._telemetry.update(dict(data))

        span = _to_finite(data.get("span", data.get("span_m")))
        area = _to_finite(data.get("area", data.get("area_m2", data.get("S"))))
        mass = _to_finite(data.get("mass", data.get("mass_kg", data.get("total_mass_kg"))))
        sm = _to_finite(data.get("sm", data.get("static_margin_pct")))
        cl = _to_finite(data.get("cl", data.get("CL_cruise", data.get("CL"))))
        cd = _to_finite(data.get("cd", data.get("CD")))
        ld = _to_finite(data.get("ld", data.get("finesse", data.get("L/D"))))
        if ld is None and cl is not None and cd is not None and abs(cd) > 1e-9:
            ld = cl / cd

        if span is not None:
            self.lbl_span.setText(f"Span: {span:.2f} m")
        if area is not None:
            self.lbl_area.setText(f"Area: {area:.2f} m²")
        if mass is not None:
            self.lbl_mass.setText(f"Mass: {mass:.2f} kg")

        if sm is not None:
            self.lbl_sm.setText(f"SM: {sm:.2f} %")
            if 3.0 <= sm <= 8.0:
                sm_color = "#6BBF4E"
            elif 0.0 <= sm <= 12.0:
                sm_color = "#E87D0D"
            else:
                sm_color = "#E05252"
            self.lbl_sm.setStyleSheet(
                f"color: {sm_color}; font-weight: 700; "
                "font-family: 'JetBrains Mono', 'Inter', monospace; font-size: 11px;"
            )

        if cl is not None:
            self.lbl_cl.setText(f"CL: {cl:.3f}")
        if cd is not None:
            self.lbl_cd.setText(f"CD: {cd:.4f}")
        if ld is not None:
            self.lbl_ld.setText(f"L/D: {ld:.2f}")

        self.adjustSize()

    def set_probe_text(self, message: str) -> None:
        """Display or clear live point probe / 3D metric ruler info line."""
        clean = str(message).strip()
        self.lbl_probe_info.setText(clean)
        self.lbl_probe_info.setVisible(bool(clean))
        self.adjustSize()

    def to_text(self) -> str:
        """Return concatenated HUD metrics string for diagnostics and verification."""
        parts = [
            self.lbl_span.text(),
            self.lbl_area.text(),
            self.lbl_mass.text(),
            self.lbl_sm.text(),
            self.lbl_cl.text(),
            self.lbl_cd.text(),
            self.lbl_ld.text(),
        ]
        if self.lbl_probe_info.isVisible() and self.lbl_probe_info.text():
            parts.append(self.lbl_probe_info.text())
        return " | ".join(parts)
