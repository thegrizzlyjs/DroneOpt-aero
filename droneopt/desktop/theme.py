"""Design system QSS (Qt Style Sheets) et palettes Sombre/Clair pour DroneOpt Desktop."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtWidgets import QApplication, QWidget


@dataclass(frozen=True)
class ThemePalette:
    """Immutable color palette definition for Qt6 industrial desktop theming."""

    name: str
    bg_window: str
    bg_surface: str
    bg_elevated: str
    accent: str
    accent_hover: str
    accent_subtle: str
    text_primary: str
    text_secondary: str
    border: str
    status_ok: str
    status_warn: str
    status_error: str
    badge_ok_bg: str
    badge_warn_bg: str
    badge_error_bg: str
    badge_info_bg: str


DARK_PALETTE = ThemePalette(
    name="dark",
    bg_window="#12151C",
    bg_surface="#1B202B",
    bg_elevated="#283040",
    accent="#38BDF8",
    accent_hover="#7DD3FC",
    accent_subtle="#16324A",
    text_primary="#F8FAFC",
    text_secondary="#94A3B8",
    border="#334155",
    status_ok="#22C55E",
    status_warn="#F59E0B",
    status_error="#EF4444",
    badge_ok_bg="#122B22",
    badge_warn_bg="#2E2212",
    badge_error_bg="#31161C",
    badge_info_bg="#16283B",
)

LIGHT_PALETTE = ThemePalette(
    name="light",
    bg_window="#F8FAFC",
    bg_surface="#FFFFFF",
    bg_elevated="#F1F5F9",
    accent="#0284C7",
    accent_hover="#0369A1",
    accent_subtle="#E0F2FE",
    text_primary="#0F172A",
    text_secondary="#475569",
    border="#CBD5E1",
    status_ok="#16A34A",
    status_warn="#D97706",
    status_error="#DC2626",
    badge_ok_bg="#DCFCE7",
    badge_warn_bg="#FEF3C7",
    badge_error_bg="#FEE2E2",
    badge_info_bg="#E0F2FE",
)


def get_palette(dark_mode: bool = True) -> ThemePalette:
    """Return the active ThemePalette for dark or high-visibility light mode."""
    return DARK_PALETTE if dark_mode else LIGHT_PALETTE


def badge_stylesheet(status: str, dark_mode: bool = True) -> str:
    """Build dedicated QSS rules for a real-time KPI badge frame and its labels."""
    p = get_palette(dark_mode)
    normalized = str(status).strip().lower()
    if normalized == "ok":
        fg, bg, bd = p.status_ok, p.badge_ok_bg, p.status_ok
    elif normalized == "warn":
        fg, bg, bd = p.status_warn, p.badge_warn_bg, p.status_warn
    elif normalized == "error":
        fg, bg, bd = p.status_error, p.badge_error_bg, p.status_error
    elif normalized == "info":
        fg, bg, bd = p.accent, p.badge_info_bg, p.accent
    else:
        fg, bg, bd = p.text_secondary, p.bg_elevated, p.border

    return (
        f"QFrame#KpiBadge {{"
        f" background-color: {bg};"
        f" border: 1px solid {bd};"
        f" border-radius: 6px;"
        f" padding: 3px 8px;"
        f"}}"
        f" QLabel#KpiTitle {{"
        f" color: {p.text_secondary};"
        f" font-size: 10px;"
        f" font-weight: 600;"
        f" background: transparent;"
        f" border: none;"
        f"}}"
        f" QLabel#KpiValue {{"
        f" color: {fg};"
        f" font-size: 12px;"
        f" font-weight: 700;"
        f" background: transparent;"
        f" border: none;"
        f"}}"
    )


def build_stylesheet(dark_mode: bool = True) -> str:
    """Generate the complete Qt Style Sheet for industrial CAD/CFD dark or light themes."""
    p = get_palette(dark_mode)
    marker = "dark" if dark_mode else "light"
    return f"""/* droneopt-theme: {marker} */
QMainWindow, QWidget {{
    background-color: {p.bg_window};
    color: {p.text_primary};
    font-family: "Inter", "Segoe UI", "Helvetica Neue", Arial, sans-serif;
    font-size: 12px;
}}

QFrame#HeaderBar {{
    background-color: {p.bg_surface};
    border-bottom: 1px solid {p.border};
}}

QLabel#AppTitle {{
    color: {p.text_primary};
    font-size: 16px;
    font-weight: 700;
    background: transparent;
}}

QLabel#AppSubtitle {{
    color: {p.text_secondary};
    font-size: 11px;
    background: transparent;
}}

QLabel#VersionBadge {{
    background-color: {p.accent_subtle};
    color: {p.accent};
    border: 1px solid {p.accent};
    border-radius: 10px;
    padding: 2px 8px;
    font-size: 11px;
    font-weight: 700;
}}

QFrame[card="true"] {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border};
    border-radius: 8px;
}}

QLabel[sectionTitle="true"] {{
    color: {p.accent};
    font-size: 13px;
    font-weight: 700;
    background: transparent;
}}

QLabel[muted="true"] {{
    color: {p.text_secondary};
    background: transparent;
}}

QTabWidget::pane {{
    background-color: {p.bg_surface};
    border: 1px solid {p.border};
    border-radius: 6px;
    top: -1px;
}}

QTabBar::tab {{
    background-color: {p.bg_surface};
    color: {p.text_secondary};
    border: 1px solid {p.border};
    border-bottom: none;
    border-top-left-radius: 6px;
    border-top-right-radius: 6px;
    padding: 8px 14px;
    margin-right: 4px;
    font-weight: 600;
}}

QTabBar::tab:hover {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
}}

QTabBar::tab:selected {{
    background-color: {p.bg_elevated};
    color: {p.accent};
    border-top: 2px solid #38BDF8;
    border-left: 1px solid {p.border};
    border-right: 1px solid {p.border};
}}

QDockWidget {{
    color: {p.text_primary};
    background-color: {p.bg_surface};
    border: 1px solid {p.border};
    titlebar-close-icon: none;
    titlebar-normal-icon: none;
}}

QDockWidget::title {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border-bottom: 1px solid {p.border};
    padding: 6px 10px;
    font-weight: 600;
    text-align: left;
}}

QFrame#DockContent, QWidget#DockBody {{
    background-color: {p.bg_surface};
}}

QPushButton {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 6px 12px;
    font-weight: 600;
}}

QPushButton:hover {{
    border-color: #38BDF8;
    color: {p.accent};
}}

QPushButton:pressed {{
    background-color: {p.accent_subtle};
}}

QPushButton[accent="true"] {{
    background-color: {p.accent};
    color: #0F172A;
    border: 1px solid {p.accent};
}}

QPushButton[accent="true"]:hover {{
    background-color: {p.accent_hover};
}}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 6px;
    padding: 5px 8px;
    selection-background-color: #38BDF8;
    selection-color: #0F172A;
}}

QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border-color: #38BDF8;
}}

QComboBox QAbstractItemView {{
    background-color: {p.bg_surface};
    color: {p.text_primary};
    border: 1px solid {p.border};
    selection-background-color: {p.accent_subtle};
    selection-color: {p.accent};
}}

QPlainTextEdit, QTextEdit {{
    background-color: {p.bg_window};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 6px;
    font-family: "JetBrains Mono", "SF Mono", "Consolas", monospace;
    font-size: 11px;
}}

QProgressBar {{
    background-color: {p.bg_elevated};
    color: {p.text_primary};
    border: 1px solid {p.border};
    border-radius: 5px;
    text-align: center;
    min-height: 16px;
}}

QProgressBar::chunk {{
    background-color: #38BDF8;
    border-radius: 4px;
}}

QTableWidget {{
    background-color: {p.bg_surface};
    alternate-background-color: {p.bg_elevated};
    color: {p.text_primary};
    gridline-color: {p.border};
    border: 1px solid {p.border};
    border-radius: 6px;
}}

QHeaderView::section {{
    background-color: {p.bg_elevated};
    color: {p.text_secondary};
    border: none;
    border-right: 1px solid {p.border};
    border-bottom: 1px solid {p.border};
    padding: 5px 8px;
    font-weight: 600;
}}

QFrame[kpiStatus="ok"] {{
    background-color: {p.badge_ok_bg};
    border: 1px solid {p.status_ok};
    border-radius: 6px;
}}

QFrame[kpiStatus="warn"] {{
    background-color: {p.badge_warn_bg};
    border: 1px solid {p.status_warn};
    border-radius: 6px;
}}

QFrame[kpiStatus="error"] {{
    background-color: {p.badge_error_bg};
    border: 1px solid {p.status_error};
    border-radius: 6px;
}}

QFrame[kpiStatus="info"] {{
    background-color: {p.badge_info_bg};
    border: 1px solid {p.accent};
    border-radius: 6px;
}}

QFrame[kpiStatus="idle"] {{
    background-color: {p.bg_elevated};
    border: 1px solid {p.border};
    border-radius: 6px;
}}
"""


def _sync_pyqtgraph_theme(palette: ThemePalette) -> None:
    """Configure PyQtGraph background and foreground colors if installed."""
    try:
        import pyqtgraph as pg  # type: ignore[import-untyped]
    except ImportError:
        return
    pg.setConfigOption("background", palette.bg_surface)
    pg.setConfigOption("foreground", palette.text_primary)
    pg.setConfigOption("antialias", True)


def apply_theme(target: QApplication | QWidget | Any, dark_mode: bool = True) -> str:
    """Apply the dark or light QSS theme to a QApplication or root QWidget."""
    palette = get_palette(dark_mode)
    qss = build_stylesheet(dark_mode=dark_mode)
    if target is not None:
        if hasattr(target, "setProperty"):
            target.setProperty("dark_mode", bool(dark_mode))
            target.setProperty("theme_name", palette.name)
        if hasattr(target, "setStyleSheet"):
            target.setStyleSheet(qss)
    _sync_pyqtgraph_theme(palette)
    return qss
