"""Système de design QSS Blender 4.x et jetons chromatiques pour DroneOpt Studio."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from PySide6.QtGui import QIcon
from PySide6.QtWidgets import QApplication, QWidget

from droneopt.desktop.platform_graphics import platform_font_family, platform_font_size_px


@dataclass(frozen=True)
class BlenderThemeTokens:
    """Immutable color, typography, and geometry tokens matching Blender 4.x studio UI."""

    name: str
    viewport_bg_bottom: str
    viewport_bg_top: str
    grid_line: str
    axis_x: str
    axis_y: str
    axis_z: str
    bg_editor: str
    bg_header: str
    bg_input: str
    splitter_bg: str
    bg_hover: str
    accent_focus: str
    accent_active: str
    text_primary: str
    text_secondary: str
    border: str
    border_hover: str
    status_ok: str
    status_warn: str
    status_error: str
    font_family: str
    font_size_pt: int
    font_size_px: int
    radius_px: int


BLENDER_DARK_TOKENS = BlenderThemeTokens(
    name="blender_dark",
    viewport_bg_bottom="#1D1D1D",
    viewport_bg_top="#2B2B2B",
    grid_line="#3A3A3A",
    axis_x="#E05252",
    axis_y="#6BBF4E",
    axis_z="#4C8EDA",
    bg_editor="#303030",
    bg_header="#242424",
    bg_input="#2B2B2B",
    splitter_bg="#181818",
    bg_hover="#3D3D3D",
    accent_focus="#4772B3",
    accent_active="#E87D0D",
    text_primary="#E6E6E6",
    text_secondary="#9E9E9E",
    border="#222222",
    border_hover="#454545",
    status_ok="#6BBF4E",
    status_warn="#E87D0D",
    status_error="#E05252",
    font_family='"Inter", "Roboto", "Segoe UI", sans-serif',
    font_size_pt=10,
    font_size_px=13,
    radius_px=4,
)

BLENDER_LIGHT_TOKENS = BlenderThemeTokens(
    name="blender_light",
    viewport_bg_bottom="#D6DBE2",
    viewport_bg_top="#EDF0F5",
    grid_line="#B8C0CC",
    axis_x="#D14343",
    axis_y="#4D9A36",
    axis_z="#3474C4",
    bg_editor="#EAECEF",
    bg_header="#DCDFE4",
    bg_input="#FFFFFF",
    splitter_bg="#C3C8D1",
    bg_hover="#E0E4EA",
    accent_focus="#4772B3",
    accent_active="#E87D0D",
    text_primary="#1E2024",
    text_secondary="#5A606B",
    border="#B8BEC8",
    border_hover="#8D95A3",
    status_ok="#388E3C",
    status_warn="#D97706",
    status_error="#D32F2F",
    font_family='"Inter", "Roboto", "Segoe UI", sans-serif',
    font_size_pt=10,
    font_size_px=13,
    radius_px=4,
)


def get_blender_tokens(
    dark_mode: bool = True,
    *,
    platform_name: str | None = None,
) -> BlenderThemeTokens:
    """Return active Blender 4.x studio theme tokens with OS-calibrated typography."""
    base = BLENDER_DARK_TOKENS if dark_mode else BLENDER_LIGHT_TOKENS
    if platform_name is None:
        return base
    return BlenderThemeTokens(
        name=base.name,
        viewport_bg_bottom=base.viewport_bg_bottom,
        viewport_bg_top=base.viewport_bg_top,
        grid_line=base.grid_line,
        axis_x=base.axis_x,
        axis_y=base.axis_y,
        axis_z=base.axis_z,
        bg_editor=base.bg_editor,
        bg_header=base.bg_header,
        bg_input=base.bg_input,
        splitter_bg=base.splitter_bg,
        bg_hover=base.bg_hover,
        accent_focus=base.accent_focus,
        accent_active=base.accent_active,
        text_primary=base.text_primary,
        text_secondary=base.text_secondary,
        border=base.border,
        border_hover=base.border_hover,
        status_ok=base.status_ok,
        status_warn=base.status_warn,
        status_error=base.status_error,
        font_family=platform_font_family(platform_name),
        font_size_pt=base.font_size_pt,
        font_size_px=platform_font_size_px(platform_name),
        radius_px=base.radius_px,
    )


def blender_icon(icon_name: str, color: str = "#CCCCCC") -> QIcon:
    """Resolve a FontAwesome icon via qtawesome with safe fallback for headless runs."""
    try:
        import qtawesome as qta  # type: ignore[import-untyped]

        icon = qta.icon(icon_name, color=color)
        return icon if isinstance(icon, QIcon) else QIcon()
    except Exception:  # noqa: BLE001 - safe fallback if icon fonts are unavailable
        return QIcon()


def build_blender_stylesheet(
    dark_mode: bool = True,
    *,
    platform_name: str | None = None,
) -> str:
    """Build the global Blender 4.x QSS stylesheet with 2 px splitters and 4 px corners."""
    t = get_blender_tokens(dark_mode, platform_name=platform_name)
    font_family = platform_font_family(platform_name)
    font_size_px = platform_font_size_px(platform_name) if platform_name is not None else t.font_size_px
    marker = "dark" if dark_mode else "light"
    r = t.radius_px
    return f"""/* droneopt-blender-theme: {marker} */
QMainWindow, QWidget {{
    background-color: {t.bg_editor};
    color: {t.text_primary};
    font-family: {font_family};
    font-size: {font_size_px}px;
}}

QFrame[blenderEditor="true"] {{
    background-color: {t.bg_editor};
    border: 1px solid {t.border};
    border-radius: {r}px;
}}

QFrame[blenderHeader="true"],
QFrame#BlenderTopBar,
QFrame#BlenderStatusBar,
QFrame#BlenderHeaderBar {{
    background-color: {t.bg_header};
    border-bottom: 1px solid {t.border};
}}

QFrame#BlenderTPanel,
QFrame#BlenderNPanel {{
    background-color: rgba(36, 36, 36, 225);
    border: 1px solid {t.border};
    border-radius: {r}px;
}}

QSplitter::handle {{
    background-color: {t.splitter_bg};
    width: 2px;
    height: 2px;
    margin: 0px;
    border: none;
    image: none;
}}

QSplitter::handle:hover {{
    background-color: {t.accent_focus};
}}

QLabel {{
    background: transparent;
    color: {t.text_primary};
}}

QLabel[muted="true"] {{
    color: {t.text_secondary};
    background: transparent;
}}

QLabel[sectionTitle="true"] {{
    color: {t.text_primary};
    font-weight: 700;
    font-size: 12px;
    background: transparent;
}}

QPushButton {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {r}px;
    padding: 4px 10px;
    font-weight: 600;
}}

QPushButton:hover {{
    background-color: {t.bg_hover};
    border-color: {t.border_hover};
}}

QPushButton:checked {{
    background-color: {t.accent_focus};
    color: #FFFFFF;
    border-color: {t.accent_focus};
}}

QPushButton[accentActive="true"] {{
    background-color: {t.accent_active};
    color: #1A1A1A;
    border-color: {t.accent_active};
}}

QToolButton {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {r}px;
    padding: 4px;
}}

QToolButton:hover {{
    background-color: {t.bg_hover};
}}

QToolButton:checked {{
    background-color: {t.accent_focus};
    color: #FFFFFF;
    border-color: {t.accent_focus};
}}

QComboBox, QLineEdit, QSpinBox, QDoubleSpinBox {{
    background-color: {t.bg_input};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {r}px;
    padding: 3px 6px;
    min-height: 20px;
    selection-background-color: {t.accent_focus};
    selection-color: #FFFFFF;
}}

QComboBox:hover, QLineEdit:hover, QSpinBox:hover, QDoubleSpinBox:hover {{
    background-color: {t.bg_hover};
    border-color: {t.border_hover};
}}

QComboBox:focus, QLineEdit:focus, QSpinBox:focus, QDoubleSpinBox:focus {{
    border: 1px solid {t.accent_focus};
}}

QComboBox QAbstractItemView {{
    background-color: {t.bg_header};
    color: {t.text_primary};
    border: 1px solid {t.border};
    selection-background-color: {t.accent_focus};
    selection-color: #FFFFFF;
}}

QTreeWidget {{
    background-color: {t.bg_editor};
    alternate-background-color: {t.bg_input};
    color: {t.text_primary};
    border: none;
    outline: 0;
    font-size: 12px;
}}

QTreeWidget::item {{
    height: 22px;
    padding: 1px 4px;
    border-radius: 3px;
}}

QTreeWidget::item:hover {{
    background-color: {t.bg_hover};
}}

QTreeWidget::item:selected {{
    background-color: rgba(232, 125, 13, 45);
    border: 1px solid {t.accent_active};
    color: #FFFFFF;
}}

QPlainTextEdit, QTextEdit {{
    background-color: {t.viewport_bg_bottom};
    color: {t.text_primary};
    border: 1px solid {t.border};
    border-radius: {r}px;
    font-family: "JetBrains Mono", "SF Mono", "Consolas", monospace;
    font-size: 11px;
}}

QScrollArea {{
    background-color: transparent;
    border: none;
}}

QScrollBar:vertical {{
    background: {t.bg_header};
    width: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical {{
    background: {t.bg_hover};
    min-height: 24px;
    border-radius: 4px;
}}

QScrollBar::handle:vertical:hover {{
    background: {t.accent_focus};
}}

QScrollBar::add-line:vertical, QScrollBar::sub-line:vertical,
QScrollBar::add-page:vertical, QScrollBar::sub-page:vertical {{
    height: 0px;
    background: none;
}}

QScrollBar:horizontal {{
    background: {t.bg_header};
    height: 8px;
    margin: 0px;
    border-radius: 4px;
}}

QScrollBar::handle:horizontal {{
    background: {t.bg_hover};
    min-width: 24px;
    border-radius: 4px;
}}

QCheckBox {{
    spacing: 6px;
    background: transparent;
    color: {t.text_primary};
}}

QCheckBox::indicator {{
    width: 14px;
    height: 14px;
    border-radius: 3px;
    border: 1px solid {t.border_hover};
    background-color: {t.bg_input};
}}

QCheckBox::indicator:checked {{
    background-color: {t.accent_focus};
    border-color: {t.accent_focus};
}}
"""


def _sync_pyqtgraph_blender_theme(tokens: BlenderThemeTokens) -> None:
    """Apply Blender tokens to PyQtGraph global options when PyQtGraph is installed."""
    try:
        import pyqtgraph as pg  # type: ignore[import-untyped]
    except ImportError:
        return
    pg.setConfigOption("background", tokens.bg_header)
    pg.setConfigOption("foreground", tokens.text_primary)
    pg.setConfigOption("antialias", True)


def apply_blender_theme(
    target: QApplication | QWidget | Any,
    dark_mode: bool = True,
    *,
    platform_name: str | None = None,
) -> str:
    """Apply the Blender 4.x QSS stylesheet to a QApplication or root widget."""
    tokens = get_blender_tokens(dark_mode=dark_mode, platform_name=platform_name)
    qss = build_blender_stylesheet(dark_mode=dark_mode, platform_name=platform_name)
    if target is not None:
        if hasattr(target, "setProperty"):
            target.setProperty("dark_mode", bool(dark_mode))
            target.setProperty("theme_name", tokens.name)
        if hasattr(target, "setStyleSheet"):
            target.setStyleSheet(qss)
    _sync_pyqtgraph_blender_theme(tokens)
    return qss
