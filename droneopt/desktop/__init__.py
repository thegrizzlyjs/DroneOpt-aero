"""Package de l'interface desktop native PySide6 / PyVistaQt / PyQtGraph de droneopt."""

from __future__ import annotations

from .main_window import DRONE_PRESETS, DroneOptMainWindow, KpiBadgeWidget
from .platform_graphics import (
    PlatformGraphicsProfile,
    configure_qt_platform_graphics,
    detect_platform_graphics_profile,
)
from .theme import DARK_PALETTE, LIGHT_PALETTE, ThemePalette, apply_theme, build_stylesheet
from .viewport_3d import AerodynamicControlPanel, AerodynamicViewport3D, Viewport3DWidget
from .workers import WorkerRunnable, WorkerSignals
from .workspace_state import (
    WorkspaceState,
    default_workspace_state_path,
    load_workspace_state,
    save_workspace_state,
)
from .workspaces import StudioWorkspaceManager

__all__ = [
    "DARK_PALETTE",
    "DRONE_PRESETS",
    "LIGHT_PALETTE",
    "AerodynamicControlPanel",
    "AerodynamicViewport3D",
    "DroneOptMainWindow",
    "KpiBadgeWidget",
    "PlatformGraphicsProfile",
    "StudioWorkspaceManager",
    "ThemePalette",
    "Viewport3DWidget",
    "WorkerRunnable",
    "WorkerSignals",
    "WorkspaceState",
    "apply_theme",
    "build_stylesheet",
    "configure_qt_platform_graphics",
    "default_workspace_state_path",
    "detect_platform_graphics_profile",
    "load_workspace_state",
    "save_workspace_state",
]
