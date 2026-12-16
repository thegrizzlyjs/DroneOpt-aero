"""Package de l'interface desktop native PySide6 / PyVistaQt / PyQtGraph de droneopt."""

from __future__ import annotations

from importlib import import_module
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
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

_MODULES = {
    "DRONE_PRESETS": ".main_window",
    "DroneOptMainWindow": ".main_window",
    "KpiBadgeWidget": ".main_window",
    "PlatformGraphicsProfile": ".platform_graphics",
    "configure_qt_platform_graphics": ".platform_graphics",
    "detect_platform_graphics_profile": ".platform_graphics",
    "DARK_PALETTE": ".theme",
    "LIGHT_PALETTE": ".theme",
    "ThemePalette": ".theme",
    "apply_theme": ".theme",
    "build_stylesheet": ".theme",
    "AerodynamicControlPanel": ".viewport_3d",
    "AerodynamicViewport3D": ".viewport_3d",
    "Viewport3DWidget": ".viewport_3d",
    "WorkerRunnable": ".workers",
    "WorkerSignals": ".workers",
    "WorkspaceState": ".workspace_state",
    "default_workspace_state_path": ".workspace_state",
    "load_workspace_state": ".workspace_state",
    "save_workspace_state": ".workspace_state",
    "StudioWorkspaceManager": ".workspaces",
}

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


def __getattr__(name: str) -> Any:
    """Load only the requested public desktop component."""
    if name not in _MODULES:
        raise AttributeError(name)
    component = getattr(import_module(_MODULES[name], __name__), name)
    globals()[name] = component
    return component
