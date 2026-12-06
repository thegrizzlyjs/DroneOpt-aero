"""Profilage et configuration graphique multi-OS (macOS Metal, Linux X11/Wayland, Windows WGL)."""
from __future__ import annotations

import os
import sys
from collections.abc import Callable, Mapping, MutableMapping
from dataclasses import dataclass, field
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.geometry_3d import RenderBackendConfig
from droneopt.service import select_render_backend


def platform_font_family(platform_name: str | None = None) -> str:
    """Return calibrated UI font stack per operating system."""
    plat = (platform_name or sys.platform).lower()
    if plat.startswith("win"):
        return '"Segoe UI", "Inter", "Roboto", sans-serif'
    if plat == "darwin":
        return '"Inter", "SF Pro Text", "Helvetica Neue", sans-serif'
    return '"Inter", "Roboto", "Noto Sans", "Segoe UI", sans-serif'


def platform_font_size_px(platform_name: str | None = None) -> int:
    """Return calibrated UI base font pixel size per operating system."""
    plat = (platform_name or sys.platform).lower()
    return 12 if plat.startswith("win") else 13


@dataclass(frozen=True)
class PlatformGraphicsProfile:
    """Resolved native windowing, HiDPI, font calibration, and VTK pipeline profile."""

    platform: str
    display_server: str
    vtk_pipeline: str
    qt_platform: str
    hidpi_enabled: bool
    font_family: str
    font_size_px: int
    env_overrides: dict[str, str] = field(default_factory=dict)
    render_backend: RenderBackendConfig | None = None


def detect_platform_graphics_profile(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    find_library_fn: Callable[[str], str | None] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    nvidia_smi_output: str | None = None,
) -> PlatformGraphicsProfile:
    """Detect native OS graphics server, VTK pipeline, HiDPI, and typography calibration."""
    plat = (platform_name or sys.platform).lower()
    env_map = os.environ if env is None else env
    qt_qpa_raw = str(env_map.get("QT_QPA_PLATFORM", "")).strip().lower()

    if plat == "darwin":
        qt_platform = qt_qpa_raw or "cocoa"
        is_offscreen = qt_platform in {"offscreen", "minimal", "minimalegl"}
        display_server = "offscreen" if is_offscreen else "metal_cocoa"
        backend = select_render_backend(
            interactive=not is_offscreen,
            force_off_screen=is_offscreen,
            platform_name=plat,
            env=env_map,
            find_library_fn=find_library_fn,
            which_fn=which_fn,
            nvidia_smi_output=nvidia_smi_output,
        )
        vtk_pipeline = backend.opengl_window or "vtkCocoaRenderWindow"
        env_overrides: dict[str, str] = {
            "QT_MAC_WANTS_LAYER": "1",
            "VTK_SILENT_OUTPUT": backend.vtk_silent_output,
        }
    elif plat.startswith("win"):
        qt_platform = qt_qpa_raw or "windows"
        is_offscreen = qt_platform in {"offscreen", "minimal", "minimalegl"}
        display_server = "offscreen" if is_offscreen else "windows_wgl"
        backend = select_render_backend(
            interactive=not is_offscreen,
            force_off_screen=is_offscreen,
            platform_name=plat,
            env=env_map,
            find_library_fn=find_library_fn,
            which_fn=which_fn,
            nvidia_smi_output=nvidia_smi_output,
        )
        vtk_pipeline = backend.opengl_window or "vtkWin32OpenGLRenderWindow"
        env_overrides = {
            "QT_OPENGL": "desktop",
            "VTK_SILENT_OUTPUT": backend.vtk_silent_output,
        }
    else:
        if qt_qpa_raw in {"offscreen", "minimal", "minimalegl"}:
            qt_platform = qt_qpa_raw
            display_server = "offscreen"
            is_offscreen = True
        elif env_map.get("WAYLAND_DISPLAY") or "wayland" in qt_qpa_raw:
            display_server = "wayland"
            qt_platform = qt_qpa_raw or "wayland"
            is_offscreen = False
        elif env_map.get("DISPLAY") or "xcb" in qt_qpa_raw:
            display_server = "x11"
            qt_platform = qt_qpa_raw or "xcb"
            is_offscreen = False
        else:
            display_server = "offscreen"
            qt_platform = qt_qpa_raw or "offscreen"
            is_offscreen = True

        backend = select_render_backend(
            interactive=not is_offscreen,
            force_off_screen=is_offscreen,
            platform_name=plat,
            env=env_map,
            find_library_fn=find_library_fn,
            which_fn=which_fn,
            nvidia_smi_output=nvidia_smi_output,
        )
        vtk_pipeline = backend.opengl_window or (
            "vtkXOpenGLRenderWindow" if not is_offscreen else "vtkOSOpenGLRenderWindow"
        )
        env_overrides = {
            "VTK_SILENT_OUTPUT": backend.vtk_silent_output,
        }
        if is_offscreen and not qt_qpa_raw:
            env_overrides["QT_QPA_PLATFORM"] = "offscreen"

    return PlatformGraphicsProfile(
        platform=plat,
        display_server=display_server,
        vtk_pipeline=vtk_pipeline,
        qt_platform=qt_platform,
        hidpi_enabled=True,
        font_family=platform_font_family(plat),
        font_size_px=platform_font_size_px(plat),
        env_overrides=env_overrides,
        render_backend=backend,
    )


def configure_qt_platform_graphics(
    *,
    platform_name: str | None = None,
    env: MutableMapping[str, str] | None = None,
    apply_qt_attributes: bool = True,
) -> PlatformGraphicsProfile:
    """Apply non-destructive OS graphics environment settings and HiDPI policies prior to QApplication."""
    target_env: MutableMapping[str, str] = os.environ if env is None else env
    profile = detect_platform_graphics_profile(platform_name=platform_name, env=target_env)
    for key, value in profile.env_overrides.items():
        target_env.setdefault(key, value)

    if apply_qt_attributes and QApplication.instance() is None:
        for attr_name in ("AA_EnableHighDpiScaling", "AA_UseHighDpiPixmaps"):
            attr = getattr(Qt.ApplicationAttribute, attr_name, None)
            if attr is not None:
                QApplication.setAttribute(attr, True)
        QApplication.setHighDpiScaleFactorRoundingPolicy(
            Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
        )

    return profile


def graphics_profile_summary(profile: PlatformGraphicsProfile) -> dict[str, Any]:
    """Serialize a ``PlatformGraphicsProfile`` into a lightweight diagnostic dictionary."""
    return {
        "platform": profile.platform,
        "display_server": profile.display_server,
        "vtk_pipeline": profile.vtk_pipeline,
        "qt_platform": profile.qt_platform,
        "hidpi_enabled": profile.hidpi_enabled,
        "font_family": profile.font_family,
        "font_size_px": profile.font_size_px,
        "render_backend": profile.render_backend.to_dict() if profile.render_backend else None,
    }
