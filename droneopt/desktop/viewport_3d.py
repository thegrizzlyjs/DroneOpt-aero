"""Intégrateur PyVistaQt matériel et repli offscreen sûr pour la Soufflerie 3D."""
from __future__ import annotations

import os
from typing import Any

from PySide6.QtCore import Qt
from PySide6.QtGui import QCloseEvent, QGuiApplication
from PySide6.QtWidgets import QFrame, QLabel, QVBoxLayout, QWidget

from droneopt.service import select_render_backend

from .theme import get_palette


def is_headless_qt() -> bool:
    """Return True when Qt is running with an offscreen or minimal platform plugin."""
    env_platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if env_platform in {"offscreen", "minimal", "minimalegl"}:
        return True
    app = QGuiApplication.instance()
    if app is not None and app.platformName().strip().lower() in {
        "offscreen",
        "minimal",
        "minimalegl",
    }:
        return True
    return False


class Viewport3DWidget(QWidget):
    """3D viewport encapsulating PyVistaQt QtInteractor on GPU or safe offscreen canvas."""

    def __init__(self, parent: QWidget | None = None, *, dark_mode: bool = True) -> None:
        """Initialize either hardware QtInteractor or offscreen fallback canvas."""
        super().__init__(parent)
        self.setObjectName("Viewport3DWidget")
        self._dark_mode = bool(dark_mode)
        self.is_offscreen = is_headless_qt()
        self.plotter: Any = None
        self._offscreen_plotter: Any = None
        self._active_mesh: Any = None
        self._active_scalars: str | None = None

        self.render_backend = select_render_backend(
            interactive=not self.is_offscreen,
            force_off_screen=self.is_offscreen,
        )

        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(0)

        if not self.is_offscreen:
            try:
                from pyvistaqt import QtInteractor  # type: ignore[import-untyped]

                interactor = QtInteractor(self, auto_update=False)
                interactor.setObjectName("PyVistaQtInteractor")
                layout.addWidget(interactor)
                self.plotter = interactor
                self._apply_plotter_theme()
                try:
                    self.plotter.add_axes()
                except Exception:  # noqa: BLE001 - safe guard if axes actor unavailable
                    pass
                return
            except Exception:  # noqa: BLE001 - fall back to headless canvas cleanly
                self.is_offscreen = True
                self.plotter = None

        self._fallback_frame = QFrame(self)
        self._fallback_frame.setObjectName("ViewportOffscreenCanvas")
        self._fallback_frame.setProperty("card", True)
        fb_layout = QVBoxLayout(self._fallback_frame)
        fb_layout.setContentsMargins(16, 16, 16, 16)
        fb_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._fallback_title = QLabel("Soufflerie 3D — Mode Offscreen", self._fallback_frame)
        self._fallback_title.setProperty("sectionTitle", True)
        self._fallback_title.setAlignment(Qt.AlignmentFlag.AlignCenter)

        self._fallback_info = QLabel(
            f"Backend : {self.render_backend.mode} ({self.render_backend.opengl_window})\n"
            "Aucun maillage chargé.",
            self._fallback_frame,
        )
        self._fallback_info.setProperty("muted", True)
        self._fallback_info.setWordWrap(True)
        self._fallback_info.setAlignment(Qt.AlignmentFlag.AlignCenter)

        fb_layout.addWidget(self._fallback_title)
        fb_layout.addWidget(self._fallback_info)
        layout.addWidget(self._fallback_frame)

    def _apply_plotter_theme(self) -> None:
        """Apply dark or light studio gradient background to the active plotter."""
        if self.plotter is None:
            return
        palette = get_palette(self._dark_mode)
        top_color = "#1B202B" if self._dark_mode else "#E2E8F0"
        self.plotter.set_background(palette.bg_window, top=top_color)

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Update viewport background palette to match active application theme."""
        self._dark_mode = bool(dark_mode)
        self._apply_plotter_theme()

    def load_mesh(
        self,
        mesh: Any,
        *,
        scalars: str | None = None,
        reset_camera: bool = True,
    ) -> None:
        """Load a PyVista/VTK dataset into the 3D scene."""
        self._active_mesh = mesh
        self._active_scalars = scalars
        if self.plotter is not None:
            self.plotter.clear()
            self.plotter.add_mesh(mesh, scalars=scalars, show_edges=False)
            self.plotter.add_axes()
            if reset_camera:
                self.plotter.reset_camera()
            self.plotter.render()
            return

        if hasattr(self, "_fallback_info"):
            n_pts = getattr(mesh, "n_points", "?")
            n_cells = getattr(mesh, "n_cells", "?")
            field_txt = scalars or "géométrie"
            self._fallback_info.setText(
                f"Backend : {self.render_backend.mode} ({self.render_backend.opengl_window})\n"
                f"Maillage prêt : {n_pts} pts / {n_cells} cellules ({field_txt})."
            )

    def clear_scene(self) -> None:
        """Clear all actors from the 3D scene."""
        self._active_mesh = None
        self._active_scalars = None
        if self.plotter is not None:
            self.plotter.clear()
            self.plotter.render()
            return
        if hasattr(self, "_fallback_info"):
            self._fallback_info.setText(
                f"Backend : {self.render_backend.mode} ({self.render_backend.opengl_window})\n"
                "Aucun maillage chargé."
            )

    def close_plotter(self) -> None:
        """Safely release PyVistaQt / VTK resources before widget teardown."""
        for target_name in ("plotter", "_offscreen_plotter"):
            target = getattr(self, target_name, None)
            if target is not None:
                try:
                    target.close()
                except Exception:  # noqa: BLE001 - teardown must never raise
                    pass
                setattr(self, target_name, None)

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release VTK interactor cleanly on widget close."""
        self.close_plotter()
        super().closeEvent(event)
