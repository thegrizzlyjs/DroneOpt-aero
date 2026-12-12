"""Point d'entrée exécutable multi-plateforme de l'application desktop native DroneOpt."""

from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from droneopt.desktop.platform_graphics import configure_qt_platform_graphics
from droneopt.desktop.qt_gc import main_thread_collection
from droneopt.desktop.theme_studio import apply_studio_theme
from droneopt.desktop.workspaces import StudioWorkspaceManager


def main(argv: list[str] | None = None) -> int:
    """Configure platform graphics, apply studio theme, and launch DroneOpt."""
    qt_args = list(sys.argv if argv is None else argv)

    configure_qt_platform_graphics()

    app = QApplication(qt_args)
    app.setApplicationName("DroneOpt - Autonomous Wing Studio")
    app.setOrganizationName("DroneOpt Engineering")

    apply_studio_theme(app, dark_mode=True)
    window = StudioWorkspaceManager(dark_mode=True, auto_persist_state=True)

    window.show()
    window.check_solvers()
    with main_thread_collection():
        return int(app.exec())
