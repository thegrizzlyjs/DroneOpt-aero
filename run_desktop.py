"""Point d'entrée exécutable multi-plateforme de l'application desktop native DroneOpt."""
from __future__ import annotations

import sys

from PySide6.QtWidgets import QApplication

from droneopt.desktop.main_window import DroneOptMainWindow
from droneopt.desktop.platform_graphics import configure_qt_platform_graphics
from droneopt.desktop.theme import apply_theme
from droneopt.desktop.theme_studio import apply_studio_theme
from droneopt.desktop.workspaces import StudioWorkspaceManager


def main(argv: list[str] | None = None) -> int:
    """Configure platform graphics, apply studio theme, and launch DroneOpt."""
    args = list(sys.argv if argv is None else argv)
    use_classic = "--classic" in args
    qt_args = [a for a in args if a != "--classic"]

    configure_qt_platform_graphics()

    app = QApplication(qt_args)
    app.setApplicationName("DroneOpt - Autonomous Wing Studio")
    app.setOrganizationName("DroneOpt Engineering")

    window: DroneOptMainWindow | StudioWorkspaceManager
    if use_classic:
        apply_theme(app, dark_mode=True)
        window = DroneOptMainWindow()
    else:
        apply_studio_theme(app, dark_mode=True)
        window = StudioWorkspaceManager(dark_mode=True, auto_persist_state=True)

    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
