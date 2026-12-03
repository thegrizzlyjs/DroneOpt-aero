"""Point d'entrée exécutable multi-plateforme de l'application desktop native DroneOpt."""
from __future__ import annotations

import os
import sys

from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.desktop.main_window import DroneOptMainWindow
from droneopt.desktop.theme import apply_theme


def main() -> int:
    """Configure platform graphics, apply dark industrial theme, and run Qt event loop."""
    if sys.platform == "darwin":
        os.environ["QT_MAC_WANTS_LAYER"] = "1"

    QApplication.setHighDpiScaleFactorRoundingPolicy(
        Qt.HighDpiScaleFactorRoundingPolicy.PassThrough
    )

    app = QApplication(sys.argv)
    app.setApplicationName("droneopt - Autonomous Wing Studio")
    app.setOrganizationName("DroneOpt Engineering")

    apply_theme(app, dark_mode=True)
    window = DroneOptMainWindow()
    window.show()
    return int(app.exec())


if __name__ == "__main__":
    raise SystemExit(main())
