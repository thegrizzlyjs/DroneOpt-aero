"""Point d'entrée exécutable multi-plateforme de l'application desktop native DroneOpt."""

from __future__ import annotations

import os
import sys

from PySide6.QtWidgets import QApplication, QDialog

from droneopt.desktop.dialogs.language_dialog import LanguageSelectionDialog
from droneopt.desktop.i18n import set_language
from droneopt.desktop.platform_graphics import configure_qt_platform_graphics
from droneopt.desktop.qt_gc import main_thread_collection
from droneopt.desktop.theme_studio import apply_studio_theme
from droneopt.desktop.workspace_state import load_workspace_state, save_workspace_state
from droneopt.desktop.workspaces import StudioWorkspaceManager


def _extract_cli_language(argv: list[str]) -> tuple[list[str], str | None]:
    """Strip ``--lang <val>`` or ``--lang=<val>`` flags from Qt argv."""
    cleaned: list[str] = []
    lang: str | None = None
    i = 0
    while i < len(argv):
        tok = argv[i]
        if tok == "--lang" and i + 1 < len(argv):
            lang = argv[i + 1]
            i += 2
            continue
        if tok.startswith("--lang="):
            lang = tok.split("=", 1)[1]
            i += 1
            continue
        cleaned.append(tok)
        i += 1
    return cleaned, lang


def _is_headless_qt(app: QApplication) -> bool:
    """Detect offscreen/minimal Qt platforms without importing numerical modules."""
    env_platform = os.environ.get("QT_QPA_PLATFORM", "").strip().lower()
    if env_platform in {"offscreen", "minimal", "minimalegl"}:
        return True
    return app.platformName().strip().lower() in {"offscreen", "minimal", "minimalegl"}


def main(argv: list[str] | None = None) -> int:
    """Configure platform graphics, pick startup language, apply theme, and launch DroneOpt."""
    raw_args = list(sys.argv if argv is None else argv)
    qt_args, cli_lang = _extract_cli_language(raw_args)

    configure_qt_platform_graphics()

    app = QApplication(qt_args)
    app.setApplicationName("DroneOpt - Autonomous Wing Studio")
    app.setOrganizationName("DroneOpt Engineering")

    apply_studio_theme(app, dark_mode=True)

    saved_state, _ = load_workspace_state()
    env_lang = os.environ.get("DRONEOPT_LANG", "").strip() or None
    explicit_lang = cli_lang or env_lang
    if explicit_lang is not None:
        chosen_lang = set_language(explicit_lang)
    elif _is_headless_qt(app):
        chosen_lang = set_language(saved_state.language)
    else:
        dlg = LanguageSelectionDialog(initial_language=saved_state.language)
        if dlg.exec() != QDialog.DialogCode.Accepted:
            return 0
        chosen_lang = set_language(dlg.selected_language)

    if chosen_lang != saved_state.language:
        saved_state.language = chosen_lang
        try:
            save_workspace_state(saved_state)
        except OSError:
            pass

    window = StudioWorkspaceManager(dark_mode=True, auto_persist_state=True)

    window.show()
    window.check_solvers()
    with main_thread_collection():
        return int(app.exec())
