"""Dialogue modal de choix de la langue (Français / English) au démarrage de DroneOpt Studio."""

from __future__ import annotations

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QButtonGroup,
    QDialog,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from droneopt.desktop.i18n import normalize_language


class LanguageSelectionDialog(QDialog):
    """Studio-styled modal startup dialog allowing the user to pick English or French."""

    def __init__(self, initial_language: str = "fr", parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("LanguageSelectionDialog")
        self.setWindowTitle("DroneOpt Studio — Langue / Language")
        self.setModal(True)
        self.setMinimumWidth(420)
        self.setStyleSheet(
            "QDialog#LanguageSelectionDialog { background-color: #1E1E1E; color: #E6E6E6; }"
            "QLabel#LangTitle { color: #FFFFFF; font-size: 15px; font-weight: 700; }"
            "QLabel#LangSubtitle { color: #9E9E9E; font-size: 11px; }"
            "QPushButton.LangOption {"
            " background-color: #282828; color: #E6E6E6; border: 2px solid #3A3A3A;"
            " border-radius: 8px; padding: 14px 16px; text-align: left; font-size: 13px; font-weight: 600;"
            "}"
            "QPushButton.LangOption:hover { background-color: #323232; border-color: #5C85C6; }"
            "QPushButton.LangOption:checked { background-color: #26354B; border-color: #4772B3; color: #FFFFFF; }"
            "QPushButton#LangConfirmBtn {"
            " background-color: #4772B3; color: #FFFFFF; border: none; border-radius: 5px;"
            " padding: 7px 18px; font-size: 12px; font-weight: 600;"
            "}"
            "QPushButton#LangConfirmBtn:hover { background-color: #5582C6; }"
            "QPushButton#LangCancelBtn {"
            " background-color: #2B2B2B; color: #CCCCCC; border: 1px solid #3D3D3D;"
            " border-radius: 5px; padding: 7px 14px; font-size: 12px;"
            "}"
            "QPushButton#LangCancelBtn:hover { background-color: #3A3A3A; }"
        )

        self._selected_language: str = normalize_language(initial_language, default="fr")

        layout = QVBoxLayout(self)
        layout.setContentsMargins(20, 20, 20, 18)
        layout.setSpacing(12)

        lbl_title = QLabel("DroneOpt Studio", self)
        lbl_title.setObjectName("LangTitle")
        lbl_title.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_title)

        lbl_sub = QLabel("Choisissez la langue au démarrage / Choose startup language", self)
        lbl_sub.setObjectName("LangSubtitle")
        lbl_sub.setAlignment(Qt.AlignmentFlag.AlignCenter)
        layout.addWidget(lbl_sub)

        layout.addSpacing(4)

        self._group = QButtonGroup(self)
        self._group.setExclusive(True)

        self.btn_fr = QPushButton("Français  —  Interface en français", self)
        self.btn_fr.setObjectName("LangOptionFr")
        self.btn_fr.setProperty("class", "LangOption")
        self.btn_fr.setCheckable(True)
        self.btn_fr.setMinimumHeight(48)
        self.btn_fr.clicked.connect(lambda: self._select("fr"))

        self.btn_en = QPushButton("English  —  Interface in English", self)
        self.btn_en.setObjectName("LangOptionEn")
        self.btn_en.setProperty("class", "LangOption")
        self.btn_en.setCheckable(True)
        self.btn_en.setMinimumHeight(48)
        self.btn_en.clicked.connect(lambda: self._select("en"))

        self._group.addButton(self.btn_fr)
        self._group.addButton(self.btn_en)
        layout.addWidget(self.btn_fr)
        layout.addWidget(self.btn_en)

        if self._selected_language == "en":
            self.btn_en.setChecked(True)
        else:
            self.btn_fr.setChecked(True)

        layout.addSpacing(6)

        footer = QHBoxLayout()
        footer.setSpacing(10)
        footer.addStretch(1)

        self.btn_cancel = QPushButton("Quitter / Quit", self)
        self.btn_cancel.setObjectName("LangCancelBtn")
        self.btn_cancel.clicked.connect(self.reject)
        footer.addWidget(self.btn_cancel)

        self.btn_confirm = QPushButton("Continuer / Continue", self)
        self.btn_confirm.setObjectName("LangConfirmBtn")
        self.btn_confirm.setDefault(True)
        self.btn_confirm.setAutoDefault(True)
        self.btn_confirm.clicked.connect(self.accept)
        footer.addWidget(self.btn_confirm)

        layout.addLayout(footer)

    def _select(self, lang: str) -> None:
        self._selected_language = normalize_language(lang, default="fr")

    @property
    def selected_language(self) -> str:
        """Return the currently selected normalized language code (``'fr'`` or ``'en'``)."""
        if self.btn_en.isChecked():
            return "en"
        return "fr"
