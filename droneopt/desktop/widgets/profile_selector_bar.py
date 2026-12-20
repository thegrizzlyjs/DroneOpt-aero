"""Pareto profile controls shared by Studio and Analytics."""

import qtawesome as qta
from PySide6.QtCore import Signal
from PySide6.QtWidgets import QButtonGroup, QHBoxLayout, QPushButton, QWidget

from droneopt.desktop.i18n import tr
from droneopt.selection import PROFILE_WEIGHTS


class ProfileSelectorBar(QWidget):
    """Emit only user activations so peer updates never recurse."""

    selected = Signal(str)

    def __init__(self, parent: QWidget, compact: bool = False) -> None:
        super().__init__(parent)
        layout = QHBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        layout.setSpacing(1)
        self.group = QButtonGroup(self)
        self.buttons: dict[str, QPushButton] = {}
        icons = ("balance-scale", "shield-alt", "battery-full", "arrow-right")
        colors = ("#4772B3", "#6BBF4E", "#E5B567", "#E87D0D")
        for name, icon, color in zip(PROFILE_WEIGHTS, icons, colors, strict=True):
            label = tr(name)
            button = QPushButton(qta.icon("fa5s." + icon, color=color), "" if compact else label, self)
            button.setAccessibleName(name)
            button.setToolTip(tr(f"Priorité de la prochaine optimisation · {label}"))
            button.setCheckable(True)
            button.setFixedHeight(24)
            if compact:
                button.setFixedWidth(28)
            button.setStyleSheet(f"QPushButton {{padding:2px;}} QPushButton:checked {{border:2px solid {color};}}")
            button.clicked.connect(lambda checked=False, key=name: self.selected.emit(key))
            self.buttons[name] = button
            self.group.addButton(button)
            layout.addWidget(button)
