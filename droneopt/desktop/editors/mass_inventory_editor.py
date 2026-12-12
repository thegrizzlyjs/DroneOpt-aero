"""Studio dialog for editing a complete installed mass inventory."""

from __future__ import annotations

from dataclasses import replace
from decimal import Decimal, InvalidOperation

from PySide6.QtCore import Qt
from PySide6.QtWidgets import (
    QAbstractItemView,
    QCheckBox,
    QComboBox,
    QDialog,
    QDialogButtonBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import MASS_INVENTORY_CATEGORIES, MassBreakdown, MassInventoryItem

_COMPONENT_NAMES = {
    "airframe": ("Fuselage", "Voilure", "Empennage", "Gouverne", "Carénage", "Trappe", "Capot",
                 "Peau", "Noyau", "Longeron", "Nervure", "Cloison", "Renfort", "Clé d’aile", "Jonction"),
    "controls": ("Servo", "Support de servo", "Palonnier", "Tringlerie", "Chape", "Guignol",
                 "Charnière", "Câble de commande", "Gaine de commande"),
    "electric_propulsion": ("Moteur", "Support moteur", "Hélice", "Moyeu", "Adaptateur", "Cône",
                             "Contrôleur moteur", "Dissipateur", "Ventilateur"),
    "power": ("Batterie principale", "Batterie auxiliaire", "Boîtier batterie", "Sangle",
              "Distribution électrique", "Régulateur", "Fusible", "Interrupteur", "Support"),
    "avionics": ("Contrôleur de vol", "Récepteur radio", "Télémétrie", "Antenne", "GNSS", "Capteur",
                 "Module de stockage", "Ordinateur embarqué", "Boîtier", "Support"),
    "wiring": ("Faisceau d’alimentation", "Faisceau de signal", "Rallonge", "Connecteur",
               "Gaine", "Passe-fil", "Collier", "Serre-câble", "Protection anti-frottement"),
    "landing_protection": ("Roue", "Axe", "Train", "Patin", "Amortisseur", "Protection ventrale",
                           "Pare-chocs", "Parachute de récupération"),
    "civil_payload": ("Caméra", "Capteur de mesure", "Nacelle", "Support fixe", "Amortisseur",
                      "Protection", "Câblage dédié", "Alimentation dédiée"),
    "assembly_finish": ("Vis", "Écrou", "Rondelle", "Insert", "Goupille", "Aimant", "Colle", "Ruban",
                        "Joint", "Peinture", "Vernis", "Film de recouvrement", "Mastic", "Étiquette"),
    "variable": ("Lest", "Batterie alternative", "Module amovible", "Accessoire"),
}


class MassInventoryEditor(QDialog):
    """Edit a draft inventory and validate it before updating the active project."""

    def __init__(self, inventory: MassBreakdown, parent: QWidget | None = None) -> None:
        """Build the editable table, category selector, and installed totals."""
        super().__init__(parent)
        self.setWindowTitle("Inventaire massique par composant")
        self.resize(930, 480)
        self.inventory = inventory
        layout = QVBoxLayout(self)
        self.use_detailed = QCheckBox("Utiliser la nomenclature complète de l’aéronef")
        self.use_detailed.setChecked(inventory.detailed)
        layout.addWidget(self.use_detailed)
        help_label = QLabel(
            "Incluez la cellule, la propulsion présente et les batteries installées. "
            "Les positions sont les centres des lots, mesurés dans le repère de l’aéronef. "
            "Choisissez une ligne pour un ensemble complet ou une ligne par sous-composant. "
            "Laissez les variantes non montées décochées."
        )
        help_label.setWordWrap(True)
        layout.addWidget(help_label)

        actions = QHBoxLayout()
        self.category = QComboBox()
        for key, label in MASS_INVENTORY_CATEGORIES.items():
            self.category.addItem(label, key)
        actions.addWidget(self.category)
        self.component_name = QComboBox()
        self.component_name.setEditable(True)
        self.category.currentIndexChanged.connect(self._set_component_names)
        self._set_component_names()
        actions.addWidget(self.component_name)
        add = QPushButton("Ajouter un composant")
        add.clicked.connect(self._add_component)
        actions.addWidget(add)
        remove = QPushButton("Supprimer la sélection")
        remove.clicked.connect(self._remove_selection)
        actions.addWidget(remove)
        actions.addStretch()
        layout.addLayout(actions)

        self.table = QTableWidget(0, 9)
        self.table.setHorizontalHeaderLabels([
            "Ensemble", "Composant", "Qté", "Masse unitaire (g)", "X (mm)", "Y (mm)", "Z (mm)",
            "Installé", "Estimé",
        ])
        self.table.setSelectionBehavior(QAbstractItemView.SelectionBehavior.SelectRows)
        header = self.table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.ResizeToContents)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Stretch)
        layout.addWidget(self.table)

        self.summary = QLabel()
        self.summary.setWordWrap(True)
        layout.addWidget(self.summary)
        self.buttons = QDialogButtonBox(
            QDialogButtonBox.StandardButton.Save | QDialogButtonBox.StandardButton.Cancel
        )
        self.buttons.accepted.connect(self.accept)
        self.buttons.rejected.connect(self.reject)
        layout.addWidget(self.buttons)
        for item in inventory.items:
            self._append_row(item.category, item)
        self.table.itemChanged.connect(self._refresh_summary)
        self.use_detailed.toggled.connect(self._refresh_summary)
        self._refresh_summary()

    def _set_component_names(self) -> None:
        """Offer parts from the selected category and allow a custom name."""
        self.component_name.clear()
        self.component_name.addItems(_COMPONENT_NAMES[self.category.currentData()])

    def _append_row(
        self, category: str, item: MassInventoryItem | None = None, *, name: str = ""
    ) -> None:
        """Append a component or an empty row for manual entry."""
        row = self.table.rowCount()
        self.table.insertRow(row)
        selector = QComboBox()
        for key, label in MASS_INVENTORY_CATEGORIES.items():
            selector.addItem(label, key)
        selector.setCurrentIndex(selector.findData(category))
        selector.currentIndexChanged.connect(self._refresh_summary)
        self.table.setCellWidget(row, 0, selector)
        values = (
            (item.name, str(item.quantity), *(format(Decimal(str(value)) * 1000, "f") for value in (
                item.unit_mass_kg, item.x_m, item.y_m, item.z_m,
            )))
            if item is not None else (name, "1", "", "0", "0", "0")
        )
        previous = self.table.blockSignals(True)
        try:
            for column, value in enumerate(values, 1):
                self.table.setItem(row, column, QTableWidgetItem(value))
            for column, checked in enumerate(
                (item.installed, item.provisional) if item else (True, True), 7
            ):
                check = QTableWidgetItem()
                check.setFlags(check.flags() & ~Qt.ItemFlag.ItemIsEditable)
                check.setCheckState(Qt.CheckState.Checked if checked else Qt.CheckState.Unchecked)
                self.table.setItem(row, column, check)
        finally:
            self.table.blockSignals(previous)

    def _add_component(self) -> None:
        """Start editing a component in the selected category."""
        self._append_row(self.category.currentData(), name=self.component_name.currentText())
        mass = self._cell(self.table.rowCount() - 1, 3)
        self.table.setCurrentItem(mass)
        self.table.editItem(mass)
        self._refresh_summary()

    def _remove_selection(self) -> None:
        """Remove the selected rows from the draft."""
        for row in sorted({index.row() for index in self.table.selectedIndexes()}, reverse=True):
            self.table.removeRow(row)
        self._refresh_summary()

    def _read_items(self) -> list[MassInventoryItem]:
        """Parse draft rows in display units and validate each component."""
        items = []
        for row in range(self.table.rowCount()):
            category = self.table.cellWidget(row, 0)
            assert isinstance(category, QComboBox)
            name, quantity, mass, x, y, z = (
                self._cell(row, column).text().strip() for column in range(1, 7)
            )
            try:
                items.append(MassInventoryItem(
                    category=category.currentData(), name=name, quantity=int(quantity),
                    unit_mass_kg=float(Decimal(mass.replace(",", ".")) / 1000),
                    x_m=float(Decimal(x.replace(",", ".")) / 1000),
                    y_m=float(Decimal(y.replace(",", ".")) / 1000),
                    z_m=float(Decimal(z.replace(",", ".")) / 1000),
                    installed=self._cell(row, 7).checkState() == Qt.CheckState.Checked,
                    provisional=self._cell(row, 8).checkState() == Qt.CheckState.Checked,
                ))
            except InvalidOperation as exc:
                raise ValueError(f"Ligne {row + 1} — indiquez une masse et des coordonnées numériques.") from exc
            except (ValueError, OverflowError) as exc:
                raise ValueError(f"Ligne {row + 1} — {exc}") from exc
        return items

    def _cell(self, row: int, column: int) -> QTableWidgetItem:
        """Return a cell that was initialized when its row was inserted."""
        item = self.table.item(row, column)
        assert item is not None
        return item

    def _draft(self) -> MassBreakdown:
        """Build a validated inventory without mutating the input."""
        detailed = self.use_detailed.isChecked()
        return replace(
            self.inventory, items=self._read_items(), detailed=detailed,
            enabled=detailed or (self.inventory.enabled and not self.inventory.detailed),
        )

    def _refresh_summary(self) -> None:
        """Display installed subtotals or the first validation error."""
        try:
            totals = self._draft().category_totals_kg()
        except ValueError as exc:
            self.summary.setText(str(exc))
            self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(False)
            return
        subtotals = [
            f"{MASS_INVENTORY_CATEGORIES[key]} {mass * 1000:.3f} g"
            for key, mass in totals.items() if mass
        ]
        total_g = sum(totals.values()) * 1000
        self.summary.setText("\n".join([f"Total installé {total_g:.3f} g", " · ".join(subtotals)]))
        self.buttons.button(QDialogButtonBox.StandardButton.Save).setEnabled(True)

    def accept(self) -> None:
        """Accept only a valid complete draft."""
        try:
            self.inventory = self._draft()
        except ValueError:
            self._refresh_summary()
            return
        super().accept()
