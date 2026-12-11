"""Advanced technical datasheet mapping in the native Studio."""

from __future__ import annotations

import json
import math
import re
from pathlib import Path
from typing import Any

import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import QLineF, Qt, Signal
from PySide6.QtGui import QColor, QDragEnterEvent, QDropEvent, QIcon, QPainter, QPen, QPixmap
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QFileDialog,
    QHBoxLayout,
    QLabel,
    QPlainTextEdit,
    QPushButton,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig, decode, planform, variables_for
from droneopt.desktop.theme_studio import STUDIO_DARK_TOKENS
from droneopt.desktop.widgets import CollapsibleSection, StudioDragSlider
from droneopt.geometry_3d import build_jet_preview_mesh
from droneopt.io import NormalizedDatasheetSpec, physical_diagnostics
from droneopt.io.datasheet_importer import normalize_datasheet_fields, read_datasheet_fields
from droneopt.io.unit_converter import normalized_number

FILE_FILTER = "Fiches techniques (*.json *.yaml *.yml *.csv *.tsv *.txt *.dat *.pdf)"
MAPPING_FILTER = "Profils de mapping (*.mapping.json)"
TARGET_UNITS = {
    "jet.thrust_static_n": "N",
    "jet.dry_mass_kg": "kg",
    "jet.nacelle_length_m": "m",
    "jet.inlet_diameter_m": "m",
    "jet.exhaust_diameter_m": "m",
    "jet.exhaust_velocity_ms": "m/s",
    "mission.p_max_elec_w": "W",
    "mission.fixed_mass_kg": "kg",
    "mission.v_cruise": "m/s",
}
SOURCE_TARGETS = {
    "motor.static_thrust_n": "jet.thrust_static_n",
    "motor.thrust_static_n": "jet.thrust_static_n",
    "motor.dry_mass_kg": "jet.dry_mass_kg",
    "motor.length_m": "jet.nacelle_length_m",
    "motor.inlet_diameter_m": "jet.inlet_diameter_m",
    "motor.nozzle_diameter_m": "jet.exhaust_diameter_m",
    "motor.exhaust_velocity_ms": "jet.exhaust_velocity_ms",
    "motor.power_w": "mission.p_max_elec_w",
}
SOURCE_UNITS = {
    "motor.outer_diameter_m": "m",
    "motor.peak_current_a": "A",
    "motor.fuel_flow_kg_s": "kg/s",
    "motor.tsfc_kg_per_n_h": "kg/(N*hour)",
}


def import_rail_icon() -> QIcon:
    """Draw a document and import arrow at device-independent rail scale."""
    pixmap = QPixmap(32, 32)
    pixmap.setDevicePixelRatio(2)
    pixmap.fill(Qt.GlobalColor.transparent)
    with QPainter(pixmap) as painter:
        painter.setRenderHint(QPainter.RenderHint.Antialiasing)
        painter.setPen(QPen(QColor("#E6E6E6"), 1.15))
        painter.drawRect(5, 2, 8, 12)
        for line in (QLineF(1, 8, 10, 8), QLineF(7, 5, 10, 8), QLineF(10, 8, 7, 11)):
            painter.drawLine(line)
    return QIcon(pixmap)


def accept_sheet_drag(event: QDragEnterEvent | QDropEvent) -> Path | None:
    """Accept exactly one supported local datasheet URL."""
    urls = event.mimeData().urls()
    if len(urls) != 1 or not urls[0].isLocalFile():
        return None
    path = Path(urls[0].toLocalFile())
    if path.suffix.lower() not in {".json", ".yaml", ".yml", ".csv", ".tsv", ".txt", ".dat", ".pdf"}:
        return None
    event.acceptProposedAction()
    return path


def _source_number(raw: Any, default_unit: str) -> tuple[str, str] | None:
    """Separate the original magnitude from its unit for live reinterpretation."""
    if isinstance(raw, bool):
        return None
    if isinstance(raw, dict):
        return str(raw.get("value", "")), str(raw.get("unit", default_unit))
    if isinstance(raw, (float, int, str)):
        match = re.fullmatch(r"\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*", str(raw))
        if match:
            return match[1], match[2] or default_unit
    return None


class ImportAdvancedEditor(QWidget):
    """Review raw quantities, preview a candidate and dispatch a validated job."""

    datasheetLoaded = Signal(object)
    ghostPreviewToggled = Signal(bool, object)
    datasheetApplied = Signal(dict)
    rollbackRequested = Signal()

    def __init__(self, parent: QWidget | None = None) -> None:
        """Create the five Studio import panels."""
        super().__init__(parent)
        self.setObjectName("ImportAdvancedEditor")
        self.setAcceptDrops(True)
        self.setStyleSheet(f"QWidget#ImportAdvancedEditor {{ background: {STUDIO_DARK_TOKENS.bg_editor}; }}")
        self.job = JobConfig()
        self.spec: NormalizedDatasheetSpec | None = None
        self._prepared_job: JobConfig | None = None
        self._path: Path | None = None
        self._raw_data: dict[str, Any] = {}
        self._busy = False
        self._profile_rules: dict[str, Any] = {}
        self.sections = [
            CollapsibleSection(title, expanded=True)
            for title in (
                "Source & profil de mapping",
                "Mapping & unités",
                "Calage spatial CAO & tolérances",
                "Prévisualisation analytique",
                "Validation & surimpression 3D",
            )
        ]
        layout = QVBoxLayout(self)
        layout.setContentsMargins(0, 0, 0, 0)
        for section in self.sections:
            layout.addWidget(section)
        self._build_source()
        self._build_mapping()
        self._build_spatial()
        self._build_plot()
        self._build_validation()
        self.refresh()

    def _build_source(self) -> None:
        """Create the drop target and reusable profile controls."""
        panel = self.sections[0]
        self.source_label = QLabel("Déposer une fiche technique ici")
        self.source_label.setWordWrap(True)
        self.source_label.setStyleSheet("border: 1px dashed #4772B3; border-radius: 4px; padding: 8px;")
        panel.add_widget(self.source_label)
        controls = QWidget()
        row = QHBoxLayout(controls)
        row.setContentsMargins(0, 0, 0, 0)
        for caption, handler in (
            ("Choisir…", self.choose_file),
            ("Charger profil…", self.choose_profile),
            ("Sauver profil…", self.save_profile_as),
        ):
            button = QPushButton(caption)
            button.clicked.connect(handler)
            row.addWidget(button)
        panel.add_widget(controls)
        self.mode = QComboBox()
        self.mode.addItems(["Strict", "Tolérant"])
        self.mode.currentIndexChanged.connect(self._reload_source)
        panel.add_widget(self.mode)

    def _build_mapping(self) -> None:
        """Create the five-column live conversion table and row scale."""
        panel = self.sections[1]
        self.mapping_table = QTableWidget(0, 5)
        self.mapping_table.setHorizontalHeaderLabels(
            ["Champ source", "Variable cible", "Unité source Pint", "Valeur SI", "Statut"]
        )
        self.mapping_table.setAlternatingRowColors(True)
        self.mapping_table.setMinimumHeight(155)
        self.mapping_table.itemChanged.connect(self.refresh)
        self.mapping_table.currentCellChanged.connect(self._select_scale)
        panel.add_widget(self.mapping_table)
        self.row_scale = StudioDragSlider("Échelle de la ligne", 1.0, -10000, 10000, 0.01, "×", decimals=4)
        self.row_scale.valueChanged.connect(self._set_row_scale)
        panel.add_widget(self.row_scale)
        self.review_source = QPlainTextEdit()
        self.review_source.setReadOnly(True)
        self.review_source.setMaximumHeight(120)
        self.review_source.hide()
        panel.add_widget(self.review_source)

    def _build_spatial(self) -> None:
        """Reuse the Studio sliders for translation, rotation and tolerances."""
        panel = self.sections[2]
        self.adjustments = {}
        settings = (
            ("x", "Offset X", 0.0, -500.0, 500.0, 0.1, "mm"),
            ("y", "Offset Y · aperçu", 0.0, -500.0, 500.0, 0.1, "mm"),
            ("z", "Offset Z", 0.0, -500.0, 500.0, 0.1, "mm"),
            ("roll", "Roll · aperçu", 0.0, -180.0, 180.0, 0.1, "°"),
            ("pitch", "Pitch", 0.0, -25.0, 25.0, 0.1, "°"),
            ("yaw", "Yaw · aperçu", 0.0, -180.0, 180.0, 0.1, "°"),
            ("tolerance", "Tolérance d’ajustement", 0.1, 0.0, 10.0, 0.01, "mm"),
            ("scale", "Échelle géométrique", 1.0, 0.01, 100.0, 0.01, "×"),
            ("bounds", "Bornes NSGA-II", 0.0, 0.0, 75.0, 0.1, "%"),
        )
        for key, label, value, low, high, step, unit in settings:
            slider = StudioDragSlider(label, value, low, high, step, unit)
            slider.valueChanged.connect(self.refresh)
            self.adjustments[key] = slider
            panel.add_widget(slider)
        self.continuity = QComboBox()
        self.continuity.addItems(["Continuité actuelle", "C1", "C2"])
        self.continuity.currentIndexChanged.connect(self.refresh)
        panel.add_widget(self.continuity)
        self.remesh = QCheckBox("Nettoyer le maillage de prévisualisation")
        self.remesh.toggled.connect(self.refresh)
        panel.add_widget(self.remesh)

    def _build_plot(self) -> None:
        """Create a dark, switchable PyQtGraph analysis panel."""
        panel = self.sections[3]
        self.plot_mode = QComboBox()
        self.plot_mode.addItems(["Poussée / vitesse", "Poussée / Mach", "η / J", "TSFC / courant", "Profil 2D"])
        self.plot_mode.currentIndexChanged.connect(self._refresh_plot)
        panel.add_widget(self.plot_mode)
        self.plot = pg.PlotWidget(background=STUDIO_DARK_TOKENS.viewport_bg_bottom)
        self.plot.setMinimumHeight(150)
        panel.add_widget(self.plot)

    def _build_validation(self) -> None:
        """Create the ghost, diagnostic log, apply and rollback controls."""
        panel = self.sections[4]
        self.ghost_checkbox = QCheckBox("Prévisualiser Diff 3D")
        self.ghost_checkbox.toggled.connect(self.refresh)
        panel.add_widget(self.ghost_checkbox)
        self.diagnostic_log = QPlainTextEdit()
        self.diagnostic_log.setReadOnly(True)
        self.diagnostic_log.setMaximumHeight(105)
        panel.add_widget(self.diagnostic_log)
        self.apply_button = QPushButton("Injecter dans le modèle actif")
        self.apply_button.setProperty("accentActive", True)
        self.apply_button.setStyleSheet(
            "QPushButton:enabled { background: #E87D0D; border-radius: 4px; padding: 5px; color: #141414; }"
        )
        self.apply_button.clicked.connect(self.apply_candidate)
        panel.add_widget(self.apply_button)
        self.rollback_button = QPushButton("Annuler l’injection")
        self.rollback_button.setEnabled(False)
        self.rollback_button.clicked.connect(self.rollbackRequested.emit)
        panel.add_widget(self.rollback_button)

    def set_active_job(self, job: JobConfig) -> None:
        """Rebase proposals on the currently displayed job."""
        self.job = job
        self.refresh()

    def choose_file(self) -> None:
        """Offer the same datasheet formats as the importer."""
        filename, _ = QFileDialog.getOpenFileName(self, "Importer une fiche technique", "", FILE_FILTER)
        if filename:
            self.load_file(Path(filename))

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Allow local datasheets to be dropped on the editor."""
        accept_sheet_drag(event)

    def dropEvent(self, event: QDropEvent) -> None:
        """Load a single supported dropped file."""
        if (path := accept_sheet_drag(event)) is not None:
            self.load_file(path)

    def _reload_source(self) -> None:
        """Revalidate the open file when the strictness mode changes."""
        if self._path is not None:
            self.load_file(self._path)

    def load_file(self, path: Path) -> None:
        """Load a datasheet and preserve each original source quantity."""
        self._path = path
        self._busy = True
        self.mapping_table.setRowCount(0)
        self.spec = None
        self._raw_data = {}
        self.review_source.hide()
        self.source_label.setText(f"{path.name} · {path.suffix.upper().lstrip('.')}")
        error = ""
        try:
            raw = path.read_bytes()
            self._raw_data = read_datasheet_fields(raw, path.name)
            self.spec = normalize_datasheet_fields(self._raw_data, strict=self.mode.currentIndex() == 0)
            for field, raw_value in (self._raw_data.get("motor") or {}).items():
                source = f"motor.{field}"
                target = SOURCE_TARGETS.get(source, "")
                self._add_mapping(source, raw_value, target)
            if isinstance(project := self._raw_data.get("project"), dict):
                if project.get("param_mode", self.job.param_mode) == self.job.param_mode:
                    for variable in variables_for(self.job.param_mode):
                        entry = (project.get("bounds") or {}).get(variable.key)
                        if isinstance(entry, list) and len(entry) == 4:
                            self._add_mapping(f"bounds.{variable.key}", entry[2], f"bounds.{variable.key}")
                for key in ("v_cruise", "fixed_mass_kg", "p_max_elec_w"):
                    if key in (project.get("mission") or {}):
                        self._add_mapping(f"mission.{key}", project["mission"][key], f"mission.{key}")
            if isinstance(text := self.spec.unmapped.get("pdf_text"), str):
                self.review_source.setPlainText(text)
                self.review_source.show()
            if self.spec.airfoil is not None:
                self.plot_mode.setCurrentIndex(4)
            self._apply_profile_rows(self._profile_rules)
            self.datasheetLoaded.emit(self.spec)
        except (OSError, ValueError, TypeError) as exc:
            error = str(exc)
        finally:
            self._busy = False
        self._refresh_plot()
        self.refresh()
        if error:
            self.diagnostic_log.setPlainText(error)

    def _add_mapping(self, source: str, raw: Any, target: str) -> None:
        """Add a numeric source and its default unit and destination."""
        unit = self._target_units().get(target, SOURCE_UNITS.get(source, "dimensionless"))
        quantity = _source_number(raw, unit)
        if quantity is None:
            return
        magnitude, entered_unit = quantity
        row = self.mapping_table.rowCount()
        self.mapping_table.insertRow(row)
        label = QTableWidgetItem(source)
        label.setCheckState(Qt.CheckState.Unchecked)
        label.setFlags(label.flags() & ~Qt.ItemFlag.ItemIsEditable)
        label.setToolTip(f"{magnitude} {entered_unit} · Cocher pour verrouiller la destination")
        label.setData(Qt.ItemDataRole.UserRole, (magnitude, 1.0))
        for column, item in enumerate((label, QTableWidgetItem(target), QTableWidgetItem(entered_unit))):
            self.mapping_table.setItem(row, column, item)

    def _cell(self, row: int, column: int) -> QTableWidgetItem:
        """Return a cell in a fully initialized mapping row."""
        item = self.mapping_table.item(row, column)
        assert item is not None
        return item

    def row_for_source(self, source: str) -> int:
        """Return the row matching a stable source key."""
        return next(
            (row for row in range(self.mapping_table.rowCount()) if self._cell(row, 0).text() == source),
            -1,
        )

    def _select_scale(self, row: int, *_: int) -> None:
        """Synchronize the scale slider to the selected source."""
        if row >= 0 and (item := self.mapping_table.item(row, 0)) is not None:
            self.row_scale.set_value_silent(item.data(Qt.ItemDataRole.UserRole)[1])

    def _set_row_scale(self, scale: float) -> None:
        """Store the selected row's signed multiplier and recalculate."""
        if (item := self.mapping_table.item(self.mapping_table.currentRow(), 0)) is not None:
            magnitude, _ = item.data(Qt.ItemDataRole.UserRole)
            item.setData(Qt.ItemDataRole.UserRole, (magnitude, scale))

    def _display_row(self, row: int, value: str, status: str, color: str) -> None:
        """Render non-editable SI and status cells."""
        for column, text in ((3, value), (4, status)):
            item = QTableWidgetItem(text)
            item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
            if column == 4:
                item.setForeground(QColor(color))
            self.mapping_table.setItem(row, column, item)

    def _target_units(self) -> dict[str, str]:
        """Resolve configuration fields and active optimizer variable units."""
        units = {"m": "m", "°": "degree", "% corde": "percent", "": "dimensionless"}
        return TARGET_UNITS | {f"bounds.{v.key}": units[v.unit] for v in variables_for(self.job.param_mode)}

    def _locked_destinations(self) -> set[str]:
        """Honor a lock even if another row names the same destination."""
        return {
            self._cell(row, 1).text().strip()
            for row in range(self.mapping_table.rowCount())
            if self._cell(row, 0).checkState() == Qt.CheckState.Checked
        }

    def _mapping_values(self) -> tuple[dict[str, float], list[str]]:
        """Compute mapped values and refuse duplicate or dimensionally invalid destinations."""
        destinations = self._target_units()
        locked = self._locked_destinations()
        result: dict[str, float] = {}
        issues: list[str] = []
        for row in range(self.mapping_table.rowCount()):
            source, target, unit = (self._cell(row, col) for col in range(3))
            key = target.text().strip()
            dimension = destinations.get(key, SOURCE_UNITS.get(source.text(), "dimensionless"))
            magnitude, multiplier = source.data(Qt.ItemDataRole.UserRole)
            try:
                if key and key not in destinations:
                    raise ValueError(f"Destination inconnue : {key}")
                value = normalized_number(f"{magnitude} {unit.text()}", dimension) * multiplier
                if not math.isfinite(value):
                    raise ValueError("Échelle non finie")
                if key in locked or not key:
                    self._display_row(row, f"{value:.12g}", "Verrouillé" if key else "À mapper", "#F0B35A")
                    continue
                if key in result:
                    raise ValueError(f"Destination dupliquée : {key}")
                result[key] = value
                self._display_row(row, f"{value:.12g}", "Validé", "#88CD94")
            except ValueError as exc:
                self._display_row(row, "", "Erreur", "#F78282")
                issues.append(f"{source.text()} · {exc}")
        return result, issues

    def _candidate(self, values: dict[str, float]) -> JobConfig:
        """Validate a detached configuration before dispatching it to the Studio."""
        if self.spec is not None and self.spec.kind == "hardware" and self.spec.project is not None:
            candidate = JobConfig.from_dict(self.job.to_dict())
            candidate.apply_hardware_dict(
                self.spec.project, source_path=str(self._path) if self._path else None
            )
            return candidate
        if not values:
            raise ValueError("Aucune destination active.")
        data = self.job.to_dict()
        if any(key.startswith("jet.") for key in values):
            motor = self.spec.motor if self.spec is not None else None
            family = (motor.model_extra or {}).get("family") if motor is not None else None
            if motor is None or family != "edf" or motor.integration_mode != "podded":
                raise ValueError(
                    "L’injection de propulsion prend en charge les fiches EDF en nacelle (motor.family = edf)."
                )
            data["jet"].update(enabled=True, subtype="edf", fuel_mass_kg=0.0)
            data["propeller"]["enabled"] = False
            data["propulsion"]["mode"] = "jet"
        for target, value in values.items():
            section, field = target.split(".", 1)
            if section == "bounds":
                low, high, _, frozen = self.job.bounds_for(field)
                margin = abs(value) * self.adjustments["bounds"].value / 100
                if frozen:
                    raise ValueError(f"{field} est figée dans le projet.")
                if margin:
                    low, high = max(low, value - margin), min(high, value + margin)
                data["bounds"][field] = [low, high, value, False]
            else:
                data[section][field] = value
        if data["jet"]["enabled"] and data["jet"]["subtype"] == "edf":
            jet = data["jet"]
            for control, key, conversion in (
                ("x", "x_offset_m", 0.001),
                ("z", "z_offset_m", 0.001),
                ("pitch", "thrust_tilt_deg", 1.0),
            ):
                value = self.adjustments[control].value
                if value:
                    jet[key] = value * conversion
            for key in ("inlet_diameter_m", "exhaust_diameter_m", "nacelle_length_m"):
                if f"jet.{key}" in values:
                    jet[key] *= self.adjustments["scale"].value
        if self.continuity.currentIndex() and data["tail"]["afterbody"] is not None:
            data["tail"]["afterbody"]["profile_law"] = (
                "cosine_c1" if self.continuity.currentIndex() == 1 else "quintic_c2_controlled"
            )
        return JobConfig.from_dict(data)

    def refresh(self) -> None:
        """Revalidate all rows and refresh or remove the speculative 3D preview."""
        if self._busy:
            return
        self._busy = True
        try:
            values, issues = self._mapping_values()
            diagnostics = physical_diagnostics(self.spec) if self.spec is not None else []
            issues.extend(f"{d.severity} · {d.message}" for d in diagnostics)
            blocked = any(d.severity == "ERROR" for d in diagnostics)
            candidate = None
            hardware = self.spec is not None and self.spec.kind == "hardware"
            if values or hardware:
                try:
                    candidate = self._candidate(values)
                    if hardware:
                        issues.append(f"Masse de l’inventaire : {candidate.mass_breakdown.fixed_mass_kg():.3f} kg")
                except (TypeError, ValueError, AssertionError) as exc:
                    issues.append(str(exc))
                    blocked = True
            unsupported_pose = not hardware and any(self.adjustments[key].value for key in ("y", "roll", "yaw"))
            if unsupported_pose:
                issues.append(
                    "Y, Roll et Yaw sont disponibles en aperçu. Ramener ces valeurs à zéro avant l’injection."
                )
            bad_rows = any(self._cell(row, 4).text() == "Erreur" for row in range(self.mapping_table.rowCount()))
            self.apply_button.setEnabled(
                candidate is not None
                and not blocked
                and not bad_rows
                and not unsupported_pose
                and self.spec is not None
                and not self.spec.draft
            )
            self._prepared_job = candidate if self.apply_button.isEnabled() else None
            self.diagnostic_log.setPlainText("\n".join(issues))
            if (
                not hardware and self.ghost_checkbox.isChecked()
                and candidate is not None and candidate.active_propulsion_mode == "jet"
            ):
                self._preview_ghost(candidate, blocked or bad_rows or bool(diagnostics))
            else:
                self.ghostPreviewToggled.emit(False, None)
        finally:
            self._busy = False

    def _preview_ghost(self, candidate: JobConfig, warning: bool) -> None:
        """Build the same nacelle surface used by the Studio and apply preview-only pose."""
        try:
            wing = planform(decode(candidate.start(), candidate.param_mode, candidate.mission))
            mesh = build_jet_preview_mesh(candidate.jet, float(wing.x_le[0] + wing.c[0]), tail=candidate.tail)
            pivot = mesh.center
            mesh.rotate_x(self.adjustments["roll"].value, point=pivot, inplace=True)
            mesh.rotate_z(self.adjustments["yaw"].value, point=pivot, inplace=True)
            mesh.translate((0.0, self.adjustments["y"].value / 1000, 0.0), inplace=True)
            if self.remesh.isChecked():
                mesh = mesh.triangulate().clean(tolerance=self.adjustments["tolerance"].value / 1000, absolute=True)
            self.ghostPreviewToggled.emit(True, {"mesh": mesh, "warning": warning})
        except (RuntimeError, ValueError, TypeError) as exc:
            self.ghostPreviewToggled.emit(False, None)
            self.diagnostic_log.appendPlainText(f"Aperçu 3D · {exc}")

    def apply_candidate(self) -> None:
        """Dispatch a serializable and already validated candidate."""
        self.refresh()
        if self._prepared_job is not None:
            self.datasheetApplied.emit(self._prepared_job.to_dict())

    def _refresh_plot(self) -> None:
        """Plot source series and a normalized airfoil outline when available."""
        self.plot.clear()
        if self.spec is None:
            return
        mode = self.plot_mode.currentIndex()
        self.plot.getViewBox().setAspectLocked(mode == 4)
        if mode == 4:
            if self.spec.airfoil is not None:
                x, y = zip(*self.spec.airfoil.coordinates, strict=True)
                self.plot.setLabel("bottom", "x/c")
                self.plot.setLabel("left", "z/c")
                self.plot.plot(x, y, pen="#70A8E8")
            return
        if mode == 3:
            pairs = [(point.current_a, point.thrust_n) for point in self.spec.performance]
            labels = ("Courant (A)", "Poussée (N)")
            if not any(x is not None and y is not None for x, y in pairs):
                pairs = [
                    (point.speed_ms, point.model_extra.get("tsfc_kg_per_n_h") if point.model_extra else None)
                    for point in self.spec.performance
                ]
                labels = ("Vitesse (m/s)", "TSFC (kg/N/h)")
        elif mode == 2:
            pairs = [(point.advance_ratio, point.efficiency) for point in self.spec.performance]
            labels = ("J", "η")
        elif mode == 1:
            from droneopt.aero import isa_speed_of_sound

            speed_of_sound = isa_speed_of_sound(self.job.mission.altitude_m)
            pairs = [
                (point.speed_ms / speed_of_sound if point.speed_ms is not None else None, point.thrust_n)
                for point in self.spec.performance
            ]
            labels = ("Mach", "Poussée (N)")
        else:
            pairs = [(point.speed_ms, point.thrust_n) for point in self.spec.performance]
            labels = ("Vitesse (m/s)", "Poussée (N)")
        self.plot.setLabel("bottom", labels[0])
        self.plot.setLabel("left", labels[1])
        valid = [(x, y) for x, y in pairs if isinstance(x, (int, float)) and isinstance(y, (int, float))]
        if valid:
            x, y = zip(*valid, strict=True)
            self.plot.plot(x, y, pen="#70A8E8", symbol="o", symbolSize=4)

    def choose_profile(self) -> None:
        """Open a profile chosen through the native dialog."""
        name, _ = QFileDialog.getOpenFileName(self, "Charger un profil", "", MAPPING_FILTER)
        if name:
            try:
                self.load_profile(Path(name))
            except (OSError, ValueError, TypeError) as exc:
                self.diagnostic_log.setPlainText(str(exc))

    def save_profile_as(self) -> None:
        """Save the current mapping rules independently of source magnitudes."""
        name, _ = QFileDialog.getSaveFileName(self, "Sauver le profil", "", MAPPING_FILTER)
        if name:
            path = Path(name if name.endswith(".mapping.json") else name + ".mapping.json")
            try:
                self.save_profile(path)
            except OSError as exc:
                self.diagnostic_log.setPlainText(str(exc))

    def save_profile(self, path: Path) -> None:
        """Serialize target, original unit, multiplier and lock for each row."""
        rules = {}
        for row in range(self.mapping_table.rowCount()):
            source, target, unit = (self._cell(row, col) for col in range(3))
            rules[source.text()] = {
                "target": target.text(),
                "unit": unit.text(),
                "scale": source.data(Qt.ItemDataRole.UserRole)[1],
                "locked": source.checkState() == Qt.CheckState.Checked,
            }
        path.write_text(
            json.dumps({"schema_version": "1.0", "rows": rules}, indent=2, ensure_ascii=False), encoding="utf-8"
        )

    def load_profile(self, path: Path) -> None:
        """Validate a complete profile then apply matching source rules."""
        profile = json.loads(path.read_text(encoding="utf-8"))
        if (
            not isinstance(profile, dict)
            or profile.get("schema_version") != "1.0"
            or not isinstance(profile.get("rows"), dict)
        ):
            raise ValueError("Profil de mapping invalide.")
        rules = profile["rows"]
        for rule in rules.values():
            if (
                not isinstance(rule, dict)
                or not isinstance(rule.get("target"), str)
                or not isinstance(rule.get("unit"), str)
                or type(rule.get("scale")) not in (int, float)
                or not math.isfinite(rule["scale"])
                or not isinstance(rule.get("locked"), bool)
            ):
                raise ValueError("Règle de mapping invalide.")
        self._profile_rules = rules
        self._busy = True
        try:
            self._apply_profile_rows(rules)
        finally:
            self._busy = False
        self._select_scale(self.mapping_table.currentRow())
        self.refresh()

    def _apply_profile_rows(self, rules: dict[str, Any]) -> None:
        """Apply validated rules while callers hold the UI refresh guard."""
        for field, rule in rules.items():
            if (row := self.row_for_source(field)) >= 0:
                source, target, unit = (self._cell(row, col) for col in range(3))
                magnitude, _ = source.data(Qt.ItemDataRole.UserRole)
                target.setText(rule["target"])
                unit.setText(rule["unit"])
                source.setData(Qt.ItemDataRole.UserRole, (magnitude, rule["scale"]))
                source.setCheckState(Qt.CheckState.Checked if rule["locked"] else Qt.CheckState.Unchecked)
