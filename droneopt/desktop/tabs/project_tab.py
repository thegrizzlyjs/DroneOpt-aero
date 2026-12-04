"""Onglet 1 : Paramètres du Drone, Mission, Bilan de Centrage et Aperçu 3D Temps Réel."""
from __future__ import annotations

import copy
import time
from collections.abc import Mapping
from typing import Any

import numpy as np
import pyvista as pv
from PySide6.QtCore import Qt, QTimer, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFormLayout,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QSlider,
    QSpinBox,
    QSplitter,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import (
    FinConfig,
    JobConfig,
    PropellerConfig,
    decode,
    planform,
)
from droneopt.desktop.viewport_3d import AerodynamicViewport3D
from droneopt.service import (
    build_fast_aircraft_preview_mesh,
    compute_mass_and_cg,
    evaluate_start_design,
)


class CollapsibleSection(QFrame):
    """Accordion section widget with a toggle header button and collapsible body."""

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        """Build the collapsible container and expose its inner QFormLayout."""
        super().__init__(parent)
        self.setProperty("card", True)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 6, 8, 8)
        root.setSpacing(6)

        self._title = str(title)
        self.toggle_btn = QPushButton(self)
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(bool(expanded))
        self.toggle_btn.setStyleSheet("text-align: left; font-weight: 700;")
        self.toggle_btn.toggled.connect(self._on_toggled)
        root.addWidget(self.toggle_btn)

        self.body = QWidget(self)
        self.form = QFormLayout(self.body)
        self.form.setContentsMargins(6, 4, 6, 4)
        self.form.setSpacing(6)
        root.addWidget(self.body)

        self._on_toggled(bool(expanded))

    def _on_toggled(self, checked: bool) -> None:
        """Show or hide section contents and update chevron indicator."""
        arrow = "▼" if checked else "▶"
        self.toggle_btn.setText(f"{arrow}  {self._title}")
        self.body.setVisible(bool(checked))


class ProjectTab(QWidget):
    """Tab 1 featuring accordion drone/propeller controls, live CG balance, and <50 ms 3D preview."""

    sig_geometry_changed = Signal(object)
    geometry_changed = sig_geometry_changed

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the horizontal splitter layout with controls on left and PyVista viewport on right."""
        super().__init__(parent)
        self.setObjectName("ProjectTab")

        self._job: JobConfig = JobConfig()
        self._syncing: bool = False
        self._last_x_np_m: float | None = None
        self.last_rebuild_ms: float = 0.0
        self.mass_summary: dict[str, float] = {}

        # Optional deferred VLM refresh after rapid slider interaction
        self._vlm_debounce = QTimer(self)
        self._vlm_debounce.setSingleShot(True)
        self._vlm_debounce.setInterval(180)
        self._vlm_debounce.timeout.connect(self._recompute_vlm_metrics)

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(6)

        self.splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.splitter.setObjectName("ProjectSplitter")

        # -- Panneau Gauche : Paramètres Accordéon + Bilan Massique ------ #
        left_panel = QWidget(self.splitter)
        left_layout = QVBoxLayout(left_panel)
        left_layout.setContentsMargins(4, 4, 4, 4)
        left_layout.setSpacing(8)

        scroll = QScrollArea(left_panel)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        scroll_body = QWidget(scroll)
        acc_layout = QVBoxLayout(scroll_body)
        acc_layout.setContentsMargins(2, 2, 2, 2)
        acc_layout.setSpacing(8)

        # 1) Mission & Atmosphère
        self.sec_mission = CollapsibleSection("Mission & Atmosphère", expanded=True, parent=scroll_body)
        self.spin_velocity = QDoubleSpinBox(self.sec_mission.body)
        self.spin_velocity.setRange(5.0, 60.0)
        self.spin_velocity.setDecimals(1)
        self.spin_velocity.setSuffix(" m/s")
        self.spin_altitude = QDoubleSpinBox(self.sec_mission.body)
        self.spin_altitude.setRange(0.0, 10000.0)
        self.spin_altitude.setDecimals(0)
        self.spin_altitude.setSuffix(" m")
        self.spin_payload_mass = QDoubleSpinBox(self.sec_mission.body)
        self.spin_payload_mass.setRange(0.2, 25.0)
        self.spin_payload_mass.setSingleStep(0.05)
        self.spin_payload_mass.setDecimals(3)
        self.spin_payload_mass.setSuffix(" kg")
        self.sec_mission.form.addRow("Vitesse de vol V∞ :", self.spin_velocity)
        self.sec_mission.form.addRow("Altitude h :", self.spin_altitude)
        self.sec_mission.form.addRow("Masse utile / fixe :", self.spin_payload_mass)
        acc_layout.addWidget(self.sec_mission)

        # 2) Géométrie Aile
        self.sec_wing = CollapsibleSection("Géométrie Aile (B-Splines)", expanded=True, parent=scroll_body)
        self.spin_span = QDoubleSpinBox(self.sec_wing.body)
        self.spin_span.setRange(0.6, 3.5)
        self.spin_span.setSingleStep(0.05)
        self.spin_span.setDecimals(3)
        self.spin_span.setSuffix(" m")
        self.slider_span = QSlider(Qt.Orientation.Horizontal, self.sec_wing.body)
        self.slider_span.setRange(600, 3500)
        span_row = QHBoxLayout()
        span_row.addWidget(self.slider_span, stretch=1)
        span_row.addWidget(self.spin_span)

        self.spin_root_chord = QDoubleSpinBox(self.sec_wing.body)
        self.spin_root_chord.setRange(0.15, 0.80)
        self.spin_root_chord.setSingleStep(0.01)
        self.spin_root_chord.setDecimals(3)
        self.spin_root_chord.setSuffix(" m")

        self.spin_sweep = QDoubleSpinBox(self.sec_wing.body)
        self.spin_sweep.setRange(0.0, 50.0)
        self.spin_sweep.setSingleStep(1.0)
        self.spin_sweep.setDecimals(1)
        self.spin_sweep.setSuffix(" °")
        self.slider_sweep = QSlider(Qt.Orientation.Horizontal, self.sec_wing.body)
        self.slider_sweep.setRange(0, 500)
        sweep_row = QHBoxLayout()
        sweep_row.addWidget(self.slider_sweep, stretch=1)
        sweep_row.addWidget(self.spin_sweep)

        self.spin_taper = QDoubleSpinBox(self.sec_wing.body)
        self.spin_taper.setRange(0.18, 1.0)
        self.spin_taper.setSingleStep(0.02)
        self.spin_taper.setDecimals(3)
        self.slider_taper = QSlider(Qt.Orientation.Horizontal, self.sec_wing.body)
        self.slider_taper.setRange(180, 1000)
        taper_row = QHBoxLayout()
        taper_row.addWidget(self.slider_taper, stretch=1)
        taper_row.addWidget(self.spin_taper)

        self.spin_camber = QDoubleSpinBox(self.sec_wing.body)
        self.spin_camber.setRange(0.0, 6.0)
        self.spin_camber.setSingleStep(0.1)
        self.spin_camber.setSuffix(" %")
        self.spin_reflex = QDoubleSpinBox(self.sec_wing.body)
        self.spin_reflex.setRange(0.0, 4.0)
        self.spin_reflex.setSingleStep(0.05)
        self.spin_reflex.setSuffix(" %")
        self.spin_twist_tip = QDoubleSpinBox(self.sec_wing.body)
        self.spin_twist_tip.setRange(-10.0, 5.0)
        self.spin_twist_tip.setSingleStep(0.25)
        self.spin_twist_tip.setSuffix(" °")
        self.chk_winglets = QCheckBox("Winglets d'extrémité", self.sec_wing.body)

        self.sec_wing.form.addRow("Envergure b :", span_row)
        self.sec_wing.form.addRow("Corde racine c0 :", self.spin_root_chord)
        self.sec_wing.form.addRow("Flèche Λ :", sweep_row)
        self.sec_wing.form.addRow("Effilement λ :", taper_row)
        self.sec_wing.form.addRow("Cambrure :", self.spin_camber)
        self.sec_wing.form.addRow("Reflex :", self.spin_reflex)
        self.sec_wing.form.addRow("Vrillage bout d'aile :", self.spin_twist_tip)
        self.sec_wing.form.addRow(self.chk_winglets)
        acc_layout.addWidget(self.sec_wing)

        # 3) Configuration Dérives (FinConfig)
        self.sec_fins = CollapsibleSection("Configuration Dérives (FinConfig)", expanded=True, parent=scroll_body)
        self.combo_fin_mode = QComboBox(self.sec_fins.body)
        self.combo_fin_mode.setObjectName("FinModeCombo")
        self.combo_fin_mode.addItems(["Aucune", "Centrale", "Doubles dérives en bout d'aile"])
        self.spin_fin_height = QDoubleSpinBox(self.sec_fins.body)
        self.spin_fin_height.setRange(0.05, 0.60)
        self.spin_fin_height.setSingleStep(0.01)
        self.spin_fin_height.setSuffix(" m")
        self.combo_fin_airfoil = QComboBox(self.sec_fins.body)
        self.combo_fin_airfoil.addItems(["naca0009", "naca0012", "naca0006"])
        self.sec_fins.form.addRow("Disposition :", self.combo_fin_mode)
        self.sec_fins.form.addRow("Hauteur de dérive :", self.spin_fin_height)
        self.sec_fins.form.addRow("Profil NACA symétrique :", self.combo_fin_airfoil)
        acc_layout.addWidget(self.sec_fins)

        # 4) Configuration Hélice Arrière (PropellerConfig)
        self.sec_prop = CollapsibleSection(
            "Configuration Hélice Arrière (PropellerConfig)",
            expanded=True,
            parent=scroll_body,
        )
        self.chk_propeller_enabled = QCheckBox("Activer hélice propulsive arrière", self.sec_prop.body)
        self.chk_propeller_enabled.setObjectName("PropellerEnableSwitch")
        self.lbl_propeller = QLabel("Désactivée (mode planeur pur)", self.sec_prop.body)
        self.lbl_propeller.setProperty("muted", True)

        self.spin_prop_diameter = QDoubleSpinBox(self.sec_prop.body)
        self.spin_prop_diameter.setRange(0.10, 0.70)
        self.spin_prop_diameter.setSingleStep(0.01)
        self.spin_prop_diameter.setDecimals(3)
        self.spin_prop_diameter.setSuffix(" m")
        self.slider_prop_diam = QSlider(Qt.Orientation.Horizontal, self.sec_prop.body)
        self.slider_prop_diam.setRange(100, 700)
        diam_row = QHBoxLayout()
        diam_row.addWidget(self.slider_prop_diam, stretch=1)
        diam_row.addWidget(self.spin_prop_diameter)

        self.spin_prop_pitch = QDoubleSpinBox(self.sec_prop.body)
        self.spin_prop_pitch.setRange(0.05, 0.50)
        self.spin_prop_pitch.setSingleStep(0.01)
        self.spin_prop_pitch.setDecimals(4)
        self.spin_prop_pitch.setSuffix(" m")

        self.combo_prop_blades = QComboBox(self.sec_prop.body)
        self.combo_prop_blades.addItems(["2", "3", "4"])

        self.spin_prop_x_clearance = QDoubleSpinBox(self.sec_prop.body)
        self.spin_prop_x_clearance.setRange(0.015, 0.25)
        self.spin_prop_x_clearance.setSingleStep(0.005)
        self.spin_prop_x_clearance.setDecimals(3)
        self.spin_prop_x_clearance.setSuffix(" m")

        self.spin_prop_z_offset = QDoubleSpinBox(self.sec_prop.body)
        self.spin_prop_z_offset.setRange(-0.15, 0.15)
        self.spin_prop_z_offset.setSingleStep(0.005)
        self.spin_prop_z_offset.setDecimals(3)
        self.spin_prop_z_offset.setSuffix(" m")

        self.spin_motor_mass = QDoubleSpinBox(self.sec_prop.body)
        self.spin_motor_mass.setRange(0.0, 2.0)
        self.spin_motor_mass.setSingleStep(0.01)
        self.spin_motor_mass.setDecimals(3)
        self.spin_motor_mass.setSuffix(" kg")

        self.spin_esc_mass = QDoubleSpinBox(self.sec_prop.body)
        self.spin_esc_mass.setRange(0.0, 1.0)
        self.spin_esc_mass.setSingleStep(0.005)
        self.spin_esc_mass.setDecimals(3)
        self.spin_esc_mass.setSuffix(" kg")

        self.sec_prop.form.addRow(self.chk_propeller_enabled)
        self.sec_prop.form.addRow("État propulsion :", self.lbl_propeller)
        self.sec_prop.form.addRow("Diamètre hélice D :", diam_row)
        self.sec_prop.form.addRow("Pas p :", self.spin_prop_pitch)
        self.sec_prop.form.addRow("Nombre de pales :", self.combo_prop_blades)
        self.sec_prop.form.addRow("Jeu axial x_clearance :", self.spin_prop_x_clearance)
        self.sec_prop.form.addRow("Décalage vertical z_offset :", self.spin_prop_z_offset)
        self.sec_prop.form.addRow("Masse moteur brushless :", self.spin_motor_mass)
        self.sec_prop.form.addRow("Masse ESC :", self.spin_esc_mass)
        acc_layout.addWidget(self.sec_prop)

        acc_layout.addStretch(1)
        scroll.setWidget(scroll_body)
        left_layout.addWidget(scroll, stretch=1)

        # 5) Bilan de Centrage Live
        cg_card = QFrame(left_panel)
        cg_card.setProperty("card", True)
        cg_layout = QVBoxLayout(cg_card)
        cg_layout.setContentsMargins(10, 8, 10, 8)
        cg_layout.setSpacing(6)
        cg_title = QLabel("Bilan de Masse & Centrage Live", cg_card)
        cg_title.setProperty("sectionTitle", True)
        cg_layout.addWidget(cg_title)

        self.mass_table = QTableWidget(7, 2, cg_card)
        self.mass_table.setObjectName("LiveMassBalanceTable")
        self.mass_table.setHorizontalHeaderLabels(["Grandeur", "Valeur"])
        self.mass_table.verticalHeader().setVisible(False)
        self.mass_table.horizontalHeader().setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        self.mass_table.horizontalHeader().setSectionResizeMode(1, QHeaderView.ResizeMode.ResizeToContents)
        self.mass_table.setMaximumHeight(215)
        cg_layout.addWidget(self.mass_table)
        left_layout.addWidget(cg_card)

        # -- Panneau Droit : Aperçu 3D Matériel Temps Réel --------------- #
        right_panel = QFrame(self.splitter)
        right_panel.setProperty("card", True)
        right_layout = QVBoxLayout(right_panel)
        right_layout.setContentsMargins(8, 8, 8, 8)
        right_layout.setSpacing(6)

        hdr = QHBoxLayout()
        prev_title = QLabel("Aperçu 3D Temps Réel (Aile + Dérives + Hélice)", right_panel)
        prev_title.setProperty("sectionTitle", True)
        self.lbl_rebuild_perf = QLabel("Latence : — ms", right_panel)
        self.lbl_rebuild_perf.setProperty("muted", True)
        hdr.addWidget(prev_title)
        hdr.addStretch(1)
        hdr.addWidget(self.lbl_rebuild_perf)
        right_layout.addLayout(hdr)

        self.preview_viewport = AerodynamicViewport3D(right_panel)
        right_layout.addWidget(self.preview_viewport, stretch=1)

        self.splitter.addWidget(left_panel)
        self.splitter.addWidget(right_panel)
        self.splitter.setStretchFactor(0, 4)
        self.splitter.setStretchFactor(1, 6)
        root.addWidget(self.splitter)

        self._wire_signals()

    def _wire_signals(self) -> None:
        """Connect slider/spin pairs and parameter widgets to immediate reactive rebuilds."""
        # Slider <-> spinbox bi-directional binding for span, sweep, taper, prop diameter
        self.slider_span.valueChanged.connect(
            lambda v: self.spin_span.setValue(float(v) / 1000.0)
        )
        self.spin_span.valueChanged.connect(
            lambda v: self._sync_slider(self.slider_span, round(v * 1000))
        )

        self.slider_sweep.valueChanged.connect(
            lambda v: self.spin_sweep.setValue(float(v) / 10.0)
        )
        self.spin_sweep.valueChanged.connect(
            lambda v: self._sync_slider(self.slider_sweep, round(v * 10))
        )

        self.slider_taper.valueChanged.connect(
            lambda v: self.spin_taper.setValue(float(v) / 1000.0)
        )
        self.spin_taper.valueChanged.connect(
            lambda v: self._sync_slider(self.slider_taper, round(v * 1000))
        )

        self.slider_prop_diam.valueChanged.connect(
            lambda v: self.spin_prop_diameter.setValue(float(v) / 1000.0)
        )
        self.spin_prop_diameter.valueChanged.connect(
            lambda v: self._sync_slider(self.slider_prop_diam, round(v * 1000))
        )

        for sig in (
            self.spin_velocity.valueChanged,
            self.spin_altitude.valueChanged,
            self.spin_payload_mass.valueChanged,
            self.spin_span.valueChanged,
            self.spin_root_chord.valueChanged,
            self.spin_sweep.valueChanged,
            self.spin_taper.valueChanged,
            self.spin_camber.valueChanged,
            self.spin_reflex.valueChanged,
            self.spin_twist_tip.valueChanged,
            self.chk_winglets.toggled,
            self.combo_fin_mode.currentIndexChanged,
            self.spin_fin_height.valueChanged,
            self.combo_fin_airfoil.currentIndexChanged,
            self.chk_propeller_enabled.toggled,
            self.spin_prop_diameter.valueChanged,
            self.spin_prop_pitch.valueChanged,
            self.combo_prop_blades.currentIndexChanged,
            self.spin_prop_x_clearance.valueChanged,
            self.spin_prop_z_offset.valueChanged,
            self.spin_motor_mass.valueChanged,
            self.spin_esc_mass.valueChanged,
        ):
            sig.connect(self._on_user_edited)

    @staticmethod
    def _sync_slider(slider: QSlider, value: int) -> None:
        """Update paired slider without triggering recursive signals."""
        if slider.value() == value:
            return
        slider.blockSignals(True)
        slider.setValue(int(value))
        slider.blockSignals(False)

    def _on_user_edited(self) -> None:
        """Apply UI edits to JobConfig, refresh live mass/CG & <50 ms 3D preview, and emit signal."""
        if self._syncing:
            return
        self._apply_widgets_to_job()
        self._refresh_mass_balance_and_preview()
        self.sig_geometry_changed.emit(self._job)
        self._vlm_debounce.start()

    def _apply_widgets_to_job(self) -> None:
        """Serialize current UI control values into the active JobConfig instance."""
        job = copy.deepcopy(self._job)
        job.mission.v_cruise = float(self.spin_velocity.value())
        job.mission.altitude_m = float(self.spin_altitude.value())
        job.mission.fixed_mass_kg = float(self.spin_payload_mass.value())

        def _set_start(key: str, val: float) -> None:
            lo, hi, _, fr = job.bounds_for(key)
            val_clamped = float(np.clip(val, lo, hi))
            job.bounds[key] = [lo, hi, val_clamped, fr]

        _set_start("span", self.spin_span.value())
        _set_start("c0", self.spin_root_chord.value())
        if job.param_mode == "smooth":
            sw_val = float(self.spin_sweep.value())
            _set_start("sweep_inner", sw_val)
            _set_start("sweep_outer", sw_val)
            ratio = float(np.clip(self.spin_taper.value() ** 0.25, 0.65, 1.0))
            for rk in ("r1", "r2", "r3", "r4"):
                _set_start(rk, ratio)
            _set_start("tw_tip", self.spin_twist_tip.value())
        _set_start("camber", self.spin_camber.value())
        _set_start("reflex", self.spin_reflex.value())

        job.winglets.enabled = bool(self.chk_winglets.isChecked())

        fin_idx = int(self.combo_fin_mode.currentIndex())
        if fin_idx == 0:
            job.fins = FinConfig(
                enabled=False,
                height_m=float(self.spin_fin_height.value()),
                airfoil_name=self.combo_fin_airfoil.currentText(),
            )
        elif fin_idx == 1:
            job.fins = FinConfig(
                enabled=True,
                layout="central",
                span_fraction=0.0,
                height_m=float(self.spin_fin_height.value()),
                airfoil_name=self.combo_fin_airfoil.currentText(),
            )
        else:
            job.fins = FinConfig(
                enabled=True,
                layout="twin",
                span_fraction=0.75,
                height_m=float(self.spin_fin_height.value()),
                airfoil_name=self.combo_fin_airfoil.currentText(),
            )

        prop_enabled = bool(self.chk_propeller_enabled.isChecked())
        prev_prop = job.propeller
        diam = float(self.spin_prop_diameter.value())
        hub_d = min(float(prev_prop.hub_diameter_m), 0.45 * diam)
        job.propeller = PropellerConfig(
            enabled=prop_enabled,
            diameter_m=diam,
            pitch_m=float(self.spin_prop_pitch.value()),
            num_blades=int(self.combo_prop_blades.currentText()),
            hub_diameter_m=hub_d,
            spinner_length_m=float(prev_prop.spinner_length_m),
            x_clearance_m=float(self.spin_prop_x_clearance.value()),
            z_offset_m=float(self.spin_prop_z_offset.value()),
            thrust_tilt_deg=float(prev_prop.thrust_tilt_deg),
            motor_mass_kg=float(self.spin_motor_mass.value()),
            prop_mass_kg=float(prev_prop.prop_mass_kg),
            esc_mass_kg=float(self.spin_esc_mass.value()),
            ground_clearance_min_m=float(prev_prop.ground_clearance_min_m),
        )
        self._job = job
        self._update_propeller_status_label()

    def _update_propeller_status_label(self) -> None:
        """Keep self.lbl_propeller synchronized with active PropellerConfig."""
        prop = getattr(self._job, "propeller", None)
        if prop is not None and prop.enabled:
            self.lbl_propeller.setText(
                f"Activée ({prop.num_blades} pales, D={prop.diameter_m * 1e3:.0f} mm)"
            )
        else:
            self.lbl_propeller.setText("Désactivée (mode planeur pur)")

    def _refresh_mass_balance_and_preview(self) -> None:
        """Recompute mass breakdown, static margin, and 3D preview geometry (<50 ms)."""
        t0 = time.perf_counter()
        x = self._job.start()
        wing_design = decode(x, self._job.param_mode)
        pf = planform(wing_design)
        mb = compute_mass_and_cg(
            pf,
            self._job.fins,
            self._job.mission,
            propeller=self._job.propeller,
        )
        x_np_est = (
            float(self._last_x_np_m)
            if (self._last_x_np_m is not None and np.isfinite(self._last_x_np_m))
            else float(pf.x_mac_le + 0.25 * pf.mac)
        )
        sm_pct = float((x_np_est - mb.x_cg) / max(pf.mac, 1e-6) * 100.0)

        self.mass_summary = {
            "wing_mass_kg": float(mb.wing_mass),
            "propeller_mass_kg": float(mb.propeller_mass),
            "motor_mass_kg": float(mb.motor_mass),
            "esc_mass_kg": float(mb.esc_mass),
            "fin_mass_kg": float(mb.fin_mass),
            "total_mass_kg": float(mb.total_mass),
            "x_cg_m": float(mb.x_cg),
            "static_margin_pct": sm_pct,
        }

        rows = [
            ("Masse aile", f"{mb.wing_mass:.3f} kg"),
            ("Masse hélice", f"{mb.propeller_mass:.3f} kg"),
            ("Masse moteur", f"{mb.motor_mass:.3f} kg"),
            ("Masse ESC", f"{mb.esc_mass:.3f} kg"),
            ("Masse totale", f"{mb.total_mass:.3f} kg"),
            ("Position X_cg", f"{mb.x_cg * 1e3:.1f} mm"),
            ("Marge statique SM", f"{sm_pct:.2f} %"),
        ]
        for row_idx, (label, val_str) in enumerate(rows):
            item_k = QTableWidgetItem(label)
            item_v = QTableWidgetItem(val_str)
            item_k.setFlags(item_k.flags() & ~Qt.ItemFlag.ItemIsEditable)
            item_v.setFlags(item_v.flags() & ~Qt.ItemFlag.ItemIsEditable)
            self.mass_table.setItem(row_idx, 0, item_k)
            self.mass_table.setItem(row_idx, 1, item_v)

        mesh = build_fast_aircraft_preview_mesh(
            wing_design,
            mission=self._job.mission,
            winglets=self._job.winglets,
            fins=self._job.fins,
            propeller=self._job.propeller,
        )
        self.preview_viewport.load_mesh(mesh, reset_camera=True)
        cg_sphere = pv.Sphere(radius=max(0.012, 0.015 * float(pf.span)), center=(mb.x_cg, 0.0, mb.z_cg))
        if self.preview_viewport.plotter is not None:
            self.preview_viewport.plotter.add_mesh(
                cg_sphere,
                color="#EF4444",
                show_scalar_bar=False,
                name="preview_cg_marker",
            )
            self.preview_viewport.plotter.render()

        elapsed_ms = (time.perf_counter() - t0) * 1000.0
        self.last_rebuild_ms = float(elapsed_ms)
        self.lbl_rebuild_perf.setText(f"Latence 3D : {elapsed_ms:.1f} ms")

    def _recompute_vlm_metrics(self) -> None:
        """Update exact VLM neutral point after interactive slider motion settles."""
        try:
            res = evaluate_start_design(self._job)
            if res.get("valid") and np.isfinite(res.get("x_np_m", float("nan"))):
                self._last_x_np_m = float(res["x_np_m"])
                self.mass_summary["static_margin_pct"] = float(res["static_margin_pct"])
                sm_item = self.mass_table.item(6, 1)
                if sm_item is not None:
                    sm_item.setText(f"{float(res['static_margin_pct']):.2f} %")
        except Exception:  # noqa: BLE001 - keep preview resilient on extreme user slider values
            pass

    @property
    def job_config(self) -> JobConfig:
        """Return the active edited JobConfig."""
        return self._job

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Populate all ProjectTab controls from an external JobConfig preset and metrics."""
        self._syncing = True
        try:
            self._job = copy.deepcopy(job)
            if metrics and metrics.get("valid") and np.isfinite(metrics.get("x_np_m", float("nan"))):
                self._last_x_np_m = float(metrics["x_np_m"])
            else:
                self._last_x_np_m = None

            self.spin_velocity.setValue(float(job.mission.v_cruise))
            self.spin_altitude.setValue(float(job.mission.altitude_m))
            self.spin_payload_mass.setValue(float(job.mission.fixed_mass_kg))

            _, _, span_val, _ = job.bounds_for("span")
            _, _, c0_val, _ = job.bounds_for("c0")
            self.spin_span.setValue(float(span_val))
            self._sync_slider(self.slider_span, round(span_val * 1000))
            self.spin_root_chord.setValue(float(c0_val))

            if job.param_mode == "smooth":
                _, _, sw_in, _ = job.bounds_for("sweep_inner")
                _, _, r1, _ = job.bounds_for("r1")
                _, _, r2, _ = job.bounds_for("r2")
                _, _, r3, _ = job.bounds_for("r3")
                _, _, r4, _ = job.bounds_for("r4")
                _, _, tw_tip, _ = job.bounds_for("tw_tip")
                lam = float(r1 * r2 * r3 * r4)
                self.spin_sweep.setValue(float(sw_in))
                self._sync_slider(self.slider_sweep, round(sw_in * 10))
                self.spin_taper.setValue(lam)
                self._sync_slider(self.slider_taper, round(lam * 1000))
                self.spin_twist_tip.setValue(float(tw_tip))

            _, _, camber_val, _ = job.bounds_for("camber")
            _, _, reflex_val, _ = job.bounds_for("reflex")
            self.spin_camber.setValue(float(camber_val))
            self.spin_reflex.setValue(float(reflex_val))
            self.chk_winglets.setChecked(bool(job.winglets.enabled))

            if not job.fins.enabled:
                self.combo_fin_mode.setCurrentIndex(0)
            elif job.fins.layout == "central":
                self.combo_fin_mode.setCurrentIndex(1)
            else:
                self.combo_fin_mode.setCurrentIndex(2)
            self.spin_fin_height.setValue(float(job.fins.height_m))
            if self.combo_fin_airfoil.findText(job.fins.airfoil_name) >= 0:
                self.combo_fin_airfoil.setCurrentText(job.fins.airfoil_name)

            prop = getattr(job, "propeller", None)
            if prop is not None:
                self.chk_propeller_enabled.setChecked(bool(prop.enabled))
                self.spin_prop_diameter.setValue(float(prop.diameter_m))
                self._sync_slider(self.slider_prop_diam, round(prop.diameter_m * 1000))
                self.spin_prop_pitch.setValue(float(prop.pitch_m))
                self.combo_prop_blades.setCurrentText(str(prop.num_blades))
                self.spin_prop_x_clearance.setValue(float(prop.x_clearance_m))
                self.spin_prop_z_offset.setValue(float(prop.z_offset_m))
                self.spin_motor_mass.setValue(float(prop.motor_mass_kg))
                self.spin_esc_mass.setValue(float(prop.esc_mass_kg))

            self._update_propeller_status_label()
        finally:
            self._syncing = False

        self._refresh_mass_balance_and_preview()

    def close_resources(self) -> None:
        """Stop timers and release the embedded 3D preview plotter cleanly."""
        if self._vlm_debounce.isActive():
            self._vlm_debounce.stop()
        self.preview_viewport.close_plotter()
