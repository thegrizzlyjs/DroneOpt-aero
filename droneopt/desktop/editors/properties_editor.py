"""Éditeur de Propriétés à onglets verticaux style Blender 4.x pour DroneOpt Studio."""
from __future__ import annotations

import copy
import math
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Signal
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QHBoxLayout,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedLayout,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import (
    FinConfig,
    JobConfig,
    PropellerConfig,
    WingletConfig,
    decode,
    planform,
)
from droneopt.desktop.theme_blender import blender_icon
from droneopt.desktop.widgets import BlenderDragSlider, CollapsibleSection
from droneopt.service import compute_mass_and_cg

from .outliner_editor import OutlinerEditor

PROPERTIES_TABS_SPEC: tuple[tuple[str, str, str], ...] = (
    ("mission", "Mission & Atmosphère", "fa5s.globe"),
    ("wing", "Géométrie Aile", "fa5s.fighter-jet"),
    ("appendages", "Appendages", "fa5s.layer-group"),
    ("propulsion", "Propulsion Arrière", "fa5s.fan"),
    ("structure", "Structure & Centrage", "fa5s.balance-scale"),
    ("solvers", "Solveurs & Simulation", "fa5s.cogs"),
)


def _isa_atmosphere(altitude_m: float) -> tuple[float, float]:
    """Compute ISA temperature (°C) and air density (kg/m³) at altitude_m."""
    h = max(0.0, min(11000.0, float(altitude_m)))
    t_kelvin = 288.15 - 0.0065 * h
    rho = 1.225 * (t_kelvin / 288.15) ** 4.25588
    return (t_kelvin - 273.15, rho)


class PropertiesEditor(QFrame):
    """Blender 4.x Properties Editor with a 34 px vertical icon rail and DragSliders."""

    jobChanged = Signal(object)
    sig_geometry_changed = jobChanged
    parameterChanged = Signal(str, float)
    tabChanged = Signal(int, str)
    evaluateVlmRequested = Signal()
    runOptimizationRequested = Signal()
    runCfdAuditRequested = Signal()

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the 34 px vertical icon rail and 6 stacked property pages."""
        super().__init__(parent)
        self.setObjectName("PropertiesEditor")
        self.setProperty("blenderEditor", True)

        self._job: JobConfig = copy.deepcopy(job) if job is not None else JobConfig()
        self._syncing: bool = False
        self.sliders: dict[str, BlenderDragSlider] = {}
        self.tab_buttons: dict[str, QPushButton] = {}
        self.tab_button_list: list[QPushButton] = []
        self._tab_keys: list[str] = [spec[0] for spec in PROPERTIES_TABS_SPEC]

        root = QHBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Colonne verticale d'onglets d'icônes 34 px (bordure gauche)
        self.tab_rail = QFrame(self)
        self.tab_rail.setObjectName("PropertiesVerticalTabRail")
        self.tab_rail.setFixedWidth(34)
        self.tab_rail.setStyleSheet(
            "QFrame#PropertiesVerticalTabRail {"
            " background-color: #242424;"
            " border-right: 1px solid #222222;"
            "}"
        )
        rail_layout = QVBoxLayout(self.tab_rail)
        rail_layout.setContentsMargins(3, 6, 3, 6)
        rail_layout.setSpacing(4)

        self.tab_group = QButtonGroup(self)
        self.tab_group.setExclusive(True)

        for idx, (tab_key, tab_title, icon_name) in enumerate(PROPERTIES_TABS_SPEC):
            btn = QPushButton(self.tab_rail)
            btn.setObjectName(f"PropTabBtn_{tab_key}")
            btn.setCheckable(True)
            btn.setFixedSize(28, 28)
            btn.setToolTip(tab_title)
            icon = blender_icon(icon_name, "#E6E6E6")
            if not icon.isNull():
                btn.setIcon(icon)
                btn.setIconSize(QSize(14, 14))
            else:
                btn.setText(tab_title[:1])
            btn.setStyleSheet(
                "QPushButton { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; padding: 0px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _checked=False, i=idx: self.set_active_tab(i))
            self.tab_group.addButton(btn, idx)
            rail_layout.addWidget(btn)
            self.tab_buttons[tab_key] = btn
            self.tab_button_list.append(btn)

        rail_layout.addStretch(1)
        root.addWidget(self.tab_rail)

        # Zone de pages empilées (QStackedLayout)
        right_pane = QWidget(self)
        right_vbox = QVBoxLayout(right_pane)
        right_vbox.setContentsMargins(0, 0, 0, 0)
        right_vbox.setSpacing(0)

        self.page_header = QFrame(right_pane)
        self.page_header.setFixedHeight(24)
        self.page_header.setStyleSheet(
            "background-color: #242424; border-bottom: 1px solid #222222;"
        )
        ph_layout = QHBoxLayout(self.page_header)
        ph_layout.setContentsMargins(8, 0, 8, 0)
        self.lbl_page_title = QLabel(PROPERTIES_TABS_SPEC[0][1], self.page_header)
        self.lbl_page_title.setStyleSheet("color: #E6E6E6; font-size: 11px; font-weight: 700;")
        ph_layout.addWidget(self.lbl_page_title)
        right_vbox.addWidget(self.page_header)

        self.stack_host = QWidget(right_pane)
        self.stacked_layout = QStackedLayout(self.stack_host)
        self.stacked_layout.setContentsMargins(0, 0, 0, 0)
        right_vbox.addWidget(self.stack_host, stretch=1)
        root.addWidget(right_pane, stretch=1)

        self._build_pages()
        self.set_active_tab(0)
        self.set_job_config(self._job)

    def _make_slider(
        self,
        key: str,
        label: str,
        value: float,
        min_val: float,
        max_val: float,
        step: float,
        unit: str = "",
        *,
        parent: QWidget | None = None,
        decimals: int | None = None,
    ) -> BlenderDragSlider:
        slider = BlenderDragSlider(
            label,
            value,
            min_val,
            max_val,
            step=step,
            unit=unit,
            parent=parent,
            decimals=decimals,
        )
        slider.setObjectName(f"PropSlider_{key}")
        slider.valueChanged.connect(lambda val, k=key: self._on_slider_edited(k, val))
        self.sliders[key] = slider
        return slider

    @staticmethod
    def _wrap_scroll_page(sections: list[QWidget], parent: QWidget) -> QScrollArea:
        scroll = QScrollArea(parent)
        scroll.setWidgetResizable(True)
        scroll.setFrameShape(QFrame.Shape.NoFrame)
        body = QWidget(scroll)
        layout = QVBoxLayout(body)
        layout.setContentsMargins(6, 6, 6, 6)
        layout.setSpacing(6)
        for sec in sections:
            layout.addWidget(sec)
        layout.addStretch(1)
        scroll.setWidget(body)
        return scroll

    def _build_pages(self) -> None:
        # 1. Mission & Atmosphère
        sec_flight = CollapsibleSection("Conditions de Vol & ISA", expanded=True)
        sec_flight.add_widget(self._make_slider("v_cruise", "Vitesse V∞", 16.0, 5.0, 60.0, 0.5, "m/s"))
        sec_flight.add_widget(self._make_slider("altitude_m", "Altitude", 100.0, 0.0, 10000.0, 25.0, "m", decimals=0))
        sec_flight.add_widget(self._make_slider("fixed_mass_kg", "Masse utile", 1.35, 0.20, 25.0, 0.05, "kg"))
        self.lbl_isa_info = QLabel("ISA : 14.3 °C | ρ = 1.213 kg/m³")
        self.lbl_isa_info.setProperty("muted", True)
        self.lbl_isa_info.setStyleSheet("color: #9E9E9E; font-size: 11px; padding: 2px 4px;")
        sec_flight.add_widget(self.lbl_isa_info)

        sec_energy = CollapsibleSection("Chaîne Énergétique", expanded=True)
        sec_energy.add_widget(self._make_slider("battery_wh", "Batterie", 60.0, 10.0, 500.0, 5.0, "Wh", decimals=0))
        sec_energy.add_widget(self._make_slider("p_max_elec_w", "Puissance max", 250.0, 30.0, 2000.0, 10.0, "W", decimals=0))
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_flight, sec_energy], self.stack_host))

        # 2. Géométrie Aile
        sec_planform = CollapsibleSection("Plan de Forme Aile", expanded=True)
        sec_planform.add_widget(self._make_slider("span", "Envergure", 1.60, 0.60, 3.50, 0.02, "m"))
        sec_planform.add_widget(self._make_slider("c0", "Corde racine", 0.36, 0.15, 0.80, 0.01, "m"))
        sec_planform.add_widget(self._make_slider("sweep", "Flèche", 24.0, 0.0, 50.0, 0.5, "°"))
        sec_planform.add_widget(self._make_slider("taper", "Effilement", 0.35, 0.18, 1.00, 0.02, ""))

        sec_airfoil = CollapsibleSection("Profils & Vrillage", expanded=True)
        sec_airfoil.add_widget(self._make_slider("tw_tip", "Vrillage bout", -3.5, -10.0, 5.0, 0.25, "°"))
        sec_airfoil.add_widget(self._make_slider("camber", "Cambrure", 1.50, 0.0, 6.0, 0.10, "%"))
        sec_airfoil.add_widget(self._make_slider("reflex", "Reflex", 1.00, 0.0, 4.0, 0.05, "%"))
        self.combo_wing_profile = QComboBox()
        self.combo_wing_profile.addItems(["MH 60 (Réf. Reflex)", "PW 51", "HS 522"])
        sec_airfoil.add_widget(self.combo_wing_profile)
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_planform, sec_airfoil], self.stack_host))

        # 3. Appendages (Winglets & FinConfig)
        self.sec_winglets = CollapsibleSection(
            "Winglets (WingletConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.sec_winglets.add_widget(self._make_slider("winglet_height", "Hauteur", 0.08, 0.04, 0.15, 0.005, "m", decimals=3))
        self.sec_winglets.add_widget(self._make_slider("winglet_cant", "Cant", 80.0, 75.0, 90.0, 0.5, "°"))
        self.sec_winglets.add_widget(self._make_slider("winglet_taper", "Effilement", 0.75, 0.50, 1.00, 0.02, ""))
        self.sec_winglets.add_widget(self._make_slider("winglet_toe_in", "Toe-in", 10.0, 0.0, 10.0, 0.5, "°"))
        self.sec_winglets.enableToggled.connect(lambda _v: self._on_control_edited())

        self.sec_fins = CollapsibleSection(
            "Dérives & Empennages (FinConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.combo_fin_layout = QComboBox()
        self.combo_fin_layout.addItems(["central", "twin"])
        self.combo_fin_layout.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_fins.add_widget(self.combo_fin_layout)
        self.sec_fins.add_widget(self._make_slider("fin_height", "Hauteur dérive", 0.15, 0.05, 0.60, 0.01, "m"))
        self.sec_fins.add_widget(self._make_slider("fin_chord", "Corde base", 0.12, 0.04, 0.40, 0.01, "m"))
        self.sec_fins.add_widget(self._make_slider("fin_span_frac", "Pos. envergure", 0.0, 0.0, 1.0, 0.05, ""))
        self.sec_fins.add_widget(self._make_slider("fin_sweep", "Flèche dérive", 25.0, 0.0, 60.0, 1.0, "°"))
        self.combo_fin_airfoil = QComboBox()
        self.combo_fin_airfoil.addItems(["naca0009", "naca0012", "naca0006"])
        self.combo_fin_airfoil.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_fins.add_widget(self.combo_fin_airfoil)
        self.sec_fins.enableToggled.connect(lambda _v: self._on_control_edited())
        self.stacked_layout.addWidget(self._wrap_scroll_page([self.sec_winglets, self.sec_fins], self.stack_host))

        # 4. Propulsion Arrière (PropellerConfig)
        self.sec_prop = CollapsibleSection(
            "Hélice Pusher (PropellerConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.sec_prop.add_widget(self._make_slider("prop_diameter", "Diamètre D", 0.254, 0.10, 0.70, 0.005, "m", decimals=3))
        self.sec_prop.add_widget(self._make_slider("prop_pitch", "Pas p", 0.1524, 0.05, 0.50, 0.005, "m", decimals=3))
        self.combo_prop_blades = QComboBox()
        self.combo_prop_blades.addItems(["2", "3", "4"])
        self.combo_prop_blades.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_prop.add_widget(self.combo_prop_blades)
        self.sec_prop.add_widget(self._make_slider("prop_x_clearance", "Garde BF", 0.030, 0.015, 0.25, 0.005, "m", decimals=3))
        self.sec_prop.add_widget(self._make_slider("prop_z_offset", "Décalage Z", 0.000, -0.15, 0.15, 0.005, "m", decimals=3))
        self.sec_prop.add_widget(self._make_slider("prop_tilt", "Calage poussée", 0.0, -15.0, 15.0, 0.5, "°"))
        self.sec_prop.add_widget(self._make_slider("motor_mass", "Masse moteur", 0.120, 0.0, 2.0, 0.01, "kg", decimals=3))
        self.sec_prop.add_widget(self._make_slider("esc_mass", "Masse ESC", 0.035, 0.0, 1.0, 0.005, "kg", decimals=3))
        self.sec_prop.enableToggled.connect(lambda _v: self._on_control_edited())
        self.stacked_layout.addWidget(self._wrap_scroll_page([self.sec_prop], self.stack_host))

        # 5. Structure & Centrage
        sec_struct = CollapsibleSection("Matériaux & Longerons Carbone", expanded=True)
        sec_struct.add_widget(self._make_slider("skin_density", "Densité peau", 0.654, 0.15, 3.00, 0.02, "kg/m²", decimals=3))
        sec_struct.add_widget(self._make_slider("load_factor", "Facteur charge n", 5.0, 1.5, 12.0, 0.5, "g"))
        sec_struct.add_widget(self._make_slider("max_deflection", "Flèche max", 0.10, 0.02, 0.25, 0.01, "b/2"))

        sec_cg = CollapsibleSection("Répartition des Masses & Marge Statique", expanded=True)
        sec_cg.add_widget(self._make_slider("battery_x", "Batterie X", 0.055, 0.05, 0.25, 0.005, "m", decimals=3))
        self.lbl_total_mass = QLabel("Masse totale : — kg")
        self.lbl_xcg = QLabel("Centre de gravité X_cg : — mm")
        self.lbl_static_margin = QLabel("Marge statique SM : — %")
        for lbl in (self.lbl_total_mass, self.lbl_xcg, self.lbl_static_margin):
            lbl.setStyleSheet("font-size: 11px; padding: 1px 4px;")
            sec_cg.add_widget(lbl)
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_struct, sec_cg], self.stack_host))

        # 6. Solveurs & Simulation
        sec_vlm = CollapsibleSection("Maillage VLM", expanded=True)
        sec_vlm.add_widget(self._make_slider("vlm_spanwise", "Panneaux envergure", 8.0, 2.0, 32.0, 1.0, "", decimals=0))
        sec_vlm.add_widget(self._make_slider("vlm_chordwise", "Panneaux corde", 6.0, 2.0, 20.0, 1.0, "", decimals=0))

        sec_nsga = CollapsibleSection("Hyperparamètres NSGA-II", expanded=True)
        sec_nsga.add_widget(self._make_slider("pop_size", "Population", 120.0, 10.0, 600.0, 4.0, "", decimals=0))
        sec_nsga.add_widget(self._make_slider("n_gen", "Générations", 150.0, 5.0, 1000.0, 5.0, "", decimals=0))

        sec_cfd = CollapsibleSection("Convergence SU2 & Garde-Fous", expanded=True)
        sec_cfd.add_widget(self._make_slider("max_cl_drop_pct", "Chute CL max", 25.0, 5.0, 80.0, 1.0, "%"))

        sec_exec = CollapsibleSection("Exécution des Solveurs", expanded=True)
        self.btn_eval_vlm = QPushButton("Évaluer Aérodynamique (VLM)", sec_exec.content_widget)
        self.btn_eval_vlm.setObjectName("PropsEvalVlmBtn")
        self.btn_eval_vlm.clicked.connect(self.evaluateVlmRequested.emit)
        self.btn_run_nsga2 = QPushButton("Lancer Optimisation NSGA-II", sec_exec.content_widget)
        self.btn_run_nsga2.setObjectName("PropsRunNsga2Btn")
        self.btn_run_nsga2.setProperty("accentActive", True)
        self.btn_run_nsga2.clicked.connect(self.runOptimizationRequested.emit)
        self.btn_run_cfd = QPushButton("Lancer Audit CFD (SU2)", sec_exec.content_widget)
        self.btn_run_cfd.setObjectName("PropsRunCfdBtn")
        self.btn_run_cfd.clicked.connect(self.runCfdAuditRequested.emit)
        sec_exec.add_widget(self.btn_eval_vlm)
        sec_exec.add_widget(self.btn_run_nsga2)
        sec_exec.add_widget(self.btn_run_cfd)
        self.stacked_layout.addWidget(
            self._wrap_scroll_page([sec_vlm, sec_nsga, sec_cfd, sec_exec], self.stack_host)
        )

    @property
    def active_tab_index(self) -> int:
        """Return currently displayed page index in stacked_layout."""
        return int(self.stacked_layout.currentIndex())

    @property
    def active_tab_key(self) -> str:
        """Return currently displayed page identifier key."""
        return self._tab_keys[self.active_tab_index]

    @property
    def job_config(self) -> JobConfig:
        """Return active JobConfig."""
        return self._job

    def set_active_tab(self, index_or_key: int | str) -> int:
        """Switch vertical icon rail and QStackedLayout to the target page."""
        if isinstance(index_or_key, int):
            idx = max(0, min(len(self._tab_keys) - 1, int(index_or_key)))
        else:
            norm = str(index_or_key).strip().lower()
            if norm not in self._tab_keys:
                raise KeyError(f"Onglet de propriétés inconnu : {index_or_key!r}")
            idx = self._tab_keys.index(norm)

        btn = self.tab_button_list[idx]
        if not btn.isChecked():
            btn.setChecked(True)
        self.stacked_layout.setCurrentIndex(idx)
        self.lbl_page_title.setText(PROPERTIES_TABS_SPEC[idx][1])
        self.tabChanged.emit(idx, self._tab_keys[idx])
        return idx

    def bind_outliner(self, outliner: OutlinerEditor) -> None:
        """Synchronize Outliner item selection with PropertiesEditor active tab."""
        outliner.contextRequested.connect(self.set_active_tab)

    def set_job_config(self, job: JobConfig) -> None:
        """Populate all DragSliders and sections silently from an external JobConfig."""
        self._syncing = True
        try:
            self._job = copy.deepcopy(job)
            self.sliders["v_cruise"].set_value_silent(job.mission.v_cruise)
            self.sliders["altitude_m"].set_value_silent(job.mission.altitude_m)
            self.sliders["fixed_mass_kg"].set_value_silent(job.mission.fixed_mass_kg)
            self.sliders["battery_wh"].set_value_silent(job.mission.battery_wh)
            self.sliders["p_max_elec_w"].set_value_silent(job.mission.p_max_elec_w)

            _, _, span_val, _ = job.bounds_for("span")
            _, _, c0_val, _ = job.bounds_for("c0")
            self.sliders["span"].set_value_silent(span_val)
            self.sliders["c0"].set_value_silent(c0_val)

            if job.param_mode == "smooth":
                _, _, sw_in, _ = job.bounds_for("sweep_inner")
                _, _, r1, _ = job.bounds_for("r1")
                _, _, r2, _ = job.bounds_for("r2")
                _, _, r3, _ = job.bounds_for("r3")
                _, _, r4, _ = job.bounds_for("r4")
                _, _, tw_tip, _ = job.bounds_for("tw_tip")
                self.sliders["sweep"].set_value_silent(sw_in)
                self.sliders["taper"].set_value_silent(r1 * r2 * r3 * r4)
                self.sliders["tw_tip"].set_value_silent(tw_tip)

            _, _, camber_val, _ = job.bounds_for("camber")
            _, _, reflex_val, _ = job.bounds_for("reflex")
            self.sliders["camber"].set_value_silent(camber_val)
            self.sliders["reflex"].set_value_silent(reflex_val)

            # Appendages
            self.sec_winglets.set_section_enabled(job.winglets.enabled)
            self.sliders["winglet_height"].set_value_silent(job.winglets.height_m)
            self.sliders["winglet_cant"].set_value_silent(job.winglets.cant_angle_deg)
            self.sliders["winglet_taper"].set_value_silent(job.winglets.taper_ratio)
            self.sliders["winglet_toe_in"].set_value_silent(job.winglets.toe_in_deg)

            self.sec_fins.set_section_enabled(job.fins.enabled)
            self.combo_fin_layout.setCurrentText(job.fins.layout)
            self.sliders["fin_height"].set_value_silent(job.fins.height_m)
            self.sliders["fin_chord"].set_value_silent(job.fins.root_chord_m)
            self.sliders["fin_span_frac"].set_value_silent(job.fins.span_fraction)
            self.sliders["fin_sweep"].set_value_silent(job.fins.sweep_deg)
            if self.combo_fin_airfoil.findText(job.fins.airfoil_name) >= 0:
                self.combo_fin_airfoil.setCurrentText(job.fins.airfoil_name)

            # Propulsion
            prop = job.propeller
            self.sec_prop.set_section_enabled(prop.enabled)
            self.sliders["prop_diameter"].set_value_silent(prop.diameter_m)
            self.sliders["prop_pitch"].set_value_silent(prop.pitch_m)
            self.combo_prop_blades.setCurrentText(str(prop.num_blades))
            self.sliders["prop_x_clearance"].set_value_silent(prop.x_clearance_m)
            self.sliders["prop_z_offset"].set_value_silent(prop.z_offset_m)
            self.sliders["prop_tilt"].set_value_silent(prop.thrust_tilt_deg)
            self.sliders["motor_mass"].set_value_silent(prop.motor_mass_kg)
            self.sliders["esc_mass"].set_value_silent(prop.esc_mass_kg)

            # Structure & Centrage
            self.sliders["skin_density"].set_value_silent(job.mission.skin_density_kg_m2)
            self.sliders["load_factor"].set_value_silent(job.mission.ultimate_load_factor)
            self.sliders["max_deflection"].set_value_silent(job.mission.max_tip_deflection)
            b_lo, b_hi = job.mass_breakdown.battery_travel_bounds_m()
            self.sliders["battery_x"].set_range(b_lo, b_hi)
            self.sliders["battery_x"].set_value_silent(job.mass_breakdown.battery.x_m)

            # Solveurs
            self.sliders["vlm_spanwise"].set_value_silent(float(job.resolution.spanwise))
            self.sliders["vlm_chordwise"].set_value_silent(float(job.resolution.chordwise))
            self.sliders["pop_size"].set_value_silent(float(job.algo.pop_size))
            self.sliders["n_gen"].set_value_silent(float(job.algo.n_gen))
            self.sliders["max_cl_drop_pct"].set_value_silent(job.cfd_criteria.max_cl_drop_pct)

            self._refresh_derived_readouts()
        finally:
            self._syncing = False

    def _on_slider_edited(self, key: str, value: float) -> None:
        if self._syncing:
            return
        self._apply_controls_to_job()
        self.parameterChanged.emit(key, float(value))
        self.jobChanged.emit(self._job)

    def _on_control_edited(self) -> None:
        if self._syncing:
            return
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _apply_controls_to_job(self) -> None:
        job = copy.deepcopy(self._job)
        job.mission.v_cruise = float(self.sliders["v_cruise"].value)
        job.mission.altitude_m = float(self.sliders["altitude_m"].value)
        job.mission.fixed_mass_kg = float(self.sliders["fixed_mass_kg"].value)
        job.mission.battery_wh = float(self.sliders["battery_wh"].value)
        job.mission.p_max_elec_w = float(self.sliders["p_max_elec_w"].value)
        job.mission.skin_density_kg_m2 = float(self.sliders["skin_density"].value)
        job.mission.ultimate_load_factor = float(self.sliders["load_factor"].value)
        job.mission.max_tip_deflection = float(self.sliders["max_deflection"].value)

        def _set_bound_start(var_key: str, val: float, *, strict_lo_hi: bool = False) -> None:
            lo, hi, _, fr = job.bounds_for(var_key)
            v = float(val)
            if strict_lo_hi:
                v = float(np.clip(v, lo, hi))
            else:
                lo = min(lo, v)
                hi = max(hi, v)
            job.bounds[var_key] = [lo, hi, v, fr]

        _set_bound_start("span", self.sliders["span"].value)
        _set_bound_start("c0", self.sliders["c0"].value)
        if job.param_mode == "smooth":
            sw_val = float(self.sliders["sweep"].value)
            _set_bound_start("sweep_inner", sw_val, strict_lo_hi=True)
            _set_bound_start("sweep_outer", sw_val, strict_lo_hi=True)
            ratio = float(np.clip(self.sliders["taper"].value ** 0.25, 0.65, 1.0))
            for rk in ("r1", "r2", "r3", "r4"):
                _set_bound_start(rk, ratio, strict_lo_hi=True)
            _set_bound_start("tw_tip", self.sliders["tw_tip"].value)
        _set_bound_start("camber", self.sliders["camber"].value)
        _set_bound_start("reflex", self.sliders["reflex"].value)

        job.winglets = WingletConfig(
            enabled=self.sec_winglets.is_section_enabled,
            height_m=float(self.sliders["winglet_height"].value),
            cant_angle_deg=float(self.sliders["winglet_cant"].value),
            taper_ratio=float(self.sliders["winglet_taper"].value),
            toe_in_deg=float(self.sliders["winglet_toe_in"].value),
        )

        fin_layout: Any = self.combo_fin_layout.currentText() or "central"
        span_frac = 0.0 if fin_layout == "central" else max(0.10, float(self.sliders["fin_span_frac"].value))
        job.fins = FinConfig(
            enabled=self.sec_fins.is_section_enabled,
            layout=fin_layout,
            span_fraction=span_frac,
            height_m=float(self.sliders["fin_height"].value),
            root_chord_m=float(self.sliders["fin_chord"].value),
            sweep_deg=float(self.sliders["fin_sweep"].value),
            airfoil_name=self.combo_fin_airfoil.currentText() or "naca0009",
        )

        prev_prop = job.propeller
        diam = float(self.sliders["prop_diameter"].value)
        hub_d = min(float(prev_prop.hub_diameter_m), 0.45 * diam)
        job.propeller = PropellerConfig(
            enabled=self.sec_prop.is_section_enabled,
            diameter_m=diam,
            pitch_m=float(self.sliders["prop_pitch"].value),
            num_blades=int(self.combo_prop_blades.currentText() or "2"),
            hub_diameter_m=hub_d,
            spinner_length_m=float(prev_prop.spinner_length_m),
            x_clearance_m=float(self.sliders["prop_x_clearance"].value),
            z_offset_m=float(self.sliders["prop_z_offset"].value),
            thrust_tilt_deg=float(self.sliders["prop_tilt"].value),
            motor_mass_kg=float(self.sliders["motor_mass"].value),
            prop_mass_kg=float(prev_prop.prop_mass_kg),
            esc_mass_kg=float(self.sliders["esc_mass"].value),
            ground_clearance_min_m=float(prev_prop.ground_clearance_min_m),
        )

        b_lo, b_hi = job.mass_breakdown.battery_travel_bounds_m()
        job.mass_breakdown.battery.x_m = float(np.clip(self.sliders["battery_x"].value, b_lo, b_hi))

        job.resolution.spanwise = max(2, int(round(self.sliders["vlm_spanwise"].value)))
        job.resolution.chordwise = max(2, int(round(self.sliders["vlm_chordwise"].value)))
        job.algo.pop_size = max(4, int(round(self.sliders["pop_size"].value)))
        job.algo.n_gen = max(2, int(round(self.sliders["n_gen"].value)))
        job.cfd_criteria.max_cl_drop_pct = float(self.sliders["max_cl_drop_pct"].value)

        self._job = job
        self._refresh_derived_readouts()

    def _refresh_derived_readouts(self) -> None:
        t_c, rho = _isa_atmosphere(self._job.mission.altitude_m)
        self.lbl_isa_info.setText(f"ISA : {t_c:.1f} °C | ρ = {rho:.3f} kg/m³")

        try:
            pf = planform(decode(self._job.start(), self._job.param_mode))
            mb = compute_mass_and_cg(
                pf,
                self._job.fins,
                self._job.mission,
                propeller=self._job.propeller,
            )
            x_np_est = float(pf.x_mac_le + 0.25 * pf.mac)
            sm_pct = float((x_np_est - mb.x_cg) / max(pf.mac, 1e-6) * 100.0)
            self.lbl_total_mass.setText(f"Masse totale : {mb.total_mass:.3f} kg")
            self.lbl_xcg.setText(f"Centre de gravité X_cg : {mb.x_cg * 1e3:.1f} mm")
            color = "#6BBF4E" if 3.0 <= sm_pct <= 8.0 else ("#E87D0D" if 0.0 <= sm_pct <= 12.0 else "#E05252")
            self.lbl_static_margin.setText(f"Marge statique SM : {sm_pct:.2f} %")
            self.lbl_static_margin.setStyleSheet(
                f"color: {color}; font-weight: 700; font-size: 11px; padding: 1px 4px;"
            )
        except Exception:  # noqa: BLE001 - resilient live preview on intermediate bounds
            if not math.isfinite(self._job.mission.fixed_mass_kg):
                return
