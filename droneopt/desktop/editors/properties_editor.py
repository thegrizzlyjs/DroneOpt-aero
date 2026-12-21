"""Éditeur de Propriétés à onglets verticaux Studio pour DroneOpt Studio."""

from __future__ import annotations

import copy
import math
from dataclasses import replace
from typing import Any

import numpy as np
from PySide6.QtCore import QSize, Qt, Signal
from PySide6.QtWidgets import (
    QAbstractItemView,
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDialog,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QScrollArea,
    QStackedLayout,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.cfd_runner import CfdOptions, detect_cfd_solvers
from droneopt.config import (
    EFFORT_PRESETS,
    OBJECTIVES,
    TAIL_MATERIAL_DENSITIES_KG_M3,
    FinConfig,
    JetConfig,
    JobConfig,
    PropellerConfig,
    TailConfig,
    WingletConfig,
    decode,
    planform,
    variables_for,
)
from droneopt.desktop.i18n import tr, translate_widget_tree
from droneopt.desktop.theme_studio import studio_icon
from droneopt.desktop.widgets import CollapsibleSection, StudioDragSlider
from droneopt.structure import AircraftMassBreakdown, compute_mass_and_cg
from droneopt.tail_design import AfterbodyTailConfig

from .import_advanced_editor import ImportAdvancedEditor, import_rail_icon
from .mass_inventory_editor import MassInventoryEditor
from .outliner_editor import OutlinerEditor

PROPERTIES_TABS_SPEC: tuple[tuple[str, str, str], ...] = (
    ("mission", "Mission & Atmosphère", "fa5s.globe"),
    ("wing", "Géométrie Aile", "fa5s.fighter-jet"),
    ("appendages", "Appendages", "fa5s.layer-group"),
    ("propulsion", "Propulsion & Queue", "fa5s.fan"),
    ("structure", "Structure & Centrage", "fa5s.balance-scale"),
    ("solvers", "Solveurs & Simulation", "fa5s.cogs"),
    ("import_advanced", "Paramétrage avancé d’importation", ""),
)


AIRFOIL_PRESETS: dict[str, dict[str, float]] = {
    "MH 60 (Réf. Reflex)": {
        "camber": 1.50,
        "reflex": 1.00,
        "thickness_ratio": 0.1008,
        "cl_max_section": 1.12,
    },
    "MH 45 (Rapide Reflex)": {
        "camber": 1.60,
        "reflex": 1.35,
        "thickness_ratio": 0.0985,
        "cl_max_section": 1.08,
    },
    "PW51 (Auto-stable)": {
        "camber": 2.00,
        "reflex": 1.10,
        "thickness_ratio": 0.0900,
        "cl_max_section": 1.15,
    },
    "HS522 (Polyvalent)": {
        "camber": 2.20,
        "reflex": 0.90,
        "thickness_ratio": 0.0880,
        "cl_max_section": 1.18,
    },
    "E186 (Faible Re)": {
        "camber": 2.40,
        "reflex": 0.85,
        "thickness_ratio": 0.1025,
        "cl_max_section": 1.16,
    },
}


def _isa_atmosphere(altitude_m: float) -> tuple[float, float]:
    """Compute ISA temperature (°C) and air density (kg/m³) at altitude_m."""
    h = max(0.0, min(11000.0, float(altitude_m)))
    t_kelvin = 288.15 - 0.0065 * h
    rho = 1.225 * (t_kelvin / 288.15) ** 4.25588
    return (t_kelvin - 273.15, rho)


class PropertiesEditor(QFrame):
    """Studio Properties Editor with a 34 px vertical icon rail and DragSliders."""

    jobChanged = Signal(object)
    sig_geometry_changed = jobChanged
    parameterChanged = Signal(str, float)
    tabChanged = Signal(int, str)
    evaluateVlmRequested = Signal()
    vlmEvaluationRequested = evaluateVlmRequested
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
        self.setProperty("studioEditor", True)

        self._job: JobConfig = copy.deepcopy(job) if job is not None else JobConfig()
        self._syncing: bool = False
        self._fin_use_y_offset: bool = False
        self._fin_use_tip_chord: bool = False
        self._fin_common_widgets: list[QWidget] = []
        self._fin_twin_widgets: list[QWidget] = []
        self.sliders: dict[str, StudioDragSlider] = {}
        self.objective_checks: dict[str, QCheckBox] = {}
        self._bounds_keys: list[str] = []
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
            "QFrame#PropertiesVerticalTabRail { background-color: #242424; border-right: 1px solid #222222;}"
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
            icon = import_rail_icon() if tab_key == "import_advanced" else studio_icon(icon_name, "#E6E6E6")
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
        self.page_header.setStyleSheet("background-color: #242424; border-bottom: 1px solid #222222;")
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
    ) -> StudioDragSlider:
        slider = StudioDragSlider(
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
        scroll.setHorizontalScrollBarPolicy(Qt.ScrollBarPolicy.ScrollBarAlwaysOff)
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
        sec_flight.add_widget(self._make_slider("alpha_deg", "Incidence α", 3.0, -15.0, 20.0, 0.5, "°"))
        sec_flight.add_widget(self._make_slider("altitude_m", "Altitude", 100.0, 0.0, 10000.0, 25.0, "m", decimals=0))
        sec_flight.add_widget(self._make_slider("fixed_mass_kg", "Masse utile", 1.35, 0.20, 25.0, 0.05, "kg"))
        self.lbl_isa_info = QLabel("ISA : 14.3 °C | ρ = 1.213 kg/m³")
        self.lbl_isa_info.setProperty("muted", True)
        self.lbl_isa_info.setStyleSheet("color: #9E9E9E; font-size: 11px; padding: 2px 4px;")
        sec_flight.add_widget(self.lbl_isa_info)

        sec_energy = CollapsibleSection("Chaîne Énergétique", expanded=True)
        sec_energy.add_widget(self._make_slider("battery_wh", "Batterie", 60.0, 10.0, 500.0, 5.0, "Wh", decimals=0))
        sec_energy.add_widget(
            self._make_slider("p_max_elec_w", "Puissance max", 250.0, 30.0, 2000.0, 10.0, "W", decimals=0)
        )
        sec_energy.add_widget(self._make_slider("eta_total", "Rendement η", 0.55, 0.20, 0.95, 0.01, "", decimals=2))
        sec_energy.add_widget(self._make_slider("p_avionics_w", "Avionique", 5.0, 0.0, 60.0, 0.5, "W"))
        sec_energy.add_widget(
            self._make_slider("extra_cda_m2", "Traînée parasite", 0.0005, 0.0, 0.02, 0.0001, "m²", decimals=4)
        )
        self.combo_endurance_mode = QComboBox()
        self.combo_endurance_mode.addItems(["fixed", "optimal"])
        self.combo_endurance_mode.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        sec_energy.add_widget(self.combo_endurance_mode)

        sec_vlm_quick = CollapsibleSection("Évaluation VLM Rapide", expanded=True)
        self.btn_eval_vlm_mission = QPushButton("Évaluer VLM (Polaire & Point de vol)", sec_vlm_quick.content_widget)
        self.btn_eval_vlm_mission.setObjectName("MissionEvalVlmBtn")
        self.btn_eval_vlm_mission.setProperty("accentActive", True)
        self.btn_eval_vlm_mission.clicked.connect(self.evaluateVlmRequested.emit)
        self.lbl_vlm_summary = QLabel("VLM : —", sec_vlm_quick.content_widget)
        self.lbl_vlm_summary.setObjectName("PropsVlmSummaryLabel")
        self.lbl_vlm_summary.setWordWrap(True)
        self.lbl_vlm_summary.setStyleSheet("color: #B6D7A8; font-size: 11px; padding: 2px 4px;")
        sec_vlm_quick.add_widget(self.btn_eval_vlm_mission)
        sec_vlm_quick.add_widget(self.lbl_vlm_summary)
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_flight, sec_energy, sec_vlm_quick], self.stack_host))

        # 2. Géométrie Aile
        sec_planform = CollapsibleSection("Plan de Forme Aile", expanded=True)
        sec_planform.add_widget(self._make_slider("span", "Envergure", 1.60, 0.60, 3.50, 0.02, "m"))
        sec_planform.add_widget(self._make_slider("c0", "Corde racine", 0.36, 0.15, 0.80, 0.01, "m"))
        sec_planform.add_widget(self._make_slider("sweep", "Flèche", 24.0, 0.0, 50.0, 0.5, "°"))
        sec_planform.add_widget(self._make_slider("taper", "Effilement", 0.35, 0.18, 1.00, 0.02, ""))
        self.combo_param_mode = QComboBox()
        self.combo_param_mode.setObjectName("ComboParamMode")
        self.combo_param_mode.addItems(["smooth", "legacy"])
        self.combo_param_mode.currentIndexChanged.connect(lambda _i: self._on_param_mode_changed())
        sec_planform.add_widget(self.combo_param_mode)

        sec_airfoil = CollapsibleSection("Profils & Vrillage", expanded=True)
        self.combo_wing_profile = QComboBox()
        self.combo_wing_profile.setObjectName("ComboRootProfile")
        for _prof in (*AIRFOIL_PRESETS.keys(), "Personnalisé"):
            self.combo_wing_profile.addItem(tr(_prof), _prof)
        self.combo_wing_profile.currentIndexChanged.connect(lambda _i: self._on_root_profile_selected())
        sec_airfoil.add_widget(self.combo_wing_profile)
        self.combo_tip_profile = QComboBox()
        self.combo_tip_profile.setObjectName("ComboTipProfile")
        for _prof in ("Identique emplanture", *AIRFOIL_PRESETS.keys()):
            self.combo_tip_profile.addItem(tr(_prof), _prof)
        self.combo_tip_profile.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        sec_airfoil.add_widget(self.combo_tip_profile)
        sec_airfoil.add_widget(self._make_slider("tw_tip", "Vrillage bout", -3.5, -10.0, 5.0, 0.25, "°"))
        sec_airfoil.add_widget(self._make_slider("camber", "Cambrure", 1.50, 0.0, 6.0, 0.10, "%"))
        sec_airfoil.add_widget(self._make_slider("reflex", "Reflex", 1.00, 0.0, 4.0, 0.05, "%"))
        sec_airfoil.add_widget(
            self._make_slider("thickness_ratio", "Épaisseur t/c", 0.1008, 0.04, 0.22, 0.002, "", decimals=4)
        )
        sec_airfoil.add_widget(self._make_slider("cl_max_section", "Clmax profil", 1.12, 0.50, 2.00, 0.02, ""))
        sec_airfoil.add_widget(self._make_slider("laminar_fraction", "Laminarité", 0.20, 0.0, 1.0, 0.02, ""))
        sec_airfoil.add_widget(self._make_slider("excess_drag", "Facteur traînée", 1.10, 0.80, 2.00, 0.02, ""))
        sec_airfoil.add_widget(self._make_slider("oswald_efficiency", "Rendement Oswald", 0.81, 0.40, 1.00, 0.01, ""))
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_planform, sec_airfoil], self.stack_host))

        # 3. Appendages (Winglets & FinConfig)
        self.sec_winglets = CollapsibleSection(
            "Winglets (WingletConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.sec_winglets.add_widget(
            self._make_slider("winglet_height", "Hauteur", 0.08, 0.04, 0.15, 0.005, "m", decimals=3)
        )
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
        self.combo_fin_mode = QComboBox()
        self.combo_fin_mode.setObjectName("ComboFinMode")
        for _fm in ("Aucune", "Simple dérive", "Double dérive"):
            self.combo_fin_mode.addItem(tr(_fm), _fm)
        self.combo_fin_mode.currentIndexChanged.connect(lambda _i: self._on_fin_mode_changed())

        fin_mode_card = QFrame(self.stack_host)
        fin_mode_card.setObjectName("FinModeSelectorCard")
        fin_mode_card.setStyleSheet(
            "QFrame#FinModeSelectorCard { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; }"
        )
        fm_layout = QHBoxLayout(fin_mode_card)
        fm_layout.setContentsMargins(8, 5, 8, 5)
        fm_layout.setSpacing(6)
        lbl_fm = QLabel("Mode dérives :", fin_mode_card)
        lbl_fm.setStyleSheet("color: #CCCCCC; font-size: 11px; font-weight: 600;")
        fm_layout.addWidget(lbl_fm)
        fm_layout.addWidget(self.combo_fin_mode, stretch=1)

        self.combo_fin_layout = QComboBox()
        self.combo_fin_layout.setObjectName("ComboFinLayout")
        self.combo_fin_layout.addItems(["central", "single", "twin"])
        self.combo_fin_layout.currentIndexChanged.connect(lambda _i: self._on_fin_layout_changed())
        self.sec_fins.add_widget(self.combo_fin_layout)

        sl_fin_height = self._make_slider("fin_height", "Hauteur dérive", 0.15, 0.05, 0.60, 0.01, "m")
        sl_fin_chord = self._make_slider("fin_chord", "Corde base", 0.12, 0.04, 0.40, 0.01, "m")
        sl_fin_tip = self._make_slider("fin_tip_chord", "Corde sommet", 0.072, 0.015, 0.45, 0.005, "m", decimals=3)
        sl_fin_taper = self._make_slider("fin_taper", "Effilement dérive", 0.60, 0.15, 1.50, 0.02, "")
        sl_fin_span = self._make_slider("fin_span_frac", "Pos. envergure", 0.0, 0.0, 1.0, 0.05, "")
        sl_fin_y_off = self._make_slider("fin_y_offset_m", "Déport latéral Y", 0.0, 0.0, 1.50, 0.01, "m", decimals=3)
        sl_fin_x = self._make_slider("fin_x_offset", "Pos. corde X", 0.50, -0.20, 1.50, 0.05, "")
        sl_fin_sweep = self._make_slider("fin_sweep", "Flèche dérive", 25.0, -30.0, 60.0, 1.0, "°")
        sl_fin_cant = self._make_slider("fin_cant", "Dièdre dérive", 0.0, -30.0, 30.0, 1.0, "°")
        sl_fin_toe = self._make_slider("fin_toe_in", "Pincement dérive", 0.0, -10.0, 10.0, 0.5, "°")
        self.combo_fin_airfoil = QComboBox()
        self.combo_fin_airfoil.setObjectName("ComboFinAirfoil")
        self.combo_fin_airfoil.addItems(["naca0009", "naca0012", "naca0006", "naca0015"])
        self.combo_fin_airfoil.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.chk_optimize_fins = QCheckBox("Optimiser géométrie dérives (NSGA-II)")
        self.chk_optimize_fins.stateChanged.connect(lambda _s: self._on_control_edited())

        for w in (
            sl_fin_height,
            sl_fin_chord,
            sl_fin_tip,
            sl_fin_taper,
            sl_fin_span,
            sl_fin_y_off,
            sl_fin_x,
            sl_fin_sweep,
            sl_fin_cant,
            sl_fin_toe,
            self.combo_fin_airfoil,
            self.chk_optimize_fins,
        ):
            self.sec_fins.add_widget(w)

        self._fin_common_widgets = [
            self.combo_fin_layout,
            sl_fin_height,
            sl_fin_chord,
            sl_fin_tip,
            sl_fin_taper,
            sl_fin_x,
            sl_fin_sweep,
            self.combo_fin_airfoil,
            self.chk_optimize_fins,
        ]
        self._fin_twin_widgets = [
            sl_fin_span,
            sl_fin_y_off,
            sl_fin_cant,
            sl_fin_toe,
        ]
        self.sec_fins.enableToggled.connect(lambda _v: self._on_fin_section_enabled_toggled())
        self.stacked_layout.addWidget(
            self._wrap_scroll_page([self.sec_winglets, fin_mode_card, self.sec_fins], self.stack_host)
        )

        # 4. Propulsion & Queue (TailConfig + PropellerConfig / JetConfig)
        self.sec_tail = CollapsibleSection(
            "Fuselage et empennage",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.combo_tail_style = QComboBox()
        self.combo_tail_style.setObjectName("ComboTailStyle")
        self.combo_tail_style.addItems(["cone", "boom_pod", "Twin-Boom"])
        self.combo_tail_style.currentIndexChanged.connect(lambda _i: self._on_tail_style_changed())
        self.sec_tail.add_widget(self.combo_tail_style)
        self.sec_tail.add_widget(
            self._make_slider("tail_length", "Longueur queue", 0.35, 0.03, 1.50, 0.01, "m", decimals=3)
        )
        self.sec_tail.add_widget(
            self._make_slider("tail_root_diam", "Diamètre emplanture", 0.065, 0.008, 0.40, 0.002, "m", decimals=3)
        )
        self.sec_tail.add_widget(
            self._make_slider("tail_tip_diam", "Diamètre extrémité", 0.028, 0.005, 0.30, 0.002, "m", decimals=3)
        )
        self.sec_tail.add_widget(
            self._make_slider("tail_z_offset", "Décalage Z queue", 0.000, -0.30, 0.30, 0.005, "m", decimals=3)
        )
        self.sec_tail.add_widget(
            self._make_slider("tail_wall_thickness", "Épaisseur paroi", 0.0015, 0.0002, 0.020, 0.0002, "m", decimals=4)
        )
        sl_boom = self._make_slider("tail_boom_diam", "Diamètre poutre", 0.018, 0.005, 0.20, 0.002, "m", decimals=3)
        sl_pod = self._make_slider("tail_pod_frac", "Fraction nacelle", 0.35, 0.15, 0.70, 0.02, "", decimals=2)
        self.sec_tail.add_widget(sl_boom)
        self.sec_tail.add_widget(sl_pod)
        self._twin_controls = {
            "forebody_length_m": ("Avant du fuselage", 0.68, 0.2, 1.50),
            "boom_spacing_m": ("Entraxe poutres", 0.46, 0.1, 1.5),
            "boom_length_m": ("Longueur poutres", 0.64, 0.15, 2.0),
            "panel_span_m": ("Envergure stabilisateur", 0.49, 0.10, 1.5),
            "panel_chord_m": ("Corde empennage", 0.12, 0.03, 0.4),
        }
        for key, (label, default, low, high) in self._twin_controls.items():
            self.sec_tail.add_widget(self._make_slider(key, label, default, low, high, 0.005, "m", decimals=3))
        self.combo_tail_material = QComboBox()
        self.combo_tail_material.setObjectName("ComboTailMaterial")
        self.combo_tail_material.addItems(list(TAIL_MATERIAL_DENSITIES_KG_M3.keys()))
        self.combo_tail_material.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_tail.add_widget(self.combo_tail_material)
        self.chk_mount_fins_on_tail = QCheckBox("Monter la dérive centrale sur la queue")
        self.chk_mount_fins_on_tail.setObjectName("ChkMountFinsOnTail")
        self.chk_mount_fins_on_tail.stateChanged.connect(lambda _s: self._on_control_edited())
        self.sec_tail.add_widget(self.chk_mount_fins_on_tail)
        self.lbl_tail_mass = QLabel("Queue : inactive")
        self.lbl_tail_mass.setStyleSheet("color: #9E9E9E; font-size: 11px; padding: 1px 4px;")
        self.sec_tail.add_widget(self.lbl_tail_mass)
        self.sec_tail.enableToggled.connect(lambda _v: self._on_control_edited())

        prop_mode_card = QFrame(self.stack_host)
        prop_mode_card.setObjectName("PropulsionModeSelectorCard")
        prop_mode_card.setStyleSheet(
            "QFrame#PropulsionModeSelectorCard { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; }"
        )
        pm_layout = QHBoxLayout(prop_mode_card)
        pm_layout.setContentsMargins(8, 5, 8, 5)
        pm_layout.setSpacing(6)
        lbl_pm = QLabel("Propulsion :", prop_mode_card)
        lbl_pm.setStyleSheet("color: #CCCCCC; font-size: 11px; font-weight: 600;")
        self.combo_propulsion_mode = QComboBox(prop_mode_card)
        self.combo_propulsion_mode.setObjectName("ComboPropulsionMode")
        self.combo_propulsion_mode.addItem(tr("Planeur"), "none")
        self.combo_propulsion_mode.addItem(tr("Hélice Pusher"), "propeller")
        self.combo_propulsion_mode.addItem(tr("Réacteur-EDF"), "jet")
        self.combo_propulsion_mode.currentIndexChanged.connect(lambda _i: self._on_propulsion_mode_changed())
        pm_layout.addWidget(lbl_pm)
        pm_layout.addWidget(self.combo_propulsion_mode, stretch=1)

        self.sec_prop = CollapsibleSection(
            "Hélice Pusher (PropellerConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.sec_prop.add_widget(
            self._make_slider("prop_diameter", "Diamètre D", 0.254, 0.10, 0.70, 0.005, "m", decimals=3)
        )
        self.sec_prop.add_widget(self._make_slider("prop_pitch", "Pas p", 0.1524, 0.05, 0.50, 0.005, "m", decimals=3))
        self.combo_prop_model = QComboBox()
        self.combo_prop_model.addItem(tr("Disque de Froude"), "froude")
        self.combo_prop_model.addItem(tr("BEMT · polaire analytique"), "bemt")
        self.combo_prop_model.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_prop.add_widget(self.combo_prop_model)
        self.combo_prop_blades = QComboBox()
        self.combo_prop_blades.addItems(["2", "3", "4"])
        self.combo_prop_blades.currentIndexChanged.connect(lambda _i: self._on_control_edited())
        self.sec_prop.add_widget(self.combo_prop_blades)
        self.sec_prop.add_widget(
            self._make_slider("prop_hub_diameter", "Diamètre moyeu", 0.035, 0.015, 0.12, 0.002, "m", decimals=3)
        )
        self.sec_prop.add_widget(
            self._make_slider("prop_spinner_length", "Longueur cône", 0.045, 0.0, 0.15, 0.005, "m", decimals=3)
        )
        self.sec_prop.add_widget(
            self._make_slider("prop_x_clearance", "Garde BF", 0.030, 0.015, 0.25, 0.005, "m", decimals=3)
        )
        self.sec_prop.add_widget(
            self._make_slider("prop_z_offset", "Décalage Z", 0.000, -0.15, 0.15, 0.005, "m", decimals=3)
        )
        self.sec_prop.add_widget(self._make_slider("prop_tilt", "Calage poussée", 0.0, -15.0, 15.0, 0.5, "°"))
        self.sec_prop.add_widget(
            self._make_slider("motor_mass", "Masse moteur", 0.120, 0.0, 2.0, 0.01, "kg", decimals=3)
        )
        self.sec_prop.add_widget(
            self._make_slider("prop_mass", "Masse hélice", 0.025, 0.0, 0.5, 0.005, "kg", decimals=3)
        )
        self.sec_prop.add_widget(self._make_slider("esc_mass", "Masse ESC", 0.035, 0.0, 1.0, 0.005, "kg", decimals=3))
        self.sec_prop.add_widget(
            self._make_slider("prop_ground_clearance", "Garde au sol min", 0.040, 0.0, 0.30, 0.005, "m", decimals=3)
        )
        self.sec_prop.enableToggled.connect(self._on_prop_section_toggled)

        self.sec_jet = CollapsibleSection(
            "Réacteur / EDF (JetConfig)",
            expanded=True,
            checkable_enable=True,
            enabled_checked=False,
        )
        self.combo_jet_subtype = QComboBox()
        self.combo_jet_subtype.setObjectName("ComboJetSubtype")
        self.combo_jet_subtype.addItems(["micro_turbine", "edf"])
        self.combo_jet_subtype.currentIndexChanged.connect(lambda _i: self._on_jet_subtype_changed())
        self.sec_jet.add_widget(self.combo_jet_subtype)
        self.chk_integrated_edf = QCheckBox("Deux EDF intégrées à l’aile")
        self.chk_integrated_edf.toggled.connect(self._on_jet_subtype_changed)
        self.sec_jet.add_widget(self.chk_integrated_edf)
        self.edf_note = QLabel(
            "Masse et poussée pour la paire. Diamètres par moteur. SU2 modélise uniquement l’écoulement extérieur."
        )
        self.edf_note.setWordWrap(True)
        self.sec_jet.add_widget(self.edf_note)
        self.sec_jet.add_widget(
            self._make_slider("edf_spacing", "Entraxe EDF", 0.18, 0.02, 0.80, 0.005, "m", decimals=3)
        )
        self.chk_edf_momentum = QCheckBox("Modèle EDF à puissance de jet constante")
        self.chk_edf_momentum.setObjectName("CheckEdfConstantJetPower")
        self.chk_edf_momentum.toggled.connect(self._on_jet_subtype_changed)
        self.sec_jet.add_widget(self.chk_edf_momentum)
        self.sec_jet.add_widget(self._make_slider("jet_thrust", "Poussée statique totale", 18.0, 0.5, 500.0, 0.5, "N"))
        self.sec_jet.add_widget(
            self._make_slider("jet_inlet_diam", "Diamètre entrée", 0.056, 0.010, 0.40, 0.002, "m", decimals=3)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_exhaust_diam", "Diamètre tuyère", 0.042, 0.010, 0.35, 0.002, "m", decimals=3)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_nacelle_len", "Longueur nacelle", 0.180, 0.040, 1.00, 0.005, "m", decimals=3)
        )
        self.sec_jet.add_widget(self._make_slider("jet_tsfc", "TSFC", 3.8e-5, 0.0, 5e-4, 1e-6, "kg/(N·s)", decimals=6))
        self.sec_jet.add_widget(
            self._make_slider("jet_fuel_mass", "Masse carburant", 0.250, 0.0, 15.0, 0.02, "kg", decimals=3)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_edf_efficiency", "Rendement EDF", 0.62, 0.10, 0.95, 0.01, "", decimals=2)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_dry_mass", "Masse sèche totale", 0.350, 0.010, 15.0, 0.02, "kg", decimals=3)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_x_offset", "Décalage X", 0.000, -0.50, 1.00, 0.01, "m", decimals=3)
        )
        self.sec_jet.add_widget(
            self._make_slider("jet_z_offset", "Décalage Z", 0.045, -0.30, 0.30, 0.005, "m", decimals=3)
        )
        self.sec_jet.add_widget(self._make_slider("jet_tilt", "Calage tuyère", 0.0, -25.0, 25.0, 0.5, "°"))
        self.lbl_jet_perf = QLabel("Réacteur : V_e = — m/s")
        self.lbl_jet_perf.setStyleSheet("color: #9E9E9E; font-size: 11px; padding: 1px 4px;")
        self.sec_jet.add_widget(self.lbl_jet_perf)
        self.sec_jet.enableToggled.connect(self._on_jet_section_toggled)

        self.stacked_layout.addWidget(
            self._wrap_scroll_page(
                [self.sec_tail, prop_mode_card, self.sec_prop, self.sec_jet],
                self.stack_host,
            )
        )

        # 5. Structure & Centrage
        sec_struct = CollapsibleSection("Matériaux & Longerons Carbone", expanded=True)
        sec_struct.add_widget(
            self._make_slider("skin_density", "Densité peau", 0.654, 0.15, 3.00, 0.02, "kg/m²", decimals=3)
        )
        sec_struct.add_widget(self._make_slider("load_factor", "Facteur charge n", 5.0, 1.5, 12.0, 0.5, "g"))
        sec_struct.add_widget(self._make_slider("max_deflection", "Flèche max", 0.10, 0.02, 0.25, 0.01, "b/2"))
        sec_struct.add_widget(
            self._make_slider("cap_sigma_mpa", "σ admissible", 600.0, 100.0, 2500.0, 25.0, "MPa", decimals=0)
        )
        sec_struct.add_widget(
            self._make_slider("spar_knockdown", "Facteur knockdown", 4.718, 1.0, 15.0, 0.1, "", decimals=2)
        )

        sec_cg = CollapsibleSection("Répartition des Masses & Marge Statique", expanded=True)
        self.chk_mass_breakdown = QCheckBox("Activer l’inventaire massique")
        self.chk_mass_breakdown.stateChanged.connect(lambda _s: self._on_control_edited())
        sec_cg.add_widget(self.chk_mass_breakdown)
        edit_inventory = QPushButton("Modifier l’inventaire par composant…")
        edit_inventory.clicked.connect(self._edit_mass_inventory)
        sec_cg.add_widget(edit_inventory)
        sec_cg.add_widget(
            self._make_slider("battery_mass_kg", "Masse batterie", 0.70, 0.05, 5.0, 0.02, "kg", decimals=3)
        )
        sec_cg.add_widget(self._make_slider("battery_x", "Batterie X", 0.055, 0.05, 0.25, 0.005, "m", decimals=3))
        self.lbl_total_mass = QLabel("Masse totale : — kg")
        self.lbl_xcg = QLabel("Centre de gravité X_cg : — mm")
        self.lbl_static_margin = QLabel("Marge statique SM : — %")
        self.lbl_vlm_readouts = QLabel("Polaires VLM : —")
        self.lbl_vlm_readouts.setWordWrap(True)
        for lbl in (self.lbl_total_mass, self.lbl_xcg, self.lbl_static_margin, self.lbl_vlm_readouts):
            lbl.setStyleSheet("font-size: 11px; padding: 1px 4px;")
            sec_cg.add_widget(lbl)

        sec_constraints = CollapsibleSection("Contraintes de Conception", expanded=False)
        sec_constraints.add_widget(self._make_slider("sm_min", "SM min", 5.0, 0.0, 25.0, 0.5, "%"))
        sec_constraints.add_widget(self._make_slider("sm_max", "SM max", 15.0, 2.0, 40.0, 0.5, "%"))
        sec_constraints.add_widget(
            self._make_slider("stall_ratio_min", "Ratio V/Vstall min", 1.30, 1.05, 3.0, 0.05, "")
        )
        sec_constraints.add_widget(self._make_slider("vmax_ratio_min", "Ratio Vmax/V min", 1.15, 1.00, 3.0, 0.05, ""))
        sec_constraints.add_widget(self._make_slider("mass_max_kg", "Masse max (0=off)", 0.0, 0.0, 30.0, 0.25, "kg"))
        sec_constraints.add_widget(
            self._make_slider("cnb_min", "Cn_β min", 0.0, -0.05, 0.20, 0.005, "/rad", decimals=3)
        )
        self.chk_check_directional = QCheckBox("Vérifier stabilité directionnelle VLM")
        self.chk_check_directional.stateChanged.connect(lambda _s: self._on_control_edited())
        sec_constraints.add_widget(self.chk_check_directional)
        self.stacked_layout.addWidget(self._wrap_scroll_page([sec_struct, sec_cg, sec_constraints], self.stack_host))

        # 6. Solveurs & Simulation
        sec_vlm = CollapsibleSection("Maillage VLM", expanded=True)
        sec_vlm.add_widget(self._make_slider("vlm_spanwise", "Panneaux envergure", 8.0, 2.0, 32.0, 1.0, "", decimals=0))
        sec_vlm.add_widget(self._make_slider("vlm_chordwise", "Panneaux corde", 6.0, 2.0, 20.0, 1.0, "", decimals=0))

        sec_nsga = CollapsibleSection("Hyperparamètres NSGA-II", expanded=True)
        self.combo_effort = QComboBox()
        self.combo_effort.setObjectName("ComboNsgaEffort")
        for _eff in (*EFFORT_PRESETS.keys(), "Personnalisé"):
            self.combo_effort.addItem(tr(_eff), _eff)
        _std_idx = self.combo_effort.findData("Standard")
        if _std_idx >= 0:
            self.combo_effort.setCurrentIndex(_std_idx)
        self.combo_effort.currentIndexChanged.connect(lambda _i: self._on_effort_preset_selected())
        sec_nsga.add_widget(self.combo_effort)
        sec_nsga.add_widget(self._make_slider("pop_size", "Population", 120.0, 10.0, 600.0, 4.0, "", decimals=0))
        sec_nsga.add_widget(self._make_slider("n_gen", "Générations", 150.0, 5.0, 1000.0, 5.0, "", decimals=0))
        sec_nsga.add_widget(self._make_slider("n_workers", "Workers (0=auto)", 0.0, 0.0, 32.0, 1.0, "", decimals=0))
        sec_nsga.add_widget(
            self._make_slider("time_limit_min", "Limite durée (0=∞)", 0.0, 0.0, 240.0, 1.0, "min", decimals=0)
        )

        obj_lbl = QLabel("Objectifs NSGA-II :")
        obj_lbl.setStyleSheet("color: #B4B4B4; font-size: 11px; margin-top: 4px;")
        sec_nsga.add_widget(obj_lbl)
        for obj_key, meta in OBJECTIVES.items():
            chk = QCheckBox(f"{meta['label']} ({'max' if meta['maximize'] else 'min'})")
            chk.setObjectName(f"ChkObjective_{obj_key}")
            chk.stateChanged.connect(lambda _s, k=obj_key: self._on_objective_toggled(k))
            self.objective_checks[obj_key] = chk
            sec_nsga.add_widget(chk)

        sec_bounds = CollapsibleSection("Bornes Variables NSGA-II", expanded=False)
        self.bounds_table = QTableWidget(0, 4, sec_bounds.content_widget)
        self.bounds_table.setObjectName("NsgaBoundsTable")
        self.bounds_table.setHorizontalHeaderLabels(["Variable", "Min", "Max", "Actif"])
        self.bounds_table.verticalHeader().setVisible(False)
        self.bounds_table.setSelectionMode(QAbstractItemView.SelectionMode.SingleSelection)
        self.bounds_table.setMinimumHeight(180)
        hdr = self.bounds_table.horizontalHeader()
        hdr.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        for col in (1, 2, 3):
            hdr.setSectionResizeMode(col, QHeaderView.ResizeMode.ResizeToContents)
        self.bounds_table.itemChanged.connect(self._on_bounds_table_item_changed)
        sec_bounds.add_widget(self.bounds_table)

        sec_cfd = CollapsibleSection("Convergence SU2 & Garde-Fous", expanded=True)
        self.combo_cfd_solver = QComboBox()
        self.combo_cfd_solver.setObjectName("ComboCfdSolver")
        solvers = detect_cfd_solvers()
        self.combo_cfd_solver.addItems(["su2", "auto", "fallback"])
        self.combo_cfd_solver.setCurrentText("su2" if solvers.su2_cfd else "fallback")
        sec_cfd.add_widget(self.combo_cfd_solver)
        sec_cfd.add_widget(
            self._make_slider("cfd_max_iter", "Itérations SU2 max", 800.0, 10.0, 3000.0, 10.0, "", decimals=0)
        )
        sec_cfd.add_widget(self._make_slider("cfd_cfl", "Nombre CFL", 2.0, 0.1, 20.0, 0.1, ""))
        sec_cfd.add_widget(self._make_slider("cfd_farfield", "Rayon farfield", 10.0, 3.0, 30.0, 1.0, "c"))
        sec_cfd.add_widget(self._make_slider("cfd_n_procs", "Processus MPI", 1.0, 1.0, 32.0, 1.0, "", decimals=0))
        sec_cfd.add_widget(self._make_slider("cfd_top_n", "Top N audit CFD", 3.0, 1.0, 20.0, 1.0, "", decimals=0))
        sec_cfd.add_widget(self._make_slider("max_cl_drop_pct", "Chute CL max", 25.0, 5.0, 80.0, 1.0, "%"))
        self.chk_cfd_paraview = QCheckBox("Exporter maillage volumique VTU (ParaView)")
        self.chk_cfd_paraview.setChecked(True)
        sec_cfd.add_widget(self.chk_cfd_paraview)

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
            self._wrap_scroll_page([sec_vlm, sec_nsga, sec_bounds, sec_cfd, sec_exec], self.stack_host)
        )

        self.import_advanced_editor = ImportAdvancedEditor(self.stack_host)
        self.stacked_layout.addWidget(self._wrap_scroll_page([self.import_advanced_editor], self.stack_host))
        translate_widget_tree(self)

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
        self.lbl_page_title.setText(tr(PROPERTIES_TABS_SPEC[idx][1]))
        self.tabChanged.emit(idx, self._tab_keys[idx])
        return idx

    def bind_outliner(self, outliner: OutlinerEditor) -> None:
        """Synchronize Outliner item selection with PropertiesEditor active tab."""
        outliner.contextRequested.connect(self.set_active_tab)

    def sync_from_job_config(self, job: JobConfig) -> None:
        """Synchronize all editor controls silently from an external JobConfig."""
        self.set_job_config(job)

    def set_job_config(self, job: JobConfig) -> None:
        """Populate all DragSliders and sections silently from an external JobConfig."""
        self._syncing = True
        try:
            self._job = copy.deepcopy(job)
            self.import_advanced_editor.set_active_job(job)
            self.sliders["v_cruise"].set_value_silent(job.mission.v_cruise)
            self.sliders["alpha_deg"].set_value_silent(getattr(job.mission, "alpha_deg", 3.0))
            self.sliders["altitude_m"].set_value_silent(job.mission.altitude_m)
            self.sliders["fixed_mass_kg"].set_value_silent(job.mission.fixed_mass_kg)
            self.sliders["battery_wh"].set_value_silent(job.mission.battery_wh)
            self.sliders["p_max_elec_w"].set_value_silent(job.mission.p_max_elec_w)
            self.sliders["eta_total"].set_value_silent(job.mission.eta_total)
            self.sliders["p_avionics_w"].set_value_silent(job.mission.p_avionics_w)
            self.sliders["extra_cda_m2"].set_value_silent(job.mission.extra_cda_m2)
            self.combo_endurance_mode.setCurrentText(job.mission.endurance_speed_mode)

            self.combo_param_mode.setCurrentText(job.param_mode)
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
            self.sliders["thickness_ratio"].set_value_silent(job.mission.thickness_ratio)
            self.sliders["cl_max_section"].set_value_silent(job.mission.cl_max_section)
            self.sliders["laminar_fraction"].set_value_silent(job.mission.laminar_fraction)
            self.sliders["excess_drag"].set_value_silent(job.mission.excess_drag)
            self.sliders["oswald_efficiency"].set_value_silent(job.mission.oswald_efficiency)
            root_prof = getattr(job, "root_profile", "MH 60 (Réf. Reflex)")
            r_idx = self.combo_wing_profile.findData(root_prof)
            if r_idx < 0:
                r_idx = self.combo_wing_profile.findText(root_prof)
            if r_idx >= 0:
                self.combo_wing_profile.setCurrentIndex(r_idx)
            tip_prof = getattr(job, "tip_profile", "Identique emplanture")
            t_idx = self.combo_tip_profile.findData(tip_prof)
            if t_idx < 0:
                t_idx = self.combo_tip_profile.findText(tip_prof)
            if t_idx >= 0:
                self.combo_tip_profile.setCurrentIndex(t_idx)

            # Appendages
            self.sec_winglets.set_section_enabled(job.winglets.enabled)
            self.sliders["winglet_height"].set_value_silent(job.winglets.height_m)
            self.sliders["winglet_cant"].set_value_silent(job.winglets.cant_angle_deg)
            self.sliders["winglet_taper"].set_value_silent(job.winglets.taper_ratio)
            self.sliders["winglet_toe_in"].set_value_silent(job.winglets.toe_in_deg)

            self._fin_use_y_offset = job.fins.y_offset_m is not None
            self._fin_use_tip_chord = job.fins.tip_chord_m is not None
            self.sec_fins.set_section_enabled(job.fins.enabled)
            self.combo_fin_layout.setCurrentText(job.fins.layout)
            fm_key = "Aucune" if not job.fins.enabled else ("Double dérive" if job.fins.is_twin else "Simple dérive")
            fm_idx = self.combo_fin_mode.findData(fm_key)
            if fm_idx >= 0:
                self.combo_fin_mode.setCurrentIndex(fm_idx)
            self.sliders["fin_height"].set_value_silent(job.fins.height_m)
            self.sliders["fin_chord"].set_value_silent(job.fins.root_chord_m)
            self.sliders["fin_taper"].set_value_silent(job.fins.taper_ratio)
            self.sliders["fin_tip_chord"].set_value_silent(job.fins.resolved_tip_chord_m)
            half_span = max(0.25, 0.5 * float(span_val))
            eff_y_off = job.fins.resolve_y_offset_m(half_span)
            eff_span_frac = job.fins.resolve_span_fraction(half_span)
            self.sliders["fin_span_frac"].set_value_silent(eff_span_frac)
            self.sliders["fin_y_offset_m"].set_value_silent(eff_y_off)
            self.sliders["fin_x_offset"].set_value_silent(job.fins.x_offset_fraction)
            self.sliders["fin_sweep"].set_value_silent(job.fins.sweep_deg)
            self.sliders["fin_cant"].set_value_silent(job.fins.cant_deg)
            self.sliders["fin_toe_in"].set_value_silent(job.fins.toe_in_deg)
            if self.combo_fin_airfoil.findText(job.fins.airfoil_name) >= 0:
                self.combo_fin_airfoil.setCurrentText(job.fins.airfoil_name)
            self.chk_optimize_fins.setChecked(bool(job.fins.optimize_fins))
            self._update_fin_controls_visibility()

            # Queue (TailConfig)
            tail = job.tail
            self.sec_tail.set_section_enabled(tail.enabled)
            advanced = tail.afterbody
            twin = advanced if advanced and advanced.architecture == "twin_boom" else None
            if twin:
                self.combo_tail_style.setCurrentText("Twin-Boom")
            elif self.combo_tail_style.findText(tail.style) >= 0:
                self.combo_tail_style.setCurrentText(tail.style)
            self.sliders["tail_length"].set_value_silent(tail.length_m)
            self.sliders["tail_root_diam"].set_value_silent(tail.root_diameter_m)
            self.sliders["tail_tip_diam"].set_value_silent(tail.tip_diameter_m)
            self.sliders["tail_z_offset"].set_value_silent(tail.z_offset_m)
            self.sliders["tail_wall_thickness"].set_value_silent(tail.wall_thickness_m)
            self.sliders["tail_boom_diam"].set_value_silent(twin.boom_diameter_m if twin else tail.boom_diameter_m)
            for key, (_, default, _, _) in self._twin_controls.items():
                self.sliders[key].set_value_silent(getattr(twin, key, default))
            self.sliders["tail_pod_frac"].set_value_silent(tail.pod_length_fraction)
            if self.combo_tail_material.findText(tail.material) >= 0:
                self.combo_tail_material.setCurrentText(tail.material)
            self.chk_mount_fins_on_tail.setChecked(bool(tail.mount_fins_on_tail))
            self._update_tail_controls_visibility()

            # Propulsion (PropulsionConfig: propeller | jet | none)
            prop = job.propeller
            jet = job.jet
            active_mode = job.active_propulsion_mode
            mode_idx = self.combo_propulsion_mode.findData(active_mode)
            if mode_idx >= 0:
                self.combo_propulsion_mode.setCurrentIndex(mode_idx)

            self.sec_prop.set_section_enabled(active_mode == "propeller")
            self.sliders["prop_diameter"].set_value_silent(prop.diameter_m)
            self.sliders["prop_pitch"].set_value_silent(prop.pitch_m)
            self.combo_prop_model.setCurrentIndex(self.combo_prop_model.findData(prop.model))
            self.combo_prop_blades.setCurrentText(str(prop.num_blades))
            self.sliders["prop_hub_diameter"].set_value_silent(prop.hub_diameter_m)
            self.sliders["prop_spinner_length"].set_value_silent(prop.spinner_length_m)
            self.sliders["prop_x_clearance"].set_value_silent(prop.x_clearance_m)
            self.sliders["prop_z_offset"].set_value_silent(prop.z_offset_m)
            self.sliders["prop_tilt"].set_value_silent(prop.thrust_tilt_deg)
            self.sliders["motor_mass"].set_value_silent(prop.motor_mass_kg)
            self.sliders["prop_mass"].set_value_silent(prop.prop_mass_kg)
            self.sliders["esc_mass"].set_value_silent(prop.esc_mass_kg)
            self.sliders["prop_ground_clearance"].set_value_silent(prop.ground_clearance_min_m)

            self.sec_jet.set_section_enabled(active_mode == "jet")
            if self.combo_jet_subtype.findText(jet.subtype) >= 0:
                self.combo_jet_subtype.setCurrentText(jet.subtype)
            self.chk_integrated_edf.setChecked(jet.subtype == "edf" and jet.pair_spacing_m > 0)
            self.sliders["edf_spacing"].set_value_silent(jet.pair_spacing_m or 0.18)
            self.chk_edf_momentum.setChecked(jet.edf_constant_jet_power)
            self.sliders["jet_thrust"].set_value_silent(jet.thrust_static_n)
            limit = jet.pair_spacing_m / (1.12 * 1.03) if jet.pair_spacing_m else 0.40
            self.sliders["jet_inlet_diam"].set_range(0.010, min(limit, 0.40))
            self.sliders["jet_exhaust_diam"].set_range(0.010, min(limit, 0.35))
            self.sliders["jet_inlet_diam"].set_value_silent(jet.inlet_diameter_m)
            self.sliders["jet_exhaust_diam"].set_value_silent(jet.exhaust_diameter_m)
            self.sliders["jet_nacelle_len"].set_value_silent(jet.nacelle_length_m)
            self.sliders["jet_tsfc"].set_value_silent(jet.tsfc_kg_per_ns)
            self.sliders["jet_fuel_mass"].set_value_silent(jet.fuel_mass_kg)
            self.sliders["jet_edf_efficiency"].set_value_silent(jet.edf_efficiency)
            self.sliders["jet_dry_mass"].set_value_silent(jet.dry_mass_kg)
            self.sliders["jet_x_offset"].set_value_silent(jet.x_offset_m)
            self.sliders["jet_z_offset"].set_value_silent(jet.z_offset_m)
            self.sliders["jet_tilt"].set_value_silent(jet.thrust_tilt_deg)
            self._update_propulsion_controls_visibility(active_mode)

            # Structure & Centrage
            self.sliders["skin_density"].set_value_silent(job.mission.skin_density_kg_m2)
            self.sliders["load_factor"].set_value_silent(job.mission.ultimate_load_factor)
            self.sliders["max_deflection"].set_value_silent(job.mission.max_tip_deflection)
            self.sliders["cap_sigma_mpa"].set_value_silent(job.mission.cap_sigma_pa / 1e6)
            self.sliders["spar_knockdown"].set_value_silent(job.mission.spar_knockdown)
            self.chk_mass_breakdown.setChecked(bool(job.mass_breakdown.enabled))
            self.sliders["battery_mass_kg"].set_value_silent(job.mass_breakdown.battery.mass_kg)
            b_lo, b_hi = job.mass_breakdown.battery_travel_bounds_m()
            self.sliders["battery_x"].set_range(b_lo, b_hi)
            self.sliders["battery_x"].set_value_silent(job.mass_breakdown.battery.x_m)

            # Constraints
            c = job.constraints
            self.sliders["sm_min"].set_value_silent(c.sm_min * 100.0)
            self.sliders["sm_max"].set_value_silent(c.sm_max * 100.0)
            self.sliders["stall_ratio_min"].set_value_silent(c.stall_ratio_min)
            self.sliders["vmax_ratio_min"].set_value_silent(c.vmax_ratio_min)
            self.sliders["mass_max_kg"].set_value_silent(c.mass_max_kg)
            self.sliders["cnb_min"].set_value_silent(c.cnb_min)
            self.chk_check_directional.setChecked(bool(c.check_directional))

            # Solveurs
            self.sliders["vlm_spanwise"].set_value_silent(float(job.resolution.spanwise))
            self.sliders["vlm_chordwise"].set_value_silent(float(job.resolution.chordwise))
            self.sliders["pop_size"].set_value_silent(float(job.algo.pop_size))
            self.sliders["n_gen"].set_value_silent(float(job.algo.n_gen))
            self.sliders["n_workers"].set_value_silent(float(job.algo.n_workers))
            self.sliders["time_limit_min"].set_value_silent(float(job.algo.time_limit_min))
            self.sliders["max_cl_drop_pct"].set_value_silent(job.cfd_criteria.max_cl_drop_pct)
            matched_preset = "Personnalisé"
            for pname, pvals in EFFORT_PRESETS.items():
                if (
                    pvals["pop_size"] == job.algo.pop_size
                    and pvals["n_gen"] == job.algo.n_gen
                    and pvals["spanwise"] == job.resolution.spanwise
                    and pvals["chordwise"] == job.resolution.chordwise
                ):
                    matched_preset = pname
                    break
            self.combo_effort.setCurrentText(matched_preset)
            for obj_key, chk in self.objective_checks.items():
                chk.setChecked(obj_key in job.objectives)
            self._populate_bounds_table(job)

            self._refresh_derived_readouts()
        finally:
            self._syncing = False

    def _populate_bounds_table(self, job: JobConfig) -> None:
        self.bounds_table.blockSignals(True)
        try:
            vars_spec = variables_for(job.param_mode)
            self._bounds_keys = [v.key for v in vars_spec]
            self.bounds_table.setRowCount(len(vars_spec))
            for row, var in enumerate(vars_spec):
                lo, hi, _x0, frozen = job.bounds_for(var.key)
                it_name = QTableWidgetItem(var.label)
                it_name.setFlags(it_name.flags() & ~Qt.ItemFlag.ItemIsEditable)
                it_name.setToolTip(f"{var.key} ({var.unit})" if var.unit else var.key)
                it_lo = QTableWidgetItem(f"{lo:.4g}")
                it_hi = QTableWidgetItem(f"{hi:.4g}")
                it_act = QTableWidgetItem("")
                it_act.setFlags(
                    Qt.ItemFlag.ItemIsEnabled | Qt.ItemFlag.ItemIsSelectable | Qt.ItemFlag.ItemIsUserCheckable
                )
                it_act.setCheckState(Qt.CheckState.Unchecked if frozen else Qt.CheckState.Checked)
                self.bounds_table.setItem(row, 0, it_name)
                self.bounds_table.setItem(row, 1, it_lo)
                self.bounds_table.setItem(row, 2, it_hi)
                self.bounds_table.setItem(row, 3, it_act)
        finally:
            self.bounds_table.blockSignals(False)

    def _on_root_profile_selected(self) -> None:
        if self._syncing:
            return
        name = str(self.combo_wing_profile.currentData() or self.combo_wing_profile.currentText())
        preset = AIRFOIL_PRESETS.get(name)
        if preset is not None:
            self._syncing = True
            try:
                self.sliders["camber"].set_value_silent(preset["camber"])
                self.sliders["reflex"].set_value_silent(preset["reflex"])
                self.sliders["thickness_ratio"].set_value_silent(preset["thickness_ratio"])
                self.sliders["cl_max_section"].set_value_silent(preset["cl_max_section"])
            finally:
                self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_param_mode_changed(self) -> None:
        if self._syncing:
            return
        mode = self.combo_param_mode.currentText() or "smooth"
        if mode != self._job.param_mode:
            job = copy.deepcopy(self._job)
            job.param_mode = mode
            self._job = job
            self._syncing = True
            try:
                self._populate_bounds_table(job)
            finally:
                self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_effort_preset_selected(self) -> None:
        if self._syncing:
            return
        name = str(self.combo_effort.currentData() or self.combo_effort.currentText())
        preset = EFFORT_PRESETS.get(name)
        if preset is not None:
            self._syncing = True
            try:
                self.sliders["pop_size"].set_value_silent(float(preset["pop_size"]))
                self.sliders["n_gen"].set_value_silent(float(preset["n_gen"]))
                self.sliders["vlm_spanwise"].set_value_silent(float(preset["spanwise"]))
                self.sliders["vlm_chordwise"].set_value_silent(float(preset["chordwise"]))
            finally:
                self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_objective_toggled(self, _obj_key: str) -> None:
        if self._syncing:
            return
        selected = [k for k, chk in self.objective_checks.items() if chk.isChecked()]
        if not selected:
            # Conserver au moins un objectif actif (exigence JobConfig)
            self._syncing = True
            try:
                self.objective_checks[_obj_key].setChecked(True)
            finally:
                self._syncing = False
            return
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_bounds_table_item_changed(self, _item: QTableWidgetItem) -> None:
        if self._syncing:
            return
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def get_cfd_options(self) -> CfdOptions:
        """Build CfdOptions from the Solvers tab CFD controls."""
        solver_choice: Any = self.combo_cfd_solver.currentText() or "su2"
        return CfdOptions(
            max_iterations=max(10, round(self.sliders["cfd_max_iter"].value)),
            cfl_number=float(self.sliders["cfd_cfl"].value),
            farfield_radius=float(self.sliders["cfd_farfield"].value),
            n_procs=max(1, round(self.sliders["cfd_n_procs"].value)),
            alpha_deg=float(self.sliders["alpha_deg"].value),
            v_inf_ms=float(self.sliders["v_cruise"].value),
            altitude_m=float(self.sliders["altitude_m"].value),
            preferred_solver=solver_choice,
            output_paraview=bool(self.chk_cfd_paraview.isChecked()),
        )

    def get_cfd_top_n(self) -> int:
        """Return configured Top-N candidate count for CFD batch auditing."""
        return max(1, round(self.sliders["cfd_top_n"].value))

    def update_vlm_readouts(self, metrics: dict[str, Any] | None) -> None:
        """Update Mission/Structure readouts with computed VLM flight metrics."""
        if not metrics or not metrics.get("valid", True):
            err = (metrics or {}).get("error", "")
            msg = f"VLM : erreur ({err})" if err else "VLM : —"
            self.lbl_vlm_summary.setText(msg)
            self.lbl_vlm_readouts.setText(msg)
            return
        cl = metrics.get("CL_cruise")
        cd = metrics.get("CD")
        ld = metrics.get("finesse")
        endur = metrics.get("endurance_min")
        sm = metrics.get("static_margin_pct")
        mass = metrics.get("mass_kg")
        if self._job.mass_breakdown.uses_detailed_inventory:
            mac = metrics.get("mac_m")
            neutral = metrics.get("x_np_m")
            center = metrics.get("physical_cg_x_m")
            if mac and neutral is not None and center is not None:
                sm = (float(neutral) - float(center)) / float(mac) * 100
        parts: list[str] = []
        if cl is not None and math.isfinite(float(cl)):
            parts.append(f"CL={float(cl):.3f}")
        if cd is not None and math.isfinite(float(cd)):
            parts.append(f"CD={float(cd):.4f}")
        if ld is not None and math.isfinite(float(ld)):
            parts.append(f"L/D={float(ld):.2f}")
        if endur is not None and math.isfinite(float(endur)):
            parts.append(f"Auto={float(endur):.1f} min")
        txt = " | ".join(parts) if parts else "VLM calculé"
        self.lbl_vlm_summary.setText(tr(f"VLM : {txt}"))
        self.lbl_vlm_readouts.setText(tr(f"VLM : {txt}"))
        if mass is not None and math.isfinite(float(mass)):
            self.lbl_total_mass.setText(tr(f"Masse totale : {float(mass):.3f} kg"))
        if sm is not None and math.isfinite(float(sm)):
            sm_val = float(sm)
            color = "#6BBF4E" if 3.0 <= sm_val <= 15.0 else ("#E87D0D" if 0.0 <= sm_val <= 20.0 else "#E05252")
            self.lbl_static_margin.setText(tr(f"Marge statique SM : {sm_val:.2f} %"))
            self.lbl_static_margin.setStyleSheet(
                f"color: {color}; font-weight: 700; font-size: 11px; padding: 1px 4px;"
            )

    def _set_fin_mode_key(self, key: str) -> None:
        idx = self.combo_fin_mode.findData(key)
        if idx >= 0:
            self.combo_fin_mode.setCurrentIndex(idx)
        else:
            self.combo_fin_mode.setCurrentText(tr(key))

    def set_fin_mode(self, mode: str) -> str:
        """Select fin configuration mode ('none'/'Aucune', 'central'/'Simple dérive', 'twin'/'Double dérive')."""
        norm = str(mode).strip().lower()
        if norm in {"none", "aucune", "off"}:
            self._set_fin_mode_key("Aucune")
        elif norm in {"twin", "double", "double dérive", "twin fins"}:
            self._set_fin_mode_key("Double dérive")
        elif norm in {"central", "single", "simple", "simple dérive", "single fin"}:
            if norm == "single":
                self._syncing = True
                try:
                    self.combo_fin_layout.setCurrentText("single")
                finally:
                    self._syncing = False
            self._set_fin_mode_key("Simple dérive")
        return self.combo_fin_mode.currentText()

    def set_propulsion_mode(self, mode: str) -> str:
        """Switch active propulsion mode ('propeller', 'jet', 'none' or French/English UI labels)."""
        norm = str(mode).strip().lower()
        target_code = "none"
        if norm in {"propeller", "prop", "hélice", "hélice pusher", "pusher propeller"}:
            target_code = "propeller"
        elif norm in {"jet", "edf", "micro_turbine", "réacteur-edf", "réacteur / edf", "jet / edf"}:
            target_code = "jet"
        idx = self.combo_propulsion_mode.findData(target_code)
        if idx >= 0:
            self.combo_propulsion_mode.setCurrentIndex(idx)
        return target_code

    def _update_fin_controls_visibility(self) -> None:
        """Show/hide common fin sliders and twin-fin-only controls based on active fin mode."""
        enabled = bool(self.sec_fins.is_section_enabled)
        is_twin = enabled and (self.combo_fin_layout.currentText() == "twin")
        for w in self._fin_common_widgets:
            w.setVisible(enabled)
        for w in self._fin_twin_widgets:
            w.setVisible(is_twin)

    def _update_tail_controls_visibility(self) -> None:
        """Expose settings belonging to the selected architecture."""
        style = self.combo_tail_style.currentText()
        self.sliders["tail_boom_diam"].setVisible(style in {"boom_pod", "Twin-Boom"})
        self.sliders["tail_pod_frac"].setVisible(style == "boom_pod")
        for key in self._twin_controls:
            self.sliders[key].setVisible(style == "Twin-Boom")

    def _update_propulsion_controls_visibility(self, mode: str) -> None:
        """Display exclusively PropellerConfig or JetConfig section (or neither in Planeur mode)."""
        self.sec_prop.setVisible(mode == "propeller")
        self.sec_jet.setVisible(mode == "jet")
        is_edf = self.combo_jet_subtype.currentText() == "edf"
        self.chk_integrated_edf.setVisible(is_edf)
        self.edf_note.setVisible(is_edf and self.chk_integrated_edf.isChecked())
        self.sliders["edf_spacing"].setVisible(is_edf and self.chk_integrated_edf.isChecked())
        self.chk_edf_momentum.setVisible(is_edf)
        self.sliders["jet_edf_efficiency"].setVisible(is_edf)
        self.sliders["jet_tsfc"].setVisible(not is_edf)
        self.sliders["jet_fuel_mass"].setVisible(not is_edf)

    def _on_fin_mode_changed(self) -> None:
        if self._syncing:
            return
        mode_txt = str(self.combo_fin_mode.currentData() or self.combo_fin_mode.currentText())
        self._syncing = True
        try:
            if mode_txt == "Aucune":
                self.sec_fins.set_section_enabled(False)
            elif mode_txt == "Double dérive":
                self.sec_fins.set_section_enabled(True)
                self.combo_fin_layout.setCurrentText("twin")
                if self.sliders["fin_span_frac"].value < 0.10 and not self._fin_use_y_offset:
                    self.sliders["fin_span_frac"].set_value_silent(0.60)
                    half_span = max(0.25, 0.5 * float(self.sliders["span"].value))
                    self.sliders["fin_y_offset_m"].set_value_silent(0.60 * half_span)
            else:
                self.sec_fins.set_section_enabled(True)
                if self.combo_fin_layout.currentText() == "twin":
                    self.combo_fin_layout.setCurrentText("central")
            self._update_fin_controls_visibility()
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_fin_layout_changed(self) -> None:
        if self._syncing:
            return
        layout_txt = self.combo_fin_layout.currentText() or "central"
        self._syncing = True
        try:
            if not self.sec_fins.is_section_enabled:
                self._set_fin_mode_key("Aucune")
            elif layout_txt == "twin":
                self._set_fin_mode_key("Double dérive")
            else:
                self._set_fin_mode_key("Simple dérive")
            self._update_fin_controls_visibility()
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_fin_section_enabled_toggled(self) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            if not self.sec_fins.is_section_enabled:
                self._set_fin_mode_key("Aucune")
            elif self.combo_fin_layout.currentText() == "twin":
                self._set_fin_mode_key("Double dérive")
            else:
                self._set_fin_mode_key("Simple dérive")
            self._update_fin_controls_visibility()
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_tail_style_changed(self) -> None:
        if self._syncing:
            return
        self._update_tail_controls_visibility()
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_propulsion_mode_changed(self) -> None:
        if self._syncing:
            return
        mode = str(self.combo_propulsion_mode.currentData() or "none")
        self._syncing = True
        try:
            self.sec_prop.set_section_enabled(mode == "propeller")
            self.sec_jet.set_section_enabled(mode == "jet")
            self._update_propulsion_controls_visibility(mode)
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_prop_section_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        cur_mode = str(self.combo_propulsion_mode.currentData() or "none")
        target_mode = "propeller" if checked else ("jet" if cur_mode == "jet" else "none")
        self._syncing = True
        try:
            idx = self.combo_propulsion_mode.findData(target_mode)
            if idx >= 0:
                self.combo_propulsion_mode.setCurrentIndex(idx)
            if checked:
                self.sec_jet.set_section_enabled(False)
            self._update_propulsion_controls_visibility(target_mode)
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_jet_section_toggled(self, checked: bool) -> None:
        if self._syncing:
            return
        cur_mode = str(self.combo_propulsion_mode.currentData() or "none")
        target_mode = "jet" if checked else ("propeller" if cur_mode == "propeller" else "none")
        self._syncing = True
        try:
            idx = self.combo_propulsion_mode.findData(target_mode)
            if idx >= 0:
                self.combo_propulsion_mode.setCurrentIndex(idx)
            if checked:
                self.sec_prop.set_section_enabled(False)
            self._update_propulsion_controls_visibility(target_mode)
        finally:
            self._syncing = False
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_jet_subtype_changed(self) -> None:
        if self._syncing:
            return
        mode = str(self.combo_propulsion_mode.currentData() or "none")
        self._update_propulsion_controls_visibility(mode)
        self._apply_controls_to_job()
        self.jobChanged.emit(self._job)

    def _on_slider_edited(self, key: str, value: float) -> None:
        if self._syncing:
            return
        self._syncing = True
        try:
            if key in {"fin_chord", "fin_taper"}:
                self._fin_use_tip_chord = False
                c_root = max(0.01, float(self.sliders["fin_chord"].value))
                taper = max(0.15, float(self.sliders["fin_taper"].value))
                self.sliders["fin_tip_chord"].set_value_silent(c_root * taper)
            elif key == "fin_tip_chord":
                self._fin_use_tip_chord = True
                c_root = max(0.01, float(self.sliders["fin_chord"].value))
                ratio = float(np.clip(float(value) / c_root, 0.15, 1.49))
                self.sliders["fin_taper"].set_value_silent(ratio)
            elif key == "fin_span_frac":
                self._fin_use_y_offset = False
                half_span = max(0.25, 0.5 * float(self.sliders["span"].value))
                self.sliders["fin_y_offset_m"].set_value_silent(float(value) * half_span)
            elif key == "fin_y_offset_m":
                self._fin_use_y_offset = True
                half_span = max(0.25, 0.5 * float(self.sliders["span"].value))
                self.sliders["fin_span_frac"].set_value_silent(float(np.clip(float(value) / half_span, 0.0, 1.0)))
        finally:
            self._syncing = False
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
        job.mission.alpha_deg = float(self.sliders["alpha_deg"].value)
        job.mission.altitude_m = float(self.sliders["altitude_m"].value)
        job.mission.fixed_mass_kg = float(self.sliders["fixed_mass_kg"].value)
        job.mission.battery_wh = float(self.sliders["battery_wh"].value)
        job.mission.p_max_elec_w = float(self.sliders["p_max_elec_w"].value)
        job.mission.eta_total = float(self.sliders["eta_total"].value)
        job.mission.p_avionics_w = float(self.sliders["p_avionics_w"].value)
        job.mission.extra_cda_m2 = float(self.sliders["extra_cda_m2"].value)
        job.mission.endurance_speed_mode = self.combo_endurance_mode.currentText() or "fixed"
        job.mission.thickness_ratio = float(self.sliders["thickness_ratio"].value)
        job.mission.cl_max_section = float(self.sliders["cl_max_section"].value)
        job.mission.laminar_fraction = float(self.sliders["laminar_fraction"].value)
        job.mission.excess_drag = float(self.sliders["excess_drag"].value)
        job.mission.oswald_efficiency = float(self.sliders["oswald_efficiency"].value)
        job.mission.skin_density_kg_m2 = float(self.sliders["skin_density"].value)
        job.mission.ultimate_load_factor = float(self.sliders["load_factor"].value)
        job.mission.max_tip_deflection = float(self.sliders["max_deflection"].value)
        job.mission.cap_sigma_pa = float(self.sliders["cap_sigma_mpa"].value) * 1e6
        job.mission.spar_knockdown = float(self.sliders["spar_knockdown"].value)

        job.root_profile = str(self.combo_wing_profile.currentData() or self.combo_wing_profile.currentText() or job.root_profile)
        job.tip_profile = str(self.combo_tip_profile.currentData() or self.combo_tip_profile.currentText() or job.tip_profile)

        # Synchroniser les bornes/actifs depuis le tableau NSGA-II d'abord
        for row, var_key in enumerate(self._bounds_keys):
            if row >= self.bounds_table.rowCount():
                break
            lo_def, hi_def, x0_def, fr_def = job.bounds_for(var_key)
            it_lo = self.bounds_table.item(row, 1)
            it_hi = self.bounds_table.item(row, 2)
            it_act = self.bounds_table.item(row, 3)
            try:
                lo_v = float(it_lo.text().replace(",", ".")) if it_lo is not None else lo_def
            except ValueError:
                lo_v = lo_def
            try:
                hi_v = float(it_hi.text().replace(",", ".")) if it_hi is not None else hi_def
            except ValueError:
                hi_v = hi_def
            if lo_v > hi_v:
                lo_v, hi_v = hi_v, lo_v
            frozen = (it_act.checkState() != Qt.CheckState.Checked) if it_act is not None else fr_def
            x0_v = float(np.clip(x0_def, lo_v, hi_v))
            job.bounds[var_key] = [lo_v, hi_v, x0_v, bool(frozen)]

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
            if not np.isclose(sw_val, self._job.bounds_for("sweep_inner")[2]):
                _set_bound_start("sweep_inner", sw_val, strict_lo_hi=True)
                _set_bound_start("sweep_outer", sw_val, strict_lo_hi=True)
            keys = ("r1", "r2", "r3", "r4")
            taper = self.sliders["taper"].value
            if not np.isclose(taper, np.prod([self._job.bounds_for(k)[2] for k in keys])):
                ratio = float(np.clip(taper**0.25, 0.65, 1.0))
                for rk in keys:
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
        if fin_layout in {"central", "single"}:
            span_frac = 0.0
            y_off_val: float | None = None
        else:
            span_frac = float(np.clip(self.sliders["fin_span_frac"].value, 0.0, 1.0))
            if span_frac < 0.05 and not self._fin_use_y_offset:
                span_frac = 0.10
            y_off_val = float(self.sliders["fin_y_offset_m"].value) if self._fin_use_y_offset else None
        root_chord_val = float(self.sliders["fin_chord"].value)
        tip_chord_val: float | None = (
            float(np.clip(self.sliders["fin_tip_chord"].value, 0.005, 1.49 * root_chord_val))
            if self._fin_use_tip_chord
            else None
        )
        job.fins = FinConfig(
            enabled=self.sec_fins.is_section_enabled,
            layout=fin_layout,
            span_fraction=span_frac,
            y_offset_m=y_off_val,
            x_offset_fraction=float(self.sliders["fin_x_offset"].value),
            height_m=float(self.sliders["fin_height"].value),
            root_chord_m=root_chord_val,
            taper_ratio=float(self.sliders["fin_taper"].value),
            tip_chord_m=tip_chord_val,
            sweep_deg=float(self.sliders["fin_sweep"].value),
            cant_deg=float(self.sliders["fin_cant"].value),
            toe_in_deg=float(self.sliders["fin_toe_in"].value),
            airfoil_name=self.combo_fin_airfoil.currentText() or "naca0009",
            optimize_fins=bool(self.chk_optimize_fins.isChecked()),
        )

        tail_style: Any = self.combo_tail_style.currentText() or "cone"
        tail_mat: Any = self.combo_tail_material.currentText() or "carbon_composite"
        advanced = job.tail.afterbody
        if tail_style == "Twin-Boom":
            tail_style = "cone"
            if advanced is None or advanced.architecture != "twin_boom":
                advanced = AfterbodyTailConfig(architecture="twin_boom", empennage_type="h_tail")
            root_scale = self.sliders["tail_root_diam"].value / max(advanced.root_width_m, advanced.root_height_m)
            base_scale = self.sliders["tail_tip_diam"].value / max(advanced.base_width_m, advanced.base_height_m)
            advanced = replace(
                advanced,
                enabled=self.sec_tail.is_section_enabled,
                length_m=self.sliders["tail_length"].value,
                root_width_m=advanced.root_width_m * root_scale,
                root_height_m=advanced.root_height_m * root_scale,
                base_width_m=advanced.base_width_m * base_scale,
                base_height_m=advanced.base_height_m * base_scale,
                boom_diameter_m=self.sliders["tail_boom_diam"].value,
                forebody_length_m=self.sliders["forebody_length_m"].value,
                boom_length_m=self.sliders["boom_length_m"].value,
                boom_spacing_m=self.sliders["boom_spacing_m"].value,
                panel_span_m=self.sliders["panel_span_m"].value,
                panel_chord_m=self.sliders["panel_chord_m"].value,
            )
        elif advanced and advanced.architecture == "twin_boom":
            advanced = None
        elif advanced:
            advanced.enabled = self.sec_tail.is_section_enabled
        job.tail = TailConfig(
            afterbody=advanced,
            enabled=self.sec_tail.is_section_enabled,
            style=tail_style,
            length_m=float(self.sliders["tail_length"].value),
            root_diameter_m=float(self.sliders["tail_root_diam"].value),
            tip_diameter_m=float(self.sliders["tail_tip_diam"].value),
            z_offset_m=float(self.sliders["tail_z_offset"].value),
            wall_thickness_m=float(self.sliders["tail_wall_thickness"].value),
            material=tail_mat,
            boom_diameter_m=float(self.sliders["tail_boom_diam"].value),
            pod_length_fraction=float(self.sliders["tail_pod_frac"].value),
            mount_fins_on_tail=bool(self.chk_mount_fins_on_tail.isChecked()),
        )

        prop_mode: Any = str(self.combo_propulsion_mode.currentData() or "none")
        diam = float(self.sliders["prop_diameter"].value)
        hub_d = min(float(self.sliders["prop_hub_diameter"].value), 0.45 * diam)
        job.propeller = PropellerConfig(
            model=self.combo_prop_model.currentData(),
            folding=job.propeller.folding,
            motor_kv_rpm_per_volt=job.propeller.motor_kv_rpm_per_volt,
            enabled=(prop_mode == "propeller"),
            diameter_m=diam,
            pitch_m=float(self.sliders["prop_pitch"].value),
            num_blades=int(self.combo_prop_blades.currentText() or "2"),
            hub_diameter_m=max(0.005, hub_d),
            spinner_length_m=float(self.sliders["prop_spinner_length"].value),
            x_clearance_m=float(self.sliders["prop_x_clearance"].value),
            z_offset_m=float(self.sliders["prop_z_offset"].value),
            thrust_tilt_deg=float(self.sliders["prop_tilt"].value),
            motor_mass_kg=float(self.sliders["motor_mass"].value),
            prop_mass_kg=float(self.sliders["prop_mass"].value),
            esc_mass_kg=float(self.sliders["esc_mass"].value),
            ground_clearance_min_m=float(self.sliders["prop_ground_clearance"].value),
        )

        jet_sub: Any = self.combo_jet_subtype.currentText() or "micro_turbine"
        spacing = 0.0
        if jet_sub == "edf" and self.chk_integrated_edf.isChecked():
            spacing = float(self.sliders["edf_spacing"].value)
        limit = spacing / (1.12 * 1.03) if spacing else 0.40
        self.sliders["jet_inlet_diam"].set_range(0.010, min(limit, 0.40))
        self.sliders["jet_exhaust_diam"].set_range(0.010, min(limit, 0.35))
        job.jet = JetConfig(
            enabled=(prop_mode == "jet"),
            subtype=jet_sub,
            pair_spacing_m=spacing,
            edf_constant_jet_power=self.chk_edf_momentum.isChecked(),
            exhaust_velocity_ms=job.jet.exhaust_velocity_ms,
            thrust_static_n=float(self.sliders["jet_thrust"].value),
            exhaust_diameter_m=float(self.sliders["jet_exhaust_diam"].value),
            inlet_diameter_m=float(self.sliders["jet_inlet_diam"].value),
            nacelle_length_m=float(self.sliders["jet_nacelle_len"].value),
            tsfc_kg_per_ns=float(self.sliders["jet_tsfc"].value),
            fuel_mass_kg=float(self.sliders["jet_fuel_mass"].value),
            edf_efficiency=float(self.sliders["jet_edf_efficiency"].value),
            dry_mass_kg=float(self.sliders["jet_dry_mass"].value),
            x_offset_m=float(self.sliders["jet_x_offset"].value),
            z_offset_m=float(self.sliders["jet_z_offset"].value),
            thrust_tilt_deg=float(self.sliders["jet_tilt"].value),
        )
        job.set_propulsion_mode(prop_mode)

        job.mass_breakdown.enabled = bool(self.chk_mass_breakdown.isChecked())
        job.mass_breakdown.battery.mass_kg = max(0.01, float(self.sliders["battery_mass_kg"].value))
        b_lo, b_hi = job.mass_breakdown.battery_travel_bounds_m()
        job.mass_breakdown.battery.x_m = float(np.clip(self.sliders["battery_x"].value, b_lo, b_hi))

        sm_min_frac = float(self.sliders["sm_min"].value) / 100.0
        sm_max_frac = max(sm_min_frac, float(self.sliders["sm_max"].value) / 100.0)
        job.constraints.sm_min = sm_min_frac
        job.constraints.sm_max = sm_max_frac
        job.constraints.stall_ratio_min = float(self.sliders["stall_ratio_min"].value)
        job.constraints.vmax_ratio_min = float(self.sliders["vmax_ratio_min"].value)
        job.constraints.mass_max_kg = float(self.sliders["mass_max_kg"].value)
        job.constraints.cnb_min = float(self.sliders["cnb_min"].value)
        job.constraints.check_directional = bool(self.chk_check_directional.isChecked())

        selected_objs = [k for k, chk in self.objective_checks.items() if chk.isChecked()]
        if selected_objs:
            job.objectives = selected_objs

        job.resolution.spanwise = max(2, round(self.sliders["vlm_spanwise"].value))
        job.resolution.chordwise = max(2, round(self.sliders["vlm_chordwise"].value))
        job.algo.pop_size = max(4, round(self.sliders["pop_size"].value))
        job.algo.n_gen = max(2, round(self.sliders["n_gen"].value))
        job.algo.n_workers = max(0, round(self.sliders["n_workers"].value))
        job.algo.time_limit_min = max(0.0, float(self.sliders["time_limit_min"].value))
        job.cfd_criteria.max_cl_drop_pct = float(self.sliders["max_cl_drop_pct"].value)

        self._job = job
        self._refresh_derived_readouts()

    def _edit_mass_inventory(self) -> None:
        """Apply the validated draft and notify the shared Studio model."""
        dialog = MassInventoryEditor(self._job.mass_breakdown, self)
        accepted = dialog.exec() == QDialog.DialogCode.Accepted
        inventory = dialog.inventory
        dialog.deleteLater()
        if not accepted:
            return
        self._job.mass_breakdown = inventory
        self.chk_mass_breakdown.blockSignals(True)
        try:
            self.chk_mass_breakdown.setChecked(inventory.enabled)
        finally:
            self.chk_mass_breakdown.blockSignals(False)
        self._refresh_derived_readouts()
        self.jobChanged.emit(self._job)

    def _compute_live_mass_cg(self, pf: Any) -> AircraftMassBreakdown:
        """Compute mass and CG using the active mass model."""
        job = self._job
        return compute_mass_and_cg(
            pf,
            job.fins,
            job.mission,
            winglets=job.winglets,
            tail=job.tail,
            propeller=job.propeller if job.active_propulsion_mode == "propeller" else None,
            jet=job.jet if job.active_propulsion_mode == "jet" else None,
            mass_breakdown=job.mass_breakdown,
        )

    def _refresh_derived_readouts(self) -> None:
        detailed = self._job.mass_breakdown.uses_detailed_inventory
        for key in ("battery_mass_kg", "battery_x", "fixed_mass_kg"):
            self.sliders[key].setEnabled(not detailed)
        t_c, rho = _isa_atmosphere(self._job.mission.altitude_m)
        self.lbl_isa_info.setText(f"ISA : {t_c:.1f} °C | ρ = {rho:.3f} kg/m³")

        if self._job.jet.enabled:
            ve = self._job.jet.effective_exhaust_velocity_ms(rho)
            budget = max(0.0, self._job.mission.p_max_elec_w - self._job.mission.p_avionics_w)
            t_net = self._job.jet.available_thrust_n(self._job.mission.v_cruise, rho, edf_power_limit_w=budget)
            mdot = self._job.jet.static_mass_flow_kg_s(rho)
            self.lbl_jet_perf.setText(f"V_e = {ve:.0f} m/s | ṁ = {mdot:.3f} kg/s | T_net = {t_net:.1f} N")
        else:
            self.lbl_jet_perf.setText(tr("Réacteur : inactif"))

        try:
            pf = planform(decode(self._job.start(), self._job.param_mode, self._job.mission))
            if self._job.tail.enabled:
                tp = self._job.tail.mass_properties(pf)
                self.lbl_tail_mass.setText(
                    tr(f"Queue : {tp['mass_kg'] * 1e3:.0f} g | f = {self._job.tail.fineness_ratio():.1f}")
                )
            else:
                self.lbl_tail_mass.setText(tr("Queue : inactive"))

            mass = self._compute_live_mass_cg(pf)
            x_cg = mass.x_cg
            x_np_est = float(pf.x_mac_le + 0.25 * pf.mac)
            sm_pct = float((x_np_est - x_cg) / max(pf.mac, 1e-6) * 100.0)
            self.lbl_total_mass.setText(tr(f"Masse totale : {mass.total_mass:.3f} kg"))
            cg_text = f"X {x_cg * 1e3:.1f} mm"
            if detailed:
                cg_text += f" · Y {mass.y_cg * 1e3:.1f} mm · Z {mass.z_cg * 1e3:.1f} mm"
            self.lbl_xcg.setText(tr(f"Centre de gravité · {cg_text}"))
            color = "#6BBF4E" if 3.0 <= sm_pct <= 8.0 else ("#E87D0D" if 0.0 <= sm_pct <= 12.0 else "#E05252")
            self.lbl_static_margin.setText(tr(f"Marge statique SM : {sm_pct:.2f} %"))
            self.lbl_static_margin.setStyleSheet(
                f"color: {color}; font-weight: 700; font-size: 11px; padding: 1px 4px;"
            )
        except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError):
            if not math.isfinite(self._job.mission.fixed_mass_kg):
                return
