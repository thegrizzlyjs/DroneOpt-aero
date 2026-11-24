"""Variables de conception, paramètres de mission, contraintes et configuration d'un calcul."""
from __future__ import annotations

import json
from dataclasses import dataclass, asdict, fields, field
from typing import Any

import numpy as np

# Stations d'envergure (fraction de la demi-envergure) où la géométrie est définie.
ETA = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

trapz = getattr(np, "trapezoid", None) or np.trapz


# --------------------------------------------------------------------------- #
# Variables de conception (16)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class Variable:
    """Describe one design variable exposed by the optimizer.

    Args:
        key: Stable identifier used in vectors and JSON configuration.
        label: Human-readable variable name.
        unit: Unit displayed in the interface.
        lo: Minimum allowed value.
        hi: Maximum allowed value.
        default: Default value used for new jobs.
        group: Interface grouping for the variable.
    """

    key: str
    label: str
    unit: str
    lo: float
    hi: float
    default: float
    group: str


def _build_legacy_variables() -> list[Variable]:
    """Build the ordered catalog of all 16 legacy optimization variables.

    Returns:
        A list of Variable definitions in the vector column order.
    """

    v = [Variable("span", "Envergure", "m", 1.0, 2.4, 1.6, "Plan")]
    chords = [
        ("c0", "Corde à l'emplanture", 0.20, 0.55, 0.36),
        ("c1", "Corde à 25 % de la demi-envergure", 0.16, 0.50, 0.30),
        ("c2", "Corde à 50 %", 0.12, 0.42, 0.24),
        ("c3", "Corde à 75 %", 0.09, 0.34, 0.17),
        ("c4", "Corde en bout d'aile", 0.07, 0.25, 0.10),
    ]
    v += [Variable(k, lab, "m", lo, hi, d, "Cordes") for k, lab, lo, hi, d in chords]
    for i in range(1, 5):
        v.append(Variable(f"sw{i}", f"Flèche du bord d'attaque, tronçon {i}", "°", 0.0, 50.0, 24.0, "Flèche"))
    for i, d in zip(range(1, 5), (-0.5, -1.5, -2.5, -3.5)):
        v.append(Variable(f"tw{i}", f"Vrillage à la station {i}", "°", -8.0, 2.0, d, "Vrillage"))
    v.append(Variable("camber", "Cambrure du profil", "% corde", 0.0, 4.0, 1.5, "Profil"))
    v.append(Variable("reflex", "Réflexe du bord de fuite", "% corde", 0.0, 3.0, 1.0, "Profil"))
    return v


def _build_smooth_variables() -> list[Variable]:
    """Build the ordered catalog of 11 regularized smooth variables."""
    return [
        Variable("span", "Envergure", "m", 1.0, 2.4, 1.6, "Plan"),
        Variable("c0", "Corde à l'emplanture", "m", 0.20, 0.55, 0.36, "Cordes"),
        Variable("r1", "Rapport de corde à 25 %", "", 0.65, 1.0, 0.8333, "Cordes"),
        Variable("r2", "Rapport de corde à 50 %", "", 0.65, 1.0, 0.6667, "Cordes"),
        Variable("r3", "Rapport de corde à 75 %", "", 0.65, 1.0, 0.70, "Cordes"),
        Variable("r4", "Rapport de corde en bout", "", 0.65, 1.0, 0.65, "Cordes"),
        Variable("sweep_inner", "Flèche intérieure", "°", 0.0, 50.0, 24.0, "Flèche"),
        Variable("sweep_outer", "Flèche extérieure", "°", 0.0, 50.0, 24.0, "Flèche"),
        Variable("tw_tip", "Vrillage en bout", "°", -8.0, 2.0, -3.5, "Vrillage"),
        Variable("camber", "Cambrure du profil", "% corde", 0.0, 4.0, 1.5, "Profil"),
        Variable("reflex", "Réflexe du bord de fuite", "% corde", 0.0, 3.0, 1.0, "Profil"),
    ]


LEGACY_VARIABLES: list[Variable] = _build_legacy_variables()
SMOOTH_VARIABLES: list[Variable] = _build_smooth_variables()
VARIABLES: list[Variable] = SMOOTH_VARIABLES
VAR_KEYS: list[str] = [v.key for v in VARIABLES]
N_VAR = len(VARIABLES)
assert N_VAR == 11


def variables_for(param_mode: str) -> list[Variable]:
    """Return the variable catalog for a parameterization mode.

    Args:
        param_mode: "smooth" or "legacy".

    Returns:
        The corresponding ordered variable definitions.
    """
    assert param_mode in {"smooth", "legacy"}
    return SMOOTH_VARIABLES if param_mode == "smooth" else LEGACY_VARIABLES


def keys_for(param_mode: str) -> list[str]:
    """Return ordered variable keys for a parameterization mode."""
    assert param_mode in {"smooth", "legacy"}
    return [v.key for v in variables_for(param_mode)]


def infer_param_mode(columns, fallback: str = "smooth") -> str:
    """Infer the geometry parameterization from history or configuration columns."""
    assert fallback in {"smooth", "legacy"}
    column_names = set(columns)
    legacy_markers = {"c1", "c2", "c3", "c4", "sw1", "sw2", "sw3", "sw4",
                      "tw1", "tw2", "tw3", "tw4"}
    smooth_markers = {"r1", "r2", "r3", "r4", "sweep_inner", "sweep_outer", "tw_tip"}
    if column_names & legacy_markers:
        return "legacy"
    if column_names & smooth_markers:
        return "smooth"
    return fallback


def default_vector(param_mode: str = "smooth") -> np.ndarray:
    """Return a floating-point vector containing every default variable value.

    Returns:
        A NumPy array with one value for each entry in VARIABLES.
    """

    return np.array([v.default for v in variables_for(param_mode)], dtype=float)


def decode(x, param_mode: str = "smooth") -> dict:
    """Decode an optimization vector into named geometric quantities.

    Args:
        x: Sequence containing one value for each variable in VAR_KEYS.

    Returns:
        A dictionary describing span, chords, sweeps, twists, camber, and reflex.

    Raises:
        AssertionError: If x does not contain exactly N_VAR values.
    """
    assert param_mode in {"smooth", "legacy"}
    keys = keys_for(param_mode)
    assert len(x) == len(keys), f"Expected {len(keys)} design variables, got {len(x)}"
    d = dict(zip(keys, (float(a) for a in x)))
    if param_mode == "smooth":
        c0 = d["c0"]
        ratios = np.array([d["r1"], d["r2"], d["r3"], d["r4"]], dtype=float)
        assert np.all((ratios >= 0.65) & (ratios <= 1.0))
        chords = np.empty(5, dtype=float)
        chords[0] = c0
        for i, ratio in enumerate(ratios, start=1):
            chords[i] = chords[i - 1] * ratio
        assert np.all(np.diff(chords) <= 0.0)
        sweeps = np.linspace(d["sweep_inner"], d["sweep_outer"], 4)
        eta = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        twists = d["tw_tip"] * eta**1.5
        return dict(
            span=d["span"],
            chords=chords,
            sweeps=sweeps,
            twists=twists,
            camber=d["camber"] / 100.0,
            reflex=d["reflex"] / 100.0,
        )
    return dict(
        span=d["span"],
        chords=np.array([d[f"c{i}"] for i in range(5)]),
        sweeps=np.array([d[f"sw{i}"] for i in range(1, 5)]),
        twists=np.array([0.0] + [d[f"tw{i}"] for i in range(1, 5)]),
        camber=d["camber"] / 100.0,
        reflex=d["reflex"] / 100.0,
    )


def planform(design: dict) -> dict:
    """Calculate planform area and aerodynamic reference quantities.

    Args:
        design: Decoded geometry dictionary.

    Returns:
        Planform coordinates and derived span, area, MAC, sweep, and taper values.
    """
    assert np.isfinite(design["span"]) and design["span"] > 0
    assert len(design["chords"]) == 5
    assert np.all(np.asarray(design["chords"]) > 0)
    assert len(design["sweeps"]) == 4
    h = design["span"] / 2.0
    y = ETA * h
    c = design["chords"]
    x_le = np.concatenate([[0.0], np.cumsum(np.tan(np.radians(design["sweeps"])) * np.diff(y))])
    yy = np.linspace(0.0, h, 201)
    cc = np.interp(yy, y, c)
    xx = np.interp(yy, y, x_le)
    S = 2.0 * trapz(cc, yy)
    mac = 2.0 / S * trapz(cc**2, yy)          # CMA = (1/S) * int_{-b/2}^{b/2} c^2 dy
    x_mac_le = 2.0 / S * trapz(xx * cc, yy)
    return dict(
        y=y, c=c, x_le=x_le, S=S, mac=mac, x_mac_le=x_mac_le,
        span=design["span"], AR=design["span"] ** 2 / S,
        taper=c[-1] / c[0],
    )


# --------------------------------------------------------------------------- #
# Mission, contraintes, discrétisation
# --------------------------------------------------------------------------- #
@dataclass
class Mission:
    """Store atmospheric, energy, aerodynamic, and structural mission parameters."""

    fixed_mass_kg: float = 1.35        # référence MH 60 : masse hors structure d'aile
    battery_wh: float = 60.0
    battery_usable: float = 0.85
    v_cruise: float = 16.0             # m/s
    endurance_speed_mode: str = "fixed"
    altitude_m: float = 100.0
    g: float = 9.81
    eta_total: float = 0.55            # rendement hélice x moteur x variateur
    p_avionics_w: float = 5.0
    p_max_elec_w: float = 250.0        # puissance électrique max disponible
    thickness_ratio: float = 0.1008     # profil MH 60
    laminar_fraction: float = 0.20     # part de couche limite laminaire (surface imprimée => faible)
    excess_drag: float = 1.10          # interstices, rugosité, charnières
    extra_cda_m2: float = 0.0005       # traînée parasite hors aile (antenne, caméra, carénage)
    cl_max_section: float = 1.12       # CLmax de référence MH 60, avec élevons relevés
    oswald_efficiency: float = 0.81     # facteur d'Oswald mesuré sur l'aile MH 60
    ultimate_load_factor: float = 5.0
    relief_factor: float = 0.10        # soulagement de flexion dû à la masse répartie
    skin_density_kg_m2: float = 0.6542 # peau + nervures imprimées, étalonné sur l'aile MH 60
    cap_density: float = 1600.0
    cap_sigma_pa: float = 600e6
    cap_E_pa: float = 120e9
    cap_min_area_m2: float = 4e-6
    max_tip_deflection: float = 0.10   # flèche en bout / demi-envergure
    spar_knockdown: float = 4.7182      # longerons réels vs idéaux, étalonné sur l'aile MH 60
    web_fraction: float = 0.25
    misc_fraction: float = 0.15


@dataclass
class MassComponent:
    """Mass, center, and provenance for an individual aircraft component."""

    name: str = "Composant [HYPOTHÈSE PROVISOIRE]"
    mass_kg: float = 0.1
    x_m: float = 0.1
    y_m: float = 0.0
    z_m: float = 0.0
    provisional: bool = True

    def __post_init__(self) -> None:
        if not self.name:
            raise ValueError("Le nom d'un composant massique ne peut pas être vide.")
        values = (self.mass_kg, self.x_m, self.y_m, self.z_m)
        if not all(np.isfinite(value) for value in values) or self.mass_kg <= 0:
            raise ValueError("La masse doit être positive et toutes les coordonnées finies.")


@dataclass
class BatteryComponent(MassComponent):
    """Battery mass properties and installation envelope."""

    name: str = "Batterie [HYPOTHÈSE PROVISOIRE]"
    mass_kg: float = 0.70
    x_m: float = 0.055
    y_m: float = 0.0
    z_m: float = 0.0
    dim_x_m: float = 0.10
    dim_y_m: float = 0.04
    dim_z_m: float = 0.025
    x_min_m: float = 0.05
    x_max_m: float = 0.25

    def __post_init__(self) -> None:
        super().__post_init__()
        dimensions = (self.dim_x_m, self.dim_y_m, self.dim_z_m)
        if not all(np.isfinite(value) and value > 0 for value in dimensions):
            raise ValueError("Les dimensions de la batterie doivent être positives et finies.")
        if not np.isfinite(self.x_min_m) or not np.isfinite(self.x_max_m):
            raise ValueError("Les limites de position batterie doivent être finies.")
        if self.x_min_m > self.x_max_m or not self.x_min_m <= self.x_m <= self.x_max_m:
            raise ValueError("Le centre de batterie doit respecter ses limites longitudinales.")


@dataclass
class MassBreakdown:
    """Discrete component inventory and wing-structure mass model.

    Default component values are illustrative placeholders, not measured aircraft data.
    """

    enabled: bool = False
    source_is_provisional: bool = True
    battery: BatteryComponent = field(default_factory=BatteryComponent)
    motor: MassComponent = field(default_factory=lambda: MassComponent(
        name="Moteur / hélice [HYPOTHÈSE PROVISOIRE]", mass_kg=0.18, x_m=0.20
    ))
    esc: MassComponent = field(default_factory=lambda: MassComponent(
        name="ESC [HYPOTHÈSE PROVISOIRE]", mass_kg=0.05, x_m=0.12
    ))
    receiver: MassComponent = field(default_factory=lambda: MassComponent(
        name="Récepteur [HYPOTHÈSE PROVISOIRE]", mass_kg=0.02, x_m=0.12
    ))
    servos: list[MassComponent] = field(default_factory=lambda: [
        MassComponent(name="Servo gauche [HYPOTHÈSE PROVISOIRE]", mass_kg=0.04, x_m=0.12, y_m=-0.20),
        MassComponent(name="Servo droit [HYPOTHÈSE PROVISOIRE]", mass_kg=0.04, x_m=0.12, y_m=0.20),
    ])
    other: MassComponent = field(default_factory=lambda: MassComponent(
        name="Câblage et charge utile [HYPOTHÈSE PROVISOIRE]", mass_kg=0.32, x_m=0.12
    ))
    structure_mode: str = "estimated"
    manual_wing_structure_mass_kg: float = 0.0
    manual_wing_structure_cg_x_m: float = 0.0
    manual_wing_structure_cg_y_m: float = 0.0
    manual_wing_structure_cg_z_m: float = 0.0

    def __post_init__(self) -> None:
        if self.structure_mode not in {"estimated", "manual"}:
            raise ValueError("structure_mode doit être 'estimated' ou 'manual'.")
        if self.structure_mode == "manual" and (
            not np.isfinite(self.manual_wing_structure_mass_kg)
            or self.manual_wing_structure_mass_kg <= 0
        ):
            raise ValueError("La masse structurelle manuelle doit être positive et finie.")
        if not all(np.isfinite(value) for value in (
            self.manual_wing_structure_cg_x_m,
            self.manual_wing_structure_cg_y_m,
            self.manual_wing_structure_cg_z_m,
        )):
            raise ValueError("Le CG structurel manuel doit être fini.")

    def components(self) -> list[MassComponent]:
        """Return all non-structural components."""
        return [self.battery, self.motor, self.esc, self.receiver, *self.servos, self.other]

    def fixed_mass_kg(self) -> float:
        return float(sum(component.mass_kg for component in self.components()))

    def fixed_cg(self) -> tuple[float, float, float]:
        components = self.components()
        mass = self.fixed_mass_kg()
        return tuple(
            float(sum(component.mass_kg * getattr(component, axis) for component in components) / mass)
            for axis in ("x_m", "y_m", "z_m")
        )


@dataclass
class WingletConfig:
    """Optional provisional winglet geometry and mass properties."""

    enabled: bool = False
    height_m: float = 0.08
    cant_angle_deg: float = 80.0
    taper_ratio: float = 0.75
    toe_in_deg: float = 10.0
    surface_density_kg_m2: float = 0.12
    root_reinforcement_mass_kg: float = 0.015
    cnb_min: float = 0.001
    source_is_provisional: bool = True

    def __post_init__(self) -> None:
        if not 0.04 <= self.height_m <= 0.15:
            raise ValueError("La hauteur de winglet doit être comprise entre 0,04 et 0,15 m.")
        if not 75.0 <= self.cant_angle_deg <= 90.0:
            raise ValueError("Le cant du winglet doit être compris entre 75° et 90°.")
        if not 0.5 <= self.taper_ratio <= 1.0:
            raise ValueError("Le taper du winglet doit être compris entre 0,5 et 1.")
        if not 0.0 <= self.toe_in_deg <= 10.0:
            raise ValueError("Le toe-in doit être compris entre 0° et 10°.")
        if (
            self.surface_density_kg_m2 <= 0
            or self.root_reinforcement_mass_kg < 0
            or self.cnb_min <= 0
        ):
            raise ValueError("Les paramètres de masse et le seuil Cn_beta doivent être valides.")

    def mass_properties(self, tip_chord_m: float, x_le_m: float) -> tuple[float, float, float, float]:
        """Return total mass and centroid for the symmetric pair of winglets."""
        span_length = self.height_m / np.sin(np.radians(self.cant_angle_deg))
        root_chord = float(tip_chord_m)
        tip_chord = root_chord * self.taper_ratio
        planform_area_one = 0.5 * (root_chord + tip_chord) * span_length
        exposed_area_pair = 4.0 * planform_area_one
        total_mass = (
            self.surface_density_kg_m2 * exposed_area_pair
            + 2.0 * self.root_reinforcement_mass_kg
        )
        x_cg = float(x_le_m + 0.4 * 0.5 * (root_chord + tip_chord))
        z_cg = 0.5 * self.height_m
        return float(total_mass), x_cg, 0.0, z_cg


@dataclass
class Constraints:
    """Store design constraints and optional directional-stability criteria."""

    sm_min: float = 0.05               # marge statique, fraction de la CMA
    sm_max: float = 0.15
    cg_min_frac: float = 0.10          # plage de CG autorisée, fraction de la corde d'emplanture
    cg_max_frac: float = 0.60
    alpha_min_deg: float = -2.0
    alpha_max_deg: float = 10.0
    stall_ratio_min: float = 1.30      # V_croisière / V_décrochage
    stall_margin: float = 1.25         # marge minimale pour la vitesse d'endurance optimale
    cl_ratio_cruise_max: float = 0.70  # charge locale maximale / clmax local en croisière
    vmax_ratio_min: float = 1.15       # V_max / V_croisière
    wing_loading_max: float = 90.0     # N/m²
    mass_max_kg: float = 0.0           # 0 = désactivé
    cm_trim_tol: float = 0.005         # tolérance sur Cm au trim (désactivée sans contrainte dédiée)
    check_trim: bool = True            # conserve la métrologie du trim; le trim est résolu par construction
    check_directional: bool = True     # vérifie Cn_beta > cnb_min en mode smooth
    cnb_min: float = 0.0              # garde directionnelle stricte selon le modèle VLM disponible
    ar_min: float = 4.0               # allongement minimal en mode smooth
    check_ar: bool = True
    cg_tolerance_mac: float = 0.015   # écart CG physique / trim toléré, fraction CMA
    check_physical_cg: bool = False   # activé seulement avec un inventaire déclaré


@dataclass
class Resolution:
    """Store the spanwise and chordwise panel resolution used by the VLM."""

    spanwise: int = 8                  # panneaux par tronçon et par demi-aile
    chordwise: int = 6


@dataclass
class Algo:
    """Store NSGA-II population, termination, and parallelism settings."""

    pop_size: int = 120
    n_gen: int = 150
    seed: int = 1
    n_workers: int = 0                 # 0 = automatique
    time_limit_min: float = 0.0        # 0 = illimité


@dataclass
class JobConfig:
    """Aggregate mission, constraint, resolution, objective, and bound settings."""

    mission: Mission = field(default_factory=Mission)
    constraints: Constraints = field(default_factory=Constraints)
    mass_breakdown: MassBreakdown = field(default_factory=MassBreakdown)
    winglets: WingletConfig = field(default_factory=WingletConfig)
    resolution: Resolution = field(default_factory=Resolution)
    algo: Algo = field(default_factory=Algo)
    objectives: list[str] = field(default_factory=lambda: ["endurance", "stability", "vmax", "vstall"])
    # clé -> [min, max, valeur de départ, figé]
    bounds: dict[str, list] = field(default_factory=dict)
    name: str = "projet"
    param_mode: str = "smooth"

    def __post_init__(self) -> None:
        """Disable new guardrails for legacy parameterizations."""
        if self.param_mode == "legacy":
            self.constraints.check_directional = False
            self.constraints.check_ar = False
        if self.param_mode == "smooth" and self.winglets.enabled:
            self.constraints.check_directional = True
            self.constraints.cnb_min = max(self.constraints.cnb_min, self.winglets.cnb_min)

    # -- bornes ----------------------------------------------------------- #
    def bounds_for(self, key: str) -> tuple[float, float, float, bool]:
        """Resolve a variable's lower bound, upper bound, start, and frozen flag.

        Args:
            key: Design-variable identifier.

        Returns:
            A tuple of (lower, upper, starting value, frozen).
        """
        assert self.param_mode in {"smooth", "legacy"}
        mode_variables = variables_for(self.param_mode)
        mode_keys = [v.key for v in mode_variables]
        assert key in mode_keys, f"Unknown design variable: {key}"
        v = next(v for v in mode_variables if v.key == key)
        b = self.bounds.get(key)
        if b is None:
            return v.lo, v.hi, v.default, False
        lo, hi, x0, frozen = b
        return float(lo), float(hi), float(x0), bool(frozen)

    def lower(self) -> np.ndarray:
        """Return the lower bounds in optimization-vector order."""
        return np.array([self.bounds_for(k)[0] for k in keys_for(self.param_mode)])

    def upper(self) -> np.ndarray:
        """Return the upper bounds in optimization-vector order."""
        return np.array([self.bounds_for(k)[1] for k in keys_for(self.param_mode)])

    def start(self) -> np.ndarray:
        """Return the starting vector in optimization-vector order."""
        return np.array([self.bounds_for(k)[2] for k in keys_for(self.param_mode)])

    def frozen(self) -> np.ndarray:
        """Return the frozen-variable mask in optimization-vector order."""
        return np.array([self.bounds_for(k)[3] for k in keys_for(self.param_mode)])

    # -- (dé)sérialisation ------------------------------------------------ #
    def to_dict(self) -> dict:
        """Serialize this configuration to a plain dictionary."""
        return asdict(self)

    def to_json(self, path: str) -> None:
        """Write this configuration to a UTF-8 JSON file.

        Args:
            path: Destination file path.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict) -> "JobConfig":
        """Create a job configuration from a dictionary.

        Args:
            d: Serialized configuration dictionary.

        Returns:
            A JobConfig instance.
        """
        assert isinstance(d, dict), "Job configuration must be a dictionary"
        def build(cls, data):
            """Build a nested dataclass while ignoring unknown dictionary keys."""
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in (data or {}).items() if k in names})

        def build_mass_breakdown(data):
            """Deserialize a component inventory while retaining old-job defaults."""
            data = dict(data or {})
            component_data = data.get("battery")
            data["battery"] = BatteryComponent(**(component_data or {}))
            for key in ("motor", "esc", "receiver", "other"):
                component_data = data.get(key)
                data[key] = MassComponent(**(component_data or {}))
            data["servos"] = [
                servo if isinstance(servo, MassComponent) else MassComponent(**servo)
                for servo in data.get("servos", MassBreakdown().servos)
            ]
            names = {f.name for f in fields(MassBreakdown)}
            return MassBreakdown(**{k: v for k, v in data.items() if k in names})

        if "param_mode" in d:
            param_mode = d["param_mode"]
        else:
            legacy_keys = set(keys_for("legacy"))
            serialized_bounds = d.get("bounds") or {}
            param_mode = "legacy" if legacy_keys.intersection(serialized_bounds) else "smooth"
        assert param_mode in {"smooth", "legacy"}

        return JobConfig(
            mission=build(Mission, d.get("mission")),
            constraints=build(Constraints, d.get("constraints")),
            mass_breakdown=build_mass_breakdown(d.get("mass_breakdown")),
            winglets=build(WingletConfig, d.get("winglets")),
            resolution=build(Resolution, d.get("resolution")),
            algo=build(Algo, d.get("algo")),
            objectives=list(d.get("objectives", ["endurance", "stability", "vmax", "vstall"])),
            bounds={k: list(v) for k, v in (d.get("bounds") or {}).items()},
            name=d.get("name", "projet"),
            param_mode=param_mode,
        )

    @staticmethod
    def from_json(path: str) -> "JobConfig":
        """Load a job configuration from a UTF-8 JSON file.

        Args:
            path: Source file path.

        Returns:
            A deserialized JobConfig instance.
        """
        with open(path, encoding="utf-8") as f:
            return JobConfig.from_dict(json.load(f))


# --------------------------------------------------------------------------- #
# Objectifs disponibles
# --------------------------------------------------------------------------- #
OBJECTIVES: dict[str, dict[str, Any]] = {
    "endurance": dict(label="Autonomie", unit="min", metric="endurance_min", maximize=True),
    "finesse": dict(label="Finesse L/D", unit="", metric="finesse", maximize=True),
    "stability": dict(label="Marge statique", unit="% CMA", metric="static_margin_pct", maximize=True),
    "vmax": dict(label="Vitesse maximale", unit="m/s", metric="vmax_ms", maximize=True),
    "vstall": dict(label="Vitesse de décrochage", unit="m/s", metric="vstall_ms", maximize=False),
    "mass": dict(label="Masse totale", unit="kg", metric="mass_kg", maximize=False),
}
