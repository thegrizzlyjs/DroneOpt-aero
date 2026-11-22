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


def _build_variables() -> list[Variable]:
    """Build the ordered catalog of all 16 optimization variables.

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


VARIABLES: list[Variable] = _build_variables()
VAR_KEYS: list[str] = [v.key for v in VARIABLES]
N_VAR = len(VARIABLES)
assert N_VAR == 16


def default_vector() -> np.ndarray:
    """Return a floating-point vector containing every default variable value.

    Returns:
        A NumPy array with one value for each entry in VARIABLES.
    """

    return np.array([v.default for v in VARIABLES], dtype=float)


def decode(x) -> dict:
    """Decode an optimization vector into named geometric quantities.

    Args:
        x: Sequence containing one value for each variable in VAR_KEYS.

    Returns:
        A dictionary describing span, chords, sweeps, twists, camber, and reflex.

    Raises:
        AssertionError: If x does not contain exactly N_VAR values.
    """
    assert len(x) == N_VAR, f"Expected {N_VAR} design variables, got {len(x)}"
    d = dict(zip(VAR_KEYS, (float(a) for a in x)))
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
class Constraints:
    """Store design constraints and optional directional-stability criteria."""

    sm_min: float = 0.05               # marge statique, fraction de la CMA
    sm_max: float = 0.15
    cg_min_frac: float = 0.10          # plage de CG autorisée, fraction de la corde d'emplanture
    cg_max_frac: float = 0.60
    alpha_min_deg: float = -2.0
    alpha_max_deg: float = 10.0
    stall_ratio_min: float = 1.30      # V_croisière / V_décrochage
    vmax_ratio_min: float = 1.15       # V_max / V_croisière
    wing_loading_max: float = 90.0     # N/m²
    mass_max_kg: float = 0.0           # 0 = désactivé
    check_directional: bool = False    # vérifie Cn_beta > cnb_min (coût +1 calcul VLM)
    cnb_min: float = 0.0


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
    resolution: Resolution = field(default_factory=Resolution)
    algo: Algo = field(default_factory=Algo)
    objectives: list[str] = field(default_factory=lambda: ["endurance", "stability", "vmax", "vstall"])
    # clé -> [min, max, valeur de départ, figé]
    bounds: dict[str, list] = field(default_factory=dict)
    name: str = "projet"

    # -- bornes ----------------------------------------------------------- #
    def bounds_for(self, key: str) -> tuple[float, float, float, bool]:
        """Resolve a variable's lower bound, upper bound, start, and frozen flag.

        Args:
            key: Design-variable identifier.

        Returns:
            A tuple of (lower, upper, starting value, frozen).
        """
        assert key in VAR_KEYS, f"Unknown design variable: {key}"
        v = next(v for v in VARIABLES if v.key == key)
        b = self.bounds.get(key)
        if b is None:
            return v.lo, v.hi, v.default, False
        lo, hi, x0, frozen = b
        return float(lo), float(hi), float(x0), bool(frozen)

    def lower(self) -> np.ndarray:
        """Return the lower bounds in optimization-vector order."""
        return np.array([self.bounds_for(k)[0] for k in VAR_KEYS])

    def upper(self) -> np.ndarray:
        """Return the upper bounds in optimization-vector order."""
        return np.array([self.bounds_for(k)[1] for k in VAR_KEYS])

    def start(self) -> np.ndarray:
        """Return the starting vector in optimization-vector order."""
        return np.array([self.bounds_for(k)[2] for k in VAR_KEYS])

    def frozen(self) -> np.ndarray:
        """Return the frozen-variable mask in optimization-vector order."""
        return np.array([self.bounds_for(k)[3] for k in VAR_KEYS])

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

        return JobConfig(
            mission=build(Mission, d.get("mission")),
            constraints=build(Constraints, d.get("constraints")),
            resolution=build(Resolution, d.get("resolution")),
            algo=build(Algo, d.get("algo")),
            objectives=list(d.get("objectives", ["endurance", "stability", "vmax", "vstall"])),
            bounds={k: list(v) for k, v in (d.get("bounds") or {}).items()},
            name=d.get("name", "projet"),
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
