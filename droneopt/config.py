"""Variables de conception, paramètres de mission, contraintes et configuration d'un calcul."""

from __future__ import annotations

import itertools
import json
from collections.abc import Iterable, Iterator, Mapping, Sequence
from dataclasses import asdict, dataclass, field, fields, is_dataclass
from pathlib import Path
from typing import Any, Literal, cast, overload

import numpy as np
from scipy.interpolate import PchipInterpolator

from .propulsion import constant_power_edf, edf_jet_power_for_thrust
from .tail_design import AfterbodyTailConfig

# Stations d'envergure (fraction de la demi-envergure) où la géométrie est définie.
ETA = np.array([0.0, 0.25, 0.5, 0.75, 1.0])

trapz = getattr(np, "trapezoid", None) or getattr(np, "trapz")  # noqa: B009

ParamMode = Literal["smooth", "legacy"]
EnduranceSpeedMode = Literal["fixed", "optimal"]
StructureMode = Literal["estimated", "manual"]
FinLayout = Literal["central", "single", "twin"]
TailStyle = Literal["cone", "boom_pod"]
TailMaterial = Literal[
    "carbon_composite",
    "fiberglass",
    "pla_printed",
    "petg_printed",
    "aluminum",
]
PropulsionMode = Literal["propeller", "jet", "none"]
JetSubtype = Literal["micro_turbine", "edf"]

RHO_SEA_LEVEL_ISA: float = 1.225
TAIL_MATERIAL_DENSITIES_KG_M3: dict[str, float] = {
    "carbon_composite": 1550.0,
    "fiberglass": 1850.0,
    "pla_printed": 1240.0,
    "petg_printed": 1270.0,
    "aluminum": 2700.0,
}


def _require_finite(value: float, name: str) -> float:
    """Validate that a numeric value is finite and return it as float."""
    val = float(value)
    if not np.isfinite(val):
        raise ValueError(f"{name} doit être un nombre fini.")
    return val


def _require_positive(value: float, name: str) -> float:
    """Validate that a numeric value is strictly positive and finite."""
    val = _require_finite(value, name)
    if val <= 0.0:
        raise ValueError(f"{name} doit être strictement positif.")
    return val


def _require_non_negative(value: float, name: str) -> float:
    """Validate that a numeric value is non-negative and finite."""
    val = _require_finite(value, name)
    if val < 0.0:
        raise ValueError(f"{name} doit être positif ou nul.")
    return val


def _require_range(
    value: float,
    lo: float,
    hi: float,
    name: str,
    *,
    inclusive_lo: bool = True,
    inclusive_hi: bool = True,
) -> float:
    """Validate that a finite numeric value lies within [lo, hi] (or open bounds)."""
    val = _require_finite(value, name)
    ok_lo = val >= lo if inclusive_lo else val > lo
    ok_hi = val <= hi if inclusive_hi else val < hi
    if not (ok_lo and ok_hi):
        left = "[" if inclusive_lo else "]"
        right = "]" if inclusive_hi else "["
        raise ValueError(f"{name} doit être dans {left}{lo}, {hi}{right}.")
    return val


class _MappingDataclassMixin(Mapping[str, Any]):
    """Read-only mapping interface over dataclass fields for backward compatibility."""

    def _field_names(self) -> tuple[str, ...]:
        """Return declared dataclass field names for this instance."""
        if not is_dataclass(self):
            raise TypeError("Expected a dataclass instance")
        return tuple(f.name for f in fields(self))

    def __getitem__(self, key: str) -> Any:
        if key in self._field_names():
            return getattr(self, key)
        raise KeyError(key)

    def __iter__(self) -> Iterator[str]:
        return iter(self._field_names())

    def __len__(self) -> int:
        return len(self._field_names())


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

    def __post_init__(self) -> None:
        if not self.key:
            raise ValueError("La clé d'une variable ne peut pas être vide.")
        lo = _require_finite(self.lo, f"{self.key}.lo")
        hi = _require_finite(self.hi, f"{self.key}.hi")
        default = _require_finite(self.default, f"{self.key}.default")
        if not (lo <= default <= hi):
            raise ValueError(f"{self.key} : default ({default}) doit être entre {lo} et {hi}.")


@dataclass(frozen=True)
class AirfoilProfile:
    """Strictly typed aerodynamic profile parameters."""

    camber: float = 0.015
    reflex: float = 0.010
    thickness_ratio: float = 0.1008
    cl_max_section: float = 1.12
    laminar_fraction: float = 0.20
    n_points: int = 60

    def __post_init__(self) -> None:
        object.__setattr__(self, "camber", _require_range(self.camber, 0.0, 1.0, "camber"))
        object.__setattr__(self, "reflex", _require_range(self.reflex, 0.0, 1.0, "reflex"))
        object.__setattr__(
            self,
            "thickness_ratio",
            _require_range(self.thickness_ratio, 0.0, 0.5, "thickness_ratio", inclusive_lo=False),
        )
        object.__setattr__(
            self,
            "cl_max_section",
            _require_positive(self.cl_max_section, "cl_max_section"),
        )
        object.__setattr__(
            self,
            "laminar_fraction",
            _require_range(self.laminar_fraction, 0.0, 1.0, "laminar_fraction"),
        )
        n_pts = int(self.n_points)
        if n_pts < 3:
            raise ValueError("n_points doit être >= 3.")
        object.__setattr__(self, "n_points", n_pts)


@dataclass(frozen=True)
class WingDesign(_MappingDataclassMixin):
    """Strictly typed decoded wing geometry and profile parameters."""

    span: float
    chords: np.ndarray
    sweeps: np.ndarray
    twists: np.ndarray
    camber: float
    reflex: float
    eta: np.ndarray | None = None
    edf_spacing_m: float = 0.0

    def __post_init__(self) -> None:
        object.__setattr__(self, "span", _require_positive(self.span, "span"))
        chords = np.asarray(self.chords, dtype=float)
        count = 5
        if self.eta is not None:
            eta = np.asarray(self.eta, dtype=float)
            if eta.ndim != 1 or not 3 <= eta.size <= 7 or eta[0] != 0 or eta[-1] != 1 or not np.all(np.diff(eta) > 0):
                raise ValueError("Expected 3 to 7 increasing stations from zero to one")
            count = eta.size
            object.__setattr__(self, "eta", eta)
        if chords.shape != (count,) or not np.all(np.isfinite(chords)) or not np.all(chords > 0.0):
            raise ValueError("Les 5 cordes doivent être strictement positives et finies.")
        sweeps = np.asarray(self.sweeps, dtype=float)
        if (
            sweeps.shape != (count - 1,)
            or not np.all(np.isfinite(sweeps))
            or not np.all((sweeps > -89.0) & (sweeps < 89.0))
        ):
            raise ValueError("Les 4 angles de flèche doivent être finis et compris entre -89° et 89°.")
        twists = np.asarray(self.twists, dtype=float)
        if (
            twists.shape != (count,)
            or not np.all(np.isfinite(twists))
            or not np.all((twists >= -45.0) & (twists <= 45.0))
        ):
            raise ValueError("Les 5 angles de vrillage doivent être finis et compris entre -45° et 45°.")
        object.__setattr__(self, "chords", chords)
        object.__setattr__(self, "sweeps", sweeps)
        object.__setattr__(self, "twists", twists)
        object.__setattr__(self, "camber", _require_range(self.camber, 0.0, 1.0, "camber"))
        object.__setattr__(self, "reflex", _require_range(self.reflex, 0.0, 1.0, "reflex"))

    @overload
    def twist_at(self, y: np.ndarray) -> np.ndarray: ...

    @overload
    def twist_at(self, y: float) -> float: ...

    def twist_at(self, y: float | np.ndarray) -> float | np.ndarray:
        """Interpolate washout in degrees at physical spanwise positions."""
        stations = ETA if self.eta is None else self.eta
        return cast(float | np.ndarray, np.interp(np.abs(y), stations * self.span / 2, self.twists))


@dataclass(frozen=True)
class Planform(_MappingDataclassMixin):
    """Strictly typed planform coordinates and aerodynamic reference quantities."""

    y: np.ndarray
    c: np.ndarray
    x_le: np.ndarray
    S: float
    mac: float
    x_mac_le: float
    span: float
    AR: float
    taper: float

    def __post_init__(self) -> None:
        y = np.asarray(self.y, dtype=float)
        c = np.asarray(self.c, dtype=float)
        x_le = np.asarray(self.x_le, dtype=float)
        if y.ndim != 1 or y.size < 3 or c.shape != y.shape or x_le.shape != y.shape:
            raise ValueError("Les tableaux de stations de planform doivent avoir la même longueur.")
        if not (np.all(np.isfinite(y)) and np.all(np.isfinite(c)) and np.all(np.isfinite(x_le))):
            raise ValueError("Les coordonnées de planform doivent être finies.")
        if not np.all(c > 0.0):
            raise ValueError("Toutes les cordes du planform doivent être strictement positives.")
        object.__setattr__(self, "y", y)
        object.__setattr__(self, "c", c)
        object.__setattr__(self, "x_le", x_le)
        object.__setattr__(self, "S", _require_positive(self.S, "S"))
        object.__setattr__(self, "mac", _require_positive(self.mac, "mac"))
        object.__setattr__(self, "x_mac_le", _require_finite(self.x_mac_le, "x_mac_le"))
        object.__setattr__(self, "span", _require_positive(self.span, "span"))
        object.__setattr__(self, "AR", _require_positive(self.AR, "AR"))
        object.__setattr__(self, "taper", _require_positive(self.taper, "taper"))

    def get_y_at_span(self, span_fraction: float) -> float:
        """Return spanwise Y coordinate (m) for a signed fraction in [-1.0, 1.0]."""
        eta = _require_range(span_fraction, -1.0, 1.0, "span_fraction")
        return float(eta * (float(self.span) / 2.0))

    def get_x_at_span(self, span_fraction: float) -> float:
        """Return leading-edge X coordinate (m) at normalized spanwise station |eta| in [0, 1]."""
        eta_abs = abs(_require_range(span_fraction, -1.0, 1.0, "span_fraction"))
        y_abs = eta_abs * (float(self.span) / 2.0)
        return float(np.interp(y_abs, self.y, self.x_le))

    def get_chord_at_span(self, span_fraction: float) -> float:
        """Return local wing chord (m) at normalized spanwise station |eta| in [0, 1]."""
        eta_abs = abs(_require_range(span_fraction, -1.0, 1.0, "span_fraction"))
        y_abs = eta_abs * (float(self.span) / 2.0)
        return float(np.interp(y_abs, self.y, self.c))


@dataclass(frozen=True)
class BoundSpec:
    """Validated optimization bound specification for a single design variable."""

    lo: float
    hi: float
    start: float
    frozen: bool = False

    def __post_init__(self) -> None:
        lo = _require_finite(self.lo, "lo")
        hi = _require_finite(self.hi, "hi")
        start = _require_finite(self.start, "start")
        if not (lo <= start <= hi):
            raise ValueError(f"Plage de borne invalide : {lo} <= {start} <= {hi} non respecté.")
        object.__setattr__(self, "lo", lo)
        object.__setattr__(self, "hi", hi)
        object.__setattr__(self, "start", start)
        object.__setattr__(self, "frozen", bool(self.frozen))

    def to_list(self) -> list[float | bool]:
        """Convert to the [min, max, start, frozen] list format."""
        return [self.lo, self.hi, self.start, self.frozen]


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


def infer_param_mode(columns: Iterable[str], fallback: str = "smooth") -> str:
    """Infer the geometry parameterization from history or configuration columns."""
    assert fallback in {"smooth", "legacy"}
    column_names = set(columns)
    legacy_markers = {"c1", "c2", "c3", "c4", "sw1", "sw2", "sw3", "sw4", "tw1", "tw2", "tw3", "tw4"}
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


def decode(x: Sequence[float] | np.ndarray, param_mode: str = "smooth", mission: Mission | None = None) -> WingDesign:
    """Decode an optimization vector into a validated WingDesign instance.

    Args:
        x: Sequence containing one value for each variable in VAR_KEYS.
        param_mode: "smooth" or "legacy".

    Returns:
        A WingDesign describing span, chords, sweeps, twists, camber, and reflex.

    Raises:
        ValueError: If param_mode, vector length, or decoded geometry is invalid.
    """
    if param_mode not in {"smooth", "legacy"}:
        raise ValueError(f"Mode de paramétrisation invalide : {param_mode!r}")
    keys = keys_for(param_mode)
    if len(x) != len(keys):
        raise ValueError(f"Expected {len(keys)} design variables, got {len(x)}")
    d = dict(zip(keys, (float(a) for a in x)))
    spacing = mission.edf_spacing_m if mission else 0.0
    if mission is not None and mission.planform_stations:
        stations = np.asarray(mission.planform_stations, dtype=float)
        eta, leading, chord, twist = stations.T
        sweeps = np.degrees(np.arctan(np.diff(leading) / (np.diff(eta) * d["span"] / 2)))
        return WingDesign(d["span"], chord, sweeps, twist, d["camber"] / 100, d["reflex"] / 100, eta, spacing)
    if param_mode == "smooth":
        c0 = d["c0"]
        ratios = np.array([d["r1"], d["r2"], d["r3"], d["r4"]], dtype=float)
        if not np.all(np.isfinite(ratios)) or not np.all((ratios >= 0.65) & (ratios <= 1.0)):
            raise ValueError("Les rapports de corde doivent être finis et compris entre 0,65 et 1,0.")
        chords = np.empty(5, dtype=float)
        chords[0] = c0
        for i, ratio in enumerate(ratios, start=1):
            chords[i] = chords[i - 1] * ratio
        if np.any(np.diff(chords) > 0.0):
            raise ValueError("Les cordes doivent être décroissantes en mode lisse.")
        sweeps = np.linspace(d["sweep_inner"], d["sweep_outer"], 4)
        eta = np.array([0.0, 0.25, 0.5, 0.75, 1.0])
        twists = d["tw_tip"] * eta**1.5
        return WingDesign(
            span=d["span"],
            edf_spacing_m=spacing,
            chords=chords,
            sweeps=sweeps,
            twists=twists,
            camber=d["camber"] / 100.0,
            reflex=d["reflex"] / 100.0,
        )
    return WingDesign(
        span=d["span"],
        edf_spacing_m=spacing,
        chords=np.array([d[f"c{i}"] for i in range(5)]),
        sweeps=np.array([d[f"sw{i}"] for i in range(1, 5)]),
        twists=np.array([0.0] + [d[f"tw{i}"] for i in range(1, 5)]),
        camber=d["camber"] / 100.0,
        reflex=d["reflex"] / 100.0,
    )


def edf_thickness_scale(y: np.ndarray, spacing: float) -> np.ndarray:
    """Relative thickness of the common electric installation, symmetric about the centreline."""
    if not spacing:
        return np.ones_like(y, dtype=float)
    u = np.abs(y) / spacing
    return np.asarray(1 + 1.15 * np.exp(-((u / 0.96) ** 2)) + 0.65 * np.exp(-(((u - 0.5) / 0.32) ** 2)))


def planform(design: WingDesign | dict[str, Any]) -> Planform:
    """Calculate planform area and aerodynamic reference quantities.

    Args:
        design: Decoded geometry dataclass or dictionary.

    Returns:
        Planform coordinates and derived span, area, MAC, sweep, and taper values.
    """
    if isinstance(design, dict):
        design = WingDesign(
            span=design["span"],
            chords=design["chords"],
            sweeps=design["sweeps"],
            twists=design.get("twists", np.zeros_like(design["chords"])),
            eta=design.get("eta"),
            edf_spacing_m=design.get("edf_spacing_m", 0.0),
            camber=design.get("camber", 0.0),
            reflex=design.get("reflex", 0.0),
        )
    h = design.span / 2.0
    y = (ETA if design.eta is None else design.eta) * h
    c = design.chords
    x_le = np.concatenate([[0.0], np.cumsum(np.tan(np.radians(design.sweeps)) * np.diff(y))])
    if design.eta is not None:
        sampled = np.unique(np.concatenate([np.linspace(left, right, 7) for left, right in itertools.pairwise(y)]))
        # Interpolate both edges so a local extremum of the trailing edge is preserved.
        leading = PchipInterpolator(y, x_le)(sampled)
        c = PchipInterpolator(y, x_le + c)(sampled) - leading
        x_le, y = leading, sampled
    if design.edf_spacing_m:
        # Keep the native stations for twist. Sample both shoulders on the common planform.
        root = float(c[0])
        extra = np.array([design.edf_spacing_m / 2, 0.42 * root, 0.61 * root])
        stations = np.unique(np.r_[y, extra[extra < h]])
        stations = stations[np.r_[np.diff(stations) > h * 1e-4, True]]
        c = np.interp(stations, y, c)
        x_le = np.interp(stations, y, x_le)
        y = stations
        lateral = y / root
        body = np.exp(-((lateral / 0.53) ** 2)) * (1 - (y / h) ** 2)
        inset = np.maximum(0, 1 - np.abs(lateral - 0.42) / 0.19)
        x_le = x_le - 0.24 * root * body
        c = c + root * (0.55 * body - 0.14 * inset)
    yy = np.linspace(0.0, h, 201)
    cc = np.interp(yy, y, c)
    xx = np.interp(yy, y, x_le)
    S = float(2.0 * trapz(cc, yy))
    mac = float(2.0 / S * trapz(cc**2, yy))  # CMA = (1/S) * int_{-b/2}^{b/2} c^2 dy
    x_mac_le = float(2.0 / S * trapz(xx * cc, yy))
    return Planform(
        y=y,
        c=c,
        x_le=x_le,
        S=S,
        mac=mac,
        x_mac_le=x_mac_le,
        span=design.span,
        AR=float(design.span**2 / S),
        taper=float(c[-1] / c[0]),
    )


# --------------------------------------------------------------------------- #
# Mission, contraintes, discrétisation
# --------------------------------------------------------------------------- #
@dataclass
class Mission:
    """Store atmospheric, energy, aerodynamic, and structural mission parameters."""

    fixed_mass_kg: float = 1.35  # référence MH 60 : masse hors structure d'aile
    battery_wh: float = 60.0
    battery_usable: float = 0.85
    v_cruise: float = 16.0  # m/s
    alpha_deg: float = 3.0  # angle d'attaque de référence (°)
    endurance_speed_mode: str = "fixed"
    altitude_m: float = 100.0
    g: float = 9.81
    eta_total: float = 0.55  # rendement hélice x moteur x variateur
    p_avionics_w: float = 5.0
    p_max_elec_w: float = 250.0  # puissance électrique max disponible
    thickness_ratio: float = 0.1008  # profil MH 60
    laminar_fraction: float = 0.20  # part de couche limite laminaire (surface imprimée => faible)
    excess_drag: float = 1.10  # interstices, rugosité, charnières
    extra_cda_m2: float = 0.0005  # traînée parasite hors aile (antenne, caméra, carénage)
    cl_max_section: float = 1.12  # CLmax de référence MH 60, avec élevons relevés
    oswald_efficiency: float = 0.81  # facteur d'Oswald mesuré sur l'aile MH 60
    ultimate_load_factor: float = 5.0
    relief_factor: float = 0.10  # soulagement de flexion dû à la masse répartie
    skin_density_kg_m2: float = 0.6542  # peau + nervures imprimées, étalonné sur l'aile MH 60
    cap_density: float = 1600.0
    cap_sigma_pa: float = 600e6
    cap_E_pa: float = 120e9
    cap_min_area_m2: float = 4e-6
    max_tip_deflection: float = 0.10  # flèche en bout / demi-envergure
    spar_knockdown: float = 4.7182  # longerons réels vs idéaux, étalonné sur l'aile MH 60
    web_fraction: float = 0.25
    misc_fraction: float = 0.15
    planform_stations: list[list[float]] = field(default_factory=list)
    # Derived by JobConfig for the mission-based geometry API.
    edf_spacing_m: float = 0.0

    def __post_init__(self) -> None:
        """Validate mission scalars and optional [eta, leading edge, chord, twist] stations."""
        if self.planform_stations:
            stations = np.asarray(self.planform_stations, dtype=float)
            if (
                stations.ndim != 2
                or stations.shape[1] != 4
                or not 3 <= len(stations) <= 7
                or not np.isfinite(stations).all()
                or stations[0, 0] != 0
                or stations[-1, 0] != 1
                or stations[0, 1] != 0
                or not np.all(np.diff(stations[:, 0]) > 0)
                or min(stations[:, 2]) <= 0
            ):
                raise ValueError("Invalid multi-station planform")
        numeric_fields = (
            self.fixed_mass_kg,
            self.battery_wh,
            self.battery_usable,
            self.v_cruise,
            self.alpha_deg,
            self.altitude_m,
            self.g,
            self.eta_total,
            self.p_avionics_w,
            self.p_max_elec_w,
            self.thickness_ratio,
            self.laminar_fraction,
            self.excess_drag,
            self.extra_cda_m2,
            self.cl_max_section,
            self.oswald_efficiency,
            self.ultimate_load_factor,
            self.relief_factor,
            self.skin_density_kg_m2,
            self.cap_density,
            self.cap_sigma_pa,
            self.cap_E_pa,
            self.cap_min_area_m2,
            self.max_tip_deflection,
            self.spar_knockdown,
            self.web_fraction,
            self.misc_fraction,
        )
        if not all(np.isfinite(v) for v in numeric_fields):
            raise ValueError("Tous les paramètres numériques de Mission doivent être finis.")
        if self.fixed_mass_kg <= 0.0 or self.battery_wh <= 0.0 or not 0.0 < self.battery_usable <= 1.0:
            raise ValueError("Masse fixe, capacité et fraction utile de batterie doivent être valides.")
        if self.v_cruise <= 0.0 or self.endurance_speed_mode not in {"fixed", "optimal"}:
            raise ValueError("Vitesse de croisière ou mode d'endurance invalide.")
        if not -30.0 <= float(self.alpha_deg) <= 30.0:
            raise ValueError("Angle d'attaque de référence (alpha_deg) doit être dans [-30, 30]°.")
        if not 0.0 <= self.altitude_m < 44000.0 or self.g <= 0.0:
            raise ValueError("Altitude ou gravité invalide.")
        if not 0.0 < self.eta_total <= 1.0 or self.p_avionics_w < 0.0 or self.p_max_elec_w <= 0.0:
            raise ValueError("Paramètres de propulsion invalides.")
        if not 0.0 < self.thickness_ratio < 1.0 or not 0.0 <= self.laminar_fraction <= 1.0:
            raise ValueError("Paramètres de profil (épaisseur / laminarité) invalides.")
        if self.excess_drag <= 0.0 or self.extra_cda_m2 < 0.0 or self.cl_max_section <= 0.0:
            raise ValueError("Paramètres aérodynamiques de mission invalides.")
        if not 0.0 < self.oswald_efficiency <= 1.0:
            raise ValueError("Le facteur d'Oswald doit être dans ]0, 1].")
        if (
            self.ultimate_load_factor <= 0.0
            or not 0.0 <= self.relief_factor < 1.0
            or self.skin_density_kg_m2 <= 0.0
            or self.cap_density <= 0.0
            or self.cap_sigma_pa <= 0.0
            or self.cap_E_pa <= 0.0
            or self.cap_min_area_m2 < 0.0
            or self.max_tip_deflection <= 0.0
            or self.spar_knockdown <= 0.0
            or self.web_fraction < 0.0
            or self.misc_fraction < 0.0
        ):
            raise ValueError("Paramètres structurels de mission invalides.")

    @property
    def areal_structural_density(self) -> float:
        """Surface structural density (kg/m^2) used for wing skin and vertical fins."""
        return float(self.skin_density_kg_m2)

    @property
    def payload_mass_kg(self) -> float:
        """Alias for fixed payload/avionics mass (kg)."""
        return float(self.fixed_mass_kg)

    @payload_mass_kg.setter
    def payload_mass_kg(self, value: float) -> None:
        """Set the fixed payload mass in kilograms."""
        self.fixed_mass_kg = _require_positive(value, "payload_mass_kg")

    def to_profile(self, camber: float = 0.0, reflex: float = 0.0) -> AirfoilProfile:
        """Build a validated AirfoilProfile from mission aerodynamic properties."""
        return AirfoilProfile(
            camber=camber,
            reflex=reflex,
            thickness_ratio=self.thickness_ratio,
            cl_max_section=self.cl_max_section,
            laminar_fraction=self.laminar_fraction,
        )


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

    def update(self, *, mass_kg: float, x_m: float, y_m: float, z_m: float) -> None:
        """Update mass and coordinates with strict validation."""
        new_mass = _require_positive(mass_kg, f"{self.name}.mass_kg")
        new_x = _require_finite(x_m, f"{self.name}.x_m")
        new_y = _require_finite(y_m, f"{self.name}.y_m")
        new_z = _require_finite(z_m, f"{self.name}.z_m")
        self.mass_kg = new_mass
        self.x_m = new_x
        self.y_m = new_y
        self.z_m = new_z


MASS_INVENTORY_CATEGORIES = {
    "airframe": "Cellule",
    "controls": "Commandes",
    "electric_propulsion": "Propulsion électrique",
    "power": "Alimentation",
    "avionics": "Électronique embarquée",
    "wiring": "Câblage",
    "landing_protection": "Atterrissage et protection",
    "civil_payload": "Charge utile civile",
    "assembly_finish": "Assemblage et finition",
    "variable": "Éléments variables",
}


@dataclass(frozen=True)
class MassInventoryItem:
    """A lot of identical parts represented at their common center of mass."""

    category: str
    name: str
    unit_mass_kg: float
    x_m: float
    y_m: float = 0.0
    z_m: float = 0.0
    quantity: int = 1
    installed: bool = True
    provisional: bool = True

    def __post_init__(self) -> None:
        """Reject unknown categories and invalid quantities or physical values."""
        if not isinstance(self.category, str) or self.category not in MASS_INVENTORY_CATEGORIES:
            raise ValueError(f"Ensemble massique inconnu : {self.category!r}")
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("Le nom du composant est obligatoire.")
        if type(self.quantity) is not int or self.quantity < 1:
            raise ValueError("La quantité doit être un entier positif.")
        if not isinstance(self.installed, bool) or not isinstance(self.provisional, bool):
            raise ValueError("Les états installé et estimé doivent être booléens.")
        mass = _require_positive(self.unit_mass_kg, "Masse unitaire")
        try:
            _require_positive(mass * self.quantity, "Masse du lot")
        except OverflowError as exc:
            raise ValueError("Masse du lot hors limites numériques.") from exc
        object.__setattr__(self, "unit_mass_kg", mass)
        for axis in ("x_m", "y_m", "z_m"):
            object.__setattr__(self, axis, _require_finite(getattr(self, axis), axis))

    @property
    def mass_kg(self) -> float:
        """Return the combined mass of the lot in kilograms."""
        return self.unit_mass_kg * self.quantity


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
        if self.x_min_m < 0.0:
            raise ValueError("La position minimale de la batterie ne peut pas être négative.")
        if self.x_min_m > self.x_max_m or not self.x_min_m <= self.x_m <= self.x_max_m:
            raise ValueError("Le centre de batterie doit respecter ses limites longitudinales.")


@dataclass
class BatteryBay:
    """Physical geometry envelope of the fuselage/wing battery bay."""

    x_min_m: float = 0.02
    x_max_m: float = 0.30
    width_m: float = 0.06
    height_m: float = 0.035

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate that bay bounds and cross-section dimensions are physical."""
        x_min = _require_non_negative(self.x_min_m, "BatteryBay.x_min_m")
        x_max = _require_finite(self.x_max_m, "BatteryBay.x_max_m")
        if x_max <= x_min:
            raise ValueError("La baie batterie doit avoir x_max_m > x_min_m.")
        self.x_min_m = x_min
        self.x_max_m = x_max
        self.width_m = _require_positive(self.width_m, "BatteryBay.width_m")
        self.height_m = _require_positive(self.height_m, "BatteryBay.height_m")

    @property
    def length_m(self) -> float:
        """Available longitudinal length of the battery bay in meters."""
        return float(self.x_max_m - self.x_min_m)

    def fits_battery(self, battery: BatteryComponent) -> bool:
        """Return True if the battery outer dimensions fit inside the bay."""
        return bool(
            battery.dim_x_m <= self.length_m + 1e-12
            and battery.dim_y_m <= self.width_m + 1e-12
            and battery.dim_z_m <= self.height_m + 1e-12
        )

    def center_x_bounds(self, battery: BatteryComponent) -> tuple[float, float]:
        """Return admissible battery center longitudinal bounds [x_lo, x_hi] inside the bay."""
        half_len = 0.5 * float(battery.dim_x_m)
        return float(self.x_min_m + half_len), float(self.x_max_m - half_len)


@dataclass(frozen=True)
class CGAlignmentResult:
    """Result of sliding the battery within its bay to match the trim CG."""

    total_mass_kg: float
    trim_cg_x_m: float
    physical_cg_x_m: float
    physical_cg_y_m: float
    physical_cg_z_m: float
    cg_error_m: float
    cg_error_mac: float
    battery_x_required_m: float
    battery_x_opt_m: float
    battery_x_travel_min_m: float
    battery_x_travel_max_m: float
    battery_fits_bay: bool
    battery_within_travel: bool
    cg_aligned: bool


@dataclass(frozen=True)
class InertiaTensor:
    """Global aircraft moments and product of inertia about the center of gravity."""

    Ixx_kg_m2: float
    Iyy_kg_m2: float
    Izz_kg_m2: float
    Ixz_kg_m2: float

    def to_dict(self) -> dict[str, float]:
        """Return a plain dictionary representation of the inertia tensor."""
        return {
            "Ixx_kg_m2": float(self.Ixx_kg_m2),
            "Iyy_kg_m2": float(self.Iyy_kg_m2),
            "Izz_kg_m2": float(self.Izz_kg_m2),
            "Ixz_kg_m2": float(self.Ixz_kg_m2),
        }


@dataclass
class MassBreakdown:
    """Discrete component inventory and wing-structure mass model.

    Default component values are illustrative placeholders, not measured aircraft data.
    """

    enabled: bool = False
    source_is_provisional: bool = True
    battery_bay: BatteryBay | None = None
    hardware_config_path: str | None = None
    battery: BatteryComponent = field(default_factory=BatteryComponent)
    motor: MassComponent = field(
        default_factory=lambda: MassComponent(name="Moteur / hélice [HYPOTHÈSE PROVISOIRE]", mass_kg=0.18, x_m=0.20)
    )
    esc: MassComponent = field(
        default_factory=lambda: MassComponent(name="ESC [HYPOTHÈSE PROVISOIRE]", mass_kg=0.05, x_m=0.12)
    )
    receiver: MassComponent = field(
        default_factory=lambda: MassComponent(name="Récepteur [HYPOTHÈSE PROVISOIRE]", mass_kg=0.02, x_m=0.12)
    )
    servos: list[MassComponent] = field(
        default_factory=lambda: [
            MassComponent(name="Servo gauche [HYPOTHÈSE PROVISOIRE]", mass_kg=0.04, x_m=0.12, y_m=-0.20),
            MassComponent(name="Servo droit [HYPOTHÈSE PROVISOIRE]", mass_kg=0.04, x_m=0.12, y_m=0.20),
        ]
    )
    other: MassComponent = field(
        default_factory=lambda: MassComponent(
            name="Câblage et charge utile [HYPOTHÈSE PROVISOIRE]", mass_kg=0.32, x_m=0.12
        )
    )
    structure_mode: str = "estimated"
    manual_wing_structure_mass_kg: float = 0.0
    manual_wing_structure_cg_x_m: float = 0.0
    manual_wing_structure_cg_y_m: float = 0.0
    manual_wing_structure_cg_z_m: float = 0.0
    propeller_mass: float = 0.0
    motor_mass: float = 0.0
    esc_mass: float = 0.0
    detailed: bool = False
    items: list[MassInventoryItem] = field(default_factory=list)

    def __post_init__(self) -> None:
        self.validate()

    def validate(self) -> None:
        """Validate inventory structure, component types, and battery/structure bounds."""
        if not isinstance(self.detailed, bool):
            raise ValueError("Le mode détaillé doit être booléen.")
        if any(not isinstance(item, MassInventoryItem) for item in self.items):
            raise ValueError("Chaque ligne doit être un composant d’inventaire détaillé.")
        if self.detailed:
            total = sum(item.mass_kg for item in self.items if item.installed)
            _require_positive(total, "Masse totale installée de l’inventaire détaillé")
        if not isinstance(self.battery, BatteryComponent):
            raise ValueError("La batterie doit être une instance de BatteryComponent.")
        if self.battery_bay is not None:
            if not isinstance(self.battery_bay, BatteryBay):
                raise ValueError("battery_bay doit être une instance de BatteryBay.")
            self.battery_bay.validate()
            if not self.battery_bay.fits_battery(self.battery):
                raise ValueError("La batterie dépasse les cotes physiques de sa baie.")
        for comp in (self.motor, self.esc, self.receiver, self.other, *self.servos):
            if not isinstance(comp, MassComponent):
                raise ValueError("Chaque composant de l'inventaire doit être un MassComponent.")
        if not self.servos:
            raise ValueError("L'inventaire doit contenir au moins un servo.")
        if self.structure_mode not in {"estimated", "manual"}:
            raise ValueError("structure_mode doit être 'estimated' ou 'manual'.")
        if not np.isfinite(self.manual_wing_structure_mass_kg) or self.manual_wing_structure_mass_kg < 0:
            raise ValueError("La masse structurelle manuelle ne peut pas être négative ou non finie.")
        if self.structure_mode == "manual" and self.manual_wing_structure_mass_kg <= 0:
            raise ValueError("La masse structurelle manuelle doit être strictement positive en mode manuel.")
        if not all(
            np.isfinite(value)
            for value in (
                self.manual_wing_structure_cg_x_m,
                self.manual_wing_structure_cg_y_m,
                self.manual_wing_structure_cg_z_m,
            )
        ):
            raise ValueError("Le CG structurel manuel doit être fini.")
        self.propeller_mass = _require_non_negative(self.propeller_mass, "MassBreakdown.propeller_mass")
        self.motor_mass = _require_non_negative(self.motor_mass, "MassBreakdown.motor_mass")
        self.esc_mass = _require_non_negative(self.esc_mass, "MassBreakdown.esc_mass")
        if not np.isfinite(self.battery.x_min_m) or not np.isfinite(self.battery.x_max_m):
            raise ValueError("Les limites de position batterie doivent être finies.")
        if self.battery.x_min_m < 0.0 or self.battery.x_min_m > self.battery.x_max_m:
            raise ValueError("La plage longitudinale de la batterie est invalide (x_min > x_max ou < 0).")
        travel_lo, travel_hi = self.battery_travel_bounds_m()
        if travel_lo > travel_hi:
            raise ValueError("La plage utile du centre batterie dans sa baie est vide (x_min > x_max).")

    @property
    def uses_detailed_inventory(self) -> bool:
        """Return whether the installed items define the aircraft mass."""
        return self.enabled and self.detailed

    def category_totals_kg(self) -> dict[str, float]:
        """Sum installed masses by category."""
        totals = dict.fromkeys(MASS_INVENTORY_CATEGORIES, 0.0)
        for item in self.items:
            if item.installed:
                totals[item.category] += item.mass_kg
        return totals

    def non_battery_components(self) -> list[MassComponent]:
        """Return all fixed-position non-structural components excluding the battery."""
        return [self.motor, self.esc, self.receiver, *self.servos, self.other]

    def components(self) -> list[MassComponent | MassInventoryItem]:
        """Return the installed detailed items or historical component list."""
        if self.uses_detailed_inventory:
            return [item for item in self.items if item.installed]
        return [self.battery, *self.non_battery_components()]

    def battery_travel_bounds_m(self) -> tuple[float, float]:
        """Return effective [x_min, x_max] bounds for the battery center of mass."""
        lo = float(self.battery.x_min_m)
        hi = float(self.battery.x_max_m)
        if self.battery_bay is not None:
            bay_lo, bay_hi = self.battery_bay.center_x_bounds(self.battery)
            lo = max(lo, bay_lo)
            hi = min(hi, bay_hi)
        return float(lo), float(hi)

    def solve_cg_alignment(
        self,
        *,
        trim_cg_x_m: float,
        mac_m: float,
        structure_mass_kg: float,
        structure_cg_m: tuple[float, float, float],
        winglet_mass_kg: float = 0.0,
        winglet_cg_m: tuple[float, float, float] = (0.0, 0.0, 0.0),
        extra_components: list[MassComponent] | None = None,
        cg_tolerance_mac: float = 0.01,
    ) -> CGAlignmentResult:
        """Slide the battery within its bay to match trim_cg_x_m as closely as possible."""
        trim_x = _require_finite(trim_cg_x_m, "trim_cg_x_m")
        mac = _require_positive(mac_m, "mac_m")
        struct_m = _require_non_negative(structure_mass_kg, "structure_mass_kg")
        wlet_m = _require_non_negative(winglet_mass_kg, "winglet_mass_kg")
        tol_mac = _require_positive(cg_tolerance_mac, "cg_tolerance_mac")

        m_bat = float(self.battery.mass_kg)
        non_bat = self.non_battery_components()
        m_non_bat = sum(float(c.mass_kg) for c in non_bat) + struct_m + wlet_m
        if extra_components:
            m_non_bat += sum(float(c.mass_kg) for c in extra_components)
        total_mass = m_bat + m_non_bat

        mx_non_bat = (
            sum(float(c.mass_kg) * float(c.x_m) for c in non_bat)
            + struct_m * float(structure_cg_m[0])
            + wlet_m * float(winglet_cg_m[0])
        )
        my_non_bat = (
            sum(float(c.mass_kg) * float(c.y_m) for c in non_bat)
            + struct_m * float(structure_cg_m[1])
            + wlet_m * float(winglet_cg_m[1])
        )
        mz_non_bat = (
            sum(float(c.mass_kg) * float(c.z_m) for c in non_bat)
            + struct_m * float(structure_cg_m[2])
            + wlet_m * float(winglet_cg_m[2])
        )
        if extra_components:
            mx_non_bat += sum(float(c.mass_kg) * float(c.x_m) for c in extra_components)
            my_non_bat += sum(float(c.mass_kg) * float(c.y_m) for c in extra_components)
            mz_non_bat += sum(float(c.mass_kg) * float(c.z_m) for c in extra_components)

        x_bat_req = float((total_mass * trim_x - mx_non_bat) / m_bat)
        travel_lo, travel_hi = self.battery_travel_bounds_m()
        fits_bay = self.battery_bay.fits_battery(self.battery) if self.battery_bay is not None else True
        if not fits_bay or travel_lo > travel_hi:
            return CGAlignmentResult(
                total_mass_kg=float(total_mass),
                trim_cg_x_m=trim_x,
                physical_cg_x_m=float("nan"),
                physical_cg_y_m=float("nan"),
                physical_cg_z_m=float("nan"),
                cg_error_m=float("inf"),
                cg_error_mac=float("inf"),
                battery_x_required_m=x_bat_req,
                battery_x_opt_m=float("nan"),
                battery_x_travel_min_m=travel_lo,
                battery_x_travel_max_m=travel_hi,
                battery_fits_bay=False,
                battery_within_travel=False,
                cg_aligned=False,
            )

        x_bat_opt = float(np.clip(x_bat_req, travel_lo, travel_hi))
        phys_x = float((mx_non_bat + m_bat * x_bat_opt) / total_mass)
        phys_y = float((my_non_bat + m_bat * float(self.battery.y_m)) / total_mass)
        phys_z = float((mz_non_bat + m_bat * float(self.battery.z_m)) / total_mass)
        cg_error_m = float(abs(phys_x - trim_x))
        cg_error_mac = float(cg_error_m / mac)
        within_travel = bool(travel_lo - 1e-12 <= x_bat_req <= travel_hi + 1e-12)
        cg_aligned = bool(cg_error_mac <= tol_mac + 1e-12)
        return CGAlignmentResult(
            total_mass_kg=float(total_mass),
            trim_cg_x_m=trim_x,
            physical_cg_x_m=phys_x,
            physical_cg_y_m=phys_y,
            physical_cg_z_m=phys_z,
            cg_error_m=cg_error_m,
            cg_error_mac=cg_error_mac,
            battery_x_required_m=x_bat_req,
            battery_x_opt_m=x_bat_opt,
            battery_x_travel_min_m=travel_lo,
            battery_x_travel_max_m=travel_hi,
            battery_fits_bay=True,
            battery_within_travel=within_travel,
            cg_aligned=cg_aligned,
        )

    def to_rows(self, *, battery_x_override_m: float | None = None) -> list[dict[str, Any]]:
        """Serialize non-structural components into tabular rows for display or editing."""
        rows: list[dict[str, Any]] = []
        for component in self.components():
            x_val = (
                float(battery_x_override_m)
                if component is self.battery and battery_x_override_m is not None and np.isfinite(battery_x_override_m)
                else component.x_m
            )
            rows.append(
                {
                    "Composant": component.name,
                    "Masse (kg)": component.mass_kg,
                    "X (m)": x_val,
                    "Y (m)": component.y_m,
                    "Z (m)": component.z_m,
                }
            )
            if isinstance(component, MassInventoryItem):
                rows[-1].update(
                    Ensemble=MASS_INVENTORY_CATEGORIES[component.category],
                    Quantité=component.quantity,
                    Estimé=component.provisional,
                )
        return rows

    @staticmethod
    def from_hardware_dict(data: dict[str, Any], *, source_path: str | None = None) -> MassBreakdown:
        """Build a validated MassBreakdown from an external hardware configuration dictionary."""
        if not isinstance(data, dict):
            raise ValueError("La configuration matériel doit être un objet JSON.")

        def pick(fr_key: str, en_key: str) -> Any:
            """Prefer the French hardware field and accept its English alias."""
            return data[fr_key] if fr_key in data else data.get(en_key)

        provisional = bool(data.get("source_is_provisional", False))
        detailed = data.get("detailed", False)
        items = [MassInventoryItem(**item) for item in data.get("items", [])]
        bay_raw = pick("baie_batterie", "battery_bay")
        if detailed and bay_raw is None:
            return MassBreakdown(enabled=True, detailed=detailed, items=items, hardware_config_path=source_path)
        if not isinstance(bay_raw, dict):
            raise ValueError(
                "La configuration matériel doit définir 'baie_batterie' (x_min_m, x_max_m, width_m, height_m)."
            )
        bay = BatteryBay(
            x_min_m=float(bay_raw["x_min_m"]),
            x_max_m=float(bay_raw["x_max_m"]),
            width_m=float(bay_raw["width_m"]),
            height_m=float(bay_raw["height_m"]),
        )

        bat_raw = pick("batterie", "battery")
        if not isinstance(bat_raw, dict):
            raise ValueError("La configuration matériel doit définir 'batterie'.")
        dim_x = float(bat_raw["dim_x_m"])
        dim_y = float(bat_raw["dim_y_m"])
        dim_z = float(bat_raw["dim_z_m"])
        bay_lo = bay.x_min_m + 0.5 * dim_x
        bay_hi = bay.x_max_m - 0.5 * dim_x
        x_min_m = float(bat_raw.get("x_min_m", bay_lo))
        x_max_m = float(bat_raw.get("x_max_m", bay_hi))
        x_m = float(bat_raw.get("x_m", 0.5 * (x_min_m + x_max_m)))
        battery = BatteryComponent(
            name=str(bat_raw.get("name", "Batterie")),
            mass_kg=float(bat_raw["mass_kg"]),
            x_m=x_m,
            y_m=float(bat_raw.get("y_m", 0.0)),
            z_m=float(bat_raw.get("z_m", 0.0)),
            dim_x_m=dim_x,
            dim_y_m=dim_y,
            dim_z_m=dim_z,
            x_min_m=x_min_m,
            x_max_m=x_max_m,
            provisional=provisional,
        )

        def build_component(fr_key: str, en_key: str, default_name: str) -> MassComponent:
            """Parse mass in kg and body-frame coordinates in metres."""
            raw = pick(fr_key, en_key)
            if not isinstance(raw, dict):
                raise ValueError(f"Composant matériel obligatoire manquant : '{fr_key}'.")
            return MassComponent(
                name=str(raw.get("name", default_name)),
                mass_kg=float(raw["mass_kg"]),
                x_m=float(raw["x_m"]),
                y_m=float(raw.get("y_m", 0.0)),
                z_m=float(raw.get("z_m", 0.0)),
                provisional=provisional,
            )

        motor = build_component("moteur", "motor", "Moteur / hélice")
        esc = build_component("esc", "esc", "ESC")
        receiver = build_component("recepteur", "receiver", "Récepteur")

        servos_raw = pick("servos", "servos")
        if not isinstance(servos_raw, list) or not servos_raw:
            raise ValueError("La configuration matériel doit définir une liste non vide 'servos'.")
        servos = [
            MassComponent(
                name=str(item.get("name", f"Servo {idx + 1}")),
                mass_kg=float(item["mass_kg"]),
                x_m=float(item["x_m"]),
                y_m=float(item.get("y_m", 0.0)),
                z_m=float(item.get("z_m", 0.0)),
                provisional=provisional,
            )
            for idx, item in enumerate(servos_raw)
        ]

        other_raw = pick("autres", "other")
        if isinstance(other_raw, dict):
            other = MassComponent(
                name=str(other_raw.get("name", "Câblage et charge utile")),
                mass_kg=float(other_raw["mass_kg"]),
                x_m=float(other_raw["x_m"]),
                y_m=float(other_raw.get("y_m", 0.0)),
                z_m=float(other_raw.get("z_m", 0.0)),
                provisional=provisional,
            )
        else:
            other = MassComponent(
                name="Câblage et charge utile",
                mass_kg=0.05,
                x_m=0.12,
                provisional=provisional,
            )

        struct_raw = data.get("structure") or {}
        if not isinstance(struct_raw, dict):
            raise ValueError("'structure' doit être un objet JSON.")
        structure_mode = str(struct_raw.get("mode", struct_raw.get("structure_mode", "estimated")))
        manual_mass = float(struct_raw.get("manual_wing_structure_mass_kg", 0.0))
        manual_x = float(struct_raw.get("manual_wing_structure_cg_x_m", 0.0))
        manual_y = float(struct_raw.get("manual_wing_structure_cg_y_m", 0.0))
        manual_z = float(struct_raw.get("manual_wing_structure_cg_z_m", 0.0))

        return MassBreakdown(
            enabled=True,
            source_is_provisional=provisional,
            battery_bay=bay,
            hardware_config_path=source_path,
            battery=battery,
            motor=motor,
            esc=esc,
            receiver=receiver,
            servos=servos,
            other=other,
            structure_mode=structure_mode,
            manual_wing_structure_mass_kg=manual_mass,
            manual_wing_structure_cg_x_m=manual_x,
            manual_wing_structure_cg_y_m=manual_y,
            manual_wing_structure_cg_z_m=manual_z,
            detailed=detailed,
            items=items,
        )

    @staticmethod
    def from_hardware_json(path: str | Path) -> MassBreakdown:
        """Load and validate an external hardware configuration JSON file."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        return MassBreakdown.from_hardware_dict(data, source_path=str(p))

    def to_hardware_dict(self, *, cg_tolerance_mac: float = 0.01) -> dict[str, Any]:
        """Serialize component inventory and battery bay to the external hardware JSON schema."""
        bay = self.battery_bay or BatteryBay(
            x_min_m=max(0.0, self.battery.x_min_m - 0.5 * self.battery.dim_x_m),
            x_max_m=self.battery.x_max_m + 0.5 * self.battery.dim_x_m,
            width_m=max(0.06, self.battery.dim_y_m + 0.01),
            height_m=max(0.035, self.battery.dim_z_m + 0.005),
        )

        def comp_dict(c: MassComponent) -> dict[str, Any]:
            """Serialize a component in kilograms and body-frame metres."""
            return {
                "name": c.name,
                "mass_kg": float(c.mass_kg),
                "x_m": float(c.x_m),
                "y_m": float(c.y_m),
                "z_m": float(c.z_m),
            }

        return {
            "schema_version": 1,
            "detailed": self.uses_detailed_inventory,
            "items": [asdict(item) for item in self.items],
            "source_is_provisional": bool(self.source_is_provisional),
            "cg_tolerance_mac": float(cg_tolerance_mac),
            "baie_batterie": {
                "x_min_m": float(bay.x_min_m),
                "x_max_m": float(bay.x_max_m),
                "width_m": float(bay.width_m),
                "height_m": float(bay.height_m),
            },
            "batterie": {
                **comp_dict(self.battery),
                "dim_x_m": float(self.battery.dim_x_m),
                "dim_y_m": float(self.battery.dim_y_m),
                "dim_z_m": float(self.battery.dim_z_m),
                "x_min_m": float(self.battery.x_min_m),
                "x_max_m": float(self.battery.x_max_m),
            },
            "moteur": comp_dict(self.motor),
            "esc": comp_dict(self.esc),
            "recepteur": comp_dict(self.receiver),
            "servos": [comp_dict(s) for s in self.servos],
            "autres": comp_dict(self.other),
            "structure": {
                "mode": self.structure_mode,
                "manual_wing_structure_mass_kg": float(self.manual_wing_structure_mass_kg),
                "manual_wing_structure_cg_x_m": float(self.manual_wing_structure_cg_x_m),
                "manual_wing_structure_cg_y_m": float(self.manual_wing_structure_cg_y_m),
                "manual_wing_structure_cg_z_m": float(self.manual_wing_structure_cg_z_m),
            },
        }

    def to_hardware_json(self, path: str | Path, *, cg_tolerance_mac: float = 0.01) -> None:
        """Write the external hardware configuration to a UTF-8 JSON file."""
        Path(path).write_text(
            json.dumps(
                self.to_hardware_dict(cg_tolerance_mac=cg_tolerance_mac),
                indent=2,
                ensure_ascii=False,
            ),
            encoding="utf-8",
        )

    def update_from_rows(self, rows: list[dict[str, Any]]) -> None:
        """Validate and apply edited tabular rows to the non-structural components."""
        if self.uses_detailed_inventory:
            raise ValueError("Modifiez les lignes dans l’éditeur d’inventaire détaillé.")
        comps = self.components()
        if len(rows) != len(comps):
            raise ValueError(f"Attendu {len(comps)} composants, reçu {len(rows)}.")
        for component, row in zip(comps, rows):
            assert isinstance(component, MassComponent)
            component.update(
                mass_kg=float(row["Masse (kg)"]),
                x_m=float(row["X (m)"]),
                y_m=float(row["Y (m)"]),
                z_m=float(row["Z (m)"]),
            )

    def fixed_mass_kg(self) -> float:
        """Return the installed inventory mass in kilograms."""
        return float(sum(component.mass_kg for component in self.components()))

    def fixed_cg(self) -> tuple[float, float, float]:
        """Return the installed inventory center in the aircraft coordinate system."""
        components = self.components()
        mass = self.fixed_mass_kg()
        if mass <= 0.0 or not np.isfinite(mass):
            raise ValueError("La masse totale de l’inventaire doit être positive et finie.")
        return (
            float(sum(component.mass_kg * component.x_m for component in components) / mass),
            float(sum(component.mass_kg * component.y_m for component in components) / mass),
            float(sum(component.mass_kg * component.z_m for component in components) / mass),
        )

    def compute_inertia(
        self,
        *,
        cg_m: tuple[float, float, float],
        structure_mass_kg: float,
        structure_cg_m: tuple[float, float, float],
        structure_inertia_cg: tuple[float, float, float] = (0.0, 0.0, 0.0),
        extra_components: list[MassComponent] | None = None,
        battery_x_override_m: float | None = None,
    ) -> InertiaTensor:
        """Compute global moments and product of inertia about cg_m using parallel-axis theorem."""
        cg_x, cg_y, cg_z = (float(cg_m[0]), float(cg_m[1]), float(cg_m[2]))
        ixx = float(structure_inertia_cg[0])
        iyy = float(structure_inertia_cg[1])
        izz = float(structure_inertia_cg[2])
        ixz = 0.0

        dx_s = float(structure_cg_m[0]) - cg_x
        dy_s = float(structure_cg_m[1]) - cg_y
        dz_s = float(structure_cg_m[2]) - cg_z
        m_struct = float(structure_mass_kg)
        ixx += m_struct * (dy_s**2 + dz_s**2)
        iyy += m_struct * (dx_s**2 + dz_s**2)
        izz += m_struct * (dx_s**2 + dy_s**2)
        ixz += m_struct * dx_s * dz_s

        all_components = [*self.components(), *(extra_components or [])]
        for component in all_components:
            x_pos = (
                float(battery_x_override_m)
                if component is self.battery and battery_x_override_m is not None and np.isfinite(battery_x_override_m)
                else float(component.x_m)
            )
            dx = x_pos - cg_x
            dy = float(component.y_m) - cg_y
            dz = float(component.z_m) - cg_z
            m_comp = float(component.mass_kg)
            ixx += m_comp * (dy**2 + dz**2)
            iyy += m_comp * (dx**2 + dz**2)
            izz += m_comp * (dx**2 + dy**2)
            ixz += m_comp * dx * dz

        return InertiaTensor(
            Ixx_kg_m2=float(ixx),
            Iyy_kg_m2=float(iyy),
            Izz_kg_m2=float(izz),
            Ixz_kg_m2=float(ixz),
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
        numeric = (
            self.height_m,
            self.cant_angle_deg,
            self.taper_ratio,
            self.toe_in_deg,
            self.surface_density_kg_m2,
            self.root_reinforcement_mass_kg,
            self.cnb_min,
        )
        if not all(np.isfinite(v) for v in numeric):
            raise ValueError("Tous les paramètres numériques des winglets doivent être finis.")
        if not 0.04 <= self.height_m <= 0.15:
            raise ValueError("La hauteur de winglet doit être comprise entre 0,04 et 0,15 m.")
        if not 75.0 <= self.cant_angle_deg <= 90.0:
            raise ValueError("Le cant du winglet doit être compris entre 75° et 90°.")
        if not 0.5 <= self.taper_ratio <= 1.0:
            raise ValueError("Le taper du winglet doit être compris entre 0,5 et 1.")
        if not 0.0 <= self.toe_in_deg <= 10.0:
            raise ValueError("Le toe-in doit être compris entre 0° et 10°.")
        if self.surface_density_kg_m2 <= 0 or self.root_reinforcement_mass_kg < 0 or self.cnb_min <= 0:
            raise ValueError("Les paramètres de masse et le seuil Cn_beta doivent être valides.")

    def single_winglet_properties(
        self, tip_chord_m: float, x_le_m: float, half_span_m: float = 0.0
    ) -> tuple[float, float, float, float]:
        """Return mass and physical (x, |y|, z) centroid for one right-hand winglet."""
        cant_rad = np.radians(self.cant_angle_deg)
        span_length = self.height_m / np.sin(cant_rad)
        root_chord = float(tip_chord_m)
        lam = float(self.taper_ratio)
        tip_chord = root_chord * lam
        planform_area_one = 0.5 * (root_chord + tip_chord) * span_length
        exposed_area_one = 2.0 * planform_area_one
        m_surf = float(self.surface_density_kg_m2 * exposed_area_one)
        m_reinf = float(self.root_reinforcement_mass_kg)
        m_one = m_surf + m_reinf

        s_bar = (1.0 + 2.0 * lam) / (3.0 * (1.0 + lam))
        z_surf = s_bar * self.height_m
        y_surf = float(half_span_m) + z_surf / np.tan(cant_rad)
        c_bar = (2.0 / 3.0) * root_chord * (1.0 + lam + lam**2) / (1.0 + lam)
        x_surf = float(x_le_m) + 0.4 * c_bar

        x_reinf = float(x_le_m) + 0.4 * root_chord
        y_reinf = float(half_span_m)
        z_reinf = 0.0

        x_cg = (m_surf * x_surf + m_reinf * x_reinf) / m_one
        y_cg_abs = (m_surf * y_surf + m_reinf * y_reinf) / m_one
        z_cg = (m_surf * z_surf + m_reinf * z_reinf) / m_one
        return float(m_one), float(x_cg), float(y_cg_abs), float(z_cg)

    def mass_properties(
        self, tip_chord_m: float, x_le_m: float, half_span_m: float = 0.0
    ) -> tuple[float, float, float, float]:
        """Return total mass and centroid for the symmetric pair of winglets."""
        m_one, x_cg, _, z_cg = self.single_winglet_properties(tip_chord_m, x_le_m, half_span_m)
        return float(2.0 * m_one), float(x_cg), 0.0, float(z_cg)

    def components(self, tip_chord_m: float, x_le_m: float, half_span_m: float) -> list[MassComponent]:
        """Return individual left and right winglet MassComponents with real Y and Z."""
        m_one, x_cg, y_cg_abs, z_cg = self.single_winglet_properties(tip_chord_m, x_le_m, half_span_m)
        tag = " (estimation provisoire)" if self.source_is_provisional else ""
        return [
            MassComponent(
                name=f"Winglets — gauche{tag}",
                mass_kg=m_one,
                x_m=x_cg,
                y_m=-y_cg_abs,
                z_m=z_cg,
                provisional=self.source_is_provisional,
            ),
            MassComponent(
                name=f"Winglets — droit{tag}",
                mass_kg=m_one,
                x_m=x_cg,
                y_m=y_cg_abs,
                z_m=z_cg,
                provisional=self.source_is_provisional,
            ),
        ]


@dataclass
class Constraints:
    """Store design constraints and optional directional-stability criteria."""

    sm_min: float = 0.05  # marge statique, fraction de la CMA
    sm_max: float = 0.15
    cg_min_frac: float = 0.10  # plage de CG autorisée, fraction de la corde d'emplanture
    cg_max_frac: float = 0.60
    alpha_min_deg: float = -2.0
    alpha_max_deg: float = 10.0
    stall_ratio_min: float = 1.30  # V_croisière / V_décrochage
    stall_margin: float = 1.25  # marge minimale pour la vitesse d'endurance optimale
    cl_ratio_cruise_max: float = 0.70  # charge locale maximale / clmax local en croisière
    vmax_ratio_min: float = 1.15  # V_max / V_croisière
    wing_loading_max: float = 90.0  # N/m²
    mass_max_kg: float = 0.0  # 0 = désactivé
    cm_trim_tol: float = 0.005  # tolérance sur Cm au trim (désactivée sans contrainte dédiée)
    check_trim: bool = True  # conserve la métrologie du trim; le trim est résolu par construction
    check_directional: bool = True  # vérifie Cn_beta > cnb_min en mode smooth
    cnb_min: float = 0.0  # garde directionnelle stricte selon le modèle VLM disponible
    ar_min: float = 4.0  # allongement minimal en mode smooth
    check_ar: bool = True
    cg_tolerance_mac: float = 0.01  # écart CG physique / trim toléré, fraction CMA (±1 % CMA)
    check_physical_cg: bool = False  # activé automatiquement dès que l'inventaire est actif

    def __post_init__(self) -> None:
        numeric = (
            self.sm_min,
            self.sm_max,
            self.cg_min_frac,
            self.cg_max_frac,
            self.alpha_min_deg,
            self.alpha_max_deg,
            self.stall_ratio_min,
            self.stall_margin,
            self.cl_ratio_cruise_max,
            self.vmax_ratio_min,
            self.wing_loading_max,
            self.mass_max_kg,
            self.cm_trim_tol,
            self.cnb_min,
            self.ar_min,
            self.cg_tolerance_mac,
        )
        if not all(np.isfinite(v) for v in numeric):
            raise ValueError("Toutes les bornes de contraintes doivent être finies.")
        if self.sm_min > self.sm_max:
            raise ValueError("La marge statique min doit être <= max.")
        if not 0.0 <= self.cg_min_frac <= self.cg_max_frac <= 1.0:
            raise ValueError("La plage de CG doit être dans [0, 1] avec min <= max.")
        if self.alpha_min_deg > self.alpha_max_deg:
            raise ValueError("L'incidence de trim min doit être <= max.")
        if (
            self.stall_ratio_min <= 0.0
            or self.stall_margin <= 1.0
            or self.cl_ratio_cruise_max <= 0.0
            or self.vmax_ratio_min <= 0.0
            or self.wing_loading_max <= 0.0
            or self.mass_max_kg < 0.0
            or self.cm_trim_tol < 0.0
            or self.ar_min < 1.0
            or self.cg_tolerance_mac <= 0.0
        ):
            raise ValueError("Certaines contraintes de conception ont des valeurs non physiques.")


@dataclass
class Resolution:
    """Store the spanwise and chordwise panel resolution used by the VLM."""

    spanwise: int = 8  # panneaux par tronçon et par demi-aile
    chordwise: int = 6

    def __post_init__(self) -> None:
        if self.spanwise < 1 or self.chordwise < 1:
            raise ValueError("La résolution VLM doit être >= 1 en envergure et en corde.")


PROFILE_WEIGHTS = {
    "Équilibré": (0.30, 0.25, 0.25, 0.20),
    "Docile": (0.10, 0.15, 0.10, 0.65),
    "Autonomie": (0.25, 0.60, 0.05, 0.10),
    "Vitesse": (0.15, 0.05, 0.70, 0.10),
}


@dataclass
class Algo:
    """Store NSGA-II population, termination, and parallelism settings."""

    pop_size: int = 120
    n_gen: int = 150
    seed: int = 1
    n_workers: int = 0  # 0 = automatique
    time_limit_min: float = 0.0  # 0 = illimité
    profile: str | None = None

    def __post_init__(self) -> None:
        if self.profile is not None and self.profile not in PROFILE_WEIGHTS:
            raise ValueError("Profil d’optimisation inconnu.")
        if self.pop_size < 2 or self.n_gen < 1 or self.seed < 0 or self.n_workers < 0:
            raise ValueError("Les paramètres entiers de l'algorithme sont invalides.")
        if not np.isfinite(self.time_limit_min) or self.time_limit_min < 0.0:
            raise ValueError("La durée maximale doit être >= 0 et finie.")


@dataclass
class FinConfig:
    """Parametric vertical stabilizer (single/central or symmetric twin fins) configuration."""

    enabled: bool = False
    layout: FinLayout = "central"
    span_fraction: float = 0.0
    x_offset_fraction: float = 0.5
    height_m: float = 0.15
    root_chord_m: float = 0.12
    taper_ratio: float = 0.6
    sweep_deg: float = 25.0
    cant_deg: float = 0.0
    toe_in_deg: float = 0.0
    airfoil_name: str = "naca0009"
    optimize_fins: bool = False
    cnb_min: float = 0.001
    y_offset_m: float | None = None
    tip_chord_m: float | None = None

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        if self.layout not in {"central", "single", "twin"}:
            raise ValueError(f"layout de dérive invalide : {self.layout!r} ('central', 'single' ou 'twin' attendu).")
        self.span_fraction = _require_range(self.span_fraction, 0.0, 1.0, "FinConfig.span_fraction")
        self.x_offset_fraction = _require_range(self.x_offset_fraction, -0.5, 2.0, "FinConfig.x_offset_fraction")
        self.height_m = _require_range(self.height_m, 0.0, 2.0, "FinConfig.height_m", inclusive_lo=False)
        self.root_chord_m = _require_range(self.root_chord_m, 0.0, 2.0, "FinConfig.root_chord_m", inclusive_lo=False)
        if self.tip_chord_m is not None:
            tip_c = _require_range(
                self.tip_chord_m,
                0.0,
                1.5 * self.root_chord_m,
                "FinConfig.tip_chord_m",
                inclusive_lo=False,
            )
            self.tip_chord_m = tip_c
            self.taper_ratio = float(tip_c / self.root_chord_m)
        else:
            self.taper_ratio = _require_range(self.taper_ratio, 0.0, 1.5, "FinConfig.taper_ratio", inclusive_lo=False)
        if self.y_offset_m is not None:
            self.y_offset_m = _require_range(self.y_offset_m, 0.0, 5.0, "FinConfig.y_offset_m")
        self.sweep_deg = _require_range(
            self.sweep_deg, -75.0, 75.0, "FinConfig.sweep_deg", inclusive_lo=False, inclusive_hi=False
        )
        self.cant_deg = _require_range(
            self.cant_deg, -75.0, 75.0, "FinConfig.cant_deg", inclusive_lo=False, inclusive_hi=False
        )
        self.toe_in_deg = _require_range(self.toe_in_deg, -30.0, 30.0, "FinConfig.toe_in_deg")
        self.airfoil_name = str(self.airfoil_name).strip()
        if not self.airfoil_name:
            raise ValueError("FinConfig.airfoil_name ne peut pas être vide.")
        af_lower = self.airfoil_name.lower()
        if len(af_lower) == 8 and af_lower.startswith("naca") and af_lower[4:].isdigit():
            if af_lower[4:6] != "00":
                raise ValueError(
                    f"FinConfig.airfoil_name doit être un profil symétrique NACA00xx (reçu {self.airfoil_name!r})."
                )
            thickness_pct = int(af_lower[6:8])
            if not (4 <= thickness_pct <= 30):
                raise ValueError(f"Épaisseur relative NACA00xx hors bornes [4%, 30%] : {self.airfoil_name!r}.")
        self.optimize_fins = bool(self.optimize_fins)
        self.cnb_min = _require_positive(self.cnb_min, "FinConfig.cnb_min")

    @property
    def is_single(self) -> bool:
        """Return True when configured as a single central fin ('central' or 'single')."""
        return self.layout in {"central", "single"}

    @property
    def is_twin(self) -> bool:
        """Return True when configured as symmetric twin fins ('twin')."""
        return self.layout == "twin"

    @property
    def num_fins(self) -> int:
        """Number of fins defined by the layout (1 for central/single, 2 for twin)."""
        return 1 if self.is_single else 2

    @property
    def active_count(self) -> int:
        """Active fin count (0 when disabled)."""
        return self.num_fins if self.enabled else 0

    @property
    def effective_span_fraction(self) -> float:
        """Effective spanwise fraction (always 0.0 for single/central layout)."""
        return 0.0 if self.is_single else float(self.span_fraction)

    @property
    def resolved_tip_chord_m(self) -> float:
        """Effective tip chord (m) derived from root_chord_m and taper_ratio."""
        return float(self.root_chord_m * self.taper_ratio)

    def resolve_y_offset_m(self, half_span_m: float) -> float:
        """Return lateral half-spacing |y_fin| (m) for the given wing half-span."""
        h_span = _require_positive(half_span_m, "half_span_m")
        if self.is_single:
            return 0.0
        if self.y_offset_m is not None:
            return float(min(self.y_offset_m, h_span))
        return float(self.span_fraction * h_span)

    def twin_mount(
        self, plan: Planform | Mapping[str, Any], *, requested_y: float | None = None
    ) -> tuple[float, float] | None:
        """Fit both unscaled root footprints to the common chord across their width."""
        y, le, chord = (np.asarray(plan[k], dtype=float) for k in ("y", "x_le", "c"))
        requested = self.resolve_y_offset_m(float(y[-1])) if requested_y is None else abs(requested_y)
        name = self.airfoil_name.lower()
        thickness = int(name[-2:]) / 100 if name.startswith("naca00") and name[-2:].isdigit() else 0.30
        toe = np.radians(self.toe_in_deg)
        radius = self.root_chord_m * thickness * 0.52
        width = radius + self.root_chord_m * abs(np.sin(toe))
        # Reserve space on both sides of the centreline and at the wing tip.
        if 2 * width >= y[-1]:
            return None
        target = float(np.clip(requested, width, y[-1] - width))
        # Test all planform kinks inside the footprint, including EDF shoulders.
        stations = np.linspace(target, width, 97)
        left, right = stations - width, stations + width
        front, back = le + 0.05 * chord, le + 0.92 * chord
        lo = np.maximum(np.interp(left, y, front), np.interp(right, y, front))
        hi = np.minimum(np.interp(left, y, back), np.interp(right, y, back))
        inside = (left[:, None] <= y) & (y <= right[:, None])
        lo = np.maximum(lo, np.max(np.where(inside, front, -np.inf), axis=1))
        hi = np.minimum(hi, np.min(np.where(inside, back, np.inf), axis=1))
        pad = radius * abs(np.sin(toe))
        lo += pad
        hi -= self.root_chord_m * np.cos(toe) + pad
        fits = np.flatnonzero(hi >= lo)
        if not len(fits):
            return None
        i = fits[0]
        station = float(stations[i])
        desired = np.interp(station, y, le + self.x_offset_fraction * chord)
        return float(np.clip(desired, lo[i], hi[i])), station

    def resolve_span_fraction(self, half_span_m: float) -> float:
        """Return normalized spanwise fraction |y_fin| / (b/2) in [0, 1]."""
        h_span = _require_positive(half_span_m, "half_span_m")
        if self.is_single:
            return 0.0
        return float(min(1.0, self.resolve_y_offset_m(h_span) / h_span))

    def single_fin_area_m2(self) -> float:
        """Projected planform area S_fin = 0.5 * height * root_chord * (1 + taper) for one fin."""
        return float(0.5 * self.height_m * self.root_chord_m * (1.0 + self.taper_ratio))

    def wetted_area_m2(self) -> float:
        """Total wetted surface area (2 sides x N_fins x S_fin), or 0.0 when disabled."""
        if not self.enabled:
            return 0.0
        return float(2.0 * self.num_fins * self.single_fin_area_m2())

    def mac_m(self) -> float:
        """Mean aerodynamic chord of a single trapezoidal fin."""
        lam = float(self.taper_ratio)
        return float((2.0 / 3.0) * self.root_chord_m * (1.0 + lam + lam**2) / (1.0 + lam))

    def tail_volume_coefficient(
        self,
        plan: Planform | Mapping[str, Any],
        x_cg_m: float,
        *,
        tail: TailConfig | None = None,
    ) -> float:
        """Compute vertical tail volume coefficient V_v = (S_v_eff * l_v) / (S * b)."""
        if not self.enabled:
            return 0.0
        x_cg = _require_finite(x_cg_m, "x_cg_m")
        s_wing = float(plan.S) if isinstance(plan, Planform) else float(plan["S"])
        b_wing = float(plan.span) if isinstance(plan, Planform) else float(plan["span"])
        props = self.mass_properties(plan, 1.0, tail=tail)
        l_v = float(props["x_ac_fin_m"]) - x_cg
        cant_rad = float(np.radians(0.0 if self.is_single else self.cant_deg))
        s_v_eff = float(self.num_fins * self.single_fin_area_m2() * (np.cos(cant_rad) ** 2))
        return float((s_v_eff * l_v) / max(s_wing * b_wing, 1e-12))

    def mass_properties(
        self,
        plan: Planform | Mapping[str, Any],
        surface_density_kg_m2: float,
        *,
        z_wing_surface_m: float = 0.0,
        tail: TailConfig | None = None,
    ) -> dict[str, Any]:
        """Compute total fin mass, wetted area, aerodynamic center, and individual centroids."""
        sigma = _require_positive(surface_density_kg_m2, "surface_density_kg_m2")
        z_surf = _require_finite(z_wing_surface_m, "z_wing_surface_m")
        if not self.enabled:
            return {
                "num_fins": 0,
                "s_fin_m2": 0.0,
                "s_wet_fins_m2": 0.0,
                "mass_total_kg": 0.0,
                "mass_single_kg": 0.0,
                "x_le_fin_m": 0.0,
                "x_cg_fin_m": 0.0,
                "x_ac_fin_m": 0.0,
                "y_root_abs_m": 0.0,
                "y_cg_abs_m": 0.0,
                "z_cg_fin_m": 0.0,
                "y_positions_m": [],
            }

        half_span = float(plan.span) / 2.0 if isinstance(plan, Planform) else float(plan["span"]) / 2.0
        eta_eff = self.resolve_span_fraction(half_span)
        y_root_abs = self.resolve_y_offset_m(half_span)
        if isinstance(plan, Planform):
            x_wing_root = plan.get_x_at_span(eta_eff)
            c_local = plan.get_chord_at_span(eta_eff)
            x_te_center = float(plan.x_le[0]) + float(plan.c[0])
        else:
            x_wing_root = float(np.interp(y_root_abs, plan["y"], plan["x_le"]))
            c_local = float(np.interp(y_root_abs, plan["y"], plan["c"]))
            x_te_center = float(plan["x_le"][0]) + float(plan["c"][0])

        s_fin = self.single_fin_area_m2()
        s_wet_fins = 2.0 * self.num_fins * s_fin
        mass_total = float(s_wet_fins * sigma)
        mass_single = float(mass_total / self.num_fins)

        if tail is not None and tail.enabled and tail.mount_fins_on_tail and self.is_single:
            x_fin_le = float(x_te_center + tail.length_m - self.root_chord_m)
            z_base = float(z_surf + tail.z_offset_m + 0.5 * tail.tip_diameter_m)
        else:
            x_fin_le = float(x_wing_root + self.x_offset_fraction * c_local)
            if self.is_twin and (mount := self.twin_mount(plan)) is not None:
                x_fin_le, y_root_abs = mount
            z_base = float(z_surf)

        c_mac_fin = self.mac_m()
        x_cg_fin = float(x_fin_le + 0.4 * c_mac_fin)

        lam = float(self.taper_ratio)
        h_mac = float(self.height_m * (1.0 + 2.0 * lam) / (3.0 * (1.0 + lam)))
        x_ac_fin = float(x_fin_le + h_mac * float(np.tan(np.radians(self.sweep_deg))) + 0.25 * c_mac_fin)

        cant_rad = float(np.radians(self.cant_deg))
        z_cg_fin = float(z_base + 0.45 * self.height_m * np.cos(cant_rad))

        if self.is_single:
            y_cg_abs = 0.0
            y_positions = [0.0]
        else:
            y_cg_abs = float(y_root_abs + 0.45 * self.height_m * np.sin(cant_rad))
            y_positions = [-y_cg_abs, y_cg_abs]

        return {
            "num_fins": self.num_fins,
            "s_fin_m2": float(s_fin),
            "s_wet_fins_m2": float(s_wet_fins),
            "mass_total_kg": mass_total,
            "mass_single_kg": mass_single,
            "x_le_fin_m": x_fin_le,
            "x_cg_fin_m": x_cg_fin,
            "x_ac_fin_m": x_ac_fin,
            "y_root_abs_m": float(y_root_abs),
            "y_cg_abs_m": float(y_cg_abs),
            "z_cg_fin_m": z_cg_fin,
            "y_positions_m": y_positions,
        }

    def components(
        self,
        plan: Planform | Mapping[str, Any],
        surface_density_kg_m2: float,
        *,
        z_wing_surface_m: float = 0.0,
        tail: TailConfig | None = None,
    ) -> list[MassComponent]:
        """Return discrete MassComponent entries for enabled single/central or twin vertical fins."""
        if not self.enabled:
            return []
        props = self.mass_properties(
            plan,
            surface_density_kg_m2,
            z_wing_surface_m=z_wing_surface_m,
            tail=tail,
        )
        m_one = props["mass_single_kg"]
        x_cg = props["x_cg_fin_m"]
        z_cg = props["z_cg_fin_m"]
        if self.is_single:
            return [
                MassComponent(
                    name="Dérive centrale",
                    mass_kg=m_one,
                    x_m=x_cg,
                    y_m=0.0,
                    z_m=z_cg,
                    provisional=False,
                )
            ]
        y_abs = props["y_cg_abs_m"]
        return [
            MassComponent(
                name="Dérive — gauche",
                mass_kg=m_one,
                x_m=x_cg,
                y_m=-y_abs,
                z_m=z_cg,
                provisional=False,
            ),
            MassComponent(
                name="Dérive — droit",
                mass_kg=m_one,
                x_m=x_cg,
                y_m=y_abs,
                z_m=z_cg,
                provisional=False,
            ),
        ]


@dataclass
class TailConfig:
    """Parametric rear tail cone or boom-pod body attached to the wing center section."""

    enabled: bool = False
    style: TailStyle = "cone"
    length_m: float = 0.35
    root_diameter_m: float = 0.065
    tip_diameter_m: float = 0.028
    z_offset_m: float = 0.0
    wall_thickness_m: float = 0.0015
    material: TailMaterial = "carbon_composite"
    material_density_kg_m3: float | None = None
    boom_diameter_m: float = 0.018
    pod_length_fraction: float = 0.35
    root_overlap_m: float = 0.03
    mount_fins_on_tail: bool = False

    afterbody: AfterbodyTailConfig | None = None

    def __post_init__(self) -> None:
        """Restore serialized advanced sections and synchronize legacy dimensions."""
        if isinstance(self.afterbody, dict):
            self.afterbody = AfterbodyTailConfig(**self.afterbody)
        if self.afterbody is not None:
            self.enabled = self.afterbody.enabled
            self.length_m = self.afterbody.length_m
            self.root_diameter_m = max(self.afterbody.root_height_m, self.afterbody.root_width_m)
            self.tip_diameter_m = max(self.afterbody.base_height_m, self.afterbody.base_width_m)
        self.enabled = bool(self.enabled)
        if self.style not in {"cone", "boom_pod"}:
            raise ValueError(f"TailConfig.style invalide : {self.style!r} ('cone' ou 'boom_pod' attendu).")
        self.length_m = _require_range(self.length_m, 0.03, 3.0, "TailConfig.length_m")
        self.root_diameter_m = _require_range(self.root_diameter_m, 0.006, 0.80, "TailConfig.root_diameter_m")
        self.tip_diameter_m = _require_range(self.tip_diameter_m, 0.004, 0.80, "TailConfig.tip_diameter_m")
        self.z_offset_m = _require_range(self.z_offset_m, -0.50, 0.50, "TailConfig.z_offset_m")
        self.wall_thickness_m = _require_range(self.wall_thickness_m, 0.0002, 0.05, "TailConfig.wall_thickness_m")
        if self.material not in TAIL_MATERIAL_DENSITIES_KG_M3:
            raise ValueError(
                f"TailConfig.material invalide : {self.material!r} "
                f"(attendu dans {sorted(TAIL_MATERIAL_DENSITIES_KG_M3)})."
            )
        if self.material_density_kg_m3 is not None:
            self.material_density_kg_m3 = _require_range(
                self.material_density_kg_m3, 100.0, 10000.0, "TailConfig.material_density_kg_m3"
            )
        self.boom_diameter_m = _require_range(self.boom_diameter_m, 0.004, 0.40, "TailConfig.boom_diameter_m")
        self.pod_length_fraction = _require_range(
            self.pod_length_fraction, 0.15, 0.70, "TailConfig.pod_length_fraction"
        )
        self.root_overlap_m = _require_range(self.root_overlap_m, 0.0, 0.25, "TailConfig.root_overlap_m")
        self.mount_fins_on_tail = bool(self.mount_fins_on_tail)

    @property
    def effective_density_kg_m3(self) -> float:
        """Return material volumetric density in kg/m^3."""
        if self.material_density_kg_m3 is not None:
            return float(self.material_density_kg_m3)
        return float(TAIL_MATERIAL_DENSITIES_KG_M3[self.material])

    def radius_profile(self, u: np.ndarray) -> np.ndarray:
        """Return outer radius r(u) (m) along dimensionless axial coordinate u in [0, 1]."""
        u_arr = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        if self.afterbody is not None:
            return self.afterbody.axes(u_arr)[1]
        r_root = 0.5 * float(self.root_diameter_m)
        r_tip = 0.5 * float(self.tip_diameter_m)
        if self.style == "cone":
            return cast(np.ndarray, r_root + (r_tip - r_root) * u_arr)

        # "boom_pod": smooth root fairing -> slender cylindrical boom -> rear propulsion pod
        r_boom = min(0.5 * float(self.boom_diameter_m), r_root)
        u_fair_end = 0.15
        u_pod_start = max(u_fair_end + 0.10, 1.0 - float(self.pod_length_fraction))
        r_pod_max = max(r_boom, 0.5 * max(self.tip_diameter_m, 0.75 * self.root_diameter_m))

        r_out = np.full_like(u_arr, r_boom, dtype=float)
        fair_mask = u_arr < u_fair_end
        if np.any(fair_mask):
            s = u_arr[fair_mask] / u_fair_end
            r_out[fair_mask] = r_boom + (r_root - r_boom) * 0.5 * (1.0 + np.cos(np.pi * s))

        pod_mask = u_arr > u_pod_start
        if np.any(pod_mask):
            s = (u_arr[pod_mask] - u_pod_start) / max(1.0 - u_pod_start, 1e-6)
            # Smoothly expand from boom to pod max near s=0.35, then taper to r_tip at s=1.0
            r_mid = r_boom + (r_pod_max - r_boom) * np.sin(np.pi * np.clip(s / 0.70, 0.0, 0.5))
            taper_mask = s > 0.35
            r_seg = r_mid.copy()
            if np.any(taper_mask):
                st = (s[taper_mask] - 0.35) / 0.65
                r_seg[taper_mask] = r_pod_max + (r_tip - r_pod_max) * (st**1.2)
            r_out[pod_mask] = r_seg
        return r_out

    def wetted_area_m2(self) -> float:
        """Compute exterior wetted surface area (m^2) of the tail body of revolution."""
        if not self.enabled:
            return 0.0
        if self.afterbody is not None:
            return self.afterbody.shell_properties(1, 1)["wetted_area_m2"]
        u = np.linspace(0.0, 1.0, 101)
        x = u * float(self.length_m)
        r = self.radius_profile(u)
        dr_dx = np.gradient(r, x)
        ds = np.sqrt(1.0 + dr_dx**2)
        return float(2.0 * np.pi * trapz(r * ds, x))

    def max_diameter_m(self) -> float:
        """Return maximum outer diameter (m) along the tail body."""
        if self.afterbody is not None:
            return 2 * max(float(axis.max()) for axis in self.afterbody.axes(np.linspace(0, 1, 101)))
        u = np.linspace(0.0, 1.0, 51)
        return float(2.0 * np.max(self.radius_profile(u)))

    @property
    def body_length_m(self) -> float:
        """Length of the centre pod including the nose upstream of the root trailing edge."""
        if self.afterbody and self.afterbody.architecture == "twin_boom":
            return self.length_m + self.afterbody.forebody_length_m
        return self.length_m

    def fineness_ratio(self) -> float:
        """Return body fineness ratio f = L / D_max."""
        return float(self.body_length_m / max(self.max_diameter_m(), 1e-6))

    def hoerner_form_factor(self) -> float:
        """Compute Raymer/Hoerner body-of-revolution form factor FF = 1 + 60/f^3 + f/400."""
        f = self.fineness_ratio() if self.afterbody is not None else max(1.5, self.fineness_ratio())
        return float(1.0 + 60.0 / (f**3) + f / 400.0)

    def x_tip_m(self, plan: Planform | Mapping[str, Any]) -> float:
        """Return longitudinal coordinate (m) of the rear tail tip."""
        if isinstance(plan, Planform):
            x_te_root = float(plan.x_le[0]) + float(plan.c[0])
        else:
            x_te_root = float(plan["x_le"][0]) + float(plan["c"][0])
        return float(x_te_root + (self.length_m if self.enabled else 0.0))

    def mass_properties(self, plan: Planform | Mapping[str, Any]) -> dict[str, float]:
        """Integrate hollow-shell tail mass, CG coordinates, and moments of inertia about CG."""
        if isinstance(plan, Planform):
            x_te_root = float(plan.x_le[0]) + float(plan.c[0])
        else:
            x_te_root = float(plan["x_le"][0]) + float(plan["c"][0])

        if not self.enabled:
            return {
                "mass_kg": 0.0,
                "x_tail_start_m": x_te_root,
                "x_tail_end_m": x_te_root,
                "x_cg_m": x_te_root,
                "z_cg_m": 0.0,
                "wetted_area_m2": 0.0,
                "Ixx_cg_kg_m2": 0.0,
                "Iyy_cg_kg_m2": 0.0,
                "Izz_cg_kg_m2": 0.0,
            }

        if self.afterbody is not None:
            props = self.afterbody.shell_properties(self.effective_density_kg_m3, self.wall_thickness_m)
            props["x_cg_m"] += x_te_root
            props["z_cg_m"] += self.z_offset_m
            props.update(x_tail_start_m=x_te_root, x_tail_end_m=x_te_root + self.length_m)
            return props
        rho = self.effective_density_kg_m3
        u = np.linspace(0.0, 1.0, 101)
        x_rel = u * float(self.length_m)
        r_out = self.radius_profile(u)
        r_in = np.maximum(0.0, r_out - float(self.wall_thickness_m))
        area_sec = np.pi * (r_out**2 - r_in**2)
        dm_dx = rho * area_sec

        mass_kg = float(trapz(dm_dx, x_rel))
        x_cg_rel = float(trapz(x_rel * dm_dx, x_rel) / max(mass_kg, 1e-12))
        x_cg = float(x_te_root + x_cg_rel)
        z_cg = float(self.z_offset_m)

        # Exact rotational inertia of hollow axial slices about tail CG
        dixx_dx = 0.5 * dm_dx * (r_out**2 + r_in**2)
        ixx_cg = float(trapz(dixx_dx, x_rel))
        iyy_cg = float(trapz(dm_dx * ((x_rel - x_cg_rel) ** 2 + 0.25 * (r_out**2 + r_in**2)), x_rel))
        izz_cg = float(iyy_cg)

        return {
            "mass_kg": mass_kg,
            "x_tail_start_m": x_te_root,
            "x_tail_end_m": float(x_te_root + self.length_m),
            "x_cg_m": x_cg,
            "z_cg_m": z_cg,
            "wetted_area_m2": self.wetted_area_m2(),
            "Ixx_cg_kg_m2": ixx_cg,
            "Iyy_cg_kg_m2": iyy_cg,
            "Izz_cg_kg_m2": izz_cg,
        }

    def components(self, plan: Planform | Mapping[str, Any]) -> list[MassComponent]:
        """Return a discrete MassComponent for the tail structure when enabled."""
        if not self.enabled:
            return []
        props = self.mass_properties(plan)
        if props["mass_kg"] <= 0.0:
            return []
        label = "Cône de queue arrière" if self.style == "cone" else "Poutre & nacelle de queue"
        return [
            MassComponent(
                name=label,
                mass_kg=props["mass_kg"],
                x_m=props["x_cg_m"],
                y_m=0.0,
                z_m=props["z_cg_m"],
                provisional=False,
            )
        ]


@dataclass
class PropellerConfig:
    """Parametric rear pusher propeller, motor, and ESC configuration."""

    enabled: bool = False
    diameter_m: float = 0.254
    pitch_m: float = 0.1524
    num_blades: int = 2
    hub_diameter_m: float = 0.035
    spinner_length_m: float = 0.045
    x_clearance_m: float = 0.03
    z_offset_m: float = 0.0
    thrust_tilt_deg: float = 0.0
    motor_mass_kg: float = 0.12
    prop_mass_kg: float = 0.025
    esc_mass_kg: float = 0.035
    ground_clearance_min_m: float = 0.04
    motor_kv_rpm_per_volt: float | None = None
    folding: bool = False
    model: Literal["froude", "bemt"] = "froude"

    def __post_init__(self) -> None:
        if self.model not in ("froude", "bemt"):
            raise ValueError("Modèle hélice inconnu")
        self.enabled = bool(self.enabled)
        self.diameter_m = _require_positive(self.diameter_m, "PropellerConfig.diameter_m")
        self.pitch_m = _require_positive(self.pitch_m, "PropellerConfig.pitch_m")
        if (
            isinstance(self.num_blades, bool)
            or not isinstance(self.num_blades, (int, np.integer))
            or int(self.num_blades) not in {2, 3, 4}
        ):
            raise ValueError(
                f"PropellerConfig.num_blades doit être un entier dans {{2, 3, 4}} (reçu {self.num_blades!r})."
            )
        self.num_blades = int(self.num_blades)
        self.hub_diameter_m = _require_positive(self.hub_diameter_m, "PropellerConfig.hub_diameter_m")
        if self.hub_diameter_m >= self.diameter_m:
            raise ValueError("PropellerConfig.hub_diameter_m doit être strictement inférieur à diameter_m.")
        self.spinner_length_m = _require_non_negative(self.spinner_length_m, "PropellerConfig.spinner_length_m")
        self.x_clearance_m = _require_finite(self.x_clearance_m, "PropellerConfig.x_clearance_m")
        if self.x_clearance_m < 0.015:
            raise ValueError("PropellerConfig.x_clearance_m doit être >= 0.015 m (garde minimale anti-collision).")
        self.z_offset_m = _require_finite(self.z_offset_m, "PropellerConfig.z_offset_m")
        self.thrust_tilt_deg = _require_range(self.thrust_tilt_deg, -45.0, 45.0, "PropellerConfig.thrust_tilt_deg")
        self.motor_mass_kg = _require_non_negative(self.motor_mass_kg, "PropellerConfig.motor_mass_kg")
        self.prop_mass_kg = _require_non_negative(self.prop_mass_kg, "PropellerConfig.prop_mass_kg")
        self.esc_mass_kg = _require_non_negative(self.esc_mass_kg, "PropellerConfig.esc_mass_kg")
        self.ground_clearance_min_m = _require_non_negative(
            self.ground_clearance_min_m, "PropellerConfig.ground_clearance_min_m"
        )

    def hub_extent(self, x_prop: float, tail: TailConfig | None) -> tuple[float, float]:
        """Include the short central motor mount on a twin-boom pusher."""
        length = max(0.018, 0.65 * self.hub_diameter_m)
        start = x_prop - 0.55 * length
        if tail and tail.enabled and tail.afterbody and tail.afterbody.architecture == "twin_boom":
            start = min(start, x_prop - self.x_clearance_m)
        return start, x_prop + 0.45 * length

    def disk_area_m2(self) -> float:
        """Return swept actuator-disk annular area A_disk = pi * (R^2 - R_hub^2) in m^2."""
        r_tip = 0.5 * float(self.diameter_m)
        r_hub = 0.5 * float(self.hub_diameter_m)
        return float(np.pi * (r_tip**2 - r_hub**2))

    def mass_properties(
        self,
        plan: Planform | Mapping[str, Any],
        *,
        tail: TailConfig | None = None,
    ) -> dict[str, float]:
        """Compute rear propulsion masses and longitudinal/vertical positions from root TE or tail tip."""
        if not self.enabled:
            return {
                "propeller_mass": 0.0,
                "motor_mass": 0.0,
                "esc_mass": 0.0,
                "total_mass_kg": 0.0,
                "x_te_root_m": 0.0,
                "x_prop_m": 0.0,
                "x_motor_m": 0.0,
                "x_esc_m": 0.0,
                "z_offset_m": 0.0,
            }

        if isinstance(plan, Planform):
            x_le_root = float(plan.x_le[0])
            c_root = float(plan.c[0])
        else:
            x_le_root = float(plan["x_le"][0])
            c_root = float(plan["c"][0])

        x_te_root = float(x_le_root + c_root)
        tail_ext = float(tail.length_m) if (tail is not None and tail.enabled) else 0.0
        tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0
        x_prop = float(x_te_root + tail_ext + float(self.x_clearance_m))
        x_motor = float(x_prop - 0.025)
        x_esc = float(x_prop - 0.060)
        z_elem = float(tail_z + float(self.z_offset_m))
        m_prop = float(self.prop_mass_kg)
        m_motor = float(self.motor_mass_kg)
        m_esc = float(self.esc_mass_kg)
        return {
            "propeller_mass": m_prop,
            "motor_mass": m_motor,
            "esc_mass": m_esc,
            "total_mass_kg": float(m_prop + m_motor + m_esc),
            "x_te_root_m": x_te_root,
            "x_prop_m": x_prop,
            "x_motor_m": x_motor,
            "x_esc_m": x_esc,
            "z_offset_m": z_elem,
        }

    def components(
        self,
        plan: Planform | Mapping[str, Any],
        *,
        tail: TailConfig | None = None,
    ) -> list[MassComponent]:
        """Return discrete positive-mass MassComponents for propeller, motor, and ESC."""
        if not self.enabled:
            return []
        props = self.mass_properties(plan, tail=tail)
        specs = (
            ("Hélice arrière", props["propeller_mass"], props["x_prop_m"]),
            ("Moteur brushless arrière", props["motor_mass"], props["x_motor_m"]),
            ("ESC arrière", props["esc_mass"], props["x_esc_m"]),
        )
        return [
            MassComponent(
                name=name,
                mass_kg=mass,
                x_m=x_pos,
                y_m=0.0,
                z_m=props["z_offset_m"],
                provisional=False,
            )
            for name, mass, x_pos in specs
            if mass > 0.0
        ]


@dataclass
class JetConfig:
    """Parametric micro-turbine jet or electric ducted fan (EDF) propulsion unit."""

    enabled: bool = False
    subtype: JetSubtype = "micro_turbine"
    thrust_static_n: float = 18.0
    exhaust_diameter_m: float = 0.042
    inlet_diameter_m: float = 0.056
    nacelle_length_m: float = 0.18
    exhaust_velocity_ms: float | None = None
    tsfc_kg_per_ns: float = 3.8e-5
    fuel_mass_kg: float = 0.25
    edf_efficiency: float = 0.62
    dry_mass_kg: float = 0.35
    x_offset_m: float = 0.0
    z_offset_m: float = 0.045
    thrust_tilt_deg: float = 0.0
    altitude_lapse_exp: float = 0.70
    edf_constant_jet_power: bool = False
    # Diameters describe one nacelle. Mass, power and thrust describe the whole installation.
    pair_spacing_m: float = 0.0

    @property
    def integrated_edf(self) -> bool:
        return self.enabled and self.subtype == "edf" and self.pair_spacing_m > 0

    @property
    def lateral_centers(self) -> tuple[float, ...]:
        half = self.pair_spacing_m / 2
        return (-half, half) if half else (0.0,)

    def __post_init__(self) -> None:
        self.enabled = bool(self.enabled)
        if self.subtype not in {"micro_turbine", "edf"}:
            raise ValueError(f"JetConfig.subtype invalide : {self.subtype!r} ('micro_turbine' ou 'edf' attendu).")
        self.thrust_static_n = _require_range(self.thrust_static_n, 0.5, 5000.0, "JetConfig.thrust_static_n")
        self.exhaust_diameter_m = _require_range(self.exhaust_diameter_m, 0.01, 0.50, "JetConfig.exhaust_diameter_m")
        self.inlet_diameter_m = _require_range(self.inlet_diameter_m, 0.01, 0.60, "JetConfig.inlet_diameter_m")
        self.nacelle_length_m = _require_range(self.nacelle_length_m, 0.04, 2.0, "JetConfig.nacelle_length_m")
        if self.exhaust_velocity_ms is not None:
            self.exhaust_velocity_ms = _require_range(
                self.exhaust_velocity_ms, 15.0, 1200.0, "JetConfig.exhaust_velocity_ms"
            )
        self.pair_spacing_m = _require_range(self.pair_spacing_m, 0, 5, "JetConfig.pair_spacing_m")
        if self.pair_spacing_m and self.pair_spacing_m + 1e-12 < 1.03 * self.outer_diameter_m():
            raise ValueError("Les deux nacelles se chevauchent.")
        self.tsfc_kg_per_ns = _require_range(self.tsfc_kg_per_ns, 0.0, 5e-3, "JetConfig.tsfc_kg_per_ns")
        self.fuel_mass_kg = _require_range(self.fuel_mass_kg, 0.0, 50.0, "JetConfig.fuel_mass_kg")
        self.edf_efficiency = _require_range(self.edf_efficiency, 0.10, 0.95, "JetConfig.edf_efficiency")
        self.dry_mass_kg = _require_range(self.dry_mass_kg, 0.01, 50.0, "JetConfig.dry_mass_kg")
        self.x_offset_m = _require_range(self.x_offset_m, -1.0, 2.0, "JetConfig.x_offset_m")
        self.z_offset_m = _require_range(self.z_offset_m, -0.50, 0.50, "JetConfig.z_offset_m")
        self.thrust_tilt_deg = _require_range(self.thrust_tilt_deg, -30.0, 30.0, "JetConfig.thrust_tilt_deg")
        self.altitude_lapse_exp = _require_range(self.altitude_lapse_exp, 0.30, 1.20, "JetConfig.altitude_lapse_exp")

    def exhaust_area_m2(self) -> float:
        """Return nozzle exit cross-sectional area A_e = pi * D_e^2 / 4 in m^2."""
        return float(len(self.lateral_centers) * 0.25 * np.pi * (self.exhaust_diameter_m**2))

    def inlet_area_m2(self) -> float:
        """Return intake capture cross-sectional area A_i = pi * D_i^2 / 4 in m^2."""
        return float(len(self.lateral_centers) * 0.25 * np.pi * (self.inlet_diameter_m**2))

    def outer_diameter_m(self) -> float:
        """Return outer aerodynamic fairing diameter of the jet nacelle (m)."""
        return float(1.12 * max(self.inlet_diameter_m, self.exhaust_diameter_m))

    def effective_exhaust_velocity_ms(self, rho_air: float = RHO_SEA_LEVEL_ISA) -> float:
        """Return nozzle exit jet velocity V_e (m/s), explicit or derived from T_0 = rho_e * A_e * V_e^2."""
        if self.exhaust_velocity_ms is not None:
            return float(self.exhaust_velocity_ms)
        rho_amb = _require_positive(rho_air, "rho_air")
        # Hot turbine exhaust ~850 K reduces exit gas density (~0.34 * rho_0); EDF is cold air.
        rho_exit = (0.34 * rho_amb) if self.subtype == "micro_turbine" else rho_amb
        a_e = self.exhaust_area_m2()
        return float(np.sqrt(self.thrust_static_n / max(rho_exit * a_e, 1e-12)))

    def static_mass_flow_kg_s(self, rho_air: float = RHO_SEA_LEVEL_ISA) -> float:
        """Return sea-level static mass flow rate mdot_0 = T_0 / V_e in kg/s."""
        v_e = self.effective_exhaust_velocity_ms(RHO_SEA_LEVEL_ISA)
        density_ratio = _require_positive(rho_air, "rho_air") / RHO_SEA_LEVEL_ISA
        return float((self.thrust_static_n / max(v_e, 1e-6)) * (density_ratio**self.altitude_lapse_exp))

    def ram_drag_n(self, v_inf_ms: float, rho_air: float = RHO_SEA_LEVEL_ISA) -> float:
        """Return intake ram drag D_ram = mdot(rho) * V_inf in newtons."""
        v_inf = _require_non_negative(v_inf_ms, "v_inf_ms")
        return float(self.static_mass_flow_kg_s(rho_air) * v_inf)

    @property
    def uses_edf_momentum(self) -> bool:
        """Indicate whether this EDF uses the constant kinetic power model."""
        return self.subtype == "edf" and self.edf_constant_jet_power

    def _edf_effective_exit_area_m2(self) -> float:
        """Calibrate the effective flow area from sea-level static thrust and exit speed."""
        exit_speed = self.effective_exhaust_velocity_ms(RHO_SEA_LEVEL_ISA)
        return self.thrust_static_n / (RHO_SEA_LEVEL_ISA * exit_speed**2)

    def edf_electric_power_w(self, thrust_n: float, speed_ms: float, rho_air: float = RHO_SEA_LEVEL_ISA) -> float:
        """Return EDF electrical power at a requested net axial thrust."""
        if self.uses_edf_momentum:
            jet_power = edf_jet_power_for_thrust(thrust_n, speed_ms, rho_air, self._edf_effective_exit_area_m2())
        else:
            jet_power = thrust_n * speed_ms
        return jet_power / self.edf_efficiency

    def available_thrust_n(
        self,
        v_inf_ms: float,
        rho_air: float = RHO_SEA_LEVEL_ISA,
        *,
        edf_power_limit_w: float | None = None,
    ) -> float:
        """Return net axial thrust, subject to the optional EDF electrical budget."""
        if self.uses_edf_momentum:
            jet_power = 0.5 * self.thrust_static_n * self.effective_exhaust_velocity_ms(RHO_SEA_LEVEL_ISA)
            if edf_power_limit_w is not None:
                limit = _require_non_negative(edf_power_limit_w, "edf_power_limit_w")
                jet_power = min(jet_power, limit * self.edf_efficiency)
            point = constant_power_edf(v_inf_ms, rho_air, self._edf_effective_exit_area_m2(), jet_power)
            return point.thrust_n
        v_inf = _require_non_negative(v_inf_ms, "v_inf_ms")
        v_e = self.effective_exhaust_velocity_ms(RHO_SEA_LEVEL_ISA)
        mdot = self.static_mass_flow_kg_s(rho_air)
        return float(max(0.0, mdot * (v_e - v_inf)))

    def nacelle_wetted_area_m2(self) -> float:
        """Compute exterior wetted surface area (m^2) of the jet nacelle shroud."""
        if not self.enabled:
            return 0.0
        r_in = 0.5 * float(self.inlet_diameter_m) * 1.12
        r_ex = 0.5 * float(self.exhaust_diameter_m) * 1.12
        slant = float(np.hypot(self.nacelle_length_m, r_in - r_ex))
        return float(len(self.lateral_centers) * np.pi * (r_in + r_ex) * slant)

    def nacelle_form_factor(self) -> float:
        """Compute Raymer nacelle form factor FF = 1 + 0.35 / (L / D_max)."""
        f = max(0.8, float(self.nacelle_length_m) / max(self.outer_diameter_m(), 1e-6))
        return float(1.0 + 0.35 / f)

    def mass_properties(
        self,
        plan: Planform | Mapping[str, Any],
        *,
        tail: TailConfig | None = None,
    ) -> dict[str, float]:
        """Compute jet nacelle mass, fuel mass (if micro-turbine), and longitudinal/vertical CG."""
        if isinstance(plan, Planform):
            x_te_root = float(plan.x_le[0]) + float(plan.c[0])
        else:
            x_te_root = float(plan["x_le"][0]) + float(plan["c"][0])

        if not self.enabled:
            return {
                "dry_mass_kg": 0.0,
                "fuel_mass_kg": 0.0,
                "total_mass_kg": 0.0,
                "x_inlet_m": x_te_root,
                "x_exhaust_m": x_te_root,
                "x_jet_m": x_te_root,
                "z_jet_m": 0.0,
                "wetted_area_m2": 0.0,
            }

        tail_ext = float(tail.length_m) if (tail is not None and tail.enabled) else 0.0
        tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0
        # Rear exhaust aligns with anchor point (root TE or tail tip) + x_offset_m
        x_exhaust = float(x_te_root + tail_ext + float(self.x_offset_m))
        x_inlet = float(x_exhaust - float(self.nacelle_length_m))
        x_jet_cg = float(x_inlet + 0.55 * float(self.nacelle_length_m))
        z_jet = float(tail_z + float(self.z_offset_m))
        fuel_m = float(self.fuel_mass_kg) if self.subtype == "micro_turbine" else 0.0
        dry_m = float(self.dry_mass_kg)
        return {
            "dry_mass_kg": dry_m,
            "fuel_mass_kg": fuel_m,
            "total_mass_kg": float(dry_m + fuel_m),
            "x_inlet_m": x_inlet,
            "x_exhaust_m": x_exhaust,
            "x_jet_m": x_jet_cg,
            "z_jet_m": z_jet,
            "wetted_area_m2": self.nacelle_wetted_area_m2(),
        }

    def components(
        self,
        plan: Planform | Mapping[str, Any],
        *,
        tail: TailConfig | None = None,
    ) -> list[MassComponent]:
        """Return discrete MassComponents for the jet unit and optional fuel tank."""
        if not self.enabled:
            return []
        props = self.mass_properties(plan, tail=tail)
        comps: list[MassComponent] = []
        if props["dry_mass_kg"] > 0.0:
            label = "Micro-réacteur / nacelle" if self.subtype == "micro_turbine" else "Turbine EDF / nacelle"
            for y in self.lateral_centers:
                comps.append(
                    MassComponent(
                        name=label + (" gauche" if y < 0 else " droite" if y > 0 else ""),
                        mass_kg=props["dry_mass_kg"] / len(self.lateral_centers),
                        x_m=props["x_jet_m"],
                        y_m=y,
                        z_m=props["z_jet_m"],
                        provisional=False,
                    )
                )
        if props["fuel_mass_kg"] > 0.0:
            # Fuel tank placed forward of the jet nacelle (near mid-root / CG region)
            if isinstance(plan, Planform):
                x_fuel = float(plan.x_le[0]) + 0.45 * float(plan.c[0])
            else:
                x_fuel = float(plan["x_le"][0]) + 0.45 * float(plan["c"][0])
            comps.append(
                MassComponent(
                    name="Carburant réacteur",
                    mass_kg=props["fuel_mass_kg"],
                    x_m=x_fuel,
                    y_m=0.0,
                    z_m=0.0,
                    provisional=False,
                )
            )
        return comps


@dataclass
class PropulsionConfig:
    """Unified propulsion selector coordinating PropellerConfig, JetConfig, or unpowered glider."""

    mode: PropulsionMode = "none"
    propeller: PropellerConfig = field(default_factory=PropellerConfig)
    jet: JetConfig = field(default_factory=JetConfig)

    def __post_init__(self) -> None:
        if self.mode not in {"propeller", "jet", "none"}:
            raise ValueError(f"PropulsionConfig.mode invalide : {self.mode!r} ('propeller', 'jet' ou 'none' attendu).")
        if not isinstance(self.propeller, PropellerConfig):
            raise ValueError("PropulsionConfig.propeller doit être une instance de PropellerConfig.")
        if not isinstance(self.jet, JetConfig):
            raise ValueError("PropulsionConfig.jet doit être une instance de JetConfig.")
        if self.mode == "propeller":
            self.propeller.enabled = True
            self.jet.enabled = False
        elif self.mode == "jet":
            self.jet.enabled = True
            self.propeller.enabled = False
        else:
            if self.propeller.enabled and not self.jet.enabled:
                self.mode = "propeller"
            elif self.jet.enabled and not self.propeller.enabled:
                self.mode = "jet"
            else:
                self.propeller.enabled = False
                self.jet.enabled = False


@dataclass
class CfdSelectionCriteria:
    """Hard guardrails and hybrid VLM/CFD recalibration settings for compromise selection."""

    max_cl_drop_pct: float = 25.0  # Seuil d'élimination décollement (%)
    require_cauchy_convergence: bool = True
    sm_min: float = 0.03
    sm_max: float = 0.15
    use_direct_cfd_metrics: bool = True
    apply_delta_calibration: bool = True

    def __post_init__(self) -> None:
        if not np.isfinite(self.max_cl_drop_pct) or not (0.0 < self.max_cl_drop_pct <= 100.0):
            raise ValueError("max_cl_drop_pct doit être fini et compris dans ]0, 100].")
        if not (np.isfinite(self.sm_min) and np.isfinite(self.sm_max)) or self.sm_min > self.sm_max:
            raise ValueError("sm_min et sm_max doivent être finis avec sm_min <= sm_max.")
        self.max_cl_drop_pct = float(self.max_cl_drop_pct)
        self.require_cauchy_convergence = bool(self.require_cauchy_convergence)
        self.sm_min = float(self.sm_min)
        self.sm_max = float(self.sm_max)
        self.use_direct_cfd_metrics = bool(self.use_direct_cfd_metrics)
        self.apply_delta_calibration = bool(self.apply_delta_calibration)


@dataclass
class JobConfig:
    """Aggregate mission, constraint, resolution, objective, and bound settings."""

    mission: Mission = field(default_factory=Mission)
    constraints: Constraints = field(default_factory=Constraints)
    mass_breakdown: MassBreakdown = field(default_factory=MassBreakdown)
    winglets: WingletConfig = field(default_factory=WingletConfig)
    fins: FinConfig = field(default_factory=FinConfig)
    tail: TailConfig = field(default_factory=TailConfig)
    propeller: PropellerConfig = field(default_factory=PropellerConfig)
    jet: JetConfig = field(default_factory=JetConfig)
    propulsion: PropulsionConfig = field(default_factory=PropulsionConfig)
    cfd_criteria: CfdSelectionCriteria = field(default_factory=CfdSelectionCriteria)
    resolution: Resolution = field(default_factory=Resolution)
    algo: Algo = field(default_factory=Algo)
    objectives: list[str] = field(default_factory=lambda: ["endurance", "stability", "vmax", "vstall"])
    # clé -> [min, max, valeur de départ, figé]
    bounds: dict[str, list[Any]] = field(default_factory=dict)
    name: str = "projet"
    param_mode: str = "smooth"
    root_profile: str = "MH 60 (Réf. Reflex)"
    tip_profile: str = "Identique emplanture"

    def __post_init__(self) -> None:
        """Validate configuration fields, synchronize propulsion, and enforce mode guardrails."""
        if self.param_mode not in {"smooth", "legacy"}:
            raise ValueError(f"Mode de paramétrisation invalide : {self.param_mode!r}")
        if not self.objectives or any(obj not in OBJECTIVES for obj in self.objectives):
            raise ValueError("La liste des objectifs contient au moins un identifiant invalide.")

        self._sync_propulsion_contract()
        self._sync_edf_geometry()

        if self.param_mode == "legacy":
            self.constraints.check_directional = False
            self.constraints.check_ar = False
        if (self.param_mode == "smooth" and self.winglets.enabled) or self.fins.enabled:
            self.constraints.check_directional = True
            cnb_candidates = [self.constraints.cnb_min]
            if self.param_mode == "smooth" and self.winglets.enabled:
                cnb_candidates.append(self.winglets.cnb_min)
            if self.fins.enabled:
                cnb_candidates.append(self.fins.cnb_min)
            self.constraints.cnb_min = max(cnb_candidates)
        if self.mass_breakdown.enabled:
            self.constraints.check_physical_cg = True
        self.validate_bounds()

    def _sync_propulsion_contract(self) -> None:
        """Keep job.propeller, job.jet, and job.propulsion mutually synchronized."""
        default_prop = PropellerConfig()
        default_jet = JetConfig()

        if self.propulsion.mode == "jet":
            if self.jet == default_jet and self.propulsion.jet != default_jet:
                self.jet = self.propulsion.jet
            self.jet.enabled = True
            self.propeller.enabled = False
            self.propulsion.propeller = self.propeller
            self.propulsion.jet = self.jet
        elif self.propulsion.mode == "propeller":
            if self.propeller == default_prop and self.propulsion.propeller != default_prop:
                self.propeller = self.propulsion.propeller
            self.propeller.enabled = True
            self.jet.enabled = False
            self.propulsion.propeller = self.propeller
            self.propulsion.jet = self.jet
        else:
            if self.propeller.enabled and not self.jet.enabled:
                self.propulsion.mode = "propeller"
                self.jet.enabled = False
            elif self.jet.enabled and not self.propeller.enabled:
                self.propulsion.mode = "jet"
                self.propeller.enabled = False
            elif self.propeller.enabled and self.jet.enabled:
                # Prefer explicit propeller for legacy compatibility if both were toggled
                self.propulsion.mode = "propeller"
                self.jet.enabled = False
            self.propulsion.propeller = self.propeller
            self.propulsion.jet = self.jet

    @property
    def active_propulsion_mode(self) -> PropulsionMode:
        """Resolve active propulsion mode even if legacy code mutated job.propeller.enabled directly."""
        if self.propeller.enabled and not self.jet.enabled:
            return "propeller"
        if self.jet.enabled and not self.propeller.enabled:
            return "jet"
        if self.propulsion.mode in {"propeller", "jet"}:
            return self.propulsion.mode
        return "none"

    def _sync_edf_geometry(self) -> None:
        jet = self.jet
        self.mission.edf_spacing_m = jet.pair_spacing_m if jet.integrated_edf else 0.0

    def set_propulsion_mode(self, mode: PropulsionMode) -> None:
        """Switch propulsion mode atomically across propulsion, propeller, and jet sub-configs."""
        if mode not in {"propeller", "jet", "none"}:
            raise ValueError(f"Mode de propulsion invalide : {mode!r} ('propeller', 'jet' ou 'none' attendu).")
        self.propulsion.mode = mode
        self.propeller.enabled = mode == "propeller"
        self.jet.enabled = mode == "jet"
        self._sync_edf_geometry()
        self.propulsion.propeller = self.propeller
        self.propulsion.jet = self.jet

    def apply_hardware_dict(self, data: dict[str, Any], *, source_path: str | None = None) -> None:
        """Apply a validated external hardware inventory to this job configuration."""
        breakdown = MassBreakdown.from_hardware_dict(data, source_path=source_path)
        if "cg_tolerance_mac" in data:
            self.constraints.cg_tolerance_mac = _require_positive(data["cg_tolerance_mac"], "cg_tolerance_mac")
        self.mass_breakdown = breakdown
        if not breakdown.uses_detailed_inventory:
            self.mission.fixed_mass_kg = breakdown.fixed_mass_kg()
        self.constraints.check_physical_cg = True

    def load_hardware_json(self, path: str | Path) -> None:
        """Load an external hardware JSON file and synchronize mission/constraints."""
        p = Path(path)
        data = json.loads(p.read_text(encoding="utf-8"))
        self.apply_hardware_dict(data, source_path=str(p))

    def validate_bounds(self) -> None:
        """Ensure every configured bound entry has finite values with lo <= x0 <= hi."""
        valid_keys = set(keys_for(self.param_mode))
        for key, entry in self.bounds.items():
            if key not in valid_keys:
                raise ValueError(f"Variable inconnue dans bounds pour le mode {self.param_mode} : {key!r}")
            if len(entry) != 4:
                raise ValueError(f"La borne de {key} doit contenir 4 éléments [min, max, départ, figé].")
            lo, hi, x0, frozen = entry
            spec = BoundSpec(lo=lo, hi=hi, start=x0, frozen=frozen)
            if key in {"span", "c0", "c1", "c2", "c3", "c4"} and spec.lo <= 0.0:
                raise ValueError(f"La borne minimale de {key} doit être strictement positive.")
            if key in {"r1", "r2", "r3", "r4"} and (spec.lo < 0.65 or spec.hi > 1.0):
                raise ValueError(f"Les bornes de {key} doivent être comprises entre 0,65 et 1,0.")
            if key in {"camber", "reflex"} and spec.lo < 0.0:
                raise ValueError(f"La borne minimale de {key} ne peut pas être négative.")

    def set_param_mode(self, param_mode: str) -> None:
        """Switch geometry parameterization mode and reset mode-dependent constraints/bounds."""
        if param_mode not in {"smooth", "legacy"}:
            raise ValueError(f"Mode de paramétrisation invalide : {param_mode!r}")
        if param_mode == self.param_mode:
            return
        self.param_mode = param_mode
        self.bounds = {}
        if param_mode == "legacy":
            self.constraints.check_directional = False
            self.constraints.check_ar = False
        else:
            self.constraints.check_directional = True
            self.constraints.check_ar = True
            if self.winglets.enabled:
                self.constraints.cnb_min = max(self.constraints.cnb_min, self.winglets.cnb_min)
        if self.fins.enabled:
            self.constraints.check_directional = True
            self.constraints.cnb_min = max(self.constraints.cnb_min, self.fins.cnb_min)

    def apply_effort_preset(self, effort_name: str) -> None:
        """Apply a named exploration effort preset to algorithm and resolution settings."""
        preset = EFFORT_PRESETS[effort_name]
        self.algo.pop_size = int(preset["pop_size"])
        self.algo.n_gen = int(preset["n_gen"])
        self.resolution.spanwise = int(preset["spanwise"])
        self.resolution.chordwise = int(preset["chordwise"])

    def total_evaluations_estimate(self) -> int:
        """Return the nominal number of evaluations for the current population and generations."""
        return int(self.algo.pop_size) * int(self.algo.n_gen)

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
    def to_dict(self) -> dict[str, Any]:
        """Serialize this configuration to a plain dictionary."""
        self._sync_propulsion_contract()
        self._sync_edf_geometry()
        return asdict(self)

    def to_json(self, path: str) -> None:
        """Write this configuration to a UTF-8 JSON file.

        Args:
            path: Destination file path.
        """
        with open(path, "w", encoding="utf-8") as f:
            json.dump(self.to_dict(), f, indent=2, ensure_ascii=False)

    @staticmethod
    def from_dict(d: dict[str, Any]) -> JobConfig:
        """Create a job configuration from a dictionary.

        Args:
            d: Serialized configuration dictionary.

        Returns:
            A JobConfig instance.
        """
        assert isinstance(d, dict), "Job configuration must be a dictionary"

        def build(cls: Any, data: dict[str, Any] | None) -> Any:
            """Build a nested dataclass while ignoring unknown dictionary keys."""
            names = {f.name for f in fields(cls)}
            return cls(**{k: v for k, v in (data or {}).items() if k in names})

        def build_mass_breakdown(data: dict[str, Any] | None) -> MassBreakdown:
            """Deserialize a component inventory while retaining old-job defaults."""
            data = dict(data or {})
            bay_data = data.get("battery_bay")
            if isinstance(bay_data, dict):
                data["battery_bay"] = BatteryBay(**bay_data)
            component_data = data.get("battery")
            data["battery"] = BatteryComponent(**(component_data or {}))
            for key in ("motor", "esc", "receiver", "other"):
                component_data = data.get(key)
                data[key] = MassComponent(**(component_data or {}))
            data["servos"] = [
                servo if isinstance(servo, MassComponent) else MassComponent(**servo)
                for servo in data.get("servos", MassBreakdown().servos)
            ]
            data["items"] = [MassInventoryItem(**item) for item in data.get("items", [])]
            names = {f.name for f in fields(MassBreakdown)}
            return MassBreakdown(**{k: v for k, v in data.items() if k in names})

        if "param_mode" in d:
            param_mode = d["param_mode"]
        else:
            legacy_keys = set(keys_for("legacy"))
            serialized_bounds = d.get("bounds") or {}
            param_mode = "legacy" if legacy_keys.intersection(serialized_bounds) else "smooth"
        assert param_mode in {"smooth", "legacy"}

        prop_raw = d.get("propeller")
        jet_raw = d.get("jet")
        propulsion_raw = d.get("propulsion")
        prop_obj = build(PropellerConfig, prop_raw)
        jet_obj = build(JetConfig, jet_raw)
        if isinstance(propulsion_raw, dict):
            p_mode = propulsion_raw.get("mode", "none")
            if prop_raw is None and isinstance(propulsion_raw.get("propeller"), dict):
                prop_obj = build(PropellerConfig, propulsion_raw.get("propeller"))
            if jet_raw is None and isinstance(propulsion_raw.get("jet"), dict):
                jet_obj = build(JetConfig, propulsion_raw.get("jet"))
            propulsion_obj = PropulsionConfig(mode=p_mode, propeller=prop_obj, jet=jet_obj)
        else:
            inferred_mode: PropulsionMode = "propeller" if prop_obj.enabled else ("jet" if jet_obj.enabled else "none")
            propulsion_obj = PropulsionConfig(mode=inferred_mode, propeller=prop_obj, jet=jet_obj)

        return JobConfig(
            mission=build(Mission, d.get("mission")),
            constraints=build(Constraints, d.get("constraints")),
            mass_breakdown=build_mass_breakdown(d.get("mass_breakdown")),
            winglets=build(WingletConfig, d.get("winglets")),
            fins=build(FinConfig, d.get("fins")),
            tail=build(TailConfig, d.get("tail")),
            propeller=prop_obj,
            jet=jet_obj,
            propulsion=propulsion_obj,
            cfd_criteria=build(CfdSelectionCriteria, d.get("cfd_criteria")),
            resolution=build(Resolution, d.get("resolution")),
            algo=build(Algo, d.get("algo")),
            objectives=list(d.get("objectives", ["endurance", "stability", "vmax", "vstall"])),
            bounds={k: list(v) for k, v in (d.get("bounds") or {}).items()},
            name=d.get("name", "projet"),
            param_mode=param_mode,
            root_profile=str(d.get("root_profile", "MH 60 (Réf. Reflex)")),
            tip_profile=str(d.get("tip_profile", "Identique emplanture")),
        )

    @staticmethod
    def from_project_bytes(raw: bytes, filename: str) -> JobConfig:
        """Import a legacy or normalized project without applying unreviewed drafts."""
        from .io.datasheet_importer import import_datasheet

        spec = import_datasheet(raw, filename)
        if spec.draft or spec.kind != "aircraft" or spec.project is None:
            raise ValueError("Le fichier ne contient pas de projet DroneOpt applicable.")
        return JobConfig.from_dict(spec.project)

    @staticmethod
    def from_json(path: str) -> JobConfig:
        """Load a legacy JSON or normalized JSON/YAML project from disk."""
        source = Path(path)
        # Some integrations supply extensionless legacy JSON files.
        return JobConfig.from_project_bytes(source.read_bytes(), source.name if source.suffix else "project.json")


OptimizationConfig = JobConfig


# --------------------------------------------------------------------------- #
# Objectifs disponibles
# --------------------------------------------------------------------------- #
OBJECTIVES: dict[str, dict[str, Any]] = {
    "endurance": {"label": "Autonomie", "unit": "min", "metric": "endurance_min", "maximize": True},
    "finesse": {"label": "Finesse L/D", "unit": "", "metric": "finesse", "maximize": True},
    "stability": {"label": "Marge statique", "unit": "% CMA", "metric": "static_margin_pct", "maximize": True},
    "vmax": {"label": "Vitesse maximale", "unit": "m/s", "metric": "vmax_ms", "maximize": True},
    "vstall": {"label": "Vitesse de décrochage", "unit": "m/s", "metric": "vstall_ms", "maximize": False},
    "mass": {"label": "Masse totale", "unit": "kg", "metric": "mass_kg", "maximize": False},
}

EFFORT_PRESETS: dict[str, dict[str, int]] = {
    "Aperçu (quelques minutes)": {"pop_size": 60, "n_gen": 40, "spanwise": 6, "chordwise": 4},
    "Standard": {"pop_size": 120, "n_gen": 150, "spanwise": 8, "chordwise": 6},
    "Approfondi (plusieurs heures)": {"pop_size": 200, "n_gen": 400, "spanwise": 12, "chordwise": 8},
}


def variables_near_bounds(job: JobConfig, x: np.ndarray) -> list[tuple[str, str]]:
    """Return French variable names and the touched bound for values within 2 percent."""
    near: list[tuple[str, str]] = []
    variables = variables_for(job.param_mode)
    for v, value in zip(variables, x):
        lo, hi, _, _ = job.bounds_for(v.key)
        span = hi - lo
        if span <= 0:
            continue
        fraction = (float(value) - lo) / span
        if fraction <= 0.02:
            near.append((v.label, f"borne minimale ({lo:g} {v.unit})"))
        elif fraction >= 0.98:
            near.append((v.label, f"borne maximale ({hi:g} {v.unit})"))
    return near


def update_bounds_from_rows(job: JobConfig, rows: list[dict[str, Any]]) -> list[str]:
    """Validate edited variable-bounds rows and apply them to job.bounds."""
    errors: list[str] = []
    mode_variables = variables_for(job.param_mode)
    for v, row in zip(mode_variables, rows):
        lo = float(row["Min"])
        x0 = float(row["Départ"])
        hi = float(row["Max"])
        frozen = bool(row["Figé"])
        if not all(np.isfinite(val) for val in (lo, x0, hi)) or not (lo <= x0 <= hi):
            errors.append(f"{v.label} : le départ doit être compris entre Min et Max.")
        job.bounds[v.key] = [lo, hi, x0, frozen]
    return errors
