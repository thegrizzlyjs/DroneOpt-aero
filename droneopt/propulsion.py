"""Momentum models for civil propellers and electric ducted fans."""

from __future__ import annotations

import math
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np
from scipy.integrate import trapezoid
from scipy.optimize import brentq


@dataclass(frozen=True)
class EdfOperatingPoint:
    """Steady EDF performance with a pressure-matched cold jet."""

    thrust_n: float
    exhaust_velocity_ms: float
    mass_flow_kg_s: float
    propulsive_efficiency: float


def _validate_flow(speed_ms: float, density_kg_m3: float, area_m2: float, load: float) -> None:
    """Check that the flow inputs and requested power or thrust are physical."""
    if not all(map(math.isfinite, (speed_ms, density_kg_m3, area_m2, load))):
        raise ValueError("Les paramètres EDF doivent être finis.")
    if min(speed_ms, load) < 0 or min(density_kg_m3, area_m2) <= 0:
        raise ValueError("Vitesse et charge positives ou nulles, densité et section strictement positives attendues.")


def constant_power_edf(
    speed_ms: float,
    density_kg_m3: float,
    effective_area_m2: float,
    jet_power_w: float,
) -> EdfOperatingPoint:
    """Solve the exhaust-speed cubic at constant kinetic power and exit area."""
    _validate_flow(speed_ms, density_kg_m3, effective_area_m2, jet_power_w)
    flow_coefficient = density_kg_m3 * effective_area_m2
    if jet_power_w == 0:
        return EdfOperatingPoint(0.0, speed_ms, flow_coefficient * speed_ms, 0.0)

    static_speed = (2 * jet_power_w / flow_coefficient) ** (1 / 3)
    speed_ratio = speed_ms / static_speed

    def residual(increment: float) -> float:
        """Return the residual normalized by the static exhaust velocity cubed."""
        return float((speed_ratio + increment) * increment * (2 * speed_ratio + increment) - 1)

    # A positive speed increment lies between zero and the static exhaust velocity.
    increment = static_speed * (1.0 if speed_ms == 0 else brentq(residual, 0.0, 1.0))
    exhaust = speed_ms + increment
    mass_flow = flow_coefficient * exhaust
    return EdfOperatingPoint(mass_flow * increment, exhaust, mass_flow, 2 * speed_ms / (exhaust + speed_ms))


def edf_jet_power_for_thrust(
    thrust_n: float,
    speed_ms: float,
    density_kg_m3: float,
    effective_area_m2: float,
) -> float:
    """Invert the momentum equation and return required kinetic jet power in watts."""
    _validate_flow(speed_ms, density_kg_m3, effective_area_m2, thrust_n)
    exit_speed = 0.5 * speed_ms + math.hypot(0.5 * speed_ms, math.sqrt(thrust_n / (density_kg_m3 * effective_area_m2)))
    return 0.5 * thrust_n * (speed_ms + exit_speed)


@dataclass(frozen=True)
class PropellerDesignPoint:
    """Minimum-loss rotor geometry and loads at one advancing flight condition."""

    radius_m: float
    advance_ratio: float
    thrust_coefficient: float
    power_coefficient: float
    radial_fraction: np.ndarray
    chord_m: np.ndarray
    twist_deg: np.ndarray
    thrust_gradient: np.ndarray
    power_gradient: np.ndarray

    @property
    def propulsive_efficiency(self) -> float:
        """Return useful flight power divided by shaft power."""
        return self.advance_ratio * self.thrust_coefficient / self.power_coefficient

    def write_actuator_disk(
        self,
        path: Path,
        *,
        inlet: str,
        outlet: str,
        center_m: tuple[float, float, float],
        axis: tuple[float, float, float] = (1.0, 0.0, 0.0),
    ) -> None:
        """Write a SI load table for a single civil rotor using SU2 VARIABLE_LOAD."""
        if inlet == outlet or any(not re.fullmatch(r"[A-Za-z0-9_.-]+", tag) for tag in (inlet, outlet)):
            raise ValueError("Deux marqueurs distincts et sans espaces sont requis.")
        if len(center_m) != 3 or len(axis) != 3 or not all(map(math.isfinite, (*center_m, *axis))):
            raise ValueError("Le centre et l’axe doivent être des vecteurs finis à trois composantes.")
        norm = math.hypot(*axis)
        if norm == 0:
            raise ValueError("L’axe du disque ne peut pas être nul.")
        center_fields = " ".join(f"{value:.12g}" for value in center_m)
        axis_fields = " ".join(f"{value / norm:.12g}" for value in axis)
        header = (
            f"MARKER_ACTDISK= {inlet} {outlet}\nCENTER= {center_fields}\nAXIS= {axis_fields}\n"
            f"RADIUS= {self.radius_m:.12g}\nADV_RATIO= {self.advance_ratio:.12g}\n"
            f"NROW= {len(self.radial_fraction)}\n# r/R dCT/d(r/R) dCP/d(r/R) dCR/d(r/R)\n"
        )
        rows = "".join(
            f"{r:.12g} {ct:.12g} {cp:.12g} 0\n"
            for r, ct, cp in zip(self.radial_fraction, self.thrust_gradient, self.power_gradient, strict=True)
        )
        path.write_text(header + rows, encoding="ascii")


def design_civil_propeller(
    *,
    diameter_m: float,
    hub_diameter_m: float,
    blades: int,
    rpm: float,
    thrust_n: float,
    speed_ms: float,
    density_kg_m3: float,
    section_cl: float,
    section_cd: float,
    section_alpha_deg: float,
    stations: int = 64,
) -> PropellerDesignPoint:
    """Design an advancing open rotor with the Adkins–Liebeck constant-displacement model.

    The caller supplies the section polar at the design point. This preliminary
    solution holds that operating section polar fixed across the span.
    """
    scalars = (diameter_m, hub_diameter_m, rpm, thrust_n, speed_ms, density_kg_m3, section_cl)
    if not all(map(math.isfinite, (*scalars, section_cd, section_alpha_deg))) or min(scalars) <= 0:
        raise ValueError("Paramètres de dimensionnement hélice invalides.")
    if not (hub_diameter_m < diameter_m and 0 <= section_cd < section_cl and blades >= 2 and stations >= 12):
        raise ValueError("Géométrie de rotor, polaire ou résolution invalide.")

    radius = diameter_m / 2
    rps = rpm / 60
    omega = 2 * math.pi * rps
    xi = np.linspace(hub_diameter_m / diameter_m, 1.0, stations)
    speed_ratio = speed_ms / (omega * radius)
    drag_to_lift = section_cd / section_cl

    def sections(displacement: float) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        """Compute the chord and section forces for a trial wake displacement."""
        tip_tangent = speed_ratio * (1 + displacement / 2)
        phi = np.arctan(tip_tangent / xi)
        sin_phi, cos_phi = np.sin(phi), np.cos(phi)
        tip_loss = 2 / math.pi * np.arccos(np.exp(-0.5 * blades * (1 - xi) / math.sin(math.atan(tip_tangent))))
        circulation_factor = tip_loss * cos_phi * sin_phi
        axial_induction = displacement / 2 * cos_phi**2 * (1 - drag_to_lift * np.tan(phi))
        relative_speed = speed_ms * (1 + axial_induction) / sin_phi
        chord = (
            4
            * math.pi
            * speed_ratio
            * circulation_factor
            * speed_ms
            * radius
            * displacement
            / (section_cl * blades * relative_speed)
        )
        scale = 0.5 * density_kg_m3 * relative_speed**2 * blades * chord * radius
        thrust_gradient = scale * (section_cl * cos_phi - section_cd * sin_phi)
        power_gradient = scale * (section_cl * sin_phi + section_cd * cos_phi) * omega * radius * xi
        return phi, chord, thrust_gradient, power_gradient

    def residual(displacement: float) -> float:
        """Match prescribed thrust with the integrated annular load."""
        return float(trapezoid(sections(displacement)[2], x=xi) - thrust_n)

    # Bracket the first positive solution on the moderate-loading branch.
    upper = next((point for point in np.geomspace(0.01, 2.0, 40) if residual(float(point)) >= 0), None)
    if upper is None:
        raise ValueError("Poussée hors du domaine de chargement du modèle de dimensionnement.")
    phi, chord, thrust_gradient, power_gradient = sections(brentq(residual, 0.0, float(upper)))
    dct = thrust_gradient / (density_kg_m3 * rps**2 * diameter_m**4)
    dcp = power_gradient / (density_kg_m3 * rps**3 * diameter_m**5)
    return PropellerDesignPoint(
        radius,
        speed_ms / (rps * diameter_m),
        float(trapezoid(dct, x=xi)),
        float(trapezoid(dcp, x=xi)),
        xi,
        chord,
        np.degrees(phi) + section_alpha_deg,
        dct,
        dcp,
    )
