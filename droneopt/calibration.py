"""Étalonnage de Mission sur l'aile MH 60 de référence."""

from __future__ import annotations

from typing import Any

import numpy as np

from .aero import isa, profile_cd0, stall_estimate
from .config import JobConfig, decode, planform
from .evaluate import evaluate_design
from .structure import converge_mass

REFERENCE: dict[str, Any] = {
    "name": "MH 60 flying wing",
    "span_m": 2.00,
    "root_chord_m": 0.45,
    "tip_chord_m": 0.18,
    "area_m2": 0.63,
    "mac_m": 0.332,
    "sweep_deg": 22.0,
    "tip_washout_deg": -3.5,
    "thickness_ratio": 0.1008,
    "camber_ratio": 0.0179,
    "mass_kg": 2.50,
    "fixed_mass_kg": 1.35,
    "wing_struct_mass_kg": 1.15,
    "finesse": 17.8,
    "cl_finesse": 0.52,
    "vstall_ms": 10.5,
    "clmax": 1.12,
    "vcruise_ms": 16.0,
    "cd0": 0.014,
    "oswald": 0.81,
}


def reference_vector() -> np.ndarray:
    """Vecteur à 16 variables correspondant au plan linéaire fourni."""
    return np.array(
        [
            REFERENCE["span_m"],
            REFERENCE["root_chord_m"],
            0.3825,
            0.315,
            0.2475,
            REFERENCE["tip_chord_m"],
            22.0,
            22.0,
            22.0,
            22.0,
            -0.875,
            -1.75,
            -2.625,
            REFERENCE["tip_washout_deg"],
            REFERENCE["camber_ratio"],
            1.0,
        ]
    )


def relative_error(value: float, reference: float) -> float:
    """Calculate absolute percentage error relative to a reference value.

    Args:
        value: Computed value.
        reference: Reference value; must be non-zero.

    Returns:
        Absolute percentage error.
    """
    assert reference != 0
    return 100.0 * abs(value - reference) / reference


def stall_consistency(
    mass_kg: float,
    area_m2: float,
    vstall_ms: float,
    clmax: float,
    altitude_m: float = 100.0,
) -> dict[str, Any]:
    """Indique les données implicites nécessaires à la cohérence du décrochage."""
    rho, _ = isa(altitude_m)
    weight = mass_kg * 9.81
    implied_clmax = 2.0 * weight / (rho * area_m2 * vstall_ms**2)
    implied_area = 2.0 * weight / (rho * clmax * vstall_ms**2)
    implied_mass = 0.5 * rho * area_m2 * clmax * vstall_ms**2 / 9.81
    return {
        "rho_kg_m3": rho,
        "implied_clmax": implied_clmax,
        "implied_area_m2": implied_area,
        "implied_mass_kg": implied_mass,
    }


def calibration_report() -> dict[str, Any]:
    """Compare le modèle courant à la référence MH 60."""
    job = JobConfig()
    x = reference_vector()
    d = decode(x, "legacy")
    plan = planform(d)
    mass, structure = converge_mass(plan, job.mission)
    cd0 = float(profile_cd0(plan, job.mission, job.mission.v_cruise)[0])
    result = evaluate_design(x, job)
    stall = stall_estimate(d, plan, job.mission)
    rho, _ = isa(job.mission.altitude_m)

    measured = {
        "area_m2": float(plan["S"]),
        "mac_m": float(plan["mac"]),
        "mass_kg": float(mass),
        "wing_struct_mass_kg": float(structure["total"]),
        "cd0": cd0,
        "vstall_ms": float(np.sqrt(2.0 * mass * job.mission.g / (rho * plan["S"] * stall["CLmax"]))),
        "finesse": float(result["finesse"]),
        "finesse_at_reference_cl": float(
            REFERENCE["cl_finesse"]
            / (cd0 + REFERENCE["cl_finesse"] ** 2 / (np.pi * float(plan["AR"]) * job.mission.oswald_efficiency))
        ),
    }

    references = {
        "area_m2": REFERENCE["area_m2"],
        "mac_m": REFERENCE["mac_m"],
        "mass_kg": REFERENCE["mass_kg"],
        "wing_struct_mass_kg": REFERENCE["wing_struct_mass_kg"],
        "cd0": REFERENCE["cd0"],
        "vstall_ms": REFERENCE["vstall_ms"],
        "finesse": REFERENCE["finesse"],
        "finesse_at_reference_cl": REFERENCE["finesse"],
    }
    errors = {key: relative_error(measured[key], references[key]) for key in measured}
    warnings = []
    if errors["vstall_ms"] > 10.0:
        consistency = stall_consistency(
            REFERENCE["mass_kg"],
            REFERENCE["area_m2"],
            REFERENCE["vstall_ms"],
            REFERENCE["clmax"],
            job.mission.altitude_m,
        )
        warnings.append(
            "Décrochage incohérent : à 2,5 kg, 0,63 m², 1,12 et 100 m "
            f"la vitesse est {measured['vstall_ms']:.2f} m/s. "
            f"Pour 10,5 m/s, CLmax implicite={consistency['implied_clmax']:.2f}, "
            f"ou surface implicite={consistency['implied_area_m2']:.3f} m² "
            f"avec CLmax=1,12."
        )
    if not result["valid"]:
        warnings.append(result["error"])

    return {
        "reference": REFERENCE,
        "calibrated_mission": job.mission,
        "measured": measured,
        "errors_pct": errors,
        "valid": result["valid"],
        "evaluation": result,
        "warnings": warnings,
    }
