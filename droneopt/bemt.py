"""Steady forward flight of a civil electric propeller, in SI units."""

from functools import lru_cache

import numpy as np

from .config import PropellerConfig
from .errors import DroneOptPhysicsError


def propeller_blade_chord(r_m: float, prop_cfg: PropellerConfig) -> float:
    """Return truncated-ellipse blade chord c(r) from hub radius to blade tip."""
    r_tip = 0.5 * float(prop_cfg.diameter_m)
    r_hub = 0.5 * float(prop_cfg.hub_diameter_m)
    xi = float(np.clip((float(r_m) - r_hub) / max(r_tip - r_hub, 1e-6), 0.0, 1.0))
    xi_eff = 0.985 * xi
    c_max = 0.13 * float(prop_cfg.diameter_m)
    return float(max(0.004, c_max * float(np.sqrt(max(0.0, 1.0 - 0.88 * (2.0 * xi_eff - 1.0) ** 2)))))


def propeller_blade_pitch_rad(r_m: float, prop_cfg: PropellerConfig) -> float:
    """Return constant-pitch aerodynamic blade twist angle beta(r) = arctan(pitch / (2*pi*r))."""
    return float(np.arctan(float(prop_cfg.pitch_m) / (2.0 * np.pi * max(float(r_m), 1e-4))))


@lru_cache(maxsize=32)
def _curve(
    diameter: float, hub: float, pitch: float, blades: int, stations: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Solve annular momentum and section loads at 1 m/s and 1 kg/m³.

    Positive rotation denotes a driven propeller. A bounded analytic polar
    approximates the blade sections. Only the converged powered branch is used.
    """
    prop = PropellerConfig(diameter_m=diameter, hub_diameter_m=hub, pitch_m=pitch, num_blades=blades)
    dr = (diameter - hub) / (2 * stations)
    r = hub / 2 + (np.arange(stations) + 0.5) * dr
    chord = np.array([propeller_blade_chord(float(x), prop) for x in r])
    beta = np.array([propeller_blade_pitch_rad(float(x), prop) for x in r])
    omega = np.linspace(0.9, 5, 241) * 2 * np.pi / pitch
    tangential = omega[:, None] * r
    axial = np.zeros_like(tangential)
    swirl = np.zeros_like(tangential)
    for _ in range(120):
        forward = 1 + axial
        rotating = tangential - swirl
        phi = np.arctan2(forward, rotating)
        alpha = beta - phi
        cl = 1.2 * np.tanh(2 * np.pi * alpha / 1.2)
        cd = 0.012 + 0.02 * cl**2
        scale = 0.5 * blades * chord * (forward**2 + rotating**2)
        normal = scale * (cl * np.cos(phi) - cd * np.sin(phi))
        circum = scale * (cl * np.sin(phi) + cd * np.cos(phi))
        loss = 2 / np.pi * np.arccos(np.exp(-blades * (diameter / 2 - r) / (2 * r * np.maximum(np.sin(phi), 1e-6))))
        flux = 4 * np.pi * r * loss * forward
        da = normal / flux - axial
        ds = circum / flux - swirl
        residual = np.maximum(abs(da), abs(ds)).max(axis=1)
        if np.all(residual < 1e-7):
            break
        axial = np.maximum(-0.45, axial + 0.15 * da)
        swirl = np.clip(swirl + 0.15 * ds, -tangential / 2, tangential / 2)
    thrust = normal.sum(axis=1) * dr
    power = (circum * r).sum(axis=1) * dr * omega
    valid = (residual < 1e-5) & (np.max(abs(alpha), axis=1) < np.deg2rad(28)) & (power > thrust)
    indices = np.flatnonzero(valid & (thrust > 0))
    if not len(indices):
        raise DroneOptPhysicsError("BEMT sans branche propulsive convergée")
    start = int(indices[0])
    if start and valid[start - 1]:
        start -= 1
    end = start + 1
    while end < len(thrust) and valid[end] and thrust[end] > thrust[end - 1]:
        end += 1
    if end - start < 2:
        raise DroneOptPhysicsError("BEMT hors domaine de convergence")
    return thrust[start:end], power[start:end], omega[start:end]


def bemt_power(
    prop: PropellerConfig, thrust_n: float | np.ndarray, speed_ms: float | np.ndarray, rho: float, *, stations: int = 32
) -> np.ndarray:
    """Return shaft power in W for axial flight, thrust in N and density in kg/m³.

    Infeasible samples in a speed sweep cost infinity. A scalar operating
    point outside the tabulated range fails explicitly.
    """
    v, t = np.broadcast_arrays(np.asarray(speed_ms, float), np.asarray(thrust_n, float))
    if not (
        8 <= stations <= 256
        and np.isfinite(rho)
        and rho > 0
        and np.all(np.isfinite(v) & (v > 0) & np.isfinite(t) & (t > 0))
    ):
        raise DroneOptPhysicsError("BEMT exige vitesse, densité et poussée positives et 8 à 256 stations")
    loads, powers, omega = _curve(prop.diameter_m, prop.hub_diameter_m, prop.pitch_m, prop.num_blades, stations)
    target = t / (rho * v**2 * np.cos(np.radians(prop.thrust_tilt_deg)))
    power = np.interp(target, loads, powers, left=np.inf, right=np.inf) * rho * v**3
    tip_speed = np.hypot(v, np.interp(target, loads, omega) * v * prop.diameter_m / 2)
    result = np.where(tip_speed < 260, power, np.inf)
    if not result.ndim and not np.isfinite(result):
        raise DroneOptPhysicsError("BEMT hors enveloppe de charge ou vitesse de bout de pale")
    return np.asarray(result)
