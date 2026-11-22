"""Modèle de masse de l'aile : peau/nervures imprimées + semelles de longeron dimensionnées
en résistance et en rigidité (charge elliptique, facteur de charge ultime)."""
from __future__ import annotations

import numpy as np

from .config import Mission, trapz


def _tail_integral(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integrate from each spanwise station to the tip using cumulative trapezoids.

    Args:
        f: Spanwise distributed quantity.
        y: Monotonically increasing spanwise station coordinates.

    Returns:
        The cumulative integral from each station to the tip.
    """
    assert len(f) == len(y) and len(y) >= 2
    assert np.all(np.diff(y) > 0)
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(y)
    out = np.zeros_like(f)
    out[:-1] = np.cumsum(seg[::-1])[::-1]
    return out


def structure_mass(plan: dict, mission: Mission, total_mass_kg: float) -> dict:
    """Estimate wing skin, spar, web, and miscellaneous structural mass.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission and structural-property configuration.
        total_mass_kg: Aircraft mass used to estimate the ultimate bending load.

    Returns:
        A dictionary containing total and component masses plus root moment.
    """
    assert total_mass_kg > 0
    b = plan["span"]
    h = b / 2.0
    t = mission.thickness_ratio
    y = np.linspace(0.0, h, 81)
    c = np.interp(y, plan["y"], plan["c"])
    S = plan["S"]

    # Peau + nervures
    swet = 2.0 * S * (1.0 + 0.25 * t)
    m_skin = mission.skin_density_kg_m2 * swet

    # Charge elliptique sur une demi-aile
    W = total_mass_kg * mission.g
    L_half = 0.5 * mission.ultimate_load_factor * W * (1.0 - mission.relief_factor)
    l0 = 4.0 * L_half / (np.pi * h)
    lift = l0 * np.sqrt(np.clip(1.0 - (y / h) ** 2, 0.0, None))
    shear = _tail_integral(lift, y)
    moment = _tail_integral(shear, y)

    # Semelles : max(résistance, rigidité, section minimale)
    depth = 0.70 * t * c
    a_stress = moment / (mission.cap_sigma_pa * depth)
    kappa_max = 2.0 * (mission.max_tip_deflection * h) / h**2      # courbure admissible (flèche en bout)
    # Charge de service ~ charge ultime / 1.5
    a_stiff = (moment / 1.5) / (mission.cap_E_pa * kappa_max * depth**2 / 2.0)
    area = np.maximum.reduce([a_stress, a_stiff, np.full_like(y, mission.cap_min_area_m2)])

    # 2 semelles x 2 demi-ailes
    m_caps = mission.spar_knockdown * mission.cap_density * 4.0 * trapz(area, y)
    m_web = mission.web_fraction * m_caps
    m_misc = mission.misc_fraction * (m_skin + m_caps + m_web)
    total = m_skin + m_caps + m_web + m_misc
    return dict(total=total, skin=m_skin, caps=m_caps, web=m_web, misc=m_misc,
                root_moment_Nm=float(moment[0]))


def converge_mass(plan: dict, mission: Mission, n_iter: int = 8) -> tuple[float, dict]:
    """Solve the fixed-point relation between aircraft mass and wing structural mass.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission and structural-property configuration.
        n_iter: Maximum number of fixed-point iterations.

    Returns:
        The converged total mass and final structural-mass dictionary.
    """
    assert n_iter >= 1
    m = mission.fixed_mass_kg + 0.3
    st = structure_mass(plan, mission, m)
    for _ in range(n_iter):
        st = structure_mass(plan, mission, m)
        m_new = mission.fixed_mass_kg + st["total"]
        if abs(m_new - m) < 1e-5:
            m = m_new
            break
        m = m_new
    return m, st
