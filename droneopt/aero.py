"""Aérodynamique : atmosphère, traînée de profil par bandes, estimation du décrochage,
et polaire VLM (AeroSandbox) avec équilibrage par la position du CG."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from typing import Any, cast

import numpy as np

from .cancellation import checkpoint
from .config import (
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    PropellerConfig,
    Resolution,
    TailConfig,
    edf_thickness_scale,
    trapz,
)
from .errors import DroneOptPhysicsError

# Efficacité de la torsion sur la distribution de portance locale (théorie linéaire, amortie
# par l'induit). 2*pi/rad * 0.5 -> par degré :
TWIST_EFFECT_PER_DEG = 0.5 * 2.0 * np.pi * np.pi / 180.0


def isa(alt_m: float) -> tuple[float, float]:
    """Calculate ISA density and dynamic viscosity in the troposphere.

    Args:
        alt_m: Geometric altitude in meters.

    Returns:
        Density in kg/m^3 and dynamic viscosity in Pa*s.
    """
    assert alt_m >= 0
    T = 288.15 - 0.0065 * alt_m
    p = 101325.0 * (T / 288.15) ** 5.25588
    rho = p / (287.053 * T)
    mu = 1.458e-6 * T**1.5 / (T + 110.4)
    return rho, mu


def isa_speed_of_sound(alt_m: float) -> float:
    """Calculate ISA speed of sound (m/s) in the troposphere."""
    alt = float(alt_m)
    if not np.isfinite(alt) or alt < 0.0 or alt >= 44000.0:
        raise ValueError(f"Altitude ISA invalide : {alt_m!r}")
    temp_k = 288.15 - 0.0065 * alt
    return float(np.sqrt(1.4 * 287.053 * temp_k))


def prandtl_glauert_factor(mach: float, *, max_mach: float = 0.85) -> float:
    """Return Prandtl-Glauert compressibility factor beta = sqrt(1 - M^2) for M > 0.3, else 1.0."""
    m = float(mach)
    if not np.isfinite(m) or m < 0.0:
        raise ValueError(f"Nombre de Mach invalide : {mach!r}")
    if m <= 0.3:
        return 1.0
    m_eff = min(m, float(max_mach))
    return float(np.sqrt(max(1.0 - m_eff**2, 1e-4)))


def _skin_friction_cf(re: np.ndarray, laminar_fraction: float) -> np.ndarray:
    """Compute blended laminar/turbulent flat-plate skin-friction coefficient."""
    re_clipped = np.clip(re, 2e4, None)
    cf_turb = 0.455 / np.log10(re_clipped) ** 2.58
    cf_lam = 1.328 / np.sqrt(re_clipped)
    f = float(laminar_fraction)
    return cast(np.ndarray, f * cf_lam + (1.0 - f) * cf_turb)


def _compressibility_beta_array(
    V: np.ndarray, alt_m: float, *, max_mach: float = 0.85
) -> tuple[np.ndarray, np.ndarray]:
    """Return (mach_array, beta_pg_array) for an airspeed vector at altitude alt_m."""
    a_sound = isa_speed_of_sound(alt_m)
    mach = np.maximum(0.0, V / a_sound)
    if not np.any(mach > 0.3):
        return mach, np.ones_like(V, dtype=float)
    m_eff = np.minimum(mach, float(max_mach))
    beta = np.where(mach > 0.3, np.sqrt(np.maximum(1.0 - m_eff**2, 1e-4)), 1.0)
    return mach, beta


def fin_thickness_ratio(airfoil_name: str, default: float = 0.09) -> float:
    """Infer thickness-to-chord ratio from a symmetric NACA 4-digit fin airfoil name."""
    s = str(airfoil_name or "").strip().lower()
    if len(s) == 8 and s.startswith("naca") and s[4:].isdigit():
        digits = int(s[6:8])
        if digits > 0:
            return digits / 100.0
    return float(default)


def fin_interference_cd0(plan: Mapping[str, Any], fins: FinConfig | None) -> float:
    """Compute wing-fin junction interference drag increment referenced to wing S_ref."""
    if fins is None or not fins.enabled:
        return 0.0
    tc_root = fin_thickness_ratio(fins.airfoil_name)
    s_fin = fins.single_fin_area_m2()
    return float(fins.num_fins * 1.2 * (tc_root**2) * (s_fin / float(plan["S"])))


def fin_profile_cd0(
    plan: Mapping[str, Any], mission: Mission, V: float | np.ndarray, fins: FinConfig | None
) -> np.ndarray:
    """Calculate strip-integrated profile and interference CD0 of vertical fins."""
    V = np.atleast_1d(np.asarray(V, dtype=float))
    if fins is None or not fins.enabled:
        return np.zeros_like(V, dtype=float)
    rho, mu = isa(mission.altitude_m)
    height = float(fins.height_m)
    c_root = float(fins.root_chord_m)
    taper = float(fins.taper_ratio)
    zz = np.linspace(0.0, height, 41)
    cc = c_root * (1.0 - (1.0 - taper) * (zz / height))
    tc = fin_thickness_ratio(fins.airfoil_name)
    ff_fin = 1.0 + 2.0 * tc + 60.0 * tc**4
    re = np.clip(rho * V[:, None] * cc[None, :] / mu, 2e4, None)
    cf_turb = 0.455 / np.log10(re) ** 2.58
    cf_lam = 1.328 / np.sqrt(re)
    f = mission.laminar_fraction
    cf = f * cf_lam + (1.0 - f) * cf_turb
    wet_fins = 2.0 * fins.num_fins * (1.0 + 0.25 * tc) * trapz(cf * cc[None, :], zz, axis=1)
    mach, beta = _compressibility_beta_array(V, mission.altitude_m)
    if np.any(mach > 0.3):
        ff_eff = 1.0 + (ff_fin - 1.0) / beta
        cd0_visc = ff_eff * mission.excess_drag * wet_fins / float(plan["S"])
        return cast(np.ndarray, cd0_visc + fin_interference_cd0(plan, fins) / beta)
    cd0_visc = ff_fin * mission.excess_drag * wet_fins / float(plan["S"])
    return cast(np.ndarray, cd0_visc + fin_interference_cd0(plan, fins))


def tail_profile_cd0(
    plan: dict[str, Any] | Any, mission: Mission, V: float | np.ndarray, tail: TailConfig | None
) -> np.ndarray:
    """Calculate zero-lift drag coefficient CD0 of the rear tail body using Raymer/Hoerner form factor."""
    V = np.atleast_1d(np.asarray(V, dtype=float))
    if tail is None or not tail.enabled:
        return np.zeros_like(V, dtype=float)
    rho, mu = isa(mission.altitude_m)
    re = rho * np.maximum(V, 1e-3) * float(tail.body_length_m) / mu
    cf = _skin_friction_cf(re, mission.laminar_fraction)
    ff = float(tail.hoerner_form_factor())
    q_interf = 1.0
    s_wet = float(tail.wetted_area_m2())
    s_ref = float(plan["S"])
    mach, beta = _compressibility_beta_array(V, mission.altitude_m)
    ff_eff = (1.0 + (ff - 1.0) / beta) if np.any(mach > 0.3) else ff
    skin = ff_eff * q_interf * cf * (s_wet / max(s_ref, 1e-12))
    if tail.afterbody is not None:
        root, base = tail.afterbody.areas(np.array([0.0, 1.0]))
        # Hoerner base coefficient on frontal area, converted to wing reference area.
        base_drag = 0.029 * (base / root) ** 1.5 / np.sqrt(np.maximum(skin * s_ref / root, 1e-12))
        return cast(np.ndarray, skin + base_drag * root / s_ref + tail.afterbody.upsweep_cd0(s_ref))
    return skin


def jet_nacelle_cd0(
    plan: dict[str, Any] | Any, mission: Mission, V: float | np.ndarray, jet: JetConfig | None
) -> np.ndarray:
    """Calculate zero-lift drag coefficient CD0 of the jet/EDF nacelle using Raymer form & interference factors."""
    V = np.atleast_1d(np.asarray(V, dtype=float))
    if jet is None or not jet.enabled:
        return np.zeros_like(V, dtype=float)
    rho, mu = isa(mission.altitude_m)
    re = rho * np.maximum(V, 1e-3) * float(jet.nacelle_length_m) / mu
    cf = _skin_friction_cf(re, mission.laminar_fraction)
    ff = float(jet.nacelle_form_factor())
    q_interf = 1.25  # dorsal nacelle-airframe interference factor (Raymer Ch. 12)
    s_wet = float(jet.nacelle_wetted_area_m2())
    s_ref = float(plan["S"])
    mach, beta = _compressibility_beta_array(V, mission.altitude_m)
    ff_eff = (1.0 + (ff - 1.0) / beta) if np.any(mach > 0.3) else ff
    return ff_eff * q_interf * cf * (s_wet / max(s_ref, 1e-12))


def propeller_momentum_performance(
    prop: PropellerConfig,
    thrust_n: float,
    v_inf_ms: float,
    rho_air: float,
    *,
    profile_loss_factor: float = 0.82,
    drivetrain_efficiency: float = 0.85,
) -> dict[str, float]:
    """Compute Froude actuator-disk induced velocity, ideal/effective efficiency, and power.

    Args:
        prop: Propeller configuration providing disk area and thrust tilt angle.
        thrust_n: Required axial forward thrust in newtons (>= 0).
        v_inf_ms: Freestream airspeed in meters per second (>= 0).
        rho_air: Ambient air density in kg/m^3 (> 0).
        profile_loss_factor: Blade profile, tip-loss, and swirl efficiency multiplier in ]0, 1].
        drivetrain_efficiency: Motor x ESC electrical efficiency in ]0, 1].

    Returns:
        Dictionary with disk_area_m2, thrust_disk_n, induced_velocity_ms, slipstream_velocity_ms,
        ideal_efficiency, propulsive_efficiency, ideal_power_w, shaft_power_w, and electric_power_w.
    """
    t_req = float(thrust_n)
    v_inf = float(v_inf_ms)
    rho = float(rho_air)
    k_prof = float(profile_loss_factor)
    eta_dt = float(drivetrain_efficiency)
    if not all(np.isfinite(val) for val in (t_req, v_inf, rho, k_prof, eta_dt)):
        raise ValueError("Les paramètres de performance hélice doivent être finis.")
    if t_req < 0.0 or v_inf < 0.0 or rho <= 0.0:
        raise ValueError("La poussée (>= 0), la vitesse (>= 0) et la densité (> 0) doivent être valides.")
    if not (0.0 < k_prof <= 1.0) or not (0.0 < eta_dt <= 1.0):
        raise ValueError("Les facteurs de rendement hélice/chaîne doivent être dans ]0, 1].")

    a_disk = float(prop.disk_area_m2())
    tilt_cos = max(0.1, float(np.cos(np.radians(prop.thrust_tilt_deg))))
    thrust_disk = t_req / tilt_cos
    v_i = 0.5 * (-v_inf + float(np.sqrt(v_inf**2 + (2.0 * thrust_disk) / max(rho * a_disk, 1e-12))))
    if v_inf == 0.0:
        eta_i = 0.0
    elif thrust_disk == 0.0:
        eta_i = 1.0
    else:
        eta_i = float(v_inf / (v_inf + v_i))
    eta_p = float(k_prof * eta_i * tilt_cos)
    ideal_power = float(thrust_disk * (v_inf + v_i))
    if v_inf > 0.0 and t_req > 0.0:
        shaft_power = float((t_req * v_inf) / max(eta_p, 1e-12))
    elif t_req == 0.0:
        shaft_power = 0.0
    else:
        shaft_power = float(ideal_power / max(k_prof, 1e-12))
    electric_power = float(shaft_power / eta_dt)
    return {
        "disk_area_m2": a_disk,
        "thrust_disk_n": float(thrust_disk),
        "induced_velocity_ms": float(v_i),
        "slipstream_velocity_ms": float(v_inf + 2.0 * v_i),
        "ideal_efficiency": float(eta_i),
        "propulsive_efficiency": float(eta_p),
        "ideal_power_w": float(ideal_power),
        "shaft_power_w": float(shaft_power),
        "electric_power_w": float(electric_power),
    }


def profile_cd0(
    plan: Mapping[str, Any],
    mission: Mission,
    V: float | np.ndarray,
    fins: FinConfig | None = None,
    *,
    tail: TailConfig | None = None,
    jet: JetConfig | None = None,
) -> np.ndarray:
    """Calculate profile and parasite drag coefficients across Reynolds bands.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission configuration.
        V: One speed or an array of speeds in meters per second.
        fins: Optional vertical fin configuration.
        tail: Optional rear tail cone/boom-pod configuration.
        jet: Optional jet/EDF nacelle configuration.

    Returns:
        Zero-lift drag coefficients referenced to planform area.
    """
    V = np.atleast_1d(np.asarray(V, dtype=float))
    rho, mu = isa(mission.altitude_m)
    h = plan["span"] / 2.0
    yy = np.linspace(0.0, h, 41)
    cc = np.interp(yy, plan["y"], plan["c"])
    t = mission.thickness_ratio
    ff = 1.0 + 2.0 * t + 60.0 * t**4
    re = np.clip(rho * V[:, None] * cc[None, :] / mu, 2e4, None)
    cf_turb = 0.455 / np.log10(re) ** 2.58
    cf_lam = 1.328 / np.sqrt(re)
    f = mission.laminar_fraction
    cf = f * cf_lam + (1.0 - f) * cf_turb
    wet = 4.0 * (1.0 + 0.25 * t) * trapz(cf * cc[None, :], yy, axis=1)  # 2 faces x 2 demi-ailes
    mach, beta = _compressibility_beta_array(V, mission.altitude_m)
    if np.any(mach > 0.3):
        ff_eff = 1.0 + (ff - 1.0) / beta
        cd_wave = np.where(mach > 0.75, 20.0 * (np.minimum(mach, 0.85) - 0.75) ** 4, 0.0)
        base_cd0 = ff_eff * mission.excess_drag * wet / plan["S"] + (mission.extra_cda_m2 / plan["S"]) / beta + cd_wave
    else:
        base_cd0 = ff * mission.excess_drag * wet / plan["S"] + mission.extra_cda_m2 / plan["S"]

    if mission.edf_spacing_m:
        # Apply the same profile model locally to the enlarged centre sections.
        local_t = t * edf_thickness_scale(yy, mission.edf_spacing_m)
        local_ff = 1.0 + 2.0 * local_t + 60.0 * local_t**4
        if np.any(mach > 0.3):
            local_ff = 1.0 + (local_ff - 1.0) / beta[:, None]
        body_wet = 4.0 * trapz(cf * cc * (1.0 + 0.25 * local_t) * local_ff, yy, axis=1)
        old_ff = ff_eff if np.any(mach > 0.3) else ff
        base_cd0 += mission.excess_drag * (body_wet - wet * old_ff) / plan["S"]
    total_cd0 = base_cd0
    if fins is not None and fins.enabled:
        total_cd0 = total_cd0 + fin_profile_cd0(plan, mission, V, fins)
    if tail is not None and tail.enabled:
        total_cd0 = total_cd0 + tail_profile_cd0(plan, mission, V, tail)
    if jet is not None and jet.enabled and not mission.edf_spacing_m:
        total_cd0 = total_cd0 + jet_nacelle_cd0(plan, mission, V, jet)
    return cast(np.ndarray, total_cd0)


def stall_estimate(design: Mapping[str, Any], plan: Mapping[str, Any], mission: Mission) -> dict[str, Any]:
    """Estimate wing CLmax using Schrenk loading and washout corrections.

    Args:
        design: Decoded design dictionary.
        plan: Planform geometry dictionary.
        mission: Mission configuration.

    Returns:
        Estimated CLmax and spanwise stall-analysis quantities.

    Note:
        This is an engineering estimate, not a spanwise VLM or CFD stall model.
    """
    h = plan["span"] / 2.0
    S = plan["S"]
    y = np.linspace(0.0, h, 61)
    c = np.interp(y, plan["y"], plan["c"])
    eta = design.get("eta")
    station_y = np.linspace(0, h, len(design["twists"])) if eta is None else np.asarray(eta) * h
    tw = np.interp(y, station_y, design["twists"])
    c_ell = 4.0 * S / (np.pi * plan["span"]) * np.sqrt(np.clip(1.0 - (y / h) ** 2, 0.0, None))
    s = 0.5 * (c + c_ell) / c

    tw_mean = trapz(tw * c, y) / trapz(c, y)
    sweep_loc = np.interp(y[:-1], station_y[:-1], design["sweeps"])
    cos_l = np.cos(np.radians(np.append(sweep_loc, sweep_loc[-1])))
    cl_base = TWIST_EFFECT_PER_DEG * cos_l * (tw - tw_mean)

    rho, mu = isa(mission.altitude_m)
    re_loc = rho * mission.v_cruise * c / mu
    clmax_loc = mission.cl_max_section * np.clip((re_loc / 2e5) ** 0.15, 0.6, 1.15)

    margin = (clmax_loc - cl_base) / s
    # on ignore l'extrême bout (s -> 0.5, bande peu fiable) mais on garde 98 % de la demi-envergure
    CLmax = float(np.min(margin[:-1]))
    return {
        "CLmax": max(CLmax, 0.05),
        "y": y,
        "chord": c,
        "twist": tw,
        "s": s,
        "cl_base": cl_base,
        "clmax_loc": clmax_loc,
        "Re_loc": re_loc,
    }


def spanwise_cl(stall: dict[str, Any], CL: float) -> np.ndarray:
    """Calculate the spanwise section lift coefficient at a specified wing CL.

    Args:
        stall: Stall-estimation dictionary.
        CL: Total wing lift coefficient.

    Returns:
        Local section lift coefficients along the span.
    """
    assert np.isfinite(CL)
    return cast(np.ndarray, CL * stall["s"] + stall["cl_base"])


def spanwise_lift_distribution(
    x_vec: np.ndarray, job: JobConfig, cl_cruise: float
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spanwise stations, local cruise cl, and Reynolds-adjusted clmax."""
    from .config import decode, planform

    d = decode(x_vec, job.param_mode, job.mission)
    p = planform(d)
    st = stall_estimate(d, p, job.mission)
    cl = spanwise_cl(st, cl_cruise)
    return st["y"], cl, st["clmax_loc"]


# --------------------------------------------------------------------------- #
# VLM
# --------------------------------------------------------------------------- #
def _validate_airplane_for_vlm(airplane: Any) -> None:
    """Validate that an AeroSandbox Airplane has non-degenerate lifting surfaces before VLM solve."""
    wings = getattr(airplane, "wings", None)
    if not wings:
        raise ValueError("Modèle VLM invalide : aucune surface portante définie.")
    s_ref = float(airplane.s_ref)
    c_ref = float(airplane.c_ref)
    xyz_ref = np.asarray(airplane.xyz_ref, dtype=float)
    if not np.isfinite(s_ref) or s_ref <= 1e-9 or not np.isfinite(c_ref) or c_ref <= 1e-9:
        raise ValueError(f"Références aérodynamiques VLM dégénérées (s_ref={s_ref}, c_ref={c_ref}).")
    if xyz_ref.shape != (3,) or not np.all(np.isfinite(xyz_ref)):
        raise ValueError("xyz_ref du modèle VLM doit contenir 3 coordonnées finies.")
    for wing in wings:
        xsecs = getattr(wing, "xsecs", None)
        if not xsecs or len(xsecs) < 2:
            raise ValueError(f"Surface VLM {getattr(wing, 'name', '?')!r} a moins de 2 sections.")
        prev_xyz: np.ndarray | None = None
        for sec in xsecs:
            chord = float(sec.chord)
            xyz = np.asarray(sec.xyz_le, dtype=float)
            if not np.isfinite(chord) or chord <= 1e-6:
                raise ValueError(f"Corde VLM dégénérée ({chord}) sur {getattr(wing, 'name', '?')!r}.")
            if xyz.shape != (3,) or not np.all(np.isfinite(xyz)):
                raise ValueError(f"Coordonnées de section VLM non finies sur {getattr(wing, 'name', '?')!r}.")
            if prev_xyz is not None and float(np.linalg.norm(xyz - prev_xyz)) <= 1e-7:
                raise ValueError(f"Panneau VLM dégénéré (sections confondues) sur {getattr(wing, 'name', '?')!r}.")
            prev_xyz = xyz


def dynamic_pressure(rho: float, speed: float) -> float:
    """Return q in Pa from density in kg/m³ and true airspeed in m/s."""
    q = 0.5 * rho * speed * speed
    if speed <= 0 or not np.isfinite(q) or q <= 1e-9:
        raise DroneOptPhysicsError("Pression dynamique nulle ou non physique")
    return float(q)


def _vlm(airplane: Any, V: float | np.ndarray, alpha: float, beta: float, atm: Any, res: Resolution) -> dict[str, Any]:
    """Run one AeroSandbox vortex-lattice case and flatten finite scalar results.

    Args:
        airplane: AeroSandbox airplane model.
        V: Flight speed in meters per second.
        alpha: Angle of attack in radians.
        beta: Sideslip angle in radians.
        atm: AeroSandbox atmosphere object.
        res: VLM panel resolution.

    Returns:
        A dictionary of finite scalar aerodynamic coefficients.
    """
    import aerosandbox as asb

    checkpoint()
    v_val, a_val, b_val = float(V), float(alpha), float(beta)
    if not (np.isfinite(v_val) and v_val > 0.0 and np.isfinite(a_val) and np.isfinite(b_val)):
        raise ValueError(f"Point de vol VLM invalide (V={V}, alpha={alpha}, beta={beta}).")
    _validate_airplane_for_vlm(airplane)

    op = asb.OperatingPoint(
        atmosphere=atm, velocity=v_val, alpha=float(np.degrees(a_val)), beta=float(np.degrees(b_val))
    )
    vlm = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=res.spanwise,
        chordwise_resolution=res.chordwise,
    )
    r = vlm.run()
    out = {k: float(np.asarray(v).reshape(-1)[0]) for k, v in r.items() if np.size(v) == 1}
    derivatives = getattr(airplane, "afterbody_derivatives", None)
    if derivatives is not None:
        normal, pitch, yaw = derivatives
        out["CL"] += normal * a_val
        out["Cm"] += pitch * a_val
        out["CY"] -= normal * b_val
        out["Cn"] += yaw * b_val
    for req_key in ("CL", "Cm", "CD", "Cn", "Cl", "CY"):
        if req_key not in out or not np.isfinite(out[req_key]):
            raise ValueError(f"Divergence VLM : coefficient {req_key!r} manquant ou non fini.")
    return out


def directional_stability_vlm(
    airplane: Any,
    mission: Mission,
    res: Resolution,
    alpha_deg: float = 0.0,
    beta_deg: float = 2.0,
) -> dict[str, float]:
    """Compute lateral-directional VLM derivatives (Cn_beta, Cl_beta, CY_beta) and zero-beta values."""
    import aerosandbox as asb

    if not np.isfinite(beta_deg) or beta_deg == 0.0:
        raise ValueError("beta_deg doit être fini et non nul pour calculer les dérivées directionnelles.")
    atm = asb.Atmosphere(altitude=mission.altitude_m)
    V = mission.v_cruise
    alpha_rad, beta_rad = float(np.radians(alpha_deg)), float(np.radians(beta_deg))
    r0 = _vlm(airplane, V, alpha_rad, 0.0, atm, res)
    rb = _vlm(airplane, V, alpha_rad, beta_rad, atm, res)
    return {
        "Cn_0": float(r0["Cn"]),
        "CY_0": float(r0["CY"]),
        "Cl_0": float(r0["Cl"]),
        "Cn_beta": float((rb["Cn"] - r0["Cn"]) / beta_rad),
        "Cl_beta": float((rb["Cl"] - r0["Cl"]) / beta_rad),
        "CY_beta": float((rb["CY"] - r0["CY"]) / beta_rad),
    }


def vlm_trim(
    airplane: Any,
    mission: Mission,
    res: Resolution,
    CL_req: float,
    check_directional: bool = False,
    alpha_probe: float = 5.0,
    beta_probe: float = 3.0,
    *,
    centered_diff: bool = False,
    delta_alpha_deg: float = 1.0,
    mach: float | None = None,
    c_ref_override: float | None = None,
) -> dict[str, Any]:
    """Solve longitudinal VLM trim CG, neutral point, static margin, induced drag, and optional Cn_beta.

    Trim CG places pitch moment at cruise to zero: x_cg = x_ref - (Cm_ref / CL_req) * c_ref.
    Applies Prandtl-Glauert compressibility scaling for M > 0.3 when applicable.
    """
    import aerosandbox as asb

    cl_target = float(CL_req)
    if not np.isfinite(cl_target) or cl_target <= 0.0:
        raise ValueError(f"CL_req doit être fini et > 0 (reçu {CL_req!r}).")
    if not np.isfinite(alpha_probe) or abs(float(alpha_probe)) < 1e-3:
        raise ValueError(f"alpha_probe invalide : {alpha_probe!r}")

    atm = asb.Atmosphere(altitude=mission.altitude_m)
    V = float(mission.v_cruise)
    eff_mach = float(mach) if mach is not None else float(V / isa_speed_of_sound(mission.altitude_m))
    beta_pg = prandtl_glauert_factor(eff_mach)

    s_ref, c_ref_ap, x_ref = float(airplane.s_ref), float(airplane.c_ref), float(airplane.xyz_ref[0])
    dynamic_pressure(isa(mission.altitude_m)[0], V)
    for reference in (s_ref, c_ref_ap, c_ref_override):
        if reference is not None and (not np.isfinite(reference) or reference <= 1e-9):
            raise DroneOptPhysicsError("Surface ou corde de référence nulle ou non physique")
    c_ref = (
        float(c_ref_override)
        if (c_ref_override is not None and np.isfinite(c_ref_override) and c_ref_override > 0.0)
        else c_ref_ap
    )

    alpha_probe = float(np.radians(alpha_probe))
    r0 = _vlm(airplane, V, 0.0, 0.0, atm, res)
    r1 = _vlm(airplane, V, alpha_probe, 0.0, atm, res)
    if abs(r1["CL"] - r0["CL"]) <= 1e-9:
        raise ValueError("Pente de portance VLM quasi nulle : impossible de résoudre le trim.")

    da = alpha_probe
    cl_incomp_req = beta_pg * cl_target
    if centered_diff:
        d_step = float(np.radians(delta_alpha_deg))
        if not np.isfinite(d_step) or d_step <= 0.0:
            raise ValueError(f"delta_alpha_deg doit être > 0 (reçu {delta_alpha_deg!r}).")
        alpha_est = float(alpha_probe * (cl_incomp_req - r0["CL"]) / (r1["CL"] - r0["CL"]))
        rm = _vlm(airplane, V, alpha_est - d_step, 0.0, atm, res)
        rp = _vlm(airplane, V, alpha_est + d_step, 0.0, atm, res)
        da2 = 2.0 * d_step
        cla_incomp = (rp["CL"] - rm["CL"]) / da2
        cma_incomp = (rp["Cm"] - rm["Cm"]) / da2
        if not np.isfinite(cla_incomp) or cla_incomp <= 0.5:
            raise ValueError(f"pente de portance non physique ({cla_incomp:.2f}/rad)")
        cl_mid = 0.5 * (rp["CL"] + rm["CL"])
        cm_mid = 0.5 * (rp["Cm"] + rm["Cm"])
        alpha_trim = float(alpha_est + (cl_incomp_req - cl_mid) / cla_incomp)
        cm_ref_incomp = float(cm_mid + cma_incomp * (alpha_trim - alpha_est))
    else:
        cla_incomp = (r1["CL"] - r0["CL"]) / da
        cma_incomp = (r1["Cm"] - r0["Cm"]) / da
        if not np.isfinite(cla_incomp) or cla_incomp <= 0.5:
            raise ValueError(f"pente de portance non physique ({cla_incomp:.2f}/rad)")
        alpha_trim = float(alpha_probe * (cl_incomp_req - r0["CL"]) / (r1["CL"] - r0["CL"]))
        cm_ref_incomp = float(r0["Cm"] + (r1["Cm"] - r0["Cm"]) * alpha_trim / alpha_probe)

    if beta_pg != 1.0:
        CLa = float(cla_incomp / beta_pg)
        Cma = float(cma_incomp / beta_pg)
        Cm_ref = float(cm_ref_incomp / beta_pg)
        cm0_ref = float(r0["Cm"] / beta_pg)
    else:
        CLa = float(cla_incomp)
        Cma = float(cma_incomp)
        Cm_ref = float(cm_ref_incomp)
        cm0_ref = float(r0["Cm"])

    if not np.isfinite([CLa, Cma, Cm_ref, x_ref]).all() or CLa <= 1e-9:
        raise DroneOptPhysicsError("Dérivées de trim invalides")
    x_np = float(x_ref - (Cma / CLa) * c_ref)
    x_cg = float(x_ref - (Cm_ref / cl_target) * c_ref)
    sm = float((x_np - x_cg) / c_ref)
    cm_trim = float(Cm_ref + cl_target * (x_cg - x_ref) / c_ref)
    cm_alpha_cg = float(-CLa * sm)

    rt = _vlm(airplane, V, alpha_trim, 0.0, atm, res)
    CDi = float(rt.get("CD", rt.get("CDi", np.nan)))
    if not np.isfinite(CDi) or CDi < -1e-4:
        raise ValueError(f"Traînée induite VLM invalide : CDi={CDi!r}")

    cnb = np.nan
    clb = np.nan
    if check_directional:
        if not np.isfinite(beta_probe) or beta_probe == 0.0:
            raise ValueError(f"beta_probe invalide : {beta_probe!r}")
        beta_rad = float(np.radians(beta_probe))
        rb = _vlm(airplane, V, alpha_trim, beta_rad, atm, res)
        cnb = float((rb["Cn"] - rt["Cn"]) / beta_rad)
        clb = float((rb["Cl"] - rt["Cl"]) / beta_rad)
        if not (np.isfinite(cnb) and np.isfinite(clb)):
            raise ValueError("Dérivées directionnelles VLM non finies.")

    return {
        "s_ref": s_ref,
        "c_ref": c_ref,
        "x_ref": x_ref,
        "CLa": CLa,
        "Cma": Cma,
        "alpha_trim_rad": alpha_trim,
        "alpha_trim": float(np.degrees(alpha_trim)),
        "Cm_ref": Cm_ref,
        "cm_trim": cm_trim,
        "Cm0": cm0_ref,
        "cm_alpha_cg": cm_alpha_cg,
        "x_np": x_np,
        "x_cg": x_cg,
        "static_margin": sm,
        "CDi": CDi,
        "cnb": float(cnb),
        "clb": float(clb),
        "CL0": float(r0["CL"] / beta_pg) if beta_pg != 1.0 else float(r0["CL"]),
        "beta_pg": float(beta_pg),
        "mach": float(eff_mach),
    }


def compute_vlm_polar(
    x_vec: Any,
    job: Any,
    alphas_deg: Sequence[float] | None = None,
    *,
    alpha_ref_deg: float | None = None,
    cl_cruise: float | None = None,
    res_override: Resolution | None = None,
) -> dict[str, Any]:
    """Compute a VLM angle-of-attack polar, spanwise loading, and panel Cp/circulation data."""
    import aerosandbox as asb

    from .geometry import build_airplane

    alpha_target = float(alpha_ref_deg if alpha_ref_deg is not None else getattr(job.mission, "alpha_deg", 3.0))
    base_alphas = list(alphas_deg) if alphas_deg is not None else [-4.0, -2.0, 0.0, 2.0, 4.0, 6.0, 8.0, 10.0]
    alpha_list = sorted({round(float(a), 6) for a in [*base_alphas, alpha_target]})

    tail_cfg = getattr(job, "tail", None)
    prop_mode = getattr(job, "active_propulsion_mode", "none")
    jet_cfg = getattr(job, "jet", None) if prop_mode == "jet" else None
    airplane, plan, _design = build_airplane(
        x_vec,
        job.mission,
        job.param_mode,
        winglets=job.winglets,
        fins=job.fins,
        tail=tail_cfg,
    )
    _validate_airplane_for_vlm(airplane)
    atm = asb.Atmosphere(altitude=float(job.mission.altitude_m))
    v_inf = float(job.mission.v_cruise)
    res = res_override or job.resolution
    cd0 = float(profile_cd0(plan, job.mission, v_inf, fins=job.fins, tail=tail_cfg, jet=jet_cfg)[0])
    rho, _ = isa(float(job.mission.altitude_m))
    q_dyn = dynamic_pressure(rho, v_inf)
    mach = float(v_inf / isa_speed_of_sound(float(job.mission.altitude_m)))
    beta_pg = prandtl_glauert_factor(mach)

    cl_list: list[float] = []
    cdi_list: list[float] = []
    cd0_list: list[float] = []
    cd_list: list[float] = []
    cm_list: list[float] = []
    ld_list: list[float] = []
    flight_point: dict[str, float] = {}
    vlm_panels: dict[str, Any] = {}

    target_rounded = round(alpha_target, 6)
    for alpha in alpha_list:
        checkpoint()
        op = asb.OperatingPoint(atmosphere=atm, velocity=v_inf, alpha=float(alpha), beta=0.0)
        vlm = asb.VortexLatticeMethod(
            airplane=airplane,
            op_point=op,
            spanwise_resolution=res.spanwise,
            chordwise_resolution=res.chordwise,
        )
        raw = vlm.run()
        cl_raw = float(np.asarray(raw["CL"]).reshape(-1)[0])
        cdi_val = float(np.asarray(raw.get("CD", raw.get("CDi", 0.0))).reshape(-1)[0])
        cm_raw = float(np.asarray(raw["Cm"]).reshape(-1)[0])
        if not (np.isfinite(cl_raw) and np.isfinite(cdi_val) and np.isfinite(cm_raw)):
            raise ValueError(f"Divergence VLM sur la polaire à alpha={alpha}°.")
        cl_val = cl_raw / beta_pg if beta_pg != 1.0 else cl_raw
        cm_val = cm_raw / beta_pg if beta_pg != 1.0 else cm_raw
        cd_tot = max(cdi_val + cd0, 1e-6)
        ld_val = cl_val / cd_tot

        cl_list.append(cl_val)
        cdi_list.append(cdi_val)
        cd0_list.append(cd0)
        cd_list.append(cd_tot)
        cm_list.append(cm_val)
        ld_list.append(ld_val)

        if abs(alpha - target_rounded) <= 1e-6:
            fl = np.asarray(vlm.front_left_vertices, dtype=float)
            fr = np.asarray(vlm.front_right_vertices, dtype=float)
            br = np.asarray(vlm.back_right_vertices, dtype=float)
            bl = np.asarray(vlm.back_left_vertices, dtype=float)
            fg = np.asarray(vlm.forces_geometry, dtype=float)
            areas = np.maximum(np.asarray(vlm.areas, dtype=float).reshape(-1), 1e-9)
            delta_cp = fg[:, 2] / (q_dyn * areas)
            flight_point = {
                "alpha_deg": float(alpha_target),
                "CL": cl_val,
                "CDi": cdi_val,
                "CD0": cd0,
                "CD": cd_tot,
                "Cm": cm_val,
                "LD": ld_val,
            }
            vlm_panels = {
                "front_left": fl,
                "front_right": fr,
                "back_right": br,
                "back_left": bl,
                "vortex_strengths": np.asarray(vlm.vortex_strengths, dtype=float).reshape(-1),
                "forces_geometry": fg,
                "areas": areas,
                "delta_cp": np.asarray(delta_cp, dtype=float).reshape(-1),
            }

    cl_for_span = float(
        cl_cruise if (cl_cruise is not None and np.isfinite(cl_cruise)) else flight_point.get("CL", 0.2)
    )
    y_span, cl_span, clmax_loc = spanwise_lift_distribution(x_vec, job, cl_for_span)
    return {
        "alphas_deg": [float(a) for a in alpha_list],
        "CL": cl_list,
        "CDi": cdi_list,
        "CD0": cd0_list,
        "CD": cd_list,
        "Cm": cm_list,
        "LD": ld_list,
        "flight_point": flight_point,
        "spanwise": {
            "y": np.asarray(y_span, dtype=float).tolist(),
            "cl": np.asarray(cl_span, dtype=float).tolist(),
            "cl_max": np.asarray(clmax_loc, dtype=float).tolist(),
        },
        "vlm_panels": vlm_panels,
    }
