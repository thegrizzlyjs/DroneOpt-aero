"""Aérodynamique : atmosphère, traînée de profil par bandes, estimation du décrochage,
et polaire VLM (AeroSandbox) avec équilibrage par la position du CG."""
from __future__ import annotations

import numpy as np

from .config import FinConfig, Mission, Resolution, trapz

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


def fin_thickness_ratio(airfoil_name: str, default: float = 0.09) -> float:
    """Infer thickness-to-chord ratio from a symmetric NACA 4-digit fin airfoil name."""
    s = str(airfoil_name or "").strip().lower()
    if len(s) == 8 and s.startswith("naca") and s[4:].isdigit():
        digits = int(s[6:8])
        if digits > 0:
            return digits / 100.0
    return float(default)


def fin_interference_cd0(plan: dict, fins: FinConfig | None) -> float:
    """Compute wing-fin junction interference drag increment referenced to wing S_ref."""
    if fins is None or not fins.enabled:
        return 0.0
    tc_root = fin_thickness_ratio(fins.airfoil_name)
    s_fin = fins.single_fin_area_m2()
    return float(fins.num_fins * 1.2 * (tc_root**2) * (s_fin / float(plan["S"])))


def fin_profile_cd0(plan: dict, mission: Mission, V, fins: FinConfig | None) -> np.ndarray:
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
    cd0_visc = ff_fin * mission.excess_drag * wet_fins / float(plan["S"])
    return cd0_visc + fin_interference_cd0(plan, fins)


def profile_cd0(plan: dict, mission: Mission, V, fins: FinConfig | None = None) -> np.ndarray:
    """Calculate profile and parasite drag coefficients across Reynolds bands.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission configuration.
        V: One speed or an array of speeds in meters per second.
        fins: Optional vertical fin configuration.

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
    wet = 4.0 * (1.0 + 0.25 * t) * trapz(cf * cc[None, :], yy, axis=1)   # 2 faces x 2 demi-ailes
    base_cd0 = ff * mission.excess_drag * wet / plan["S"] + mission.extra_cda_m2 / plan["S"]
    if fins is None or not fins.enabled:
        return base_cd0
    return base_cd0 + fin_profile_cd0(plan, mission, V, fins)


def stall_estimate(design: dict, plan: dict, mission: Mission) -> dict:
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
    tw = np.interp(y, plan["y"], design["twists"])
    c_ell = 4.0 * S / (np.pi * plan["span"]) * np.sqrt(np.clip(1.0 - (y / h) ** 2, 0.0, None))
    s = 0.5 * (c + c_ell) / c

    tw_mean = trapz(tw * c, y) / trapz(c, y)
    sweep_loc = np.interp(y[:-1], plan["y"][:-1], design["sweeps"])
    cos_l = np.cos(np.radians(np.append(sweep_loc, sweep_loc[-1])))
    cl_base = TWIST_EFFECT_PER_DEG * cos_l * (tw - tw_mean)

    rho, mu = isa(mission.altitude_m)
    re_loc = rho * mission.v_cruise * c / mu
    clmax_loc = mission.cl_max_section * np.clip((re_loc / 2e5) ** 0.15, 0.6, 1.15)

    margin = (clmax_loc - cl_base) / s
    # on ignore l'extrême bout (s -> 0.5, bande peu fiable) mais on garde 98 % de la demi-envergure
    CLmax = float(np.min(margin[:-1]))
    return dict(CLmax=max(CLmax, 0.05), y=y, chord=c, twist=tw, s=s, cl_base=cl_base,
                clmax_loc=clmax_loc, Re_loc=re_loc)


def spanwise_cl(stall: dict, CL: float) -> np.ndarray:
    """Calculate the spanwise section lift coefficient at a specified wing CL.

    Args:
        stall: Stall-estimation dictionary.
        CL: Total wing lift coefficient.

    Returns:
        Local section lift coefficients along the span.
    """
    assert np.isfinite(CL)
    return CL * stall["s"] + stall["cl_base"]


def spanwise_lift_distribution(x_vec, job, cl_cruise: float) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Compute spanwise stations, local cruise cl, and Reynolds-adjusted clmax."""
    from .config import decode, planform

    d = decode(x_vec, job.param_mode)
    p = planform(d)
    st = stall_estimate(d, p, job.mission)
    cl = spanwise_cl(st, cl_cruise)
    return st["y"], cl, st["clmax_loc"]


# --------------------------------------------------------------------------- #
# VLM
# --------------------------------------------------------------------------- #
def _vlm(airplane, V, alpha, beta, atm, res: Resolution) -> dict:
    """Run one AeroSandbox vortex-lattice case and flatten scalar results.

    Args:
        airplane: AeroSandbox airplane model.
        V: Flight speed in meters per second.
        alpha: Angle of attack in degrees.
        beta: Sideslip angle in degrees.
        atm: AeroSandbox atmosphere object.
        res: VLM panel resolution.

    Returns:
        A dictionary of scalar aerodynamic coefficients.
    """
    import aerosandbox as asb

    op = asb.OperatingPoint(atmosphere=atm, velocity=V, alpha=alpha, beta=beta)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane, op_point=op,
        spanwise_resolution=res.spanwise, chordwise_resolution=res.chordwise,
    )
    r = vlm.run()
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in r.items()
            if np.size(v) == 1}


def directional_stability_vlm(
    airplane,
    mission: Mission,
    res: Resolution,
    alpha_deg: float = 0.0,
    beta_deg: float = 2.0,
) -> dict[str, float]:
    """Compute lateral-directional VLM derivatives (Cn_beta, Cl_beta, CY_beta) and zero-beta values."""
    import aerosandbox as asb

    if beta_deg == 0.0:
        raise ValueError("beta_deg doit être non nul pour calculer les dérivées directionnelles.")
    atm = asb.Atmosphere(altitude=mission.altitude_m)
    V = mission.v_cruise
    r0 = _vlm(airplane, V, alpha_deg, 0.0, atm, res)
    rb = _vlm(airplane, V, alpha_deg, beta_deg, atm, res)
    beta_rad = float(np.radians(beta_deg))
    return {
        "Cn_0": float(r0["Cn"]),
        "CY_0": float(r0["CY"]),
        "Cl_0": float(r0["Cl"]),
        "Cn_beta": float((rb["Cn"] - r0["Cn"]) / beta_rad),
        "Cl_beta": float((rb["Cl"] - r0["Cl"]) / beta_rad),
        "CY_beta": float((rb["CY"] - r0["CY"]) / beta_rad),
    }


def vlm_trim(airplane, mission: Mission, res: Resolution, CL_req: float,
             check_directional: bool = False, alpha_probe: float = 5.0,
             beta_probe: float = 3.0) -> dict:
    """Trois calculs VLM (alpha=0, alpha=probe, alpha de trim) -> CLa, Cma, point neutre, CG de trim, CDi.

    Le trim est obtenu en plaçant le CG : x_cg = x_ref - Cm_ref/CL * c_ref  (sans gouverne).
    """
    import aerosandbox as asb

    atm = asb.Atmosphere(altitude=mission.altitude_m)
    V = mission.v_cruise
    s_ref, c_ref, x_ref = float(airplane.s_ref), float(airplane.c_ref), float(airplane.xyz_ref[0])

    r0 = _vlm(airplane, V, 0.0, 0.0, atm, res)
    r1 = _vlm(airplane, V, alpha_probe, 0.0, atm, res)
    da = np.radians(alpha_probe)
    CLa = (r1["CL"] - r0["CL"]) / da
    Cma = (r1["Cm"] - r0["Cm"]) / da
    if not CLa > 0.5:
        raise ValueError(f"pente de portance non physique ({CLa:.2f}/rad)")

    alpha_trim = alpha_probe * (CL_req - r0["CL"]) / (r1["CL"] - r0["CL"])
    Cm_ref = r0["Cm"] + (r1["Cm"] - r0["Cm"]) * alpha_trim / alpha_probe

    x_np = x_ref - Cma / CLa * c_ref
    x_cg = x_ref - Cm_ref / CL_req * c_ref
    sm = (x_np - x_cg) / c_ref
    cm_trim = Cm_ref + CL_req * (x_cg - x_ref) / c_ref

    rt = _vlm(airplane, V, alpha_trim, 0.0, atm, res)
    CDi = rt.get("CD", rt.get("CDi", np.nan))

    cnb = np.nan
    clb = np.nan
    if check_directional:
        rb = _vlm(airplane, V, alpha_trim, beta_probe, atm, res)
        beta_rad = np.radians(beta_probe)
        cnb = (rb["Cn"] - rt["Cn"]) / beta_rad
        clb = (rb["Cl"] - rt["Cl"]) / beta_rad

    return dict(s_ref=s_ref, c_ref=c_ref, x_ref=x_ref, CLa=CLa, Cma=Cma, alpha_trim=alpha_trim,
                Cm_ref=Cm_ref, cm_trim=float(cm_trim), x_np=x_np, x_cg=x_cg, static_margin=sm, CDi=float(CDi),
                cnb=float(cnb), clb=float(clb), CL0=r0["CL"])
