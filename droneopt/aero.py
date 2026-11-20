"""Aérodynamique : atmosphère, traînée de profil par bandes, estimation du décrochage,
et polaire VLM (AeroSandbox) avec équilibrage par la position du CG."""
from __future__ import annotations

import numpy as np

from .config import Mission, Resolution, trapz

# Efficacité de la torsion sur la distribution de portance locale (théorie linéaire, amortie
# par l'induit). 2*pi/rad * 0.5 -> par degré :
TWIST_EFFECT_PER_DEG = 0.5 * 2.0 * np.pi * np.pi / 180.0


def isa(alt_m: float) -> tuple[float, float]:
    """Masse volumique et viscosité dynamique (troposphère ISA)."""
    T = 288.15 - 0.0065 * alt_m
    p = 101325.0 * (T / 288.15) ** 5.25588
    rho = p / (287.053 * T)
    mu = 1.458e-6 * T**1.5 / (T + 110.4)
    return rho, mu


def profile_cd0(plan: dict, mission: Mission, V) -> np.ndarray:
    """CD0 de l'aile (référence S) + parasite, par bandes de Reynolds locaux. V peut être un tableau."""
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
    return ff * mission.excess_drag * wet / plan["S"] + mission.extra_cda_m2 / plan["S"]


def stall_estimate(design: dict, plan: dict, mission: Mission) -> dict:
    """CLmax de l'aile par la distribution de Schrenk + correction de vrillage.

    cl(y) = CL * s(y) + cl_base(y)     (s : forme additionnelle ; cl_base : effet du vrillage, portance nulle)
    Décrochage quand max_y [cl(y) / clmax_loc(y)] = 1.
    C'est une estimation : elle ne remplace ni un VLM par bande ni une CFD.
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
    return CL * stall["s"] + stall["cl_base"]


# --------------------------------------------------------------------------- #
# VLM
# --------------------------------------------------------------------------- #
def _vlm(airplane, V, alpha, beta, atm, res: Resolution) -> dict:
    import aerosandbox as asb

    op = asb.OperatingPoint(atmosphere=atm, velocity=V, alpha=alpha, beta=beta)
    vlm = asb.VortexLatticeMethod(
        airplane=airplane, op_point=op,
        spanwise_resolution=res.spanwise, chordwise_resolution=res.chordwise,
    )
    r = vlm.run()
    return {k: float(np.asarray(v).reshape(-1)[0]) for k, v in r.items()
            if np.size(v) == 1}


def vlm_trim(airplane, mission: Mission, res: Resolution, CL_req: float,
             check_directional: bool = False, alpha_probe: float = 5.0) -> dict:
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

    rt = _vlm(airplane, V, alpha_trim, 0.0, atm, res)
    CDi = rt.get("CD", rt.get("CDi", np.nan))

    cnb = np.nan
    if check_directional:
        rb = _vlm(airplane, V, alpha_trim, 3.0, atm, res)
        cnb = (rb["Cn"] - rt["Cn"]) / np.radians(3.0)

    return dict(s_ref=s_ref, c_ref=c_ref, x_ref=x_ref, CLa=CLa, Cma=Cma, alpha_trim=alpha_trim,
                Cm_ref=Cm_ref, x_np=x_np, x_cg=x_cg, static_margin=sm, CDi=float(CDi), cnb=float(cnb),
                CL0=r0["CL"])
