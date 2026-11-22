"""Évaluation complète d'un design : masse, VLM, traînée, performances, contraintes, objectifs."""
from __future__ import annotations

import numpy as np

from .config import JobConfig, OBJECTIVES, decode, planform
from .structure import converge_mass
from .aero import isa, profile_cd0, stall_estimate, vlm_trim
from .geometry import build_airplane

CONSTRAINT_NAMES = [
    "Marge statique trop faible",
    "Marge statique trop forte",
    "CG trop avancé",
    "CG trop reculé",
    "Incidence de trim trop basse",
    "Incidence de trim trop haute",
    "Marge au décrochage insuffisante",
    "Vitesse max insuffisante",
    "Charge alaire excessive",
    "Masse excessive",
    "Stabilité en lacet insuffisante",
]
N_CONS = len(CONSTRAINT_NAMES)
PENALTY = 1e3

METRIC_KEYS = [
    "span_m", "area_m2", "aspect_ratio", "mac_m", "tip_chord_m", "mass_kg", "struct_mass_kg",
    "wing_loading_Npm2", "CL_cruise", "alpha_trim_deg", "CLa_per_rad", "x_np_m", "x_cg_m",
    "x_cg_frac_root", "static_margin_pct", "CD0", "CDi", "CD", "oswald", "finesse", "drag_N",
    "power_W", "endurance_min", "vmax_ms", "vstall_ms", "stall_ratio", "CLmax_wing", "cnb",
]


def _nan_metrics() -> dict:
    """Create a metric dictionary initialized to NaN values."""
    return {k: float("nan") for k in METRIC_KEYS}


def vmax_estimate(plan, mission, W, CD_i_factor, eta_mech_power) -> float:
    """Estimate maximum speed where required power does not exceed available power.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission configuration.
        W: Aircraft weight in newtons.
        CD_i_factor: Induced-drag coefficient relative to CL squared.
        eta_mech_power: Available mechanical power in watts.

    Returns:
        Estimated maximum flight speed in meters per second.
    """
    assert W > 0 and eta_mech_power > 0
    rho, _ = isa(mission.altitude_m)
    V = np.linspace(mission.v_cruise, 90.0, 400)
    q = 0.5 * rho * V**2
    CL = W / (q * plan["S"])
    cd = profile_cd0(plan, mission, V) + CD_i_factor * CL**2
    power = q * plan["S"] * cd * V
    ok = power <= eta_mech_power
    if not ok[0]:
        return float(mission.v_cruise * 0.999)
    last = np.where(ok)[0].max()
    if last == len(V) - 1:
        return float(V[-1])
    f0, f1 = eta_mech_power - power[last], power[last + 1] - eta_mech_power
    return float(V[last] + (V[last + 1] - V[last]) * f0 / (f0 + f1))


def constraint_vector(m: dict, job: JobConfig) -> np.ndarray:
    """Normalize every active design constraint into a feasibility vector.

    Args:
        m: Evaluated metric dictionary.
        job: Job configuration containing constraint limits.

    Returns:
        An array of normalized constraint values; non-positive values are feasible.
    """
    assert len(m) > 0
    c = job.constraints
    g = np.full(N_CONS, -1.0)
    sm = m["static_margin_pct"] / 100.0
    g[0] = (c.sm_min - sm) / 0.05
    g[1] = (sm - c.sm_max) / 0.05
    g[2] = (c.cg_min_frac - m["x_cg_frac_root"]) / 0.10
    g[3] = (m["x_cg_frac_root"] - c.cg_max_frac) / 0.10
    g[4] = (c.alpha_min_deg - m["alpha_trim_deg"]) / 5.0
    g[5] = (m["alpha_trim_deg"] - c.alpha_max_deg) / 5.0
    g[6] = (c.stall_ratio_min - m["stall_ratio"]) / c.stall_ratio_min
    g[7] = (c.vmax_ratio_min - m["vmax_ms"] / job.mission.v_cruise) / c.vmax_ratio_min
    g[8] = (m["wing_loading_Npm2"] - c.wing_loading_max) / c.wing_loading_max
    if c.mass_max_kg > 0:
        g[9] = (m["mass_kg"] - c.mass_max_kg) / c.mass_max_kg
    if c.check_directional and np.isfinite(m["cnb"]):
        g[10] = (c.cnb_min - m["cnb"]) / max(abs(c.cnb_min), 0.02)
    return np.nan_to_num(g, nan=PENALTY)


def objective_vector(m: dict, objectives: list[str]) -> np.ndarray:
    """Convert selected metrics into a minimization objective vector.

    Args:
        m: Evaluated metric dictionary.
        objectives: Objective identifiers from OBJECTIVES.

    Returns:
        A NumPy objective vector suitable for the optimizer.
    """
    assert objectives
    out = []
    for k in objectives:
        o = OBJECTIVES[k]
        v = m[o["metric"]]
        out.append(-v if o["maximize"] else v)
    return np.nan_to_num(np.array(out, dtype=float), nan=PENALTY, posinf=PENALTY, neginf=PENALTY)


def evaluate_design(x, job: JobConfig) -> dict:
    """Evaluate a 16-variable design and never propagate invalid-design exceptions.

    Args:
        x: Optimization-vector values.
        job: Job configuration used for mission and constraints.

    Returns:
        Metrics, normalized constraints, objectives, and validity/feasibility flags.
    """
    mission = job.mission
    m = _nan_metrics()
    m["valid"] = False
    m["error"] = ""
    try:
        d = decode(x)
        plan = planform(d)
        mass, st = converge_mass(plan, mission)
        W = mass * mission.g
        rho, _ = isa(mission.altitude_m)
        V = mission.v_cruise
        q = 0.5 * rho * V**2
        S = plan["S"]
        CL_req = W / (q * S)

        airplane, _, _ = build_airplane(x, mission)
        a = vlm_trim(airplane, mission, job.resolution, CL_req, job.constraints.check_directional)

        CD0 = float(profile_cd0(plan, mission, V)[0])
        CDi = a["CDi"]
        CD = CD0 + CDi
        drag = q * S * CD
        power = drag * V / mission.eta_total + mission.p_avionics_w
        endurance = 60.0 * mission.battery_wh * mission.battery_usable / power

        k_i = CDi / CL_req**2
        vmax = vmax_estimate(plan, mission, W, k_i, mission.p_max_elec_w * mission.eta_total)

        stall = stall_estimate(d, plan, mission)
        vstall = float(np.sqrt(2.0 * W / (rho * S * stall["CLmax"])))

        m.update(
            span_m=d["span"], area_m2=S, aspect_ratio=plan["AR"], mac_m=plan["mac"],
            tip_chord_m=float(d["chords"][-1]), mass_kg=mass, struct_mass_kg=st["total"],
            wing_loading_Npm2=W / S, CL_cruise=CL_req, alpha_trim_deg=a["alpha_trim"],
            CLa_per_rad=a["CLa"], x_np_m=a["x_np"], x_cg_m=a["x_cg"],
            x_cg_frac_root=a["x_cg"] / float(d["chords"][0]),
            static_margin_pct=100.0 * a["static_margin"], CD0=CD0, CDi=CDi, CD=CD,
            oswald=CL_req**2 / (np.pi * plan["AR"] * CDi) if CDi > 0 else float("nan"),
            finesse=CL_req / CD, drag_N=drag, power_W=power, endurance_min=endurance,
            vmax_ms=vmax, vstall_ms=vstall, stall_ratio=V / vstall, CLmax_wing=stall["CLmax"],
            cnb=a["cnb"],
        )
        m["valid"] = bool(all(np.isfinite(m[k]) for k in METRIC_KEYS if k != "cnb"))
    except Exception as e:  # noqa: BLE001 - un design invalide ne doit jamais interrompre l'optimisation
        m["error"] = f"{type(e).__name__}: {e}"
    if m["valid"]:
        g = constraint_vector(m, job)
        F = objective_vector(m, job.objectives)
    else:
        g = np.full(N_CONS, PENALTY)
        F = np.full(len(job.objectives), PENALTY)
    m["g"] = g
    m["F"] = F
    m["feasible"] = bool(m["valid"] and np.all(g <= 1e-9))
    return m
