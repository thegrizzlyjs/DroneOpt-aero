"""Évaluation complète d'un design : masse, VLM, traînée, performances, contraintes, objectifs."""
from __future__ import annotations

import numpy as np

from .config import JobConfig, OBJECTIVES, decode, planform
from .structure import converge_mass
from .aero import isa, profile_cd0, stall_estimate, spanwise_cl, vlm_trim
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
    "Rapport cl/crlmax de croisière excessif",
    "Allongement insuffisant",
    "Centrage physique incompatible avec le trim",
]
N_CONS = len(CONSTRAINT_NAMES)
PENALTY = 1e3

METRIC_KEYS = [
    "span_m", "area_m2", "aspect_ratio", "mac_m", "tip_chord_m", "mass_kg", "struct_mass_kg",
    "wing_loading_Npm2", "CL_cruise", "alpha_trim_deg", "cm_trim", "CLa_per_rad", "x_np_m", "x_cg_m",
    "x_cg_frac_root", "static_margin_pct", "CD0", "CDi", "CD", "oswald", "finesse", "drag_N",
    "power_W", "endurance_min", "v_endurance_ms", "vmax_ms", "vstall_ms", "stall_ratio", "CLmax_wing",
    "cl_ratio_max_cruise", "eta_cl_ratio_max", "cnb",
    "physical_cg_x_m", "physical_cg_y_m", "physical_cg_z_m", "cg_error_mac",
    "winglet_mass_kg", "battery_position_feasible",
]


def _nan_metrics() -> dict:
    """Create a metric dictionary initialized to NaN values."""
    return {k: float("nan") for k in METRIC_KEYS}


def violated_constraints(g: np.ndarray, tol: float = 1e-9) -> list[tuple[str, float]]:
    """Return constraint names and normalized violations exceeding tol."""
    return [
        (name, float(val))
        for name, val in zip(CONSTRAINT_NAMES, g)
        if np.isfinite(val) and float(val) > tol
    ]


def active_constraints(g: np.ndarray, tol: float = 0.02) -> list[str]:
    """Return names of constraints whose normalized value is within tol of zero."""
    return [
        name
        for name, val in zip(CONSTRAINT_NAMES, g)
        if np.isfinite(val) and abs(float(val)) < tol
    ]


def min_power_speed(design: dict, job: JobConfig) -> float:
    """Find the minimum-power endurance speed within stall-margin bounds.

    Args:
        design: Evaluation context containing plan, weight, induced-drag factor,
            stall speed, and stall margin information.
        job: Job configuration containing mission and constraint parameters.

    Returns:
        Speed in meters per second that minimizes total propulsion plus
        avionics power.

    Raises:
        ValueError: If the required aerodynamic context is missing.
    """
    assert isinstance(design, dict)
    assert isinstance(job, JobConfig)

    plan = design.get("plan")
    W = design.get("W")
    CD_i_factor = design.get("CD_i_factor")
    vstall = design.get("vstall_ms")

    if plan is None or W is None or CD_i_factor is None or vstall is None:
        raise ValueError("Minimum-power search requires plan, W, CD_i_factor, and vstall_ms")

    mission = job.mission
    lower = float(vstall) * job.constraints.stall_margin
    upper = 90.0
    if lower >= upper:
        raise ValueError("No feasible endurance-speed interval")

    rho, _ = isa(mission.altitude_m)

    def total_power(V: float) -> float:
        q = 0.5 * rho * V**2
        CL = W / (q * plan["S"])
        CD0 = float(profile_cd0(plan, mission, V)[0])
        CDi = CD_i_factor * CL**2
        drag = q * plan["S"] * (CD0 + CDi)
        return drag * V / mission.eta_total + mission.p_avionics_w

    from scipy.optimize import minimize_scalar

    result = minimize_scalar(total_power, bounds=(lower, upper), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Minimum-power speed search failed: {result.message}")
    speed = float(result.x)
    assert lower - 1e-9 <= speed <= upper + 1e-9
    return speed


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
    check_directional = c.check_directional or (
        job.param_mode == "smooth" and job.winglets.enabled
    )
    cnb_min = max(c.cnb_min, job.winglets.cnb_min) if (
        job.param_mode == "smooth" and job.winglets.enabled
    ) else c.cnb_min
    if check_directional:
        if np.isfinite(m["cnb"]):
            g[10] = (cnb_min - m["cnb"]) / max(abs(cnb_min), 0.02)
        else:
            g[10] = PENALTY
    g[11] = (
        m["cl_ratio_max_cruise"] - c.cl_ratio_cruise_max
    ) / c.cl_ratio_cruise_max
    if c.check_ar:
        g[12] = (c.ar_min - m["aspect_ratio"]) / c.ar_min
    if c.check_physical_cg and job.mass_breakdown.enabled:
        if np.isfinite(m["cg_error_mac"]):
            g[13] = (
                m["cg_error_mac"] - c.cg_tolerance_mac
            ) / max(c.cg_tolerance_mac, 1e-3)
        else:
            g[13] = PENALTY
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
    assert mission.endurance_speed_mode in {"fixed", "optimal"}
    assert job.constraints.stall_margin > 1.0
    m = _nan_metrics()
    m["valid"] = False
    m["error"] = ""
    m["warnings"] = []
    try:
        d = decode(x, job.param_mode)
        plan = planform(d)
        mass_breakdown = job.mass_breakdown
        mass_inventory_enabled = mass_breakdown.enabled
        winglet_mass = winglet_x = winglet_y = winglet_z = 0.0
        if job.winglets.enabled:
            winglet_mass, winglet_x, winglet_y, winglet_z = job.winglets.mass_properties(
                float(plan["c"][-1]), float(plan["x_le"][-1])
            )
        if mass_inventory_enabled:
            inventory_mass = mass_breakdown.fixed_mass_kg()
            fixed_mass = inventory_mass + winglet_mass
            structure_override = (
                mass_breakdown.manual_wing_structure_mass_kg
                if mass_breakdown.structure_mode == "manual" else None
            )
            structure_cg = (
                (
                    mass_breakdown.manual_wing_structure_cg_x_m,
                    mass_breakdown.manual_wing_structure_cg_y_m,
                    mass_breakdown.manual_wing_structure_cg_z_m,
                )
                if mass_breakdown.structure_mode == "manual" else None
            )
        else:
            inventory_mass = mission.fixed_mass_kg
            fixed_mass = inventory_mass + winglet_mass
            structure_override = None
            structure_cg = None
        mass, st = converge_mass(
            plan,
            mission,
            fixed_mass_kg=fixed_mass,
            structure_mass_override_kg=structure_override,
            structure_cg_m=structure_cg,
        )
        W = mass * mission.g
        rho, _ = isa(mission.altitude_m)
        V = mission.v_cruise
        q = 0.5 * rho * V**2
        S = plan["S"]
        CL_req = W / (q * S)

        airplane, _, _ = build_airplane(
            x, mission, job.param_mode, winglets=job.winglets
        )
        check_directional = job.constraints.check_directional or (
            job.param_mode == "smooth" and job.winglets.enabled
        )
        a = vlm_trim(airplane, mission, job.resolution, CL_req, check_directional)

        stall = stall_estimate(d, plan, mission)
        vstall = float(np.sqrt(2.0 * W / (rho * S * stall["CLmax"])))
        cl_local_cruise = spanwise_cl(stall, CL_req)
        cl_ratio_local_cruise = cl_local_cruise / stall["clmax_loc"]
        cl_ratio_index = int(np.nanargmax(cl_ratio_local_cruise))
        cl_ratio_max_cruise = float(cl_ratio_local_cruise[cl_ratio_index])
        eta_cl_ratio_max = float(stall["y"][cl_ratio_index] / (plan["span"] / 2.0))

        physical_cg_x = physical_cg_y = physical_cg_z = cg_error_mac = float("nan")
        battery_position_feasible = float("nan")
        if mass_inventory_enabled:
            fixed_cg_x, fixed_cg_y, fixed_cg_z = mass_breakdown.fixed_cg()
            fixed_cg_x = (
                inventory_mass * fixed_cg_x + winglet_mass * winglet_x
            ) / fixed_mass
            fixed_cg_y = (
                inventory_mass * fixed_cg_y + winglet_mass * winglet_y
            ) / fixed_mass
            fixed_cg_z = (
                inventory_mass * fixed_cg_z + winglet_mass * winglet_z
            ) / fixed_mass
            fixed_moment = fixed_mass
            structure_mass = float(st["total"])
            physical_cg_x = (
                fixed_moment * fixed_cg_x + structure_mass * float(st["cg_x_m"])
            ) / mass
            physical_cg_y = (
                fixed_moment * fixed_cg_y + structure_mass * float(st["cg_y_m"])
            ) / mass
            physical_cg_z = (
                fixed_moment * fixed_cg_z + structure_mass * float(st["cg_z_m"])
            ) / mass
            cg_error_mac = abs(physical_cg_x - float(a["x_cg"])) / float(plan["mac"])
            battery = mass_breakdown.battery
            battery_position_feasible = bool(
                battery.x_min_m <= battery.x_m <= battery.x_max_m
            )

        CD0_cruise = float(profile_cd0(plan, mission, V)[0])
        CDi_cruise = a["CDi"]
        k_i = CDi_cruise / CL_req**2
        vmax = vmax_estimate(plan, mission, W, k_i, mission.p_max_elec_w * mission.eta_total)

        if mission.endurance_speed_mode == "fixed":
            v_endurance = V
            CL_endurance = CL_req
            CD0 = CD0_cruise
            CDi = CDi_cruise
        else:
            v_endurance = min_power_speed(
                dict(plan=plan, W=W, CD_i_factor=k_i, vstall_ms=vstall),
                job,
            )
            q_endurance = 0.5 * rho * v_endurance**2
            CL_endurance = W / (q_endurance * S)
            CD0 = float(profile_cd0(plan, mission, v_endurance)[0])
            CDi = k_i * CL_endurance**2

            lower = vstall * job.constraints.stall_margin
            if V >= lower:
                fixed_power = (
                    (0.5 * rho * V**2) * S * (CD0_cruise + CDi_cruise)
                    * V / mission.eta_total
                    + mission.p_avionics_w
                )
                optimal_power = (
                    (0.5 * rho * v_endurance**2) * S * (CD0 + CDi)
                    * v_endurance / mission.eta_total
                    + mission.p_avionics_w
                )
                if optimal_power > fixed_power:
                    v_endurance = V
                    CL_endurance = CL_req
                    CD0 = CD0_cruise
                    CDi = CDi_cruise

        CD = CD0 + CDi
        drag = (0.5 * rho * v_endurance**2) * S * CD
        power = drag * v_endurance / mission.eta_total + mission.p_avionics_w
        endurance = 60.0 * mission.battery_wh * mission.battery_usable / power

        m.update(
            span_m=d["span"], area_m2=S, aspect_ratio=plan["AR"], mac_m=plan["mac"],
            tip_chord_m=float(d["chords"][-1]), mass_kg=mass, struct_mass_kg=st["total"],
            wing_loading_Npm2=W / S, CL_cruise=CL_req, alpha_trim_deg=a["alpha_trim"],
            cm_trim=a["cm_trim"],
            CLa_per_rad=a["CLa"], x_np_m=a["x_np"], x_cg_m=a["x_cg"],
            x_cg_frac_root=a["x_cg"] / float(d["chords"][0]),
            static_margin_pct=100.0 * a["static_margin"], CD0=CD0, CDi=CDi, CD=CD,
            oswald=CL_endurance**2 / (np.pi * plan["AR"] * CDi) if CDi > 0 else float("nan"),
            finesse=CL_endurance / CD, drag_N=drag, power_W=power, endurance_min=endurance,
            v_endurance_ms=v_endurance, vmax_ms=vmax, vstall_ms=vstall, stall_ratio=V / vstall, CLmax_wing=stall["CLmax"],
            cl_ratio_max_cruise=cl_ratio_max_cruise, eta_cl_ratio_max=eta_cl_ratio_max,
            cnb=a["cnb"],
            physical_cg_x_m=physical_cg_x,
            physical_cg_y_m=physical_cg_y,
            physical_cg_z_m=physical_cg_z,
            cg_error_mac=cg_error_mac,
            winglet_mass_kg=winglet_mass,
            battery_position_feasible=battery_position_feasible,
        )
        if check_directional and not np.isfinite(m["cnb"]):
            m["warnings"].append("Cn_beta (cnb) non calculable: stabilité directionnelle non évaluable")
        optional_metrics = {"cnb"}
        if not mass_inventory_enabled:
            optional_metrics.update({
                "physical_cg_x_m", "physical_cg_y_m", "physical_cg_z_m", "cg_error_mac",
                "battery_position_feasible",
            })
        m["valid"] = bool(all(np.isfinite(m[k]) for k in METRIC_KEYS if k not in optional_metrics))
        m["mass_inventory_enabled"] = mass_inventory_enabled
        m["mass_data_provisional"] = mass_breakdown.source_is_provisional
        if mass_inventory_enabled and cg_error_mac > job.constraints.cg_tolerance_mac:
            m["warnings"].append(
                f"CG physique écarté du CG de trim de {cg_error_mac:.1%} CMA "
                f"(tolérance {job.constraints.cg_tolerance_mac:.1%})."
            )
        if mass_inventory_enabled and not battery_position_feasible:
            m["warnings"].append(
                "La position longitudinale de la batterie est hors de sa plage d'installation déclarée."
            )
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


def violated_constraints(g: np.ndarray, tol: float = 1e-9) -> list[str]:
    """Return human-readable names of constraints violated beyond tolerance."""
    return [name for name, val in zip(CONSTRAINT_NAMES, g) if np.isfinite(val) and float(val) > tol]


def active_constraints(g: np.ndarray, tol: float = 0.02) -> list[str]:
    """Return human-readable names of constraints within normalized tolerance of zero."""
    return [
        name for name, val in zip(CONSTRAINT_NAMES, g)
        if np.isfinite(val) and abs(float(val)) < tol
    ]
