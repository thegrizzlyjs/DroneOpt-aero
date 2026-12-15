"""Évaluation complète d'un design : masse, VLM, traînée, performances, contraintes, objectifs."""

from __future__ import annotations

from typing import Any, cast

import numpy as np

from .aero import (
    dynamic_pressure,
    isa,
    isa_speed_of_sound,
    profile_cd0,
    propeller_momentum_performance,
    spanwise_cl,
    stall_estimate,
    vlm_trim,
)
from .bemt import bemt_power
from .config import (
    OBJECTIVES,
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    Planform,
    PropellerConfig,
    TailConfig,
    decode,
    planform,
)
from .errors import DroneOptPhysicsError
from .geometry import build_airplane
from .structure import compute_base_wing_mass, converge_mass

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
DEFAULT_Z_GROUND_M = -0.18

METRIC_KEYS = [
    "CD_cruise",
    "v_cruise",
    "eta_prop",
    "span_m",
    "area_m2",
    "aspect_ratio",
    "mac_m",
    "tip_chord_m",
    "mass_kg",
    "struct_mass_kg",
    "wing_loading_Npm2",
    "CL_cruise",
    "alpha_trim_deg",
    "cm_trim",
    "CLa_per_rad",
    "x_np_m",
    "x_cg_m",
    "x_cg_frac_root",
    "static_margin_pct",
    "CD0",
    "CDi",
    "CD",
    "oswald",
    "finesse",
    "drag_N",
    "power_W",
    "endurance_min",
    "v_endurance_ms",
    "vmax_ms",
    "vstall_ms",
    "stall_ratio",
    "CLmax_wing",
    "cl_ratio_max_cruise",
    "eta_cl_ratio_max",
    "cnb",
    "clb",
    "tail_volume_v",
    "physical_cg_x_m",
    "physical_cg_y_m",
    "physical_cg_z_m",
    "cg_error_mac",
    "winglet_mass_kg",
    "fin_mass_kg",
    "tail_mass_kg",
    "jet_mass_kg",
    "fuel_mass_kg",
    "battery_position_feasible",
    "battery_x_required_m",
    "battery_x_opt_m",
    "Ixx_kg_m2",
    "Iyy_kg_m2",
    "Izz_kg_m2",
    "Ixz_kg_m2",
]


def _nan_metrics() -> dict[str, Any]:
    """Create a metric dictionary initialized to NaN values."""
    return {k: float("nan") for k in METRIC_KEYS}


def validate_propeller_clearance(
    propeller: PropellerConfig,
    *,
    tail: TailConfig | None = None,
    z_ground_m: float = DEFAULT_Z_GROUND_M,
) -> float:
    """Validate rear-propeller trailing-edge and ground clearances in meters.

    Returns the effective ground clearance between the lowest blade tip and z_ground_m.
    Raises ValueError if x_clearance_m < 0.015 m or ground clearance is insufficient.
    """
    x_clear = float(propeller.x_clearance_m)
    tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0
    z_offset = float(propeller.z_offset_m) + tail_z
    diameter = float(propeller.diameter_m)
    min_ground_clear = float(propeller.ground_clearance_min_m)
    z_gnd = float(z_ground_m)

    if not all(np.isfinite(v) for v in (x_clear, z_offset, diameter, min_ground_clear, z_gnd)):
        raise ValueError("Les paramètres géométriques de l'hélice et du plan d'atterrissage doivent être finis.")
    if x_clear < 0.015:
        raise ValueError(f"Garde longitudinale hélice insuffisante : x_clearance_m={x_clear:.4f} m < 0.015 m.")
    if tail and tail.enabled and tail.afterbody and tail.afterbody.architecture == "twin_boom":
        pair = tail.afterbody
        if diameter + 1.12 * pair.boom_diameter_m >= pair.boom_spacing_m:
            raise ValueError("Le disque de l’hélice chevauche les poutres.")
        if pair.panels() and tail.length_m + x_clear >= pair.panels()[0][0][0]:
            raise ValueError("L’hélice doit rester en avant de l’empennage.")
    z_blade_min = z_offset - 0.5 * diameter
    ground_clearance = z_blade_min - z_gnd
    if ground_clearance < min_ground_clear - 1e-12:
        raise ValueError(
            f"Garde au sol hélice insuffisante : {ground_clearance:.4f} m < {min_ground_clear:.4f} m "
            f"(z_offset_m={z_offset:.4f} m, diameter_m={diameter:.4f} m, z_ground_m={z_gnd:.4f} m)."
        )
    return float(ground_clearance)


validate_propeller_geometry = validate_propeller_clearance


def min_power_speed(design: dict[str, Any], job: JobConfig) -> float:
    """Find the minimum-power (or minimum-fuel-flow in micro-turbine mode) endurance speed.

    Args:
        design: Evaluation context containing plan, weight, induced-drag factor,
            stall speed, and stall margin information.
        job: Job configuration containing mission and constraint parameters.

    Returns:
        Speed in meters per second that minimizes total propulsion energy consumption rate.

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
    rho, _ = isa(mission.altitude_m)
    tail_cfg = job.tail
    prop_mode = job.active_propulsion_mode
    prop_cfg = job.propeller if (prop_mode == "propeller" and job.propeller.enabled) else None
    jet_cfg = job.jet if (prop_mode == "jet" and job.jet.enabled) else None

    lower = float(vstall) * job.constraints.stall_margin
    if jet_cfg is not None:
        v_sound = isa_speed_of_sound(mission.altitude_m)
        upper = min(max(jet_cfg.effective_exhaust_velocity_ms(rho), 90.0), 0.85 * v_sound)
        upper = max(upper, lower + 10.0)
    else:
        upper = 90.0
    if lower >= upper:
        raise ValueError("No feasible endurance-speed interval")

    def total_cost(V: float) -> float:
        """Return propulsion cost at true airspeed V in m/s."""
        q = 0.5 * rho * V**2
        CL = W / (q * plan["S"])
        CD0 = float(profile_cd0(plan, mission, V, fins=job.fins, tail=tail_cfg, jet=jet_cfg)[0])
        CDi = CD_i_factor * CL**2
        drag = q * plan["S"] * (CD0 + CDi)
        if jet_cfg is not None:
            tilt_cos = max(0.1, float(np.cos(np.radians(jet_cfg.thrust_tilt_deg))))
            if jet_cfg.subtype == "micro_turbine":
                return float(drag / tilt_cos)
            return jet_cfg.edf_electric_power_w(drag / tilt_cos, V, rho) + mission.p_avionics_w
        if prop_cfg is not None:
            if prop_cfg.model == "bemt":
                return float(
                    bemt_power(prop_cfg, drag, np.asarray([V]), rho)[0] / mission.eta_total + mission.p_avionics_w
                )
            perf = propeller_momentum_performance(prop_cfg, drag, V, rho)
            tilt_cos = max(0.1, float(np.cos(np.radians(prop_cfg.thrust_tilt_deg))))
            eta_eff = float(mission.eta_total) * float(perf["ideal_efficiency"]) * tilt_cos
            return float(drag * V / max(eta_eff, 1e-9) + mission.p_avionics_w)
        return float(drag * V / mission.eta_total + mission.p_avionics_w)

    from scipy.optimize import minimize_scalar

    if prop_cfg is not None and prop_cfg.model == "bemt":
        # Bracket a feasible minimum before interpolation. Infinite power outside
        # the tabulated branch would otherwise contaminate parabolic steps.
        grid = np.unique(np.append(np.linspace(lower, upper, 33), np.clip(mission.v_cruise, lower, upper)))
        costs = np.array([total_cost(float(v)) for v in grid])
        if not np.any(np.isfinite(costs)):
            raise DroneOptPhysicsError("Aucune vitesse d’endurance dans le domaine BEMT")
        best = int(np.argmin(costs))
        lower = float(grid[max(0, best - 1)])
        upper = float(grid[min(len(grid) - 1, best + 1)])

        def bounded_cost(speed: float) -> float:
            """Return electrical power in W or a finite out-of-envelope penalty."""
            cost = total_cost(speed)
            return cost if np.isfinite(cost) else 1e6 * float(costs[best])

        result = minimize_scalar(bounded_cost, bounds=(lower, upper), method="bounded")
        if result.fun >= costs[best]:
            return float(grid[best])
    else:
        result = minimize_scalar(total_cost, bounds=(lower, upper), method="bounded")
    if not result.success or not np.isfinite(result.fun):
        raise RuntimeError(f"Minimum-power speed search failed: {result.message}")
    speed = float(result.x)
    assert lower - 1e-9 <= speed <= upper + 1e-9
    return speed


def vmax_estimate(
    plan: Planform,
    mission: Mission,
    W: float,
    CD_i_factor: float,
    eta_mech_power: float,
    fins: FinConfig | None = None,
    *,
    tail: TailConfig | None = None,
    jet: JetConfig | None = None,
    propeller: PropellerConfig | None = None,
) -> float:
    """Estimate maximum speed where required power/thrust does not exceed available power/thrust.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission configuration.
        W: Aircraft weight in newtons.
        CD_i_factor: Induced-drag coefficient relative to CL squared.
        eta_mech_power: Available mechanical power in watts (for electric/propeller modes).
        fins: Optional vertical fin configuration.
        tail: Optional rear tail configuration.
        jet: Optional jet/EDF propulsion configuration.
        propeller: Optional propeller configuration for Froude momentum efficiency.

    Returns:
        Estimated maximum flight speed in meters per second.
    """
    assert W > 0 and (eta_mech_power > 0 or (jet is not None and jet.enabled))
    rho, _ = isa(mission.altitude_m)

    if jet is not None and jet.enabled:
        v_sound = isa_speed_of_sound(mission.altitude_m)
        v_upper = max(
            float(mission.v_cruise) + 10.0,
            min(max(jet.effective_exhaust_velocity_ms(rho), 120.0), 0.85 * v_sound),
        )
        V = np.linspace(mission.v_cruise, v_upper, 600)
        q = 0.5 * rho * V**2
        CL = W / (q * plan["S"])
        cd = profile_cd0(plan, mission, V, fins=fins, tail=tail, jet=jet) + CD_i_factor * CL**2
        drag = q * plan["S"] * cd
        tilt_cos = max(0.1, float(np.cos(np.radians(jet.thrust_tilt_deg))))
        if jet.uses_edf_momentum:
            electric_budget = max(0.0, mission.p_max_elec_w - mission.p_avionics_w)
            t_avail = np.array([jet.available_thrust_n(float(v), rho, edf_power_limit_w=electric_budget) for v in V])
            t_avail *= tilt_cos
        else:
            t_avail = np.array([jet.available_thrust_n(float(v), rho) * tilt_cos for v in V], dtype=float)
        ok = drag <= t_avail
        if not ok[0]:
            return float(mission.v_cruise * 0.999)
        last = int(np.flatnonzero(ok)[-1])
        if last == len(V) - 1:
            return float(V[-1])
        margin0 = t_avail[last] - drag[last]
        margin1 = drag[last + 1] - t_avail[last + 1]
        return float(V[last] + (V[last + 1] - V[last]) * margin0 / max(margin0 + margin1, 1e-12))

    V = np.linspace(mission.v_cruise, 90.0, 400)
    q = 0.5 * rho * V**2
    CL = W / (q * plan["S"])
    cd = profile_cd0(plan, mission, V, fins=fins, tail=tail) + CD_i_factor * CL**2
    drag = q * plan["S"] * cd
    if propeller is not None and propeller.enabled and propeller.model == "bemt":
        power = bemt_power(propeller, drag, V, rho)
        eta_mech_power = (mission.p_max_elec_w - mission.p_avionics_w) * mission.eta_total
    elif propeller is not None and propeller.enabled:
        a_disk = float(propeller.disk_area_m2())
        tilt_cos = max(0.1, float(np.cos(np.radians(propeller.thrust_tilt_deg))))
        t_disk = drag / tilt_cos
        v_i = 0.5 * (-V + np.sqrt(V**2 + (2.0 * t_disk) / max(rho * a_disk, 1e-12)))
        eta_i = V / np.maximum(V + v_i, 1e-9)
        power = drag * V / np.maximum(eta_i * tilt_cos, 1e-9)
    else:
        power = drag * V
    ok = power <= eta_mech_power
    if not ok[0]:
        return float(mission.v_cruise * 0.999)
    last = int(np.flatnonzero(ok)[-1])
    if last == len(V) - 1:
        return float(V[-1])
    f0, f1 = eta_mech_power - power[last], power[last + 1] - eta_mech_power
    return float(V[last] + (V[last + 1] - V[last]) * f0 / (f0 + f1))


def constraint_vector(m: dict[str, Any], job: JobConfig) -> np.ndarray:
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
    winglets_active = job.param_mode == "smooth" and job.winglets.enabled
    fins_active = bool(job.fins.enabled)
    check_directional = c.check_directional or winglets_active or fins_active
    cnb_candidates = [c.cnb_min]
    if winglets_active:
        cnb_candidates.append(job.winglets.cnb_min)
    if fins_active:
        cnb_candidates.append(job.fins.cnb_min)
    cnb_min = max(cnb_candidates)
    if check_directional:
        if np.isfinite(m["cnb"]):
            g[10] = (cnb_min - m["cnb"]) / max(abs(cnb_min), 0.02)
        else:
            g[10] = PENALTY
    g[11] = (m["cl_ratio_max_cruise"] - c.cl_ratio_cruise_max) / c.cl_ratio_cruise_max
    if c.check_ar:
        g[12] = (c.ar_min - m["aspect_ratio"]) / c.ar_min
    if job.mass_breakdown.enabled:
        if np.isfinite(m["cg_error_mac"]):
            val = (m["cg_error_mac"] - c.cg_tolerance_mac) / max(c.cg_tolerance_mac, 1e-3)
            if m.get("battery_position_feasible") is False:
                val = max(val, 1.0)
            g[13] = val
        else:
            g[13] = PENALTY
    return cast(np.ndarray, np.nan_to_num(g, nan=PENALTY))


def objective_vector(m: dict[str, Any], objectives: list[str]) -> np.ndarray:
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
    return cast(np.ndarray, np.nan_to_num(np.array(out, dtype=float), nan=PENALTY, posinf=PENALTY, neginf=PENALTY))


def _propulsion_rate_and_endurance(
    drag_n: float,
    speed_ms: float,
    rho_air: float,
    job: JobConfig,
    *,
    prop_active: bool,
    jet_active: bool,
) -> tuple[float, float, float]:
    """Compute (energy_rate_or_fuel_flow_for_opt, power_W, endurance_min) for active propulsion."""
    mission = job.mission
    if jet_active:
        jet_cfg = job.jet
        tilt_cos = max(0.1, float(np.cos(np.radians(jet_cfg.thrust_tilt_deg))))
        if jet_cfg.subtype == "micro_turbine":
            thrust_req = float(drag_n) / tilt_cos
            power_w = float(drag_n * speed_ms + mission.p_avionics_w)
            if jet_cfg.fuel_mass_kg <= 0.0:
                endurance_min = 0.0
                opt_rate = float(thrust_req)
            else:
                if jet_cfg.tsfc_kg_per_ns <= 0.0:
                    raise ValueError("TSFC doit être > 0 pour un micro-réacteur à carburant.")
                mdot_f = float(jet_cfg.tsfc_kg_per_ns) * thrust_req
                endurance_min = float(jet_cfg.fuel_mass_kg) / (max(mdot_f, 1e-12) * 60.0)
                opt_rate = float(mdot_f)
            return opt_rate, power_w, endurance_min

        power_w = jet_cfg.edf_electric_power_w(drag_n / tilt_cos, speed_ms, rho_air) + mission.p_avionics_w
        endurance_min = float(60.0 * mission.battery_wh * mission.battery_usable / max(power_w, 1e-9))
        return power_w, power_w, endurance_min

    if prop_active:
        prop_cfg = job.propeller
        if prop_cfg.model == "bemt":
            power_w = float(bemt_power(prop_cfg, drag_n, speed_ms, rho_air) / mission.eta_total + mission.p_avionics_w)
            return power_w, power_w, 60 * mission.battery_wh * mission.battery_usable / power_w
        perf = propeller_momentum_performance(prop_cfg, drag_n, speed_ms, rho_air)
        tilt_cos = max(0.1, float(np.cos(np.radians(prop_cfg.thrust_tilt_deg))))
        eta_eff = float(mission.eta_total) * float(perf["ideal_efficiency"]) * tilt_cos
        power_w = float(drag_n * speed_ms / max(eta_eff, 1e-9) + mission.p_avionics_w)
        endurance_min = float(60.0 * mission.battery_wh * mission.battery_usable / max(power_w, 1e-9))
        return power_w, power_w, endurance_min

    power_w = float(drag_n * speed_ms / mission.eta_total + mission.p_avionics_w)
    endurance_min = float(60.0 * mission.battery_wh * mission.battery_usable / power_w)
    return power_w, power_w, endurance_min


def evaluate_design(x: np.ndarray, job: JobConfig) -> dict[str, Any]:
    """Evaluate a design vector and never propagate invalid-design exceptions.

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
        d = decode(x, job.param_mode, job.mission)
        plan = planform(d)
        if job.propeller.enabled and job.jet.enabled:
            raise ValueError("Les propulsions hélice et réacteur ne peuvent pas être actives simultanément.")

        prop_mode = job.active_propulsion_mode
        prop_active = prop_mode == "propeller" and job.propeller.enabled
        jet_active = prop_mode == "jet" and job.jet.enabled
        tail_cfg = job.tail
        tail_active = tail_cfg.enabled
        if tail_active and tail_cfg.afterbody is not None:
            m["warnings"].extend(tail_cfg.afterbody.warnings())

        if tail_active and tail_cfg.afterbody and tail_cfg.afterbody.architecture == "twin_boom":
            pair = tail_cfg.afterbody
            station = pair.boom_spacing_m / 2
            start = plan.c[0] - pair.boom_overlap_m
            edge = np.interp(station, plan.y, plan.x_le + plan.c)
            if (
                station + pair.boom_diameter_m / 2 >= plan.span / 2
                or start >= edge
                or pair.forebody_length_m <= plan.c[0]
                or abs(tail_cfg.z_offset_m) >= pair.root_height_m / 2
                or np.interp(station, plan.y, plan.x_le) >= plan.c[0] + pair.boom_length_m
            ):
                raise ValueError("Raccord aile, nez ou poutres impossible.")
        if job.jet.integrated_edf:
            center = job.jet.pair_spacing_m / 2
            if center + job.jet.outer_diameter_m() / 2 >= plan.span / 2:
                raise ValueError("EDF hors de l’envergure disponible")
            chord_le = float(np.interp(center, plan.y, plan.x_le))
            chord_te = chord_le + float(np.interp(center, plan.y, plan.c))
            mounts = job.jet.mass_properties(plan, tail=tail_cfg)
            if mounts["x_inlet_m"] < chord_le or mounts["x_exhaust_m"] <= chord_te:
                raise ValueError("Les EDF ne tiennent pas dans la corde ou leur sortie est masquée.")
        if prop_active:
            validate_propeller_clearance(job.propeller, tail=tail_cfg)
            if job.propeller.x_clearance_m < 0.15 * float(plan.c[0]):
                m["warnings"].append("Risque de bruit hélice : dégagement inférieur à 15 % de la corde locale.")

        mass_breakdown = job.mass_breakdown
        mass_inventory_enabled = mass_breakdown.enabled
        detailed = mass_breakdown.uses_detailed_inventory
        inventory_properties = (
            compute_base_wing_mass(plan, mission, mass_breakdown=mass_breakdown) if detailed else None
        )
        winglet_mass = winglet_x = winglet_y = winglet_z = 0.0
        winglet_components = []
        if job.winglets.enabled and not detailed:
            half_span = float(plan["span"]) / 2.0
            winglet_mass, winglet_x, winglet_y, winglet_z = job.winglets.mass_properties(
                float(plan["c"][-1]), float(plan["x_le"][-1]), half_span_m=half_span
            )
            winglet_components = job.winglets.components(
                float(plan["c"][-1]), float(plan["x_le"][-1]), half_span_m=half_span
            )

        fin_mass = 0.0
        fin_components = []
        if job.fins.enabled and not detailed:
            fin_props = job.fins.mass_properties(plan, mission.areal_structural_density, tail=tail_cfg)
            fin_mass = float(fin_props["mass_total_kg"])
            fin_components = job.fins.components(plan, mission.areal_structural_density, tail=tail_cfg)

        tail_mass = 0.0
        tail_components = []
        tail_inertia_cg = (0.0, 0.0, 0.0)
        if tail_active:
            tail_props = tail_cfg.mass_properties(plan)
            if tail_cfg.afterbody is not None:
                m["afterbody_volume_m3"] = tail_props["volume_m3"]
                m["effective_tail_horizontal_m2"], m["effective_tail_vertical_m2"] = (
                    tail_cfg.afterbody.effective_tail_areas()
                )
            if not detailed:
                tail_mass = float(tail_props["mass_kg"])
                tail_components = tail_cfg.components(plan)
                tail_inertia_cg = (
                    float(tail_props["Ixx_cg_kg_m2"]),
                    float(tail_props["Iyy_cg_kg_m2"]),
                    float(tail_props["Izz_cg_kg_m2"]),
                )

        prop_mass = 0.0
        prop_components = []
        if prop_active and not detailed:
            prop_props = job.propeller.mass_properties(plan, tail=tail_cfg)
            prop_mass = float(prop_props["total_mass_kg"])
            prop_components = job.propeller.components(plan, tail=tail_cfg)

        jet_dry_mass = 0.0
        jet_fuel_mass = 0.0
        jet_total_mass = 0.0
        jet_components = []
        if jet_active and not detailed:
            jet_props = job.jet.mass_properties(plan, tail=tail_cfg)
            jet_dry_mass = float(jet_props["dry_mass_kg"])
            jet_fuel_mass = float(jet_props["fuel_mass_kg"])
            jet_total_mass = float(jet_props["total_mass_kg"])
            jet_components = job.jet.components(plan, tail=tail_cfg)

        if mass_inventory_enabled:
            inventory_mass = mass_breakdown.fixed_mass_kg()
            structure_override = (
                mass_breakdown.manual_wing_structure_mass_kg if mass_breakdown.structure_mode == "manual" else None
            )
            structure_cg = (
                (
                    mass_breakdown.manual_wing_structure_cg_x_m,
                    mass_breakdown.manual_wing_structure_cg_y_m,
                    mass_breakdown.manual_wing_structure_cg_z_m,
                )
                if mass_breakdown.structure_mode == "manual"
                else None
            )
        else:
            inventory_mass = mission.fixed_mass_kg
            structure_override = None
            structure_cg = None

        fixed_mass = inventory_mass + winglet_mass + fin_mass + tail_mass + prop_mass + jet_total_mass

        if inventory_properties is not None:
            mass = inventory_properties.total_mass
            st = {"total": mass_breakdown.category_totals_kg()["airframe"]}
        else:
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
        q = dynamic_pressure(rho, V)
        S = plan["S"]
        if not np.isfinite([S, plan["mac"]]).all() or min(S, plan["mac"]) <= 1e-9:
            raise DroneOptPhysicsError("Surface ou corde moyenne invalide")
        CL_req = W / (q * S)

        airplane, _, _ = build_airplane(x, mission, job.param_mode, winglets=job.winglets, fins=job.fins, tail=tail_cfg)
        check_directional = (
            job.constraints.check_directional
            or (job.param_mode == "smooth" and job.winglets.enabled)
            or job.fins.enabled
        )
        beta_probe = 2.0 if job.fins.enabled else 3.0
        mach_cruise = float(V / isa_speed_of_sound(mission.altitude_m))
        a = vlm_trim(
            airplane,
            mission,
            job.resolution,
            CL_req,
            check_directional,
            beta_probe=beta_probe,
            mach=mach_cruise,
        )
        tail_volume_v = float(job.fins.tail_volume_coefficient(plan, float(a["x_cg"]), tail=tail_cfg))

        stall = stall_estimate(d, plan, mission)
        vstall = float(np.sqrt(2.0 * W / (rho * S * stall["CLmax"])))
        cl_local_cruise = spanwise_cl(stall, CL_req)
        cl_ratio_local_cruise = cl_local_cruise / stall["clmax_loc"]
        cl_ratio_index = int(np.nanargmax(cl_ratio_local_cruise))
        cl_ratio_max_cruise = float(cl_ratio_local_cruise[cl_ratio_index])
        eta_cl_ratio_max = float(stall["y"][cl_ratio_index] / (plan["span"] / 2.0))

        physical_cg_x = physical_cg_y = physical_cg_z = cg_error_mac = float("nan")
        battery_x_required = battery_x_opt = float("nan")
        battery_position_feasible = float("nan")
        ixx_kg_m2 = iyy_kg_m2 = izz_kg_m2 = ixz_kg_m2 = float("nan")
        cg_res = None
        if inventory_properties is not None:
            physical_cg_x = inventory_properties.x_cg
            physical_cg_y = inventory_properties.y_cg
            physical_cg_z = inventory_properties.z_cg
            cg_error_mac = abs(physical_cg_x - float(a["x_cg"])) / float(plan["mac"])
            ixx_kg_m2 = inventory_properties.i_xx
            iyy_kg_m2 = inventory_properties.i_yy
            izz_kg_m2 = inventory_properties.i_zz
            ixz_kg_m2 = inventory_properties.i_xz
        elif mass_inventory_enabled:
            cg_extra_list = [*fin_components, *tail_components, *prop_components, *jet_components]
            cg_extra = cg_extra_list if cg_extra_list else None
            cg_res = mass_breakdown.solve_cg_alignment(
                trim_cg_x_m=float(a["x_cg"]),
                mac_m=float(plan["mac"]),
                structure_mass_kg=float(st["total"]),
                structure_cg_m=(
                    float(st["cg_x_m"]),
                    float(st["cg_y_m"]),
                    float(st["cg_z_m"]),
                ),
                winglet_mass_kg=winglet_mass,
                winglet_cg_m=(winglet_x, winglet_y, winglet_z),
                extra_components=cg_extra,
                cg_tolerance_mac=job.constraints.cg_tolerance_mac,
            )
            physical_cg_x = cg_res.physical_cg_x_m
            physical_cg_y = cg_res.physical_cg_y_m
            physical_cg_z = cg_res.physical_cg_z_m
            cg_error_mac = cg_res.cg_error_mac
            battery_x_required = cg_res.battery_x_required_m
            battery_x_opt = cg_res.battery_x_opt_m
            battery_position_feasible = bool(cg_res.battery_fits_bay and cg_res.cg_aligned)
            if cg_res.battery_fits_bay:
                inertia_extra = [
                    *winglet_components,
                    *fin_components,
                    *tail_components,
                    *prop_components,
                    *jet_components,
                ]
                inertia = mass_breakdown.compute_inertia(
                    cg_m=(physical_cg_x, physical_cg_y, physical_cg_z),
                    structure_mass_kg=float(st["total"]),
                    structure_cg_m=(
                        float(st["cg_x_m"]),
                        float(st["cg_y_m"]),
                        float(st["cg_z_m"]),
                    ),
                    structure_inertia_cg=(
                        float(st.get("Ixx_cg_kg_m2", 0.0)) + tail_inertia_cg[0],
                        float(st.get("Iyy_cg_kg_m2", 0.0)) + tail_inertia_cg[1],
                        float(st.get("Izz_cg_kg_m2", 0.0)) + tail_inertia_cg[2],
                    ),
                    extra_components=inertia_extra,
                    battery_x_override_m=battery_x_opt,
                )
                ixx_kg_m2 = inertia.Ixx_kg_m2
                iyy_kg_m2 = inertia.Iyy_kg_m2
                izz_kg_m2 = inertia.Izz_kg_m2
                ixz_kg_m2 = inertia.Ixz_kg_m2

        jet_opt = job.jet if jet_active else None
        prop_opt = job.propeller if prop_active else None
        CD0_cruise = float(profile_cd0(plan, mission, V, fins=job.fins, tail=tail_cfg, jet=jet_opt)[0])
        CDi_cruise = a["CDi"]
        k_i = CDi_cruise / CL_req**2
        vmax = vmax_estimate(
            plan,
            mission,
            W,
            k_i,
            mission.p_max_elec_w * mission.eta_total,
            fins=job.fins,
            tail=tail_cfg,
            jet=jet_opt,
            propeller=prop_opt,
        )

        if mission.endurance_speed_mode == "fixed":
            v_endurance = V
            CL_endurance = CL_req
            CD0 = CD0_cruise
            CDi = CDi_cruise
        else:
            v_endurance = min_power_speed(
                {"plan": plan, "W": W, "CD_i_factor": k_i, "vstall_ms": vstall},
                job,
            )
            q_endurance = 0.5 * rho * v_endurance**2
            CL_endurance = W / (q_endurance * S)
            CD0 = float(profile_cd0(plan, mission, v_endurance, fins=job.fins, tail=tail_cfg, jet=jet_opt)[0])
            CDi = k_i * CL_endurance**2

            lower = vstall * job.constraints.stall_margin
            if lower <= V:
                drag_cruise = (0.5 * rho * V**2) * S * (CD0_cruise + CDi_cruise)
                drag_opt = (0.5 * rho * v_endurance**2) * S * (CD0 + CDi)
                fixed_rate, _, _ = _propulsion_rate_and_endurance(
                    drag_cruise, V, rho, job, prop_active=prop_active, jet_active=jet_active
                )
                optimal_rate, _, _ = _propulsion_rate_and_endurance(
                    drag_opt, v_endurance, rho, job, prop_active=prop_active, jet_active=jet_active
                )
                if optimal_rate > fixed_rate:
                    v_endurance = V
                    CL_endurance = CL_req
                    CD0 = CD0_cruise
                    CDi = CDi_cruise

        CD = CD0 + CDi
        drag = (0.5 * rho * v_endurance**2) * S * CD
        _, power, endurance = _propulsion_rate_and_endurance(
            drag, v_endurance, rho, job, prop_active=prop_active, jet_active=jet_active
        )

        cruise_cd = CD0_cruise + CDi_cruise
        cruise_drag = 0.5 * rho * V**2 * S * cruise_cd
        _, cruise_power, _ = _propulsion_rate_and_endurance(
            cruise_drag, V, rho, job, prop_active=prop_active, jet_active=jet_active
        )
        shaft_input = cruise_power - mission.p_avionics_w
        m.update(
            propulsion_model=job.propeller.model if prop_active else prop_mode,
            CD_cruise=cruise_cd,
            v_cruise=V,
            eta_prop=cruise_drag * V / shaft_input if shaft_input > 0 else 1.0,
            span_m=d["span"],
            area_m2=S,
            aspect_ratio=plan["AR"],
            mac_m=plan["mac"],
            tip_chord_m=float(d["chords"][-1]),
            mass_kg=mass,
            struct_mass_kg=st["total"],
            wing_loading_Npm2=W / S,
            CL_cruise=CL_req,
            alpha_trim_deg=a["alpha_trim"],
            cm_trim=a["cm_trim"],
            CLa_per_rad=a["CLa"],
            x_np_m=a["x_np"],
            x_cg_m=a["x_cg"],
            x_cg_frac_root=a["x_cg"] / float(d["chords"][0]),
            static_margin_pct=100.0 * a["static_margin"],
            CD0=CD0,
            CDi=CDi,
            CD=CD,
            oswald=CL_endurance**2 / (np.pi * plan["AR"] * CDi) if CDi > 0 else float("nan"),
            finesse=CL_endurance / CD,
            drag_N=drag,
            power_W=power,
            endurance_min=endurance,
            v_endurance_ms=v_endurance,
            vmax_ms=vmax,
            vstall_ms=vstall,
            stall_ratio=V / vstall,
            CLmax_wing=stall["CLmax"],
            cl_ratio_max_cruise=cl_ratio_max_cruise,
            eta_cl_ratio_max=eta_cl_ratio_max,
            cnb=a["cnb"],
            clb=a["clb"],
            tail_volume_v=tail_volume_v,
            Vv=tail_volume_v,
            physical_cg_x_m=physical_cg_x,
            physical_cg_y_m=physical_cg_y,
            physical_cg_z_m=physical_cg_z,
            cg_error_mac=cg_error_mac,
            winglet_mass_kg=winglet_mass,
            fin_mass_kg=fin_mass,
            tail_mass_kg=tail_mass,
            jet_mass_kg=jet_dry_mass,
            fuel_mass_kg=jet_fuel_mass,
            battery_position_feasible=battery_position_feasible,
            battery_x_required_m=battery_x_required,
            battery_x_opt_m=battery_x_opt,
            Ixx_kg_m2=ixx_kg_m2,
            Iyy_kg_m2=iyy_kg_m2,
            Izz_kg_m2=izz_kg_m2,
            Ixz_kg_m2=ixz_kg_m2,
        )
        # X aft, Y starboard, Z up. Stability derivatives are per radian.
        m["cm_alpha_per_rad"] = -float(m["CLa_per_rad"]) * float(m["static_margin_pct"]) / 100
        m["longitudinal_stable"] = bool(m["cm_alpha_per_rad"] < 0 and m["static_margin_pct"] > 0)
        m["directional_stable"] = bool(m["cnb"] > 0 and m["clb"] < 0) if check_directional else None
        if not m["longitudinal_stable"]:
            m["warnings"].append("Stabilité longitudinale non confirmée (Cmα, SM)")
        if m["directional_stable"] is False:
            m["warnings"].append("Stabilité latérale-directionnelle non confirmée (Cnβ, Clβ)")
        if check_directional and not np.isfinite(m["cnb"]):
            m["warnings"].append("Cn_beta (cnb) non calculable: stabilité directionnelle non évaluable")
        optional_metrics = {"cnb", "clb"}
        if detailed:
            optional_metrics.update(
                {
                    "battery_position_feasible",
                    "battery_x_required_m",
                    "battery_x_opt_m",
                }
            )
        elif not mass_inventory_enabled:
            optional_metrics.update(
                {
                    "physical_cg_x_m",
                    "physical_cg_y_m",
                    "physical_cg_z_m",
                    "cg_error_mac",
                    "battery_position_feasible",
                    "battery_x_required_m",
                    "battery_x_opt_m",
                    "Ixx_kg_m2",
                    "Iyy_kg_m2",
                    "Izz_kg_m2",
                    "Ixz_kg_m2",
                }
            )
        elif cg_res is not None and not cg_res.battery_fits_bay:
            optional_metrics.update(
                {
                    "physical_cg_x_m",
                    "physical_cg_y_m",
                    "physical_cg_z_m",
                    "cg_error_mac",
                    "battery_x_opt_m",
                    "Ixx_kg_m2",
                    "Iyy_kg_m2",
                    "Izz_kg_m2",
                    "Ixz_kg_m2",
                }
            )
        m["valid"] = bool(all(np.isfinite(m[k]) for k in METRIC_KEYS if k not in optional_metrics))
        m["mass_inventory_enabled"] = mass_inventory_enabled
        m["mass_data_provisional"] = (
            any(item.provisional for item in mass_breakdown.components())
            if detailed
            else mass_breakdown.source_is_provisional
        )
        if detailed and cg_error_mac > job.constraints.cg_tolerance_mac:
            m["warnings"].append(f"CG de l’inventaire écarté du CG de trim de {cg_error_mac:.1%} CMA.")
        if cg_res is not None and not cg_res.battery_fits_bay:
            m["warnings"].append("La batterie dépasse les dimensions physiques de sa baie.")
        elif cg_res is not None and not cg_res.cg_aligned:
            m["warnings"].append(
                f"CG physique écarté du CG de trim de {cg_error_mac:.1%} CMA "
                f"(tolérance {job.constraints.cg_tolerance_mac:.1%}) même en butée de baie "
                f"[{cg_res.battery_x_travel_min_m:.3f}, {cg_res.battery_x_travel_max_m:.3f}] m "
                f"(position requise {cg_res.battery_x_required_m:.3f} m)."
            )
        elif cg_res is not None and not cg_res.battery_within_travel:
            m["warnings"].append(
                f"Batterie en butée de baie ({cg_res.battery_x_opt_m:.3f} m, requis {cg_res.battery_x_required_m:.3f} m) "
                f"mais écart CG de {cg_error_mac:.1%} CMA dans la tolérance ({job.constraints.cg_tolerance_mac:.1%})."
            )
    except (ValueError, RuntimeError, ArithmeticError, OSError, ImportError, np.linalg.LinAlgError) as e:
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
    return [name for name, val in zip(CONSTRAINT_NAMES, g) if np.isfinite(val) and abs(float(val)) < tol]
