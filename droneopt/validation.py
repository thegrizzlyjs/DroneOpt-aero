"""Independent post-optimization validation using native AeroSandbox VLM objects."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Any

import numpy as np

from .config import JobConfig, decode, keys_for, planform
from .geometry import body_section
from .structure import compute_base_wing_mass, converge_mass

CN_BETA_WARNING_THRESHOLD = 0.001


def _airfoil_coordinates(camber: float, reflex: float, thickness: float, n: int = 80) -> np.ndarray:
    """Build the design's cambered/reflexed section coordinates for AeroSandbox."""
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    yc = 4.0 * camber * x * (1.0 - x) - 6.75 * reflex * x**2 * (1.0 - x)
    dyc = 4.0 * camber * (1.0 - 2.0 * x) - 6.75 * reflex * (2.0 * x - 3.0 * x**2)
    theta = np.arctan(dyc)
    xu, yu = x - yt * np.sin(theta), yc + yt * np.cos(theta)
    xl, yl = x + yt * np.sin(theta), yc - yt * np.cos(theta)
    return np.column_stack((np.r_[xu[::-1], xl[1:]], np.r_[yu[::-1], yl[1:]]))


def build_native_airplane(x: np.ndarray, job: JobConfig) -> Any:
    """Construct an AeroSandbox airplane directly from the decoded design."""
    import aerosandbox as asb

    design = decode(x, job.param_mode, job.mission)
    plan = planform(design)
    airfoil = asb.Airfoil(
        name="independent-validation-section",
        coordinates=_airfoil_coordinates(design["camber"], design["reflex"], job.mission.thickness_ratio),
    )
    sections = [
        asb.WingXSec(
            xyz_le=[float(plan["x_le"][i]), float(plan["y"][i]), 0.0],
            chord=float(plan["c"][i]),
            twist=float(design.twist_at(plan["y"][i])),
            airfoil=asb.Airfoil(
                name="edf", coordinates=body_section(np.asarray(airfoil.coordinates), plan.y[i], design.edf_spacing_m)
            )
            if design.edf_spacing_m
            else airfoil,
        )
        for i in range(len(plan["y"]))
    ]
    wing = asb.Wing(name="Validation wing", symmetric=True, xsecs=sections)
    wings = [wing]
    if job.winglets.enabled:
        height = job.winglets.height_m
        cant = np.radians(job.winglets.cant_angle_deg)
        winglet_airfoil = asb.Airfoil(name="naca0009")
        winglets = asb.Wing(
            name="Validation winglets",
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[float(plan["x_le"][-1]), float(plan["span"]) / 2.0, 0.0],
                    chord=float(plan["c"][-1]),
                    twist=job.winglets.toe_in_deg,
                    airfoil=winglet_airfoil,
                ),
                asb.WingXSec(
                    xyz_le=[
                        float(plan["x_le"][-1]),
                        float(plan["span"]) / 2.0 + height / np.tan(cant),
                        height,
                    ],
                    chord=float(plan["c"][-1]) * job.winglets.taper_ratio,
                    twist=job.winglets.toe_in_deg,
                    airfoil=winglet_airfoil,
                ),
            ],
        )
        wings.append(winglets)
    x_ref = float(plan["x_mac_le"] + 0.25 * plan["mac"])
    airplane = asb.Airplane(
        name="Independent validation",
        wings=wings,
        xyz_ref=[x_ref, 0.0, 0.0],
    )
    return airplane, design, plan, x_ref


def _vlm(airplane: Any, job: JobConfig, speed: float, alpha: float, beta: float) -> dict[str, float]:
    """Run the real AeroSandbox VLM and extract scalar coefficients."""
    import aerosandbox as asb

    op_point = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=job.mission.altitude_m),
        velocity=float(speed),
        alpha=float(alpha),
        beta=float(beta),
    )
    result = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op_point,
        spanwise_resolution=max(12, job.resolution.spanwise),
        chordwise_resolution=max(8, job.resolution.chordwise),
    ).run()
    return {key: float(np.asarray(result[key]).reshape(-1)[0]) for key in ("CL", "CD", "Cm", "Cn")}


def _parasite_cd0(plan: dict[str, Any], job: JobConfig, speed: float) -> float:
    """Estimate viscous and external parasite drag separately from the VLM."""
    import aerosandbox as asb

    atmosphere = asb.Atmosphere(altitude=job.mission.altitude_m)
    rho = float(atmosphere.density())
    mu = float(atmosphere.dynamic_viscosity())
    y = np.linspace(0.0, plan["span"] / 2.0, 81)
    chord = np.interp(y, plan["y"], plan["c"])
    thickness = job.mission.thickness_ratio
    form_factor = 1.0 + 2.0 * thickness + 60.0 * thickness**4
    reynolds = np.clip(rho * speed * chord / mu, 2e4, None)
    cf_laminar = 1.328 / np.sqrt(reynolds)
    cf_turbulent = 0.455 / np.log10(reynolds) ** 2.58
    cf = job.mission.laminar_fraction * cf_laminar + (1.0 - job.mission.laminar_fraction) * cf_turbulent
    wet_area_integral = 4.0 * (1.0 + 0.25 * thickness) * np.trapezoid(cf * chord, y)
    return float(
        form_factor * job.mission.excess_drag * wet_area_integral / plan["S"] + job.mission.extra_cda_m2 / plan["S"]
    )


def directional_stability(
    airplane: Any, job: JobConfig, speed: float, alpha: float, beta_step_deg: float = 1.0
) -> dict[str, Any]:
    """Estimate Cn_beta by a central finite difference of real VLM solutions."""
    minus = _vlm(airplane, job, speed, alpha, -beta_step_deg)["Cn"]
    plus = _vlm(airplane, job, speed, alpha, beta_step_deg)["Cn"]
    cnb = (plus - minus) / np.radians(2.0 * beta_step_deg)
    return {
        "cnb_per_rad": float(cnb),
        "warning": bool(cnb < CN_BETA_WARNING_THRESHOLD),
        "warning_threshold_per_rad": CN_BETA_WARNING_THRESHOLD,
    }


def _mass_balance(
    design_mass_kg: float, target_cg_m: float, stable_range_m: list[float], mass_breakdown: dict[str, Any] | None
) -> dict[str, Any]:
    if not mass_breakdown:
        return {
            "status": "not_verifiable",
            "reason": "Aucun bilan de masses/positions des composants fourni.",
            "battery_position_feasible": None,
        }

    components = mass_breakdown.get("components")
    if not isinstance(components, list) or not components:
        raise ValueError("Le bilan de masses doit contenir une liste non vide 'components'.")
    total = sum(float(component["mass_kg"]) for component in components)
    if total <= 0 or any(float(component["mass_kg"]) <= 0 for component in components):
        raise ValueError("Toutes les masses de composants doivent être positives.")
    mass_matches = abs(total - design_mass_kg) <= max(0.001, 0.01 * design_mass_kg)
    movable = [component for component in components if "x_bounds_m" in component]
    if len(movable) > 1:
        raise ValueError("Un seul composant mobile est pris en charge pour le bilan de CG.")

    result: dict[str, Any] = {
        "status": "mass_mismatch" if not mass_matches else "evaluated",
        "component_mass_kg": float(total),
        "design_mass_kg": float(design_mass_kg),
        "mass_matches_design": bool(mass_matches),
        "target_cg_m": float(target_cg_m),
        "stable_cg_range_m": [float(v) for v in stable_range_m],
        "battery_position_feasible": None,
    }
    if movable:
        mobile = movable[0]
        mobile_mass = float(mobile["mass_kg"])
        fixed_moment = sum(
            float(component["mass_kg"]) * float(component["x_m"]) for component in components if component is not mobile
        )
        required_x = (target_cg_m * total - fixed_moment) / mobile_mass
        lower, upper = map(float, mobile["x_bounds_m"])
        feasible = lower <= required_x <= upper
        result.update(
            movable_component=mobile.get("name", "composant mobile"),
            required_movable_x_m=float(required_x),
            movable_x_bounds_m=[lower, upper],
            battery_position_feasible=bool(feasible),
            achieved_cg_m=float((fixed_moment + mobile_mass * np.clip(required_x, lower, upper)) / total),
        )
    else:
        if any("x_m" not in component for component in components):
            raise ValueError("Chaque composant fixe doit définir sa position 'x_m'.")
        x_cg = sum(float(component["mass_kg"]) * float(component["x_m"]) for component in components) / total
        result.update(
            achieved_cg_m=float(x_cg),
            battery_position_feasible=bool(stable_range_m[0] <= x_cg <= stable_range_m[1]),
        )
    result["achieved_cg_in_stable_range"] = bool(stable_range_m[0] <= result["achieved_cg_m"] <= stable_range_m[1])
    return result


def _configured_mass_inventory(
    job: JobConfig, plan: dict[str, Any], cg_trim_x_m: float, design_mass_kg: float
) -> dict[str, Any]:
    """Recompute and report the job's configured inventory without claiming measurements."""
    inventory = job.mass_breakdown
    result: dict[str, Any] = {
        "enabled": bool(inventory.enabled),
        "source_is_provisional": bool(inventory.source_is_provisional),
        "components": [
            {
                "name": component.name,
                "mass_kg": float(component.mass_kg),
                "x_m": float(component.x_m),
                "y_m": float(component.y_m),
                "z_m": float(component.z_m),
                "provisional": bool(getattr(component, "provisional", True)),
            }
            for component in inventory.components()
        ]
        if inventory.enabled
        else [],
    }
    if not inventory.enabled:
        result["status"] = "not_enabled"
        return result

    if inventory.uses_detailed_inventory:
        mass = compute_base_wing_mass(plan, job.mission, mass_breakdown=inventory)
        provisional = any(item.provisional for item in inventory.components())
        cg_error_mac = abs(mass.x_cg - cg_trim_x_m) / float(plan["mac"])
        return {
            **result,
            "mode": "detailed",
            "status": "provisional_estimate" if provisional else "measured_hardware",
            "source_is_provisional": provisional,
            "category_totals_kg": inventory.category_totals_kg(),
            "estimated_total_mass_kg": mass.total_mass,
            "optimization_mass_kg": design_mass_kg,
            "mass_difference_kg": mass.total_mass - design_mass_kg,
            "physical_cg_x_m": mass.x_cg,
            "physical_cg_y_m": mass.y_cg,
            "physical_cg_z_m": mass.z_cg,
            "trim_cg_x_m": cg_trim_x_m,
            "cg_error_mac": cg_error_mac,
            "cg_aligned": cg_error_mac <= job.constraints.cg_tolerance_mac,
            "inertia_kg_m2": {
                "Ixx_kg_m2": mass.i_xx,
                "Iyy_kg_m2": mass.i_yy,
                "Izz_kg_m2": mass.i_zz,
                "Ixz_kg_m2": mass.i_xz,
            },
        }

    winglet_mass = 0.0
    winglet_x = winglet_y = winglet_z = 0.0
    winglet_components = []
    if job.winglets.enabled:
        half_span = float(plan["span"]) / 2.0
        winglet_mass, winglet_x, winglet_y, winglet_z = job.winglets.mass_properties(
            float(plan["c"][-1]), float(plan["x_le"][-1]), half_span_m=half_span
        )
        winglet_components = job.winglets.components(
            float(plan["c"][-1]), float(plan["x_le"][-1]), half_span_m=half_span
        )
        for comp in winglet_components:
            result["components"].append(
                {
                    "name": comp.name,
                    "mass_kg": float(comp.mass_kg),
                    "x_m": float(comp.x_m),
                    "y_m": float(comp.y_m),
                    "z_m": float(comp.z_m),
                    "provisional": bool(comp.provisional),
                }
            )

    inventory_mass = inventory.fixed_mass_kg()
    engines = job.jet.components(plan, tail=job.tail) if job.active_propulsion_mode == "jet" else []
    for component in engines:
        result["components"].append(
            {
                "name": component.name,
                "mass_kg": component.mass_kg,
                "x_m": component.x_m,
                "y_m": component.y_m,
                "z_m": component.z_m,
                "provisional": component.provisional,
            }
        )
    fixed_mass = inventory_mass + winglet_mass + sum(c.mass_kg for c in engines)
    structure_override = inventory.manual_wing_structure_mass_kg if inventory.structure_mode == "manual" else None
    structure_cg = (
        (
            inventory.manual_wing_structure_cg_x_m,
            inventory.manual_wing_structure_cg_y_m,
            inventory.manual_wing_structure_cg_z_m,
        )
        if inventory.structure_mode == "manual"
        else None
    )
    estimated_mass, structure = converge_mass(
        plan,
        job.mission,
        fixed_mass_kg=fixed_mass,
        structure_mass_override_kg=structure_override,
        structure_cg_m=structure_cg,
    )
    cg_res = inventory.solve_cg_alignment(
        trim_cg_x_m=float(cg_trim_x_m),
        mac_m=float(plan["mac"]),
        structure_mass_kg=float(structure["total"]),
        structure_cg_m=(
            float(structure["cg_x_m"]),
            float(structure["cg_y_m"]),
            float(structure["cg_z_m"]),
        ),
        winglet_mass_kg=float(winglet_mass),
        winglet_cg_m=(float(winglet_x), float(winglet_y), float(winglet_z)),
        extra_components=engines,
        cg_tolerance_mac=float(job.constraints.cg_tolerance_mac),
    )
    if np.isfinite(cg_res.battery_x_opt_m) and result["components"]:
        result["components"][0]["x_m"] = float(cg_res.battery_x_opt_m)
    inertia = (
        inventory.compute_inertia(
            cg_m=(cg_res.physical_cg_x_m, cg_res.physical_cg_y_m, cg_res.physical_cg_z_m),
            structure_mass_kg=float(structure["total"]),
            structure_cg_m=(
                float(structure["cg_x_m"]),
                float(structure["cg_y_m"]),
                float(structure["cg_z_m"]),
            ),
            structure_inertia_cg=(
                float(structure.get("Ixx_cg_kg_m2", 0.0)),
                float(structure.get("Iyy_cg_kg_m2", 0.0)),
                float(structure.get("Izz_cg_kg_m2", 0.0)),
            ),
            extra_components=[*winglet_components, *engines],
            battery_x_override_m=cg_res.battery_x_opt_m,
        ).to_dict()
        if cg_res.battery_fits_bay
        else None
    )
    battery = inventory.battery
    result.update(
        status="provisional_estimate" if inventory.source_is_provisional else "measured_hardware",
        structure_mode=inventory.structure_mode,
        battery_dimensions_m=[float(battery.dim_x_m), float(battery.dim_y_m), float(battery.dim_z_m)],
        battery_x_bounds_m=[float(battery.x_min_m), float(battery.x_max_m)],
        battery_x_travel_m=[float(cg_res.battery_x_travel_min_m), float(cg_res.battery_x_travel_max_m)],
        battery_x_m=float(battery.x_m),
        battery_x_required_m=float(cg_res.battery_x_required_m),
        battery_x_opt_m=float(cg_res.battery_x_opt_m),
        battery_bay_m=(
            {
                "x_min_m": float(inventory.battery_bay.x_min_m),
                "x_max_m": float(inventory.battery_bay.x_max_m),
                "width_m": float(inventory.battery_bay.width_m),
                "height_m": float(inventory.battery_bay.height_m),
            }
            if inventory.battery_bay is not None
            else None
        ),
        structure_mass_kg=float(structure["total"]),
        winglet_mass_kg=float(winglet_mass),
        estimated_total_mass_kg=float(estimated_mass),
        optimization_mass_kg=float(design_mass_kg),
        mass_difference_kg=float(estimated_mass - design_mass_kg),
        physical_cg_x_m=float(cg_res.physical_cg_x_m),
        physical_cg_y_m=float(cg_res.physical_cg_y_m),
        physical_cg_z_m=float(cg_res.physical_cg_z_m),
        trim_cg_x_m=float(cg_trim_x_m),
        cg_error_mac=float(cg_res.cg_error_mac),
        battery_position_feasible=bool(cg_res.battery_fits_bay and cg_res.cg_aligned),
        inertia_kg_m2=inertia,
    )
    return result


def validate_design(
    x: np.ndarray,
    job: JobConfig,
    mass_kg: float,
    mass_breakdown: dict[str, Any] | None = None,
    alpha_range_deg: tuple[float, float] = (-8, 18),
    alpha_step_deg: float = 0.5,
) -> dict[str, Any]:
    """Create an independent VLM polar, stability derivatives, and CG check."""
    if not np.isfinite(mass_kg) or mass_kg <= 0:
        raise ValueError("La masse du design doit être positive et finie.")
    airplane, design, plan, x_ref = build_native_airplane(np.asarray(x, dtype=float), job)
    rho = float(__import__("aerosandbox").Atmosphere(altitude=job.mission.altitude_m).density())
    speed = float(job.mission.v_cruise)
    q = 0.5 * rho * speed**2
    cl_required = mass_kg * job.mission.g / (q * float(plan["S"]))
    cd0_model = _parasite_cd0(plan, job, speed)
    alphas = np.arange(alpha_range_deg[0], alpha_range_deg[1] + alpha_step_deg / 2, alpha_step_deg)
    polar = [_vlm(airplane, job, speed, alpha, 0.0) for alpha in alphas]
    cls = np.array([point["CL"] for point in polar])
    cds_vlm = np.array([point["CD"] for point in polar])
    cds = cds_vlm + cd0_model
    if cl_required < np.min(cls) or cl_required > np.max(cls):
        raise ValueError(
            f"CL de croisière requis ({cl_required:.4g}) hors de la polaire [{np.min(cls):.4g}, {np.max(cls):.4g}]."
        )
    alpha_trim = float(np.interp(cl_required, cls, alphas))
    cruise_ref = _vlm(airplane, job, speed, alpha_trim, 0.0)
    derivative_step_deg = 0.5
    lower = _vlm(airplane, job, speed, alpha_trim - derivative_step_deg, 0.0)
    upper = _vlm(airplane, job, speed, alpha_trim + derivative_step_deg, 0.0)
    cla = (upper["CL"] - lower["CL"]) / np.radians(2 * derivative_step_deg)
    cma = (upper["Cm"] - lower["Cm"]) / np.radians(2 * derivative_step_deg)
    if cla <= 0:
        raise ValueError(f"Pente CL_alpha non physique : {cla:.6g} par radian.")
    x_np = x_ref - cma / cla * float(plan["mac"])
    x_cg_required = x_ref - cruise_ref["Cm"] / cl_required * float(plan["mac"])
    cma_about_required_cg = cma + cla * (x_cg_required - x_ref) / float(plan["mac"])
    static_margin = (x_np - x_cg_required) / float(plan["mac"])
    mass_inventory = _configured_mass_inventory(job, plan, float(x_cg_required), float(mass_kg))
    cnb = directional_stability(airplane, job, speed, alpha_trim)
    beta_values = np.arange(-5.0, 5.01, 1.0)
    beta_curve = [
        {"beta_deg": float(beta), "Cn": _vlm(airplane, job, speed, alpha_trim, beta)["Cn"]} for beta in beta_values
    ]
    positive = (cls > 0) & (cds > 0)
    ld = np.divide(cls, cds, out=np.full_like(cls, np.nan), where=positive)
    max_ld_idx = int(np.nanargmax(ld))
    stable_range = [
        float(plan["x_mac_le"] + 0.15 * plan["mac"]),
        float(plan["x_mac_le"] + 0.30 * plan["mac"]),
    ]
    if mass_breakdown is None and job.mass_breakdown.uses_detailed_inventory:
        mass_breakdown = {"components": mass_inventory["components"]}

    return {
        "engine": "AeroSandbox VortexLatticeMethod",
        "design": {
            "span_m": float(plan["span"]),
            "area_m2": float(plan["S"]),
            "mac_m": float(plan["mac"]),
            "aspect_ratio": float(plan["AR"]),
            "mass_kg": float(mass_kg),
        },
        "winglets": {
            "enabled": bool(job.winglets.enabled),
            "height_m": float(job.winglets.height_m) if job.winglets.enabled else 0.0,
            "cant_angle_deg": float(job.winglets.cant_angle_deg) if job.winglets.enabled else 0.0,
            "taper_ratio": float(job.winglets.taper_ratio) if job.winglets.enabled else 0.0,
            "toe_in_deg": float(job.winglets.toe_in_deg) if job.winglets.enabled else 0.0,
            "estimated_mass_kg": (
                float(job.winglets.mass_properties(float(plan["c"][-1]), float(plan["x_le"][-1]))[0])
                if job.winglets.enabled
                else 0.0
            ),
            "mass_data_provisional": bool(job.winglets.source_is_provisional),
        },
        "cruise": {
            "speed_m_s": speed,
            "cl_required": float(cl_required),
            "alpha_deg": alpha_trim,
            "cm_about_aerodynamic_reference": float(cruise_ref["Cm"]),
            "cm_about_required_cg": float(cruise_ref["Cm"] + cl_required * (x_cg_required - x_ref) / plan["mac"]),
            "cd0_model": cd0_model,
            "cd_vlm": float(cruise_ref["CD"]),
            "cd_total_model": float(cruise_ref["CD"] + cd0_model),
        },
        "stability": {
            "cl_alpha_per_rad": float(cla),
            "cm_alpha_about_reference_per_rad": float(cma),
            "cm_alpha_per_rad": float(cma_about_required_cg),
            "cn_beta_per_rad": cnb["cnb_per_rad"],
            "cn_beta_warning": cnb["warning"],
            "cn_beta_warning_threshold_per_rad": cnb["warning_threshold_per_rad"],
            "neutral_point_x_m": float(x_np),
            "required_cg_x_m": float(x_cg_required),
            "static_margin_mac": float(static_margin),
        },
        "cg_mass_balance": _mass_balance(float(mass_kg), float(x_cg_required), stable_range, mass_breakdown),
        "mass_inventory": mass_inventory,
        "polar_summary": {
            "max_cl_cd": float(ld[max_ld_idx]),
            "alpha_at_max_cl_cd_deg": float(alphas[max_ld_idx]),
            "cl_at_max_cl_cd": float(cls[max_ld_idx]),
            "cd_at_max_cl_cd": float(cds[max_ld_idx]),
            "stable_cg_range_m": stable_range,
        },
        "polar": [
            {
                "alpha_deg": float(alpha),
                "Cz": float(point["CL"]),
                "Cx": float(cds[i]),
                "CL": float(point["CL"]),
                "CD": float(cds[i]),
                "CD_VLM": float(cds_vlm[i]),
                "CD0_model": cd0_model,
                "Cm": float(point["Cm"] + point["CL"] * (x_cg_required - x_ref) / float(plan["mac"])),
                "Cm_ref": float(point["Cm"]),
                "Cn": float(point["Cn"]),
                "CL_CD": float(ld[i]) if np.isfinite(ld[i]) else None,
            }
            for i, (alpha, point) in enumerate(zip(alphas, polar))
        ],
        "cn_beta_curve": beta_curve,
        "geometry_stations": [
            {
                "y_m": float(plan["y"][i]),
                "x_le_m": float(plan["x_le"][i]),
                "chord_m": float(plan["c"][i]),
                "twist_deg": float(design.twist_at(plan["y"][i])),
            }
            for i in range(len(plan["y"]))
        ],
        "mass_breakdown_input": mass_breakdown,
    }


def _static_margin_at_mass(
    airplane: Any, job: JobConfig, plan: dict[str, Any], x_ref: float, mass_kg: float, baseline: dict[str, Any]
) -> float:
    """Re-trim locally around the baseline VLM cruise point for a mass change."""
    import aerosandbox as asb

    rho = float(asb.Atmosphere(altitude=job.mission.altitude_m).density())
    speed = float(job.mission.v_cruise)
    cl_required = mass_kg * job.mission.g / (0.5 * rho * speed**2 * float(plan["S"]))
    base_cl = float(baseline["cruise"]["cl_required"])
    base_alpha = float(baseline["cruise"]["alpha_deg"])
    cla = float(baseline["stability"]["cl_alpha_per_rad"])
    alpha = base_alpha + np.degrees((cl_required - base_cl) / cla)
    cruise = _vlm(airplane, job, speed, alpha, 0.0)
    step = 0.5
    lower = _vlm(airplane, job, speed, alpha - step, 0.0)
    upper = _vlm(airplane, job, speed, alpha + step, 0.0)
    cla_new = (upper["CL"] - lower["CL"]) / np.radians(2 * step)
    cma_new = (upper["Cm"] - lower["Cm"]) / np.radians(2 * step)
    x_np = x_ref - cma_new / cla_new * float(plan["mac"])
    x_cg = x_ref - cruise["Cm"] / cl_required * float(plan["mac"])
    return float((x_np - x_cg) / float(plan["mac"]))


def sensitivity_analysis(
    x: np.ndarray, job: JobConfig, mass_kg: float, vstall_ms: float, baseline: dict[str, Any]
) -> dict[str, Any]:
    """Evaluate endurance robustness to parasite drag, mass, and CG perturbations."""
    import aerosandbox as asb
    from scipy.optimize import minimize_scalar

    airplane, _, plan, x_ref = build_native_airplane(np.asarray(x, dtype=float), job)
    rho = float(asb.Atmosphere(altitude=job.mission.altitude_m).density())
    speed_cruise = float(job.mission.v_cruise)
    cl_cruise = float(baseline["cruise"]["cl_required"])
    cd_i_factor = float(baseline["cruise"]["cd_vlm"]) / cl_cruise**2
    mac = float(plan["mac"])
    static_margin_base = float(baseline["stability"]["static_margin_mac"])

    def performance(mass: float, parasite_scale: float) -> dict[str, Any]:
        """Estimate performance for mass in kg and a dimensionless drag multiplier."""

        def power(speed: float) -> float:
            """Compute power in watts at true airspeed in m/s."""
            q = 0.5 * rho * speed**2
            cl = mass * job.mission.g / (q * float(plan["S"]))
            cd_i = cd_i_factor * cl**2
            cd0 = _parasite_cd0(plan, job, speed) * parasite_scale
            drag = q * float(plan["S"]) * (cd_i + cd0)
            return float(drag * speed / job.mission.eta_total + job.mission.p_avionics_w)

        stall_speed = vstall_ms * np.sqrt(mass / mass_kg)
        lower = max(job.constraints.stall_margin * stall_speed, 1.0)
        upper = 90.0
        if lower >= upper:
            raise ValueError(f"Aucune plage de vitesse d'endurance pour la masse {mass:.4g} kg.")
        optimized = minimize_scalar(power, bounds=(lower, upper), method="bounded")
        if not optimized.success or not np.isfinite(optimized.fun):
            raise RuntimeError(f"Échec du calcul de sensibilité en vitesse : {optimized.message}")
        v_endurance = float(optimized.x)
        p_endurance = float(optimized.fun)
        if speed_cruise >= lower and power(speed_cruise) <= p_endurance:
            v_endurance = speed_cruise
            p_endurance = power(speed_cruise)
        endurance = 60.0 * job.mission.battery_wh * job.mission.battery_usable / p_endurance
        return {
            "endurance_min": float(endurance),
            "v_endurance_m_s": v_endurance,
            "power_w": p_endurance,
        }

    baseline_perf = performance(mass_kg, 1.0)
    scenarios = []
    for label, parameter, amount, mass, parasite_scale, cg_delta in (
        ("traînée parasite -10%", "parasite_drag", -0.10, mass_kg, 0.90, 0.0),
        ("traînée parasite +10%", "parasite_drag", 0.10, mass_kg, 1.10, 0.0),
        ("masse totale -10%", "mass", -0.10, mass_kg * 0.90, 1.0, 0.0),
        ("masse totale +10%", "mass", 0.10, mass_kg * 1.10, 1.0, 0.0),
        ("CG avant -5% CMA", "cg", -0.05, mass_kg, 1.0, -0.05 * mac),
        ("CG arrière +5% CMA", "cg", 0.05, mass_kg, 1.0, 0.05 * mac),
    ):
        perf = performance(mass, parasite_scale)
        if parameter == "mass":
            static_margin = _static_margin_at_mass(airplane, job, plan, x_ref, mass, baseline)
        else:
            static_margin = static_margin_base - cg_delta / mac
        scenarios.append(
            {
                "scenario": label,
                "parameter": parameter,
                "perturbation_fraction": amount,
                **perf,
                "endurance_change_percent": 100.0 * (perf["endurance_min"] / baseline_perf["endurance_min"] - 1.0),
                "v_endurance_change_percent": 100.0
                * (perf["v_endurance_m_s"] / baseline_perf["v_endurance_m_s"] - 1.0),
                "static_margin_mac": float(static_margin),
                "static_margin_change_percentage_points": 100.0 * (static_margin - static_margin_base),
            }
        )
    return {
        "baseline": {
            **baseline_perf,
            "static_margin_mac": static_margin_base,
        },
        "scenarios": scenarios,
        "assumptions": [
            "La traînée induite provient du CD du VLM AeroSandbox au point de croisière et est extrapolée en CL².",
            "La traînée parasite est un modèle de frottement séparé; les facteurs ±10 % s'appliquent à toute cette composante.",
            "La vitesse de décrochage de référence provient de l'historique d'optimisation et varie comme racine de la masse.",
            "Le déplacement du CG change la marge statique; aucune pénalité de trim/gouverne n'est modélisée pour l'autonomie.",
            "La marge statique des cas masse est recalculée par un re-trim local au VLM autour du point de croisière.",
        ],
    }


def _select_design(run_dir: Path, criterion: str) -> tuple[JobConfig, np.ndarray, float, float]:
    import pandas as pd

    job = JobConfig.from_json(str(run_dir / "job.json"))
    history = pd.read_csv(run_dir / "history.csv", low_memory=False, memory_map=False)
    candidates = history[history["valid"].astype(bool)]
    if "feasible" in candidates:
        feasible = candidates[candidates["feasible"].astype(bool)]
        if not feasible.empty:
            candidates = feasible
    metric = {"endurance": "endurance_min", "vmax": "vmax_ms"}[criterion]
    row = candidates.sort_values(metric, ascending=False).iloc[0]
    x = np.array([row[key] for key in keys_for(job.param_mode)], dtype=float)
    return job, x, float(row["mass_kg"]), float(row["vstall_ms"])


def _markdown_report(report: dict[str, Any]) -> str:
    stability = report["stability"]
    cruise = report["cruise"]
    summary = report["polar_summary"]
    cg = report["cg_mass_balance"]
    sensitivity = report["sensitivity"]
    winglets = report.get("winglets", {})
    mass_inventory = report.get("mass_inventory", {"enabled": False})
    detailed_inventory = mass_inventory.get("mode") == "detailed"
    cn_beta = stability["cn_beta_per_rad"]
    is_fragile = bool(
        stability["cn_beta_warning"]
        or max(
            abs(row["endurance_change_percent"])
            for row in sensitivity["scenarios"]
            if row["parameter"] in {"mass", "parasite_drag"}
        )
        > 5.0
    )
    if cg["status"] == "not_verifiable":
        cg_result = (
            "**Indéterminé :** aucun inventaire réel des masses et positions n'a été fourni. "
            "Le CG aérodynamique requis est calculé, mais la faisabilité du placement de la "
            "batterie et du CG réel ne peut pas être conclue."
        )
    elif cg["status"] == "mass_mismatch":
        cg_result = "**Non validé :** la somme des masses renseignées ne correspond pas à la masse du design à ±1 %."
    elif cg.get("battery_position_feasible"):
        cg_result = "**Compatible selon le bilan saisi :** le CG calculé est dans la plage déclarée."
    else:
        cg_result = "**Incompatible selon le bilan saisi :** le CG ou le composant mobile sort de la plage."

    lines = [
        "# Rapport de validation et de robustesse",
        "",
        f"- **Moteur :** {report['engine']}",
        f"- **Run :** `{report['source']['run_dir']}` (critère `{report['source']['criterion']}`)",
        f"- **Aile :** envergure {report['design']['span_m']:.3f} m, "
        f"surface {report['design']['area_m2']:.3f} m², "
        f"CMA {report['design']['mac_m']:.3f} m, "
        f"masse {report['design']['mass_kg']:.3f} kg",
        "",
        "## Validation aérodynamique indépendante",
        "",
        f"- Au point de croisière (V={cruise['speed_m_s']:.1f} m/s), "
        f"CL={cruise['cl_required']:.4f}, α={cruise['alpha_deg']:.3f}°.",
        f"- Cm au repère aérodynamique : {cruise['cm_about_aerodynamic_reference']:.6f}; "
        f"Cm transféré au CG d'équilibre : {cruise['cm_about_required_cg']:.3g}.",
        f"- Cm_alpha au CG requis : {stability['cm_alpha_per_rad']:.6f}/rad; "
        f"marge statique : {100 * stability['static_margin_mac']:.2f} % CMA.",
        f"- Cn_beta : **{cn_beta:.7f}/rad** "
        f"({'alerte : inférieur à 0,001/rad' if stability['cn_beta_warning'] else 'au-dessus du seuil 0,001/rad'}).",
        (
            f"- Deux winglets AeroSandbox sont inclus (hauteur {winglets['height_m']:.3f} m, "
            f"cant {winglets['cant_angle_deg']:.1f}°, toe-in {winglets['toe_in_deg']:.1f}°, "
            f"taper {winglets['taper_ratio']:.2f}); "
            f"leur masse estimée est {winglets['estimated_mass_kg']:.3f} kg "
            "[HYPOTHÈSE PROVISOIRE]. Le modèle ne comprend toujours ni fuselage ni empennage séparé."
            if winglets.get("enabled")
            else "- Le VLM d'une aile seule ne comprend ni dérive ni fuselage; la stabilité de lacet "
            "reste à valider avec des surfaces et composants réellement représentés."
        ),
        f"- Finesse maximale de la polaire : {summary['max_cl_cd']:.2f} à "
        f"α={summary['alpha_at_max_cl_cd_deg']:.2f}°. Le Cx total additionne le CD du VLM "
        f"et une estimation séparée de traînée parasite (CD0={cruise['cd0_model']:.5f}); "
        "ce n'est pas une polaire visqueuse CFD.",
        "",
        "## Faisabilité du centrage",
        "",
        f"- CG aérodynamique requis : x={stability['required_cg_x_m']:.5f} m.",
        f"- Plage indicative de 15–30 % CMA : "
        f"[{summary['stable_cg_range_m'][0]:.5f}, {summary['stable_cg_range_m'][1]:.5f}] m.",
        f"- {cg_result}",
        "- Pour vérifier le montage réel, fournir `--mass-breakdown` avec les masses et "
        "positions longitudinales des composants; le composant mobile (par exemple la batterie) "
        "peut préciser `x_bounds_m`.",
        "",
        "## Inventaire massique configuré",
        "",
        (
            f"- Masse installée d’après la nomenclature : {mass_inventory['estimated_total_mass_kg']:.3f} kg."
            if detailed_inventory
            else f"- Statut : **{mass_inventory['status']}**; masse des composants listés "
            f"{sum(row['mass_kg'] for row in mass_inventory['components']):.3f} kg, "
            f"structure calculée {mass_inventory['structure_mass_kg']:.3f} kg, "
            f"masse totale estimée {mass_inventory['estimated_total_mass_kg']:.3f} kg "
            f"(masse d'optimisation {mass_inventory['optimization_mass_kg']:.3f} kg)."
            if mass_inventory.get("enabled")
            else "- Aucun inventaire configuré dans le job."
        ),
        (
            f"- CG physique (X, Y, Z) : ({mass_inventory['physical_cg_x_m']:.5f}, "
            f"{mass_inventory['physical_cg_y_m']:.5f}, {mass_inventory['physical_cg_z_m']:.5f}) m. "
            f"Écart du CG de trim : {mass_inventory['cg_error_mac']:.1%} CMA."
            if detailed_inventory
            else f"- CG physique estimé : x={mass_inventory['physical_cg_x_m']:.5f} m; "
            f"CG trim indépendant : x={mass_inventory['trim_cg_x_m']:.5f} m; "
            f"écart={mass_inventory['cg_error_mac']:.1%} CMA. "
            f"Position batterie dans l'intervalle déclaré : "
            f"{'oui' if mass_inventory['battery_position_feasible'] else 'non'}."
            if mass_inventory.get("enabled")
            else ""
        ),
        (
            f"- Tenseur d'inertie global estimé : "
            f"Ixx={mass_inventory['inertia_kg_m2']['Ixx_kg_m2']:.4f} kg·m², "
            f"Iyy={mass_inventory['inertia_kg_m2']['Iyy_kg_m2']:.4f} kg·m², "
            f"Izz={mass_inventory['inertia_kg_m2']['Izz_kg_m2']:.4f} kg·m², "
            f"Ixz={mass_inventory['inertia_kg_m2']['Ixz_kg_m2']:.4f} kg·m²."
            if mass_inventory.get("enabled") and mass_inventory.get("inertia_kg_m2")
            else ""
        ),
        "| Composant | Masse (kg) | X (m) | Y (m) | Z (m) | Provenance provisoire |",
        "|---|---:|---:|---:|---:|---|",
        *[
            f"| {component['name']} | {component['mass_kg']:.3f} | "
            f"{component['x_m']:.3f} | {component['y_m']:.3f} | "
            f"{component['z_m']:.3f} | {'oui' if component['provisional'] else 'non'} |"
            for component in mass_inventory.get("components", [])
        ],
        "- Les estimations de structure et de winglets ne constituent pas une validation "
        "physique; le statut « provisoire » interdit de conclure à l'accessibilité réelle du CG.",
        "",
        "## Sensibilité",
        "",
        "| Perturbation | Autonomie (min) | Δ autonomie | V endurance (m/s) | Δ V | Marge statique (% CMA) |",
        "|---|---:|---:|---:|---:|---:|",
        f"| Référence | {sensitivity['baseline']['endurance_min']:.2f} | — | "
        f"{sensitivity['baseline']['v_endurance_m_s']:.2f} | — | "
        f"{100 * sensitivity['baseline']['static_margin_mac']:.2f} |",
    ]
    for row in sensitivity["scenarios"]:
        lines.append(
            f"| {row['scenario']} | {row['endurance_min']:.2f} | "
            f"{row['endurance_change_percent']:+.2f} % | "
            f"{row['v_endurance_m_s']:.2f} | {row['v_endurance_change_percent']:+.2f} % | "
            f"{100 * row['static_margin_mac']:.2f} |"
        )
    lines.extend(
        [
            "",
            "Les variations de CG ne modifient pas l'autonomie dans ce modèle sans gouvernes ni "
            "traînée de compensation; elles ne font que déplacer la marge statique.",
            "",
            "## Bilan",
            "",
            f"**Design {'fragile' if is_fragile else 'robuste dans les perturbations testées'}** : "
            + (
                "Cn_beta est sous le seuil d'alerte et les perturbations de masse/traînée produisent "
                "des variations d'autonomie significatives."
                if is_fragile
                else "les sensibilités testées restent contenues et Cn_beta dépasse le seuil d'alerte."
            ),
            "Cette conclusion est limitée au modèle VLM et aux estimations de traînée/masse décrites "
            "ci-dessus; elle ne remplace ni une validation physique du centrage, ni un essai en vol.",
            "",
        ]
    )
    return "\n".join(lines)


def _write_outputs(report: dict[str, Any], output_dir: Path) -> None:
    import matplotlib.pyplot as plt

    output_dir.mkdir(parents=True, exist_ok=True)
    (output_dir / "validation_report.json").write_text(
        json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    (output_dir / "validation_report.md").write_text(
        _markdown_report(report),
        encoding="utf-8",
    )
    with (output_dir / "polar.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=list(report["polar"][0]))
        writer.writeheader()
        writer.writerows(report["polar"])
    scenarios = report["sensitivity"]["scenarios"]
    fields = list(scenarios[0])
    baseline = report["sensitivity"]["baseline"]
    baseline_row = {
        "scenario": "référence",
        "parameter": "baseline",
        "perturbation_fraction": 0.0,
        "endurance_min": baseline["endurance_min"],
        "v_endurance_m_s": baseline["v_endurance_m_s"],
        "power_w": baseline["power_w"],
        "endurance_change_percent": 0.0,
        "v_endurance_change_percent": 0.0,
        "static_margin_mac": baseline["static_margin_mac"],
        "static_margin_change_percentage_points": 0.0,
    }
    with (output_dir / "sensitivity.csv").open("w", newline="", encoding="utf-8") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        writer.writerow(baseline_row)
        writer.writerows(scenarios)

    polar = report["polar"]
    fig, ax = plt.subplots(figsize=(7.5, 5.0))
    ax.plot([p["Cx"] for p in polar], [p["Cz"] for p in polar], color="#2540d9")
    ax.set_xlabel("Cx / CD")
    ax.set_ylabel("Cz / CL")
    ax.set_title("Polaire indépendante AeroSandbox")
    ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "polar.png", dpi=180)
    plt.close(fig)

    stability = report["stability"]
    cruise = report["cruise"]
    beta_curve = report["cn_beta_curve"]
    fig, axes = plt.subplots(1, 2, figsize=(10, 4.5))
    axes[0].plot(
        [p["alpha_deg"] for p in polar],
        [p["Cm"] for p in polar],
        color="#2540d9",
    )
    axes[0].axhline(0.0, color="#9aa7b4", linestyle="--", linewidth=1)
    axes[0].scatter([cruise["alpha_deg"]], [0.0], color="#0e8f7e", zorder=5, label="Trim")
    axes[0].legend(loc="best", frameon=False)
    axes[0].set(xlabel="Alpha (deg)", ylabel="Cm (au CG de trim)", title="Cm selon alpha (au CG de trim)")
    axes[1].plot(
        [p["beta_deg"] for p in beta_curve],
        [p["Cn"] for p in beta_curve],
        color="#0e8f7e",
    )
    axes[1].set(xlabel="Beta (deg)", ylabel="Cn", title="Cn selon beta")
    fig.suptitle(
        f"Cm_alpha={stability['cm_alpha_per_rad']:.4g}/rad (SM={100 * stability['static_margin_mac']:.1f} % CMA) · "
        f"Cn_beta={stability['cn_beta_per_rad']:.4g}/rad"
    )
    for ax in axes:
        ax.grid(alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_dir / "moments.png", dpi=180)
    plt.close(fig)


def main(argv: list[str] | None = None) -> int:
    """Run the independent VLM validation and write the SI report."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--run-dir", type=Path, required=True)
    parser.add_argument("--criterion", choices=("endurance", "vmax"), default="endurance")
    parser.add_argument("--output-dir", type=Path)
    parser.add_argument("--mass-breakdown", type=Path)
    args = parser.parse_args(argv)
    job, x, mass_kg, vstall_ms = _select_design(args.run_dir, args.criterion)
    breakdown = json.loads(args.mass_breakdown.read_text(encoding="utf-8")) if args.mass_breakdown else None
    report = validate_design(x, job, mass_kg, breakdown)
    report["sensitivity"] = sensitivity_analysis(x, job, mass_kg, vstall_ms, report)
    report["source"] = {
        "run_dir": str(args.run_dir),
        "criterion": args.criterion,
        "selected_design_variables": dict(zip(keys_for(job.param_mode), map(float, x))),
    }
    output_dir = args.output_dir or args.run_dir / "independent_validation"
    _write_outputs(report, output_dir)
    print(json.dumps({key: value for key, value in report.items() if key != "polar"}, indent=2, ensure_ascii=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
