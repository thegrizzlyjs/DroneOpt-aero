"""Comprehensive scientific audit, twin-fin, tail, propeller-on-tail, and jet physics/3D/CFD tests."""

from __future__ import annotations

from pathlib import Path
from typing import Literal

import aerosandbox as asb
import numpy as np
import pandas as pd
import pytest

from droneopt.aero import (
    directional_stability_vlm,
    fin_profile_cd0,
    isa,
    isa_speed_of_sound,
    jet_nacelle_cd0,
    prandtl_glauert_factor,
    profile_cd0,
    propeller_momentum_performance,
    tail_profile_cd0,
    vlm_trim,
)
from droneopt.config import (
    OBJECTIVES,
    Algo,
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    PropellerConfig,
    PropulsionConfig,
    Resolution,
    TailConfig,
    WingDesign,
    decode,
    default_vector,
)
from droneopt.evaluate import evaluate_design, vmax_estimate
from droneopt.geometry import build_airplane, planform
from droneopt.geometry_3d import (
    build_airplane_3d_with_fins,
    build_fast_aircraft_preview_mesh,
    build_jet_preview_mesh,
    build_propeller_3d_assembly,
    build_tail_preview_mesh,
    export_cad_step_assembly,
    generate_su2_mesh_with_fins,
    validate_mesh,
)
from droneopt.optimizer import run_job
from droneopt.selection import PRESETS, goodness, rank_designs
from droneopt.structure import compute_mass_and_cg, structure_mass


def _sample_wing() -> WingDesign:
    """Return a balanced swept flying wing planform for propulsion and 3D validation tests."""
    return WingDesign(
        span=1.40,
        chords=np.array([0.36, 0.30, 0.24, 0.19, 0.14]),
        sweeps=np.array([22.0, 22.0, 22.0, 22.0]),
        twists=np.array([0.0, -0.8, -1.6, -2.5, -3.5]),
        camber=0.018,
        reflex=0.012,
    )


def _sample_prop() -> PropellerConfig:
    """Return an enabled pusher propeller configuration."""
    return PropellerConfig(
        enabled=True,
        diameter_m=0.22,
        pitch_m=0.14,
        num_blades=2,
        hub_diameter_m=0.032,
        spinner_length_m=0.030,
        x_clearance_m=0.035,
        z_offset_m=0.0,
        prop_mass_kg=0.020,
        motor_mass_kg=0.085,
        esc_mass_kg=0.035,
    )


def _sample_tail(style: Literal["cone", "boom_pod"] = "cone", *, mount_fins_on_tail: bool = False) -> TailConfig:
    """Return an enabled rear tail configuration."""
    return TailConfig(
        enabled=True,
        style=style,
        length_m=0.26,
        root_diameter_m=0.068,
        tip_diameter_m=0.036,
        z_offset_m=0.008,
        wall_thickness_m=0.0018,
        boom_diameter_m=0.028,
        pod_length_fraction=0.35,
        root_overlap_m=0.025,
        mount_fins_on_tail=mount_fins_on_tail,
    )


def _sample_jet(subtype: Literal["micro_turbine", "edf"] = "micro_turbine") -> JetConfig:
    """Return an enabled dorsal jet or EDF propulsion configuration."""
    return JetConfig(
        enabled=True,
        subtype=subtype,
        thrust_static_n=28.0 if subtype == "micro_turbine" else 16.0,
        exhaust_diameter_m=0.056 if subtype == "micro_turbine" else 0.068,
        inlet_diameter_m=0.066 if subtype == "micro_turbine" else 0.072,
        nacelle_length_m=0.18,
        tsfc_kg_per_ns=3.5e-5,
        fuel_mass_kg=0.32 if subtype == "micro_turbine" else 0.0,
        edf_efficiency=0.70,
        dry_mass_kg=0.38 if subtype == "micro_turbine" else 0.24,
        x_offset_m=0.01,
        z_offset_m=0.042,
        thrust_tilt_deg=0.0,
    )


# --------------------------------------------------------------------------- #
# 1. Twin-Fin & Single/Central Fin 3D + Aerodynamics
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("layout", ["single", "central", "twin"])
def test_fin_layouts_3d_watertight_and_symmetric(layout: Literal["single", "central", "twin"]) -> None:
    """All FinConfig layouts (single, central, twin with y_offset_m & tip_chord_m) yield 1 watertight solid."""
    wing = _sample_wing()
    fin_cfg = FinConfig(
        enabled=True,
        layout=layout,
        span_fraction=0.45,
        y_offset_m=0.28 if layout == "twin" else None,
        height_m=0.14,
        root_chord_m=0.16,
        tip_chord_m=0.075,
        sweep_deg=24.0,
        cant_deg=14.0 if layout == "twin" else 0.0,
        airfoil_name="NACA0009",
    )
    mesh = build_airplane_3d_with_fins(
        wing,
        fin_cfg,
        n_airfoil_points=36,
        mesh_size_min=0.004,
        mesh_size_max=0.035,
    )
    rep = validate_mesh(mesh)
    assert rep["is_all_triangles"] is True
    assert rep["is_manifold"] is True
    assert rep["n_open_edges"] == 0
    assert rep["n_isolated_points"] == 0
    assert rep["n_connected_components"] == 1
    assert rep["volume"] > 0.0

    ymin, ymax = rep["bounds"][2], rep["bounds"][3]
    assert abs(ymin + ymax) < 0.01


def test_twin_fin_aero_volume_cd0_cnb_and_mass_scaling() -> None:
    """Twin fins with explicit y_offset_m produce positive Cn_beta, exact Vv metric, and 2x fin mass."""
    wing = _sample_wing()
    mission = Mission(v_cruise=24.0, altitude_m=100.0)
    plan = planform(wing)

    fin_single = FinConfig(
        enabled=True,
        layout="single",
        height_m=0.14,
        root_chord_m=0.15,
        tip_chord_m=0.08,
        x_offset_fraction=0.70,
        cnb_min=0.01,
    )
    fin_twin = FinConfig(
        enabled=True,
        layout="twin",
        y_offset_m=0.25,
        height_m=0.14,
        root_chord_m=0.15,
        tip_chord_m=0.08,
        x_offset_fraction=0.70,
        cant_deg=10.0,
        cnb_min=0.01,
    )

    cd0_s = float(fin_profile_cd0(plan, mission, [mission.v_cruise], fin_single)[0])
    cd0_t = float(fin_profile_cd0(plan, mission, [mission.v_cruise], fin_twin)[0])
    assert cd0_s > 0.0
    assert cd0_t > 1.8 * cd0_s

    ap_twin, _, _ = build_airplane(default_vector("smooth"), mission, "smooth", fins=fin_twin)
    res_dir = directional_stability_vlm(ap_twin, mission, Resolution(8, 5), alpha_deg=2.5)
    assert res_dir["Cn_beta"] > 0.015
    assert np.isfinite(res_dir["Cl_beta"])

    job = JobConfig(mission=mission, fins=fin_twin, resolution=Resolution(8, 5))
    res = evaluate_design(job.start(), job)
    assert res["valid"] is True
    plan_job = planform(decode(job.start(), job.param_mode))
    expected_vv = fin_twin.tail_volume_coefficient(plan_job, res["x_cg_m"])
    assert res["tail_volume_v"] == pytest.approx(expected_vv, rel=1e-9)
    assert res["Vv"] == pytest.approx(expected_vv, rel=1e-9)
    assert res["Vv"] > 0.0

    # Twin fin mass must equal 2x single fin mass
    mb_single = compute_mass_and_cg(wing, mission=mission, fin_config=fin_single)
    mb_twin = compute_mass_and_cg(wing, mission=mission, fin_config=fin_twin)
    assert mb_twin.fin_mass == pytest.approx(2.0 * mb_single.fin_mass, rel=1e-9)


# --------------------------------------------------------------------------- #
# 2. Tail + Propeller-on-Tail vs Tail + Jet 3D Geometry & CFD SU2 Meshes
# --------------------------------------------------------------------------- #


@pytest.mark.parametrize("tail_style", ["cone", "boom_pod"])
@pytest.mark.parametrize("prop_mode", ["propeller", "jet"])
def test_tail_and_propulsion_preview_meshes_watertight(
    tail_style: Literal["cone", "boom_pod"],
    prop_mode: str,
) -> None:
    """Fast preview meshes for tail, jet nacelle, and combined aircraft are closed and mutually exclusive."""
    wing = _sample_wing()
    tail_cfg = _sample_tail(style=tail_style, mount_fins_on_tail=(prop_mode == "propeller"))
    prop_cfg = _sample_prop() if prop_mode == "propeller" else PropellerConfig(enabled=False)
    jet_cfg = _sample_jet("micro_turbine") if prop_mode == "jet" else JetConfig(enabled=False)
    fins_cfg = FinConfig(enabled=True, layout="single", height_m=0.14, root_chord_m=0.15)

    tail_rep = validate_mesh(build_tail_preview_mesh(tail_cfg, x_te_root=0.36))
    assert tail_rep["is_manifold"] is True
    assert tail_rep["n_open_edges"] == 0
    assert tail_rep["n_connected_components"] == 1
    assert tail_rep["volume"] > 0.0

    if prop_mode == "jet":
        jet_rep = validate_mesh(build_jet_preview_mesh(jet_cfg, x_te_root=0.36, tail=tail_cfg))
        assert jet_rep["is_manifold"] is True
        assert jet_rep["n_open_edges"] == 0
        assert jet_rep["n_connected_components"] == 1
        assert jet_rep["volume"] > 0.0

    combined = build_fast_aircraft_preview_mesh(
        wing,
        fins=fins_cfg,
        tail=tail_cfg,
        propeller=prop_cfg,
        jet=jet_cfg,
        n_airfoil_points=20,
    )
    assert combined.n_cells > 0
    assert np.all(np.isfinite(combined.points))
    # Jet mode must not draw propeller blades sticking out horizontally to ±R_prop
    if prop_mode == "jet":
        assert combined.bounds[1] >= 0.36 + tail_cfg.length_m - 0.05


def test_occ_fused_tail_propeller_vs_tail_jet_watertight_and_step(tmp_path: Path) -> None:
    """OCC B-Rep assemblies fuse wing + tail (+ fins + jet) into 1 watertight manifold & export valid STEP."""
    wing = _sample_wing()
    tail_cone = _sample_tail("cone", mount_fins_on_tail=True)
    fins_single = FinConfig(enabled=True, layout="single", height_m=0.13, root_chord_m=0.14)
    prop_cfg = _sample_prop()

    # Case A: Tail + Tail-mounted Fin + Propeller at rear of tail
    stl_prop = tmp_path / "tail_prop.stl"
    fused_prop = build_airplane_3d_with_fins(
        wing,
        fins_single,
        stl_prop,
        tail=tail_cone,
        n_airfoil_points=32,
        mesh_size_min=0.004,
        mesh_size_max=0.035,
    )
    rep_prop = validate_mesh(fused_prop)
    assert rep_prop["is_manifold"] is True
    assert rep_prop["n_open_edges"] == 0
    assert rep_prop["n_connected_components"] == 1
    assert rep_prop["bounds"][1] >= 0.36 + tail_cone.length_m - 0.01

    prop_mesh = build_propeller_3d_assembly(
        prop_cfg,
        wing_geom=wing,
        tail=tail_cone,
        n_radial_stations=6,
        n_airfoil_points=24,
        mesh_size_min=0.0015,
        mesh_size_max=0.012,
    )
    prop_rep = validate_mesh(prop_mesh)
    assert prop_rep["is_manifold"] is True
    assert prop_rep["n_open_edges"] == 0
    expected_x_prop = 0.36 + tail_cone.length_m + prop_cfg.x_clearance_m
    assert prop_rep["bounds"][0] > 0.36 + tail_cone.length_m - 0.05
    assert abs(0.5 * (prop_rep["bounds"][4] + prop_rep["bounds"][5]) - tail_cone.z_offset_m) < 0.02
    assert prop_rep["bounds"][1] > expected_x_prop

    # Case B: Boom-Pod Tail + Twin Fins + Dorsal Jet Nacelle (no propeller blades)
    tail_boom = _sample_tail("boom_pod", mount_fins_on_tail=False)
    fins_twin = FinConfig(enabled=True, layout="twin", y_offset_m=0.28, height_m=0.13, root_chord_m=0.15)
    jet_cfg = _sample_jet("micro_turbine")
    stl_jet = tmp_path / "tail_jet.stl"
    fused_jet = build_airplane_3d_with_fins(
        wing,
        fins_twin,
        stl_jet,
        tail=tail_boom,
        jet=jet_cfg,
        n_airfoil_points=32,
        mesh_size_min=0.004,
        mesh_size_max=0.035,
    )
    rep_jet = validate_mesh(fused_jet)
    assert rep_jet["is_manifold"] is True
    assert rep_jet["n_open_edges"] == 0
    assert rep_jet["n_connected_components"] == 1
    assert rep_jet["volume"] > 0.0

    step_jet = tmp_path / "tail_jet.step"
    export_cad_step_assembly(
        wing,
        step_jet,
        fins=fins_twin,
        tail=tail_boom,
        jet=jet_cfg,
        propeller=prop_cfg,  # Jet active must suppress propeller blades
        n_airfoil_points=28,
    )
    assert step_jet.exists() and step_jet.stat().st_size > 1000


def test_su2_actdisk_rim_never_dropped_and_tail_jet_su2_clean(tmp_path: Path) -> None:
    """SU2 mesh with tilted propeller on tail keeps actdisk_rim marker; tail+jet SU2 mesh is valid."""
    wing = _sample_wing()
    tail_cone = _sample_tail("cone", mount_fins_on_tail=True)
    fins_single = FinConfig(enabled=True, layout="single", height_m=0.12, root_chord_m=0.14)
    prop_tilted = PropellerConfig(
        enabled=True,
        diameter_m=0.22,
        pitch_m=0.14,
        num_blades=2,
        x_clearance_m=0.035,
        z_offset_m=0.005,
        thrust_tilt_deg=5.0,
    )

    res_prop = generate_su2_mesh_with_fins(
        tmp_path / "prop_tail.stl",
        tmp_path / "prop_tail.su2",
        mesh_size_farfield=3.5,
        mesh_size_wall=0.035,
        wing_geom=wing,
        fin_config=fins_single,
        tail=tail_cone,
        propeller=prop_tilted,
        farfield_radius=6.0,
        n_airfoil_points=28,
    )
    assert res_prop["neg_tets"] == 0
    assert res_prop["zero_tets"] == 0
    assert res_prop["bad_faces"] == 0
    markers_p = res_prop["markers"]
    assert markers_p.get("WALL", 0) > 0
    assert markers_p.get("FARFIELD", 0) > 0
    assert markers_p.get("actdisk_inlet", 0) > 0
    assert markers_p.get("actdisk_outlet", 0) > 0
    assert markers_p.get("actdisk_rim", 0) > 0

    jet_cfg = _sample_jet("edf")
    res_jet = generate_su2_mesh_with_fins(
        tmp_path / "jet_tail.stl",
        tmp_path / "jet_tail.su2",
        mesh_size_farfield=3.5,
        mesh_size_wall=0.035,
        wing_geom=wing,
        fin_config=fins_single,
        tail=tail_cone,
        jet=jet_cfg,
        farfield_radius=6.0,
        n_airfoil_points=28,
    )
    assert res_jet["neg_tets"] == 0
    assert res_jet["zero_tets"] == 0
    assert res_jet["bad_faces"] == 0
    assert res_jet["markers"].get("WALL", 0) > 0
    assert res_jet["markers"].get("FARFIELD", 0) > 0
    assert "actdisk_inlet" not in res_jet["markers"]


# --------------------------------------------------------------------------- #
# 3. Mass, CG, Steiner Inertia Tensor & Static Margin
# --------------------------------------------------------------------------- #


def test_mass_cg_steiner_inertia_with_tail_prop_and_jet() -> None:
    """Exact Huygens-Steiner inertia transfer and aft CG shift for tail, prop-on-tail, and jet."""
    wing = _sample_wing()
    pf = planform(wing)
    mission = Mission()
    fins = FinConfig(enabled=True, layout="twin", y_offset_m=0.25, height_m=0.14, root_chord_m=0.15)
    tail = _sample_tail("cone")
    prop = _sample_prop()
    jet = _sample_jet("micro_turbine")

    base = compute_mass_and_cg(wing, mission=mission, fin_config=fins)
    with_tail_prop = compute_mass_and_cg(wing, mission=mission, fin_config=fins, tail=tail, propeller=prop)
    assert with_tail_prop.tail_mass > 0.0
    assert with_tail_prop.x_cg > base.x_cg
    assert with_tail_prop.x_prop_m == pytest.approx(0.36 + tail.length_m + prop.x_clearance_m, rel=1e-9)
    assert with_tail_prop.z_prop_m == pytest.approx(tail.z_offset_m + prop.z_offset_m, rel=1e-9)
    assert with_tail_prop.i_yy > base.i_yy
    assert with_tail_prop.i_zz > base.i_zz

    # Manual Huygens-Steiner check on tail-only addition relative to base
    with_tail_only = compute_mass_and_cg(wing, mission=mission, fin_config=fins, tail=tail)
    t_props = tail.mass_properties(pf)
    m_tot = base.total_mass + t_props["mass_kg"]
    assert with_tail_only.total_mass == pytest.approx(m_tot, rel=1e-12)
    dx_b = base.x_cg - with_tail_only.x_cg
    dz_b = base.z_cg - with_tail_only.z_cg
    dx_t = t_props["x_cg_m"] - with_tail_only.x_cg
    dz_t = t_props["z_cg_m"] - with_tail_only.z_cg
    expected_iyy = (
        base.i_yy
        + base.total_mass * (dx_b**2 + dz_b**2)
        + t_props["Iyy_cg_kg_m2"]
        + t_props["mass_kg"] * (dx_t**2 + dz_t**2)
    )
    assert with_tail_only.i_yy == pytest.approx(expected_iyy, rel=1e-9)

    with_jet = compute_mass_and_cg(wing, mission=mission, fin_config=fins, tail=tail, jet=jet)
    assert with_jet.jet_mass == pytest.approx(jet.dry_mass_kg, rel=1e-9)
    assert with_jet.fuel_mass == pytest.approx(jet.fuel_mass_kg, rel=1e-9)
    assert with_jet.total_mass == pytest.approx(
        with_tail_only.total_mass + jet.dry_mass_kg + jet.fuel_mass_kg, rel=1e-9
    )


# --------------------------------------------------------------------------- #
# 4. Tail/Jet CD0, Froude Momentum, Jet Lapse & Breguet/EDF Endurance
# --------------------------------------------------------------------------- #


def test_tail_and_jet_nacelle_cd0_hoerner_raymer() -> None:
    """Tail (Q=1.0) and jet nacelle (Q=1.25) CD0 add cleanly into profile_cd0."""
    wing = _sample_wing()
    plan = planform(wing)
    mission = Mission(v_cruise=32.0, altitude_m=500.0)
    tail = _sample_tail("cone")
    jet = _sample_jet("micro_turbine")

    cd0_base = float(profile_cd0(plan, mission, [mission.v_cruise])[0])
    cd0_tail = float(tail_profile_cd0(plan, mission, [mission.v_cruise], tail)[0])
    cd0_jet = float(jet_nacelle_cd0(plan, mission, [mission.v_cruise], jet)[0])
    cd0_total = float(profile_cd0(plan, mission, [mission.v_cruise], tail=tail, jet=jet)[0])

    assert cd0_tail > 0.0
    assert cd0_jet > 0.0
    assert cd0_total == pytest.approx(cd0_base + cd0_tail + cd0_jet, rel=1e-12)


def test_propeller_momentum_froude_limits() -> None:
    """Froude actuator disk obeys static hover limit, zero-thrust limit, and v_inf/(v_inf+v_i)."""
    prop = _sample_prop()
    rho = 1.225
    a_disk = prop.disk_area_m2()

    # Static hover limit (V_inf = 0)
    static = propeller_momentum_performance(prop, thrust_n=10.0, v_inf_ms=0.0, rho_air=rho)
    vi_static_ref = np.sqrt(10.0 / (2.0 * rho * a_disk))
    assert static["induced_velocity_ms"] == pytest.approx(vi_static_ref, rel=1e-9)
    assert static["ideal_efficiency"] == pytest.approx(0.0, abs=1e-12)
    assert static["ideal_power_w"] == pytest.approx(10.0 * vi_static_ref, rel=1e-9)
    assert static["shaft_power_w"] > static["ideal_power_w"]

    # Zero-thrust limit
    zero_t = propeller_momentum_performance(prop, thrust_n=0.0, v_inf_ms=22.0, rho_air=rho)
    assert zero_t["induced_velocity_ms"] == pytest.approx(0.0, abs=1e-12)
    assert zero_t["ideal_efficiency"] == pytest.approx(1.0, rel=1e-12)

    # Cruise point
    cruise = propeller_momentum_performance(prop, thrust_n=4.5, v_inf_ms=22.0, rho_air=rho)
    assert 0.5 < cruise["ideal_efficiency"] < 1.0
    assert cruise["ideal_efficiency"] == pytest.approx(22.0 / (22.0 + cruise["induced_velocity_ms"]), rel=1e-9)
    assert cruise["slipstream_velocity_ms"] == pytest.approx(22.0 + 2.0 * cruise["induced_velocity_ms"], rel=1e-9)


def test_jet_ram_drag_lapse_and_turbine_vs_edf_evaluation() -> None:
    """Jet ram drag reduces net thrust linearly with V; micro-turbine & EDF endurance match physics."""
    wing = _sample_wing()
    mission_jet = Mission(v_cruise=45.0, altitude_m=1500.0, endurance_speed_mode="fixed")
    tail = _sample_tail("cone")

    jet_turb = _sample_jet("micro_turbine")
    rho_alt, _ = isa(mission_jet.altitude_m)
    t_static_sl = jet_turb.available_thrust_n(0.0, 1.225)
    t_static_alt = jet_turb.available_thrust_n(0.0, rho_alt)
    t_cruise_alt = jet_turb.available_thrust_n(45.0, rho_alt)
    ram = jet_turb.ram_drag_n(45.0, rho_alt)
    assert t_static_sl == pytest.approx(jet_turb.thrust_static_n, rel=1e-6)
    assert t_static_alt < t_static_sl
    assert t_cruise_alt == pytest.approx(t_static_alt - ram, rel=1e-9)

    job_turb = JobConfig(
        mission=mission_jet,
        tail=tail,
        fins=FinConfig(enabled=True, layout="twin", y_offset_m=0.25),
        jet=jet_turb,
        propulsion=PropulsionConfig(mode="jet", propeller=PropellerConfig(enabled=False), jet=jet_turb),
        resolution=Resolution(8, 5),
    )
    res_turb = evaluate_design(job_turb.start(), job_turb)
    assert res_turb["valid"] is True
    assert res_turb["jet_mass_kg"] == pytest.approx(jet_turb.dry_mass_kg, rel=1e-9)
    assert res_turb["fuel_mass_kg"] == pytest.approx(jet_turb.fuel_mass_kg, rel=1e-9)
    assert res_turb["tail_mass_kg"] > 0.0
    expected_mdot = jet_turb.tsfc_kg_per_ns * res_turb["drag_N"]
    expected_end_min = jet_turb.fuel_mass_kg / (expected_mdot * 60.0)
    assert res_turb["endurance_min"] == pytest.approx(expected_end_min, rel=1e-6)
    assert res_turb["vmax_ms"] > mission_jet.v_cruise

    # EDF electric battery endurance
    jet_edf = _sample_jet("edf")
    job_edf = JobConfig(
        mission=Mission(
            v_cruise=32.0, altitude_m=300.0, battery_wh=140.0, battery_usable=0.85, endurance_speed_mode="fixed"
        ),
        tail=tail,
        fins=FinConfig(enabled=True, layout="single"),
        jet=jet_edf,
        propulsion=PropulsionConfig(mode="jet", propeller=PropellerConfig(enabled=False), jet=jet_edf),
        resolution=Resolution(8, 5),
    )
    res_edf = evaluate_design(job_edf.start(), job_edf)
    assert res_edf["valid"] is True
    assert res_edf["fuel_mass_kg"] == 0.0
    expected_p = res_edf["drag_N"] * 32.0 / jet_edf.edf_efficiency + job_edf.mission.p_avionics_w
    assert res_edf["power_W"] == pytest.approx(expected_p, rel=1e-6)

    plan = planform(wing)
    vmax_j = vmax_estimate(plan, mission_jet, res_turb["mass_kg"] * 9.81, 0.04, 0.0, tail=tail, jet=jet_turb)
    assert vmax_j > mission_jet.v_cruise


# --------------------------------------------------------------------------- #
# 5. Compressibility (M > 0.3), Beam Mechanics, VLM Guardrails & Selection
# --------------------------------------------------------------------------- #


def test_prandtl_glauert_compressibility_above_mach_03() -> None:
    """Prandtl-Glauert beta=1 for M<=0.3 and beta=sqrt(1-M^2) scales profile CD0 & VLM trim for M>0.3."""
    assert prandtl_glauert_factor(0.15) == 1.0
    assert prandtl_glauert_factor(0.30) == 1.0
    assert prandtl_glauert_factor(0.60) == pytest.approx(0.80, rel=1e-9)

    wing = _sample_wing()
    plan = planform(wing)
    m_lo = Mission(v_cruise=40.0, altitude_m=0.0)
    v_high = 0.60 * isa_speed_of_sound(0.0)
    m_hi = Mission(v_cruise=v_high, altitude_m=0.0)

    ap, _, _ = build_airplane(default_vector("smooth"), m_lo, "smooth")
    trim_lo = vlm_trim(ap, m_lo, Resolution(8, 5), CL_req=0.25)
    trim_hi = vlm_trim(ap, m_hi, Resolution(8, 5), CL_req=0.25)
    assert trim_lo["beta_pg"] == pytest.approx(1.0, rel=1e-9)
    assert trim_hi["beta_pg"] == pytest.approx(0.80, rel=1e-6)
    assert trim_hi["CLa"] == pytest.approx(trim_lo["CLa"] / 0.80, rel=1e-3)

    # Profile CD0 with extra_cda scales by 1/beta above M=0.3
    m_extra = Mission(v_cruise=v_high, altitude_m=0.0, extra_cda_m2=0.02, excess_drag=1.0)
    cd0_extra_sub = float(profile_cd0(plan, m_extra, [40.0])[0])
    cd0_extra_comp = float(profile_cd0(plan, m_extra, [v_high])[0])
    assert cd0_extra_comp > cd0_extra_sub


def test_structure_beam_shear_moment_deflection_analytical() -> None:
    """Cantilever elliptic load distribution satisfies analytical root shear, moment, and positive EB deflection."""
    wing = WingDesign(
        span=1.60,
        chords=np.full(5, 0.30),
        sweeps=np.zeros(4),
        twists=np.zeros(5),
        camber=0.015,
        reflex=0.010,
    )
    pf = planform(wing)
    mission = Mission()
    mass_kg = 3.0
    st = structure_mass(pf, mission, mass_kg)

    h = 0.5 * wing.span
    l_half_expected = 0.5 * mission.ultimate_load_factor * mass_kg * mission.g * (1.0 - mission.relief_factor)
    # Elliptic load centroid on [0, h] is y_bar = 4*h / (3*pi)
    m_root_expected = l_half_expected * (4.0 * h / (3.0 * np.pi))
    assert st["root_shear_N"] == pytest.approx(l_half_expected, rel=2e-3)
    assert st["root_moment_Nm"] == pytest.approx(m_root_expected, rel=3e-3)
    assert st["tip_deflection_m"] > 0.0
    assert st["tip_deflection_ratio"] == pytest.approx(st["tip_deflection_m"] / h, rel=1e-9)
    assert st["max_spar_stress_pa"] <= mission.cap_sigma_pa * 1.001


def test_vlm_guardrails_and_centered_diff_trim() -> None:
    """VLM rejects degenerate zero-span panels, and centered-diff trim satisfies Cm_alpha = -CLa * SM."""
    bad_wing = asb.Wing(
        name="degenerate",
        xsecs=[
            asb.WingXSec(xyz_le=[0.0, 0.0, 0.0], chord=0.2, airfoil=asb.Airfoil("naca0012")),
            asb.WingXSec(xyz_le=[0.0, 0.0, 0.0], chord=0.2, airfoil=asb.Airfoil("naca0012")),
        ],
    )
    # Supply references so AeroSandbox need not normalize a zero-span section.
    bad_ap = asb.Airplane(name="bad", wings=[bad_wing], s_ref=0.2, c_ref=0.2, b_ref=1.0)
    with pytest.raises(ValueError, match="sections confondues"):
        vlm_trim(bad_ap, Mission(), Resolution(6, 4), CL_req=0.3)

    mission = Mission(v_cruise=22.0)
    ap, _, _ = build_airplane(default_vector("smooth"), mission, "smooth")
    tr = vlm_trim(ap, mission, Resolution(10, 6), CL_req=0.28, centered_diff=True, delta_alpha_deg=0.8)
    assert abs(tr["cm_trim"]) < 1e-8
    assert tr["cm_alpha_cg"] == pytest.approx(-tr["CLa"] * tr["static_margin"], rel=1e-9)
    assert tr["x_np"] == pytest.approx(tr["x_cg"] + tr["static_margin"] * tr["c_ref"], rel=1e-9)


def test_optimizer_in_process_and_selection_four_profiles(tmp_path: Path) -> None:
    """Optimizer runs cleanly in-process with n_workers=1 and all 4 selection profiles isolate optimum candidates."""
    job = JobConfig(
        resolution=Resolution(6, 4),
        algo=Algo(pop_size=10, n_gen=2, seed=7, n_workers=1),
    )
    outdir = tmp_path / "opt_inproc"
    run_job(job, outdir)
    assert (outdir / "history.csv").exists()
    assert (outdir / "progress.json").exists()
    df_all = pd.read_csv(outdir / "history.csv")
    assert len(df_all) >= 10
    assert df_all["valid"].astype(bool).any()

    # Deterministic 4-profile consistency + strict feasibility/NaN guardrails test
    objs = ["endurance", "finesse", "stability", "vmax", "vstall", "mass"]
    rows = pd.DataFrame(
        [
            {
                "name": "endurance_champ",
                "endurance_min": 95.0,
                "finesse": 19.0,
                "static_margin_pct": 8.0,
                "vmax_ms": 28.0,
                "vstall_ms": 9.5,
                "mass_kg": 1.8,
                "valid": True,
                "feasible": True,
                "gmax": -0.1,
            },
            {
                "name": "speed_champ",
                "endurance_min": 38.0,
                "finesse": 12.0,
                "static_margin_pct": 7.5,
                "vmax_ms": 52.0,
                "vstall_ms": 11.0,
                "mass_kg": 2.2,
                "valid": True,
                "feasible": True,
                "gmax": -0.1,
            },
            {
                "name": "docile_champ",
                "endurance_min": 45.0,
                "finesse": 14.0,
                "static_margin_pct": 15.0,
                "vmax_ms": 27.0,
                "vstall_ms": 6.5,
                "mass_kg": 2.0,
                "valid": True,
                "feasible": True,
                "gmax": -0.1,
            },
            {
                "name": "balanced_mid",
                "endurance_min": 78.0,
                "finesse": 17.5,
                "static_margin_pct": 11.5,
                "vmax_ms": 42.0,
                "vstall_ms": 7.8,
                "mass_kg": 1.9,
                "valid": True,
                "feasible": True,
                "gmax": -0.1,
            },
            {
                "name": "infeasible_super",
                "endurance_min": 150.0,
                "finesse": 25.0,
                "static_margin_pct": 20.0,
                "vmax_ms": 80.0,
                "vstall_ms": 5.0,
                "mass_kg": 1.0,
                "valid": True,
                "feasible": False,
                "gmax": 0.4,
            },
            {
                "name": "nan_broken",
                "endurance_min": np.nan,
                "finesse": 18.0,
                "static_margin_pct": 10.0,
                "vmax_ms": 30.0,
                "vstall_ms": 9.0,
                "mass_kg": 2.0,
                "valid": True,
                "feasible": True,
                "gmax": -0.1,
            },
        ]
    )

    g_norm = goodness(rows, objs, ref_mask=rows["feasible"].to_numpy())
    assert g_norm.shape == (len(rows), len(objs))
    assert np.all(np.isfinite(g_norm))

    expected_winners = {
        "Équilibré": "balanced_mid",
        "Endurance": "endurance_champ",
        "Vitesse": "speed_champ",
        "Docile (pilotage facile)": "docile_champ",
    }
    for preset_name, expected_winner in expected_winners.items():
        weights = {k: PRESETS[preset_name][k] for k in objs}
        ranked = rank_designs(rows, objs, weights)
        assert ranked.loc[0, "name"] == expected_winner
        # Infeasible & NaN candidates must always rank strictly behind all feasible candidates
        assert set(ranked.iloc[:4]["name"]) == {"endurance_champ", "speed_champ", "docile_champ", "balanced_mid"}
        assert ranked.loc[4, "name"] == "infeasible_super"
        assert ranked.loc[5, "name"] == "nan_broken"
        assert all(k in OBJECTIVES for k in objs)
