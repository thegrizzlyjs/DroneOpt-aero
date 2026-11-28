"""Physics non-regression sanity checks covering stability, aero, performance, structure, and inertia."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from droneopt.aero import isa, profile_cd0
from droneopt.config import (
    BatteryComponent,
    JobConfig,
    MassBreakdown,
    Resolution,
    decode,
    default_vector,
    planform,
)
from droneopt.evaluate import evaluate_design
from droneopt.structure import structure_mass
from droneopt.validation import sensitivity_analysis, validate_design


def _fast_job(*, endurance_speed_mode: str = "fixed") -> JobConfig:
    """Create a smooth JobConfig with light VLM resolution for fast deterministic checks."""
    job = JobConfig(param_mode="smooth", resolution=Resolution(spanwise=6, chordwise=4))
    job.mission.endurance_speed_mode = endurance_speed_mode
    return job


# --------------------------------------------------------------------------- #
# 1. Stabilité longitudinale et centrage
# --------------------------------------------------------------------------- #
def test_aft_cg_reduces_static_margin():
    """Shifting the CG aft reduces static margin linearly and weakens longitudinal stability."""
    job = _fast_job()
    x = default_vector("smooth")
    res = evaluate_design(x, job)
    assert res["valid"], res["error"]

    # Vérification analytique sur les dérivées VLM
    mac = float(res["mac_m"])
    x_np = float(res["x_np_m"])
    x_cg = float(res["x_cg_m"])
    cla = float(res["CLa_per_rad"])
    delta_cg = 0.05 * mac

    sm_base = (x_np - x_cg) / mac
    sm_fwd = (x_np - (x_cg - delta_cg)) / mac
    sm_aft = (x_np - (x_cg + delta_cg)) / mac
    assert sm_fwd > sm_base > sm_aft
    assert np.isclose(sm_aft - sm_base, -0.05, atol=1e-12)

    cm_alpha_base = -cla * sm_base
    cm_alpha_aft = -cla * sm_aft
    assert cm_alpha_aft > cm_alpha_base  # moins négatif = moins stable

    # Vérification bout-en-bout via la validation indépendante et l'analyse de sensibilité
    baseline = validate_design(x, job, mass_kg=float(res["mass_kg"]), alpha_step_deg=2.0)
    sens = sensitivity_analysis(
        x, job, mass_kg=float(res["mass_kg"]), vstall_ms=float(res["vstall_ms"]), baseline=baseline
    )
    by_label = {s["scenario"]: s for s in sens["scenarios"]}
    sm_sens_fwd = by_label["CG avant -5% CMA"]["static_margin_mac"]
    sm_sens_aft = by_label["CG arrière +5% CMA"]["static_margin_mac"]
    assert sm_sens_fwd > baseline["stability"]["static_margin_mac"] > sm_sens_aft
    assert np.isclose(
        by_label["CG avant -5% CMA"]["static_margin_change_percentage_points"], 5.0, atol=1e-9
    )
    assert np.isclose(
        by_label["CG arrière +5% CMA"]["static_margin_change_percentage_points"], -5.0, atol=1e-9
    )


def test_increasing_sweep_moves_neutral_point_aft():
    """Increasing leading-edge sweep shifts the aerodynamic neutral point aft."""
    job = _fast_job()
    x_low_sweep = default_vector("smooth")
    x_low_sweep[6] = 10.0
    x_low_sweep[7] = 10.0

    x_high_sweep = default_vector("smooth")
    x_high_sweep[6] = 35.0
    x_high_sweep[7] = 35.0

    r_low = evaluate_design(x_low_sweep, job)
    r_high = evaluate_design(x_high_sweep, job)
    assert r_low["valid"] and r_high["valid"]
    assert r_high["x_np_m"] > r_low["x_np_m"]


def test_increasing_reflex_increases_static_margin_and_shifts_trim_cg_forward():
    """Adding trailing-edge reflex raises Cm0, shifting trim CG forward and boosting static margin."""
    job = _fast_job()
    x_no_reflex = default_vector("smooth")
    x_no_reflex[10] = 0.0

    x_reflex = default_vector("smooth")
    x_reflex[10] = 2.5

    r0 = evaluate_design(x_no_reflex, job)
    r1 = evaluate_design(x_reflex, job)
    assert r0["valid"] and r1["valid"]
    assert r1["x_cg_m"] < r0["x_cg_m"]
    assert r1["static_margin_pct"] > r0["static_margin_pct"]


def test_aft_battery_shift_moves_physical_cg_aft():
    """Moving the battery aft shifts the physical CG aft proportionally to m_bat / m_total."""
    plan = planform(decode(default_vector("smooth"), "smooth"))

    mb_fwd = MassBreakdown(
        enabled=True,
        battery=BatteryComponent(mass_kg=0.70, x_m=0.08, x_min_m=0.08, x_max_m=0.08),
    )
    mb_aft = MassBreakdown(
        enabled=True,
        battery=BatteryComponent(mass_kg=0.70, x_m=0.22, x_min_m=0.22, x_max_m=0.22),
    )

    res_fwd = mb_fwd.solve_cg_alignment(
        trim_cg_x_m=0.20,
        mac_m=float(plan["mac"]),
        structure_mass_kg=0.50,
        structure_cg_m=(0.20, 0.0, 0.0),
    )
    res_aft = mb_aft.solve_cg_alignment(
        trim_cg_x_m=0.20,
        mac_m=float(plan["mac"]),
        structure_mass_kg=0.50,
        structure_cg_m=(0.20, 0.0, 0.0),
    )

    expected_shift = 0.70 * (0.22 - 0.08) / res_fwd.total_mass_kg
    assert res_aft.physical_cg_x_m > res_fwd.physical_cg_x_m
    assert np.isclose(res_aft.physical_cg_x_m - res_fwd.physical_cg_x_m, expected_shift, rtol=1e-9)


# --------------------------------------------------------------------------- #
# 2. Stabilité directionnelle (Cn_beta) et winglets
# --------------------------------------------------------------------------- #
def test_taller_winglets_increase_cnb_and_mass_monotonically():
    """Increasing winglet height monotonically raises Cn_beta and winglet mass."""
    x = default_vector("smooth")
    cnbs: list[float] = []
    masses: list[float] = []
    for height_m in (0.05, 0.09, 0.14):
        job = _fast_job()
        job.winglets.enabled = True
        job.winglets.height_m = height_m
        res = evaluate_design(x, job)
        assert res["valid"], res["error"]
        assert np.isfinite(res["cnb"])
        cnbs.append(float(res["cnb"]))
        masses.append(float(res["winglet_mass_kg"]))

    assert cnbs[0] < cnbs[1] < cnbs[2]
    assert masses[0] < masses[1] < masses[2]


def test_wing_sweep_increases_directional_stability():
    """Without winglets, a swept wing provides higher directional stability (Cn_beta) than an unswept wing."""
    job = _fast_job()
    x_unswept = default_vector("smooth")
    x_unswept[6] = 0.0
    x_unswept[7] = 0.0

    x_swept = default_vector("smooth")
    x_swept[6] = 35.0
    x_swept[7] = 35.0

    r_unswept = evaluate_design(x_unswept, job)
    r_swept = evaluate_design(x_swept, job)
    assert r_unswept["valid"] and r_swept["valid"]
    assert r_swept["cnb"] > r_unswept["cnb"]


# --------------------------------------------------------------------------- #
# 3. Aérodynamique, traînée et atmosphère ISA
# --------------------------------------------------------------------------- #
def test_isa_density_decreases_with_altitude_and_raises_stall_speed():
    """Air density drops with altitude, increasing true airspeed at stall."""
    rho_0, _ = isa(0.0)
    rho_1000, _ = isa(1000.0)
    rho_3000, _ = isa(3000.0)
    assert rho_0 > rho_1000 > rho_3000 > 0.0

    x = default_vector("smooth")
    job_sl = _fast_job()
    job_sl.mission.altitude_m = 0.0
    job_alt = _fast_job()
    job_alt.mission.altitude_m = 2000.0

    r_sl = evaluate_design(x, job_sl)
    r_alt = evaluate_design(x, job_alt)
    assert r_sl["valid"] and r_alt["valid"]
    assert r_alt["vstall_ms"] > r_sl["vstall_ms"]


def test_profile_drag_monotonicity():
    """CD0 drops with higher laminar fraction and rises with thickness or parasite area."""
    plan = planform(decode(default_vector("smooth"), "smooth"))

    m_turb = _fast_job().mission
    m_turb.laminar_fraction = 0.0
    m_lam = _fast_job().mission
    m_lam.laminar_fraction = 0.5
    assert profile_cd0(plan, m_lam, 16.0)[0] < profile_cd0(plan, m_turb, 16.0)[0]

    m_thin = _fast_job().mission
    m_thin.thickness_ratio = 0.08
    m_thick = _fast_job().mission
    m_thick.thickness_ratio = 0.16
    assert profile_cd0(plan, m_thin, 16.0)[0] < profile_cd0(plan, m_thick, 16.0)[0]

    m_clean = _fast_job().mission
    m_clean.extra_cda_m2 = 0.0
    m_dirty = _fast_job().mission
    m_dirty.extra_cda_m2 = 0.002
    assert profile_cd0(plan, m_clean, 16.0)[0] < profile_cd0(plan, m_dirty, 16.0)[0]


def test_higher_aspect_ratio_reduces_induced_drag():
    """Higher aspect ratio at comparable wing area reduces the induced-drag factor CDi / CL^2."""
    job = _fast_job()

    x_low_ar = default_vector("smooth")
    x_low_ar[0] = 1.3
    x_low_ar[1] = 0.44

    x_high_ar = default_vector("smooth")
    x_high_ar[0] = 2.1
    x_high_ar[1] = 0.27

    r_low = evaluate_design(x_low_ar, job)
    r_high = evaluate_design(x_high_ar, job)
    assert r_low["valid"] and r_high["valid"]
    assert r_high["aspect_ratio"] > r_low["aspect_ratio"]

    ki_low = r_low["CDi"] / r_low["CL_cruise"] ** 2
    ki_high = r_high["CDi"] / r_high["CL_cruise"] ** 2
    assert ki_high < ki_low


# --------------------------------------------------------------------------- #
# 4. Performances, masse, structure et inertie
# --------------------------------------------------------------------------- #
def test_higher_mass_increases_stall_speed_power_and_reduces_endurance():
    """Adding mass increases stall speed and cruise power while reducing flight endurance."""
    x = default_vector("smooth")
    job_light = _fast_job()
    job_light.mission.fixed_mass_kg = 1.0

    job_heavy = _fast_job()
    job_heavy.mission.fixed_mass_kg = 1.8

    r_light = evaluate_design(x, job_light)
    r_heavy = evaluate_design(x, job_heavy)
    assert r_light["valid"] and r_heavy["valid"]
    assert r_heavy["vstall_ms"] > r_light["vstall_ms"]
    assert r_heavy["power_W"] > r_light["power_W"]
    assert r_heavy["endurance_min"] < r_light["endurance_min"]


def test_endurance_scales_linearly_with_battery_energy():
    """Doubling available battery Wh at constant mass doubles endurance exactly."""
    x = default_vector("smooth")
    job_60 = _fast_job()
    job_60.mission.battery_wh = 60.0

    job_120 = _fast_job()
    job_120.mission.battery_wh = 120.0

    r60 = evaluate_design(x, job_60)
    r120 = evaluate_design(x, job_120)
    assert r60["valid"] and r120["valid"]
    assert np.isclose(r120["endurance_min"], 2.0 * r60["endurance_min"], rtol=1e-9)


def test_higher_propulsion_power_and_efficiency_increase_vmax():
    """Increasing max electric power or drivetrain efficiency strictly increases Vmax."""
    x = default_vector("smooth")
    job_base = _fast_job()
    r_base = evaluate_design(x, job_base)

    job_power = _fast_job()
    job_power.mission.p_max_elec_w = 350.0
    r_power = evaluate_design(x, job_power)

    job_eff = _fast_job()
    job_eff.mission.eta_total = 0.70
    r_eff = evaluate_design(x, job_eff)

    assert r_base["valid"] and r_power["valid"] and r_eff["valid"]
    assert r_power["vmax_ms"] > r_base["vmax_ms"]
    assert r_eff["vmax_ms"] > r_base["vmax_ms"]


def test_higher_load_factor_increases_root_moment_and_structural_mass():
    """Above minimum-gauge spar sizing, higher load factor raises moment, caps, and total mass."""
    x = default_vector("smooth")
    x[0] = 2.4
    plan = planform(decode(x, "smooth"))
    m_low = _fast_job().mission
    m_low.ultimate_load_factor = 3.0
    m_high = _fast_job().mission
    m_high.ultimate_load_factor = 12.0

    s_low = structure_mass(plan, m_low, total_mass_kg=6.0)
    s_high = structure_mass(plan, m_high, total_mass_kg=6.0)
    assert s_high["root_moment_Nm"] > s_low["root_moment_Nm"]
    assert s_high["caps"] > s_low["caps"]
    assert s_high["total"] > s_low["total"]


def test_moving_masses_outboard_increases_roll_and_yaw_inertia():
    """Moving symmetric servos outboard increases Ixx and Izz while leaving Iyy unchanged."""
    mb_in = MassBreakdown(enabled=True)
    mb_in.servos[0].y_m = -0.15
    mb_in.servos[1].y_m = 0.15

    mb_out = MassBreakdown(enabled=True)
    mb_out.servos[0].y_m = -0.45
    mb_out.servos[1].y_m = 0.45

    cg = (0.15, 0.0, 0.0)
    inertia_in = mb_in.compute_inertia(
        cg_m=cg, structure_mass_kg=0.5, structure_cg_m=(0.20, 0.0, 0.0)
    )
    inertia_out = mb_out.compute_inertia(
        cg_m=cg, structure_mass_kg=0.5, structure_cg_m=(0.20, 0.0, 0.0)
    )

    assert inertia_out.Ixx_kg_m2 > inertia_in.Ixx_kg_m2
    assert inertia_out.Izz_kg_m2 > inertia_in.Izz_kg_m2
    assert np.isclose(inertia_out.Iyy_kg_m2, inertia_in.Iyy_kg_m2, rtol=1e-12)
