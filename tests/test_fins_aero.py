"""Unit and VLM integration tests for Bloc 6 Step 4: vertical fins aerodynamics."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest

from droneopt.aero import (
    directional_stability_vlm,
    fin_interference_cd0,
    fin_profile_cd0,
    fin_thickness_ratio,
    profile_cd0,
)
from droneopt.config import FinConfig, JobConfig, Resolution, decode, default_vector, planform
from droneopt.evaluate import evaluate_design, violated_constraints
from droneopt.geometry import build_airplane


def test_central_fin_strictly_increases_directional_stability_cnb():
    """Activating a central fin on a yaw-neutral flying wing strictly raises Cn_beta > 0 and triggers g[10]."""
    x_unswept = default_vector("smooth").copy()
    x_unswept[6] = 0.0  # sweep_inner = 0 deg
    x_unswept[7] = 0.0  # sweep_outer = 0 deg
    res = Resolution(spanwise=6, chordwise=4)

    job_clean = JobConfig(param_mode="smooth", resolution=res)
    job_clean.constraints.check_directional = False
    job_clean.constraints.cnb_min = 0.0

    fin_cfg = FinConfig(
        enabled=True,
        layout="central",
        span_fraction=0.0,
        x_offset_fraction=0.75,
        height_m=0.16,
        root_chord_m=0.14,
        taper_ratio=0.6,
        sweep_deg=25.0,
        airfoil_name="naca0009",
    )

    airplane_clean, _, _ = build_airplane(x_unswept, job_clean.mission, param_mode="smooth")
    airplane_fin, _, _ = build_airplane(x_unswept, job_clean.mission, param_mode="smooth", fins=fin_cfg)
    assert len(airplane_fin.wings) == len(airplane_clean.wings) + 1
    assert airplane_fin.s_ref == pytest.approx(airplane_clean.s_ref, rel=1e-12)
    assert airplane_fin.c_ref == pytest.approx(airplane_clean.c_ref, rel=1e-12)

    deriv_clean = directional_stability_vlm(airplane_clean, job_clean.mission, res, alpha_deg=2.0, beta_deg=2.0)
    deriv_fin = directional_stability_vlm(airplane_fin, job_clean.mission, res, alpha_deg=2.0, beta_deg=2.0)
    assert abs(deriv_clean["Cn_beta"]) < 2e-3
    assert deriv_fin["Cn_beta"] > deriv_clean["Cn_beta"]
    assert deriv_fin["Cn_beta"] > 0.005
    assert deriv_fin["Cl_beta"] < 0.0

    # Even if constraints.check_directional was False and cnb_min == 0.0, fins.enabled activates the criterion
    job_fin = JobConfig(param_mode="smooth", resolution=res, fins=fin_cfg)
    job_fin.constraints.check_directional = False
    job_fin.constraints.cnb_min = 0.0

    eval_clean = evaluate_design(x_unswept, job_clean)
    eval_fin = evaluate_design(x_unswept, job_fin)
    assert eval_clean["valid"], eval_clean["error"]
    assert eval_fin["valid"], eval_fin["error"]
    assert eval_fin["fin_mass_kg"] > 0.0
    assert eval_fin["cnb"] > 0.005
    assert np.isfinite(eval_fin["clb"])
    assert eval_fin["g"][10] <= 0.0

    # Tightening cnb_min beyond achieved Cn_beta triggers the directional violation in evaluate_design
    job_fin.fins.cnb_min = 0.15
    eval_strict = evaluate_design(x_unswept, job_fin)
    assert eval_strict["valid"], eval_strict["error"]
    assert eval_strict["g"][10] > 0.0
    assert "Stabilité en lacet insuffisante" in violated_constraints(eval_strict["g"])


def test_fin_height_monotonicity_on_cnb_and_cd0():
    """Increasing fin height_m strictly increases Cn_beta while moderately increasing CD0."""
    x = default_vector("smooth")
    pf = planform(decode(x, "smooth"))
    job_base = JobConfig(param_mode="smooth", resolution=Resolution(spanwise=6, chordwise=4))
    mission = job_base.mission

    cd0_clean = float(profile_cd0(pf, mission, mission.v_cruise)[0])
    heights = [0.06, 0.11, 0.16, 0.22, 0.28]
    cnb_vals = []
    cd0_vals = []

    for h in heights:
        fins = FinConfig(
            enabled=True,
            layout="central",
            x_offset_fraction=0.70,
            height_m=h,
            root_chord_m=0.13,
            taper_ratio=0.6,
            sweep_deg=25.0,
            airfoil_name="naca0009",
        )
        # Validate junction interference formula analytically
        tc = fin_thickness_ratio(fins.airfoil_name)
        expected_interf = 1.2 * (tc**2) * (fins.single_fin_area_m2() / pf["S"])
        assert fin_interference_cd0(pf, fins) == pytest.approx(expected_interf, rel=1e-12)
        assert float(fin_profile_cd0(pf, mission, mission.v_cruise, fins)[0]) > expected_interf

        job_h = JobConfig(param_mode="smooth", resolution=job_base.resolution, fins=fins)
        res_h = evaluate_design(x, job_h)
        assert res_h["valid"], res_h["error"]
        cnb_vals.append(res_h["cnb"])
        cd0_vals.append(res_h["CD0"])

    assert np.all(np.diff(cnb_vals) > 0.0)
    assert np.all(np.diff(cd0_vals) > 0.0)
    # Moderate parasite drag increase across the height sweep
    rel_increase = (cd0_vals[-1] - cd0_clean) / cd0_clean
    assert 0.0 < rel_increase < 0.35

    # Twin fins scale junction interference by 2 junctions
    twin_fins = FinConfig(enabled=True, layout="twin", span_fraction=0.5, height_m=0.16, root_chord_m=0.13)
    central_fins = FinConfig(enabled=True, layout="central", height_m=0.16, root_chord_m=0.13)
    assert fin_interference_cd0(pf, twin_fins) == pytest.approx(
        2.0 * fin_interference_cd0(pf, central_fins), rel=1e-12
    )


@pytest.mark.parametrize(
    "fin_cfg",
    [
        FinConfig(
            enabled=True,
            layout="central",
            span_fraction=0.0,
            x_offset_fraction=0.65,
            height_m=0.15,
            root_chord_m=0.12,
            taper_ratio=0.6,
            sweep_deg=25.0,
            cant_deg=0.0,
            toe_in_deg=0.0,
        ),
        FinConfig(
            enabled=True,
            layout="twin",
            span_fraction=0.55,
            x_offset_fraction=0.60,
            height_m=0.14,
            root_chord_m=0.12,
            taper_ratio=0.6,
            sweep_deg=20.0,
            cant_deg=0.0,
            toe_in_deg=0.0,
        ),
        FinConfig(
            enabled=True,
            layout="twin",
            span_fraction=0.60,
            x_offset_fraction=0.55,
            height_m=0.15,
            root_chord_m=0.12,
            taper_ratio=0.65,
            sweep_deg=25.0,
            cant_deg=20.0,
            toe_in_deg=3.0,
        ),
    ],
)
def test_zero_sideslip_yaw_and_sideforce_symmetry_central_and_twin(fin_cfg: FinConfig):
    """At beta = 0 deg, yaw moment Cn and side force CY are strictly zero (< 1e-7) for central and twin fins."""
    x = default_vector("smooth")
    job = JobConfig(param_mode="smooth", resolution=Resolution(spanwise=6, chordwise=4), fins=fin_cfg)
    airplane, _, _ = build_airplane(x, job.mission, param_mode=job.param_mode, fins=job.fins)

    deriv = directional_stability_vlm(airplane, job.mission, job.resolution, alpha_deg=3.0, beta_deg=2.0)
    assert abs(deriv["Cn_0"]) < 1e-7
    assert abs(deriv["CY_0"]) < 1e-7
    assert abs(deriv["Cl_0"]) < 1e-7
    assert deriv["Cn_beta"] > 0.0


def test_fins_disabled_strict_aero_and_evaluate_non_regression():
    """FinConfig(enabled=False) leaves VLM, drag, and full design evaluation strictly unchanged."""
    x = default_vector("smooth")
    pf = planform(decode(x, "smooth"))
    job_default = JobConfig(param_mode="smooth")
    job_disabled = JobConfig(param_mode="smooth", fins=FinConfig(enabled=False))

    ap_def, _, _ = build_airplane(x, job_default.mission, param_mode="smooth")
    ap_dis, _, _ = build_airplane(x, job_disabled.mission, param_mode="smooth", fins=job_disabled.fins)
    assert len(ap_dis.wings) == len(ap_def.wings)

    cd0_def = profile_cd0(pf, job_default.mission, [12.0, 16.0, 22.0])
    cd0_dis = profile_cd0(pf, job_disabled.mission, [12.0, 16.0, 22.0], fins=job_disabled.fins)
    assert np.allclose(cd0_dis, cd0_def, atol=1e-12, rtol=1e-12)

    eval_def = evaluate_design(x, job_default)
    eval_dis = evaluate_design(x, job_disabled)
    assert eval_def["valid"] and eval_dis["valid"]
    assert eval_dis["fin_mass_kg"] == 0.0
    for key in ("CD0", "CDi", "CD", "finesse", "mass_kg", "x_cg_m", "static_margin_pct", "endurance_min", "cnb"):
        assert eval_dis[key] == pytest.approx(eval_def[key], abs=1e-12)
    assert np.allclose(eval_dis["g"], eval_def["g"], atol=1e-12)

    # Also verify non-regression with external hardware MassBreakdown active
    hw_path = Path(__file__).parents[1] / "config_materiel.json"
    job_hw_def = JobConfig(param_mode="smooth")
    job_hw_def.load_hardware_json(hw_path)
    job_hw_dis = JobConfig(param_mode="smooth", fins=FinConfig(enabled=False))
    job_hw_dis.load_hardware_json(hw_path)
    eval_hw_def = evaluate_design(x, job_hw_def)
    eval_hw_dis = evaluate_design(x, job_hw_dis)
    assert eval_hw_dis["physical_cg_x_m"] == pytest.approx(eval_hw_def["physical_cg_x_m"], abs=1e-12)
    assert eval_hw_dis["Izz_kg_m2"] == pytest.approx(eval_hw_def["Izz_kg_m2"], abs=1e-12)
