"""Pipeline and AeroSandbox integration tests: python -m pytest tests -q."""
import sys
import tempfile
from pathlib import Path

import numpy as np
import pandas as pd

_TEST_DIR = Path(__file__).resolve().parent
sys.path.insert(0, str(_TEST_DIR.parent))
sys.path.insert(0, str(_TEST_DIR))

from droneopt.aero import isa, profile_cd0, stall_estimate
from droneopt.config import JobConfig, WingletConfig, decode, default_vector, planform
from droneopt.evaluate import N_CONS, constraint_vector, evaluate_design, min_power_speed
from droneopt.geometry import airfoil_coordinates, wing_triangles, write_stl
from droneopt.selection import pareto_mask, rank_designs
from droneopt.structure import converge_mass


def test_planform_matches_trapezoid():
    """Verify planform area and mean aerodynamic chord calculations."""
    d = decode(default_vector()); p = planform(d)
    assert abs(p["S"] - 2 * np.trapezoid(p["c"], p["y"])) < 1e-9
    assert 0.2 < p["mac"] < 0.4


def test_mass_converges_and_grows_with_span():
    """Verify fixed-point mass convergence and span sensitivity."""
    job = JobConfig(); x = default_vector()
    m1, _ = converge_mass(planform(decode(x)), job.mission)
    x2 = x.copy(); x2[0] = 2.4
    m2, _ = converge_mass(planform(decode(x2)), job.mission)
    assert job.mission.fixed_mass_kg < m1 < m2 < 3.0


def test_profile_drag_reasonable():
    """Verify profile drag remains within the expected physical range."""
    p = planform(decode(default_vector())); job = JobConfig()
    cd0 = profile_cd0(p, job.mission, 16.0)[0]
    assert 0.008 < cd0 < 0.04, cd0


def test_stall_estimate_twist_helps_tips():
    """Verify washout improves the estimated wing stall margin."""
    x = default_vector("legacy"); d = decode(x, "legacy"); p = planform(d)
    washout = stall_estimate(d, p, JobConfig().mission)["CLmax"]
    x2 = x.copy(); x2[11:15] = 0.0     # tw1..tw4 = 0
    d2 = decode(x2, "legacy")
    flat = stall_estimate(d2, planform(d2), JobConfig().mission)["CLmax"]
    assert washout > flat


def test_evaluate_and_constraints_shapes():
    """Verify evaluation metrics, objective vector, and constraint vector shapes."""
    job = JobConfig(); r = evaluate_design(default_vector(), job)
    assert r["valid"], r["error"]
    assert len(r["g"]) == N_CONS and len(r["F"]) == len(job.objectives)
    assert r["endurance_min"] > 0 and r["vstall_ms"] > 0
    assert r["v_endurance_ms"] == job.mission.v_cruise
    assert np.isfinite(r["oswald"]) and r["oswald"] > 0


def test_explicit_trim_metric_is_zero_by_construction():
    """The computed CG makes Cm at cruise equal to zero without a redundant trim constraint."""
    job = JobConfig(param_mode="smooth")
    r = evaluate_design(default_vector("smooth"), job)
    assert r["valid"], r["error"]
    assert np.isfinite(r["cm_trim"])
    assert abs(r["cm_trim"]) <= job.constraints.cm_trim_tol
    assert np.isfinite(r["alpha_trim_deg"])
    assert len(r["g"]) == N_CONS


def test_directional_stability_defaults_and_nan_handling():
    """Smooth jobs check directional stability; legacy jobs and NaN VLM results stay safe."""
    smooth = JobConfig(param_mode="smooth")
    legacy = JobConfig(param_mode="legacy")
    assert smooth.constraints.check_directional
    assert not legacy.constraints.check_directional

    x = default_vector("smooth")
    x[6] = 0.0
    x[7] = 0.0
    r = evaluate_design(x, smooth)
    assert r["valid"], r["error"]
    assert np.isfinite(r["cnb"])

    m = r.copy()
    m["cnb"] = np.nan
    g = constraint_vector(m, smooth)
    assert g[10] == 1e3

    m["cnb"] = 0.01
    m_safe = m.copy()
    m_safe["cnb"] = 0.01
    smooth.constraints.cnb_min = 0.02
    g = constraint_vector(m_safe, smooth)
    assert g[10] > 0.0


def test_minimum_aspect_ratio_constraint():
    """A root chord of 0.55 m and 1 m span violate the AR minimum."""
    job = JobConfig(param_mode="smooth")
    job.mission.endurance_speed_mode = "fixed"
    x = default_vector("smooth")
    x[0] = 1.0
    x[1] = 0.55
    r = evaluate_design(x, job)
    assert r["valid"], r["error"]
    assert r["aspect_ratio"] < job.constraints.ar_min
    assert r["g"][12] > 0.0


def test_recommended_new_metrics_are_available_for_ui():
    """The UI can recompute cl/clmax, cnb, Cm trim, and aspect ratio independently."""
    job = JobConfig(param_mode="smooth")
    r = evaluate_design(default_vector("smooth"), job)
    assert r["valid"], r["error"]
    for key in ("cl_ratio_max_cruise", "cnb", "cm_trim", "aspect_ratio"):
        assert key in r


def test_mass_breakdown_centroid_constraint_and_legacy_default():
    """Provisional component masses slide the battery within bounds and reject unreachable CGs."""
    job = JobConfig(param_mode="smooth")
    assert not job.mass_breakdown.enabled
    assert not job.constraints.check_physical_cg
    assert np.isclose(job.mass_breakdown.fixed_mass_kg(), job.mission.fixed_mass_kg)

    job.mass_breakdown.enabled = True
    job.constraints.cg_tolerance_mac = 0.01
    x = default_vector("smooth")

    # Plage trop avancée : même en butée arrière (0.20 m), le CG de trim (~0.204 m) est inatteignable
    job.mass_breakdown.battery.x_min_m = 0.05
    job.mass_breakdown.battery.x_max_m = 0.20
    short_bay = evaluate_design(x, job)
    assert short_bay["valid"], short_bay["error"]
    assert short_bay["mass_inventory_enabled"]
    assert short_bay["mass_data_provisional"]
    assert short_bay["cg_error_mac"] > job.constraints.cg_tolerance_mac
    assert short_bay["g"][13] > 0
    assert not short_bay["battery_position_feasible"]
    assert any("CG physique écarté" in warning for warning in short_bay["warnings"])

    # Plage suffisamment large : la batterie coulisse pour aligner exactement le CG physique sur le trim
    job.mass_breakdown.battery.x_max_m = 0.45
    aligned = evaluate_design(x, job)
    assert aligned["valid"], aligned["error"]
    assert aligned["cg_error_mac"] <= job.constraints.cg_tolerance_mac
    assert aligned["g"][13] <= 0.0
    assert aligned["battery_position_feasible"]
    assert job.mass_breakdown.battery.x_min_m <= aligned["battery_x_opt_m"] <= job.mass_breakdown.battery.x_max_m


def test_real_vlm_winglets_improve_directional_stability_and_add_mass():
    """Optional AeroSandbox winglets raise Cn_beta and activate their safety threshold."""
    x = default_vector("smooth")
    without_winglets = evaluate_design(x, JobConfig(param_mode="smooth"))

    job = JobConfig(param_mode="smooth")
    job.winglets.enabled = True
    job.mass_breakdown.enabled = True
    with_winglets = evaluate_design(x, job)

    assert without_winglets["valid"], without_winglets["error"]
    assert with_winglets["valid"], with_winglets["error"]
    assert with_winglets["winglet_mass_kg"] > 0
    assert with_winglets["mass_kg"] > without_winglets["mass_kg"]
    assert np.isfinite(with_winglets["physical_cg_x_m"])
    assert with_winglets["cnb"] >= job.winglets.cnb_min
    assert with_winglets["g"][10] <= 0.0
    assert with_winglets["cnb"] > without_winglets["cnb"]
    job.winglets.cnb_min = 0.02
    stricter = evaluate_design(x, job)
    assert stricter["valid"], stricter["error"]
    assert stricter["g"][10] > 0.0


def test_winglet_configuration_round_trips_and_legacy_default_is_unchanged():
    """Old job dictionaries remain winglet-free; configured winglets survive serialization."""
    old_job = JobConfig.from_dict({"param_mode": "smooth"})
    assert not old_job.winglets.enabled

    job = JobConfig(param_mode="smooth")
    job.winglets = WingletConfig(
        enabled=True, height_m=0.1, cant_angle_deg=82.0, toe_in_deg=6.0
    )
    restored = JobConfig.from_dict(job.to_dict())
    assert restored.winglets.enabled
    assert restored.winglets.height_m == 0.1
    assert restored.winglets.cant_angle_deg == 82.0
    assert restored.winglets.toe_in_deg == 6.0
    assert restored.constraints.check_directional
    assert restored.constraints.cnb_min >= restored.winglets.cnb_min


def test_smooth_random_vectors_are_valid_and_monotone():
    """Verify 1000 smooth vectors yield finite, decreasing chord distributions."""
    rng = np.random.default_rng(24680)
    lo = np.array([1.0, 0.20, 0.65, 0.65, 0.65, 0.65,
                   0.0, 0.0, -8.0, 0.0, 0.0], dtype=float)
    hi = np.array([2.4, 0.55, 1.0, 1.0, 1.0, 1.0,
                   50.0, 50.0, 2.0, 4.0, 3.0], dtype=float)
    for _ in range(1000):
        x = rng.uniform(lo, hi)
        d = decode(x, "smooth")
        assert np.all(np.isfinite(d["chords"]))
        assert np.all(np.diff(d["chords"]) <= 0.0)
        assert np.all(d["chords"] > 0.0)
        assert np.all(np.isfinite(d["sweeps"]))
        assert np.all((d["sweeps"] >= 0.0) & (d["sweeps"] <= 50.0))
        assert np.all(np.isfinite(d["twists"]))
        p = planform(d)
        assert p["S"] > 0.0 and np.isfinite(p["AR"])


def test_legacy_decode_is_backward_compatible():
    """Verify explicit legacy decoding reproduces the former 16-variable geometry."""
    x = np.array([2.0, 0.45, 0.3825, 0.315, 0.2475, 0.18,
                  22.0, 22.0, 22.0, 22.0,
                  -0.875, -1.75, -2.625, -3.5, 1.79, 1.0])
    d = decode(x, "legacy")
    assert np.allclose(d["chords"], x[1:6])
    assert np.allclose(d["sweeps"], x[6:10])
    assert np.allclose(d["twists"], np.array([0.0, -0.875, -1.75, -2.625, -3.5]))
    job = JobConfig(param_mode="legacy")
    r = evaluate_design(x, job)
    assert r["valid"], r["error"]


def test_old_job_config_dict_defaults_to_legacy():
    """Verify serialized pre-smooth jobs are loaded in legacy mode."""
    old = {
        "name": "old-project",
        "bounds": {
            "span": [1.0, 2.4, 1.6, False],
            "c0": [0.20, 0.55, 0.36, False],
            "sw1": [0.0, 50.0, 24.0, False],
            "tw1": [-8.0, 2.0, -0.5, False],
        },
    }
    job = JobConfig.from_dict(old)
    assert job.param_mode == "legacy"


def test_infer_param_mode_from_history_columns():
    """Verify legacy and smooth history schemas are detected independently of job metadata."""
    from droneopt.config import infer_param_mode

    legacy_columns = {"span", "c0", "c1", "sw1", "tw1", "camber", "reflex"}
    smooth_columns = {"span", "c0", "r1", "sweep_inner", "tw_tip", "camber", "reflex"}

    assert infer_param_mode(legacy_columns, "smooth") == "legacy"
    assert infer_param_mode(smooth_columns, "legacy") == "smooth"
    assert infer_param_mode({"span", "c0"}, "smooth") == "smooth"


def test_positive_tip_twist_violates_local_cruise_charge():
    """Verify positive tip twist produces a local cl/clmax ratio above the limit."""
    job = JobConfig(param_mode="smooth")
    job.mission.endurance_speed_mode = "fixed"
    x = default_vector("smooth")
    x[8] = 12.0
    r = evaluate_design(x, job)
    assert r["valid"], r["error"]
    assert r["cl_ratio_max_cruise"] > job.constraints.cl_ratio_cruise_max
    assert r["g"][11] > 0.0


def test_fixed_endurance_mode_preserves_cruise_behavior():
    """Verify fixed mode keeps cruise metrics and computed endurance unchanged."""
    job_fixed = JobConfig()
    job_fixed.mission.endurance_speed_mode = "fixed"
    r_fixed = evaluate_design(default_vector(), job_fixed)

    job_copy = JobConfig()
    r_copy = evaluate_design(default_vector(), job_copy)

    assert r_fixed["valid"] and r_copy["valid"]
    assert r_fixed["v_endurance_ms"] == r_copy["v_endurance_ms"] == job_fixed.mission.v_cruise
    for key in ("power_W", "endurance_min", "CD0", "CDi", "CD", "drag_N", "finesse", "CL_cruise"):
        assert np.isclose(r_fixed[key], r_copy[key], rtol=1e-12, atol=1e-12)


def test_optimal_endurance_respects_stall_margin_and_improves_random_designs():
    """Verify bounded optimal-speed search and endurance improvement over fixed mode."""
    job_fixed = JobConfig()
    job_fixed.mission.endurance_speed_mode = "fixed"
    job_optimal = JobConfig()
    job_optimal.mission.endurance_speed_mode = "optimal"

    rng = np.random.default_rng(12345)
    compared = 0
    for _ in range(100):
        lo = np.array([1.0, 0.20, 0.65, 0.65, 0.65, 0.65,
                       0.0, 0.0, -8.0, 0.0, 0.0], dtype=float)
        hi = np.array([2.4, 0.55, 1.0, 1.0, 1.0, 1.0,
                       50.0, 50.0, 2.0, 4.0, 3.0], dtype=float)
        x = rng.uniform(lo, hi)

        fixed = evaluate_design(x, job_fixed)
        optimal = evaluate_design(x, job_optimal)
        if not fixed["valid"] or not optimal["valid"]:
            continue
        if fixed["v_endurance_ms"] < fixed["vstall_ms"] * job_fixed.constraints.stall_margin:
            continue

        compared += 1
        assert optimal["endurance_min"] >= fixed["endurance_min"] - 1e-9
        assert optimal["v_endurance_ms"] >= optimal["vstall_ms"] * job_optimal.constraints.stall_margin - 1e-6
        assert optimal["v_endurance_ms"] <= 90.0

    assert compared >= 50


def test_min_power_speed_respects_required_stall_margin():
    """Verify the bounded scipy search returns a feasible positive speed."""
    job = JobConfig()
    job.mission.endurance_speed_mode = "fixed"
    x = default_vector()
    result = evaluate_design(x, job)
    plan = planform(decode(x))
    mass, _ = converge_mass(plan, job.mission)
    CL_cruise = (mass * job.mission.g) / (0.5 * isa(job.mission.altitude_m)[0] * job.mission.v_cruise**2 * plan["S"])
    speed = min_power_speed(
        {
            "plan": plan,
            "W": mass * job.mission.g,
            "CD_i_factor": result["CDi"] / CL_cruise**2,
            "vstall_ms": result["vstall_ms"],
        },
        job,
    )
    assert speed >= result["vstall_ms"] * job.constraints.stall_margin - 1e-6
    assert 0 < speed <= 90.0


def test_invalid_design_never_raises():
    """Verify invalid design vectors are reported rather than raising exceptions."""
    job = JobConfig(); x = default_vector(); x[0] = np.nan
    r = evaluate_design(x, job)
    assert not r["valid"] and not r["feasible"]


def test_pareto_and_ranking():
    """Verify Pareto masking and objective-preference ranking behavior."""
    F = np.array([[1, 5], [2, 4], [3, 3], [3, 5], [5, 1]], float)
    assert pareto_mask(F).tolist() == [True, True, True, False, True]
    df = pd.DataFrame({"endurance_min": [60, 50, 40], "static_margin_pct": [6, 10, 14],
                           "vmax_ms": [25, 25, 25], "vstall_ms": [8, 8, 8], "feasible": True})
    objs = ["endurance", "stability"]
    top = rank_designs(df, objs, {"endurance": 10, "stability": 0.1}).iloc[0]
    assert top["endurance_min"] == 60
    top = rank_designs(df, objs, {"endurance": 0.1, "stability": 10}).iloc[0]
    assert top["static_margin_pct"] == 14


def test_stl_is_closed_manifold():
    """Verify generated STL triangles form a closed manifold and correct binary size."""
    job = JobConfig(); tris = wing_triangles(default_vector(), job.mission)
    edges = {}
    q = np.round(tris, 7)
    for t in q:
        for i in range(3):
            e = tuple(sorted([tuple(t[i]), tuple(t[(i + 1) % 3])]))
            edges[e] = edges.get(e, 0) + 1
    assert set(edges.values()) == {2}, set(edges.values())
    with tempfile.TemporaryDirectory() as d:
        stl_file = Path(d) / "a.stl"
        write_stl(str(stl_file), tris)
        assert stl_file.stat().st_size == 84 + 50 * len(tris)


def test_airfoil_has_reflex():
    """Verify the airfoil camber line rises at the reflexed trailing edge."""
    c = airfoil_coordinates(0.0, 0.02, 0.12, n=121)
    n = (len(c) + 1) // 2
    up, lo = c[:n][::-1], c[n - 1:]          # extrados LE->TE, intrados LE->TE
    def yc(xq):
        return 0.5 * (np.interp(xq, up[:, 0], up[:, 1]) + np.interp(xq, lo[:, 0], lo[:, 1]))
    assert yc(0.7) < -0.002                  # creux de la ligne de cambrure...
    assert yc(0.99) > yc(0.9)                # ...qui remonte vers le bord de fuite : réflexe


def test_mh60_calibration():
    """Verify MH 60 planform, mass, and profile-drag calibration targets."""
    from droneopt.config import decode

    job = JobConfig()
    x = np.array([2.0, 0.45, 0.3825, 0.315, 0.2475, 0.18,
                  22.0, 22.0, 22.0, 22.0,
                  -0.875, -1.75, -2.625, -3.5, 1.79, 1.0])
    d = decode(x, "legacy")
    p = planform(d)
    assert abs(p["S"] - 0.63) < 1e-6
    assert abs(p["mac"] - 0.332) < 0.01
    mass, _ = converge_mass(p, job.mission)
    assert abs(mass - 2.50) < 0.01
    cd0 = profile_cd0(p, job.mission, 16.0)[0]
    assert abs(cd0 - 0.014) < 0.001


def test_mh60_stall_consistency_diagnosis():
    """Verify implied stall parameters for the MH 60 consistency diagnosis."""
    from droneopt.calibration import stall_consistency

    diagnosis = stall_consistency(
        mass_kg=2.50,
        area_m2=0.63,
        vstall_ms=10.5,
        clmax=1.12,
    )
    assert 0.55 < diagnosis["implied_clmax"] < 0.60
    assert 0.32 < diagnosis["implied_area_m2"] < 0.33


if __name__ == "__main__":
    for k, f in list(globals().items()):
        if k.startswith("test_"):
            f(); print("OK ", k)
