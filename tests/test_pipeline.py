"""Tests de plomberie (sans AeroSandbox réel) : python -m pytest tests -q   ou   python tests/test_pipeline.py"""
import os, sys, tempfile
import numpy as np
import pandas as pd

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
sys.path.insert(0, os.path.dirname(__file__))
import fake_asb; fake_asb.install()

from droneopt.config import JobConfig, default_vector, decode, planform, N_VAR, OBJECTIVES
from droneopt.structure import converge_mass
from droneopt.aero import profile_cd0, stall_estimate, isa
from droneopt.evaluate import evaluate_design, N_CONS, constraint_vector
from droneopt.geometry import airfoil_coordinates, wing_triangles, write_stl
from droneopt.selection import pareto_mask, rank_designs, pareto_front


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
    x = default_vector(); d = decode(x); p = planform(d)
    washout = stall_estimate(d, p, JobConfig().mission)["CLmax"]
    x2 = x.copy(); x2[11:15] = 0.0     # tw1..tw4 = 0
    d2 = decode(x2)
    flat = stall_estimate(d2, planform(d2), JobConfig().mission)["CLmax"]
    assert washout > flat


def test_evaluate_and_constraints_shapes():
    """Verify evaluation metrics, objective vector, and constraint vector shapes."""
    job = JobConfig(); r = evaluate_design(default_vector(), job)
    assert r["valid"], r["error"]
    assert len(r["g"]) == N_CONS and len(r["F"]) == len(job.objectives)
    assert r["endurance_min"] > 0 and r["vstall_ms"] > 0


def test_invalid_design_never_raises():
    """Verify invalid design vectors are reported rather than raising exceptions."""
    job = JobConfig(); x = default_vector(); x[0] = np.nan
    r = evaluate_design(x, job)
    assert not r["valid"] and not r["feasible"]


def test_pareto_and_ranking():
    """Verify Pareto masking and objective-preference ranking behavior."""
    F = np.array([[1, 5], [2, 4], [3, 3], [3, 5], [5, 1]], float)
    assert pareto_mask(F).tolist() == [True, True, True, False, True]
    df = pd.DataFrame(dict(endurance_min=[60, 50, 40], static_margin_pct=[6, 10, 14],
                           vmax_ms=[25, 25, 25], vstall_ms=[8, 8, 8], feasible=True))
    objs = ["endurance", "stability"]
    top = rank_designs(df, objs, dict(endurance=10, stability=0.1)).iloc[0]
    assert top["endurance_min"] == 60
    top = rank_designs(df, objs, dict(endurance=0.1, stability=10)).iloc[0]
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
        write_stl(os.path.join(d, "a.stl"), tris)
        assert os.path.getsize(os.path.join(d, "a.stl")) == 84 + 50 * len(tris)


def test_airfoil_has_reflex():
    """Verify the airfoil camber line rises at the reflexed trailing edge."""
    c = airfoil_coordinates(0.0, 0.02, 0.12, n=121)
    n = (len(c) + 1) // 2
    up, lo = c[:n][::-1], c[n - 1:]          # extrados LE->TE, intrados LE->TE
    yc = lambda xq: 0.5 * (np.interp(xq, up[:, 0], up[:, 1]) + np.interp(xq, lo[:, 0], lo[:, 1]))
    assert yc(0.7) < -0.002                  # creux de la ligne de cambrure...
    assert yc(0.99) > yc(0.9)                # ...qui remonte vers le bord de fuite : réflexe


def test_mh60_calibration():
    """Verify MH 60 planform, mass, and profile-drag calibration targets."""
    from droneopt.config import decode

    job = JobConfig()
    x = np.array([2.0, 0.45, 0.3825, 0.315, 0.2475, 0.18,
                  22.0, 22.0, 22.0, 22.0,
                  -0.875, -1.75, -2.625, -3.5, 1.79, 1.0])
    d = decode(x)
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
