"""Tests for Step 3 fixes: Cm(alpha) curve about trim CG, winglet Y/Z coords, and inertia."""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from droneopt.config import (
    BatteryBay,
    JobConfig,
    decode,
    default_vector,
    keys_for,
    planform,
)
from droneopt.evaluate import evaluate_design
from droneopt.service import load_run_analysis, select_compromise
from droneopt.validation import (
    _write_outputs,
    sensitivity_analysis,
    validate_design,
)


def test_validation_polar_cm_has_negative_slope_and_zero_at_trim(tmp_path: Path):
    """Reported polar Cm is transferred to trim CG so slope matches Cm_alpha < 0."""
    job = JobConfig(param_mode="smooth")
    x = default_vector("smooth")
    report = validate_design(x, job, mass_kg=1.8, alpha_step_deg=1.0)

    cm_alpha_rad = report["stability"]["cm_alpha_per_rad"]
    static_margin = report["stability"]["static_margin_mac"]
    alpha_trim = report["cruise"]["alpha_deg"]
    assert static_margin > 0.0
    assert cm_alpha_rad < 0.0

    alphas = np.array([pt["alpha_deg"] for pt in report["polar"]], dtype=float)
    cms = np.array([pt["Cm"] for pt in report["polar"]], dtype=float)

    # Local slope around trim must be negative and match Cm_alpha (per rad)
    idx = int(np.argmin(np.abs(alphas - alpha_trim)))
    lo = max(0, idx - 1)
    hi = min(len(alphas) - 1, idx + 1)
    d_cm_d_rad = (cms[hi] - cms[lo]) / np.radians(alphas[hi] - alphas[lo])
    assert d_cm_d_rad < 0.0
    assert np.isclose(d_cm_d_rad, cm_alpha_rad, rtol=0.10)

    # Interpolated Cm at trim angle of attack must vanish
    cm_at_trim = float(np.interp(alpha_trim, alphas, cms))
    assert abs(cm_at_trim) < 1e-3

    # Plotting outputs succeed and generate moments.png
    full_report = {
        **report,
        "source": {"run_dir": "step3-test", "criterion": "endurance"},
        "sensitivity": sensitivity_analysis(x, job, 1.8, vstall_ms=8.0, baseline=report),
    }
    _write_outputs(full_report, tmp_path)
    assert (tmp_path / "moments.png").exists()
    assert (tmp_path / "moments.png").stat().st_size > 1000


def test_winglets_have_real_yz_coordinates_and_contribute_to_global_inertia(tmp_path: Path):
    """Left/right winglets expose finite symmetric Y/Z coordinates and raise global inertia."""
    x = default_vector("smooth")
    d = decode(x, "smooth")
    p = planform(d)
    half_span = float(p["span"]) / 2.0

    # Job without winglets
    job_no_wl = JobConfig(param_mode="smooth")
    job_no_wl.load_hardware_json(ROOT / "config_materiel.json")
    job_no_wl.mass_breakdown.battery_bay = BatteryBay(
        x_min_m=0.02, x_max_m=0.55, width_m=0.06, height_m=0.04
    )
    job_no_wl.mass_breakdown.battery.x_min_m = 0.02
    job_no_wl.mass_breakdown.battery.x_max_m = 0.55
    res_no_wl = evaluate_design(x, job_no_wl)
    assert res_no_wl["valid"], res_no_wl["error"]

    # Job with winglets
    job_wl = JobConfig(param_mode="smooth")
    job_wl.load_hardware_json(ROOT / "config_materiel.json")
    job_wl.mass_breakdown.battery_bay = BatteryBay(
        x_min_m=0.02, x_max_m=0.55, width_m=0.06, height_m=0.04
    )
    job_wl.mass_breakdown.battery.x_min_m = 0.02
    job_wl.mass_breakdown.battery.x_max_m = 0.55
    job_wl.winglets.enabled = True
    res_wl = evaluate_design(x, job_wl)
    assert res_wl["valid"], res_wl["error"]

    # 1) WingletConfig.components() returns left (-Y) and right (+Y) with real Z > 0
    wl_comps = job_wl.winglets.components(
        float(p["c"][-1]), float(p["x_le"][-1]), half_span_m=half_span
    )
    assert len(wl_comps) == 2
    left, right = wl_comps
    assert left.y_m < 0.0 and right.y_m > 0.0
    assert np.isclose(left.y_m, -right.y_m)
    assert abs(right.y_m) >= half_span
    assert left.z_m > 0.0 and np.isclose(left.z_m, right.z_m)
    assert np.isclose(
        left.mass_kg + right.mass_kg,
        job_wl.winglets.mass_properties(float(p["c"][-1]), float(p["x_le"][-1]), half_span)[0],
    )

    # 2) Global inertia includes winglet Y & Z parallel-axis terms
    for key in ("Ixx_kg_m2", "Iyy_kg_m2", "Izz_kg_m2", "Ixz_kg_m2"):
        assert np.isfinite(res_wl[key])
    expected_min_ixx_gain = 2.0 * right.mass_kg * (right.y_m**2 + right.z_m**2)
    assert res_wl["Ixx_kg_m2"] > res_no_wl["Ixx_kg_m2"] + 0.9 * expected_min_ixx_gain
    assert res_wl["Izz_kg_m2"] > res_no_wl["Izz_kg_m2"] + 0.9 * (2.0 * right.mass_kg * right.y_m**2)
    assert res_wl["Iyy_kg_m2"] > res_no_wl["Iyy_kg_m2"]

    # 3) Independent validation report includes both winglets with real Y/Z and inertia_kg_m2
    val_report = validate_design(x, job_wl, mass_kg=float(res_wl["mass_kg"]), alpha_step_deg=2.0)
    wl_rows = [c for c in val_report["mass_inventory"]["components"] if "Winglets" in c["name"]]
    assert len(wl_rows) == 2
    assert all(np.isfinite(c["x_m"]) and np.isfinite(c["y_m"]) and np.isfinite(c["z_m"]) for c in wl_rows)
    assert {np.sign(c["y_m"]) for c in wl_rows} == {-1.0, 1.0}
    assert all(c["z_m"] > 0.0 for c in wl_rows)
    assert val_report["mass_inventory"]["inertia_kg_m2"]["Ixx_kg_m2"] > 0.0

    # 4) Service compromise table has finite X, Y, Z for both winglets (no NaNs)
    run_dir = tmp_path / "run_wl"
    run_dir.mkdir()
    job_wl.to_json(str(run_dir / "job.json"))
    row = {k: float(v) for k, v in zip(keys_for("smooth"), x)}
    row.update({k: res_wl[k] for k in res_wl if isinstance(res_wl[k], (int, float, bool))})
    row["valid"] = True
    row["feasible"] = True
    hist = pd.DataFrame([row])
    analysis = load_run_analysis(run_dir, hist)
    comp = select_compromise(analysis, {k: 1.0 for k in job_wl.objectives}, "tchebycheff", {})
    assert comp is not None
    srv_wl_rows = [r for r in comp["mass_inventory_rows"] if "Winglets" in r["Composant"]]
    assert len(srv_wl_rows) == 2
    for r in srv_wl_rows:
        assert np.isfinite(r["X (m)"]) and np.isfinite(r["Y (m)"]) and np.isfinite(r["Z (m)"])
        assert r["Y (m)"] != 0.0 and r["Z (m)"] > 0.0
