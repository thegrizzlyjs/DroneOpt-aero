"""True AeroSandbox integration tests for independent post-optimization validation."""

from __future__ import annotations

import numpy as np
import pytest

pytest.importorskip("aerosandbox")

from droneopt.config import JobConfig, default_vector
from droneopt.evaluate import evaluate_design
from droneopt.validation import (
    _markdown_report,
    build_native_airplane,
    directional_stability,
    sensitivity_analysis,
    validate_design,
)


def test_native_aerosandbox_unswept_wing_has_usable_cnb_and_warning():
    """A no-sweep, no-fin wing is evaluated by AeroSandbox and flags weak Cn_beta."""
    job = JobConfig(param_mode="smooth")
    x = default_vector("smooth")
    x[6:8] = 0.0
    airplane, _, _, _ = build_native_airplane(x, job)

    result = directional_stability(airplane, job, speed=16.0, alpha=4.0)
    assert np.isfinite(result["cnb_per_rad"])
    assert isinstance(result["warning"], bool)
    if result["cnb_per_rad"] < 0.001:
        assert result["warning"]


def test_independent_native_validation_includes_real_winglet_surfaces():
    """The independent native-AeroSandbox path includes active winglets in its VLM."""
    job = JobConfig(param_mode="smooth")
    job.winglets.enabled = True
    airplane, _, _, _ = build_native_airplane(default_vector("smooth"), job)

    assert len(airplane.wings) == 2
    result = directional_stability(airplane, job, speed=16.0, alpha=5.0)
    assert result["cnb_per_rad"] >= job.winglets.cnb_min
    assert not result["warning"]
    report = validate_design(default_vector("smooth"), job, mass_kg=1.8, alpha_step_deg=2.0)
    assert report["winglets"]["enabled"]
    assert report["winglets"]["height_m"] == job.winglets.height_m
    assert report["winglets"]["toe_in_deg"] == job.winglets.toe_in_deg
    assert report["stability"]["cn_beta_per_rad"] >= job.winglets.cnb_min


def test_validation_reports_provisional_mass_inventory_and_physical_cg():
    """Independent report contains the configured components without claiming real feasibility."""
    job = JobConfig(param_mode="smooth")
    job.winglets.enabled = True
    job.mass_breakdown.enabled = True
    x = default_vector("smooth")
    evaluated = evaluate_design(x, job)
    assert evaluated["valid"], evaluated["error"]

    report = validate_design(x, job, mass_kg=float(evaluated["mass_kg"]), alpha_step_deg=2.0)
    inventory = report["mass_inventory"]
    assert inventory["status"] == "provisional_estimate"
    assert inventory["battery_position_feasible"]
    assert np.isfinite(inventory["physical_cg_x_m"])
    assert np.isclose(inventory["estimated_total_mass_kg"], evaluated["mass_kg"])
    assert any("Winglets" in component["name"] for component in inventory["components"])


def test_independent_validation_returns_real_vlm_polar_and_derivatives():
    """Validation computes finite cruise trim and stability outputs with native VLM."""
    job = JobConfig(param_mode="smooth")
    report = validate_design(default_vector("smooth"), job, mass_kg=1.8, alpha_step_deg=2.0)

    assert report["engine"] == "AeroSandbox VortexLatticeMethod"
    assert len(report["polar"]) > 10
    assert np.isfinite(report["stability"]["cm_alpha_per_rad"])
    assert np.isfinite(report["stability"]["cn_beta_per_rad"])
    assert abs(report["cruise"]["cm_about_required_cg"]) < 1e-8
    assert report["cg_mass_balance"]["status"] == "not_verifiable"
    markdown = _markdown_report(
        {
            **report,
            "source": {"run_dir": "test-run", "criterion": "endurance"},
            "sensitivity": sensitivity_analysis(default_vector("smooth"), job, 1.8, vstall_ms=8.0, baseline=report),
        }
    )
    assert "Cn_beta" in markdown and "Indéterminé" in markdown
    assert "Inventaire massique configuré" in markdown


def test_sensitivity_reports_requested_performance_changes():
    """All six real-VLM ±10%/±5% scenarios report the requested output metrics."""
    job = JobConfig(param_mode="smooth")
    x = default_vector("smooth")
    baseline = validate_design(x, job, mass_kg=1.8, alpha_step_deg=2.0)
    result = sensitivity_analysis(x, job, 1.8, vstall_ms=8.0, baseline=baseline)

    assert len(result["scenarios"]) == 6
    for scenario in result["scenarios"]:
        assert np.isfinite(scenario["endurance_min"])
        assert np.isfinite(scenario["v_endurance_m_s"])
        assert np.isfinite(scenario["static_margin_mac"])
    cg_scenarios = [s for s in result["scenarios"] if s["parameter"] == "cg"]
    assert {round(s["static_margin_change_percentage_points"], 6) for s in cg_scenarios} == {-5.0, 5.0}
