"""Unit and physical tests for Bloc 7 Step 1: parametric rear PropellerConfig, mass/CG/inertia balance, and clearance."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest

from droneopt.config import (
    FinConfig,
    JobConfig,
    Mission,
    PropellerConfig,
    decode,
    default_vector,
    planform,
)
from droneopt.config import (
    MassBreakdown as HardwareMassBreakdown,
)
from droneopt.evaluate import DEFAULT_Z_GROUND_M, evaluate_design, validate_propeller_clearance
from droneopt.structure import (
    AircraftMassBreakdown,
    compute_base_wing_mass,
    compute_mass_and_cg,
    compute_mass_breakdown,
)
from droneopt.structure import (
    MassBreakdown as StructureMassBreakdown,
)


def _standard_1200mm_wing_planform():
    """Return a standard 1.2 m span flying-wing Planform for rear-propeller tests."""
    x = default_vector("smooth").copy()
    x[0] = 1.2
    return planform(decode(x, "smooth")), x


def test_propeller_disabled_regression():
    """PropellerConfig(enabled=False) is bit-for-bit identical to Bloc 4 compute_mass_and_cg/evaluate_design."""
    default_prop = PropellerConfig()
    assert default_prop.enabled is False
    assert StructureMassBreakdown is AircraftMassBreakdown

    job = JobConfig()
    assert job.propeller.enabled is False

    pf = planform(decode(default_vector("smooth"), "smooth"))
    base = compute_base_wing_mass(pf, job.mission)
    disabled_via_cg = compute_mass_and_cg(pf, job.mission, PropellerConfig(enabled=False))
    disabled_via_bd = compute_mass_breakdown(
        pf, None, job.mission, propeller=PropellerConfig(enabled=False)
    )
    none_prop = compute_mass_and_cg(pf, job.mission)

    bloc4_fields = (
        "total_mass",
        "wing_mass",
        "payload_mass",
        "fin_mass",
        "x_cg",
        "y_cg",
        "z_cg",
        "i_xx",
        "i_yy",
        "i_zz",
        "i_xz",
    )
    for field_name in bloc4_fields:
        base_val = getattr(base, field_name)
        assert getattr(disabled_via_cg, field_name) == base_val
        assert getattr(disabled_via_bd, field_name) == base_val
        assert getattr(none_prop, field_name) == base_val

    assert disabled_via_cg.propeller_mass == 0.0
    assert disabled_via_cg.motor_mass == 0.0
    assert disabled_via_cg.esc_mass == 0.0
    assert isinstance(job.mass_breakdown, HardwareMassBreakdown)
    assert job.mass_breakdown.propeller_mass == 0.0
    assert job.mass_breakdown.motor_mass == 0.0
    assert job.mass_breakdown.esc_mass == 0.0

    # Strict bit-for-bit identity when external hardware MassBreakdown is active
    hw_path = Path(__file__).parents[1] / "config_materiel.json"
    job_hw = JobConfig()
    job_hw.load_hardware_json(hw_path)
    base_hw = compute_base_wing_mass(pf, job_hw.mission, mass_breakdown=job_hw.mass_breakdown)
    dis_hw = compute_mass_and_cg(pf, job_hw)
    for field_name in bloc4_fields:
        assert getattr(dis_hw, field_name) == getattr(base_hw, field_name)

    # Strict bit-for-bit identity across evaluate_design
    x = default_vector("smooth")
    eval_default = evaluate_design(x, JobConfig())
    eval_disabled = evaluate_design(x, JobConfig(propeller=PropellerConfig(enabled=False)))
    assert eval_default["valid"] and eval_disabled["valid"]
    for key in (
        "mass_kg",
        "struct_mass_kg",
        "x_cg_m",
        "static_margin_pct",
        "endurance_min",
        "CD0",
        "CDi",
        "vmax_ms",
        "vstall_ms",
    ):
        assert eval_disabled[key] == eval_default[key]
    assert np.array_equal(eval_disabled["g"], eval_default["g"])
    assert np.array_equal(eval_disabled["F"], eval_default["F"])

    # Round-trip JSON serialization and legacy dict compatibility without 'propeller'
    job_custom = JobConfig(
        propeller=PropellerConfig(
            enabled=True,
            diameter_m=0.28,
            pitch_m=0.17,
            num_blades=3,
            x_clearance_m=0.04,
            z_offset_m=0.01,
        )
    )
    restored = JobConfig.from_dict(job_custom.to_dict())
    assert restored.propeller.enabled is True
    assert restored.propeller.diameter_m == pytest.approx(0.28)
    assert restored.propeller.num_blades == 3
    assert restored.propeller.x_clearance_m == pytest.approx(0.04)
    assert restored.propeller.z_offset_m == pytest.approx(0.01)

    legacy_restored = JobConfig.from_dict({"param_mode": "smooth"})
    assert legacy_restored.propeller.enabled is False


def test_propeller_cg_backward_shift():
    """Enabling PropellerConfig shifts X_cg aft by at least 15 mm on a 1.2 m span flying wing."""
    pf, _ = _standard_1200mm_wing_planform()
    mission = Mission()
    prop_cfg = PropellerConfig(enabled=True)

    res_off = compute_mass_and_cg(pf, mission, PropellerConfig(enabled=False))
    res_on = compute_mass_and_cg(pf, mission, prop_cfg)

    cg_shift_m = res_on.x_cg - res_off.x_cg
    assert cg_shift_m >= 0.015

    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    assert float(pf.x_le[0]) == 0.0
    x_prop = x_te_root + prop_cfg.x_clearance_m
    x_motor = x_prop - 0.025
    x_esc = x_prop - 0.060

    m_airframe = res_off.total_mass
    m_prop = prop_cfg.prop_mass_kg
    m_motor = prop_cfg.motor_mass_kg
    m_esc = prop_cfg.esc_mass_kg
    m_total_exp = m_airframe + m_prop + m_motor + m_esc
    x_cg_exp = (
        m_airframe * res_off.x_cg + m_prop * x_prop + m_motor * x_motor + m_esc * x_esc
    ) / m_total_exp

    assert res_on.propeller_mass == pytest.approx(m_prop, rel=1e-12)
    assert res_on.motor_mass == pytest.approx(m_motor, rel=1e-12)
    assert res_on.esc_mass == pytest.approx(m_esc, rel=1e-12)
    assert res_on.total_mass == pytest.approx(m_total_exp, rel=1e-12)
    assert res_on.x_prop_m == pytest.approx(x_prop, rel=1e-12)
    assert res_on.x_cg == pytest.approx(x_cg_exp, rel=1e-12)
    assert res_on.z_cg == pytest.approx(0.0, abs=1e-12)

    # Non-zero vertical offset raises global Z_cg analytically
    prop_raised = PropellerConfig(enabled=True, z_offset_m=0.04)
    res_raised = compute_mass_and_cg(pf, mission, prop_raised)
    z_cg_exp = (m_airframe * res_off.z_cg + (m_prop + m_motor + m_esc) * 0.04) / m_total_exp
    assert res_raised.z_cg == pytest.approx(z_cg_exp, rel=1e-12)
    assert res_raised.z_cg > res_on.z_cg


def test_propeller_inertia_positive_increase():
    """Rear propulsion masses strictly raise pitch inertia Iyy via Huygens-Steiner theorem."""
    pf, _ = _standard_1200mm_wing_planform()
    mission = Mission()
    prop_cfg = PropellerConfig(enabled=True, z_offset_m=0.02)

    res_off = compute_mass_and_cg(pf, mission, PropellerConfig(enabled=False))
    res_on = compute_mass_and_cg(pf, mission, prop_cfg)

    assert res_on.i_yy > res_off.i_yy
    assert res_on.i_zz > res_off.i_zz
    assert res_on.i_xx > res_off.i_xx

    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    x_prop = x_te_root + prop_cfg.x_clearance_m
    x_motor = x_prop - 0.025
    x_esc = x_prop - 0.060
    z_prop = prop_cfg.z_offset_m

    m_airframe = res_off.total_mass
    expected_iyy = (
        res_off.i_yy
        + m_airframe * ((res_off.x_cg - res_on.x_cg) ** 2 + (res_off.z_cg - res_on.z_cg) ** 2)
        + prop_cfg.prop_mass_kg * ((x_prop - res_on.x_cg) ** 2 + (z_prop - res_on.z_cg) ** 2)
        + prop_cfg.motor_mass_kg * ((x_motor - res_on.x_cg) ** 2 + (z_prop - res_on.z_cg) ** 2)
        + prop_cfg.esc_mass_kg * ((x_esc - res_on.x_cg) ** 2 + (z_prop - res_on.z_cg) ** 2)
    )
    assert res_on.i_yy == pytest.approx(expected_iyy, rel=1e-12)

    # Increasing x_clearance_m further aft strictly increases pitch and yaw moments of inertia
    res_further = compute_mass_and_cg(
        pf, mission, PropellerConfig(enabled=True, x_clearance_m=0.08, z_offset_m=0.02)
    )
    assert res_further.i_yy > res_on.i_yy
    assert res_further.i_zz > res_on.i_zz

    # Compatibility with vertical fins enabled
    fin_cfg = FinConfig(enabled=True, layout="central")
    res_fins_only = compute_mass_and_cg(pf, fin_cfg, mission)
    res_fins_prop = compute_mass_and_cg(pf, fin_cfg, mission, propeller=prop_cfg)
    assert res_fins_prop.total_mass > res_fins_only.total_mass
    assert res_fins_prop.x_cg > res_fins_only.x_cg
    assert res_fins_prop.i_yy > res_fins_only.i_yy


def test_propeller_geometry_clearance_validation():
    """PropellerConfig and evaluate_design enforce x_clearance_m >= 0.015 m and ground clearance."""
    with pytest.raises(ValueError, match="x_clearance_m"):
        PropellerConfig(enabled=True, x_clearance_m=0.010)
    with pytest.raises(ValueError, match="x_clearance_m"):
        PropellerConfig(enabled=False, x_clearance_m=0.0149)

    # Boundary x_clearance_m == 0.015 m is valid
    boundary_prop = PropellerConfig(enabled=True, x_clearance_m=0.015)
    assert boundary_prop.x_clearance_m == pytest.approx(0.015)
    assert validate_propeller_clearance(boundary_prop) == pytest.approx(
        (-0.5 * boundary_prop.diameter_m) - DEFAULT_Z_GROUND_M
    )

    # Mutating x_clearance_m below 0.015 m is caught by validate_propeller_clearance and evaluate_design
    mutated = PropellerConfig(enabled=True)
    mutated.x_clearance_m = 0.010
    with pytest.raises(ValueError, match=r"0\.015"):
        validate_propeller_clearance(mutated)

    _, x = _standard_1200mm_wing_planform()
    job_bad_clear = JobConfig(propeller=mutated)
    res_bad_clear = evaluate_design(x, job_bad_clear)
    assert res_bad_clear["valid"] is False
    assert res_bad_clear["feasible"] is False
    assert "ValueError" in res_bad_clear["error"]

    # Insufficient ground clearance triggers ValueError and marks design invalid in evaluate_design
    low_prop = PropellerConfig(enabled=True, diameter_m=0.35, z_offset_m=0.0, ground_clearance_min_m=0.04)
    with pytest.raises(ValueError, match="Garde au sol"):
        validate_propeller_clearance(low_prop)

    res_low_prop = evaluate_design(x, JobConfig(propeller=low_prop))
    assert res_low_prop["valid"] is False
    assert res_low_prop["feasible"] is False
    assert "ValueError" in res_low_prop["error"]

    # Valid propeller configuration evaluates cleanly
    res_valid = evaluate_design(x, JobConfig(propeller=PropellerConfig(enabled=True)))
    assert res_valid["valid"] is True, res_valid["error"]

    # Invalid blade count, hub ratio, negative masses, tilt angle, and NaN
    with pytest.raises(ValueError):
        PropellerConfig(num_blades=1)
    with pytest.raises(ValueError):
        PropellerConfig(num_blades=5)
    with pytest.raises(ValueError):
        PropellerConfig(num_blades=True)  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        PropellerConfig(diameter_m=0.20, hub_diameter_m=0.20)
    with pytest.raises(ValueError):
        PropellerConfig(motor_mass_kg=-0.01)
    with pytest.raises(ValueError):
        PropellerConfig(thrust_tilt_deg=60.0)
    with pytest.raises(ValueError):
        PropellerConfig(diameter_m=float("nan"))
