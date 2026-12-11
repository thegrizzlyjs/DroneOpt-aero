"""Unit and physical tests for Bloc 6 Step 3: parametric FinConfig and mass/inertia balance."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest

from droneopt.config import (
    CfdSelectionCriteria,
    FinConfig,
    JobConfig,
    Mission,
    OptimizationConfig,
    WingDesign,
    decode,
    default_vector,
    planform,
)
from droneopt.selection import CfdSelectionCriteria as SelectionCfdCriteria
from droneopt.structure import compute_base_wing_mass, compute_mass_breakdown


def test_fin_disabled_strict_non_regression_with_bloc4():
    """FinConfig(enabled=False) yields identical mass, CG, and inertia to Bloc 4 baseline within 1e-12."""
    default_fins = FinConfig()
    assert default_fins.enabled is False
    assert OptimizationConfig is JobConfig
    assert CfdSelectionCriteria is SelectionCfdCriteria

    job = JobConfig()
    assert job.fins.enabled is False
    assert job.mission.areal_structural_density == pytest.approx(job.mission.skin_density_kg_m2)

    pf = planform(decode(default_vector("smooth"), "smooth"))
    base = compute_base_wing_mass(pf, job.mission)
    with_disabled = compute_mass_breakdown(pf, FinConfig(enabled=False), job.mission)
    with_none = compute_mass_breakdown(pf, None, job.mission)

    for field_name in (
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
    ):
        assert getattr(with_disabled, field_name) == pytest.approx(getattr(base, field_name), abs=1e-12)
        assert getattr(with_none, field_name) == pytest.approx(getattr(base, field_name), abs=1e-12)
    assert with_disabled.fin_mass == 0.0

    # Also verify strict identity with external hardware MassBreakdown enabled
    hw_path = Path(__file__).parents[1] / "config_materiel.json"
    job_hw = JobConfig()
    job_hw.load_hardware_json(hw_path)
    base_hw = compute_base_wing_mass(pf, job_hw.mission, mass_breakdown=job_hw.mass_breakdown)
    dis_hw = compute_mass_breakdown(
        pf, FinConfig(enabled=False), job_hw.mission, mass_breakdown=job_hw.mass_breakdown
    )
    assert dis_hw.total_mass == pytest.approx(base_hw.total_mass, abs=1e-12)
    assert dis_hw.x_cg == pytest.approx(base_hw.x_cg, abs=1e-12)
    assert dis_hw.i_zz == pytest.approx(base_hw.i_zz, abs=1e-12)

    # Round-trip serialization and backward compatibility for dicts without 'fins'
    job_custom = JobConfig(
        fins=FinConfig(enabled=True, layout="twin", span_fraction=0.55, height_m=0.14),
        cfd_criteria=CfdSelectionCriteria(max_cl_drop_pct=20.0),
    )
    restored = JobConfig.from_dict(job_custom.to_dict())
    assert restored.fins.enabled is True
    assert restored.fins.layout == "twin"
    assert restored.fins.span_fraction == pytest.approx(0.55)
    assert restored.cfd_criteria.max_cl_drop_pct == pytest.approx(20.0)

    legacy_restored = JobConfig.from_dict({"param_mode": "smooth"})
    assert legacy_restored.fins.enabled is False


def test_central_trailing_edge_fin_shifts_cg_aft_and_increases_izz():
    """A central fin near the trailing edge shifts X_cg aft, raises Z_cg, and increases I_zz."""
    pf = planform(decode(default_vector("smooth"), "smooth"))
    mission = Mission()
    base = compute_base_wing_mass(pf, mission)

    fin_cfg = FinConfig(
        enabled=True,
        layout="central",
        span_fraction=0.0,
        x_offset_fraction=0.85,
        height_m=0.18,
        root_chord_m=0.14,
        taper_ratio=0.6,
        cant_deg=0.0,
    )
    res = compute_mass_breakdown(pf, fin_cfg, mission)

    s_fin_exp = 0.5 * 0.18 * 0.14 * (1.0 + 0.6)
    s_wet_exp = 2.0 * s_fin_exp
    m_fin_exp = s_wet_exp * mission.skin_density_kg_m2
    c_mac_fin = (2.0 / 3.0) * 0.14 * (1.0 + 0.6 + 0.36) / 1.6
    x_fin_le = pf.get_x_at_span(0.0) + 0.85 * pf.get_chord_at_span(0.0)
    x_cg_fin_exp = x_fin_le + 0.4 * c_mac_fin
    z_cg_fin_exp = 0.45 * 0.18

    assert res.s_fin_m2 == pytest.approx(s_fin_exp)
    assert res.s_wet_fins_m2 == pytest.approx(s_wet_exp)
    assert res.fin_mass == pytest.approx(m_fin_exp)
    assert res.total_mass == pytest.approx(base.total_mass + m_fin_exp)
    assert res.x_cg_fin_m == pytest.approx(x_cg_fin_exp)
    assert res.z_cg_fin_m == pytest.approx(z_cg_fin_exp)

    # Trailing-edge fin must pull global CG strictly aft and upward, and raise Ixx/Iyy/Izz
    assert res.x_cg_fin_m > base.x_cg
    assert res.x_cg > base.x_cg
    assert res.z_cg > base.z_cg
    assert res.y_cg == pytest.approx(0.0, abs=1e-12)
    assert res.i_xx > base.i_xx
    assert res.i_yy > base.i_yy
    assert res.i_zz > base.i_zz

    expected_x_cg = (base.total_mass * base.x_cg + m_fin_exp * x_cg_fin_exp) / (base.total_mass + m_fin_exp)
    expected_i_zz = (
        base.i_zz
        + base.total_mass * (base.x_cg - expected_x_cg) ** 2
        + m_fin_exp * (x_cg_fin_exp - expected_x_cg) ** 2
    )
    assert res.x_cg == pytest.approx(expected_x_cg, rel=1e-12)
    assert res.i_zz == pytest.approx(expected_i_zz, rel=1e-12)


def test_twin_vs_central_fin_mass_symmetry_and_outboard_inertia():
    """Twin layout doubles single-fin mass symmetrically; outboard placement raises Ixx & Izz."""
    # Straight rectangular wing so local chord and LE X do not vary along span
    rect = WingDesign(
        span=1.60,
        chords=np.array([0.30, 0.30, 0.30, 0.30, 0.30]),
        sweeps=np.array([0.0, 0.0, 0.0, 0.0]),
        twists=np.zeros(5),
        camber=0.015,
        reflex=0.010,
    )
    pf = planform(rect)
    mission = Mission()

    common_kwargs = {
        "enabled": True,
        "x_offset_fraction": 0.70,
        "height_m": 0.15,
        "root_chord_m": 0.12,
        "taper_ratio": 0.6,
        "cant_deg": 0.0,
    }
    central = compute_mass_breakdown(pf, FinConfig(layout="central", span_fraction=0.0, **common_kwargs), mission)
    twin_in = compute_mass_breakdown(pf, FinConfig(layout="twin", span_fraction=0.25, **common_kwargs), mission)
    twin_out = compute_mass_breakdown(pf, FinConfig(layout="twin", span_fraction=0.75, **common_kwargs), mission)

    assert twin_in.s_fin_m2 == pytest.approx(central.s_fin_m2, rel=1e-12)
    assert twin_in.s_wet_fins_m2 == pytest.approx(2.0 * central.s_wet_fins_m2, rel=1e-12)
    assert twin_in.fin_mass == pytest.approx(2.0 * central.fin_mass, rel=1e-12)
    assert twin_in.y_cg == pytest.approx(0.0, abs=1e-12)
    assert twin_out.y_cg == pytest.approx(0.0, abs=1e-12)

    # Moving twin fins outboard on a straight wing keeps X_cg, Z_cg, and I_yy unchanged while raising I_xx and I_zz
    assert twin_out.x_cg == pytest.approx(twin_in.x_cg, rel=1e-12)
    assert twin_out.z_cg == pytest.approx(twin_in.z_cg, rel=1e-12)
    assert twin_out.i_yy == pytest.approx(twin_in.i_yy, rel=1e-12)

    y_in = pf.get_y_at_span(0.25)
    y_out = pf.get_y_at_span(0.75)
    expected_delta_i = twin_in.fin_mass * (y_out**2 - y_in**2)
    assert twin_out.i_xx - twin_in.i_xx == pytest.approx(expected_delta_i, rel=1e-12)
    assert twin_out.i_zz - twin_in.i_zz == pytest.approx(expected_delta_i, rel=1e-12)


def test_fin_config_validation_rejects_invalid_parameters():
    """FinConfig validates layout, bounds, geometry dimensions, and airfoil name."""
    with pytest.raises(ValueError):
        FinConfig(layout="triple")  # type: ignore[arg-type]
    with pytest.raises(ValueError):
        FinConfig(span_fraction=-0.1)
    with pytest.raises(ValueError):
        FinConfig(span_fraction=1.2)
    with pytest.raises(ValueError):
        FinConfig(height_m=0.0)
    with pytest.raises(ValueError):
        FinConfig(root_chord_m=-0.05)
    with pytest.raises(ValueError):
        FinConfig(taper_ratio=0.0)
    with pytest.raises(ValueError):
        FinConfig(sweep_deg=85.0)
    with pytest.raises(ValueError):
        FinConfig(cant_deg=85.0)
    with pytest.raises(ValueError):
        FinConfig(airfoil_name="  ")
    with pytest.raises(ValueError):
        FinConfig(height_m=float("nan"))
