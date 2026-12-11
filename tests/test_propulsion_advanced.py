"""Regression tests for the opt-in civil electric propulsion model."""

from __future__ import annotations

import pytest

from droneopt.config import JetConfig, JobConfig
from droneopt.propulsion import constant_power_edf, edf_jet_power_for_thrust


def test_edf_momentum_thrust_decay() -> None:
    """Check reference thrust, Froude efficiency and the energy balance."""
    static_thrust, static_exit_speed = 59.0, 98.0
    rho = 1.225
    area = static_thrust / (rho * static_exit_speed**2)
    power = 0.5 * static_thrust * static_exit_speed
    static = constant_power_edf(0.0, rho, area, power)
    cruise = constant_power_edf(50.0, rho, area, power)
    assert static.thrust_n == pytest.approx(59.0)
    assert cruise.thrust_n == pytest.approx(36.95, abs=0.1)
    assert cruise.propulsive_efficiency == pytest.approx(0.639, abs=0.001)
    assert edf_jet_power_for_thrust(cruise.thrust_n, 50.0, rho, area) == pytest.approx(power)
    assert cruise.thrust_n * 50.0 == pytest.approx(power * cruise.propulsive_efficiency)


def test_edf_model_roundtrip_keeps_legacy_default() -> None:
    """Keep the momentum model opt-in and restore legacy jobs as before."""
    old = JobConfig.from_dict({"jet": {"enabled": True, "subtype": "edf", "exhaust_velocity_ms": 98.0}})
    expected = old.jet.thrust_static_n * (1 - 50.0 / 98.0)
    assert old.jet.available_thrust_n(50.0) == pytest.approx(expected)
    jet = JetConfig(
        enabled=True,
        subtype="edf",
        edf_constant_jet_power=True,
        thrust_static_n=59.0,
        exhaust_velocity_ms=98.0,
    )
    restored = JobConfig.from_dict(JobConfig(jet=jet).to_dict()).jet
    assert restored.available_thrust_n(50.0) == pytest.approx(36.95, abs=0.1)
    assert restored.edf_electric_power_w(36.95, 50.0) == pytest.approx(
        0.5 * 59.0 * 98.0 / jet.edf_efficiency,
        rel=0.003,
    )


@pytest.mark.parametrize(
    "speed, density, area, power",
    [
        (-1.0, 1.225, 0.01, 100.0),
        (0.0, 0.0, 0.01, 100.0),
        (0.0, 1.225, 0.0, 100.0),
        (0.0, 1.225, 0.01, float("nan")),
    ],
)
def test_edf_rejects_invalid_inputs(speed: float, density: float, area: float, power: float) -> None:
    """Reject invalid inputs before attempting the cubic solve."""
    with pytest.raises(ValueError):
        constant_power_edf(speed, density, area, power)


def test_edf_budget_caps_available_thrust() -> None:
    """Check that the available-thrust and required-power curves are inverses."""
    jet = JetConfig(subtype="edf", edf_constant_jet_power=True, thrust_static_n=59.0, exhaust_velocity_ms=98.0)
    limited = jet.available_thrust_n(36.0, edf_power_limit_w=450.0)
    assert 0 < limited < jet.available_thrust_n(36.0)
    assert jet.edf_electric_power_w(limited, 36.0) == pytest.approx(450.0)
    assert jet.available_thrust_n(36.0, edf_power_limit_w=0) == 0


def test_edf_properties_editor_preserves_choice(qtbot) -> None:
    """Switch the EDF model through the same control used in the Studio."""
    from droneopt.desktop.editors.properties_editor import PropertiesEditor

    editor = PropertiesEditor(JobConfig(jet=JetConfig(enabled=True, subtype="edf")))
    qtbot.addWidget(editor)
    editor.chk_edf_momentum.setChecked(True)
    assert editor.job_config.jet.uses_edf_momentum
    editor.chk_edf_momentum.setChecked(False)
    assert not editor.job_config.jet.uses_edf_momentum


def test_edf_model_is_used_in_flight_evaluation() -> None:
    """Verify electrical power accounting at the reported endurance speed."""
    from droneopt.aero import isa
    from droneopt.evaluate import evaluate_design

    jet = JetConfig(
        enabled=True,
        subtype="edf",
        edf_constant_jet_power=True,
        thrust_static_n=24.0,
        exhaust_velocity_ms=80.0,
    )
    job = JobConfig(jet=jet)
    job.mission.p_max_elec_w = 1200.0
    metrics = evaluate_design(job.start(), job)
    assert metrics["valid"], metrics["error"]
    rho, _ = isa(job.mission.altitude_m)
    required = jet.edf_electric_power_w(metrics["drag_N"], metrics["v_endurance_ms"], rho)
    assert metrics["power_W"] == pytest.approx(required + job.mission.p_avionics_w)
    assert metrics["endurance_min"] == pytest.approx(
        60 * job.mission.battery_wh * job.mission.battery_usable / metrics["power_W"]
    )


def test_adkins_liebeck_bemt_and_actdisk_export(tmp_path) -> None:
    """Converge an eight-inch civil rotor and verify the external SU2 load table."""
    import numpy as np
    from scipy.integrate import trapezoid

    from droneopt.propulsion import design_civil_propeller

    point = design_civil_propeller(
        diameter_m=0.2032,
        hub_diameter_m=0.035,
        blades=2,
        rpm=8500.0,
        thrust_n=3.0,
        speed_ms=14.0,
        density_kg_m3=1.225,
        section_cl=0.6,
        section_cd=0.015,
        section_alpha_deg=5.0,
    )
    assert point.thrust_coefficient * 1.225 * (8500 / 60) ** 2 * 0.2032**4 == pytest.approx(3.0)
    assert (
        0
        < point.propulsive_efficiency
        == pytest.approx(point.advance_ratio * point.thrust_coefficient / point.power_coefficient)
    )
    assert point.propulsive_efficiency < 1
    assert np.all(point.chord_m[:-1] > 0) and point.chord_m[-1] == pytest.approx(0.0)
    path = tmp_path / "ActuatorDisk.dat"
    point.write_actuator_disk(path, inlet="actdisk_inlet", outlet="actdisk_outlet", center_m=(0.0, 0.0, 0.0))
    lines = path.read_text().splitlines()
    assert lines[:3] == ["MARKER_ACTDISK= actdisk_inlet actdisk_outlet", "CENTER= 0 0 0", "AXIS= 1 0 0"]
    data = np.loadtxt(lines[7:])
    assert lines[5] == f"NROW= {len(data)}" and data.shape[1] == 4
    assert trapezoid(data[:, 1], x=data[:, 0]) == pytest.approx(point.thrust_coefficient)
    assert trapezoid(data[:, 2], x=data[:, 0]) == pytest.approx(point.power_coefficient)


def test_su2_civil_actuator_disk_config_markers(tmp_path) -> None:
    """Check civil rotor settings and the exact boundary-marker set."""
    from droneopt.cfd_runner import CFDConfig, compute_rans_boundary_conditions, write_su2_cfg
    from droneopt.cfd_su2_mesh import validate_su2_cfg_markers
    from droneopt.config import PropellerConfig

    cfg = CFDConfig(design_id="civil_disk", v_inf_ms=14.0)
    markers = {"WALL": 20, "FARFIELD": 20, "actdisk_inlet": 4, "actdisk_outlet": 4}
    path = write_su2_cfg(
        tmp_path,
        cfg,
        compute_rans_boundary_conditions(cfg, ref_chord_m=0.3),
        s_ref=0.4,
        c_ref=0.3,
        x_cg_m=0.1,
        propeller=PropellerConfig(enabled=True),
        actdisk_type="VARIABLE_LOAD",
        available_markers=set(markers),
    )
    lines = set(path.read_text().splitlines())
    assert {
        "ACTDISK_TYPE= VARIABLE_LOAD",
        "SYSTEM_MEASUREMENTS= SI",
        "ACTDISK_FILENAME= ActuatorDisk.dat",
        "CONV_FIELD= DRAG",
        "MARKER_ACTDISK= ( actdisk_inlet, actdisk_outlet, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 )",
    } <= lines
    validate_su2_cfg_markers(path, {"markers": markers})
    with pytest.raises(RuntimeError, match="actdisk_outlet"):
        fewer = {key: count for key, count in markers.items() if key != "actdisk_outlet"}
        validate_su2_cfg_markers(path, {"markers": fewer})
