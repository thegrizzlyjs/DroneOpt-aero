"""Regression cases for normalized technical datasheets."""

import json
from typing import Any

import pytest

from droneopt.io.airfoil_parser import parse_airfoil
from droneopt.io.datasheet_importer import import_datasheet
from droneopt.io.validators import physical_diagnostics


def test_json_yaml_csv_roundtrip_and_equivalence() -> None:
    """Normalize equivalent motor specifications and round-trip the result."""
    data = {"kind": "motor", "name": "EDF civil", "motor": {"static_thrust_n": "1000 gf"}}
    spec = import_datasheet(json.dumps(data).encode(), "motor.json")
    yaml = b'kind: motor\nname: EDF civil\nmotor:\n  static_thrust_n: "1 kgf"\n'
    csv = b"kind;name;motor.static_thrust_n\nmotor;EDF civil;1,0 kgf\n"
    assert spec == import_datasheet(yaml, "motor.yaml") == import_datasheet(csv, "motor.csv")
    assert spec.motor is not None
    assert spec.motor.static_thrust_n == pytest.approx(9.80665)
    assert import_datasheet(spec.model_dump_json().encode(), "saved.json") == spec


def test_apc_per3_and_uiuc_propeller_parsing() -> None:
    """Read imperial performance and unitless geometry and interpolate the polar."""
    apc = b""" PROP RPM = 5000
 V J Pe Ct Cp PWR Torque Thrust
 (mph) (-) (-) (-) (-) (Hp) (In-lbf) (lbf)
 0 0 0 .11 .052 .1 2 3
 10 .4 .8 .08 .04 .09 1.8 2
 """
    spec = import_datasheet(apc, "PER3_8x4.dat")
    assert spec.performance[1].speed_ms == pytest.approx(4.4704)
    assert spec.performance[0].thrust_n == pytest.approx(13.34466485)
    assert spec.interpolate_polar(5000, 0.2) == pytest.approx((0.095, 0.046, 0.4))
    geometry = import_datasheet(b"r/R c/R beta\n0.25 .14 28\n0.75 .09 15\n", "geometry.txt")
    assert geometry.blade[1].chord_ratio == pytest.approx(0.09)


def test_selig_and_lednicer_airfoil_parser() -> None:
    """Normalize and deduplicate both common airfoil coordinate layouts."""
    selig = "Selig\n3 0\n2 .2 # upper\n1 0\n1 0\n2 -.1\n3 0\n"
    lednicer = "Lednicer\n3. 3.\n\n1 0\n2 .2\n3 0\n\n1 0\n2 -.1\n3 0\n"
    a, b = parse_airfoil(selig), parse_airfoil(lednicer)
    assert a.layout == "selig" and b.layout == "lednicer"
    assert a.coordinates == b.coordinates
    assert [x for x, _ in a.coordinates].count(0) == 1
    assert [x for x, _ in a.coordinates].count(1) == 1


def test_pint_unit_mismatch_and_physical_bounds_rejection() -> None:
    """Reject invalid dimensions, negative thrust and incompatible geometry."""
    for thrust in ["10 kg", "-2 N"]:
        with pytest.raises(ValueError):
            import_datasheet(json.dumps({"kind": "motor", "motor": {"static_thrust_n": thrust}}).encode(), "bad.json")
    data: dict[str, Any] = {
        "aircraft": {"mtow_kg": 1, "component_masses_kg": [1.1], "local_thickness_m": ".1 m", "tail_max_angle_deg": 13},
        "motor": {"outer_diameter_m": "110 mm", "integration_mode": "fully_embedded"},
    }
    with pytest.raises(ValueError, match=r"mass_budget.*engine_fit"):
        import_datasheet(json.dumps(data).encode(), "bad.json")
    data["aircraft"]["component_masses_kg"] = [0.8]
    data["motor"]["outer_diameter_m"] = ".08 m"
    spec = import_datasheet(json.dumps(data).encode(), "ok.json")
    assert {(d.severity, d.code) for d in physical_diagnostics(spec)} == {("WARNING", "boattail")}


def test_localized_bench_and_fuel_units() -> None:
    """Convert decimal-comma bench readings and both forms of fuel flow."""
    spec = import_datasheet(
        b"Throttle (%);Voltage (V);Current (A);Power (W);Thrust (g);RPM;Eff. (g/W)\n50,0;12,0;2,5;30;120;5000;4,0\n",
        "bench.csv",
    )
    point = spec.performance[0]
    assert point.throttle == pytest.approx(0.5)
    assert point.thrust_n == pytest.approx(1.176798)
    assert point.thrust_per_power_n_w == pytest.approx(0.0392266)
    assert physical_diagnostics(spec)[0].code == "static_bench"
    motor = import_datasheet(
        b'{"kind":"motor","motor":{"fuel_flow_kg_s":"60 ml/min","tsfc_kg_per_n_h":"1 lb/(lbf*h)"}}',
        "motor.json",
        fuel_density_kg_l=0.8,
    ).motor
    assert motor is not None
    assert motor.fuel_flow_kg_s == pytest.approx(0.0008)
    assert motor.tsfc_kg_per_n_h == pytest.approx(0.101972, abs=1e-6)


def test_yaml_project_defaults_and_versioned_roundtrip(tmp_path) -> None:
    """Load an older project with defaults and preserve opaque report fields."""
    from droneopt.config import JobConfig

    path = tmp_path / "projet.yaml"
    path.write_text("schema_version: '2.0'\nkind: aircraft\nproject:\n  name: Vol civil\n", encoding="utf-8")
    config = JobConfig.from_json(str(path))
    assert config.name == "Vol civil"
    assert config.mission == JobConfig().mission
    report = import_datasheet(
        b'{"schema_version":"2.0","kind":"cfd","records":[{"cd":0.012,"custom":{"tag":"run"}}]}',
        "results.json",
    )
    assert import_datasheet(report.model_dump_json().encode(), "normalized.json") == report


def test_pdf_mapping_is_review_only() -> None:
    """Extract native PDF text and require explicit review."""
    import io

    pdf = pytest.importorskip("pypdf")
    from pypdf.generic import DictionaryObject, NameObject, StreamObject

    writer = pdf.PdfWriter()
    page = writer.add_blank_page(width=400, height=400)
    font = DictionaryObject(
        {
            NameObject("/Type"): NameObject("/Font"),
            NameObject("/Subtype"): NameObject("/Type1"),
            NameObject("/BaseFont"): NameObject("/Helvetica"),
        }
    )
    page[NameObject("/Resources")] = DictionaryObject(
        {NameObject("/Font"): DictionaryObject({NameObject("/F1"): font})}
    )
    stream = StreamObject()
    stream.set_data(b"BT /F1 14 Tf 50 350 Td (Static thrust: 4 N) Tj 0 -25 Td (Length [mm] 25) Tj ET")
    page[NameObject("/Contents")] = stream
    buffer = io.BytesIO()
    writer.write(buffer)
    spec = import_datasheet(buffer.getvalue(), "civil.pdf")
    assert spec.draft and spec.motor is not None
    assert spec.motor.static_thrust_n == pytest.approx(4.0)
    assert spec.motor.length_m == pytest.approx(0.025)
    assert physical_diagnostics(spec)[0].code == "review_draft"


def test_electrical_fit_and_collision_diagnostics() -> None:
    """Check all independent integration errors before applying an imported datasheet."""
    data = {
        "motor": {"integration_mode": "fully_embedded", "peak_current_a": "30 A", "thermal_clearance_m": "2 mm"},
        "aircraft": {
            "esc_current_a": 35,
            "battery_capacity_ah": "1500 mAh",
            "battery_discharge_c": 15,
            "motor_envelope": {"minimum_m": [0.1, 0.02, 0.01], "maximum_m": [0.2, 0.04, 0.04]},
            "motor_bay": {"minimum_m": [0.08, 0.015, 0.008], "maximum_m": [0.2, 0.05, 0.045]},
            "blade_envelope": {"minimum_m": [0.2, -0.05, -0.05], "maximum_m": [0.21, 0.05, 0.05]},
            "obstacle_envelopes": [{"minimum_m": [0.18, 0.04, 0.03], "maximum_m": [0.25, 0.09, 0.08]}],
            "local_chord_m": ".3 m",
            "trailing_edge_clearance_m": "20 mm",
        },
    }
    spec = import_datasheet(json.dumps(data).encode(), "checks.json", strict=False)
    assert {(d.severity, d.code) for d in physical_diagnostics(spec)} == {
        ("ERROR", "esc_current"),
        ("ERROR", "battery_current"),
        ("ERROR", "engine_envelope"),
        ("ERROR", "blade_collision"),
        ("ERROR", "prop_clearance"),
    }
