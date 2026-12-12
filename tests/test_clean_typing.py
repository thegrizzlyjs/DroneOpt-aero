"""Unit tests for strict input typing, validation, and the UI service layer."""

from __future__ import annotations

import ast
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pandas as pd
import pytest

from droneopt.config import (
    AirfoilProfile,
    Algo,
    BatteryComponent,
    BoundSpec,
    Constraints,
    JobConfig,
    MassBreakdown,
    MassComponent,
    Mission,
    Planform,
    Resolution,
    WingDesign,
    decode,
    default_vector,
    planform,
)
from droneopt.service import (
    apply_bounds_rows,
    apply_mass_inventory_rows,
    bounds_table_rows,
    evaluate_start_design,
    import_job_config_bytes,
    load_run_analysis,
    parse_progress_metrics,
    prepare_export_bundle,
    select_compromise,
)


def test_wing_design_rejects_negative_chords_and_invalid_geometry():
    """Negative chords, non-positive span, or out-of-range sweeps must raise ValueError."""
    with pytest.raises(ValueError):
        WingDesign(
            span=1.6,
            chords=np.array([0.36, -0.10, 0.24, 0.17, 0.10]),
            sweeps=np.array([24.0, 24.0, 24.0, 24.0]),
            twists=np.array([0.0, -0.5, -1.5, -2.5, -3.5]),
            camber=0.015,
            reflex=0.01,
        )

    with pytest.raises(ValueError):
        WingDesign(
            span=0.0,
            chords=np.array([0.36, 0.30, 0.24, 0.17, 0.10]),
            sweeps=np.array([24.0, 24.0, 24.0, 24.0]),
            twists=np.array([0.0, -0.5, -1.5, -2.5, -3.5]),
            camber=0.015,
            reflex=0.01,
        )

    x_bad = default_vector("legacy")
    x_bad[2] = -0.05
    with pytest.raises(ValueError):
        decode(x_bad, "legacy")


def test_airfoil_profile_rejects_invalid_values():
    """Profile thickness, camber, reflex, and station count are strictly validated."""
    with pytest.raises(ValueError):
        AirfoilProfile(thickness_ratio=-0.1)
    with pytest.raises(ValueError):
        AirfoilProfile(thickness_ratio=0.6)
    with pytest.raises(ValueError):
        AirfoilProfile(camber=-0.01)
    with pytest.raises(ValueError):
        AirfoilProfile(reflex=1.5)
    with pytest.raises(ValueError):
        AirfoilProfile(n_points=2)


def test_battery_and_mass_breakdown_reject_invalid_ranges():
    """Invalid battery envelopes, negative coordinates, and negative masses are rejected."""
    with pytest.raises(ValueError):
        BatteryComponent(x_min_m=0.30, x_max_m=0.20, x_m=0.25)
    with pytest.raises(ValueError):
        BatteryComponent(x_min_m=-0.05, x_max_m=0.20, x_m=0.10)
    with pytest.raises(ValueError):
        BatteryComponent(x_min_m=0.05, x_max_m=0.20, x_m=0.25)
    with pytest.raises(ValueError):
        BatteryComponent(dim_x_m=0.0)
    with pytest.raises(ValueError):
        MassComponent(mass_kg=-0.5)

    mb = MassBreakdown()
    rows = mb.to_rows()
    rows[0]["Masse (kg)"] = -1.0
    with pytest.raises(ValueError):
        mb.update_from_rows(rows)


def test_mission_constraints_and_job_bounds_reject_aberrant_values():
    """Mission, Constraints, Resolution, Algo, BoundSpec, and JobConfig reject invalid inputs."""
    with pytest.raises(ValueError):
        Mission(fixed_mass_kg=0.0)
    with pytest.raises(ValueError):
        Mission(battery_usable=1.2)
    with pytest.raises(ValueError):
        Mission(endurance_speed_mode="invalid")
    with pytest.raises(ValueError):
        Constraints(sm_min=0.2, sm_max=0.1)
    with pytest.raises(ValueError):
        Constraints(cg_min_frac=-0.1, cg_max_frac=0.5)
    with pytest.raises(ValueError):
        Constraints(stall_margin=1.0)
    with pytest.raises(ValueError):
        Resolution(spanwise=0, chordwise=4)
    with pytest.raises(ValueError):
        Algo(pop_size=1)
    with pytest.raises(ValueError):
        BoundSpec(lo=1.0, hi=0.5, start=0.8)
    with pytest.raises(ValueError):
        JobConfig(bounds={"c0": [-0.1, 0.5, 0.3, False]})


def test_decode_and_planform_return_typed_dataclasses_with_mapping_compat():
    """decode() and planform() return WingDesign and Planform supporting both attr and key access."""
    d = decode(default_vector("smooth"), "smooth")
    assert isinstance(d, WingDesign)
    assert d.span == d["span"]
    p = planform(d)
    assert isinstance(p, Planform)
    assert p["S"] == p.S


def test_service_layer_helpers_and_compromise_export(tmp_path: Path):
    """Service layer handles bounds, mass inventory, progress, compromise, and export."""
    job = JobConfig()
    start_res = evaluate_start_design(job)
    assert start_res["valid"]
    assert isinstance(start_res["violated_constraints"], list)
    assert all(isinstance(name, str) for name in start_res["violated_constraints"])

    rows = bounds_table_rows(job)
    assert len(rows) == 11
    assert apply_bounds_rows(job, rows) == []

    inv_rows = job.mass_breakdown.to_rows()
    inv_rows[0]["Masse (kg)"] = -0.2
    err = apply_mass_inventory_rows(job, inv_rows)
    assert err is not None

    pm = parse_progress_metrics({"gen": 5, "n_gen": 10, "evals": 100, "elapsed_s": 120.0, "status": "running"})
    assert pm["fraction"] == 0.5
    assert pm["elapsed_min"] == 2.0

    with pytest.raises(ValueError):
        import_job_config_bytes(b"[]")

    # Build a minimal completed run directory
    run_dir = tmp_path / "run1"
    run_dir.mkdir()
    job.to_json(str(run_dir / "job.json"))
    x = default_vector("smooth")
    from droneopt.evaluate import evaluate_design

    res = evaluate_design(x, job)
    row = dict(
        zip(["span", "c0", "r1", "r2", "r3", "r4", "sweep_inner", "sweep_outer", "tw_tip", "camber", "reflex"], x)
    )
    row.update({k: res[k] for k in res if isinstance(res[k], (int, float, bool))})
    row["feasible"] = True
    row["valid"] = True
    hist = pd.DataFrame([row])

    analysis = load_run_analysis(run_dir, hist)
    comp = select_compromise(analysis, dict.fromkeys(job.objectives, 1.0), "tchebycheff", {})
    assert comp is not None
    bundle = prepare_export_bundle(comp["chosen_state"], tmp_path)
    assert len(bundle["stl_bytes"]) > 84
    assert bundle["cg_mm"] > 0


def test_desktop_launchers_have_no_direct_calculations():
    """Keep numerical evaluation and geometry imports out of the GUI launchers."""
    root = Path(__file__).parents[1]
    launchers = (
        root / "run_desktop.py",
        root / "droneopt" / "__main__.py",
        root / "droneopt" / "desktop" / "launcher.py",
    )
    tree = ast.parse("\n".join(path.read_text(encoding="utf-8") for path in launchers))
    imported_modules: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_modules.update(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_modules.add(node.module)
    forbidden = {
        "numpy",
        "pyvista",
        "droneopt.evaluate",
        "droneopt.geometry",
        "droneopt.geometry_3d",
        "droneopt.cfd_runner",
        "droneopt.aero",
        "droneopt.structure",
    }
    assert not (imported_modules & forbidden)
