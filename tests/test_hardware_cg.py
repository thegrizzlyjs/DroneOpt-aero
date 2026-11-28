"""Tests for external hardware configuration (config_materiel.json) and hard CG constraints."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

ROOT = Path(__file__).parents[1]
sys.path.insert(0, str(ROOT))

from droneopt.config import (
    BatteryBay,
    JobConfig,
    MassBreakdown,
    default_vector,
)
from droneopt.evaluate import evaluate_design
from droneopt.optimizer import run_job


def test_root_config_materiel_json_loads_and_synchronizes():
    """config_materiel.json loads as measured hardware, enables hard CG, and syncs mass."""
    hw_path = ROOT / "config_materiel.json"
    assert hw_path.exists()

    job = JobConfig(param_mode="smooth")
    job.load_hardware_json(hw_path)

    assert job.mass_breakdown.enabled
    assert not job.mass_breakdown.source_is_provisional
    assert job.mass_breakdown.battery_bay is not None
    assert job.constraints.check_physical_cg
    assert job.constraints.cg_tolerance_mac == pytest.approx(0.01)
    assert job.mission.fixed_mass_kg == pytest.approx(job.mass_breakdown.fixed_mass_kg())


def test_hardware_config_rejects_aberrant_values():
    """Invalid masses, oversized batteries, bad bay dimensions, or missing components raise ValueError."""
    base = json.loads((ROOT / "config_materiel.json").read_text(encoding="utf-8"))

    bad_mass = json.loads(json.dumps(base))
    bad_mass["moteur"]["mass_kg"] = -0.1
    with pytest.raises(ValueError):
        MassBreakdown.from_hardware_dict(bad_mass)

    oversized_bat = json.loads(json.dumps(base))
    oversized_bat["batterie"]["dim_y_m"] = oversized_bat["baie_batterie"]["width_m"] + 0.02
    with pytest.raises(ValueError):
        MassBreakdown.from_hardware_dict(oversized_bat)

    too_long_bat = json.loads(json.dumps(base))
    too_long_bat["batterie"]["dim_x_m"] = 0.50
    with pytest.raises(ValueError):
        MassBreakdown.from_hardware_dict(too_long_bat)

    bad_bay = json.loads(json.dumps(base))
    bad_bay["baie_batterie"]["x_min_m"] = 0.30
    bad_bay["baie_batterie"]["x_max_m"] = 0.20
    with pytest.raises(ValueError):
        MassBreakdown.from_hardware_dict(bad_bay)

    missing_comp = json.loads(json.dumps(base))
    del missing_comp["esc"]
    with pytest.raises(ValueError):
        MassBreakdown.from_hardware_dict(missing_comp)


def test_hard_cg_constraint_slides_battery_and_rejects_unachievable_trim():
    """Optimizer evaluation slides the battery inside the bay and rejects designs outside ±1% MAC."""
    x = default_vector("smooth")

    # 1) Baie suffisamment reculée : l'alignement à 0% CMA est possible
    job_ok = JobConfig(param_mode="smooth")
    job_ok.load_hardware_json(ROOT / "config_materiel.json")
    job_ok.mass_breakdown.battery_bay = BatteryBay(
        x_min_m=0.02, x_max_m=0.55, width_m=0.06, height_m=0.04
    )
    job_ok.mass_breakdown.battery.x_min_m = 0.02
    job_ok.mass_breakdown.battery.x_max_m = 0.55
    res_ok = evaluate_design(x, job_ok)
    assert res_ok["valid"], res_ok["error"]
    assert res_ok["battery_position_feasible"]
    assert res_ok["cg_error_mac"] == pytest.approx(0.0, abs=1e-9)
    assert res_ok["g"][13] <= 0.0
    lo, hi = job_ok.mass_breakdown.battery_travel_bounds_m()
    assert lo <= res_ok["battery_x_opt_m"] <= hi

    # 2) Baie trop courte/avancée : impossible d'atteindre ±1% CMA, même si check_physical_cg=False
    job_fail = JobConfig(param_mode="smooth")
    job_fail.load_hardware_json(ROOT / "config_materiel.json")
    job_fail.mass_breakdown.battery_bay = BatteryBay(
        x_min_m=0.01, x_max_m=0.14, width_m=0.06, height_m=0.04
    )
    job_fail.mass_breakdown.battery.x_min_m = 0.01
    job_fail.mass_breakdown.battery.x_max_m = 0.14
    job_fail.mass_breakdown.battery.x_m = 0.075
    job_fail.constraints.check_physical_cg = False  # doit rester une contrainte dure

    res_fail = evaluate_design(x, job_fail)
    assert res_fail["valid"], res_fail["error"]
    assert not res_fail["battery_position_feasible"]
    assert res_fail["cg_error_mac"] > 0.01
    assert res_fail["g"][13] > 0.0
    assert not res_fail["feasible"]


def test_optimizer_hard_rejects_unbalanceable_bay(tmp_path: Path):
    """NSGA-II produces zero feasible designs when the battery bay cannot meet ±1% MAC."""
    job = JobConfig(param_mode="smooth")
    job.load_hardware_json(ROOT / "config_materiel.json")
    job.mass_breakdown.battery_bay = BatteryBay(
        x_min_m=0.01, x_max_m=0.13, width_m=0.06, height_m=0.04
    )
    job.mass_breakdown.battery.x_min_m = 0.01
    job.mass_breakdown.battery.x_max_m = 0.13
    job.mass_breakdown.battery.x_m = 0.07
    job.algo.pop_size = 4
    job.algo.n_gen = 1
    job.algo.n_workers = 1
    job.resolution.spanwise = 4
    job.resolution.chordwise = 3

    outdir = tmp_path / "opt_cg_reject"
    run_job(job, outdir)

    hist = pd.read_csv(outdir / "history.csv")
    assert len(hist) >= 4
    assert int(hist["feasible"].sum()) == 0


def test_job_config_round_trip_with_battery_bay_and_legacy_compat():
    """BatteryBay survives JobConfig serialization; legacy dicts without battery_bay still load."""
    job = JobConfig(param_mode="smooth")
    job.load_hardware_json(ROOT / "config_materiel.json")
    restored = JobConfig.from_dict(job.to_dict())
    assert restored.mass_breakdown.battery_bay is not None
    assert restored.mass_breakdown.battery_bay.x_max_m == pytest.approx(0.28)
    assert not restored.mass_breakdown.source_is_provisional

    legacy_dict = {"param_mode": "smooth", "mass_breakdown": {"enabled": True}}
    legacy_job = JobConfig.from_dict(legacy_dict)
    assert legacy_job.mass_breakdown.battery_bay is None
    assert legacy_job.mass_breakdown.enabled


def test_app_loads_config_materiel_button():
    """The Streamlit UI loads config_materiel.json via its dedicated button without error."""
    app = AppTest.from_file(str(ROOT / "app.py"), default_timeout=30).run()
    assert not app.exception

    app.button(key="load_default_hardware_btn").click().run()
    assert not app.exception
    assert app.session_state["job"].mass_breakdown.enabled
    assert not app.session_state["job"].mass_breakdown.source_is_provisional
    assert app.get_by_key("bay.x_max_m") is not None
