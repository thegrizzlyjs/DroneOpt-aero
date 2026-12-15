"""Regression cases for forward flight and legacy project loading."""

import numpy as np
import pytest

from droneopt.bemt import bemt_power
from droneopt.config import JobConfig, PropellerConfig
from droneopt.errors import DroneOptPhysicsError
from droneopt.evaluate import evaluate_design
from droneopt.presets import endurance_twin_boom


def test_bemt_integrates_annular_loads():
    """Power in W stabilizes on refinement and exceeds useful thrust power."""
    prop = PropellerConfig()
    coarse, fine = (float(bemt_power(prop, 2, 16, 1.225, stations=n)) for n in (16, 64))
    assert fine > 2 * 16
    assert coarse == pytest.approx(fine, rel=0.002)
    assert float(bemt_power(prop, 4, 32, 1.225)) > fine
    for v in (0, -1, np.nan, 300):
        with pytest.raises(DroneOptPhysicsError):
            bemt_power(prop, 2, v, 1.225)


def test_bemt_legacy_and_roundtrip():
    """A missing model keeps the original Froude evaluation."""
    job = endurance_twin_boom()
    old = job.to_dict()
    old["propeller"].pop("model", None)
    old["propulsion"]["propeller"].pop("model", None)
    loaded = JobConfig.from_dict(old)
    assert loaded.propeller.model == "froude"
    first = evaluate_design(loaded.start(), loaded)
    job.propeller.model = "bemt"
    restored = JobConfig.from_dict(job.to_dict())
    second = evaluate_design(restored.start(), restored)
    assert second["valid"] and second["propulsion_model"] == "bemt"
    assert 0 < second["eta_prop"] < 1 and second["eta_prop"] != first["eta_prop"]
    assert second["vmax_ms"] != first["vmax_ms"]


@pytest.mark.filterwarnings("error::RuntimeWarning")
def test_bemt_endurance_envelope():
    """The endurance search can cross invalid tip speeds without invalid arithmetic."""
    job = endurance_twin_boom()
    job.propeller.model = "bemt"
    job.mission.endurance_speed_mode = "optimal"
    result = evaluate_design(job.start(), job)
    assert result["valid"], result["error"]
    assert result["v_endurance_ms"] >= job.constraints.stall_margin * result["vstall_ms"]
