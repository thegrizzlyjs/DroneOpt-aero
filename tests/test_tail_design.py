"""Numerical checks for the civil afterbody designs."""

import numpy as np
import pytest

from droneopt.tail_design import AfterbodyTailConfig, evaluate_afterbody_radius_law, v_tail_projection


def test_quintic_c2_continuity_and_slope_bounds():
    """Check root derivatives and boattail angle on the reference taper."""
    u = np.linspace(0, 1, 10001)
    r = evaluate_afterbody_radius_law(u, 0.055, 0.0175, 0.3)
    slope = np.gradient(r, 0.3 * u, edge_order=2)
    poly = np.polynomial.Polynomial.fit(0.3 * u, r, 5)
    assert abs(poly.deriv()(0)) < 1e-9
    assert abs(poly.deriv(2)(0)) < 1e-6
    assert np.degrees(np.arctan(-slope.min())) < 11
    assert r[-1] == pytest.approx(0.0175)


def test_separation_and_upsweep_warnings():
    """Flag excessive taper and verify the Raymer upsweep increment."""
    cfg = AfterbodyTailConfig(enabled=True, length_m=0.12, upsweep_deg=10)
    assert {"separation_critical", "upsweep"} <= set(cfg.warnings())
    assert cfg.upsweep_cd0(0.4) == pytest.approx(3.83 * np.radians(10) ** 2.5 * np.pi * 0.06 * 0.05 / 0.4)


def test_vtail_purser_campbell_projection():
    """Recover total area and dihedral from projected effective areas."""
    sh, sv = v_tail_projection(0.2, 35)
    assert sh + sv == pytest.approx(0.2, abs=1e-9)
    assert np.degrees(np.arctan(np.sqrt(sv / sh))) == pytest.approx(35, abs=1e-9)


def test_occ_afterbody_and_cranked_kite_watertightness(tmp_path):
    """Mesh the civil pusher and a generic four-station glider through Gmsh."""
    from droneopt.config import JobConfig, TailConfig
    from droneopt.geometry_3d import build_wing_mesh, generate_volume_mesh, inspect_su2_mesh
    from droneopt.presets import fpv_blended_pusher, pure_glider

    glider = pure_glider()
    glider.mission.planform_stations = [
        [0, 0, 0.35, 0],
        [0.35, 0.08, 0.20, -1],
        [0.7, 0.14, 0.21, -2],
        [1, 0.17, 0.12, -3],
    ]
    glider.tail = TailConfig(afterbody=AfterbodyTailConfig(enabled=True, profile_law="cosine_c1"))
    for job in (fpv_blended_pusher(), glider):
        restored = JobConfig.from_dict(job.to_dict())
        mesh = build_wing_mesh(restored, n_airfoil_points=26)
        assert mesh.bounds.y_max - mesh.bounds.y_min >= restored.start()[0] * 0.99
        assert mesh.is_manifold and mesh.n_open_edges == 0
        stl = tmp_path / f"{job.name}.stl"
        mesh.save(stl)
        volume = generate_volume_mesh(
            stl, stl.with_suffix(".su2"), farfield_radius=5, wall_mesh_size=0.045, farfield_mesh_size=3
        )
        info = inspect_su2_mesh(volume, check_orientation=True)
        assert info["nelem"] > 0 and info["n_negative_volume_tets"] == 0


def test_fpv_reference_and_civil_presets():
    """Check that the calibrated flight condition survives a configuration round trip."""
    from droneopt.config import JobConfig
    from droneopt.presets import CIVIL_PRESETS, fpv_blended_pusher
    from droneopt.service import evaluate_start_design

    assert len(CIVIL_PRESETS) == 3
    job = JobConfig.from_dict(fpv_blended_pusher().to_dict())
    row = evaluate_start_design(job)
    assert row["valid"], row["error"]
    assert row["area_m2"] == pytest.approx(0.334, abs=0.001)
    assert row["mass_kg"] == pytest.approx(0.78, abs=0.002)
    assert row["CL_cruise"] == pytest.approx(0.191, abs=0.002)
    assert job.propeller.folding and job.propeller.motor_kv_rpm_per_volt == 1280
