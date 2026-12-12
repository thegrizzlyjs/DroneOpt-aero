"""Unit and integration tests for the asynchronous RANS k-omega SST CFD pipeline."""

from __future__ import annotations

import math
import os
import stat
import subprocess
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv

from droneopt.aero import isa
from droneopt.cfd_runner import (
    CFDConfig,
    compute_rans_boundary_conditions,
    detect_cfd_solvers,
    launch_cfd_case,
    load_cfd_results,
    prepare_cfd_case,
    read_cfd_status,
    read_solver_log_tail,
    stop_cfd_case,
)
from droneopt.config import JobConfig, WingletConfig, default_vector
from droneopt.geometry_3d import inspect_su2_mesh, validate_mesh
from droneopt.service import (
    detect_available_cfd_solvers,
    get_cfd_simulation_results,
    get_cfd_simulation_status,
    launch_cfd_simulation,
    list_cfd_case_dirs,
    stop_cfd_simulation,
)


def _wait_for_terminal_status(case_dir: Path, timeout_s: float = 45.0) -> dict:
    """Poll CFD status until it leaves 'running'/'prepared' or raise AssertionError."""
    deadline = time.time() + timeout_s
    last = read_cfd_status(case_dir)
    while time.time() < deadline:
        last = read_cfd_status(case_dir)
        if last.get("status") in {"done", "error", "stopped"}:
            return last
        time.sleep(0.05)
    raise AssertionError(f"CFD case did not terminate within {timeout_s}s: {last}")


def _create_mock_executable(bin_dir: Path, name: str, python_body: str) -> Path:
    """Create a cross-platform mock CLI executable backed by the active Python interpreter."""
    if sys.platform == "win32":
        script_py = bin_dir / f"{name}_mock.py"
        script_py.write_text(python_body, encoding="utf-8", newline="\n")
        wrapper = bin_dir / f"{name}.cmd"
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{script_py}" %*\r\n',
            encoding="utf-8",
        )
        return wrapper
    target = bin_dir / name
    target.write_text(f"#!{sys.executable}\n{python_body}", encoding="utf-8", newline="\n")
    os.chmod(target, 0o755)
    return target


def test_cfd_config_validation_and_rans_boundary_conditions():
    """CFDConfig validates inputs and compute_rans_boundary_conditions computes ISA & SST values."""
    with pytest.raises(ValueError):
        CFDConfig(design_id="../escape")
    with pytest.raises(ValueError):
        CFDConfig(design_id="")
    with pytest.raises(ValueError):
        CFDConfig(v_inf_ms=0.0)
    with pytest.raises(ValueError):
        CFDConfig(turbulence_intensity=0.8)
    with pytest.raises(ValueError):
        CFDConfig(max_iterations=2)
    with pytest.raises(ValueError):
        CFDConfig(preferred_solver="unknown")  # type: ignore[arg-type]

    cfg = CFDConfig(
        design_id="wing_test_01",
        v_inf_ms=20.0,
        alpha_deg=4.0,
        beta_deg=0.0,
        altitude_m=200.0,
        turbulence_intensity=0.02,
        turbulent_viscosity_ratio=5.0,
    )
    bc = compute_rans_boundary_conditions(cfg, ref_chord_m=0.25)

    rho_exp, mu_exp = isa(200.0)
    nu_exp = mu_exp / rho_exp
    t_exp = 288.15 - 0.0065 * 200.0
    p_exp = 101325.0 * (t_exp / 288.15) ** 5.25588
    k_exp = 1.5 * (20.0 * 0.02) ** 2
    nut_exp = 5.0 * nu_exp
    omega_exp = k_exp / nut_exp

    assert bc.rho_inf_kg_m3 == pytest.approx(rho_exp)
    assert bc.p_inf_pa == pytest.approx(p_exp)
    assert bc.nu_inf_m2_s == pytest.approx(nu_exp)
    assert bc.ux_ms == pytest.approx(20.0 * math.cos(math.radians(4.0)))
    assert bc.uz_ms == pytest.approx(20.0 * math.sin(math.radians(4.0)))
    assert bc.k_inf_m2_s2 == pytest.approx(k_exp)
    assert bc.nut_inf_m2_s == pytest.approx(nut_exp)
    assert bc.omega_inf_1_s == pytest.approx(omega_exp)
    assert bc.reynolds == pytest.approx(rho_exp * 20.0 * 0.25 / mu_exp)
    assert 0.0 < bc.mach < 0.2
    assert 1e-5 <= bc.y_plus_1_m <= 2e-3


def test_prepare_cfd_case_generates_complete_directory_tree_and_valid_scripts(tmp_path: Path):
    """prepare_cfd_case creates geometry/, system/, constant/, 0/, and valid run_cfd.sh/.bat."""
    x_vec = default_vector("smooth")
    cfg = CFDConfig(design_id="wing_case_01", max_iterations=250)
    case_dir = prepare_cfd_case(
        x_vec,
        cfg,
        cases_root=tmp_path,
        winglets=WingletConfig(enabled=True),
        x_cg_m=0.18,
    )

    assert case_dir == tmp_path / "wing_case_01"
    expected_files = [
        case_dir / "geometry" / "geometry.stl",
        case_dir / "system" / "blockMeshDict",
        case_dir / "system" / "snappyHexMeshDict",
        case_dir / "system" / "meshDict",
        case_dir / "system" / "controlDict",
        case_dir / "system" / "fvSchemes",
        case_dir / "system" / "fvSolution",
        case_dir / "constant" / "transportProperties",
        case_dir / "constant" / "turbulenceProperties",
        case_dir / "0" / "U",
        case_dir / "0" / "p",
        case_dir / "0" / "k",
        case_dir / "0" / "omega",
        case_dir / "0" / "nut",
        case_dir / "0" / "su2_config.cfg",
        case_dir / "run_cfd.sh",
        case_dir / "run_cfd.bat",
        case_dir / "case_metadata.json",
        case_dir / "cfd_status.json",
    ]
    for path in expected_files:
        assert path.exists(), f"Missing CFD artifact: {path}"

    # Verify geometry.stl is a clean watertight mesh
    raw_stl = pv.read(str(case_dir / "geometry" / "geometry.stl"))
    assert isinstance(raw_stl, pv.PolyData)
    reloaded = raw_stl.clean(tolerance=1e-7, absolute=True)
    assert reloaded is not None
    rep = validate_mesh(reloaded)
    assert rep["is_all_triangles"] is True
    assert rep["is_manifold"] is True
    assert rep["n_open_edges"] == 0

    # Verify RANS k-omega SST configuration markers
    turb_txt = (case_dir / "constant" / "turbulenceProperties").read_text(encoding="utf-8")
    assert "kOmegaSST" in turb_txt
    su2_txt = (case_dir / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "SOLVER= RANS" in su2_txt
    assert "KIND_TURB_MODEL= SST" in su2_txt
    assert "MARKER_HEATFLUX= ( WALL, 0.0 )" in su2_txt
    assert "MARKER_FAR= ( FARFIELD )" in su2_txt
    assert "ROE_LOW_DISSIPATION= FD" in su2_txt
    assert "SCREEN_OUTPUT=" in su2_txt

    # Verify run_cfd.sh / run_cfd.bat headers and POSIX executable + shell syntax on non-Windows
    sh_path = case_dir / "run_cfd.sh"
    bat_path = case_dir / "run_cfd.bat"
    assert sh_path.read_text(encoding="utf-8").startswith("#!/bin/sh\n")
    assert bat_path.read_text(encoding="utf-8").startswith("@echo off")
    if sys.platform != "win32":
        assert bool(sh_path.stat().st_mode & stat.S_IXUSR)
        chk = subprocess.run(["sh", "-n", str(sh_path)], capture_output=True, text=True)
        assert chk.returncode == 0, chk.stderr


def test_async_fallback_mode_logs_progress_and_injects_results(tmp_path: Path):
    """When no solver is installed, launch_cfd_case runs asynchronously in fallback mode."""
    avail = detect_cfd_solvers(search_path="")
    assert avail.has_native_solver is False
    assert avail.preferred_solver == "fallback"

    x_vec = default_vector("smooth")
    cfg = CFDConfig(design_id="fallback_case", max_iterations=100)
    launch_info = launch_cfd_case(
        x_vec,
        cfg,
        cases_root=tmp_path,
        solver_search_path="",
        fallback_step_delay_s=0.005,
    )

    assert launch_info["mode"] == "fallback"
    assert launch_info["is_fallback"] is True
    assert isinstance(launch_info["pid"], int)

    final_status = _wait_for_terminal_status(launch_info["case_dir"], timeout_s=45.0)
    assert final_status["status"] == "done"
    assert final_status["fraction"] == pytest.approx(1.0)

    log_txt = read_solver_log_tail(launch_info["case_dir"])
    assert "mode dégradé" in log_txt.lower()
    assert "Iter" in log_txt

    results = load_cfd_results(launch_info["case_dir"])
    assert results is not None
    summary = results["summary"]
    assert summary["is_fallback"] is True
    assert np.isfinite(summary["CL"])
    assert summary["CD"] > 0.0
    assert summary["finesse"] > 0.0
    assert len(results["convergence_df"]) == 10
    assert len(results["polar_df"]) >= 6


def test_fallback_respects_explicit_precomputed_results(tmp_path: Path):
    """Precomputed results passed to launch_cfd_case are faithfully injected."""
    x_vec = default_vector("smooth")
    cfg = CFDConfig(design_id="precomputed_case", max_iterations=50)
    pre = {
        "CL": 0.412,
        "CD": 0.0235,
        "Cm": -0.0012,
        "polar": [
            {"alpha_deg": 0.0, "CL": 0.12, "CD": 0.015, "Cm": 0.01},
            {"alpha_deg": 3.0, "CL": 0.412, "CD": 0.0235, "Cm": -0.0012},
        ],
    }
    launch_info = launch_cfd_case(
        x_vec,
        cfg,
        cases_root=tmp_path,
        solver_search_path="",
        precomputed_results=pre,
        fallback_step_delay_s=0.001,
    )
    final_status = _wait_for_terminal_status(launch_info["case_dir"], timeout_s=45.0)
    assert final_status["status"] == "done"

    results = load_cfd_results(launch_info["case_dir"])
    assert results is not None
    assert results["summary"]["CL"] == pytest.approx(0.412)
    assert results["summary"]["CD"] == pytest.approx(0.0235)
    assert results["summary"]["finesse"] == pytest.approx(0.412 / 0.0235)
    assert len(results["polar_df"]) == 2


def test_async_native_mock_solver_execution_captures_stdout_and_progress(tmp_path: Path):
    """A locally detected simpleFoam/SU2_CFD executable runs asynchronously via Popen and streams solver.log."""
    bin_dir = tmp_path / "mock_bin"
    bin_dir.mkdir()
    mock_solver = _create_mock_executable(
        bin_dir,
        "simpleFoam",
        """import sys, time
for it in (1, 10, 20):
    res = 10.0 ** (-it / 10.0)
    print(f"Time = {it}", flush=True)
    print(f"SIMPLE: Solving for Ux, Initial residual = {res:.4e}, Final residual = {res/10:.4e}", flush=True)
    print(f"forceCoeffs: Cl = {0.35 + it * 0.001:.4f}, Cd = {0.021 - it * 0.0001:.5f}, Cm = -0.002", flush=True)
    time.sleep(0.02)
print("End", flush=True)
""",
    )

    search_path = str(bin_dir)
    avail = detect_cfd_solvers(search_path=search_path)
    assert avail.simple_foam is not None and Path(avail.simple_foam).samefile(mock_solver)
    assert avail.preferred_solver == "openfoam"

    x_vec = default_vector("smooth")
    cfg = CFDConfig(design_id="mock_openfoam_case", max_iterations=20, preferred_solver="openfoam")
    launch_info = launch_cfd_case(
        x_vec,
        cfg,
        cases_root=tmp_path / "cases",
        solver_search_path=search_path,
    )
    assert launch_info["mode"] == "openfoam"
    assert launch_info["is_fallback"] is False

    final_status = _wait_for_terminal_status(launch_info["case_dir"], timeout_s=45.0)
    assert final_status["status"] == "done"
    assert final_status["iteration"] == 20

    log_txt = read_solver_log_tail(launch_info["case_dir"])
    assert "Time = 20" in log_txt
    assert "Solving for Ux" in log_txt

    results = load_cfd_results(launch_info["case_dir"])
    assert results is not None
    assert results["summary"]["is_fallback"] is False
    assert results["summary"]["CL"] == pytest.approx(0.37)
    assert results["summary"]["CD"] == pytest.approx(0.019)
    assert len(results["convergence_df"]) >= 3


def test_stop_cfd_case_terminates_active_worker_cleanly(tmp_path: Path):
    """stop_cfd_case writes STOP and cleanly terminates an active background CFD worker."""
    x_vec = default_vector("smooth")
    cfg = CFDConfig(design_id="stop_case", max_iterations=100, preferred_solver="fallback")
    launch_info = launch_cfd_case(
        x_vec,
        cfg,
        cases_root=tmp_path,
        solver_search_path="",
        fallback_step_delay_s=0.25,
    )
    time.sleep(0.1)
    stop_cfd_case(launch_info["case_dir"])
    final_status = _wait_for_terminal_status(launch_info["case_dir"], timeout_s=30.0)
    assert final_status["status"] == "stopped"


def test_service_layer_cfd_facades(tmp_path: Path):
    """Service layer exposes solver detection, async CFD launch, status, stop, and results."""
    solvers = detect_available_cfd_solvers()
    assert "preferred_solver" in solvers

    job = JobConfig()
    info = launch_cfd_simulation(
        job,
        None,
        cases_root=tmp_path,
        design_id="service_cfd_01",
        max_iterations=50,
        preferred_solver="fallback",
        fallback_step_delay_s=0.005,
    )
    assert info["case_dir"] in list_cfd_case_dirs(tmp_path)

    final_status = _wait_for_terminal_status(info["case_dir"], timeout_s=45.0)
    assert final_status["status"] == "done"

    status_with_log = get_cfd_simulation_status(info["case_dir"])
    assert "log_tail" in status_with_log
    assert status_with_log["log_tail"]

    res = get_cfd_simulation_results(info["case_dir"])
    assert res is not None
    assert res["summary"]["CL"] is not None
    stop_cfd_simulation(info["case_dir"])


def test_su2_native_worker_generates_and_verifies_volume_mesh_before_launch(tmp_path: Path):
    """SU2 worker generates geometry/volume_mesh.su2 with WALL/FARFIELD markers before invoking SU2_CFD."""
    bin_dir = tmp_path / "mock_su2_bin"
    bin_dir.mkdir()
    mock_su2 = _create_mock_executable(
        bin_dir,
        "SU2_CFD",
        """import sys
from pathlib import Path
mesh_path = Path("geometry/volume_mesh.su2")
assert mesh_path.exists() and mesh_path.stat().st_size > 0, "Missing SU2 volume mesh!"
txt = mesh_path.read_text(encoding="utf-8", errors="replace")
assert "MARKER_TAG= WALL" in txt and "MARKER_TAG= FARFIELD" in txt, "Missing markers!"
print("|     1 | -1.200 | Cl = 0.2500, Cd = 0.02400, Cm = -0.0050", flush=True)
print("|    20 | -4.800 | Cl = 0.3120, Cd = 0.01950, Cm = -0.0040", flush=True)
print("Exit Success", flush=True)
""",
    )

    search_path = str(bin_dir)
    avail = detect_cfd_solvers(search_path=search_path)
    assert avail.su2_cfd is not None and Path(avail.su2_cfd).samefile(mock_su2)
    assert avail.preferred_solver == "su2"

    cfg = CFDConfig(
        design_id="mock_su2_case",
        max_iterations=20,
        preferred_solver="su2",
        minimum_te_thickness=0.004,
        farfield_radius=10.0,
    )
    launch_info = launch_cfd_case(
        default_vector("smooth"),
        cfg,
        cases_root=tmp_path / "cases",
        solver_search_path=search_path,
    )
    assert launch_info["mode"] == "su2"

    final_status = _wait_for_terminal_status(launch_info["case_dir"], timeout_s=60.0)
    assert final_status["status"] == "done", final_status

    su2_mesh = launch_info["case_dir"] / "geometry" / "volume_mesh.su2"
    assert su2_mesh.exists() and su2_mesh.stat().st_size > 0
    su2_info = inspect_su2_mesh(su2_mesh)
    assert su2_info["markers"]["WALL"] > 0
    assert su2_info["markers"]["FARFIELD"] > 0

    log_txt = read_solver_log_tail(launch_info["case_dir"])
    assert "volume_mesh.su2" in log_txt or "maillage volumique" in log_txt.lower()

    results = load_cfd_results(launch_info["case_dir"])
    assert results is not None
    assert results["summary"]["CL"] == pytest.approx(0.312)
    assert results["summary"]["CD"] == pytest.approx(0.0195)
