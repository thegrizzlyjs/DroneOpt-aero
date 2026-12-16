"""Tests for SU2 MPI stability, bidirectional marker reconciliation, error diagnostics, and propulsion BCs."""

from __future__ import annotations

import json
import math
import os
import stat
import sys
from pathlib import Path
from typing import Any

import numpy as np
import pytest

from droneopt.cfd_runner import (
    CandidateResult,
    CFDConfig,
    CfdOptions,
    _effective_su2_mpi_procs,
    _render_su2_config,
    _run_native_solver_worker,
    compute_actuator_disk_pressure_jump,
    compute_rans_boundary_conditions,
    extract_su2_cfg_markers,
    extract_su2_error_summary,
    prepare_cfd_case,
    run_single_cfd,
    run_su2_simulation,
    validate_su2_cfg_markers,
)
from droneopt.config import (
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    PropellerConfig,
    PropulsionConfig,
    TailConfig,
    WingDesign,
    WingletConfig,
    planform,
)
from droneopt.geometry_3d import inspect_su2_mesh

_REAL_SU2_CFD = Path("/usr/local/bin/SU2_CFD")


def _sample_wing_design() -> WingDesign:
    """Return a validated baseline flying-wing design for fast CFD tests."""
    return WingDesign(
        span=1.6,
        chords=np.asarray([0.36, 0.255263, 0.180998, 0.128339, 0.091001], dtype=float),
        sweeps=np.asarray([24.0, 24.0, 24.0, 24.0], dtype=float),
        twists=np.asarray([0.0, -0.4375, -1.237437, -2.273317, -3.5], dtype=float),
        camber=0.015,
        reflex=0.01,
    )


def _write_minimal_su2_with_markers(path: Path, markers: dict[str, int]) -> None:
    """Write a small synthetic valid SU2 mesh with specified boundary marker triangle counts."""
    path.parent.mkdir(parents=True, exist_ok=True)
    # Outward-oriented boundary faces of tetrahedron (0, 1, 2, 3) with positive volume
    valid_tris = ("5 0 1 2", "5 0 3 1", "5 0 2 3", "5 1 3 2")
    lines = [
        "NDIME= 3",
        "NELEM= 1",
        "10 0 1 2 3 0",
        "NPOIN= 4",
        "0.0 0.0 0.0 0",
        "1.0 0.0 0.0 1",
        "0.0 1.0 0.0 2",
        "0.0 0.0 1.0 3",
        f"NMARK= {len(markers)}",
    ]
    tri_idx = 0
    for tag, count in markers.items():
        lines.append(f"MARKER_TAG= {tag}")
        lines.append(f"MARKER_ELEMS= {count}")
        for _ in range(count):
            lines.append(valid_tris[tri_idx % len(valid_tris)])
            tri_idx += 1
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _write_executable_py(path: Path, body: str) -> Path:
    """Write an executable Python CLI shim for mock mpirun / SU2_CFD tests."""
    if os.name == "nt":
        script_py = path.with_name(f"{path.name}_impl.py")
        script_py.write_text(body, encoding="utf-8", newline="\n")
        wrapper = path.with_name(f"{path.name}.cmd")
        wrapper.write_text(
            f'@echo off\r\n"{sys.executable}" "{script_py}" %*\r\n',
            encoding="utf-8",
        )
        return wrapper
    path.write_text(f"#!{sys.executable}\n{body}", encoding="utf-8", newline="\n")
    path.chmod(path.stat().st_mode | stat.S_IXUSR)
    return path


def test_su2_config_propeller_populates_takeoff_and_cruise_slots_and_omits_low_mach_prec() -> None:
    """Actuator disk config populates both takeoff and cruise jump slots and omits broken LOW_MACH_PREC."""
    des = _sample_wing_design()
    pf = planform(des)
    cfg = CFDConfig(design_id="prop_slots", v_inf_ms=16.0, alpha_deg=3.0)
    bc = compute_rans_boundary_conditions(cfg, ref_chord_m=float(pf.mac))
    prop = PropellerConfig(enabled=True, diameter_m=0.254, hub_diameter_m=0.035)
    tail = TailConfig(enabled=True, style="cone", length_m=0.35)

    dp_pa = compute_actuator_disk_pressure_jump(prop, bc, float(pf.S), 0.025)
    pt_ratio = (bc.p_inf_pa + dp_pa) / bc.p_inf_pa

    cfg_ratio = _render_su2_config(
        cfg,
        bc,
        s_ref=float(pf.S),
        c_ref=float(pf.mac),
        x_cg_m=0.20,
        cauchy_converge=True,
        propeller=prop,
        tail=tail,
        cd_vlm=0.025,
        actdisk_type="VARIABLES_JUMP",
        actdisk_jump="RATIO",
        available_markers={"WALL", "FARFIELD", "actdisk_inlet", "actdisk_outlet"},
    )
    assert "LOW_MACH_PREC=" not in cfg_ratio
    assert "ROE_LOW_DISSIPATION= NTS_DUCROS" in cfg_ratio
    assert "ACTDISK_DOUBLE_SURFACE= YES" in cfg_ratio
    assert "ACTDISK_TYPE= VARIABLES_JUMP" in cfg_ratio
    assert "ACTDISK_JUMP= RATIO" in cfg_ratio
    assert f"DELTA_P_PA= {dp_pa:.6f}" in cfg_ratio
    assert (
        f"MARKER_ACTDISK= ( actdisk_inlet, actdisk_outlet, {pt_ratio:.6f}, 1.0, 0.0, {pt_ratio:.6f}, 1.0, 0.0 )"
        in cfg_ratio
    )
    # Because actdisk_rim was omitted from available_markers, MARKER_EULER must NOT reference actdisk_rim.
    assert "actdisk_rim" not in cfg_ratio

    cfg_diff = _render_su2_config(
        cfg,
        bc,
        s_ref=float(pf.S),
        c_ref=float(pf.mac),
        x_cg_m=0.20,
        propeller=prop,
        cd_vlm=0.025,
        actdisk_type="VARIABLES_JUMP",
        actdisk_jump="DIFFERENCE",
        available_markers={"WALL", "FARFIELD", "actdisk_inlet", "actdisk_outlet", "actdisk_rim"},
    )
    assert "MARKER_EULER= ( actdisk_rim )" in cfg_diff
    assert "ACTDISK_JUMP= DIFFERENCE" in cfg_diff
    assert (
        f"MARKER_ACTDISK= ( actdisk_inlet, actdisk_outlet, {dp_pa:.6f}, 0.0, 0.0, {dp_pa:.6f}, 0.0, 0.0 )" in cfg_diff
    )


def test_su2_config_jet_mode_exclusivity_cfl_guardrails_and_extra_wall_markers() -> None:
    """Jet mode emits MARKER_INLET/OUTLET with CFL guardrails, disables actuator disk, and monitors all walls."""
    des = _sample_wing_design()
    pf = planform(des)
    cfg = CFDConfig(design_id="jet_cfg_test", v_inf_ms=16.0, alpha_deg=3.0)
    bc = compute_rans_boundary_conditions(cfg, ref_chord_m=float(pf.mac))
    jet = JetConfig(enabled=True, subtype="edf", thrust_static_n=18.0, exhaust_diameter_m=0.052, inlet_diameter_m=0.062)
    tail = TailConfig(enabled=True, style="boom_pod", length_m=0.35)

    rendered = _render_su2_config(
        cfg,
        bc,
        s_ref=float(pf.S),
        c_ref=float(pf.mac),
        x_cg_m=0.20,
        cfl_number=2.5,
        propeller=PropellerConfig(enabled=True),
        jet=jet,
        tail=tail,
        cd_vlm=0.030,
        available_markers={"WALL", "FIN_WALL", "NACELLE_WALL", "FARFIELD", "jet_inlet", "jet_outlet"},
    )
    assert "MARKER_ACTDISK=" not in rendered
    assert "INLET_TYPE= TOTAL_CONDITIONS" in rendered
    assert "MARKER_INLET= ( jet_outlet," in rendered
    assert "MARKER_OUTLET= ( jet_inlet," in rendered
    assert "ROE_LOW_DISSIPATION= NTS_DUCROS" in rendered
    assert "LOW_MACH_PREC=" not in rendered
    assert "CFL_NUMBER= 1.0\n" in rendered
    assert "CFL_ADAPT_PARAM= ( 0.5, 1.05, 0.5, 3.0 )" in rendered
    assert "MARKER_HEATFLUX= ( FIN_WALL, 0.0, NACELLE_WALL, 0.0, WALL, 0.0 )" in rendered
    assert "MARKER_MONITORING= ( FIN_WALL, NACELLE_WALL, WALL )" in rendered
    assert "MARKER_PLOTTING= ( FIN_WALL, NACELLE_WALL, WALL )" in rendered


def test_bidirectional_su2_cfg_marker_reconciliation(tmp_path: Path) -> None:
    """validate_su2_cfg_markers detects both missing .cfg markers and orphan unassigned .su2 markers."""
    cfg_path = tmp_path / "su2_config.cfg"
    cfg_path.write_text(
        "MARKER_HEATFLUX= ( WALL, 0.0 )\n"
        "MARKER_FAR= ( FARFIELD )\n"
        "INLET_TYPE= TOTAL_CONDITIONS\n"
        "MARKER_INLET= ( jet_outlet, 290.0, 101000.0, 1.0, 0.0, 0.0 )\n"
        "MARKER_OUTLET= ( jet_inlet, 99900.0 )\n"
        "MARKER_PLOTTING= ( WALL )\n"
        "MARKER_MONITORING= ( WALL )\n",
        encoding="utf-8",
    )
    parsed = extract_su2_cfg_markers(cfg_path)
    assert parsed == {"WALL", "FARFIELD", "jet_outlet", "jet_inlet"}

    # Valid exact match succeeds
    validate_su2_cfg_markers(
        cfg_path,
        {"markers": {"WALL": 120, "FARFIELD": 60, "jet_outlet": 20, "jet_inlet": 20}},
    )

    # Missing marker in .su2 raises explicit RuntimeError
    with pytest.raises(RuntimeError, match="jet_outlet"):
        validate_su2_cfg_markers(
            cfg_path,
            {"markers": {"WALL": 120, "FARFIELD": 60, "jet_inlet": 20}},
        )

    # Orphan unassigned marker in .su2 raises explicit RuntimeError
    with pytest.raises(RuntimeError, match="ORPHAN_FIN_CAP"):
        validate_su2_cfg_markers(
            cfg_path,
            {
                "markers": {
                    "WALL": 120,
                    "FARFIELD": 60,
                    "jet_outlet": 20,
                    "jet_inlet": 20,
                    "ORPHAN_FIN_CAP": 14,
                }
            },
        )


def test_error_extraction_surfaces_real_error_at_head_across_stdout_and_solver_log(tmp_path: Path) -> None:
    """SU2 real 'Error in ...' diagnostic is surfaced at the head ahead of exit code and MPI_ABORT banner."""
    log_path = tmp_path / "solver.log"
    log_path.write_text(
        "\n".join(
            [
                "|          69|   -1.800000|    0.400000|    0.150000|    0.040000|   -0.020000|",
                'Error in "void CSolver::SetResidual_RMS(const CGeometry *, const CConfig *, bool)":',
                "-------------------------------------------------------------------------",
                "SU2 has diverged (NaN detected).",
                "------------------------------ Error Exit -------------------------------",
                "--------------------------------------------------------------------------",
                "MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD",
                "  Proc: [[12345,0],0]",
                "  Errorcode: 1",
                "NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.",
                "You may or may not see output from other processes, depending on",
                "exactly when Open MPI kills them.",
            ]
        ),
        encoding="utf-8",
    )

    # Even if stdout only had MPI_ABORT boilerplate, solver.log error is merged and placed first.
    summary = extract_su2_error_summary(
        "MPI_ABORT was invoked on rank 0\nNOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.\n",
        log_path=log_path,
    )
    assert summary.startswith('Error in "void CSolver::SetResidual_RMS')
    assert "SU2 has diverged (NaN detected)." in summary
    assert "NOTE: invoking MPI_ABORT" not in summary

    # run_su2_simulation surfaces real SU2 error at the HEAD of RuntimeError and log callbacks
    case_dir = tmp_path / "err_case"
    _write_minimal_su2_with_markers(case_dir / "geometry" / "volume_mesh.su2", {"WALL": 10, "FARFIELD": 8})
    cfg_file = case_dir / "0" / "su2_config.cfg"
    cfg_file.parent.mkdir(parents=True, exist_ok=True)
    cfg_file.write_text("SOLVER= RANS\nMARKER_HEATFLUX= ( WALL, 0.0 )\nMARKER_FAR= ( FARFIELD )\n", encoding="utf-8")

    mock_fail = tmp_path / "mock_fail_su2.py"
    mock_fail.write_text(
        """import sys
print('|          12|   -1.100000|    0.500000|    0.310000|    0.025000|   -0.015000|')
print('Error in "void CConfig::SetMarkers()":')
print('Marker ORPHAN_EDGE not found in mesh.')
print('--------------------------------------------------------------------------')
print('MPI_ABORT was invoked on rank 0 in communicator MPI_COMM_WORLD')
print('NOTE: invoking MPI_ABORT causes Open MPI to kill all MPI processes.')
sys.exit(1)
""",
        encoding="utf-8",
    )
    seen_logs: list[str] = []
    with pytest.raises(RuntimeError) as exc_info:
        run_su2_simulation(
            case_dir,
            cfg_file,
            cfd_options=CfdOptions(
                max_iterations=10,
                preferred_solver="su2",
                solver_executable=str(mock_fail),
                n_procs=1,
            ),
            log_callback=seen_logs.append,
        )
    msg = str(exc_info.value)
    assert msg.startswith('Error in "void CConfig::SetMarkers()": | Marker ORPHAN_EDGE not found in mesh.')
    assert "NOTE: invoking MPI_ABORT" not in msg
    assert any('Error in "void CConfig::SetMarkers()"' in ln for ln in seen_logs)


def test_mpi_rank_capping_and_native_worker_serial_fallback(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """MPI rank count is bounded by mesh size and worker falls back cleanly to serial SU2_CFD."""
    assert _effective_su2_mpi_procs(8, nelem=10000, mpirun_executable="/opt/homebrew/bin/mpirun") == 1
    assert _effective_su2_mpi_procs(8, nelem=35000, mpirun_executable="/opt/homebrew/bin/mpirun") <= 2
    assert _effective_su2_mpi_procs(4, nelem=120000, mpirun_executable=None) == 1

    bin_dir = tmp_path / "mpi_mock_bin"
    bin_dir.mkdir()
    mpirun_shim = _write_executable_py(
        bin_dir / "mpirun",
        """import sys
print('[host:99] Signal: Segmentation fault: 11 (11)', file=sys.stderr)
print('[host:99] [1] libpmix.2.dylib _iofdeliver', file=sys.stderr)
print('prterun noticed that process rank 1 exited on signal 11', file=sys.stderr)
sys.exit(139)
""",
    )
    su2_shim = _write_executable_py(
        bin_dir / "SU2_CFD",
        """import json
from pathlib import Path
Path('results').mkdir(parents=True, exist_ok=True)
print('|           1|   -4.200000|   -2.500000|    0.420000|    0.028000|   -0.015000|')
print('All convergence criteria satisfied.')
""",
    )

    case_dir = prepare_cfd_case(
        _sample_wing_design(),
        CFDConfig(design_id="worker_mpi_fb", max_iterations=10, n_procs=2),
        cases_root=tmp_path / "cases",
        fins=FinConfig(enabled=True, layout="twin", y_offset_m=0.22),
        tail=TailConfig(enabled=True, style="cone", length_m=0.35),
        propeller=PropellerConfig(enabled=True),
        cd_vlm=0.025,
    )
    _write_minimal_su2_with_markers(
        case_dir / "geometry" / "volume_mesh.su2",
        {"WALL": 200, "FARFIELD": 80, "actdisk_inlet": 30, "actdisk_outlet": 30},
    )
    meta_path = case_dir / "case_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["mode"] = "su2"
    meta["solver_executable"] = str(su2_shim)
    meta["mpirun_executable"] = str(mpirun_shim)
    meta["n_procs_effective"] = 2
    meta_path.write_text(json.dumps(meta), encoding="utf-8")

    # Force inspect_su2_mesh to report large element count so worker attempts mpirun first, then falls back cleanly
    import droneopt.cfd_runner as cfd_runner_mod

    orig_inspect = cfd_runner_mod.inspect_su2_mesh

    def _large_mesh_inspect(path: Path | str, **kwargs: Any) -> dict[str, Any]:
        info = orig_inspect(path, **kwargs)
        info["nelem"] = 90000
        return info

    monkeypatch.setattr(cfd_runner_mod, "inspect_su2_mesh", _large_mesh_inspect)
    status_path = case_dir / "cfd_status.json"
    _run_native_solver_worker(case_dir, meta, status_path)
    status = json.loads(status_path.read_text(encoding="utf-8"))
    assert status["status"] == "done"
    assert status["cl"] == pytest.approx(0.42)
    assert status["cd"] == pytest.approx(0.028)
    # Also ensure missing actdisk_rim in volume_mesh.su2 was reconciled automatically in su2_config.cfg
    reconciled_cfg = (case_dir / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "actdisk_rim" not in reconciled_cfg


@pytest.mark.skipif(not _REAL_SU2_CFD.exists(), reason="SU2_CFD local binary required for real CFD integration test")
def test_real_su2_integration_twin_fins_tail_propeller_and_jet(tmp_path: Path) -> None:
    """Run real local SU2_CFD end-to-end on twin-fin+tail+propeller AND twin-fin+tail+jet without NaN/MPI_ABORT."""
    des = _sample_wing_design()
    winglets = WingletConfig(enabled=True)
    fins = FinConfig(enabled=True, layout="twin", y_offset_m=0.22)
    tail = TailConfig(enabled=True, style="cone", length_m=0.35)
    prop = PropellerConfig(enabled=True, diameter_m=0.254, hub_diameter_m=0.035, x_clearance_m=0.04)
    jet = JetConfig(enabled=True, subtype="micro_turbine", thrust_static_n=18.0)

    # 1) Twin-fin + tail + propeller actuator disk
    job_prop = JobConfig(
        name="smoke_twin_tail_prop",
        mission=Mission(altitude_m=100.0, v_cruise=16.0),
        winglets=winglets,
        fins=fins,
        tail=tail,
        propeller=prop,
        propulsion=PropulsionConfig(mode="propeller", propeller=prop, jet=JetConfig(enabled=False)),
    )
    cand_prop = CandidateResult(
        id="twin_tail_prop",
        design=des,
        cl=0.35,
        cd=0.025,
        alpha_deg=3.0,
        winglets=winglets,
        fins=fins,
        tail=tail,
        propeller=prop,
        propulsion="propeller",
    )
    opts = CfdOptions(
        max_iterations=35,
        cauchy_elems=10,
        cauchy_eps=1e-4,
        farfield_radius=5.0,
        wall_mesh_size=0.042,
        farfield_mesh_size=3.0,
        preferred_solver="su2",
        solver_executable=str(_REAL_SU2_CFD),
        n_procs=1,
        output_paraview=False,
    )
    res_prop = run_single_cfd(cand_prop, job_prop, opts, tmp_path / "prop_run", design_name="design_cfd_01")
    assert res_prop.status == "SUCCESS", res_prop.error_message
    assert res_prop.cl_cfd is not None and math.isfinite(res_prop.cl_cfd)
    assert res_prop.cd_cfd is not None and math.isfinite(res_prop.cd_cfd)
    prop_cfg_txt = (Path(res_prop.folder_path) / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "ACTDISK_TYPE= VARIABLES_JUMP" in prop_cfg_txt
    assert "ACTDISK_JUMP= RATIO" in prop_cfg_txt
    assert "LOW_MACH_PREC=" not in prop_cfg_txt
    prop_su2_info = inspect_su2_mesh(
        Path(res_prop.folder_path) / "geometry" / "volume_mesh.su2", check_orientation=True
    )
    assert prop_su2_info["n_negative_volume_tets"] == 0
    assert prop_su2_info["n_misoriented_boundary_faces"] == 0
    validate_su2_cfg_markers(Path(res_prop.folder_path) / "0" / "su2_config.cfg", prop_su2_info)

    # 2) Twin-fin + tail + jet nacelle
    job_jet = JobConfig(
        name="smoke_twin_tail_jet",
        mission=Mission(altitude_m=100.0, v_cruise=16.0),
        winglets=winglets,
        fins=fins,
        tail=tail,
        propeller=PropellerConfig(enabled=False),
        jet=jet,
        propulsion=PropulsionConfig(mode="jet", propeller=PropellerConfig(enabled=False), jet=jet),
    )
    cand_jet = CandidateResult(
        id="twin_tail_jet",
        design=des,
        cl=0.35,
        cd=0.025,
        alpha_deg=3.0,
        winglets=winglets,
        fins=fins,
        tail=tail,
        jet=jet,
        propulsion="jet",
    )
    res_jet = run_single_cfd(cand_jet, job_jet, opts, tmp_path / "jet_run", design_name="design_cfd_01")
    assert res_jet.status == "SUCCESS", res_jet.error_message
    assert res_jet.cl_cfd is not None and math.isfinite(res_jet.cl_cfd)
    assert res_jet.cd_cfd is not None and math.isfinite(res_jet.cd_cfd)
    jet_cfg_txt = (Path(res_jet.folder_path) / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "MARKER_ACTDISK=" not in jet_cfg_txt
    assert "MARKER_INLET= ( jet_outlet," in jet_cfg_txt
    assert "MARKER_OUTLET= ( jet_inlet," in jet_cfg_txt
    jet_su2_info = inspect_su2_mesh(Path(res_jet.folder_path) / "geometry" / "volume_mesh.su2", check_orientation=True)
    assert jet_su2_info["n_negative_volume_tets"] == 0
    assert jet_su2_info["n_misoriented_boundary_faces"] == 0
    assert "jet_inlet" in jet_su2_info["markers"] and "jet_outlet" in jet_su2_info["markers"]
    validate_su2_cfg_markers(Path(res_jet.folder_path) / "0" / "su2_config.cfg", jet_su2_info)
