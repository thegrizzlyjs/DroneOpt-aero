"""Unit and integration tests for Bloc 6 Step 1: sequential RANS CFD batch orchestration."""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from typing import Any

import numpy as np
import pandas as pd
import pytest

from droneopt import cfd_runner
from droneopt.cfd_runner import (
    BatchCfdCandidateResult,
    CandidateResult,
    CFDConfig,
    CfdOptions,
    compute_rans_boundary_conditions,
    run_cfd_batch,
    write_su2_cfg,
)
from droneopt.config import JobConfig, Mission, default_vector, keys_for
from droneopt.evaluate import evaluate_design
from droneopt.geometry_3d import inspect_su2_mesh
from droneopt.service import load_cfd_batch_summary, run_pareto_cfd_batch


def test_run_cfd_batch_mock_exec_orchestration_and_folders(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """run_cfd_batch creates design_cfd_01..0N, invokes pipeline steps sequentially, and computes deltas."""
    call_sequence: list[tuple[str, str]] = []
    progress_events: list[tuple[float, str]] = []

    def fake_build_airplane_3d(design, **kwargs):
        call_sequence.append(("build_airplane_3d", str(kwargs.get("dihedral_deg", 0.0))))
        return object()

    def fake_build_su2_mesh(airplane, output_su2_path, **kwargs):
        out_path = Path(output_su2_path)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text("NDIME= 3\nNELEM= 1\n", encoding="utf-8")
        call_sequence.append(("build_su2_mesh", out_path.parent.parent.name))
        return out_path

    def fake_write_su2_cfg(cfg_path, cfd_cfg, bc, **kwargs):
        cfg_file = Path(cfg_path)
        cfg_file.parent.mkdir(parents=True, exist_ok=True)
        cfg_file.write_text("SOLVER= RANS\n", encoding="utf-8")
        call_sequence.append(("write_su2_cfg", cfg_file.parent.parent.name))
        return cfg_file

    def fake_run_su2_simulation(case_dir, cfg_path=None, **kwargs):
        cdir = Path(case_dir)
        call_sequence.append(("run_su2_simulation", cdir.name))
        return {"returncode": 0, "log_path": cdir / "solver.log", "execution_time_sec": 1.25}

    su2_outputs = {
        "design_cfd_01": {
            "cl": 0.36,
            "cd": 0.025,
            "ld": 14.4,
            "cmy": -0.012,
            "cauchy_converged": True,
            "iterations_completed": 220,
        },
        "design_cfd_02": {
            "cl": 0.42,
            "cd": 0.020,
            "ld": 21.0,
            "cmy": -0.008,
            "cauchy_converged": True,
            "iterations_completed": 180,
        },
    }

    def fake_extract_su2_results(case_dir, **kwargs):
        cdir = Path(case_dir)
        call_sequence.append(("extract_su2_results", cdir.name))
        return su2_outputs[cdir.name]

    monkeypatch.setattr(cfd_runner, "build_airplane_3d", fake_build_airplane_3d)
    monkeypatch.setattr(cfd_runner, "build_su2_mesh", fake_build_su2_mesh)
    monkeypatch.setattr(cfd_runner, "write_su2_cfg", fake_write_su2_cfg)
    monkeypatch.setattr(cfd_runner, "run_su2_simulation", fake_run_su2_simulation)
    monkeypatch.setattr(cfd_runner, "extract_su2_results", fake_extract_su2_results)

    x_vec = default_vector("smooth")
    candidates = [
        CandidateResult(id="pareto_A", design=x_vec, cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="pareto_B", design=x_vec, cl=0.35, cd=0.025, efficiency=14.0),
        CandidateResult(id="pareto_C", design=x_vec, cl=0.30, cd=0.030, efficiency=10.0),
        CandidateResult(id="pareto_D", design=x_vec, cl=0.25, cd=0.035, efficiency=7.14),
    ]

    batch_dir = tmp_path / "cfd_runs"
    results = run_cfd_batch(
        candidates=candidates,
        mission_config=Mission(),
        cfd_options=CfdOptions(max_iterations=800),
        output_dir=batch_dir,
        top_n=2,
        progress_callback=lambda fraction, name: progress_events.append((fraction, name)),
    )

    assert len(results) == 2
    assert progress_events == [(0.5, "design_cfd_01"), (1.0, "design_cfd_02")]
    assert (batch_dir / "design_cfd_01").is_dir()
    assert (batch_dir / "design_cfd_02").is_dir()
    assert not (batch_dir / "design_cfd_03").exists()

    expected_steps = [
        "build_airplane_3d",
        "build_su2_mesh",
        "write_su2_cfg",
        "run_su2_simulation",
        "extract_su2_results",
    ]
    assert [step for step, _ in call_sequence] == expected_steps * 2

    r0, r1 = results
    assert r0.status == "SUCCESS"
    assert r0.design_id == "pareto_A"
    assert r0.cauchy_converged is True
    assert r0.iterations_completed == 220
    assert r0.delta_cl_pct == pytest.approx(((0.36 - 0.40) / 0.40) * 100.0)
    assert r0.delta_cd_pct == pytest.approx(((0.025 - 0.020) / 0.020) * 100.0)
    assert r0.delta_ld_pct == pytest.approx(((14.4 - 20.0) / 20.0) * 100.0)

    assert r1.status == "SUCCESS"
    assert r1.design_id == "pareto_B"
    assert r1.delta_cl_pct == pytest.approx(((0.42 - 0.35) / 0.35) * 100.0)
    assert r1.delta_cd_pct == pytest.approx(((0.020 - 0.025) / 0.025) * 100.0)
    assert r1.delta_ld_pct == pytest.approx(((21.0 - 14.0) / 14.0) * 100.0)

    batch_summary_file = batch_dir / "cfd_batch_summary.json"
    assert batch_summary_file.exists()
    summary_json = json.loads(batch_summary_file.read_text(encoding="utf-8"))
    assert len(summary_json) == 2
    assert summary_json[0]["design_id"] == "pareto_A"
    assert (batch_dir / "design_cfd_01" / "cfd_summary.json").exists()
    assert (batch_dir / "design_cfd_02" / "cfd_summary.json").exists()


def test_run_cfd_batch_skip_logic_and_cache_reload(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Pre-existing valid cfd_summary.json triggers SKIPPED reload without re-running CFD."""
    batch_dir = tmp_path / "cfd_runs"

    # Case 1: valid cached result (status == "SUCCESS")
    d1 = batch_dir / "design_cfd_01"
    d1.mkdir(parents=True)
    (d1 / "cfd_summary.json").write_text(
        json.dumps(
            {
                "design_id": "cand_1",
                "status": "SUCCESS",
                "converged": True,
                "cl": 0.44,
                "cd": 0.022,
                "ld": 20.0,
                "cmy": -0.015,
                "cauchy_converged": True,
                "iterations_completed": 140,
                "execution_time_sec": 2.5,
            }
        ),
        encoding="utf-8",
    )

    # Case 2: previous failure must NOT be skipped
    d2 = batch_dir / "design_cfd_02"
    d2.mkdir(parents=True)
    (d2 / "cfd_summary.json").write_text(
        json.dumps({"design_id": "cand_2", "status": "FAILED", "converged": False, "error_message": "boom"}),
        encoding="utf-8",
    )

    # Case 3: cached result with converged=True and Bloc-5 uppercase CL/CD keys
    d3 = batch_dir / "design_cfd_03"
    d3.mkdir(parents=True)
    (d3 / "cfd_summary.json").write_text(
        json.dumps({"design_id": "cand_3", "converged": True, "CL": 0.36, "CD": 0.024, "Cm": -0.008}),
        encoding="utf-8",
    )

    executed_indices: list[int] = []

    def fake_single(idx, cand, mission, cfd_options, case_dir):
        executed_indices.append(idx)
        res = BatchCfdCandidateResult(
            candidate_index=idx,
            design_id=cand.id,
            folder_path=str(case_dir),
            status="SUCCESS",
            cl_vlm=cand.cl,
            cd_vlm=cand.cd,
            ld_vlm=cand.efficiency,
            cl_cfd=0.39,
            cd_cfd=0.026,
            ld_cfd=15.0,
            cmy_cfd=-0.01,
            cauchy_converged=True,
            iterations_completed=160,
        )
        res.compute_deltas()
        return res

    monkeypatch.setattr(cfd_runner, "_execute_single_cfd_case", fake_single)

    candidates = [
        CandidateResult(id="cand_1", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="cand_2", cl=0.35, cd=0.025, efficiency=14.0),
        CandidateResult(id="cand_3", cl=0.30, cd=0.020, efficiency=15.0),
    ]
    results = run_cfd_batch(candidates, Mission(), CfdOptions(), batch_dir, top_n=3)

    assert executed_indices == [1]
    assert [r.status for r in results] == ["SKIPPED", "SUCCESS", "SKIPPED"]

    assert results[0].cl_cfd == pytest.approx(0.44)
    assert results[0].cd_cfd == pytest.approx(0.022)
    assert results[0].ld_cfd == pytest.approx(20.0)
    assert results[0].cmy_cfd == pytest.approx(-0.015)
    assert results[0].cauchy_converged is True
    assert results[0].delta_cl_pct == pytest.approx(10.0)
    assert results[0].delta_cd_pct == pytest.approx(10.0)
    assert results[0].delta_ld_pct == pytest.approx(0.0)

    assert results[2].cl_cfd == pytest.approx(0.36)
    assert results[2].cd_cfd == pytest.approx(0.024)
    assert results[2].ld_cfd == pytest.approx(15.0)
    assert results[2].cmy_cfd == pytest.approx(-0.008)
    assert results[2].cauchy_converged is True


def test_run_cfd_batch_fault_tolerance_continues_on_failure(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    """Meshing errors, solver crashes, and NaN divergence are marked FAILED without aborting the batch."""

    def fake_build_su2_mesh(airplane, output_su2_path, **kwargs):
        out = Path(output_su2_path)
        case_name = out.parent.parent.name
        if case_name == "design_cfd_01":
            raise RuntimeError("Gmsh Delaunay failure on sharp edge")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text("NDIME= 3\nNELEM= 1\n", encoding="utf-8")
        return out

    def fake_run_su2_simulation(case_dir, cfg_path=None, **kwargs):
        cdir = Path(case_dir)
        res_dir = cdir / "results"
        res_dir.mkdir(parents=True, exist_ok=True)
        if cdir.name == "design_cfd_02":
            (res_dir / "history.csv").write_text(
                '"Inner_Iter","CL","CD","CMy","Cauchy[CD]"\n99,0.4000,0.0200,-0.0050,5.0e-5\n',
                encoding="utf-8",
            )
            (cdir / "solver.log").write_text("All convergence criteria satisfied.\n", encoding="utf-8")
        else:
            # Candidate 3 diverges to NaN
            (res_dir / "history.csv").write_text(
                '"Inner_Iter","CL","CD","CMy","Cauchy[CD]"\n4,nan,nan,nan,nan\n',
                encoding="utf-8",
            )
            (cdir / "solver.log").write_text("Divergence encountered.\n", encoding="utf-8")
        return {"returncode": 0, "log_path": cdir / "solver.log", "execution_time_sec": 0.5}

    monkeypatch.setattr(cfd_runner, "build_su2_mesh", fake_build_su2_mesh)
    monkeypatch.setattr(cfd_runner, "run_su2_simulation", fake_run_su2_simulation)

    x_vec = default_vector("smooth")
    candidates = [
        CandidateResult(id="fail_mesh", design=x_vec, cl=0.35, cd=0.02, efficiency=17.5),
        CandidateResult(id="ok_case", design=x_vec, cl=0.35, cd=0.02, efficiency=17.5),
        CandidateResult(id="nan_diverge", design=x_vec, cl=0.35, cd=0.02, efficiency=17.5),
    ]
    batch_dir = tmp_path / "fault_batch"
    results = run_cfd_batch(candidates, Mission(), CfdOptions(cauchy_elems=100), batch_dir, top_n=3)

    assert len(results) == 3
    assert results[0].status == "FAILED"
    assert "Gmsh Delaunay failure" in (results[0].error_message or "")
    assert results[0].cl_cfd is None

    assert results[1].status == "SUCCESS"
    assert results[1].cl_cfd == pytest.approx(0.40)
    assert results[1].cd_cfd == pytest.approx(0.02)
    assert results[1].cauchy_converged is True

    assert results[2].status == "FAILED"
    assert "Divergence" in (results[2].error_message or "")
    assert results[2].cl_cfd is None

    raw_batch = (batch_dir / "cfd_batch_summary.json").read_text(encoding="utf-8")
    assert "NaN" not in raw_batch and "Infinity" not in raw_batch
    parsed = json.loads(raw_batch)
    assert [entry["status"] for entry in parsed] == ["FAILED", "SUCCESS", "FAILED"]


def test_write_su2_cfg_enforces_roe_fd_and_cauchy_drag_criteria(tmp_path: Path):
    """write_su2_cfg emits ROE + ROE_LOW_DISSIPATION=FD (Mach<0.3) and Cauchy DRAG settings."""
    cfg_sub = CFDConfig(design_id="sub_01", v_inf_ms=16.0, max_iterations=800)
    bc_sub = compute_rans_boundary_conditions(cfg_sub, ref_chord_m=0.25)
    assert bc_sub.mach < 0.3

    sub_path = write_su2_cfg(
        tmp_path / "sub" / "0" / "su2_config.cfg",
        cfg_sub,
        bc_sub,
        s_ref=0.35,
        c_ref=0.25,
        x_cg_m=0.18,
        cauchy_converge=True,
    )
    sub_txt = sub_path.read_text(encoding="utf-8")
    assert "CONV_NUM_METHOD_FLOW= ROE" in sub_txt
    assert "ROE_LOW_DISSIPATION= FD" in sub_txt
    assert "CONV_FIELD= DRAG" in sub_txt
    assert "CONV_CAUCHY_ELEMS= 100" in sub_txt
    assert "CONV_CAUCHY_EPS= 1e-4" in sub_txt
    assert "ITER= 800" in sub_txt
    assert "HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF, CAUCHY )" in sub_txt

    cfg_high = CFDConfig(design_id="high_01", v_inf_ms=150.0, max_iterations=800)
    bc_high = compute_rans_boundary_conditions(cfg_high, ref_chord_m=0.25)
    assert bc_high.mach >= 0.3
    high_path = write_su2_cfg(
        tmp_path / "high" / "0" / "su2_config.cfg",
        cfg_high,
        bc_high,
        s_ref=0.35,
        c_ref=0.25,
        x_cg_m=0.18,
        cauchy_converge=True,
    )
    high_txt = high_path.read_text(encoding="utf-8")
    assert "CONV_NUM_METHOD_FLOW= ROE" in high_txt
    assert "ROE_LOW_DISSIPATION= FD" not in high_txt


def test_fast_integration_two_candidates_coarse_gmsh_mesh_and_service_facade(tmp_path: Path):
    """End-to-end coarse Gmsh volume meshing + mock SU2 subprocess + service facade + batch JSON."""
    mock_su2_py = tmp_path / "mock_su2_runner.py"
    mock_su2_py.write_text(
        """import sys
from pathlib import Path

cfg_path = Path(sys.argv[1])
assert cfg_path.exists(), f"Missing cfg: {cfg_path}"
cfg_txt = cfg_path.read_text(encoding="utf-8")
assert "CONV_NUM_METHOD_FLOW= ROE" in cfg_txt
assert "ROE_LOW_DISSIPATION= FD" in cfg_txt
assert "CONV_FIELD= DRAG" in cfg_txt
assert "CONV_CAUCHY_ELEMS= 5" in cfg_txt

mesh_path = Path("geometry/volume_mesh.su2")
assert mesh_path.exists() and mesh_path.stat().st_size > 0
mesh_txt = mesh_path.read_text(encoding="utf-8", errors="replace")
assert "MARKER_TAG= WALL" in mesh_txt and "MARKER_TAG= FARFIELD" in mesh_txt

case_name = Path.cwd().name
cl_val = 0.3820 if case_name == "design_cfd_01" else 0.3410
cd_val = 0.0245 if case_name == "design_cfd_01" else 0.0215
cmy_val = -0.0045 if case_name == "design_cfd_01" else -0.0032

results_dir = Path("results")
results_dir.mkdir(parents=True, exist_ok=True)
(results_dir / "history.csv").write_text(
    '"Time_Iter","Outer_Iter","Inner_Iter","rms[Rho]","CD","CL","CMy","Cauchy[CD]"\\n'
    f'0,0,0,-2.1,{cd_val * 1.3:.6f},{cl_val * 0.85:.6f},{cmy_val:.6f},1.0e-1\\n'
    f'0,0,11,-5.4,{cd_val:.6f},{cl_val:.6f},{cmy_val:.6f},2.5e-5\\n',
    encoding="utf-8",
)
print("All convergence criteria satisfied.")
print("Exit Success (SU2_CFD)")
""",
        encoding="utf-8",
    )

    job = JobConfig()
    var_keys = keys_for(job.param_mode)
    x1 = default_vector(job.param_mode)
    x2 = default_vector(job.param_mode)
    x2[0] = 1.45  # slightly smaller span for second Pareto candidate

    rows = []
    for idx, x_vec in enumerate((x1, x2), start=1):
        ev = evaluate_design(x_vec, job)
        assert ev["valid"], ev["error"]
        row: dict[str, Any] = {k: float(v) for k, v in zip(var_keys, x_vec)}
        row.update({k: ev[k] for k in ev if isinstance(ev[k], (int, float, bool))})
        row["id"] = f"pareto_cand_{idx:02d}"
        row["rang"] = idx
        rows.append(row)
    pareto_df = pd.DataFrame(rows)

    batch_dir = tmp_path / "cfd_runs"
    opts = CfdOptions(
        max_iterations=15,
        cauchy_elems=5,
        cauchy_eps=1e-4,
        conv_startiter=2,
        farfield_radius=4.0,
        wall_mesh_size=0.12,
        farfield_mesh_size=1.2,
        solver_executable=str(mock_su2_py),
        output_paraview=False,
    )

    out = run_pareto_cfd_batch(
        job,
        pareto_df,
        output_dir=batch_dir,
        top_n=2,
        cfd_options=opts,
    )
    assert out["n_success"] == 2
    assert out["n_failed"] == 0
    assert out["n_skipped"] == 0
    assert out["summary_path"] == batch_dir / "cfd_batch_summary.json"
    assert len(out["results_df"]) == 2

    results: list[BatchCfdCandidateResult] = out["results"]
    expected = [
        (0.3820, 0.0245, -0.0045, rows[0]),
        (0.3410, 0.0215, -0.0032, rows[1]),
    ]
    for idx, (res, (cl_cfd, cd_cfd, cmy_cfd, ref_row)) in enumerate(zip(results, expected), start=1):
        cdir = batch_dir / f"design_cfd_{idx:02d}"
        assert res.status == "SUCCESS"
        assert res.cauchy_converged is True
        assert res.iterations_completed == 12
        assert (cdir / "geometry" / "geometry.stl").exists()
        assert (cdir / "geometry" / "volume_mesh.su2").exists()
        assert (cdir / "0" / "su2_config.cfg").exists()
        assert (cdir / "solver.log").exists()
        assert (cdir / "cfd_summary.json").exists()

        su2_info = inspect_su2_mesh(cdir / "geometry" / "volume_mesh.su2", check_orientation=True)
        assert su2_info["nelem"] > 0
        assert su2_info["markers"]["WALL"] > 0
        assert su2_info["markers"]["FARFIELD"] > 0
        assert su2_info["n_negative_volume_tets"] == 0

        ld_cfd = cl_cfd / cd_cfd
        assert res.cl_cfd == pytest.approx(cl_cfd)
        assert res.cd_cfd == pytest.approx(cd_cfd)
        assert res.ld_cfd == pytest.approx(ld_cfd)
        assert res.cmy_cfd == pytest.approx(cmy_cfd)
        assert res.delta_cl_pct == pytest.approx(((cl_cfd - ref_row["CL_cruise"]) / ref_row["CL_cruise"]) * 100.0)
        assert res.delta_cd_pct == pytest.approx(((cd_cfd - ref_row["CD"]) / ref_row["CD"]) * 100.0)
        assert res.delta_ld_pct == pytest.approx(((ld_cfd - ref_row["finesse"]) / ref_row["finesse"]) * 100.0)

    reloaded = load_cfd_batch_summary(batch_dir)
    assert len(reloaded) == 2
    assert reloaded[0].delta_cl_pct == pytest.approx(results[0].delta_cl_pct)
    assert reloaded[1].delta_cd_pct == pytest.approx(results[1].delta_cd_pct)

    # Second run on the same directory must skip both completed cases
    out_rerun = run_pareto_cfd_batch(
        job,
        pareto_df,
        output_dir=batch_dir,
        top_n=2,
        cfd_options=opts,
    )
    assert out_rerun["n_skipped"] == 2
    assert out_rerun["n_success"] == 0


@pytest.mark.skipif(shutil.which("SU2_CFD") is None, reason="SU2_CFD non installé dans le PATH")
def test_real_su2_cfd_smoke_if_installed(tmp_path: Path):
    """Smoke test with the native SU2_CFD binary on a very coarse Gmsh mesh (5 iterations)."""
    x_vec = default_vector("smooth")
    cand = CandidateResult(id="real_su2_smoke", design=x_vec, cl=0.369, cd=0.022, efficiency=16.77)
    opts = CfdOptions(
        max_iterations=5,
        conv_startiter=2,
        cauchy_elems=3,
        cauchy_eps=1e-4,
        farfield_radius=3.5,
        wall_mesh_size=0.15,
        farfield_mesh_size=1.5,
        n_procs=1,
        timeout_sec=60.0,
        output_paraview=False,
    )
    batch_dir = tmp_path / "real_su2_batch"
    results = run_cfd_batch([cand], Mission(), opts, batch_dir, top_n=1)
    assert len(results) == 1
    res = results[0]
    assert res.status == "SUCCESS", res.error_message
    assert res.cl_cfd is not None and np.isfinite(res.cl_cfd)
    assert res.cd_cfd is not None and np.isfinite(res.cd_cfd)
    assert res.iterations_completed == 5
    assert res.cauchy_converged is False
    log_txt = (batch_dir / "design_cfd_01" / "solver.log").read_text(encoding="utf-8", errors="replace")
    assert "Exit Success (SU2_CFD)" in log_txt
