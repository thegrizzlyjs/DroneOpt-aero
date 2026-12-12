"""Unit and integration tests for Bloc 6 Step 2: hybrid VLM/CFD selection and re-ranking."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd
import pytest

from droneopt.cfd_runner import BatchCfdCandidateResult, CandidateResult
from droneopt.config import JobConfig, default_vector, keys_for
from droneopt.evaluate import evaluate_design
from droneopt.selection import (
    CfdSelectionCriteria,
    aero_fidelity_score,
    compute_cfd_static_margin,
    rank_pareto_with_cfd,
)
from droneopt.service import load_run_analysis, select_compromise, select_compromise_with_cfd


def _make_cfd_result(
    idx: int,
    design_id: str,
    *,
    cl_vlm: float,
    cd_vlm: float,
    cl_cfd: float | None,
    cd_cfd: float | None,
    cmy_cfd: float | None = 0.0,
    status: str = "SUCCESS",
    cauchy_converged: bool = True,
    compute_deltas: bool = True,
) -> BatchCfdCandidateResult:
    ld_vlm = cl_vlm / cd_vlm if cd_vlm > 0.0 else 0.0
    ld_cfd = (cl_cfd / cd_cfd) if (cl_cfd is not None and cd_cfd is not None and cd_cfd > 0.0) else None
    res = BatchCfdCandidateResult(
        candidate_index=idx,
        design_id=design_id,
        folder_path=f"/tmp/design_cfd_{idx + 1:02d}",
        status=status,
        cl_vlm=cl_vlm,
        cd_vlm=cd_vlm,
        ld_vlm=ld_vlm,
        cl_cfd=cl_cfd,
        cd_cfd=cd_cfd,
        ld_cfd=ld_cfd,
        cmy_cfd=cmy_cfd,
        cauchy_converged=cauchy_converged,
        iterations_completed=120 if status in {"SUCCESS", "SKIPPED"} else 0,
    )
    if compute_deltas:
        res.compute_deltas()
    return res


def test_viscous_excess_drag_demotes_vlm_top_candidate():
    """A VLM #1 candidate penalized by RANS viscous pressure drag is overtaken by robust #2."""
    pareto_candidates = [
        CandidateResult(id="cand_vlm_1", cl=0.45, cd=0.018, efficiency=25.0),
        CandidateResult(id="cand_vlm_2", cl=0.42, cd=0.021, efficiency=20.0),
    ]
    cfd_results = [
        _make_cfd_result(0, "cand_vlm_1", cl_vlm=0.45, cd_vlm=0.018, cl_cfd=0.43, cd_cfd=0.032),
        _make_cfd_result(1, "cand_vlm_2", cl_vlm=0.42, cd_vlm=0.021, cl_cfd=0.41, cd_cfd=0.022),
    ]

    ranked, cal_stats = rank_pareto_with_cfd(pareto_candidates, cfd_results, CfdSelectionCriteria())

    assert [r.candidate_id for r in ranked] == ["cand_vlm_2", "cand_vlm_1"]
    top, second = ranked
    assert top.original_rank == 2
    assert top.final_rank == 1
    assert top.is_rejected is False
    assert top.cl_final == pytest.approx(0.41)
    assert top.cd_final == pytest.approx(0.022)
    assert top.ld_final == pytest.approx(0.41 / 0.022)
    assert 0.9 < top.fidelity_score <= 1.0

    assert second.original_rank == 1
    assert second.final_rank == 2
    assert second.is_rejected is False
    assert second.ld_final == pytest.approx(0.43 / 0.032)
    assert second.fidelity_score < top.fidelity_score
    assert cal_stats["avg_delta_cd"] == pytest.approx(((0.032 - 0.018) + (0.022 - 0.021)) / 2.0)


def test_severe_cl_drop_guardrail_rejects_and_relegates_candidate():
    """A 30% CL drop triggers hard rejection, bottom relegation, and exclusion from calibration."""
    pareto_candidates = [
        CandidateResult(id="cand_stall", cl=0.50, cd=0.020, efficiency=25.0),
        CandidateResult(id="cand_ok", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="cand_neighbor", cl=0.38, cd=0.021, efficiency=18.1),
    ]
    cfd_results = [
        # 30% CL drop (> default 25%)
        _make_cfd_result(0, "cand_stall", cl_vlm=0.50, cd_vlm=0.020, cl_cfd=0.35, cd_cfd=0.045),
        _make_cfd_result(1, "cand_ok", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=0.39, cd_cfd=0.022),
    ]

    ranked, cal_stats = rank_pareto_with_cfd(
        pareto_candidates,
        cfd_results,
        CfdSelectionCriteria(max_cl_drop_pct=25.0),
    )

    assert [r.candidate_id for r in ranked] == ["cand_ok", "cand_neighbor", "cand_stall"]
    rejected = ranked[-1]
    assert rejected.candidate_id == "cand_stall"
    assert rejected.is_rejected is True
    assert rejected.final_rank == 3
    assert rejected.rejection_reason is not None
    assert "30.0%" in rejected.rejection_reason
    assert "25.0%" in rejected.rejection_reason

    # Calibration must ignore rejected cand_stall and use only cand_ok
    assert cal_stats["avg_delta_cd"] == pytest.approx(0.022 - 0.020)
    assert cal_stats["avg_ratio_cl"] == pytest.approx(0.39 / 0.40)


def test_delta_calibration_applied_to_unsimulated_pareto_neighbors():
    """Unsimulated Pareto neighbors receive avg_delta_cd and avg_ratio_cl from valid CFD runs."""
    candidates = [
        CandidateResult(id="c1", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="c2", cl=0.50, cd=0.025, efficiency=20.0),
        CandidateResult(id="c3", cl=0.36, cd=0.018, efficiency=20.0),
        CandidateResult(id="c4", cl=0.44, cd=0.024, efficiency=18.33),
        CandidateResult(id="c5", cl=0.30, cd=0.019, efficiency=15.79),
    ]
    # c1: dCD = +0.002, K_CL = 0.38/0.40 = 0.95
    # c2: dCD = +0.004, K_CL = 0.45/0.50 = 0.90 -> avg_dCD = +0.003, avg_K_CL = 0.925
    cfd_results = [
        _make_cfd_result(0, "c1", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=0.38, cd_cfd=0.022, status="SUCCESS"),
        _make_cfd_result(1, "c2", cl_vlm=0.50, cd_vlm=0.025, cl_cfd=0.45, cd_cfd=0.029, status="SKIPPED"),
    ]

    ranked, cal_stats = rank_pareto_with_cfd(candidates, cfd_results, CfdSelectionCriteria())
    assert cal_stats["avg_delta_cd"] == pytest.approx(0.003)
    assert cal_stats["avg_ratio_cl"] == pytest.approx(0.925)

    by_id = {r.candidate_id: r for r in ranked}
    for orig_cand in candidates[2:]:
        rc = by_id[orig_cand.id]
        exp_cl = orig_cand.cl * 0.925
        exp_cd = orig_cand.cd + 0.003
        assert rc.is_cfd_simulated is False
        assert rc.is_rejected is False
        assert rc.fidelity_score == pytest.approx(0.5)
        assert rc.cl_final == pytest.approx(exp_cl)
        assert rc.cd_final == pytest.approx(exp_cd)
        assert rc.ld_final == pytest.approx(exp_cl / exp_cd)

    # Disabling delta calibration leaves unsimulated neighbors at their raw VLM metrics
    ranked_raw, _ = rank_pareto_with_cfd(
        candidates,
        cfd_results,
        CfdSelectionCriteria(apply_delta_calibration=False),
    )
    by_id_raw = {r.candidate_id: r for r in ranked_raw}
    assert by_id_raw["c3"].cl_final == pytest.approx(0.36)
    assert by_id_raw["c3"].cd_final == pytest.approx(0.018)


def test_cauchy_non_convergence_failed_status_and_nan_guardrails():
    """Failed runs, NaN metrics, and non-converged Cauchy histories are rejected when required."""
    candidates = [
        CandidateResult(id="c_failed", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="c_nocauchy", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="c_nan", cl=0.40, cd=0.020, efficiency=20.0),
        CandidateResult(id="c_ok", cl=0.38, cd=0.021, efficiency=18.1),
    ]
    cfd_results = [
        _make_cfd_result(
            0, "c_failed", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=None, cd_cfd=None, status="FAILED", cauchy_converged=False
        ),
        _make_cfd_result(1, "c_nocauchy", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=0.40, cd_cfd=0.019, cauchy_converged=False),
        _make_cfd_result(
            2, "c_nan", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=float("nan"), cd_cfd=0.020, cauchy_converged=True
        ),
        _make_cfd_result(3, "c_ok", cl_vlm=0.38, cd_vlm=0.021, cl_cfd=0.37, cd_cfd=0.022, cauchy_converged=True),
    ]

    ranked, _ = rank_pareto_with_cfd(
        candidates,
        cfd_results,
        CfdSelectionCriteria(require_cauchy_convergence=True),
    )
    by_id = {r.candidate_id: r for r in ranked}
    assert ranked[0].candidate_id == "c_ok"
    assert by_id["c_ok"].is_rejected is False
    assert by_id["c_failed"].is_rejected is True
    assert "Failed" in (by_id["c_failed"].rejection_reason or "")
    assert by_id["c_nocauchy"].is_rejected is True
    assert "Cauchy" in (by_id["c_nocauchy"].rejection_reason or "")
    assert by_id["c_nan"].is_rejected is True

    # Relaxing Cauchy requirement allows c_nocauchy through
    ranked_relaxed, _ = rank_pareto_with_cfd(
        candidates,
        cfd_results,
        CfdSelectionCriteria(require_cauchy_convergence=False),
    )
    by_id_rel = {r.candidate_id: r for r in ranked_relaxed}
    assert by_id_rel["c_nocauchy"].is_rejected is False
    assert ranked_relaxed[0].candidate_id == "c_nocauchy"


def test_cfd_static_margin_violation_guardrail():
    """Residual CFD CMy shifting static margin outside [sm_min, sm_max] triggers rejection."""
    # Positive CMy (nose-up) shifts aerodynamic center forward -> lowers SM: 0.05 - (+0.020 / 0.40) = 0.00 < 0.03
    sm_low = compute_cfd_static_margin(sm_vlm=0.05, cl_cfd=0.40, cmy_cfd=0.020)
    assert sm_low == pytest.approx(0.0)
    # Negative CMy (nose-down) raises SM: 0.10 - (-0.032 / 0.40) = 0.18 > 0.15
    sm_high = compute_cfd_static_margin(sm_vlm=0.10, cl_cfd=0.40, cmy_cfd=-0.032)
    assert sm_high == pytest.approx(0.18)

    candidates = [
        CandidateResult(id="c_unstable_sm", cl=0.40, cd=0.018, efficiency=22.2, metrics={"static_margin_pct": 5.0}),
        CandidateResult(id="c_overstable_sm", cl=0.40, cd=0.019, efficiency=21.1, metrics={"static_margin_pct": 10.0}),
        CandidateResult(id="c_valid_sm", cl=0.40, cd=0.021, efficiency=19.0, metrics={"static_margin_pct": 8.0}),
    ]
    cfd_results = [
        _make_cfd_result(0, "c_unstable_sm", cl_vlm=0.40, cd_vlm=0.018, cl_cfd=0.40, cd_cfd=0.018, cmy_cfd=0.020),
        _make_cfd_result(1, "c_overstable_sm", cl_vlm=0.40, cd_vlm=0.019, cl_cfd=0.40, cd_cfd=0.019, cmy_cfd=-0.032),
        _make_cfd_result(2, "c_valid_sm", cl_vlm=0.40, cd_vlm=0.021, cl_cfd=0.40, cd_cfd=0.021, cmy_cfd=-0.004),
    ]

    ranked, cal_stats = rank_pareto_with_cfd(
        candidates,
        cfd_results,
        CfdSelectionCriteria(sm_min=0.03, sm_max=0.15),
    )
    assert ranked[0].candidate_id == "c_valid_sm"
    assert ranked[0].is_rejected is False
    assert ranked[0].sm_cfd == pytest.approx(0.09)

    by_id = {r.candidate_id: r for r in ranked}
    assert by_id["c_unstable_sm"].is_rejected is True
    assert "Static Margin" in (by_id["c_unstable_sm"].rejection_reason or "")
    assert by_id["c_overstable_sm"].is_rejected is True
    assert "Static Margin" in (by_id["c_overstable_sm"].rejection_reason or "")
    assert cal_stats["avg_delta_cd"] == pytest.approx(0.0)


def test_aero_fidelity_score_and_service_hybrid_compromise_reranking(tmp_path: Path):
    """Fidelity score bounds hold and select_compromise_with_cfd re-ranks real Pareto rows."""
    assert aero_fidelity_score(0.0, 0.0) == pytest.approx(1.0)
    assert aero_fidelity_score(10.0, 10.0) == pytest.approx(0.90)
    assert aero_fidelity_score(120.0, 120.0) == pytest.approx(0.0)

    # Even when delta_cl_pct/delta_cd_pct are None on BatchCfdCandidateResult, rank_pareto_with_cfd computes them
    c_raw = [CandidateResult(id="c_nodelta", cl=0.40, cd=0.020, efficiency=20.0)]
    r_raw = [
        _make_cfd_result(0, "c_nodelta", cl_vlm=0.40, cd_vlm=0.020, cl_cfd=0.36, cd_cfd=0.022, compute_deltas=False)
    ]
    ranked_nodelta, _ = rank_pareto_with_cfd(c_raw, r_raw, CfdSelectionCriteria())
    # |dCL|=10%, |dCD|=10% -> score = 1 - 20/200 = 0.90
    assert ranked_nodelta[0].fidelity_score == pytest.approx(0.90)

    # End-to-end service test with 3 Pareto designs
    job = JobConfig(objectives=["endurance", "finesse"])
    var_keys = keys_for(job.param_mode)
    x_base = default_vector(job.param_mode)
    # Create 3 distinct non-dominated designs by varying span and c0
    vectors = [
        x_base.copy(),
        x_base.copy(),
        x_base.copy(),
    ]
    vectors[0][0] = 1.85  # Design 1: high span -> highest VLM finesse/endurance
    vectors[1][0] = 1.65  # Design 2: moderate span
    vectors[2][0] = 1.45  # Design 3: unsimulated neighbor

    rows = []
    for _idx, x_vec in enumerate(vectors):
        ev = evaluate_design(x_vec, job)
        assert ev["valid"], ev["error"]
        row = {k: float(v) for k, v in zip(var_keys, x_vec)}
        row.update({k: ev[k] for k in ev if isinstance(ev[k], (int, float, bool))})
        row["valid"] = True
        row["feasible"] = True
        rows.append(row)

    run_dir = tmp_path / "run_hybrid"
    run_dir.mkdir()
    job.to_json(str(run_dir / "job.json"))
    hist = pd.DataFrame(rows)
    analysis = load_run_analysis(run_dir, hist)
    assert len(analysis["front"]) >= 2

    weights = {"endurance": 1.0, "finesse": 1.0}
    vlm_comp = select_compromise(analysis, weights, "tchebycheff", {})
    assert vlm_comp is not None
    vlm_top_row = vlm_comp["ranked"].iloc[0]
    vlm_second_row = vlm_comp["ranked"].iloc[1]
    assert vlm_top_row["span_m"] > vlm_second_row["span_m"]

    # Simulate CFD where VLM #1 suffers heavy RANS drag (CD doubled), while VLM #2 matches VLM well
    cfd_batch = [
        _make_cfd_result(
            0,
            "pareto_01",
            cl_vlm=float(vlm_top_row["CL_cruise"]),
            cd_vlm=float(vlm_top_row["CD"]),
            cl_cfd=float(vlm_top_row["CL_cruise"]) * 0.95,
            cd_cfd=float(vlm_top_row["CD"]) * 1.80,
            cmy_cfd=0.0,
        ),
        _make_cfd_result(
            1,
            "pareto_02",
            cl_vlm=float(vlm_second_row["CL_cruise"]),
            cd_vlm=float(vlm_second_row["CD"]),
            cl_cfd=float(vlm_second_row["CL_cruise"]) * 0.99,
            cd_cfd=float(vlm_second_row["CD"]) * 1.02,
            cmy_cfd=0.0,
        ),
    ]

    hybrid_comp = select_compromise_with_cfd(
        analysis,
        cfd_batch,
        weights,
        method="tchebycheff",
        criteria=CfdSelectionCriteria(sm_min=-0.20, sm_max=0.40),
    )
    assert hybrid_comp is not None
    assert hybrid_comp["all_rejected"] is False
    assert hybrid_comp["best"]["span_m"] == pytest.approx(float(vlm_second_row["span_m"]))
    assert hybrid_comp["best"]["finesse"] < float(vlm_second_row["finesse"])
    assert hybrid_comp["best"]["endurance_min"] < float(vlm_second_row["endurance_min"])
