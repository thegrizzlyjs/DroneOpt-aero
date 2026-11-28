"""Streamlit UI integration tests for mass, winglets, fins, and multi-candidate CFD reranking."""
from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from droneopt import service
from droneopt.cfd_runner import BatchCfdCandidateResult
from droneopt.config import JobConfig, default_vector, keys_for
from droneopt.evaluate import evaluate_design


def test_mass_and_winglet_controls_render_and_enable():
    """The project page exposes functional winglet and provisional-mass controls."""
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception

    app.checkbox(key="WingletConfig.enabled").set_value(True).run()
    assert not app.exception
    assert {widget.label for widget in app.slider} >= {
        "Hauteur du winglet (m)",
        "Cant depuis l'horizontale (°)",
        "Rapport de corde au sommet",
        "Toe-in (°)",
    }

    app.checkbox(key="MassBreakdown.enabled").set_value(True).run()
    assert not app.exception
    assert app.get_by_key("mass_breakdown_editor") is not None
    assert any("[HYPOTHÈSE PROVISOIRE]" in warning.value for warning in app.warning)


def test_fins_panel_modes_sliders_and_nsga_checkbox():
    """Project tab exposes vertical fin mode selector, sliders, and NSGA-II flag cleanly."""
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert app.session_state["job"].fins.enabled is False
    assert app.get_by_key("fins.mode") is not None

    # Switch to Central fin mode
    app.radio(key="fins.mode").set_value("central").run()
    assert not app.exception
    job_central = app.session_state["job"]
    assert job_central.fins.enabled is True
    assert job_central.fins.layout == "central"
    assert job_central.fins.span_fraction == 0.0
    assert job_central.constraints.check_directional is True

    slider_labels = {w.label for w in app.slider}
    assert {
        "Hauteur de dérive h_fin (m)",
        "Corde à l'emplanture (m)",
        "Flèche du bord d'attaque (°)",
    }.issubset(slider_labels)
    assert "Position en envergure (%)" not in slider_labels
    assert app.get_by_key("fins.optimize_fins") is not None

    # Switch to Twin fin mode and adjust every fin control
    app.radio(key="fins.mode").set_value("twin").run()
    assert not app.exception
    assert "Position en envergure (%)" in {w.label for w in app.slider}

    app.slider(key="fins.height_m").set_value(0.22)
    app.slider(key="fins.root_chord_m").set_value(0.16)
    app.slider(key="fins.sweep_deg").set_value(30.0)
    app.slider(key="fins.span_fraction_pct").set_value(55)
    app.checkbox(key="fins.optimize_fins").set_value(True)
    app.run()
    assert not app.exception

    job_twin = app.session_state["job"]
    assert job_twin.fins.enabled is True
    assert job_twin.fins.layout == "twin"
    assert job_twin.fins.height_m == pytest.approx(0.22)
    assert job_twin.fins.root_chord_m == pytest.approx(0.16)
    assert job_twin.fins.sweep_deg == pytest.approx(30.0)
    assert job_twin.fins.span_fraction == pytest.approx(0.55)
    assert job_twin.fins.optimize_fins is True

    # Disable again preserves disabled state cleanly
    app.radio(key="fins.mode").set_value("disabled").run()
    assert not app.exception
    assert app.session_state["job"].fins.enabled is False


def test_compromise_cfd_batch_ui_progress_table_and_reranking_updates_chosen(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """Compromise tab executes Top-N CFD batch with progress bar, comparison table, and CFD reranking."""
    run_dir = tmp_path / "run_demo"
    run_dir.mkdir(parents=True)
    job = JobConfig(param_mode="smooth")
    job.to_json(str(run_dir / "job.json"))

    x = default_vector("smooth")
    base_eval = evaluate_design(x, job)
    vkeys = keys_for("smooth")

    def _make_row(
        *,
        span_delta: float,
        endurance: float,
        sm_pct: float,
        vmax: float,
        vstall: float,
        cl_c: float,
        cd_c: float,
    ) -> dict[str, object]:
        row: dict[str, object] = {k: float(v) for k, v in zip(vkeys, x)}
        row["span"] = float(x[0]) + span_delta
        for k, v in base_eval.items():
            if isinstance(v, (int, float, bool)) and not isinstance(v, list):
                row[k] = v
        row["endurance_min"] = endurance
        row["static_margin_pct"] = sm_pct
        row["vmax_ms"] = vmax
        row["vstall_ms"] = vstall
        row["CL_cruise"] = cl_c
        row["CD"] = cd_c
        row["finesse"] = cl_c / cd_c
        row["cm_trim"] = -0.010
        row["valid"] = True
        row["feasible"] = True
        return row

    # Three mutually non-dominated candidates across ["endurance", "stability", "vmax", "vstall"]
    rows = [
        _make_row(span_delta=0.00, endurance=66.0, sm_pct=9.5, vmax=25.0, vstall=9.6, cl_c=0.42, cd_c=0.020),
        _make_row(span_delta=0.02, endurance=60.0, sm_pct=10.5, vmax=24.5, vstall=9.0, cl_c=0.45, cd_c=0.022),
        _make_row(span_delta=0.04, endurance=59.0, sm_pct=13.5, vmax=28.0, vstall=9.8, cl_c=0.41, cd_c=0.021),
    ]
    pd.DataFrame(rows).to_csv(run_dir / "history.csv", index=False)

    progress_events: list[tuple[int, int, str]] = []

    def fake_run_cfd_batch(
        *,
        candidates,
        mission_config,
        cfd_options,
        output_dir,
        top_n=3,
        progress_callback=None,
    ):
        out_dir = Path(output_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        selected = list(candidates)[: int(top_n)]
        results: list[BatchCfdCandidateResult] = []
        for idx, cand in enumerate(selected):
            case_name = f"design_cfd_{idx + 1:02d}"
            progress_events.append((idx + 1, len(selected), case_name))
            if progress_callback is not None:
                progress_callback(idx + 1, len(selected), case_name)

            if idx == 0:
                # Original VLM #1 suffers massive stall & high drag -> REJECTED
                res = BatchCfdCandidateResult(
                    candidate_index=idx,
                    design_id=cand.id,
                    folder_path=str(out_dir / case_name),
                    status="SUCCESS",
                    cl_vlm=cand.cl,
                    cd_vlm=cand.cd,
                    ld_vlm=cand.efficiency,
                    cl_cfd=0.25,
                    cd_cfd=0.045,
                    ld_cfd=0.25 / 0.045,
                    cmy_cfd=-0.010,
                    cauchy_converged=True,
                    iterations_completed=120,
                )
            elif idx == 1:
                # Candidate #2 diverges / fails
                res = BatchCfdCandidateResult(
                    candidate_index=idx,
                    design_id=cand.id,
                    folder_path=str(out_dir / case_name),
                    status="FAILED",
                    error_message="Non-convergence",
                    cl_vlm=cand.cl,
                    cd_vlm=cand.cd,
                    ld_vlm=cand.efficiency,
                    cauchy_converged=False,
                    iterations_completed=50,
                )
            else:
                # Candidate #3 excels in RANS CFD -> promoted to TOP 1
                res = BatchCfdCandidateResult(
                    candidate_index=idx,
                    design_id=cand.id,
                    folder_path=str(out_dir / case_name),
                    status="SUCCESS",
                    cl_vlm=cand.cl,
                    cd_vlm=cand.cd,
                    ld_vlm=cand.efficiency,
                    cl_cfd=0.44,
                    cd_cfd=0.017,
                    ld_cfd=0.44 / 0.017,
                    cmy_cfd=-0.010,
                    cauchy_converged=True,
                    iterations_completed=140,
                )
            res.compute_deltas()
            results.append(res)

        (out_dir / "cfd_batch_summary.json").write_text(
            json.dumps([r.to_dict() for r in results], indent=2),
            encoding="utf-8",
        )
        return results

    orig_prepare_export_bundle = service.prepare_export_bundle
    monkeypatch.setattr(service, "list_completed_runs", lambda _runs_root: [run_dir])
    monkeypatch.setattr(service, "run_cfd_batch", fake_run_cfd_batch)
    monkeypatch.setattr(service, "prepare_export_bundle", lambda ch, _runs_root: orig_prepare_export_bundle(ch, tmp_path))

    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception
    assert app.session_state["chosen"] is not None
    vlm_chosen_span = float(app.session_state["chosen"]["best"]["span"])

    # Launch Top-3 CFD validation
    app.number_input(key="cfd_batch.top_n").set_value(3)
    app.button(key="cfd_batch.launch").click().run()
    assert not app.exception
    assert progress_events == [(1, 3, "design_cfd_01"), (2, 3, "design_cfd_02"), (3, 3, "design_cfd_03")]

    # Comparison table must display all required columns and guardrail decisions
    expected_cols = {
        "ID Design",
        "CL (VLM)",
        "CL (CFD)",
        "Δ CL (%)",
        "CD (VLM)",
        "CD (CFD)",
        "Δ CD (%)",
        "Fidélité",
        "Statut Cauchy",
        "Décision",
    }
    comp_dfs = [df.value for df in app.dataframe if expected_cols.issubset(set(df.value.columns))]
    assert len(comp_dfs) == 1
    comp_df = comp_dfs[0]
    assert len(comp_df) == 3
    assert any(str(d).startswith("REJET") for d in comp_df["Décision"])
    assert "TOP 1" in list(comp_df["Décision"])

    # While still in VLM ranking mode, chosen design remains VLM #1
    assert app.radio(key="cfd_batch.ranking_mode").value == "vlm"
    assert float(app.session_state["chosen"]["best"]["span"]) == pytest.approx(vlm_chosen_span)

    # Toggle to CFD High-Fidelity ranking -> selected model & export target switch immediately to CFD TOP 1
    app.radio(key="cfd_batch.ranking_mode").set_value("cfd").run()
    assert not app.exception
    cfd_chosen = app.session_state["chosen"]
    assert float(cfd_chosen["best"]["span"]) != pytest.approx(vlm_chosen_span)
    assert float(cfd_chosen["best"]["CL_cruise"]) == pytest.approx(0.44)
    assert float(cfd_chosen["best"]["CD"]) == pytest.approx(0.017)
    assert any("CFD Haute Fidélité actif" in s.value for s in app.success)
    # Export tab reflects updated selection cleanly
    assert app.get_by_key("export.download_stl") is not None
