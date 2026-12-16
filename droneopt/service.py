"""Service layer orchestrating configuration, evaluation, compromise analysis, and export.

Keeps all numerical calculations, aerodynamic evaluations, mass-balance accounting,
and file-system run orchestration independent of the desktop interface.
"""

from __future__ import annotations

import inspect
import io
import json
import os
import subprocess
import sys
import tempfile
import time
import zipfile
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from .aero import compute_vlm_polar, profile_cd0
from .cancellation import reap_detached
from .cfd_runner import (
    BatchCfdCandidateResult,
    CandidateResult,
    CFDConfig,
    CfdOptions,
    SolverMode,
    detect_cfd_solvers,
    launch_cfd_case,
    list_cfd_cases,
    load_cfd_results,
    prepare_cfd_case,
    read_cfd_status,
    read_solver_log_tail,
    run_cfd_batch,
    run_single_cfd,
    stop_cfd_case,
)
from .cfd_runner import (
    allocate_cfd_cpu_cores as allocate_cfd_cpu_cores,
)
from .cfd_runner import (
    default_standard_binary_dirs as default_standard_binary_dirs,
)
from .cfd_runner import (
    resolve_resource_path as resolve_resource_path,
)
from .config import (
    EFFORT_PRESETS,
    MASS_INVENTORY_CATEGORIES,
    OBJECTIVES,
    BatteryBay,
    JobConfig,
    decode,
    infer_param_mode,
    keys_for,
    planform,
    update_bounds_from_rows,
    variables_for,
    variables_near_bounds,
)
from .evaluate import active_constraints, evaluate_design, violated_constraints
from .geometry import sections_table, wing_triangles, write_stl
from .geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS as DEFAULT_MIN_TE_THICKNESS,
)
from .geometry_3d import (
    DEFAULT_WEB_MAX_CELLS,
    CFDFieldDataset,
    Viewer3DOptions,
    build_3d_plotter,
    build_airplane_3d,
    build_propeller_3d_assembly,
    build_wing_mesh,
    export_cad_step_assembly,
    export_stl,
    export_stl_bytes,
    ingest_cfd_vtk,
    launch_native_cfd_viewer,
    recommend_render_strategy,
)
from .geometry_3d import (
    build_fast_aircraft_preview_mesh as build_fast_aircraft_preview_mesh,
)
from .geometry_3d import (
    build_fast_propeller_preview_mesh as build_fast_propeller_preview_mesh,
)
from .geometry_3d import (
    select_cfd_result_file as select_cfd_result_file,
)
from .geometry_3d import (
    select_render_backend as select_render_backend,
)
from .geometry_3d import (
    validate_mesh as validate_mesh,
)
from .selection import (
    CfdSelectionCriteria,
    RankedCandidate,
    aero_fidelity_score,
    apply_filters,
    pareto_front,
    rank_designs,
    recalibrate_pareto_dataframe,
)
from .selection import (
    rank_pareto_with_cfd as rank_pareto_with_cfd,
)
from .structure import compute_mass_and_cg as compute_mass_and_cg

DEFAULT_HARDWARE_CONFIG_NAME = "config_materiel.json"
DEFAULT_SAMPLE_VTU_REL = Path("data") / "sample_cfd_result.vtu"

METRIC_LABELS: dict[str, tuple[str, str, int]] = {
    "mass_kg": ("Masse totale", "kg", 3),
    "struct_mass_kg": ("Masse structurelle", "kg", 3),
    "area_m2": ("Surface", "m²", 3),
    "aspect_ratio": ("Allongement", "", 1),
    "wing_loading_Npm2": ("Charge alaire", "N/m²", 1),
    "CL_cruise": ("CL de croisière", "", 3),
    "alpha_trim_deg": ("Incidence de trim", "°", 2),
    "cm_trim": ("Cm au trim", "", 4),
    "cnb": ("Cn_beta", "", 3),
    "cl_ratio_max_cruise": ("cl/clmax maximal en croisière", "", 3),
    "finesse": ("Finesse L/D", "", 1),
    "oswald": ("Facteur d'Oswald", "", 2),
    "power_W": ("Puissance électrique en croisière", "W", 1),
    "endurance_min": ("Autonomie", "min", 0),
    "v_endurance_ms": ("Vitesse d'endurance", "m/s", 1),
    "vmax_ms": ("Vitesse maximale", "m/s", 1),
    "vstall_ms": ("Vitesse de décrochage", "m/s", 1),
    "CLmax_wing": ("CLmax de l'aile (estimé)", "", 2),
    "static_margin_pct": ("Marge statique", "% CMA", 1),
    "x_cg_frac_root": ("Position du CG / corde d'emplanture", "", 2),
    "battery_x_opt_m": ("Position batterie optimale", "m", 3),
}


# --------------------------------------------------------------------------- #
# Configuration & inventaire massique
# --------------------------------------------------------------------------- #
def import_job_config_bytes(raw_bytes: bytes, filename: str = "project.json") -> JobConfig:
    """Import a UTF-8 project through the shared JSON/YAML ingestion pipeline."""
    return JobConfig.from_project_bytes(raw_bytes, filename)


def bounds_table_rows(job: JobConfig) -> list[dict[str, Any]]:
    """Build display rows for the design-variable bounds editor."""
    rows: list[dict[str, Any]] = []
    for v in variables_for(job.param_mode):
        lo, hi, x0, fr = job.bounds_for(v.key)
        rows.append({"Variable": v.label, "Unité": v.unit, "Min": lo, "Départ": x0, "Max": hi, "Figé": fr})
    return rows


def apply_bounds_rows(job: JobConfig, rows: list[dict[str, Any]]) -> list[str]:
    """Validate and apply edited variable-bounds rows to job."""
    return update_bounds_from_rows(job, rows)


def apply_mass_inventory_rows(job: JobConfig, rows: list[dict[str, Any]]) -> str | None:
    """Validate and apply edited component-inventory rows; return error message or None."""
    try:
        job.mass_breakdown.update_from_rows(rows)
        job.mission.fixed_mass_kg = job.mass_breakdown.fixed_mass_kg()
    except (KeyError, TypeError, ValueError) as exc:
        return str(exc)
    return None


def load_hardware_config_file(job: JobConfig, path: Path) -> None:
    """Load a legacy or versioned hardware inventory."""
    import_hardware_config_bytes(job, path.read_bytes(), path.name)


def import_hardware_config_bytes(
    job: JobConfig,
    raw_bytes: bytes,
    source_name: str = DEFAULT_HARDWARE_CONFIG_NAME,
) -> None:
    """Apply a validated inventory from a JSON or YAML datasheet."""
    from .io.datasheet_importer import import_datasheet

    filename = source_name if Path(source_name).suffix else DEFAULT_HARDWARE_CONFIG_NAME
    spec = import_datasheet(raw_bytes, filename)
    if spec.draft or spec.project is None or spec.kind not in {"aircraft", "hardware"}:
        raise ValueError("Le fichier ne contient pas d’inventaire applicable.")
    job.apply_hardware_dict(spec.project, source_path=source_name)


def export_hardware_config_json(job: JobConfig) -> str:
    """Serialize job's hardware inventory and battery bay to formatted JSON."""
    return json.dumps(
        job.mass_breakdown.to_hardware_dict(cg_tolerance_mac=job.constraints.cg_tolerance_mac),
        indent=2,
        ensure_ascii=False,
    )


def save_hardware_config_file(job: JobConfig, path: Path) -> None:
    """Validate and save job's hardware inventory and battery bay to a JSON file."""
    job.mass_breakdown.validate()
    job.mass_breakdown.to_hardware_json(path, cg_tolerance_mac=job.constraints.cg_tolerance_mac)


def ensure_battery_bay(job: JobConfig) -> BatteryBay:
    """Return the configured BatteryBay or initialize a default physical bay."""
    if job.mass_breakdown.battery_bay is None:
        bat = job.mass_breakdown.battery
        job.mass_breakdown.battery_bay = BatteryBay(
            x_min_m=max(0.0, float(bat.x_min_m) - 0.5 * float(bat.dim_x_m)),
            x_max_m=float(bat.x_max_m) + 0.5 * float(bat.dim_x_m),
            width_m=max(0.06, float(bat.dim_y_m) + 0.01),
            height_m=max(0.035, float(bat.dim_z_m) + 0.005),
        )
    return job.mass_breakdown.battery_bay


def validate_battery_envelope(job: JobConfig) -> str | None:
    """Validate battery dimensions, travel bounds, and battery bay fit."""
    try:
        job.mass_breakdown.validate()
    except ValueError as exc:
        return str(exc)
    return None


# --------------------------------------------------------------------------- #
# Évaluation du design de départ & gestion des runs
# --------------------------------------------------------------------------- #
def evaluate_start_design(job: JobConfig) -> dict[str, Any]:
    """Evaluate the starting design vector and attach violated constraint names."""
    x_start = job.start()
    result = evaluate_design(x_start, job)
    result["violated_constraints"] = violated_constraints(result["g"]) if result.get("valid") else []
    return result


def evaluate_design_with_polar(
    job: JobConfig,
    x: np.ndarray | Sequence[float] | None = None,
    *,
    alphas_deg: Sequence[float] | None = None,
    alpha_ref_deg: float | None = None,
) -> dict[str, Any]:
    """Evaluate flight metrics via VLM and compute angle-of-attack polar + panel loading."""
    x_vec = np.asarray(x if x is not None else job.start(), dtype=float)
    result = evaluate_design(x_vec, job)
    result["violated_constraints"] = violated_constraints(result["g"]) if result.get("valid") else []
    cl_raw = result.get("CL_cruise")
    cl_cruise = float(cl_raw) if cl_raw is not None and np.isfinite(float(cl_raw)) else None
    try:
        polar_data = compute_vlm_polar(
            x_vec,
            job,
            alphas_deg=alphas_deg,
            alpha_ref_deg=alpha_ref_deg,
            cl_cruise=cl_cruise,
        )
        result["polar"] = polar_data
        result["flight_point"] = polar_data.get("flight_point", {})
        result["spanwise"] = polar_data.get("spanwise", {})
        result["vlm_panels"] = polar_data.get("vlm_panels", {})
        result["polar_error"] = ""
    except (ValueError, RuntimeError, ArithmeticError, OSError, ImportError, np.linalg.LinAlgError) as exc:
        result["polar"] = {}
        result["flight_point"] = {}
        result["spanwise"] = {}
        result["vlm_panels"] = {}
        result["polar_error"] = f"{type(exc).__name__}: {exc}"
    return result


def list_run_dirs(runs_root: Path) -> list[Path]:
    """List optimization-run directories in reverse-creation order."""
    if not runs_root.exists():
        return []
    return sorted(
        [p for p in runs_root.iterdir() if p.is_dir() and (p / "job.json").exists()],
        reverse=True,
    )


def list_completed_runs(runs_root: Path) -> list[Path]:
    """List run directories that have produced an optimization history CSV."""
    return [d for d in list_run_dirs(runs_root) if (d / "history.csv").exists()]


def read_progress(run_dir: Path) -> dict[str, Any] | None:
    """Read a run's progress JSON if it exists and is valid."""
    f = run_dir / "progress.json"
    try:
        return json.loads(f.read_text(encoding="utf-8")) if f.exists() else None
    except (json.JSONDecodeError, OSError):
        return None


def read_history_csv(
    path: Path | str,
    *,
    usecols: Sequence[str] | Callable[[str], bool] | None = None,
) -> pd.DataFrame:
    """Read an optimization history CSV safely without mmap or mixed-type warnings."""
    csv_path = Path(path)
    for attempt in range(40):
        try:
            raw = csv_path.read_bytes()
        except PermissionError:
            if attempt == 39:
                raise
            time.sleep(0.005)
        else:
            return pd.read_csv(
                io.BytesIO(raw),
                usecols=usecols,
                low_memory=False,
                memory_map=False,
            )
    raise RuntimeError(f"Impossible de lire {csv_path}")


def read_run_log_tail(run_dir: Path, max_chars: int = 1500) -> str:
    """Return the trailing characters of a run's log.txt if present."""
    log = run_dir / "log.txt"
    if not log.exists():
        return ""
    try:
        text = log.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:] if text.strip() else ""


def parse_progress_metrics(progress: dict[str, Any]) -> dict[str, Any]:
    """Compute display-ready progress metrics from raw progress.json content."""
    gen = int(progress.get("gen", 0))
    n_gen = max(1, int(progress.get("n_gen", 1)))
    status = str(progress.get("status", ""))
    detail = status.split(":", 1)[1].strip() if ":" in status else status
    return {
        "gen": gen,
        "n_gen": n_gen,
        "fraction": min(1.0, gen / n_gen),
        "evals": int(progress.get("evals", 0)),
        "n_valid": int(progress.get("n_valid", 0)),
        "n_feasible": int(progress.get("n_feasible", 0)),
        "elapsed_min": float(progress.get("elapsed_s", 0.0)) / 60.0,
        "status": status,
        "detail": detail,
    }


def launch_optimization_run(
    job: JobConfig,
    effort_name: str,
    runs_root: Path,
    project_root: Path,
) -> str:
    """Apply effort preset, persist job.json, and spawn the background optimizer."""
    if effort_name in EFFORT_PRESETS:
        job.apply_effort_preset(effort_name)
    slug = "".join(ch for ch in job.name.lower() if ch.isalnum())[:20] or "projet"
    run_id = f"{time.strftime('%Y%m%d-%H%M%S')}-{slug}"
    run_dir = runs_root / run_id
    run_dir.mkdir(parents=True, exist_ok=True)
    job.to_json(str(run_dir / "job.json"))
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
        PYTHONPATH=str(project_root),
    )
    with open(run_dir / "log.txt", "w", encoding="utf-8") as log_file:
        process = subprocess.Popen(
            [sys.executable, "-m", "droneopt.run", str(run_dir / "job.json"), str(run_dir)],
            cwd=str(project_root),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            start_new_session=True,
        )
    reap_detached(process)
    return run_id


def request_stop_run(run_dir: Path) -> None:
    """Write the STOP sentinel file to gracefully stop an active run."""
    (run_dir / "STOP").write_text("stop", encoding="utf-8")


# --------------------------------------------------------------------------- #
# Analyse des compromis (Pareto, sélection, ré-évaluation)
# --------------------------------------------------------------------------- #
SLIDER_METRICS = (
    "endurance_min",
    "vstall_ms",
    "vmax_ms",
    "mass_kg",
    "span_m",
    "static_margin_pct",
)


def load_run_analysis(run_dir: Path, hist: pd.DataFrame) -> dict[str, Any]:
    """Prepare Pareto front, baseline design, and infeasible diagnostics for a run."""
    rjob = JobConfig.from_json(str(run_dir / "job.json"))
    history_param_mode = infer_param_mode(hist.columns, rjob.param_mode)
    if history_param_mode != rjob.param_mode:
        rjob.param_mode = history_param_mode
    run_var_keys = keys_for(history_param_mode)
    base_row = hist.iloc[0].to_dict() if len(hist) else None
    base_valid = bool(base_row and base_row.get("valid"))
    base_x = (
        np.array([base_row[k] for k in run_var_keys], dtype=float)
        if base_row and all(k in base_row for k in run_var_keys)
        else None
    )

    feasible = hist[hist["feasible"]]
    infeasible_info: dict[str, Any] = {"best_gmax": None, "top_errors": []}
    if feasible.empty:
        if "gmax" in hist and len(hist):
            valid = hist[hist["valid"]]
            if len(valid):
                best_row = valid.sort_values("gmax").iloc[0]
                infeasible_info["best_gmax"] = round(float(best_row["gmax"]), 3)
            errs = hist[~hist["valid"]]["error"].dropna().value_counts().head(3)
            infeasible_info["top_errors"] = [(str(e), int(n)) for e, n in errs.items()]
        return {
            "run_dir": run_dir,
            "job": rjob,
            "hist": hist,
            "run_var_keys": run_var_keys,
            "base_row": base_row,
            "base_valid": base_valid,
            "base_x": base_x,
            "feasible": feasible,
            "front": pd.DataFrame(),
            "infeasible_info": infeasible_info,
            "slider_ranges": [],
        }

    front = pareto_front(hist, rjob.objectives)
    slider_ranges: list[dict[str, Any]] = []
    for key in SLIDER_METRICS:
        lab, unit, _ = METRIC_LABELS.get(key, (key, "", 2))
        lo_all, hi_all = float(front[key].min()), float(front[key].max())
        if hi_all - lo_all < 1e-9:
            continue
        slider_ranges.append(
            {
                "key": key,
                "label": f"{lab} ({unit})" if unit else lab,
                "lo": lo_all,
                "hi": hi_all,
            }
        )

    return {
        "run_dir": run_dir,
        "job": rjob,
        "hist": hist,
        "run_var_keys": run_var_keys,
        "base_row": base_row,
        "base_valid": base_valid,
        "base_x": base_x,
        "feasible": feasible,
        "front": front,
        "infeasible_info": infeasible_info,
        "slider_ranges": slider_ranges,
    }


def _finalize_compromise_payload(
    *,
    analysis: dict[str, Any],
    sel: pd.DataFrame,
    ranked: pd.DataFrame,
    rjob: JobConfig,
) -> dict[str, Any]:
    """Re-evaluate the top-ranked compromise design and format display outputs."""
    objs = rjob.objectives
    run_var_keys: list[str] = analysis["run_var_keys"]
    base_row = analysis["base_row"]
    base_valid: bool = analysis["base_valid"]
    feasible: pd.DataFrame = analysis["feasible"]

    best = ranked.iloc[0].to_dict()
    chosen_x = np.array([best[k] for k in run_var_keys], dtype=float)
    recomputed = evaluate_design(chosen_x, rjob)

    endurance_delta_pct: float | None = None
    if base_valid and base_row and base_row.get("endurance_min"):
        endurance_delta_pct = (float(best["endurance_min"]) / float(base_row["endurance_min"]) - 1.0) * 100.0

    mass_inventory_rows: list[dict[str, Any]] = []
    battery_travel_m: tuple[float, float] | None = None
    if rjob.mass_breakdown.enabled:
        mass_inventory_rows = rjob.mass_breakdown.to_rows(battery_x_override_m=recomputed.get("battery_x_opt_m"))
    if rjob.mass_breakdown.enabled and not rjob.mass_breakdown.uses_detailed_inventory:
        battery_travel_m = rjob.mass_breakdown.battery_travel_bounds_m()
        if rjob.winglets.enabled:
            plan = planform(decode(chosen_x, rjob.param_mode, rjob.mission))
            for comp in rjob.winglets.components(
                float(plan["c"][-1]),
                float(plan["x_le"][-1]),
                float(plan["span"]) / 2.0,
            ):
                mass_inventory_rows.append(
                    {
                        "Composant": comp.name,
                        "Masse (kg)": comp.mass_kg,
                        "X (m)": comp.x_m,
                        "Y (m)": comp.y_m,
                        "Z (m)": comp.z_m,
                    }
                )
        if rjob.fins.enabled:
            plan = planform(decode(chosen_x, rjob.param_mode, rjob.mission))
            for comp in rjob.fins.components(plan, rjob.mission.areal_structural_density):
                mass_inventory_rows.append(
                    {
                        "Composant": comp.name,
                        "Masse (kg)": comp.mass_kg,
                        "X (m)": comp.x_m,
                        "Y (m)": comp.y_m,
                        "Z (m)": comp.z_m,
                    }
                )

    near_bounds = variables_near_bounds(rjob, chosen_x)
    active = active_constraints(recomputed["g"])
    degrades_endurance = bool(
        base_valid and base_row is not None and float(best["endurance_min"]) < float(base_row["endurance_min"])
    )

    axes = [OBJECTIVES[k]["metric"] for k in objs]
    ax_opts = list(METRIC_LABELS)
    feasible_sample = feasible.sample(min(1500, len(feasible)), random_state=0)

    top = ranked.head(5)
    show = (
        ["rang"]
        + [OBJECTIVES[k]["metric"] for k in objs]
        + [
            "mass_kg",
            "span_m",
            "area_m2",
            "aspect_ratio",
        ]
    )
    show = list(dict.fromkeys(show))
    top_df = top[show].rename(columns={k: METRIC_LABELS[k][0] if k in METRIC_LABELS else k for k in show}).round(2)

    return {
        "sel": sel,
        "ranked": ranked,
        "best": best,
        "chosen_x": chosen_x,
        "chosen_state": {
            "best": best,
            "run": analysis["run_dir"].name,
            "x": [float(v) for v in chosen_x],
            "job": rjob.to_dict(),
        },
        "recomputed": recomputed,
        "endurance_delta_pct": endurance_delta_pct,
        "mass_inventory_rows": mass_inventory_rows,
        "battery_travel_m": battery_travel_m,
        "near_bounds": near_bounds,
        "active_constraints": active,
        "degrades_endurance": degrades_endurance,
        "default_axes": {
            "opts": ax_opts,
            "x_idx": ax_opts.index(axes[0]),
            "y_idx": ax_opts.index(axes[1]),
            "c_idx": ax_opts.index(axes[min(2, len(axes) - 1)]),
        },
        "feasible_sample": feasible_sample,
        "top_df": top_df,
    }


def select_compromise(
    analysis: dict[str, Any],
    weights: dict[str, float],
    method: str,
    limits: dict[str, tuple[float, float]],
) -> dict[str, Any] | None:
    """Filter Pareto front, rank designs, recompute VLM/mass balance, and format outputs."""
    front: pd.DataFrame = analysis["front"]
    sel = apply_filters(front, limits)
    if sel.empty:
        return None

    rjob: JobConfig = analysis["job"]
    ranked = rank_designs(sel, rjob.objectives, weights, method)
    return _finalize_compromise_payload(
        analysis=analysis,
        sel=sel,
        ranked=ranked,
        rjob=rjob,
    )


def select_compromise_with_cfd(
    analysis: dict[str, Any],
    cfd_results: Sequence[Any],
    weights: dict[str, float],
    method: str = "tchebycheff",
    limits: dict[str, tuple[float, float]] | None = None,
    criteria: CfdSelectionCriteria | None = None,
) -> dict[str, Any] | None:
    """Filter Pareto front, apply CFD guardrails & delta calibration, and re-rank compromises."""
    front: pd.DataFrame = analysis["front"]
    sel = apply_filters(front, limits or {})
    if sel.empty:
        return None

    rjob: JobConfig = analysis["job"]
    crit = criteria or CfdSelectionCriteria()
    vlm_ranked = rank_designs(sel, rjob.objectives, weights, method)
    recal_df, ranked_cands, cal_stats = recalibrate_pareto_dataframe(
        vlm_ranked,
        cfd_results,
        crit,
        mission=rjob.mission,
    )

    valid_df = recal_df[~recal_df["is_rejected"]].reset_index(drop=True)
    rejected_df = recal_df[recal_df["is_rejected"]].reset_index(drop=True)

    if valid_df.empty:
        hybrid_ranked = rejected_df.assign(
            score=np.inf,
            rang=np.arange(1, len(rejected_df) + 1),
        )
        return {
            "sel": sel,
            "ranked": hybrid_ranked,
            "recalibrated_front": recal_df,
            "ranked_candidates": ranked_cands,
            "calibration_stats": cal_stats,
            "criteria": crit,
            "all_rejected": True,
            "best": None,
            "chosen_x": None,
            "chosen_state": None,
            "recomputed": None,
        }

    valid_ranked = rank_designs(valid_df, rjob.objectives, weights, method)
    if not rejected_df.empty:
        rejected_sorted = rejected_df.assign(
            score=np.inf,
            rang=np.arange(len(valid_ranked) + 1, len(valid_ranked) + len(rejected_df) + 1),
        )
        hybrid_ranked = pd.concat([valid_ranked, rejected_sorted], ignore_index=True)
    else:
        hybrid_ranked = valid_ranked

    payload = _finalize_compromise_payload(
        analysis=analysis,
        sel=sel,
        ranked=hybrid_ranked,
        rjob=rjob,
    )
    payload["recalibrated_front"] = recal_df
    payload["ranked_candidates"] = ranked_cands
    payload["calibration_stats"] = cal_stats
    payload["criteria"] = crit
    payload["all_rejected"] = False
    return payload


# --------------------------------------------------------------------------- #
# Préparation de l'export (JSON, CSV, STL)
# --------------------------------------------------------------------------- #
def prepare_export_bundle(chosen: dict[str, Any], runs_root: Path) -> dict[str, Any]:
    """Generate JSON, CAD section CSV, and STL mesh bytes for the selected design."""
    x = np.array(chosen["x"], dtype=float)
    rjob = JobConfig.from_dict(chosen["job"])
    best = chosen["best"]

    design_json = json.dumps(
        {
            "variables": {k: float(v) for k, v in zip(keys_for(rjob.param_mode), x)},
            "metriques": {
                k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                for k, v in best.items()
                if k in METRIC_LABELS or k in ("static_margin_pct", "x_cg_m", "x_np_m")
            },
            "mission": rjob.mission.__dict__,
            "contraintes": rjob.constraints.__dict__,
        },
        indent=2,
        ensure_ascii=False,
        default=float,
    )
    secs_df = pd.DataFrame(sections_table(x, rjob.mission, rjob.param_mode))
    stl_path = runs_root / chosen["run"] / "aile.stl"
    stl_path.parent.mkdir(parents=True, exist_ok=True)
    active_jet = rjob.jet if rjob.active_propulsion_mode == "jet" else None
    if rjob.fins.enabled or rjob.tail.enabled or (active_jet is not None and active_jet.enabled):
        export_stl(
            x,
            stl_path,
            minimum_TE_thickness=DEFAULT_MIN_TE_THICKNESS,
            mission=rjob.mission,
            param_mode=rjob.param_mode,
            winglets=rjob.winglets,
            fins=rjob.fins,
            tail=rjob.tail,
            jet=active_jet,
            scale=1000.0,
        )
    else:
        write_stl(str(stl_path), wing_triangles(x, rjob.mission, param_mode=rjob.param_mode))
    return {
        "design_json": design_json,
        "sections_df": secs_df,
        "sections_csv": secs_df.to_csv(index=False),
        "stl_bytes": stl_path.read_bytes(),
        "cg_mm": float(best["x_cg_m"]) * 1000.0,
    }


# --------------------------------------------------------------------------- #
# Visionneuse 3D interactive & export STL PyVista
# --------------------------------------------------------------------------- #
def build_viewer_3d_options(
    *,
    wireframe: bool = False,
    show_axes: bool = True,
    show_cg: bool = True,
    show_np: bool = True,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    dihedral_deg: float = 0.0,
    show_cp: bool = False,
    scalar_field: str = "Cp",
    show_streamlines: bool = False,
    show_friction_vectors: bool = False,
    cmap: str = "coolwarm",
    show_grid: bool = True,
) -> Viewer3DOptions:
    """Construct validated 3D viewer rendering options."""
    return Viewer3DOptions(
        wireframe=wireframe,
        show_axes=show_axes,
        show_cg=show_cg,
        show_np=show_np,
        minimum_te_thickness=minimum_te_thickness,
        dihedral_deg=dihedral_deg,
        show_cp=show_cp,
        scalar_field=scalar_field,
        show_streamlines=show_streamlines,
        show_friction_vectors=show_friction_vectors,
        cmap=cmap,
        show_grid=show_grid,
    )


def list_available_cfd_results(
    cases_root: Path,
    sample_vtu_path: Path | None = None,
) -> list[dict[str, Any]]:
    """Discover CFD result files, prioritizing flow.vtu over surface_flow.vtu in each case."""
    entries: list[dict[str, Any]] = []
    if sample_vtu_path is not None and Path(sample_vtu_path).is_file():
        sp = Path(sample_vtu_path)
        entries.append(
            {
                "label": f"Échantillon intégré ({sp.name})",
                "path": sp,
                "kind": "hybrid",
                "case_dir": None,
                "companion_surface_path": None,
                "file_size_bytes": int(sp.stat().st_size),
            }
        )

    for cdir in list_cfd_cases(cases_root):
        picked = select_cfd_result_file(cdir / "results")
        if picked is None:
            continue
        kind_desc = {
            "volume": f"Volumique 3D ({Path(picked['path']).name})",
            "surface": f"Surface ({Path(picked['path']).name})",
            "hybrid": Path(picked["path"]).name,
        }.get(picked["kind"], Path(picked["path"]).name)
        entries.append(
            {
                "label": f"Calcul CFD : {cdir.name} — {kind_desc}",
                "path": Path(picked["path"]),
                "kind": picked["kind"],
                "case_dir": cdir,
                "companion_surface_path": picked.get("companion_surface_path"),
                "file_size_bytes": int(picked["file_size_bytes"]),
            }
        )
    return entries


def open_native_cfd_viewer(
    vtu_source: Path | str,
    *,
    scalar_field: str = "Cp",
    cmap: str = "coolwarm",
    show_streamlines: bool = True,
    show_volume_slice: bool = True,
) -> dict[str, Any]:
    """Launch a detached native PyVista desktop window for responsive 60 FPS CFD exploration."""
    return launch_native_cfd_viewer(
        vtu_source,
        scalar_field=scalar_field,
        cmap=cmap,
        show_streamlines=show_streamlines,
        show_volume_slice=show_volume_slice,
    )


def load_cfd_postprocessing_data(
    vtu_source: Path | str | bytes,
    *,
    job: JobConfig,
    chosen: dict[str, Any] | None = None,
    source: str = "auto",
) -> CFDFieldDataset:
    """Ingest a VTK/VTU path or uploaded file bytes into a normalized CFDFieldDataset."""
    if chosen is not None and source in {"auto", "chosen"}:
        x = np.array(chosen["x"], dtype=float)
        rjob = JobConfig.from_dict(chosen["job"])
        x_cg = float(chosen.get("best", {}).get("x_cg_m", float("nan")))
    else:
        x = job.start()
        rjob = job
        x_cg = float("nan")

    pf = planform(decode(x, rjob.param_mode, rjob.mission))
    if not np.isfinite(x_cg):
        x_cg = 0.30 * float(pf.c[0])

    if isinstance(vtu_source, (bytes, bytearray)):
        with tempfile.TemporaryDirectory() as tmpdir:
            tmp_path = Path(tmpdir) / "uploaded_cfd.vtu"
            tmp_path.write_bytes(bytes(vtu_source))
            return ingest_cfd_vtk(
                tmp_path,
                s_ref_m2=float(pf.S),
                c_ref_m=float(pf.mac),
                x_cg_m=x_cg,
            )

    return ingest_cfd_vtk(
        vtu_source,
        s_ref_m2=float(pf.S),
        c_ref_m=float(pf.mac),
        x_cg_m=x_cg,
    )


def build_vlm_vs_cfd_comparison(
    job: JobConfig,
    chosen: dict[str, Any] | None = None,
    *,
    cfd_metrics: Mapping[str, Any],
    source: str = "auto",
) -> dict[str, Any]:
    """Compute VLM aerodynamic coefficients at the CFD operating point and build a comparison table."""
    import aerosandbox as asb

    if chosen is not None and source in {"auto", "chosen"}:
        x = np.array(chosen["x"], dtype=float)
        rjob = JobConfig.from_dict(chosen["job"])
        best = chosen.get("best") or {}
        x_cg = float(best.get("x_cg_m", float("nan")))
    else:
        x = job.start()
        rjob = job
        x_cg = float("nan")

    wing_design = decode(x, rjob.param_mode, rjob.mission)
    pf = planform(wing_design)
    if not np.isfinite(x_cg):
        x_cg = float(cfd_metrics.get("x_cg_m", 0.30 * float(pf.c[0])))

    alpha_deg = float(cfd_metrics.get("alpha_deg", 3.0))
    v_inf_ms = float(cfd_metrics.get("v_inf_ms", rjob.mission.v_cruise))
    altitude_m = float(cfd_metrics.get("altitude_m", rjob.mission.altitude_m))

    active_jet = rjob.jet if rjob.active_propulsion_mode == "jet" else None
    airplane = build_airplane_3d(
        wing_design,
        mission=rjob.mission,
        winglets=rjob.winglets,
        fins=rjob.fins,
        tail=rjob.tail,
        jet=active_jet,
    )
    airplane.xyz_ref = [x_cg, 0.0, 0.0]

    op = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=altitude_m),
        velocity=v_inf_ms,
        alpha=alpha_deg,
        beta=float(cfd_metrics.get("beta_deg", 0.0)),
    )
    vlm_res = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=rjob.resolution.spanwise,
        chordwise_resolution=rjob.resolution.chordwise,
    ).run()
    vlm_cl = float(np.asarray(vlm_res["CL"]).reshape(-1)[0])
    vlm_cdi = float(np.asarray(vlm_res.get("CD", vlm_res.get("CDi", 0.0))).reshape(-1)[0])
    vlm_cd0 = float(
        profile_cd0(
            pf,
            rjob.mission,
            v_inf_ms,
            fins=rjob.fins,
            tail=rjob.tail,
            jet=active_jet,
        )[0]
    )
    vlm_cd = vlm_cd0 + vlm_cdi
    vlm_cm = float(np.asarray(vlm_res["Cm"]).reshape(-1)[0])
    vlm_finesse = float(vlm_cl / vlm_cd) if vlm_cd > 1e-9 else 0.0

    cfd_cl = float(cfd_metrics.get("CL", float("nan")))
    cfd_cd = float(cfd_metrics.get("CD", float("nan")))
    cfd_cm = float(cfd_metrics.get("Cm", float("nan")))
    cfd_finesse = float(
        cfd_metrics.get(
            "finesse",
            cfd_cl / cfd_cd if (np.isfinite(cfd_cl) and np.isfinite(cfd_cd) and cfd_cd > 1e-9) else float("nan"),
        )
    )

    def _row(label: str, vlm_val: float, cfd_val: float, digits: int) -> dict[str, Any]:
        diff_abs = cfd_val - vlm_val if (np.isfinite(vlm_val) and np.isfinite(cfd_val)) else float("nan")
        diff_pct = (
            (diff_abs / abs(vlm_val)) * 100.0 if (np.isfinite(diff_abs) and abs(vlm_val) > 1e-6) else float("nan")
        )
        return {
            "Grandeur": label,
            "VLM": round(vlm_val, digits) if np.isfinite(vlm_val) else None,
            "CFD (RANS)": round(cfd_val, digits) if np.isfinite(cfd_val) else None,
            "Écart absolu": round(diff_abs, digits) if np.isfinite(diff_abs) else None,
            "Écart relatif (%)": round(diff_pct, 1) if np.isfinite(diff_pct) else None,
        }

    comparison_df = pd.DataFrame(
        [
            _row("Portance (CL)", vlm_cl, cfd_cl, 4),
            _row("Traînée (CD)", vlm_cd, cfd_cd, 5),
            _row("Finesse (L/D)", vlm_finesse, cfd_finesse, 2),
            _row("Moment de tangage (Cm)", vlm_cm, cfd_cm, 4),
        ]
    )
    return {
        "comparison_df": comparison_df,
        "vlm_metrics": {
            "CL": vlm_cl,
            "CD": vlm_cd,
            "CD0": vlm_cd0,
            "CDi": vlm_cdi,
            "Cm": vlm_cm,
            "finesse": vlm_finesse,
            "alpha_deg": alpha_deg,
            "v_inf_ms": v_inf_ms,
        },
        "cfd_metrics": {
            "CL": cfd_cl,
            "CD": cfd_cd,
            "Cm": cfd_cm,
            "finesse": cfd_finesse,
            "alpha_deg": alpha_deg,
            "v_inf_ms": v_inf_ms,
        },
    }


def prepare_3d_viewer_context(
    job: JobConfig,
    chosen: dict[str, Any] | None = None,
    start_eval: dict[str, Any] | None = None,
    *,
    source: str = "auto",
    options: Viewer3DOptions | None = None,
    vtu_source: Path | str | bytes | None = None,
    include_cfd_comparison: bool = False,
) -> dict[str, Any]:
    """Build the 3D PyVista scene, mesh quality report, CFD overlays, comparison table, and STL bytes."""
    if source not in {"auto", "chosen", "start"}:
        raise ValueError(f"Source de géométrie 3D invalide : {source!r}.")

    opts = options or Viewer3DOptions()
    has_chosen = chosen is not None

    if chosen is not None and source in {"auto", "chosen"}:
        x = np.array(chosen["x"], dtype=float)
        rjob = JobConfig.from_dict(chosen["job"])
        best = chosen.get("best") or {}
        x_cg_m = float(best.get("x_cg_m", float("nan")))
        x_np_m = float(best.get("x_np_m", float("nan")))
        markers_source = "vlm" if (np.isfinite(x_cg_m) and np.isfinite(x_np_m)) else "estimate"
        source_used = "chosen"
        design_label = f"Design retenu ({chosen.get('run', rjob.name)})"
        file_name = "aile_retenue.stl"
    else:
        x = job.start()
        rjob = job
        source_used = "start"
        design_label = f"Design de départ ({rjob.name})"
        file_name = "aile_depart.stl"
        if (
            start_eval
            and start_eval.get("valid")
            and np.isfinite(start_eval.get("x_cg_m", float("nan")))
            and np.isfinite(start_eval.get("x_np_m", float("nan")))
        ):
            x_cg_m = float(start_eval["x_cg_m"])
            x_np_m = float(start_eval["x_np_m"])
            markers_source = "vlm"
        else:
            x_cg_m = float("nan")
            x_np_m = float("nan")
            markers_source = "estimate"

    pf = planform(decode(x, rjob.param_mode, rjob.mission))
    if markers_source == "estimate" or not (np.isfinite(x_cg_m) and np.isfinite(x_np_m)):
        x_np_m = float(pf.x_mac_le + 0.25 * pf.mac)
        x_cg_m = float(x_np_m - rjob.constraints.sm_min * pf.mac)
        markers_source = "estimate"

    static_margin_est_pct = float((x_np_m - x_cg_m) / pf.mac * 100.0)
    active_jet = rjob.jet if rjob.active_propulsion_mode == "jet" else None
    mesh = build_wing_mesh(
        x,
        mission=rjob.mission,
        param_mode=rjob.param_mode,
        winglets=rjob.winglets,
        fins=rjob.fins,
        tail=rjob.tail,
        jet=active_jet,
        dihedral_deg=opts.dihedral_deg,
        minimum_airfoil_TE_thickness=opts.minimum_te_thickness,
    )
    mesh_report = validate_mesh(mesh)
    cg_xyz = (x_cg_m, 0.0, 0.0)
    np_xyz = (x_np_m, 0.0, 0.0)

    cfd_data: CFDFieldDataset | None = None
    needs_cfd = opts.show_cp or opts.show_streamlines or opts.show_friction_vectors or include_cfd_comparison
    if needs_cfd and vtu_source is not None:
        vtu_exists = isinstance(vtu_source, (bytes, bytearray)) or Path(vtu_source).exists()
        if vtu_exists:
            cfd_data = load_cfd_postprocessing_data(
                vtu_source,
                job=rjob,
                chosen=chosen,
                source=source_used,
            )

    comparison: dict[str, Any] | None = None
    if include_cfd_comparison and cfd_data is not None:
        comparison = build_vlm_vs_cfd_comparison(
            rjob,
            chosen if source_used == "chosen" else None,
            cfd_metrics=cfd_data.global_metrics,
            source=source_used,
        )

    plotter = build_3d_plotter(
        mesh,
        options=opts,
        cg_xyz=cg_xyz,
        np_xyz=np_xyz,
        cfd_data=cfd_data,
    )
    stl_bytes = export_stl_bytes(mesh, minimum_TE_thickness=opts.minimum_te_thickness)

    active_cells = (
        cfd_data.volume_n_cells
        if (cfd_data is not None and cfd_data.volume_n_cells > 0)
        else (cfd_data.surface_n_cells if cfd_data is not None else int(mesh_report["n_cells"]))
    )
    render_strategy = recommend_render_strategy(active_cells, threshold=DEFAULT_WEB_MAX_CELLS)
    cfd_source_info = (
        {
            "source_path": cfd_data.source_path,
            "source_kind": cfd_data.source_kind,
            "volume_n_cells": cfd_data.volume_n_cells,
            "surface_n_cells": cfd_data.surface_n_cells,
            "available_scalars": list(cfd_data.available_scalars),
        }
        if cfd_data is not None
        else None
    )

    winglet_diagnostic: dict[str, Any] | None = None
    if rjob.winglets.enabled:
        tip_chord_m = float(pf.c[-1])
        winglet_diagnostic = {
            "tip_chord_m": tip_chord_m,
            "winglet_root_chord_m": tip_chord_m,
            "winglet_tip_chord_m": tip_chord_m * float(rjob.winglets.taper_ratio),
            "cant_angle_deg": float(rjob.winglets.cant_angle_deg),
            "toe_in_deg": float(rjob.winglets.toe_in_deg),
            "height_m": float(rjob.winglets.height_m),
            "n_connected_components": int(mesh_report["n_connected_components"]),
        }

    return {
        "plotter": plotter,
        "stl_bytes": stl_bytes,
        "file_name": file_name,
        "mesh_report": mesh_report,
        "render_strategy": render_strategy,
        "cfd_source_info": cfd_source_info,
        "winglet_diagnostic": winglet_diagnostic,
        "design_label": design_label,
        "source_used": source_used,
        "has_chosen": has_chosen,
        "cg_xyz": cg_xyz,
        "np_xyz": np_xyz,
        "x_cg_m": x_cg_m,
        "x_np_m": x_np_m,
        "static_margin_est_pct": static_margin_est_pct,
        "markers_source": markers_source,
        "cfd_data": cfd_data,
        "cfd_metrics": comparison["cfd_metrics"] if comparison else None,
        "vlm_metrics": comparison["vlm_metrics"] if comparison else None,
        "comparison_df": comparison["comparison_df"] if comparison else pd.DataFrame(),
    }


# --------------------------------------------------------------------------- #
# Soufflerie numérique asynchrone (CFD RANS k-omega SST)
# --------------------------------------------------------------------------- #
def detect_available_cfd_solvers() -> dict[str, Any]:
    """Return local availability of SU2_CFD, simpleFoam, Docker/WSL2, and meshing tools."""
    return detect_cfd_solvers().to_dict()


def get_runtime_environment_summary() -> dict[str, Any]:
    """Return multi-OS CFD solver availability, PyVista GPU/headless backend, and CPU core budget."""
    total_cores = os.cpu_count() or 1
    return {
        "solvers": detect_cfd_solvers().to_dict(),
        "render_backend": select_render_backend(force_off_screen=True).to_dict(),
        "recommended_cfd_cores": allocate_cfd_cpu_cores(0, cpu_count=total_cores),
        "total_cpu_cores": int(total_cores),
    }


def launch_cfd_simulation(
    job: JobConfig,
    chosen: dict[str, Any] | None,
    *,
    cases_root: Path,
    design_id: str,
    v_inf_ms: float | None = None,
    alpha_deg: float = 3.0,
    beta_deg: float = 0.0,
    max_iterations: int = 400,
    preferred_solver: SolverMode = "auto",
    n_procs: int = 0,
    fallback_step_delay_s: float = 0.01,
) -> dict[str, Any]:
    """Launch an asynchronous CFD case for the chosen or starting wing design."""
    if chosen is not None:
        x = np.array(chosen["x"], dtype=float)
        rjob = JobConfig.from_dict(chosen["job"])
        x_cg = chosen.get("best", {}).get("x_cg_m")
    else:
        x = job.start()
        rjob = job
        x_cg = None

    speed = float(v_inf_ms) if v_inf_ms is not None else float(rjob.mission.v_cruise)
    cfg = CFDConfig(
        design_id=design_id,
        v_inf_ms=speed,
        alpha_deg=float(alpha_deg),
        beta_deg=float(beta_deg),
        altitude_m=float(rjob.mission.altitude_m),
        max_iterations=int(max_iterations),
        preferred_solver=preferred_solver,
        n_procs=int(n_procs),
    )
    return launch_cfd_case(
        x,
        cfg,
        cases_root=cases_root,
        mission=rjob.mission,
        param_mode=rjob.param_mode,
        winglets=rjob.winglets,
        fins=rjob.fins,
        tail=rjob.tail,
        propeller=rjob.propeller,
        jet=rjob.jet,
        propulsion=rjob.propulsion,
        x_cg_m=float(x_cg) if x_cg is not None and np.isfinite(x_cg) else None,
        fallback_step_delay_s=fallback_step_delay_s,
    )


def get_cfd_simulation_status(case_dir: Path) -> dict[str, Any]:
    """Return status metrics and trailing solver.log lines for a CFD case."""
    status = read_cfd_status(case_dir)
    status["log_tail"] = read_solver_log_tail(case_dir)
    return status


def stop_cfd_simulation(case_dir: Path) -> None:
    """Request clean termination of an active CFD simulation."""
    stop_cfd_case(case_dir)


def get_cfd_simulation_results(case_dir: Path) -> dict[str, Any] | None:
    """Load summary, convergence, and polar data for a completed CFD case."""
    return load_cfd_results(case_dir)


def list_cfd_case_dirs(cases_root: Path) -> list[Path]:
    """List prepared CFD case directories under cases_root."""
    return list_cfd_cases(cases_root)


def build_cfd_batch_candidates(
    candidates_source: pd.DataFrame | Sequence[Any],
    job: JobConfig,
    *,
    top_n: int = 3,
) -> list[CandidateResult]:
    """Convert ranked Pareto rows or mappings into typed CandidateResult objects for CFD batching."""
    if int(top_n) < 1:
        raise ValueError(f"top_n doit être >= 1 (reçu {top_n!r}).")

    var_keys = keys_for(job.param_mode)
    if isinstance(candidates_source, pd.DataFrame):
        raw_items: list[Any] = candidates_source.head(int(top_n)).to_dict(orient="records")
    else:
        raw_items = list(candidates_source)[: int(top_n)]

    candidates: list[CandidateResult] = []
    for idx, item in enumerate(raw_items):
        if isinstance(item, CandidateResult):
            candidates.append(item)
            continue
        if isinstance(item, Mapping):
            design_id = str(item.get("id") or item.get("design_id") or f"pareto_{idx + 1:02d}")
            design_obj = item.get("design")
            if design_obj is None and all(k in item for k in var_keys):
                design_obj = decode([float(item[k]) for k in var_keys], job.param_mode, job.mission)
            elif design_obj is None:
                design_obj = dict(item)

            cl_val = float(item.get("cl", item.get("CL_cruise", 0.0)) or 0.0)
            cd_val = float(item.get("cd", item.get("CD", 0.0)) or 0.0)
            eff_raw = item.get("efficiency", item.get("finesse"))
            eff_val = (
                float(eff_raw)
                if eff_raw is not None and np.isfinite(float(eff_raw))
                else (float(cl_val / cd_val) if abs(cd_val) > 1e-12 else 0.0)
            )
            alpha_val = float(item.get("alpha_deg", item.get("alpha_trim_deg", 3.0)) or 3.0)
            beta_val = float(item.get("beta_deg", 0.0) or 0.0)
            raw_cg = item.get("x_cg_m")
            cg_val = float(raw_cg) if raw_cg is not None and np.isfinite(float(raw_cg)) else None
            cmy_val = float(item.get("cmy_vlm", item.get("cm_trim", 0.0)) or 0.0)
            candidates.append(
                CandidateResult(
                    id=design_id,
                    design=design_obj,
                    cl=cl_val,
                    cd=cd_val,
                    efficiency=eff_val,
                    alpha_deg=alpha_val,
                    beta_deg=beta_val,
                    x_cg_m=cg_val,
                    cmy_vlm=cmy_val,
                    param_mode=str(item.get("param_mode", job.param_mode)),
                    winglets=item.get("winglets", job.winglets),
                    fins=item.get("fins", job.fins),
                    tail=item.get("tail", job.tail),
                    propeller=item.get("propeller", job.propeller),
                    jet=item.get("jet", job.jet),
                    propulsion=item.get("propulsion", job.propulsion),
                    metrics=dict(item),
                )
            )
        else:
            raise TypeError(f"Type de candidat non pris en charge pour le batch CFD : {type(item).__name__}.")
    return candidates


def default_batch_cfd_options(job: JobConfig | None = None) -> CfdOptions:
    """Build CfdOptions configured with the best locally available solver for Top-N audit."""

    solvers = detect_cfd_solvers()
    preferred: SolverMode = "su2" if solvers.su2_cfd else "fallback"
    return CfdOptions(
        max_iterations=800,
        cauchy_elems=100,
        cauchy_eps=1e-4,
        cauchy_field="DRAG",
        preferred_solver=preferred,
        output_paraview=False,
    )


def build_cfd_comparison_table(
    vlm_ranked: pd.DataFrame,
    cfd_results: Sequence[Any],
    criteria: CfdSelectionCriteria | None = None,
    *,
    cfd_compromise: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Format a side-by-side VLM vs CFD comparison table with fidelity and guardrail decisions."""
    columns = [
        "ID Design",
        "CL (VLM)",
        "CL (CFD)",
        "Δ CL (%)",
        "CD (VLM)",
        "CD (CFD)",
        "Δ CD (%)",
        "L/D (CFD)",
        "Fidélité",
        "Statut Cauchy",
        "Décision",
    ]
    if not cfd_results:
        return pd.DataFrame(columns=columns)

    records: list[dict[str, Any]] = []
    if vlm_ranked is not None and not vlm_ranked.empty:
        for idx, row in enumerate(vlm_ranked.to_dict(orient="records")):
            rec = dict(row)
            rec["id"] = str(rec.get("design_id") or rec.get("id") or f"pareto_{idx + 1:02d}")
            records.append(rec)

    ranked_candidates, _ = rank_pareto_with_cfd(records, cfd_results, criteria)
    rc_by_id = {rc.candidate_id: rc for rc in ranked_candidates}

    top1_id = ""
    if (
        cfd_compromise is not None
        and not cfd_compromise.get("all_rejected", False)
        and isinstance(cfd_compromise.get("best"), Mapping)
    ):
        top1_id = str(cfd_compromise["best"].get("design_id") or "")
    if not top1_id:
        for cand_ranked in ranked_candidates:
            if not cand_ranked.is_rejected and cand_ranked.final_rank == 1:
                top1_id = cand_ranked.candidate_id
                break

    def _opt_float(obj: Any, *keys: str) -> float | None:
        for k in keys:
            raw = obj.get(k) if isinstance(obj, Mapping) else getattr(obj, k, None)
            if raw is None:
                continue
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                return val
        return None

    rows: list[dict[str, Any]] = []
    for res in cfd_results:
        design_id = str(
            (res.get("design_id") or res.get("id"))
            if isinstance(res, Mapping)
            else (getattr(res, "design_id", None) or "")
        )
        status = str(res.get("status", "") if isinstance(res, Mapping) else getattr(res, "status", ""))
        cauchy_ok = bool(
            res.get("cauchy_converged", False) if isinstance(res, Mapping) else getattr(res, "cauchy_converged", False)
        )
        cl_vlm = _opt_float(res, "cl_vlm", "CL_cruise")
        cd_vlm = _opt_float(res, "cd_vlm", "CD")
        cl_cfd = _opt_float(res, "cl_cfd", "cl", "CL")
        cd_cfd = _opt_float(res, "cd_cfd", "cd", "CD")
        ld_cfd = _opt_float(res, "ld_cfd", "ld", "finesse")
        if ld_cfd is None and cl_cfd is not None and cd_cfd is not None and abs(cd_cfd) > 1e-12:
            ld_cfd = float(cl_cfd / cd_cfd)

        d_cl = _opt_float(res, "delta_cl_pct")
        if d_cl is None and cl_cfd is not None and cl_vlm is not None and abs(cl_vlm) > 1e-12:
            d_cl = float(((cl_cfd - cl_vlm) / cl_vlm) * 100.0)
        d_cd = _opt_float(res, "delta_cd_pct")
        if d_cd is None and cd_cfd is not None and cd_vlm is not None and abs(cd_vlm) > 1e-12:
            d_cd = float(((cd_cfd - cd_vlm) / cd_vlm) * 100.0)

        rc: RankedCandidate | None = rc_by_id.get(design_id)
        fidelity = rc.fidelity_score if rc is not None else aero_fidelity_score(d_cl, d_cd)
        is_rejected = rc.is_rejected if rc is not None else (status == "FAILED")
        rej_reason = rc.rejection_reason if rc is not None else None

        if status == "FAILED":
            cauchy_label = "Échec"
        elif cauchy_ok and status in {"SUCCESS", "SKIPPED"}:
            cauchy_label = "OK"
        else:
            cauchy_label = "Non conv."

        if is_rejected:
            decision = f"REJET ({rej_reason})" if rej_reason else "REJET"
        elif design_id and design_id == top1_id:
            decision = "TOP 1"
        else:
            decision = "Gardé"

        rows.append(
            {
                "ID Design": design_id,
                "CL (VLM)": round(cl_vlm, 3) if cl_vlm is not None else None,
                "CL (CFD)": round(cl_cfd, 3) if cl_cfd is not None else None,
                "Δ CL (%)": round(d_cl, 1) if d_cl is not None else None,
                "CD (VLM)": round(cd_vlm, 4) if cd_vlm is not None else None,
                "CD (CFD)": round(cd_cfd, 4) if cd_cfd is not None else None,
                "Δ CD (%)": round(d_cd, 1) if d_cd is not None else None,
                "L/D (CFD)": round(ld_cfd, 2) if ld_cfd is not None else None,
                "Fidélité": f"{fidelity * 100.0:.1f} %",
                "Statut Cauchy": cauchy_label,
                "Décision": decision,
            }
        )
    return pd.DataFrame(rows, columns=columns)


def resolve_compromise_selection(
    analysis: dict[str, Any],
    weights: dict[str, float],
    method: str,
    limits: dict[str, tuple[float, float]],
    *,
    ranking_mode: str = "vlm",
    cfd_results: Sequence[Any] | None = None,
    criteria: CfdSelectionCriteria | None = None,
) -> dict[str, Any] | None:
    """Resolve the active compromise payload using VLM or hybrid CFD high-fidelity re-ranking."""
    vlm_comp = select_compromise(analysis, weights, method, limits)
    if vlm_comp is None:
        return None

    cfd_list = list(cfd_results or [])
    if not cfd_list:
        vlm_comp["vlm_ranked"] = vlm_comp["ranked"]
        vlm_comp["cfd_comparison_df"] = build_cfd_comparison_table(vlm_comp["ranked"], [])
        vlm_comp["ranking_mode_active"] = "vlm"
        vlm_comp["all_cfd_rejected"] = False
        vlm_comp["calibration_stats"] = None
        return vlm_comp

    crit = criteria or analysis["job"].cfd_criteria
    cfd_comp = select_compromise_with_cfd(
        analysis,
        cfd_list,
        weights,
        method=method,
        limits=limits,
        criteria=crit,
    )
    comp_df = build_cfd_comparison_table(
        vlm_comp["ranked"],
        cfd_list,
        crit,
        cfd_compromise=cfd_comp,
    )
    all_rejected = bool(cfd_comp is not None and cfd_comp.get("all_rejected", False))
    cal_stats = cfd_comp.get("calibration_stats") if cfd_comp is not None else None

    if ranking_mode == "cfd" and cfd_comp is not None and not all_rejected:
        cfd_comp["vlm_ranked"] = vlm_comp["ranked"]
        cfd_comp["cfd_comparison_df"] = comp_df
        cfd_comp["ranking_mode_active"] = "cfd"
        cfd_comp["all_cfd_rejected"] = False
        cfd_comp["calibration_stats"] = cal_stats
        return cfd_comp

    vlm_comp["vlm_ranked"] = vlm_comp["ranked"]
    vlm_comp["cfd_comparison_df"] = comp_df
    vlm_comp["ranking_mode_active"] = "vlm_fallback" if (ranking_mode == "cfd" and all_rejected) else "vlm"
    vlm_comp["all_cfd_rejected"] = all_rejected
    vlm_comp["calibration_stats"] = cal_stats
    return vlm_comp


def run_pareto_cfd_batch(
    job: JobConfig,
    candidates_source: pd.DataFrame | Sequence[Any],
    *,
    output_dir: Path | str,
    top_n: int = 3,
    cfd_options: CfdOptions | None = None,
    progress_callback: Callable[[float, str], None] | None = None,
    status_callback: Any | None = None,
    log_callback: Any | None = None,
) -> dict[str, Any]:
    """Run sequential RANS CFD validation for the top-N selected Pareto candidates."""
    out_path = Path(output_dir)
    candidates = build_cfd_batch_candidates(candidates_source, job, top_n=top_n)
    batch_kw: dict[str, Any] = {
        "candidates": candidates,
        "mission_config": job,
        "cfd_options": cfd_options or CfdOptions(),
        "output_dir": out_path,
        "top_n": top_n,
        "progress_callback": progress_callback,
    }
    batch_params = inspect.signature(run_cfd_batch).parameters
    if status_callback is not None and "status_callback" in batch_params:
        batch_kw["status_callback"] = status_callback
    if log_callback is not None and "log_callback" in batch_params:
        batch_kw["log_callback"] = log_callback
    results = run_cfd_batch(**batch_kw)
    results_df = pd.DataFrame([r.to_dict() for r in results])
    return {
        "output_dir": out_path,
        "summary_path": out_path / "cfd_batch_summary.json",
        "results": results,
        "results_df": results_df,
        "n_success": sum(1 for r in results if r.status == "SUCCESS"),
        "n_skipped": sum(1 for r in results if r.status == "SKIPPED"),
        "n_failed": sum(1 for r in results if r.status == "FAILED"),
    }


def run_single_design_cfd(
    job: JobConfig,
    x: np.ndarray | Sequence[float] | None = None,
    *,
    design_id: str = "design_actuel",
    metrics: Mapping[str, Any] | None = None,
    output_dir: Path | str,
    cfd_options: CfdOptions | None = None,
    status_callback: Any | None = None,
    log_callback: Any | None = None,
) -> dict[str, Any]:
    """Execute Gmsh meshing and CFD validation on the active viewport geometry."""
    out_path = Path(output_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    x_vec = np.asarray(x if x is not None else job.start(), dtype=float)
    eval_metrics = dict(metrics) if metrics is not None else evaluate_design(x_vec, job)
    opts = cfd_options or CfdOptions()

    cl_val = float(eval_metrics.get("CL_cruise", 0.25) or 0.25)
    cd_val = float(eval_metrics.get("CD_cruise") or eval_metrics.get("CD") or 0.015)
    eff_val = float(eval_metrics.get("finesse", cl_val / cd_val if abs(cd_val) > 1e-12 else 0.0) or 0.0)
    raw_alpha = (
        opts.alpha_deg
        if opts.alpha_deg is not None
        else getattr(job.mission, "alpha_deg", eval_metrics.get("alpha_trim_deg", 3.0))
    )
    alpha_val = float(raw_alpha if raw_alpha is not None else 3.0)
    raw_cg = eval_metrics.get("x_cg_m")
    cg_val = float(raw_cg) if raw_cg is not None and np.isfinite(float(raw_cg)) else None
    cmy_val = float(eval_metrics.get("cm_trim", 0.0) or 0.0)

    cand = CandidateResult(
        id=design_id,
        design=decode(x_vec, job.param_mode, job.mission),
        cl=cl_val if np.isfinite(cl_val) else 0.25,
        cd=cd_val if np.isfinite(cd_val) else 0.015,
        efficiency=eff_val if np.isfinite(eff_val) else 0.0,
        alpha_deg=alpha_val,
        beta_deg=float(opts.beta_deg or 0.0),
        x_cg_m=cg_val,
        cmy_vlm=cmy_val if np.isfinite(cmy_val) else 0.0,
        param_mode=job.param_mode,
        winglets=job.winglets,
        fins=job.fins,
        tail=job.tail,
        propeller=job.propeller,
        jet=job.jet,
        propulsion=job.propulsion,
        metrics=eval_metrics,
    )
    res = run_single_cfd(
        cand,
        job,
        opts,
        out_path,
        design_name="design_cfd_01",
        status_callback=status_callback,
        log_callback=log_callback,
    )
    summary_path = out_path / "cfd_batch_summary.json"
    tmp_summary = summary_path.with_suffix(".tmp")
    tmp_summary.write_text(
        json.dumps([res.to_dict()], indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp_summary.replace(summary_path)
    case_dir = out_path / "design_cfd_01"
    vtu_info = select_cfd_result_file(case_dir)
    results_df = pd.DataFrame([res.to_dict()])
    return {
        "output_dir": out_path,
        "summary_path": summary_path,
        "results": [res],
        "result": res,
        "results_df": results_df,
        "vtu_info": vtu_info,
        "n_success": 1 if res.status == "SUCCESS" else 0,
        "n_skipped": 1 if res.status == "SKIPPED" else 0,
        "n_failed": 1 if res.status == "FAILED" else 0,
    }


def load_cfd_batch_summary(output_dir: Path | str) -> list[BatchCfdCandidateResult]:
    """Reload consolidated BatchCfdCandidateResult entries from cfd_batch_summary.json if present."""
    summary_path = Path(output_dir) / "cfd_batch_summary.json"
    if not summary_path.exists():
        return []
    raw_list = json.loads(summary_path.read_text(encoding="utf-8"))
    if not isinstance(raw_list, list):
        raise ValueError(f"cfd_batch_summary.json doit contenir une liste JSON : {summary_path}")
    return [BatchCfdCandidateResult(**entry) for entry in raw_list]


# --------------------------------------------------------------------------- #
# Exports CAO STL/STEP, Archive CFD autonome et Rapports d'homologation
# --------------------------------------------------------------------------- #
def export_assembly_stl(
    job: JobConfig,
    output_path: Path | str,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    include_propeller: bool = True,
    n_airfoil_points: int = 60,
    scale: float = 1000.0,
) -> Path:
    """Export a high-resolution watertight binary STL of wing, fins, winglets, and optional propeller."""
    import pyvista as pv

    vec = np.asarray(x if x is not None else job.start(), dtype=float)
    out_p = Path(output_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)

    prop_mode = job.active_propulsion_mode
    active_jet = job.jet if prop_mode == "jet" else None
    airframe = build_wing_mesh(
        vec,
        mission=job.mission,
        param_mode=job.param_mode,
        winglets=job.winglets,
        fins=job.fins,
        tail=job.tail,
        jet=active_jet,
        minimum_airfoil_TE_thickness=DEFAULT_MIN_TE_THICKNESS,
        n_airfoil_points=int(n_airfoil_points),
    )

    prop = getattr(job, "propeller", None)
    if include_propeller and prop_mode == "propeller" and prop is not None and prop.enabled:
        pf = planform(decode(vec, job.param_mode, job.mission))
        x_te_root = float(pf.x_le[0]) + float(pf.c[0])
        prop_mesh = build_propeller_3d_assembly(prop, x_te_root=x_te_root, tail=job.tail)
        combined = pv.merge([airframe, prop_mesh], merge_points=False).extract_surface(algorithm="dataset_surface")
        if not combined.is_all_triangles:
            combined = combined.triangulate()
    else:
        combined = airframe

    scale_val = float(scale)
    if scale_val != 1.0:
        combined = combined.scale([scale_val, scale_val, scale_val], inplace=False)
    combined.save(str(out_p), binary=True)
    return out_p


def export_assembly_step(
    job: JobConfig,
    output_path: Path | str,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    include_propeller_blades: bool = True,
) -> Path:
    """Export an ISO-10303-21 STEP CAD B-Rep assembly of the configured drone."""
    vec = np.asarray(x if x is not None else job.start(), dtype=float)
    prop_mode = job.active_propulsion_mode
    return export_cad_step_assembly(
        vec,
        Path(output_path),
        mission=job.mission,
        param_mode=job.param_mode,
        winglets=job.winglets,
        fins=job.fins,
        tail=job.tail,
        propeller=job.propeller if prop_mode == "propeller" else None,
        jet=job.jet if prop_mode == "jet" else None,
        include_propeller_blades=bool(include_propeller_blades),
    )


def export_standalone_cfd_package(
    job: JobConfig,
    output_zip_path: Path | str,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    source_case_dir: Path | str | None = None,
    include_volume_mesh: bool = True,
    alpha_deg: float = 3.0,
) -> Path:
    """Bundle SU2 config.cfg, mesh.su2, convergence logs, and job.json into a portable zip."""
    out_zip = Path(output_zip_path)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    vec = np.asarray(x if x is not None else job.start(), dtype=float)

    if source_case_dir is not None and Path(source_case_dir).is_dir():
        cdir = Path(source_case_dir)
        cfg_file = cdir / "0" / "su2_config.cfg"
        mesh_file = cdir / "geometry" / "volume_mesh.su2"
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("job.json", json.dumps(job.to_dict(), indent=2, ensure_ascii=False))
            if cfg_file.exists():
                zf.write(cfg_file, arcname="config.cfg")
            if mesh_file.exists():
                zf.write(mesh_file, arcname="mesh.su2")
            for extra_rel in (
                Path("solver.log"),
                Path("results") / "history.csv",
                Path("results") / "summary.json",
            ):
                candidate = cdir / extra_rel
                if candidate.exists():
                    zf.write(candidate, arcname=extra_rel.name)
        return out_zip

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_root = Path(tmpdir)
        case_dir = prepare_cfd_case(
            vec,
            CFDConfig(
                design_id=job.name or "drone_cfd",
                v_inf_ms=float(job.mission.v_cruise),
                alpha_deg=float(alpha_deg),
                altitude_m=float(job.mission.altitude_m),
            ),
            cases_root=tmp_root,
            mission=job.mission,
            param_mode=job.param_mode,
            winglets=job.winglets,
            fins=job.fins,
            tail=job.tail,
            propeller=getattr(job, "propeller", None),
            jet=getattr(job, "jet", None),
            propulsion=getattr(job, "propulsion", None),
            generate_su2_mesh=bool(include_volume_mesh),
        )
        cfg_file = case_dir / "0" / "su2_config.cfg"
        mesh_file = case_dir / "geometry" / "volume_mesh.su2"
        with zipfile.ZipFile(out_zip, "w", compression=zipfile.ZIP_DEFLATED) as zf:
            zf.writestr("job.json", json.dumps(job.to_dict(), indent=2, ensure_ascii=False))
            if cfg_file.exists():
                zf.write(cfg_file, arcname="config.cfg")
            if mesh_file.exists():
                zf.write(mesh_file, arcname="mesh.su2")
    return out_zip


def build_certification_report_markdown(
    job: JobConfig,
    *,
    x: np.ndarray | Sequence[float] | None = None,
    metrics: Mapping[str, Any] | None = None,
    mass_summary: Mapping[str, Any] | None = None,
    cfd_rows: Sequence[Mapping[str, Any]] | None = None,
    screenshot_filename: str | None = None,
) -> str:
    """Render a technical certification dossier summary in Markdown."""
    vec = np.asarray(x if x is not None else job.start(), dtype=float)
    design = decode(vec, job.param_mode, job.mission)
    pf = planform(design)
    prop_mode = job.active_propulsion_mode
    active_prop = job.propeller if prop_mode == "propeller" else None
    active_jet = job.jet if prop_mode == "jet" else None
    mb = compute_mass_and_cg(pf, job)
    prop = active_prop
    ev = dict(metrics) if metrics is not None else evaluate_design(vec, job)

    if active_jet is not None and active_jet.integrated_edf:
        propulsion_line = (
            f"- **Deux EDF intégrées** · poussée statique totale {active_jet.thrust_static_n:.1f} N, "
            f"entraxe {active_jet.pair_spacing_m * 1e3:.0f} mm, "
            f"diamètre de chaque sortie {active_jet.exhaust_diameter_m * 1e3:.0f} mm. "
            "SU2 simule uniquement l’écoulement extérieur sans poussée."
        )
    elif prop_mode == "jet" and active_jet is not None and active_jet.enabled:
        propulsion_line = (
            f"- **Propulsion réacteur / EDF** : {active_jet.subtype} "
            f"(T_stat={active_jet.thrust_static_n:.1f} N, D_tuyère={active_jet.exhaust_diameter_m * 1e3:.0f} mm)"
        )
    elif prop is not None and prop.enabled:
        propulsion_line = (
            "- **Hélice propulsive arrière** : "
            f"Activée ({prop.model.upper()}, {prop.num_blades} pales, D={prop.diameter_m * 1e3:.0f} mm, pas={prop.pitch_m * 1e3:.0f} mm)"
        )
    else:
        propulsion_line = "- **Propulsion** : Planeur (désactivée)"

    tail_line = (
        f"- **Queue arrière** : {job.tail.style} (L={job.tail.length_m * 1e3:.0f} mm)"
        if job.tail.enabled
        else "- **Queue arrière** : Désactivée"
    )
    advanced = job.tail.afterbody
    if job.tail.enabled and advanced and advanced.architecture == "twin_boom":
        tail_line = (
            f"- **Twin-Boom** · fuselage {job.tail.body_length_m:.3f} m, "
            f"entraxe {advanced.boom_spacing_m:.3f} m, empennage {advanced.empennage_type}"
        )
    inventory = job.mass_breakdown
    if inventory.uses_detailed_inventory:
        mass_lines = [
            f"- **Masse installée** : {mb.total_mass:.6f} kg",
            f"- **Centre de gravité (X, Y, Z)** : ({mb.x_cg * 1e3:.1f}, {mb.y_cg * 1e3:.1f}, {mb.z_cg * 1e3:.1f}) mm",
            "",
            "| Ensemble | Composant | Qté | Masse du lot (kg) | X (mm) | Y (mm) | Z (mm) | Estimé |",
            "|---|---|---:|---:|---:|---:|---:|---|",
        ]
        for item in inventory.items:
            if not item.installed:
                continue
            name = " ".join(item.name.split()).replace("|", "&#124;")
            mass_lines.append(
                f"| {MASS_INVENTORY_CATEGORIES[item.category]} | {name} | {item.quantity} | "
                f"{item.mass_kg:.6f} | {item.x_m * 1e3:.1f} | {item.y_m * 1e3:.1f} | "
                f"{item.z_m * 1e3:.1f} | {'oui' if item.provisional else 'non'} |"
            )
        mass_lines.append("")
    else:
        mass_lines = [
            f"- **Masse structurelle aile** : {mb.wing_mass:.3f} kg",
            f"- **Masse queue** : {mb.tail_mass:.3f} kg",
            f"- **Masse hélice** : {mb.propeller_mass:.3f} kg",
            f"- **Masse réacteur / EDF (sec + carburant)** : {mb.jet_mass + mb.fuel_mass:.3f} kg",
            f"- **Masse moteur** : {mb.motor_mass:.3f} kg",
            f"- **Masse ESC** : {mb.esc_mass:.3f} kg",
            f"- **Masse totale estimée** : {mb.total_mass:.3f} kg",
            f"- **Position $X_{{CG}}$** : {mb.x_cg * 1e3:.1f} mm",
        ]

    lines = [
        f"# Dossier Technique d'Homologation — {job.name}",
        "",
        "## 1. Caractéristiques Géométriques",
        f"- **Envergure ($b$)** : {pf.span:.3f} m",
        f"- **Surface alaire ($S$)** : {pf.S:.4f} m²",
        f"- **Corde moyenne aérodynamique (MAC)** : {pf.mac:.4f} m",
        f"- **Allongement ($AR$)** : {pf.AR:.2f}",
        f"- **Effilement ($\\lambda$)** : {pf.taper:.3f}",
        f"- **Winglets** : {'Activés' if job.winglets.enabled else 'Désactivés'}",
        f"- **Dérives verticales** : {job.fins.layout if job.fins.enabled else 'Aucune'}",
        tail_line,
        propulsion_line,
        "",
        "## 2. Bilan de Masse, Centrage & Inerties",
        *mass_lines,
        f"- **Inerties $(I_{{xx}}, I_{{yy}}, I_{{zz}})$** : ({mb.i_xx:.4f}, {mb.i_yy:.4f}, {mb.i_zz:.4f}) kg·m²",
        "",
        "## 3. Polaires & Performances Aérodynamiques",
        f"- **Vitesse de croisière ($V_\\infty$)** : {job.mission.v_cruise:.1f} m/s",
        f"- **Portance de croisière ($C_L$)** : {float(ev.get('CL_cruise', float('nan'))):.4f}",
        f"- **Traînée globale ($C_D$)** : {float(ev.get('CD', float('nan'))):.5f}",
        f"- **Finesse ($L/D$)** : {float(ev.get('finesse', float('nan'))):.2f}",
        f"- **Marge statique ($SM$)** : {float(ev.get('static_margin_pct', float('nan'))):.2f} %",
        f"- **Autonomie estimée** : {float(ev.get('endurance_min', float('nan'))):.1f} min",
    ]
    if mass_summary and "static_margin_pct" in mass_summary:
        lines.append(f"- **Marge statique live panneau** : {float(mass_summary['static_margin_pct']):.2f} %")

    if cfd_rows:
        lines.extend(
            [
                "",
                "## 4. Audit CFD Multi-Candidats (SU2)",
                "| Candidat | CL (VLM) | CD (VLM) | CL (CFD) | CD (CFD) | Δ(L/D) % | Statut |",
                "|---|---:|---:|---:|---:|---:|---|",
            ]
        )
        for row in cfd_rows:
            lines.append(
                f"| {row.get('candidate_id', '—')} "
                f"| {float(row.get('cl_vlm', 0.0)):.3f} "
                f"| {float(row.get('cd_vlm', 0.0)):.4f} "
                f"| {float(row.get('cl_cfd', 0.0) or 0.0):.3f} "
                f"| {float(row.get('cd_cfd', 0.0) or 0.0):.4f} "
                f"| {float(row.get('delta_ld_pct', 0.0) or 0.0):.1f} % "
                f"| {row.get('status', '—')} |"
            )

    if screenshot_filename:
        lines.extend(
            [
                "",
                "## 5. Capture Post-Traitement 3D",
                f"![Post-traitement CFD 3D]({screenshot_filename})",
            ]
        )
    lines.append("")
    return "\n".join(lines)
