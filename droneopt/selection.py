"""Front de Pareto, filtres de mission et choix d'un compromis selon les préférences."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd

from .aero import isa
from .config import OBJECTIVES, JetConfig, PropellerConfig
from .config import PROFILE_WEIGHTS as PROFILE_WEIGHTS
from .config import CfdSelectionCriteria as CfdSelectionCriteria


def pareto_mask(F: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Masque des points non dominés (minimisation de toutes les colonnes de F)."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    if n == 0:
        return np.ones(0, dtype=bool)
    finite_rows = np.all(np.isfinite(F), axis=1)
    keep = np.zeros(n, dtype=bool)
    valid_idx = np.flatnonzero(finite_rows)
    if len(valid_idx) == 0:
        return keep
    Fv = F[valid_idx]
    nv = len(Fv)
    keep_v = np.ones(nv, dtype=bool)
    for s in range(0, nv, chunk):
        blk = Fv[s : s + chunk]
        le = (Fv[None, :, :] <= blk[:, None, :]).all(axis=2)
        lt = (Fv[None, :, :] < blk[:, None, :]).any(axis=2)
        keep_v[s : s + chunk] = ~np.any(le & lt, axis=1)
    keep[valid_idx] = keep_v
    return keep


def objective_frame(df: pd.DataFrame, objectives: list[str]) -> np.ndarray:
    """Colonnes de df -> matrice F en minimisation."""
    if not objectives or df.empty:
        return np.empty((len(df), len(objectives)), dtype=float)
    cols = []
    for k in objectives:
        o = OBJECTIVES[k]
        v = pd.to_numeric(df[o["metric"]], errors="coerce").to_numpy(dtype=float)
        cols.append(-v if o["maximize"] else v)
    return np.column_stack(cols)


def _strict_feasibility_mask(df: pd.DataFrame) -> np.ndarray:
    """Return boolean mask of rows that strictly satisfy validity and constraint feasibility."""
    if df.empty:
        return np.zeros(0, dtype=bool)
    if "feasible" in df:
        mask = np.array(df["feasible"].fillna(False).astype(bool).to_numpy(), dtype=bool, copy=True)
    else:
        mask = np.ones(len(df), dtype=bool)
    if "valid" in df:
        mask &= df["valid"].fillna(False).astype(bool).to_numpy()
    if "gmax" in df:
        gmax = pd.to_numeric(df["gmax"], errors="coerce").to_numpy(dtype=float)
        mask &= np.isfinite(gmax) & (gmax <= 1e-9)
    return mask


def pareto_front(df: pd.DataFrame, objectives: list[str]) -> pd.DataFrame:
    """Sous-ensemble Pareto des designs faisables, sans doublons ni NaN."""
    if df.empty:
        return df.copy()
    mask = _strict_feasibility_mask(df)
    d = df[mask].copy()
    if d.empty:
        return d
    F_raw = objective_frame(d, objectives)
    d = d[np.all(np.isfinite(F_raw), axis=1)].copy()
    if d.empty:
        return d
    d = d.drop_duplicates(subset=[OBJECTIVES[k]["metric"] for k in objectives])
    F = objective_frame(d, objectives)
    return d[pareto_mask(F)].reset_index(drop=True)


def apply_filters(df: pd.DataFrame, limits: dict[str, tuple[float, float]]) -> pd.DataFrame:
    """limits : métrique -> (min, max). Les bornes infinies sont ignorées."""
    m = np.ones(len(df), dtype=bool)
    for col, (lo, hi) in limits.items():
        if col in df:
            vals = pd.to_numeric(df[col], errors="coerce").to_numpy(dtype=float)
            if np.isfinite(lo):
                m &= np.isfinite(vals) & (vals >= float(lo))
            if np.isfinite(hi):
                m &= np.isfinite(vals) & (vals <= float(hi))
    return df[m].reset_index(drop=True)


def goodness(
    df: pd.DataFrame,
    objectives: list[str],
    *,
    ref_mask: np.ndarray | None = None,
) -> np.ndarray:
    """Chaque objectif ramené à [0, 1] (1 = meilleur point du front) avec garde NaN/inf."""
    if df.empty or not objectives:
        return np.empty((len(df), len(objectives)), dtype=float)
    F = objective_frame(df, objectives)
    n_rows, n_obj = F.shape
    out = np.zeros((n_rows, n_obj), dtype=float)
    ref = np.ones(n_rows, dtype=bool) if ref_mask is None else np.asarray(ref_mask, dtype=bool)
    for j in range(n_obj):
        col = F[:, j]
        col_fin = np.isfinite(col)
        ref_fin = col_fin & ref
        use = ref_fin if np.any(ref_fin) else col_fin
        if not np.any(use):
            continue
        lo = float(np.min(col[use]))
        hi = float(np.max(col[use]))
        span = (hi - lo) if (hi - lo) > 1e-12 else 1.0
        vals = np.where(col_fin, 1.0 - (col - lo) / span, 0.0)
        out[:, j] = np.clip(vals, 0.0, 1.0)
    return out


def rank_designs(
    df: pd.DataFrame,
    objectives: list[str],
    weights: dict[str, float],
    method: str = "tchebycheff",
    rho: float = 0.05,
) -> pd.DataFrame:
    """Classe les designs. Retourne df trié avec les colonnes 'score' (0 = idéal, 1 = pire) et 'rang'.

    - tchebycheff : minimise le plus gros écart pondéré à l'idéal (atteint aussi les points
      des zones non convexes du front) + petit terme linéaire de départage.
    - somme : somme pondérée classique.
    """
    if df.empty:
        return df.assign(score=[], rang=[])

    raw_w = []
    for k in objectives:
        val = float(weights.get(k, 0.0))
        raw_w.append(max(val, 0.0) if np.isfinite(val) else 0.0)
    w = np.array(raw_w, dtype=float)
    if w.sum() <= 0.0:
        w = np.ones_like(w)
    w = w / w.sum()

    F = objective_frame(df, objectives)
    finite_rows = np.all(np.isfinite(F), axis=1)
    feas_rows = _strict_feasibility_mask(df) & finite_rows
    ref_mask = feas_rows if np.any(feas_rows) else finite_rows

    gap = 1.0 - goodness(df, objectives, ref_mask=ref_mask)
    if method == "somme":
        base_score = (gap * w).sum(axis=1)
    else:
        wt = w * len(w)
        rho_eff = max(0.0, float(rho)) if np.isfinite(rho) else 0.05
        base_score = (wt * gap).max(axis=1) + rho_eff * (wt * gap).sum(axis=1) / len(w)

    # Strict feasibility & NaN guardrails: infeasible or non-finite rows always rank below feasible ones
    score = np.where(finite_rows, base_score, 2000.0 + len(w))
    if "feasible" in df or "valid" in df or "gmax" in df:
        score = np.where(feas_rows, score, np.where(finite_rows, 1000.0 + base_score, 2000.0 + len(w)))

    out = df.assign(score=score).sort_values("score", kind="mergesort").reset_index(drop=True)
    out["rang"] = np.arange(1, len(out) + 1)
    return out


PRESETS: dict[str, dict[str, float]] = {
    "Équilibré": {"endurance": 1, "finesse": 1, "stability": 1, "vmax": 1, "vstall": 1, "mass": 1},
    "Endurance": {"endurance": 5, "finesse": 4, "stability": 1, "vmax": 0.5, "vstall": 1, "mass": 2},
    "Vitesse": {"endurance": 0.5, "finesse": 1, "stability": 1, "vmax": 5, "vstall": 0.5, "mass": 1},
    "Docile (pilotage facile)": {"endurance": 1, "finesse": 1, "stability": 5, "vmax": 0.5, "vstall": 5, "mass": 1},
}


# --------------------------------------------------------------------------- #
# Bloc 6 — Sélection hybride VLM / CFD & recalibrage du front de Pareto
# --------------------------------------------------------------------------- #
@dataclass
class RankedCandidate:
    """Hybrid VLM/CFD evaluation and ranking outcome for a Pareto candidate."""

    candidate_id: str
    original_rank: int
    final_rank: int
    is_rejected: bool
    rejection_reason: str | None
    cl_final: float
    cd_final: float
    ld_final: float
    fidelity_score: float
    cmy_final: float | None = None
    sm_cfd: float | None = None
    is_cfd_simulated: bool = False


def aero_fidelity_score(delta_cl_pct: float | None, delta_cd_pct: float | None) -> float:
    """Compute scalar VLM/CFD agreement index in [0.0, 1.0] from percentage errors."""
    if delta_cl_pct is not None and not np.isfinite(float(delta_cl_pct)):
        return 0.0
    if delta_cd_pct is not None and not np.isfinite(float(delta_cd_pct)):
        return 0.0
    d_cl = abs(float(delta_cl_pct)) if delta_cl_pct is not None else 0.0
    d_cd = abs(float(delta_cd_pct)) if delta_cd_pct is not None else 0.0
    err = (d_cl + d_cd) / 200.0
    return float(max(0.0, 1.0 - min(1.0, err)))


def compute_cfd_static_margin(
    sm_vlm: float,
    cl_cfd: float,
    cmy_cfd: float,
    cm_vlm: float = 0.0,
) -> float:
    """Update static margin (fraction of MAC) from residual pitching moment CMy about trim CG."""
    if not all(np.isfinite(float(v)) for v in (sm_vlm, cl_cfd, cmy_cfd, cm_vlm)):
        raise ValueError("Les paramètres de calcul de marge statique CFD doivent être finis.")
    if abs(float(cl_cfd)) <= 1e-9:
        raise ValueError("CL_cfd est trop proche de zéro pour recalculer la marge statique.")
    return float(float(sm_vlm) - (float(cmy_cfd) - float(cm_vlm)) / float(cl_cfd))


def _first_finite(mapping_or_obj: Any, keys: tuple[str, ...]) -> float | None:
    """Extract the first finite float found across candidate attribute or mapping keys."""
    for key in keys:
        if isinstance(mapping_or_obj, Mapping):
            raw = mapping_or_obj.get(key)
        else:
            raw = getattr(mapping_or_obj, key, None)
        if raw is not None:
            try:
                val = float(raw)
            except (TypeError, ValueError):
                continue
            if np.isfinite(val):
                return val
    return None


def _read_cand_fields(cand: Any, idx: int) -> dict[str, Any]:
    """Normalize a Pareto candidate object or mapping into standard VLM reference fields."""
    if isinstance(cand, Mapping):
        cid = str(cand.get("id") or cand.get("candidate_id") or cand.get("design_id") or f"pareto_{idx + 1:02d}")
        metrics = cand.get("metrics") if isinstance(cand.get("metrics"), Mapping) else {}
    else:
        cid = str(
            getattr(cand, "id", None)
            or getattr(cand, "candidate_id", None)
            or getattr(cand, "design_id", None)
            or f"pareto_{idx + 1:02d}"
        )
        raw_metrics = getattr(cand, "metrics", None)
        metrics = raw_metrics if isinstance(raw_metrics, Mapping) else {}

    cl_val = _first_finite(cand, ("cl", "CL_cruise", "cl_vlm")) or 0.0
    cd_val = _first_finite(cand, ("cd", "CD_cruise", "CD", "cd_vlm")) or 0.0
    cmy_val = _first_finite(cand, ("cmy_vlm", "cm_trim", "Cm")) or 0.0

    sm_vlm = _first_finite(cand, ("sm_vlm", "static_margin"))
    if sm_vlm is None:
        sm_pct = _first_finite(cand, ("static_margin_pct",))
        if sm_pct is not None:
            sm_vlm = sm_pct / 100.0
    if sm_vlm is None and metrics:
        sm_vlm = _first_finite(metrics, ("sm_vlm", "static_margin"))
        if sm_vlm is None:
            sm_pct = _first_finite(metrics, ("static_margin_pct",))
            if sm_pct is not None:
                sm_vlm = sm_pct / 100.0

    return {
        "candidate_id": cid,
        "cl": float(cl_val),
        "cd": float(cd_val),
        "cmy_vlm": float(cmy_val),
        "sm_vlm": sm_vlm,
    }


def _read_cfd_fields(res: Any) -> dict[str, Any]:
    """Normalize a BatchCfdCandidateResult or mapping into CFD evaluation fields."""
    if isinstance(res, Mapping):
        design_id = str(res.get("design_id") or res.get("candidate_id") or res.get("id") or "")
        status = str(res.get("status") or "")
        cauchy_ok = bool(res.get("cauchy_converged", False))
    else:
        design_id = str(getattr(res, "design_id", None) or getattr(res, "candidate_id", None) or "")
        status = str(getattr(res, "status", ""))
        cauchy_ok = bool(getattr(res, "cauchy_converged", False))

    return {
        "design_id": design_id,
        "status": status,
        "cl_vlm": _first_finite(res, ("cl_vlm",)),
        "cd_vlm": _first_finite(res, ("cd_vlm",)),
        "cl_cfd": _first_finite(res, ("cl_cfd", "cl", "CL")),
        "cd_cfd": _first_finite(res, ("cd_cfd", "cd", "CD")),
        "cmy_cfd": _first_finite(res, ("cmy_cfd", "cmy", "Cm")),
        "delta_cl_pct": _first_finite(res, ("delta_cl_pct",)),
        "delta_cd_pct": _first_finite(res, ("delta_cd_pct",)),
        "cauchy_converged": cauchy_ok,
        "explicit_sm_cfd": _first_finite(res, ("sm_cfd",)),
    }


def _evaluate_cfd_guardrails(
    cand_info: dict[str, Any],
    cfd_info: dict[str, Any],
    criteria: CfdSelectionCriteria,
) -> dict[str, Any]:
    """Apply hard CFD guardrails and compute fidelity score and CFD static margin."""
    status = cfd_info["status"]
    cl_cfd = cfd_info["cl_cfd"]
    cd_cfd = cfd_info["cd_cfd"]
    cmy_cfd = cfd_info["cmy_cfd"]

    cl_vlm_ref = (
        cfd_info["cl_vlm"] if (cfd_info["cl_vlm"] is not None and cfd_info["cl_vlm"] != 0.0) else cand_info["cl"]
    )
    cd_vlm_ref = (
        cfd_info["cd_vlm"] if (cfd_info["cd_vlm"] is not None and cfd_info["cd_vlm"] != 0.0) else cand_info["cd"]
    )

    if (
        status == "FAILED"
        or status not in {"SUCCESS", "SKIPPED"}
        or cl_cfd is None
        or cd_cfd is None
        or not np.isfinite(cl_cfd)
        or not np.isfinite(cd_cfd)
        or cd_cfd <= 0.0
    ):
        return {
            "is_rejected": True,
            "rejection_reason": "CFD Simulation Failed / Diverged",
            "cl_vlm_ref": float(cl_vlm_ref),
            "cd_vlm_ref": float(cd_vlm_ref),
            "cl_cfd": cl_cfd,
            "cd_cfd": cd_cfd,
            "cmy_cfd": cmy_cfd,
            "sm_cfd": None,
            "fidelity_score": 0.0,
        }

    d_cl_pct = cfd_info["delta_cl_pct"]
    if d_cl_pct is None:
        d_cl_pct = ((cl_cfd - cl_vlm_ref) / cl_vlm_ref) * 100.0 if abs(cl_vlm_ref) > 1e-12 else 0.0
    d_cd_pct = cfd_info["delta_cd_pct"]
    if d_cd_pct is None:
        d_cd_pct = ((cd_cfd - cd_vlm_ref) / cd_vlm_ref) * 100.0 if abs(cd_vlm_ref) > 1e-12 else 0.0
    fidelity = aero_fidelity_score(d_cl_pct, d_cd_pct)

    sm_cfd = cfd_info["explicit_sm_cfd"]
    if sm_cfd is None and cmy_cfd is not None and cand_info["sm_vlm"] is not None and abs(cl_cfd) > 1e-9:
        sm_cfd = compute_cfd_static_margin(
            cand_info["sm_vlm"],
            cl_cfd,
            cmy_cfd,
            cand_info["cmy_vlm"],
        )

    is_rejected = False
    reason: str | None = None
    if criteria.require_cauchy_convergence and not cfd_info["cauchy_converged"]:
        is_rejected = True
        reason = "Cauchy Convergence Not Met"
    elif cl_vlm_ref > 0.0:
        cl_drop = ((cl_vlm_ref - cl_cfd) / cl_vlm_ref) * 100.0
        if cl_drop > criteria.max_cl_drop_pct:
            is_rejected = True
            reason = f"Severe CL drop ({cl_drop:.1f}% > {criteria.max_cl_drop_pct}%)"

    if not is_rejected and sm_cfd is not None and not (criteria.sm_min <= sm_cfd <= criteria.sm_max):
        is_rejected = True
        reason = f"CFD Static Margin Violation ({sm_cfd:.3f} outside [{criteria.sm_min:.3f}, {criteria.sm_max:.3f}])"

    return {
        "is_rejected": is_rejected,
        "rejection_reason": reason,
        "cl_vlm_ref": float(cl_vlm_ref),
        "cd_vlm_ref": float(cd_vlm_ref),
        "cl_cfd": float(cl_cfd),
        "cd_cfd": float(cd_cfd),
        "cmy_cfd": cmy_cfd,
        "sm_cfd": sm_cfd,
        "fidelity_score": float(fidelity),
    }


def rank_pareto_with_cfd(
    pareto_candidates: Sequence[Any],
    cfd_results: Sequence[Any],
    criteria: CfdSelectionCriteria | None = None,
) -> tuple[list[RankedCandidate], dict[str, float]]:
    """Filter Pareto candidates against CFD guardrails, recalibrate neighbors, and re-rank."""
    crit = criteria or CfdSelectionCriteria()
    cand_infos = [_read_cand_fields(cand, idx) for idx, cand in enumerate(pareto_candidates)]
    cand_vlm_map = {info["candidate_id"]: info for info in cand_infos}

    cfd_infos = [_read_cfd_fields(res) for res in cfd_results]
    cfd_map = {info["design_id"]: info for info in cfd_infos if info["design_id"]}

    # 1. Global delta calibration factors computed exclusively on guardrail-validated CFD runs
    valid_deltas_cd: list[float] = []
    valid_ratios_cl: list[float] = []
    for cfd_info in cfd_infos:
        ref_cand = cand_vlm_map.get(
            cfd_info["design_id"],
            {
                "candidate_id": cfd_info["design_id"],
                "cl": cfd_info["cl_vlm"] or 0.0,
                "cd": cfd_info["cd_vlm"] or 0.0,
                "cmy_vlm": 0.0,
                "sm_vlm": None,
            },
        )
        verdict = _evaluate_cfd_guardrails(ref_cand, cfd_info, crit)
        if not verdict["is_rejected"] and verdict["cl_vlm_ref"] > 0.0 and verdict["cd_vlm_ref"] > 0.0:
            valid_deltas_cd.append(verdict["cd_cfd"] - verdict["cd_vlm_ref"])
            valid_ratios_cl.append(verdict["cl_cfd"] / verdict["cl_vlm_ref"])

    avg_delta_cd = float(sum(valid_deltas_cd) / len(valid_deltas_cd)) if valid_deltas_cd else 0.0
    avg_ratio_cl = float(sum(valid_ratios_cl) / len(valid_ratios_cl)) if valid_ratios_cl else 1.0

    # 2. Individual candidate evaluation (direct CFD override or calibrated VLM neighbor)
    ranked_list: list[RankedCandidate] = []
    for orig_idx, cand_info in enumerate(cand_infos):
        cid = cand_info["candidate_id"]
        cfd_match: dict[str, Any] | None = cfd_map.get(cid)
        is_rejected = False
        reason: str | None = None
        cmy_eval: float | None = None
        sm_cfd_eval: float | None = None
        is_cfd_simulated = False

        if crit.apply_delta_calibration:
            cl_eval = float(cand_info["cl"] * avg_ratio_cl)
            cd_eval = (
                float(max(1e-6, cand_info["cd"] + avg_delta_cd))
                if cand_info["cd"] > 0.0
                else float(cand_info["cd"] + avg_delta_cd)
            )
        else:
            cl_eval = float(cand_info["cl"])
            cd_eval = float(cand_info["cd"])
        fidelity = 0.5

        if cfd_match is not None:
            is_cfd_simulated = True
            verdict = _evaluate_cfd_guardrails(cand_info, cfd_match, crit)
            is_rejected = bool(verdict["is_rejected"])
            reason = verdict["rejection_reason"]
            fidelity = float(verdict["fidelity_score"])
            sm_cfd_eval = verdict["sm_cfd"]
            cmy_eval = verdict["cmy_cfd"]

            if (
                verdict["cl_cfd"] is not None
                and verdict["cd_cfd"] is not None
                and (is_rejected or crit.use_direct_cfd_metrics)
            ):
                cl_eval = float(verdict["cl_cfd"])
                cd_eval = float(verdict["cd_cfd"])

        ld_eval = float(cl_eval / cd_eval) if cd_eval > 0.0 else 0.0
        ranked_list.append(
            RankedCandidate(
                candidate_id=cid,
                original_rank=orig_idx + 1,
                final_rank=orig_idx + 1,
                is_rejected=is_rejected,
                rejection_reason=reason,
                cl_final=cl_eval,
                cd_final=cd_eval,
                ld_final=ld_eval,
                fidelity_score=fidelity,
                cmy_final=cmy_eval,
                sm_cfd=sm_cfd_eval,
                is_cfd_simulated=is_cfd_simulated,
            )
        )

    # 3. Final ordering: valid candidates by descending L/D, then rejected candidates at the bottom
    valid_candidates = [c for c in ranked_list if not c.is_rejected]
    rejected_candidates = [c for c in ranked_list if c.is_rejected]
    valid_candidates.sort(key=lambda x: x.ld_final, reverse=True)

    final_ordered = valid_candidates + rejected_candidates
    for new_rank, item in enumerate(final_ordered):
        item.final_rank = new_rank + 1

    calibration_stats = {
        "avg_delta_cd": avg_delta_cd,
        "avg_ratio_cl": avg_ratio_cl,
    }
    return final_ordered, calibration_stats


def recalibrate_pareto_dataframe(
    front_df: pd.DataFrame,
    cfd_results: Sequence[Any],
    criteria: CfdSelectionCriteria | None = None,
    *,
    mission: Any | None = None,
    jet: JetConfig | None = None,
    propeller: PropellerConfig | None = None,
) -> tuple[pd.DataFrame, list[RankedCandidate], dict[str, float]]:
    """Recalibrate a Pareto front DataFrame using CFD results, guardrails, and delta scaling."""
    if front_df.empty:
        return front_df.copy(), [], {"avg_delta_cd": 0.0, "avg_ratio_cl": 1.0}

    df = front_df.copy().reset_index(drop=True)
    records: list[dict[str, Any]] = []
    for idx, row in enumerate(df.to_dict(orient="records")):
        rec = dict(row)
        cid = rec.get("design_id") or rec.get("id") or f"pareto_{idx + 1:02d}"
        rec["id"] = str(cid)
        records.append(rec)

    ranked_candidates, calibration_stats = rank_pareto_with_cfd(records, cfd_results, criteria)
    by_orig_idx = {rc.original_rank - 1: rc for rc in ranked_candidates}

    cl_vals: list[float] = []
    cd_vals: list[float] = []
    ld_vals: list[float] = []
    cm_vals: list[float] = []
    sm_pct_vals: list[float] = []
    sim_flags: list[bool] = []
    rej_flags: list[bool] = []
    rej_reasons: list[str | None] = []
    fidelity_vals: list[float] = []
    orig_ranks: list[int] = []
    ld_ranks: list[int] = []
    design_ids: list[str] = []

    has_cm = "cm_trim" in df.columns
    has_sm = "static_margin_pct" in df.columns

    for idx in range(len(df)):
        rc = by_orig_idx[idx]
        design_ids.append(rc.candidate_id)
        cl_vals.append(rc.cl_final)
        cd_vals.append(rc.cd_final)
        ld_vals.append(rc.ld_final)
        sim_flags.append(rc.is_cfd_simulated)
        rej_flags.append(rc.is_rejected)
        rej_reasons.append(rc.rejection_reason)
        fidelity_vals.append(rc.fidelity_score)
        orig_ranks.append(rc.original_rank)
        ld_ranks.append(rc.final_rank)

        if has_cm:
            cm_vals.append(float(rc.cmy_final) if rc.cmy_final is not None else float(df.at[idx, "cm_trim"]))
        if has_sm:
            sm_pct_vals.append(
                float(100.0 * rc.sm_cfd) if rc.sm_cfd is not None else float(df.at[idx, "static_margin_pct"])
            )

    df["design_id"] = design_ids
    df["CL_cruise"] = cl_vals
    df["CD"] = cd_vals
    df["finesse"] = ld_vals
    if has_cm:
        df["cm_trim"] = cm_vals
    if has_sm:
        df["static_margin_pct"] = sm_pct_vals

    if mission is not None and "area_m2" in df.columns:
        rho, _ = isa(float(mission.altitude_m))
        if "v_endurance_ms" in df.columns:
            v_arr = pd.to_numeric(df["v_endurance_ms"], errors="coerce").to_numpy(dtype=float)
            v_arr = np.where(np.isfinite(v_arr) & (v_arr > 0.0), v_arr, float(mission.v_cruise))
        else:
            v_arr = np.full(len(df), float(mission.v_cruise), dtype=float)
        area_arr = pd.to_numeric(df["area_m2"], errors="coerce").to_numpy(dtype=float)
        cd_arr = np.asarray(cd_vals, dtype=float)
        drag_arr = 0.5 * rho * (v_arr**2) * area_arr * cd_arr
        if jet is not None and jet.enabled:
            tilt_cos = max(0.1, float(np.cos(np.radians(jet.thrust_tilt_deg))))
            if jet.subtype == "micro_turbine":
                power_arr = drag_arr * v_arr + float(mission.p_avionics_w)
                if float(jet.fuel_mass_kg) <= 0.0 or float(jet.tsfc_kg_per_ns) <= 0.0:
                    endurance_arr = np.zeros_like(drag_arr)
                else:
                    mdot_arr = float(jet.tsfc_kg_per_ns) * (drag_arr / tilt_cos)
                    endurance_arr = float(jet.fuel_mass_kg) / (np.maximum(mdot_arr, 1e-12) * 60.0)
            else:
                power_arr = drag_arr * v_arr / (float(jet.edf_efficiency) * tilt_cos) + float(mission.p_avionics_w)
                endurance_arr = (
                    60.0 * float(mission.battery_wh) * float(mission.battery_usable) / np.maximum(power_arr, 1e-9)
                )
        elif propeller is not None and propeller.enabled:
            a_disk = float(propeller.disk_area_m2())
            tilt_cos = max(0.1, float(np.cos(np.radians(propeller.thrust_tilt_deg))))
            t_disk = drag_arr / tilt_cos
            v_i = 0.5 * (-v_arr + np.sqrt(v_arr**2 + (2.0 * t_disk) / max(rho * a_disk, 1e-12)))
            eta_i = np.where(v_arr + v_i > 0.0, v_arr / np.maximum(v_arr + v_i, 1e-9), 0.0)
            eta_eff = float(mission.eta_total) * eta_i * tilt_cos
            power_arr = drag_arr * v_arr / np.maximum(eta_eff, 1e-9) + float(mission.p_avionics_w)
            endurance_arr = (
                60.0 * float(mission.battery_wh) * float(mission.battery_usable) / np.maximum(power_arr, 1e-9)
            )
        else:
            power_arr = drag_arr * v_arr / float(mission.eta_total) + float(mission.p_avionics_w)
            endurance_arr = (
                60.0 * float(mission.battery_wh) * float(mission.battery_usable) / np.maximum(power_arr, 1e-9)
            )
        df["drag_N"] = drag_arr
        df["power_W"] = power_arr
        df["endurance_min"] = endurance_arr

    df["cfd_simulated"] = sim_flags
    df["is_rejected"] = rej_flags
    df["rejection_reason"] = rej_reasons
    df["aero_fidelity_score"] = fidelity_vals
    df["original_rank"] = orig_ranks
    df["cfd_ld_rank"] = ld_ranks
    return df, ranked_candidates, calibration_stats


def _profile_metrics(row: Mapping[str, Any]) -> list[float]:
    def value(*keys: str, default: float = np.nan) -> float:
        """Read the first available finite metric in its original units."""
        number = _first_finite(row, keys)
        return default if number is None else number

    cl = value("cl_cfd_calibrated", "CL_cruise", "CL")
    cd = value("cd_cfd_calibrated", "CD_cruise", "CD")
    sm = value("sm_cfd", "SM", default=value("static_margin_pct") / 100)
    limit = value("CLmax_wing", "CL_max")
    speed = value("v_cruise", "V_cruise", default=value("stall_ratio") * value("vstall_ms"))
    eta = value("eta_prop", default=1.0)
    ratio = cl / cd if cl > 0 and cd > 0 else np.nan
    ld = value("ld_cfd_calibrated", "L/D", default=ratio)
    if "CD_cruise" not in row and "cd_cfd_calibrated" not in row:
        ld = value("finesse", default=ld)
    return [
        ld,
        ratio * np.sqrt(cl) * eta if cl > 0 and 0 < eta <= 1 else np.nan,
        speed / cd if speed > 0 and cd > 0 else np.nan,
        1 - abs(sm - 0.08) / 0.08,
        value("cnb", "Cn_beta"),
        1 - cl / limit if limit > 0 and cl > 0 else np.nan,
    ]


def _profile_penalty(row: Mapping[str, Any]) -> float:
    if row.get("is_rejected") or not row.get("valid", True) or not row.get("feasible", True):
        return np.inf
    if (_first_finite(row, ("gmax",)) or 0) > 1e-9:
        return np.inf
    delta = _first_finite(row, ("delta_e", "delta_e_deg"))
    limit = _first_finite(row, ("delta_e_max", "delta_e_max_deg"))
    trim = delta is not None and limit is not None and abs(delta) > limit
    return 1000.0 if trim or (_first_finite(row, ("g_cg",)) or 0) > 0 else 0.0


def select_profile(rows: Sequence[Mapping[str, Any]], profile: str) -> int | None:
    """Return original front index by utility, breaking ties by TOPSIS (Hwang & Yoon, 1981).

    Speed in m/s, static margin in MAC fractions or explicit percent, Cnβ per radian.
    Missing criteria are neutral across the whole front. No admissible point returns None.
    """
    weights = np.array(PROFILE_WEIGHTS[profile])
    penalties = np.array([_profile_penalty(row) for row in rows])
    indices = np.flatnonzero(np.isfinite(penalties))
    if not len(indices):
        return None
    raw = np.array([_profile_metrics(rows[int(i)]) for i in indices])
    common = np.isfinite(raw).all(axis=0)
    if not common.any():
        return None
    raw[:, ~common] = 0
    span = np.ptp(raw, axis=0)
    norm = (raw - raw.min(axis=0)) / np.where(span > 0, span, 1)
    criteria = np.column_stack((norm[:, :3], norm[:, 3:] @ [0.4, 0.3, 0.3]))
    weighted = criteria * weights
    scores = weighted.sum(axis=1) - penalties[indices]
    best = np.linalg.norm(weighted.max(axis=0) - weighted, axis=1)
    worst = np.linalg.norm(weighted - weighted.min(axis=0), axis=1)
    closeness = worst / np.maximum(best + worst, 1e-15)
    if scores.max() < 0:
        return None
    return int(indices[max(range(len(indices)), key=lambda i: (scores[i], closeness[i]))])
