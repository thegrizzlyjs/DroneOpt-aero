"""Boucle d'optimisation NSGA-II (pymoo) en parallèle, avec historique complet, reprise propre et arrêt demandé."""

from __future__ import annotations

import json
import multiprocessing as mp
import os
import random
import tempfile
import time
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from .config import PROFILE_WEIGHTS, JobConfig, keys_for
from .evaluate import METRIC_KEYS, N_CONS, PENALTY, evaluate_design

_STATE: dict[str, Any] = {}


def _profile_tournament(pop: Any, pairs: np.ndarray, algorithm: Any, **kwargs: Any) -> np.ndarray:
    """Prefer higher utility among feasible peers of equal Pareto rank."""
    from pymoo.algorithms.moo.nsga2 import binary_tournament

    winners: np.ndarray = binary_tournament(pop, pairs, algorithm, **kwargs)
    feasible = np.asarray(pop.get("FEAS"), dtype=bool).reshape(-1)
    if feasible.sum() < 2:
        return winners
    values = np.asarray(pop.get("preference"), dtype=float)[feasible]
    common = np.isfinite(values).all(axis=0)
    values[:, ~common] = 0
    span = np.ptp(values, axis=0)
    normalized = (values - values.min(axis=0)) / np.where(span > 0, span, 1)
    scores = np.zeros(len(pop))
    scores[feasible] = normalized @ algorithm.profile_weights
    rank = pop.get("rank")
    for i, (a, b) in enumerate(pairs):
        if feasible[a] and feasible[b] and rank[a] == rank[b] and scores[a] != scores[b]:
            winners[i, 0] = a if scores[a] > scores[b] else b
    return winners


def _seed_generators(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed % 2**32)


def _init_worker(job_dict: dict[str, Any]) -> None:
    """Initialize a multiprocessing worker with thread limits and a job.

    Args:
        job_dict: Serialized JobConfig dictionary.
    """
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    _STATE["job"] = JobConfig.from_dict(job_dict)
    _seed_generators(_STATE["job"].algo.seed)


def _eval_row(x: np.ndarray) -> dict[str, Any]:
    """Evaluate one design using the worker-process job state.

    Args:
        x: Complete 16-variable design vector.

    Returns:
        Metrics and objective/constraint results for the design.
    """
    return evaluate_design(x, _STATE["job"])


def _atomic_replace_temp(tmp: Path, path: Path) -> None:
    """Atomically move *tmp* over *path*, retrying transient locks and cleaning up on failure."""
    try:
        for attempt in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.015)
    finally:
        tmp.unlink(missing_ok=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    """Atomically write a JSON progress file through a temporary path.

    Args:
        path: Final JSON path.
        data: JSON-serializable dictionary.
    """
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        tmp.write_text(json.dumps(data, ensure_ascii=False), encoding="utf-8")
        _atomic_replace_temp(tmp, path)


def _write_csv(path: Path, df: pd.DataFrame) -> None:
    """Atomically write a CSV file through a temporary path so readers never see truncation.

    Args:
        path: Final CSV path.
        df: DataFrame to serialize.
    """
    with tempfile.TemporaryDirectory(dir=path.parent) as folder:
        tmp = Path(folder) / path.name
        df.to_csv(tmp, index=False)
        _atomic_replace_temp(tmp, path)


def latin_hypercube(n: int, lo: np.ndarray, hi: np.ndarray, seed: int) -> np.ndarray:
    """Generate a seeded Latin-hypercube sample within variable bounds.

    Args:
        n: Number of samples.
        lo: Lower bounds.
        hi: Upper bounds.
        seed: Random seed.

    Returns:
        A NumPy array with shape (n, len(lo)).
    """
    assert n > 0
    assert lo.shape == hi.shape
    assert np.all(hi >= lo)
    from scipy.stats import qmc

    s = qmc.LatinHypercube(d=len(lo), seed=seed).random(n)
    return cast(np.ndarray, lo + s * (hi - lo))


def run_job(job: JobConfig, outdir: str | Path) -> None:
    """Run the NSGA-II optimization and write history and progress outputs.

    Args:
        job: Complete optimization configuration.
        outdir: Directory where job, progress, history, and stop files are stored.
    """
    assert job is not None
    assert job.param_mode in {"smooth", "legacy"}
    var_keys = keys_for(job.param_mode)
    from pymoo.algorithms.moo.nsga2 import NSGA2
    from pymoo.core.callback import Callback
    from pymoo.core.problem import Problem
    from pymoo.optimize import minimize
    from pymoo.termination import get_termination

    _seed_generators(job.algo.seed)
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    job.to_json(str(outdir / "job.json"))
    _write_json(
        outdir / "seeds.json",
        {
            "python": job.algo.seed,
            "numpy": job.algo.seed % 2**32,
            "pymoo": job.algo.seed,
            "latin_hypercube": job.algo.seed,
        },
    )
    progress_path = outdir / "progress.json"
    stop_path = outdir / "STOP"
    if stop_path.exists():
        stop_path.unlink()

    lo, hi, x0, frozen = job.lower(), job.upper(), job.start(), job.frozen()
    free = np.where(~frozen & (hi > lo))[0]
    template = x0.astype(float)  # variables figées : valeur de départ
    n_workers = int(job.algo.n_workers) if job.algo.n_workers > 0 else max(1, (os.cpu_count() or 2) - 1)
    t_start = time.time()
    history: list[dict[str, Any]] = []
    state = {"gen": 0, "evals": 0}
    job_eval = JobConfig.from_dict(job.to_dict())

    def _record_batch(full: np.ndarray, results: list[dict[str, Any]]) -> tuple[np.ndarray, np.ndarray]:
        """Convert evaluation dicts to finite pymoo F/G arrays and append history rows."""
        F_raw = np.asarray([r["F"] for r in results], dtype=float)
        G_raw = np.asarray([r["g"] for r in results], dtype=float)
        F = np.nan_to_num(F_raw, nan=PENALTY, posinf=PENALTY, neginf=PENALTY)
        G = np.nan_to_num(G_raw, nan=PENALTY, posinf=PENALTY, neginf=PENALTY)
        for x, r, g_row in zip(full, results, G):
            row = {k: float(v) for k, v in zip(var_keys, x)}
            row.update({k: r[k] for k in METRIC_KEYS})
            row.update(
                valid=bool(r["valid"]),
                feasible=bool(r["feasible"] and np.all(g_row <= 1e-9)),
                gen=state["gen"],
                gmax=float(np.max(g_row)),
                error=r["error"],
            )
            row["propulsion_model"] = r.get("propulsion_model", "")
            history.append(row)
        state["evals"] += len(full)
        return F, G

    if len(free) == 0:
        res_single = evaluate_design(template, job_eval)
        _record_batch(template.reshape(1, -1), [res_single])
        df = pd.DataFrame(history)
        _write_csv(outdir / "history.csv", df)
        _write_json(
            progress_path,
            {
                "status": "done",
                "gen": 1,
                "n_gen": 1,
                "evals": 1,
                "feasible_in_pop": int(df["feasible"].sum()),
                "pop": 1,
                "elapsed_s": time.time() - t_start,
                "n_valid": int(df["valid"].sum()),
                "n_feasible": int(df["feasible"].sum()),
            },
        )
        return

    pool = None
    if n_workers > 1:
        ctx = mp.get_context("spawn")
        pool = ctx.Pool(n_workers, initializer=_init_worker, initargs=(job.to_dict(),))

    class DroneProblem(Problem):
        """Pymoo problem adapter that evaluates complete aircraft designs."""

        def __init__(self) -> None:
            """Configure the free-variable bounds and objective/constraint counts."""
            super().__init__(n_var=len(free), n_obj=len(job.objectives), n_ieq_constr=N_CONS, xl=lo[free], xu=hi[free])

        def _evaluate(self, X: np.ndarray, out: dict[str, Any], *args: Any, **kwargs: Any) -> None:
            """Evaluate a batch, record history, and populate pymoo objective arrays."""
            full = np.tile(template, (len(X), 1))
            full[:, free] = X
            if pool is not None:
                results = pool.map(_eval_row, list(full), chunksize=max(1, len(full) // (4 * n_workers)))
            else:
                results = [evaluate_design(row, job_eval) for row in full]
            out["F"], out["G"] = _record_batch(full, results)
            if job.algo.profile:
                out["preference"] = np.array(
                    [
                        [
                            r["finesse"],
                            r["endurance_min"],
                            r["vmax_ms"],
                            -abs(r["static_margin_pct"] - 8),
                            r["cnb"],
                            -r["vstall_ms"],
                        ]
                        for r in results
                    ]
                )

    class Progress(Callback):
        """Pymoo callback that writes progress, history, and stop-request state."""

        def notify(self, algorithm: Any) -> None:
            """Update persisted progress after each optimization generation."""
            state["gen"] = algorithm.n_gen
            pop = algorithm.pop
            feas = int(np.sum(pop.get("feasible"))) if pop.get("feasible") is not None else 0
            elapsed = time.time() - t_start
            _write_json(
                progress_path,
                {
                    "status": "running",
                    "gen": algorithm.n_gen,
                    "n_gen": job.algo.n_gen,
                    "evals": state["evals"],
                    "feasible_in_pop": feas,
                    "pop": len(pop),
                    "elapsed_s": elapsed,
                    "n_valid": int(sum(h["valid"] for h in history)),
                    "n_feasible": int(sum(h["feasible"] for h in history)),
                },
            )
            if algorithm.n_gen % 5 == 0:
                _write_csv(progress_path.parent / "history.csv", pd.DataFrame(history))
            limit = job.algo.time_limit_min * 60
            if stop_path.exists() or (limit > 0 and elapsed > limit):
                algorithm.termination.force_termination = True

    try:
        problem = DroneProblem()
        pop = job.algo.pop_size
        X0 = latin_hypercube(pop, lo[free], hi[free], job.algo.seed)
        X0[0] = x0[free]  # le design de départ fait partie de la population initiale
        algo = NSGA2(pop_size=pop, sampling=X0, eliminate_duplicates=True)
        if job.algo.profile:
            from pymoo.operators.selection.tournament import TournamentSelection

            ld, endurance, speed, handling = PROFILE_WEIGHTS[job.algo.profile]
            algo.profile_weights = np.array([ld, endurance, speed, 0.4 * handling, 0.3 * handling, 0.3 * handling])
            algo.mating.selection = TournamentSelection(func_comp=_profile_tournament)
        _write_json(
            progress_path,
            {
                "status": "running",
                "gen": 0,
                "n_gen": job.algo.n_gen,
                "evals": 0,
                "feasible_in_pop": 0,
                "pop": pop,
                "elapsed_s": 0.0,
                "n_valid": 0,
                "n_feasible": 0,
            },
        )
        minimize(
            problem,
            algo,
            get_termination("n_gen", job.algo.n_gen),
            seed=job.algo.seed,
            callback=Progress(),
            verbose=False,
        )
        status = "stopped" if stop_path.exists() else "done"
    except (ValueError, RuntimeError, ArithmeticError, OSError, ImportError, np.linalg.LinAlgError) as e:
        status = f"error: {type(e).__name__}: {e}"
    finally:
        if pool is not None:
            pool.close()
            pool.join()

    df = pd.DataFrame(history)
    _write_csv(outdir / "history.csv", df)
    prev = json.loads(progress_path.read_text(encoding="utf-8")) if progress_path.exists() else {}
    prev.update(
        status=status,
        elapsed_s=time.time() - t_start,
        evals=state["evals"],
        n_valid=int(df["valid"].sum()) if len(df) else 0,
        n_feasible=int(df["feasible"].sum()) if len(df) else 0,
    )
    _write_json(progress_path, prev)
