"""Front de Pareto, filtres de mission et choix d'un compromis selon les préférences."""
from __future__ import annotations

import numpy as np
import pandas as pd

from .config import OBJECTIVES


def pareto_mask(F: np.ndarray, chunk: int = 256) -> np.ndarray:
    """Masque des points non dominés (minimisation de toutes les colonnes de F)."""
    F = np.asarray(F, dtype=float)
    n = len(F)
    keep = np.ones(n, dtype=bool)
    for s in range(0, n, chunk):
        blk = F[s:s + chunk]
        le = (F[None, :, :] <= blk[:, None, :]).all(axis=2)
        lt = (F[None, :, :] < blk[:, None, :]).any(axis=2)
        keep[s:s + chunk] = ~(le & lt).any(axis=1)
    return keep


def objective_frame(df: pd.DataFrame, objectives: list[str]) -> np.ndarray:
    """Colonnes de df -> matrice F en minimisation."""
    cols = []
    for k in objectives:
        o = OBJECTIVES[k]
        v = df[o["metric"]].to_numpy(dtype=float)
        cols.append(-v if o["maximize"] else v)
    return np.column_stack(cols)


def pareto_front(df: pd.DataFrame, objectives: list[str]) -> pd.DataFrame:
    """Sous-ensemble Pareto des designs faisables, sans doublons."""
    d = df[df["feasible"]].copy()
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
            m &= (df[col] >= lo) & (df[col] <= hi)
    return df[m].reset_index(drop=True)


def goodness(df: pd.DataFrame, objectives: list[str]) -> np.ndarray:
    """Chaque objectif ramené à [0, 1] (1 = meilleur point du front) pour comparer des unités différentes."""
    F = objective_frame(df, objectives)
    lo, hi = F.min(axis=0), F.max(axis=0)
    span = np.where(hi - lo > 1e-12, hi - lo, 1.0)
    return 1.0 - (F - lo) / span


def rank_designs(df: pd.DataFrame, objectives: list[str], weights: dict[str, float],
                 method: str = "tchebycheff", rho: float = 0.05) -> pd.DataFrame:
    """Classe les designs. Retourne df trié avec les colonnes 'score' (0 = idéal, 1 = pire) et 'rang'.

    - tchebycheff : minimise le plus gros écart pondéré à l'idéal (atteint aussi les points
      des zones non convexes du front) + petit terme linéaire de départage.
    - somme : somme pondérée classique.
    """
    if df.empty:
        return df.assign(score=[], rang=[])
    w = np.array([max(float(weights.get(k, 0.0)), 0.0) for k in objectives])
    if w.sum() <= 0:
        w = np.ones_like(w)
    w = w / w.sum()
    gap = 1.0 - goodness(df, objectives)
    if method == "somme":
        score = (gap * w).sum(axis=1)
    else:
        wt = w * len(w)
        score = (wt * gap).max(axis=1) + rho * (wt * gap).sum(axis=1) / len(w)
    out = df.assign(score=score).sort_values("score").reset_index(drop=True)
    out["rang"] = np.arange(1, len(out) + 1)
    return out


PRESETS: dict[str, dict[str, float]] = {
    "Équilibré": dict(endurance=1, finesse=1, stability=1, vmax=1, vstall=1, mass=1),
    "Endurance": dict(endurance=5, finesse=4, stability=1, vmax=0.5, vstall=1, mass=2),
    "Vitesse": dict(endurance=0.5, finesse=1, stability=1, vmax=5, vstall=0.5, mass=1),
    "Docile (pilotage facile)": dict(endurance=1, finesse=1, stability=5, vmax=0.5, vstall=5, mass=1),
}
