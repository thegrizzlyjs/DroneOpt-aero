"""Graphiques Plotly de l'interface."""
from __future__ import annotations

import numpy as np
import pandas as pd
import plotly.graph_objects as go

from .config import OBJECTIVES, VAR_KEYS, decode, planform, JobConfig
from .aero import stall_estimate, spanwise_cl

INK = "#16202A"
BLUE = "#2540D9"
TEAL = "#0E8F7E"
GREY = "#9AA7B4"
GRID = "#DCE2E8"

METRIC_LABELS: dict[str, tuple[str, str, int]] = {
    "mass_kg": ("Masse totale", "kg", 3),
    "struct_mass_kg": ("Masse de l'aile", "kg", 3),
    "area_m2": ("Surface", "m²", 3),
    "aspect_ratio": ("Allongement", "", 1),
    "wing_loading_Npm2": ("Charge alaire", "N/m²", 1),
    "CL_cruise": ("CL de croisière", "", 3),
    "alpha_trim_deg": ("Incidence de trim", "°", 2),
    "finesse": ("Finesse L/D", "", 1),
    "oswald": ("Facteur d'Oswald", "", 2),
    "power_W": ("Puissance électrique en croisière", "W", 1),
    "endurance_min": ("Autonomie", "min", 0),
    "vmax_ms": ("Vitesse maximale", "m/s", 1),
    "vstall_ms": ("Vitesse de décrochage", "m/s", 1),
    "CLmax_wing": ("CLmax de l'aile (estimé)", "", 2),
    "static_margin_pct": ("Marge statique", "% CMA", 1),
    "x_cg_frac_root": ("Position du CG / corde d'emplanture", "", 2),
}


def _layout(fig, h=420, **kw):
    """Apply the shared Plotly layout and axis styling.

    Args:
        fig: Plotly figure to update.
        h: Figure height in pixels.
        **kw: Additional layout keyword arguments.

    Returns:
        The updated Plotly figure.
    """
    fig.update_layout(
        height=h, margin=dict(l=10, r=10, t=30, b=10), paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="rgba(0,0,0,0)", font=dict(color=INK, size=13), **kw)
    fig.update_xaxes(gridcolor=GRID, zeroline=False)
    fig.update_yaxes(gridcolor=GRID, zeroline=False)
    return fig


def _outline(p: dict):
    """Build mirrored leading- and trailing-edge coordinates for a planform.

    Args:
        p: Planform dictionary.

    Returns:
        Spanwise, leading-edge, and trailing-edge coordinate arrays.
    """
    y = np.concatenate([-p["y"][::-1], p["y"][1:]])
    le = np.concatenate([p["x_le"][::-1], p["x_le"][1:]])
    te = le + np.concatenate([p["c"][::-1], p["c"][1:]])
    return y, le, te


def planform_fig(x, row: dict | None = None, baseline_x=None) -> go.Figure:
    """Create a planform plot with optional CG and neutral-point markers.

    Args:
        x: 16-variable design vector.
        row: Optional evaluated metric row.
        baseline_x: Optional baseline design vector for comparison.

    Returns:
        A Plotly planform figure.
    """
    d = decode(x)
    p = planform(d)
    y, le, te = _outline(p)
    fig = go.Figure()
    if baseline_x is not None:
        pb = planform(decode(baseline_x))
        yb, leb, teb = _outline(pb)
        fig.add_trace(go.Scatter(x=np.r_[yb, yb[::-1], yb[0]], y=np.r_[leb, teb[::-1], leb[0]],
                                 mode="lines", line=dict(color=GREY, width=1.5, dash="dash"),
                                 name="Départ", hoverinfo="skip"))
    fig.add_trace(go.Scatter(x=np.r_[y, y[::-1], y[0]], y=np.r_[le, te[::-1], le[0]], mode="lines",
                             fill="toself", fillcolor="rgba(37,64,217,0.12)",
                             line=dict(color=BLUE, width=2.5), name="Aile", hoverinfo="skip"))
    if row is not None and np.isfinite(row.get("x_cg_m", np.nan)):
        fig.add_trace(go.Scatter(x=[0], y=[row["x_cg_m"]], mode="markers", name="CG",
                                 marker=dict(color=TEAL, size=13, symbol="circle")))
        fig.add_trace(go.Scatter(x=[0], y=[row["x_np_m"]], mode="markers", name="Point neutre",
                                 marker=dict(color=INK, size=12, symbol="diamond-open", line=dict(width=2))))
    fig.update_yaxes(autorange="reversed", scaleanchor="x", title="Position longitudinale (m), nez en haut")
    fig.update_xaxes(title="Envergure (m)")
    return _layout(fig, 380, legend=dict(orientation="h", y=-0.2))


def spanwise_fig(x, job: JobConfig, cl_cruise: float) -> go.Figure:
    """Create a spanwise local-lift and stall-limit plot.

    Args:
        x: 16-variable design vector.
        job: Job configuration.
        cl_cruise: Cruise lift coefficient.

    Returns:
        A Plotly spanwise-lift figure.
    """
    d = decode(x)
    p = planform(d)
    st = stall_estimate(d, p, job.mission)
    cl = spanwise_cl(st, cl_cruise)
    fig = go.Figure()
    fig.add_trace(go.Scatter(x=st["y"], y=cl, name="cl local en croisière", line=dict(color=BLUE, width=2.5)))
    fig.add_trace(go.Scatter(x=st["y"], y=st["clmax_loc"], name="cl max du profil (selon Reynolds)",
                             line=dict(color=GREY, dash="dash", width=2)))
    fig.update_xaxes(title="Station d'envergure (m)")
    fig.update_yaxes(title="Coefficient de portance local")
    return _layout(fig, 300, legend=dict(orientation="h", y=-0.3))


def pareto_fig(df: pd.DataFrame, xcol: str, ycol: str, ccol: str, chosen: dict | None, others=None) -> go.Figure:
    """Create a Pareto scatter plot from selected metric columns.

    Args:
        df: Pareto-front dataframe.
        xcol: Metric column for the x-axis.
        ycol: Metric column for the y-axis.
        ccol: Metric column used for marker color.
        chosen: Optional selected design row.
        others: Optional non-Pareto feasible designs.

    Returns:
        A Plotly Pareto figure.
    """
    fig = go.Figure()
    if others is not None and len(others):
        fig.add_trace(go.Scatter(x=others[xcol], y=others[ycol], mode="markers", name="Designs faisables",
                                 marker=dict(size=4, color="rgba(154,167,180,0.35)"), hoverinfo="skip"))
    fig.add_trace(go.Scatter(
        x=df[xcol], y=df[ycol], mode="markers", name="Front de Pareto",
        marker=dict(size=8, color=df[ccol], colorscale="Blues", showscale=True,
                    colorbar=dict(title=METRIC_LABELS.get(ccol, (ccol,))[0], thickness=12),
                    line=dict(width=0.5, color=INK)),
        customdata=np.arange(len(df)),
        hovertemplate=f"{xcol}=%{{x:.2f}}<br>{ycol}=%{{y:.2f}}<extra></extra>"))
    if chosen is not None:
        fig.add_trace(go.Scatter(x=[chosen[xcol]], y=[chosen[ycol]], mode="markers", name="Compromis retenu",
                                 marker=dict(size=17, color=TEAL, symbol="star", line=dict(width=1.5, color=INK))))
    fig.update_xaxes(title=_axis_title(xcol))
    fig.update_yaxes(title=_axis_title(ycol))
    return _layout(fig, 440, legend=dict(orientation="h", y=-0.18))


def _axis_title(col: str) -> str:
    """Format a metric column name with its interface label and unit.

    Args:
        col: Metric column identifier.

    Returns:
        Human-readable axis title.
    """
    lab = METRIC_LABELS.get(col)
    return f"{lab[0]} ({lab[1]})" if lab and lab[1] else (lab[0] if lab else col)


def parallel_fig(df: pd.DataFrame, objectives: list[str], chosen: dict | None) -> go.Figure:
    """Create a parallel-coordinate plot for selected objectives.

    Args:
        df: Design dataframe.
        objectives: Objective identifiers to display.
        chosen: Currently selected design, when available.

    Returns:
        A Plotly parallel-coordinate figure.
    """
    dims = []
    for k in objectives:
        o = OBJECTIVES[k]
        col = df[o["metric"]]
        dims.append(dict(label=f"{o['label']} ({o['unit']})" if o["unit"] else o["label"],
                         values=col, range=[col.min(), col.max()]))
    color = df["score"] if "score" in df else np.zeros(len(df))
    fig = go.Figure(go.Parcoords(line=dict(color=color, colorscale=[[0, BLUE], [1, "#D6DCE3"]], showscale=False),
                                 dimensions=dims))
    return _layout(fig, 360)


def metrics_table(row: dict, base: dict | None) -> pd.DataFrame:
    """Format selected metrics and optional baseline-relative changes.

    Args:
        row: Evaluated design metrics.
        base: Optional baseline metric dictionary.

    Returns:
        A dataframe suitable for the Streamlit metrics table.
    """
    rows = []
    for k, (lab, unit, nd) in METRIC_LABELS.items():
        v = row.get(k, np.nan)
        r = {"Grandeur": lab, "Unité": unit, "Valeur": round(float(v), nd) if np.isfinite(v) else None}
        if base is not None:
            b = base.get(k, np.nan)
            r["Départ"] = round(float(b), nd) if np.isfinite(b) else None
            r["Écart"] = f"{(v - b) / abs(b) * 100:+.1f} %" if np.isfinite(b) and b != 0 and np.isfinite(v) else ""
        rows.append(r)
    return pd.DataFrame(rows)
