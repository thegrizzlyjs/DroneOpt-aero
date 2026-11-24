"""Interface : définir le projet, lancer l'optimisation, choisir le compromis, exporter.

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from dataclasses import fields
from pathlib import Path

import numpy as np
import pandas as pd
import streamlit as st

from droneopt.config import (JobConfig, OBJECTIVES, default_vector, infer_param_mode,
                             keys_for, variables_for)
from droneopt.evaluate import CONSTRAINT_NAMES, evaluate_design
from droneopt.geometry import sections_table, wing_triangles, write_stl
from droneopt.plots import (METRIC_LABELS, metrics_table, pareto_fig,
                            planform_fig, spanwise_fig)
from droneopt.selection import PRESETS, apply_filters, pareto_front, rank_designs

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)

st.set_page_config(
    page_title="DroneOpt — Optimisation aérodynamique",
    page_icon=":material/airplanemode_active:",
    layout="wide",
    initial_sidebar_state="collapsed",
    menu_items={
        "Get help": None,
        "Report a bug": None,
        "About": None,
    },
)
st.html(
    """
    <style>
      header[data-testid="stHeader"] { background: transparent; }
      footer { visibility: hidden; height: 0; }
      [data-testid="stToolbar"] { visibility: hidden; }
      [data-testid="stDecoration"] { display: none; }
      .stTabs [role="tablist"] { gap: 0.35rem; border-bottom: 1px solid var(--border-color); }
      .stTabs [role="tab"] { padding: 0.75rem 1rem 0.65rem; }
      [data-testid="stMetric"] {
        border: 1px solid var(--border-color);
        border-radius: 10px;
        padding: 0.75rem 1rem;
      }
      [data-testid="stAppViewBlockContainer"] { max-width: 1480px; }
    </style>
    """
)

# --------------------------------------------------------------------------- #
# État
# --------------------------------------------------------------------------- #
if "job" not in st.session_state:
    st.session_state.job = JobConfig()
job: JobConfig = st.session_state.job


def number(label, obj, attr, **kw):
    """Render and bind a numeric or boolean dataclass field to Streamlit.

    Args:
        label: Interface label.
        obj: Dataclass instance containing the field.
        attr: Field name to read and update.
        **kw: Arguments passed to the Streamlit input widget.

    Returns:
        None.
    """
    assert hasattr(obj, attr)
    cur = getattr(obj, attr)
    key = kw.pop("key", f"{type(obj).__name__}.{attr}")
    if isinstance(cur, bool):
        setattr(obj, attr, st.checkbox(label, value=cur, key=key, help=kw.get("help")))
        return
    kind = int if isinstance(cur, int) else float
    kw.setdefault("step", 1 if kind is int else None)
    new = st.number_input(label, value=kind(cur), key=key,
                          format=kw.pop("format", None) if kind is float else None, **kw)
    setattr(obj, attr, kind(new))


def run_dirs() -> list[Path]:
    """List optimization-run directories in reverse-creation order.

    Returns:
        Run directories containing a job.json file.
    """
    return sorted([p for p in RUNS.iterdir() if (p / "job.json").exists()], reverse=True)


def read_progress(d: Path) -> dict | None:
    """Read a run's progress JSON if it exists and is valid.

    Args:
        d: Optimization-run directory.

    Returns:
        Parsed progress dictionary, or None for missing/invalid progress.
    """
    f = d / "progress.json"
    try:
        return json.loads(f.read_text()) if f.exists() else None
    except (json.JSONDecodeError, OSError):
        return None


@st.cache_data(show_spinner=False)
def load_history(path: str, mtime: float) -> pd.DataFrame:
    """Load and cache an optimization-history CSV by path and modification time.

    Args:
        path: History CSV path.
        mtime: File modification time used in the cache key.

    Returns:
        Parsed optimization history.
    """
    return pd.read_csv(path)


def variables_near_bounds(job: JobConfig, x: np.ndarray) -> list[tuple[str, str]]:
    """Return French variable names and the touched bound for values within 2 percent."""
    near = []
    variables = variables_for(job.param_mode)
    for v, value in zip(variables, x):
        lo, hi, _, _ = job.bounds_for(v.key)
        span = hi - lo
        if span <= 0:
            continue
        fraction = (float(value) - lo) / span
        if fraction <= 0.02:
            near.append((v.label, f"borne minimale ({lo:g} {v.unit})"))
        elif fraction >= 0.98:
            near.append((v.label, f"borne maximale ({hi:g} {v.unit})"))
    return near


st.title("Optimisation d'aile volante", icon=":material/airplanemode_active:")
st.caption("Configuration aérodynamique et structurelle · Exploration multi-objectifs · Sélection assistée")

tab_proj, tab_opt, tab_comp, tab_exp = st.tabs([
    ":material/tune: Projet",
    ":material/play_arrow: Optimisation",
    ":material/compare_arrows: Compromis",
    ":material/download: Export",
])

# --------------------------------------------------------------------------- #
# Projet
# --------------------------------------------------------------------------- #
with tab_proj:
    left, right = st.columns([1.05, 1], gap="large")

    with left:
        job.name = st.text_input("Nom du projet", job.name)
        param_mode = st.selectbox(
            "Paramétrisation géométrique",
            ["smooth", "legacy"],
            index=["smooth", "legacy"].index(job.param_mode),
            format_func=lambda mode: "Lisse (11 variables)" if mode == "smooth" else "Legacy (16 variables)",
            key="job.param_mode",
        )
        if param_mode != job.param_mode:
            job.param_mode = param_mode
            job.bounds = {}
            if param_mode == "legacy":
                job.constraints.check_directional = False
                job.constraints.check_ar = False
            else:
                job.constraints.check_directional = True
                job.constraints.check_ar = True
            st.session_state.pop("start_eval", None)
        import_file = st.file_uploader(
            "Importer une configuration JSON",
            type=["json"],
            key="import_config_file",
            help="Charge un fichier créé précédemment avec la structure job.json.",
        )
        if import_file is not None:
            if st.button(
                "Importer la configuration",
                icon=":material/upload:",
                type="secondary",
                width="stretch",
            ):
                try:
                    import_data = json.loads(import_file.getvalue().decode("utf-8"))
                    if not isinstance(import_data, dict):
                        raise ValueError("Le fichier JSON doit contenir un objet de configuration.")
                    imported_job = JobConfig.from_dict(import_data)
                    st.session_state.job = imported_job
                    job = imported_job
                    st.session_state.pop("start_eval", None)
                    st.session_state.pop("chosen", None)
                    st.success("Configuration importée.")
                    st.rerun()
                except json.JSONDecodeError as exc:
                    st.error(f"JSON invalide : {exc.msg}")
                except (UnicodeDecodeError, TypeError, ValueError) as exc:
                    st.error(f"Configuration invalide : {exc}")
        with st.expander("Masse, énergie et propulsion", expanded=True):
            c1, c2 = st.columns(2)
            with c1:
                number("Masse hors aile (kg)", job.mission, "fixed_mass_kg", min_value=0.1, step=0.05,
                       help="Batterie, moteur, avionique, charge utile, tout sauf la structure d'aile.")
                number("Énergie batterie (Wh)", job.mission, "battery_wh", min_value=1.0, step=5.0)
                number("Vitesse de croisière (m/s)", job.mission, "v_cruise", min_value=5.0, step=0.5)
                number("Altitude (m)", job.mission, "altitude_m", min_value=0.0, step=50.0)
                endurance_mode = st.selectbox(
                    "Mode de vitesse d'endurance",
                    ["fixed", "optimal"],
                    index=["fixed", "optimal"].index(job.mission.endurance_speed_mode),
                    format_func=lambda mode: "Vitesse de croisière imposée" if mode == "fixed" else "Vitesse minimisant la puissance",
                    key="mission.endurance_speed_mode",
                )
                job.mission.endurance_speed_mode = endurance_mode
            with c2:
                number("Rendement hélice × moteur × variateur", job.mission, "eta_total", min_value=0.2, max_value=0.9, step=0.01)
                number("Puissance électrique max (W)", job.mission, "p_max_elec_w", min_value=10.0, step=10.0)
                number("Consommation avionique (W)", job.mission, "p_avionics_w", min_value=0.0, step=1.0)
                number("Traînée parasite hors aile (m²)", job.mission, "extra_cda_m2", min_value=0.0, step=0.0001, format="%.4f",
                       help="Surface équivalente de traînée : fuselage-bosse, antenne, caméra.")
        with st.expander("Aérodynamique et structure"):
            c1, c2 = st.columns(2)
            with c1:
                number("Épaisseur relative du profil", job.mission, "thickness_ratio", min_value=0.06, max_value=0.20, step=0.01)
                number("CLmax du profil (bas Reynolds)", job.mission, "cl_max_section", min_value=0.4, max_value=1.8, step=0.05)
                number("Part laminaire de la couche limite", job.mission, "laminar_fraction", min_value=0.0, max_value=1.0, step=0.05)
                number("Facteur de traînée excédentaire", job.mission, "excess_drag", min_value=1.0, max_value=1.6, step=0.01)
                number("Facteur d'Oswald", job.mission, "oswald_efficiency", min_value=0.5, max_value=1.0, step=0.01)
            with c2:
                number("Facteur de charge ultime", job.mission, "ultimate_load_factor", min_value=2.0, step=0.5)
                number("Masse surfacique peau + nervures (kg/m²)", job.mission, "skin_density_kg_m2", min_value=0.05, step=0.01)
                number("Contrainte admissible des semelles (Pa)", job.mission, "cap_sigma_pa", min_value=50e6, step=50e6, format="%.0f")
                number("Majoration longerons réels / idéaux", job.mission, "spar_knockdown", min_value=1.0, step=0.25)
        with st.expander("Contraintes de conception"):
            c1, c2 = st.columns(2)
            with c1:
                number("Marge statique min (fraction CMA)", job.constraints, "sm_min", step=0.01, format="%.3f")
                number("Marge statique max (fraction CMA)", job.constraints, "sm_max", step=0.01, format="%.3f")
                number("CG min (fraction corde d'emplanture)", job.constraints, "cg_min_frac", step=0.05, format="%.2f")
                number("CG max (fraction corde d'emplanture)", job.constraints, "cg_max_frac", step=0.05, format="%.2f")
                number("Masse max (kg, 0 = aucune)", job.constraints, "mass_max_kg", min_value=0.0, step=0.1)
                number("Allongement minimal", job.constraints, "ar_min", min_value=1.0, step=0.25)
                number("Cm trim toléré", job.constraints, "cm_trim_tol", min_value=0.0, step=0.001, format="%.3f")
                number("Cn_beta minimal", job.constraints, "cnb_min", step=0.005, format="%.3f")
            with c2:
                number("Rapport V croisière / V décrochage min", job.constraints, "stall_ratio_min", step=0.05)
                number("Marge de décrochage pour vitesse d'endurance", job.constraints, "stall_margin", min_value=1.0, step=0.05)
                number("Rapport V max / V croisière min", job.constraints, "vmax_ratio_min", step=0.05)
                number("Charge alaire max (N/m²)", job.constraints, "wing_loading_max", step=5.0)
                number("Incidence de trim min (°)", job.constraints, "alpha_min_deg", step=0.5)
                number("Incidence de trim max (°)", job.constraints, "alpha_max_deg", step=0.5)
            number("Vérifier la stabilité en lacet (Cn_β)", job.constraints, "check_directional",
                   help="Ajoute un calcul VLM par design. Vérifiez la convention de signe sur un cas connu avant de l'activer.")
            number("Vérifier l'allongement minimal", job.constraints, "check_ar",
                   help="Active la contrainte d'allongement ajouté à la suite des contraintes existantes.")

        with st.expander("Bilan de masse & centrage", expanded=False):
            number(
                "Activer l'inventaire massique [HYPOTHÈSE PROVISOIRE]",
                job.mass_breakdown,
                "enabled",
                help="Les masses et positions initiales sont illustratives, pas des mesures matérielles.",
            )
            if job.mass_breakdown.enabled:
                st.warning(
                    "[HYPOTHÈSE PROVISOIRE] Renseignez des masses et positions mesurées avant "
                    "toute conclusion de faisabilité du centrage."
                )
                components = job.mass_breakdown.components()
                component_rows = [
                    {
                        "Composant": component.name,
                        "Masse (kg)": component.mass_kg,
                        "X (m)": component.x_m,
                        "Y (m)": component.y_m,
                        "Z (m)": component.z_m,
                    }
                    for component in components
                ]
                inventory = st.data_editor(
                    pd.DataFrame(component_rows),
                    hide_index=True,
                    width="stretch",
                    key="mass_breakdown_editor",
                    disabled=["Composant"],
                    column_config={
                        "Masse (kg)": st.column_config.NumberColumn(min_value=0.001, step=0.01),
                        "X (m)": st.column_config.NumberColumn(min_value=0.0, step=0.005),
                        "Y (m)": st.column_config.NumberColumn(step=0.01),
                        "Z (m)": st.column_config.NumberColumn(step=0.005),
                    },
                )
                for component, (_, row) in zip(components, inventory.iterrows()):
                    component.mass_kg = float(row["Masse (kg)"])
                    component.x_m = float(row["X (m)"])
                    component.y_m = float(row["Y (m)"])
                    component.z_m = float(row["Z (m)"])

                battery = job.mass_breakdown.battery
                st.caption("Dimensions et plage longitudinale de la batterie")
                b1, b2 = st.columns(2)
                with b1:
                    number("Longueur batterie (m)", battery, "dim_x_m", min_value=0.001,
                           step=0.005, key="battery.dim_x_m")
                    number("Largeur batterie (m)", battery, "dim_y_m", min_value=0.001,
                           step=0.005, key="battery.dim_y_m")
                    number("Épaisseur batterie (m)", battery, "dim_z_m", min_value=0.001,
                           step=0.005, key="battery.dim_z_m")
                with b2:
                    number("X minimum installable (m)", battery, "x_min_m", min_value=0.0,
                           step=0.005, key="battery.x_min_m")
                    number("X maximum installable (m)", battery, "x_max_m", min_value=0.0,
                           step=0.005, key="battery.x_max_m")

                structure_mode = st.selectbox(
                    "Modèle de masse de la structure d'aile",
                    ["estimated", "manual"],
                    index=["estimated", "manual"].index(job.mass_breakdown.structure_mode),
                    format_func=lambda value: "Estimation structurelle" if value == "estimated" else "Masse manuelle",
                    key="mass_breakdown.structure_mode",
                )
                job.mass_breakdown.structure_mode = structure_mode
                if structure_mode == "manual":
                    number("Masse de structure d'aile (kg)", job.mass_breakdown,
                           "manual_wing_structure_mass_kg", min_value=0.001, step=0.01)
                    number("X du CG structurel (m)", job.mass_breakdown,
                           "manual_wing_structure_cg_x_m", step=0.005)
                number(
                    "Contraindre l'écart entre CG physique et CG de trim",
                    job.constraints,
                    "check_physical_cg",
                    key="Constraints.check_physical_cg.inventory",
                )
                number(
                    "Tolérance d'écart (fraction CMA)",
                    job.constraints,
                    "cg_tolerance_mac",
                    min_value=0.001,
                    max_value=0.10,
                    step=0.005,
                    format="%.3f",
                    key="Constraints.cg_tolerance_mac.inventory",
                )

        with st.expander("Winglets et stabilité en lacet", expanded=False):
            number(
                "Activer les winglets",
                job.winglets,
                "enabled",
                help="Ajoute deux surfaces AeroSandbox et leur masse provisoire estimée.",
            )
            if job.winglets.enabled:
                job.winglets.height_m = st.slider(
                    "Hauteur du winglet (m)",
                    min_value=0.04,
                    max_value=0.15,
                    value=float(job.winglets.height_m),
                    step=0.005,
                    key="winglets.height_m",
                )
                job.winglets.cant_angle_deg = st.slider(
                    "Cant depuis l'horizontale (°)",
                    min_value=75.0,
                    max_value=90.0,
                    value=float(job.winglets.cant_angle_deg),
                    step=1.0,
                    key="winglets.cant_angle_deg",
                )
                job.winglets.taper_ratio = st.slider(
                    "Rapport de corde au sommet",
                    min_value=0.5,
                    max_value=1.0,
                    value=float(job.winglets.taper_ratio),
                    step=0.05,
                    key="winglets.taper_ratio",
                )
                job.winglets.toe_in_deg = st.slider(
                    "Toe-in (°)",
                    min_value=0.0,
                    max_value=10.0,
                    value=float(job.winglets.toe_in_deg),
                    step=1.0,
                    key="winglets.toe_in_deg",
                )
                st.caption(
                    f"Seuil smooth actif : Cn_beta ≥ {job.winglets.cnb_min:.3f}/rad. "
                    "Masse et dimensions des renforts : estimation provisoire."
                )

    with right:
        st.subheader("Variables de conception")
        st.caption("Réglez la plage explorée et la valeur de départ. Cochez « Figé » pour garder une variable constante.")
        rows = []
        mode_variables = variables_for(job.param_mode)
        for v in mode_variables:
            lo, hi, x0, fr = job.bounds_for(v.key)
            rows.append(dict(Variable=v.label, Unité=v.unit, Min=lo, Départ=x0, Max=hi, Figé=fr))
        edited = st.data_editor(
            pd.DataFrame(rows), hide_index=True, width="stretch", height=600,
            disabled=["Variable", "Unité"], key="var_editor",
            column_config={"Min": st.column_config.NumberColumn(format="%.3f"),
                           "Départ": st.column_config.NumberColumn(format="%.3f"),
                           "Max": st.column_config.NumberColumn(format="%.3f"),
                           "Figé": st.column_config.CheckboxColumn()})
        errors = []
        for v, (_, r) in zip(mode_variables, edited.iterrows()):
            if not (r["Min"] <= r["Départ"] <= r["Max"]):
                errors.append(f"{v.label} : le départ doit être compris entre Min et Max.")
            job.bounds[v.key] = [float(r["Min"]), float(r["Max"]), float(r["Départ"]), bool(r["Figé"])]
        for e in errors:
            st.error(e)

    st.subheader("Design de départ", icon=":material/architecture:")
    x_start = job.start()
    c1, c2 = st.columns([1, 1], gap="large")
    with c1:
        st.plotly_chart(planform_fig(x_start, param_mode=job.param_mode), width="stretch")
    with c2:
        st.write("Évaluez le design de départ avant de lancer l'optimisation : cela vérifie que le calcul fonctionne et montre quelles contraintes il viole.")
        if st.button("Évaluer le design de départ", type="primary", disabled=bool(errors)):
            with st.spinner("Calcul VLM en cours…"):
                st.session_state.start_eval = evaluate_design(x_start, job)
        r = st.session_state.get("start_eval")
        if r is not None:
            if not r["valid"]:
                st.error(f"Le calcul a échoué : {r['error'] or 'résultat non physique'}")
            else:
                (st.success if r["feasible"] else st.warning)(
                    "Le design de départ respecte toutes les contraintes." if r["feasible"]
                    else "Le design de départ viole des contraintes (normal : l'optimiseur part de là).")
                viol = [(n, g) for n, g in zip(CONSTRAINT_NAMES, r["g"]) if g > 1e-9]
                if viol:
                    st.write("Contraintes violées : " + ", ".join(n for n, _ in viol))
                a, b, c = st.columns(3)
                a.metric("Autonomie", f"{r['endurance_min']:.0f} min")
                b.metric("Marge statique", f"{r['static_margin_pct']:.1f} %")
                c.metric("Finesse", f"{r['finesse']:.1f}")
                st.dataframe(metrics_table(r, None), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
EFFORT = {
    "Aperçu (quelques minutes)": dict(pop_size=60, n_gen=40, spanwise=6, chordwise=4),
    "Standard": dict(pop_size=120, n_gen=150, spanwise=8, chordwise=6),
    "Approfondi (plusieurs heures)": dict(pop_size=200, n_gen=400, spanwise=12, chordwise=8),
}

with tab_opt:
    st.subheader("Objectifs de conception", icon=":material/tune:")
    labels = {k: v["label"] for k, v in OBJECTIVES.items()}
    chosen_obj = st.multiselect("Objectifs (de 2 à 4)", list(labels), default=job.objectives,
                                format_func=lambda k: f"{labels[k]} ({'maximiser' if OBJECTIVES[k]['maximize'] else 'minimiser'})",
                                max_selections=4)
    if len(chosen_obj) >= 2:
        job.objectives = chosen_obj
    else:
        st.info("Choisissez au moins deux objectifs : c'est ce qui crée un compromis à arbitrer.")

    c1, c2, c3 = st.columns(3)
    with c1:
        effort = st.selectbox("Niveau d'exploration", list(EFFORT), index=1)
    with c2:
        job.algo.n_workers = st.number_input("Cœurs utilisés (0 = automatique)", 0, 64, job.algo.n_workers)
    with c3:
        job.algo.time_limit_min = st.number_input("Durée max (min, 0 = aucune)", 0.0, 10000.0, job.algo.time_limit_min, step=10.0)
    e = EFFORT[effort]
    job.algo.pop_size, job.algo.n_gen = e["pop_size"], e["n_gen"]
    job.resolution.spanwise, job.resolution.chordwise = e["spanwise"], e["chordwise"]
    st.caption(f"{job.algo.pop_size} designs par génération × {job.algo.n_gen} générations = environ "
               f"{job.algo.pop_size * job.algo.n_gen:,} évaluations.".replace(",", " "))

    runs_now = run_dirs()
    active = st.session_state.get("active_run")
    ap = read_progress(RUNS / active) if active else None
    is_running = bool(ap and ap.get("status") == "running")

    b1, b2 = st.columns([1, 1])
    if b1.button("Lancer l'optimisation", type="primary", disabled=is_running or bool(errors) or len(job.objectives) < 2):
        run_id = time.strftime("%Y%m%d-%H%M%S") + "-" + "".join(ch for ch in job.name.lower() if ch.isalnum())[:20]
        d = RUNS / run_id
        d.mkdir(parents=True)
        job.to_json(str(d / "job.json"))
        env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1", PYTHONPATH=str(ROOT))
        log = open(d / "log.txt", "w")
        subprocess.Popen([sys.executable, "-m", "droneopt.run", str(d / "job.json"), str(d)],
                         cwd=str(ROOT), env=env, stdout=log, stderr=subprocess.STDOUT, start_new_session=True)
        st.session_state.active_run = run_id
        st.rerun()
    if b2.button("Arrêter proprement", disabled=not is_running):
        (RUNS / active / "STOP").write_text("stop")
        st.toast("Arrêt demandé : la génération en cours se termine avant la sauvegarde.")

    @st.fragment(run_every=2)
    def progress_panel():
        """Render live progress and completion status for the active run."""
        active = st.session_state.get("active_run")
        if not active:
            st.info("Aucun calcul en cours. Réglez le projet puis lancez l'optimisation : le calcul tourne en arrière-plan, "
                    "vous pouvez fermer l'onglet et revenir.")
            return
        p = read_progress(RUNS / active)
        if p is None:
            st.write("Démarrage du calcul…")
            log = RUNS / active / "log.txt"
            if log.exists() and log.read_text().strip():
                st.code(log.read_text()[-1500:])
            return
        frac = min(1.0, p["gen"] / max(1, p["n_gen"]))
        st.progress(frac, text=f"Génération {p['gen']} sur {p['n_gen']}")
        a, b, c, d_ = st.columns(4)
        a.metric("Évaluations", f"{p['evals']:,}".replace(",", " "))
        b.metric("Designs valides", f"{p.get('n_valid', 0):,}".replace(",", " "))
        c.metric("Designs faisables", f"{p.get('n_feasible', 0):,}".replace(",", " "))
        d_.metric("Temps écoulé", f"{p['elapsed_s'] / 60:.1f} min")
        status = p["status"]
        if status.startswith("error"):
            detail = status.split(":", 1)[1].strip() if ":" in status else status
            st.error(f"Erreur du calcul : {detail}")
            log = RUNS / active / "log.txt"
            if log.exists():
                st.code(log.read_text()[-2000:])
        elif status == "done":
            st.success("Optimisation terminée. Ouvrez l'onglet « Compromis ».")
        elif status == "stopped":
            st.warning("Calcul arrêté. Les résultats déjà obtenus sont disponibles dans « Compromis ».")
        elif p.get("n_feasible", 0) == 0 and p["gen"] >= 10:
            st.warning("Aucun design faisable pour l'instant. Si cela dure, assouplissez les contraintes ou élargissez les bornes.")

    progress_panel()

    if runs_now:
        with st.expander("Calculs précédents"):
            for d in runs_now:
                p = read_progress(d) or {}
                st.write(f"**{d.name}** : {p.get('status', '?')}, {p.get('evals', 0)} évaluations, "
                         f"{p.get('n_feasible', 0)} faisables")

# --------------------------------------------------------------------------- #
# Compromis
# --------------------------------------------------------------------------- #
with tab_comp:
    runs = [d for d in run_dirs() if (d / "history.csv").exists()]
    if not runs:
        st.info("Aucun résultat pour l'instant. Lancez une optimisation dans l'onglet « Optimisation ».")
    else:
        default_idx = 0
        if st.session_state.get("active_run") in [d.name for d in runs]:
            default_idx = [d.name for d in runs].index(st.session_state.active_run)
        run = runs[st.selectbox("Calcul", range(len(runs)), index=default_idx, format_func=lambda i: runs[i].name)]
        rjob = JobConfig.from_json(str(run / "job.json"))
        hist = load_history(str(run / "history.csv"), (run / "history.csv").stat().st_mtime)
        objs = rjob.objectives
        history_param_mode = infer_param_mode(hist.columns, rjob.param_mode)
        if history_param_mode != rjob.param_mode:
            rjob.param_mode = history_param_mode
        run_var_keys = keys_for(history_param_mode)
        base_row = hist.iloc[0].to_dict() if len(hist) else None
        base_x = (
            np.array([base_row[k] for k in run_var_keys])
            if base_row and all(k in base_row for k in run_var_keys)
            else None
        )

        feasible = hist[hist["feasible"]]
        if feasible.empty:
            st.warning("Aucun design faisable dans ce calcul. Assouplissez les contraintes (marge statique, plage de CG, "
                       "rapport de décrochage) ou élargissez les bornes, puis relancez.")
            if "gmax" in hist and len(hist):
                st.write("Contrainte la plus proche d'être satisfaite parmi les designs valides :")
                valid = hist[hist["valid"]]
                if len(valid):
                    best = valid.sort_values("gmax").iloc[0]
                    st.dataframe(pd.DataFrame(dict(Grandeur=["Dépassement normalisé du pire critère"], Valeur=[round(best["gmax"], 3)])),
                                 hide_index=True)
                errs = hist[~hist["valid"]]["error"].dropna().value_counts().head(3)
                if len(errs):
                    st.write("Erreurs les plus fréquentes :")
                    st.code("\n".join(f"{n} × {e}" for e, n in errs.items()))
        else:
            front = pareto_front(hist, objs)

            st.subheader("Vos priorités")
            pc = st.columns(len(PRESETS) + 1)
            for i, name in enumerate(PRESETS):
                if pc[i].button(name, width="stretch"):
                    for k in objs:
                        st.session_state[f"w_{k}"] = float(PRESETS[name][k])
            sc = st.columns(len(objs))
            weights = {}
            for col, k in zip(sc, objs):
                extra = {} if f"w_{k}" in st.session_state else {"value": 5.0}
                weights[k] = col.slider(OBJECTIVES[k]["label"], 0.0, 10.0, step=0.5, key=f"w_{k}", **extra)
            method = st.radio("Méthode de choix", ["tchebycheff", "somme"], horizontal=True,
                              format_func=lambda m: "Équilibre optimal" if m == "tchebycheff" else "Somme pondérée")

            with st.expander("Limites de mission (facultatif)"):
                lim = {}
                cols = st.columns(3)
                pick = ["endurance_min", "vstall_ms", "vmax_ms", "mass_kg", "span_m", "static_margin_pct"]
                for i, key in enumerate(pick):
                    lab, unit, _ = METRIC_LABELS.get(key, (key, "", 2))
                    lo_all, hi_all = float(front[key].min()), float(front[key].max())
                    if hi_all - lo_all < 1e-9:
                        continue
                    r_ = cols[i % 3].slider(f"{lab} ({unit})" if unit else lab, lo_all, hi_all, (lo_all, hi_all), key=f"lim_{key}")
                    lim[key] = r_
                sel = apply_filters(front, lim)

            if sel.empty:
                st.warning("Aucun design du front ne respecte ces limites. Élargissez-les.")
            else:
                ranked = rank_designs(sel, objs, weights, method)
                best = ranked.iloc[0].to_dict()
                st.session_state.chosen = dict(best=best, run=run.name, x=[best[k] for k in run_var_keys], job=rjob.to_dict())

                st.subheader("Design recommandé")
                m1, m2, m3, m4 = st.columns(4)
                m1.metric("Autonomie", f"{best['endurance_min']:.0f} min",
                          f"{(best['endurance_min'] / base_row['endurance_min'] - 1) * 100:+.0f} % vs départ" if base_row and base_row.get("valid") else None)
                m2.metric("Marge statique", f"{best['static_margin_pct']:.1f} %")
                m3.metric("V décrochage / V max", f"{best['vstall_ms']:.1f} / {best['vmax_ms']:.0f} m/s")
                m4.metric("Masse · envergure", f"{best['mass_kg']:.2f} kg · {best['span_m']:.2f} m")

                recomputed = evaluate_design(
                    np.array(st.session_state.chosen["x"], dtype=float),
                    rjob,
                )
                n1, n2, n3, n4, n5 = st.columns(5)
                n1.metric("CL de croisière", f"{best['CL_cruise']:.3f}")
                cl_ratio = recomputed.get("cl_ratio_max_cruise", np.nan)
                n2.metric(
                    "cl/clmax maximal",
                    f"{cl_ratio:.3f}" if np.isfinite(cl_ratio) else "Non calculable",
                )
                cnb = recomputed.get("cnb", np.nan)
                n3.metric("Cn_beta", f"{cnb:.3f}" if np.isfinite(cnb) else "Non calculable")
                cm_trim = recomputed.get("cm_trim", np.nan)
                n4.metric("Cm trim", f"{cm_trim:.4f}" if np.isfinite(cm_trim) else "Non calculable")
                n5.metric("Allongement", f"{recomputed.get('aspect_ratio', best['aspect_ratio']):.1f}")

                if recomputed.get("warnings"):
                    for warning in recomputed["warnings"]:
                        st.warning(warning)
                if rjob.mass_breakdown.enabled:
                    with st.container(border=True):
                        st.subheader("Bilan de masse & centrage")
                        st.warning(
                            "[HYPOTHÈSE PROVISOIRE] Ce bilan ne valide pas la possibilité "
                            "d'installer réellement les composants dans l'aile."
                        )
                        cg1, cg2, cg3 = st.columns(3)
                        cg1.metric("CG requis par le trim", f"{recomputed['x_cg_m']:.3f} m")
                        cg2.metric(
                            "CG physique estimé",
                            f"{recomputed['physical_cg_x_m']:.3f} m",
                        )
                        cg3.metric("Écart au trim", f"{recomputed['cg_error_mac']:.1%} CMA")
                        if recomputed["battery_position_feasible"]:
                            st.success("La position batterie respecte la plage longitudinale déclarée.")
                        else:
                            st.warning("La batterie est hors de sa plage longitudinale déclarée.")
                        component_rows = [
                            {
                                "Composant": component.name,
                                "Masse (kg)": component.mass_kg,
                                "X (m)": component.x_m,
                                "Y (m)": component.y_m,
                                "Z (m)": component.z_m,
                            }
                            for component in rjob.mass_breakdown.components()
                        ]
                        if rjob.winglets.enabled:
                            component_rows.append({
                                "Composant": "Winglets (estimation provisoire)",
                                "Masse (kg)": recomputed["winglet_mass_kg"],
                                "X (m)": np.nan,
                                "Y (m)": 0.0,
                                "Z (m)": np.nan,
                            })
                        st.dataframe(
                            pd.DataFrame(component_rows),
                            hide_index=True,
                            width="stretch",
                        )
                if rjob.winglets.enabled:
                    st.caption(
                        f"Winglets : {rjob.winglets.height_m:.3f} m de haut, "
                        f"toe-in={rjob.winglets.toe_in_deg:.1f}°, "
                        f"Cn_beta={recomputed['cnb']:.4f}/rad, "
                        f"masse estimée={recomputed['winglet_mass_kg']:.3f} kg "
                        "[HYPOTHÈSE PROVISOIRE]."
                    )

                near = variables_near_bounds(rjob, np.array(st.session_state.chosen["x"], dtype=float))
                if near:
                    st.warning(
                        "Variables proches d'une borne (moins de 2 % de la plage) : "
                        + ", ".join(f"{name} — {bound}" for name, bound in near)
                    )

                active = [
                    name for name, g in zip(CONSTRAINT_NAMES, recomputed["g"])
                    if np.isfinite(g) and abs(float(g)) < 0.02
                ]
                if active:
                    st.info("Contraintes actives (écart normalisé inférieur à 2 %) : " + ", ".join(active))

                if (base_row and base_row.get("valid")
                        and best["endurance_min"] < base_row["endurance_min"]):
                    st.warning(
                        "dégrade l'autonomie par rapport au départ, compromis choisi par les poids"
                    )

                g1, g2 = st.columns([1.1, 1], gap="large")
                with g1:
                    st.plotly_chart(planform_fig(np.array(st.session_state.chosen["x"]), best,
                                                 base_x if base_row and base_row.get("valid") else None,
                                                 rjob.param_mode),
                                    width="stretch")
                with g2:
                    st.plotly_chart(spanwise_fig(np.array(st.session_state.chosen["x"]), rjob, best["CL_cruise"]),
                                    width="stretch")

                with st.expander("Toutes les grandeurs et l'écart avec le design de départ"):
                    st.dataframe(metrics_table(best, base_row if base_row and base_row.get("valid") else None),
                                 hide_index=True, width="stretch")

                st.subheader("Le front des compromis")
                st.caption(f"{len(front)} designs non dominés sur {len(feasible)} designs faisables. "
                           "Chaque point est un compromis : en améliorer un critère dégrade au moins un autre.")
                axes = [OBJECTIVES[k]["metric"] for k in objs]
                ax_opts = list(METRIC_LABELS)
                c1, c2, c3 = st.columns(3)
                xcol = c1.selectbox("Axe horizontal", ax_opts, index=ax_opts.index(axes[0]), format_func=lambda k: METRIC_LABELS[k][0])
                ycol = c2.selectbox("Axe vertical", ax_opts, index=ax_opts.index(axes[1]), format_func=lambda k: METRIC_LABELS[k][0])
                ccol = c3.selectbox("Couleur", ax_opts, index=ax_opts.index(axes[min(2, len(axes) - 1)]), format_func=lambda k: METRIC_LABELS[k][0])
                st.plotly_chart(pareto_fig(sel, xcol, ycol, ccol, best, feasible.sample(min(1500, len(feasible)), random_state=0)),
                                width="stretch")

                st.subheader("Les cinq meilleurs compromis pour vos priorités")
                top = ranked.head(5)
                show = ["rang"] + [OBJECTIVES[k]["metric"] for k in objs] + ["mass_kg", "span_m", "area_m2", "aspect_ratio"]
                show = list(dict.fromkeys(show))
                st.dataframe(top[show].rename(columns={k: METRIC_LABELS[k][0] if k in METRIC_LABELS else k for k in show}).round(2),
                             hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
with tab_exp:
    ch = st.session_state.get("chosen")
    if not ch:
        st.info("Choisissez d'abord un design dans l'onglet « Compromis ».")
    else:
        x = np.array(ch["x"])
        rjob = JobConfig.from_dict(ch["job"])
        best = ch["best"]
        st.subheader(f"Design retenu ({ch['run']})")
        st.write("Exportez la géométrie pour la CAO ou l'impression 3D, puis validez par CFD ou en soufflerie avant de construire.")

        design_json = json.dumps(dict(
            variables={k: float(v) for k, v in zip(keys_for(rjob.param_mode), x)},
            metriques={k: (None if (isinstance(v, float) and not np.isfinite(v)) else v)
                       for k, v in best.items() if k in METRIC_LABELS or k in ("static_margin_pct", "x_cg_m", "x_np_m")},
            mission=rjob.mission.__dict__, contraintes=rjob.constraints.__dict__,
        ), indent=2, ensure_ascii=False, default=float)
        secs = pd.DataFrame(sections_table(x, rjob.mission, rjob.param_mode))

        c1, c2, c3 = st.columns(3)
        c1.download_button("Design complet (JSON)", design_json, file_name="design.json", mime="application/json", width="stretch")
        c2.download_button("Sections pour la CAO (CSV)", secs.to_csv(index=False), file_name="sections.csv", mime="text/csv", width="stretch")
        stl_path = ROOT / "runs" / ch["run"] / "aile.stl"
        write_stl(str(stl_path), wing_triangles(x, rjob.mission, param_mode=rjob.param_mode))
        c3.download_button("Maillage de l'aile (STL, mm)", stl_path.read_bytes(), file_name="aile.stl",
                           mime="model/stl", width="stretch")

        st.dataframe(secs.round(4), hide_index=True, width="stretch")
        st.warning("Le STL est la peau extérieure sans structure interne, avec le profil paramétrique (épaisseur NACA 4 chiffres, "
                   "cambrure et réflexe). Placez le CG à la position indiquée : "
                   f"x = {best['x_cg_m'] * 1000:.0f} mm derrière le bord d'attaque de l'emplanture.")
