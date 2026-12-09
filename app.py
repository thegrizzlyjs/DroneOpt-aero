"""Interface : définir le projet, lancer l'optimisation, choisir le compromis, exporter.

Lancement :  streamlit run app.py
"""
from __future__ import annotations

import math
from pathlib import Path

import pandas as pd
import streamlit as st

from droneopt.config import EFFORT_PRESETS, OBJECTIVES, JobConfig
from droneopt.plots import (
    METRIC_LABELS,
    metrics_table,
    pareto_fig,
    planform_fig,
    spanwise_fig,
)
from droneopt.selection import PRESETS
from droneopt.service import (
    DEFAULT_HARDWARE_CONFIG_NAME,
    DEFAULT_SAMPLE_VTU_REL,
    apply_bounds_rows,
    apply_mass_inventory_rows,
    bounds_table_rows,
    build_viewer_3d_options,
    default_batch_cfd_options,
    ensure_battery_bay,
    evaluate_start_design,
    export_hardware_config_json,
    get_cfd_simulation_results,
    get_cfd_simulation_status,
    get_runtime_environment_summary,
    import_hardware_config_bytes,
    import_job_config_bytes,
    launch_cfd_simulation,
    launch_optimization_run,
    list_available_cfd_results,
    list_completed_runs,
    list_run_dirs,
    load_cfd_batch_summary,
    load_hardware_config_file,
    load_run_analysis,
    open_native_cfd_viewer,
    parse_progress_metrics,
    prepare_3d_viewer_context,
    prepare_export_bundle,
    read_progress,
    read_run_log_tail,
    request_stop_run,
    resolve_compromise_selection,
    run_pareto_cfd_batch,
    save_hardware_config_file,
    select_compromise,
    stop_cfd_simulation,
    validate_battery_envelope,
)

ROOT = Path(__file__).parent
RUNS = ROOT / "runs"
RUNS.mkdir(exist_ok=True)
CFD_CASES = ROOT / "cfd_cases"

st.set_page_config(
    page_title="DroneOpt — Optimisation aérodynamique",
    page_icon=":material/airplanemode_active:",
    layout="wide",
    initial_sidebar_state="auto",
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
    """Render and bind a numeric or boolean dataclass field to Streamlit."""
    assert hasattr(obj, attr)
    cur = getattr(obj, attr)
    key = kw.pop("key", f"{type(obj).__name__}.{attr}")
    if isinstance(cur, bool):
        setattr(obj, attr, st.checkbox(label, value=cur, key=key, help=kw.get("help")))
        return
    kind = int if isinstance(cur, int) else float
    kw.setdefault("step", 1 if kind is int else None)
    new = st.number_input(
        label,
        value=kind(cur),
        key=key,
        format=kw.pop("format", None) if kind is float else None,
        **kw,
    )
    setattr(obj, attr, kind(new))


def _reset_hardware_widget_state() -> None:
    """Clear cached Streamlit widget keys so reloaded hardware values appear immediately."""
    for key in (
        "MassBreakdown.enabled",
        "mass_breakdown_editor",
        "battery.dim_x_m",
        "battery.dim_y_m",
        "battery.dim_z_m",
        "battery.x_min_m",
        "battery.x_max_m",
        "bay.x_min_m",
        "bay.x_max_m",
        "bay.width_m",
        "bay.height_m",
        "mass_breakdown.structure_mode",
        "MassBreakdown.manual_wing_structure_mass_kg",
        "MassBreakdown.manual_wing_structure_cg_x_m",
        "Constraints.cg_tolerance_mac.inventory",
    ):
        st.session_state.pop(key, None)


def _reset_fins_widget_state() -> None:
    """Clear cached Streamlit widget keys for vertical fins on configuration import."""
    for key in (
        "fins.mode",
        "fins.height_m",
        "fins.root_chord_m",
        "fins.sweep_deg",
        "fins.span_fraction_pct",
        "fins.optimize_fins",
    ):
        st.session_state.pop(key, None)


@st.cache_data(show_spinner=False)
def load_history(path: str, mtime: float) -> pd.DataFrame:
    """Load and cache an optimization-history CSV by path and modification time."""
    return pd.read_csv(path, low_memory=False)


with st.sidebar:
    st.subheader("Affichage 3D", icon=":material/view_in_ar:")
    viewer_wireframe = st.toggle(
        "Affichage fil de fer (Wireframe)",
        value=False,
        key="viewer3d.wireframe",
        help="Bascule entre surface ombrée et fil de fer.",
    )
    viewer_axes = st.toggle(
        "Axes de référence (X, Y, Z)",
        value=True,
        key="viewer3d.show_axes",
    )
    viewer_cg = st.toggle(
        "Centre de gravité (X_cg)",
        value=True,
        key="viewer3d.show_cg",
    )
    viewer_np = st.toggle(
        "Point neutre (X_np)",
        value=True,
        key="viewer3d.show_np",
    )
    viewer_te_pct = st.slider(
        "Épaisseur min. bord de fuite (% corde)",
        min_value=0.1,
        max_value=1.0,
        value=0.2,
        step=0.1,
        key="viewer3d.te_pct",
    )
    st.divider()
    st.caption("Post-traitement CFD (VTK / VTU)")
    viewer_show_cp = st.toggle(
        "Cartographie Cp sur la peau",
        value=False,
        key="viewer3d.show_cp",
    )
    viewer_scalar_field = st.selectbox(
        "Champ scalaire affiché",
        ["Cp", "p", "Mach", "U_mag"],
        index=0,
        format_func=lambda f: {
            "Cp": "Coefficient de pression (Cp)",
            "p": "Pression statique (p, Pa)",
            "Mach": "Nombre de Mach (M)",
            "U_mag": "Norme de vitesse (|U|, m/s)",
        }[f],
        key="viewer3d.scalar_field",
        disabled=not viewer_show_cp,
    )
    viewer_cmap = st.selectbox(
        "Palette aérodynamique",
        ["coolwarm", "jet", "turbo", "viridis"],
        index=0,
        key="viewer3d.cmap",
    )
    viewer_show_grid = st.toggle(
        "Grille de référence 3D",
        value=True,
        key="viewer3d.show_grid",
    )
    viewer_show_streamlines = st.toggle(
        "Lignes de courant 3D (Streamlines)",
        value=False,
        key="viewer3d.show_streamlines",
    )
    viewer_show_friction = st.toggle(
        "Vecteurs de frottement pariétal",
        value=False,
        key="viewer3d.show_friction",
    )

st.title("Optimisation d'aile volante", icon=":material/airplanemode_active:")
st.caption("Configuration aérodynamique et structurelle · Exploration multi-objectifs · Sélection assistée")

tab_proj, tab_opt, tab_comp, tab_3d, tab_exp = st.tabs([
    ":material/tune: Projet",
    ":material/play_arrow: Optimisation",
    ":material/compare_arrows: Compromis",
    ":material/view_in_ar: Modèle 3D & CAO",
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
            job.set_param_mode(param_mode)
            st.session_state.pop("start_eval", None)

        import_file = st.file_uploader(
            "Importer une configuration JSON",
            type=["json"],
            key="import_config_file",
            help="Charge un fichier créé précédemment avec la structure job.json.",
        )
        if import_file is not None and st.button(
            "Importer la configuration",
            icon=":material/upload:",
            type="secondary",
            width="stretch",
        ):
            try:
                imported_job = import_job_config_bytes(import_file.getvalue())
                st.session_state.job = imported_job
                job = imported_job
                _reset_hardware_widget_state()
                _reset_fins_widget_state()
                st.session_state.pop("start_eval", None)
                st.session_state.pop("chosen", None)
                st.success("Configuration importée.")
                st.rerun()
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
            env_err: str | None = None
            hw_path = ROOT / DEFAULT_HARDWARE_CONFIG_NAME
            hw_c1, hw_c2 = st.columns(2)
            with hw_c1:
                if hw_path.exists() and st.button(
                    f"Charger {DEFAULT_HARDWARE_CONFIG_NAME}",
                    icon=":material/inventory_2:",
                    type="secondary",
                    width="stretch",
                    key="load_default_hardware_btn",
                ):
                    try:
                        load_hardware_config_file(job, hw_path)
                        st.session_state.pop("start_eval", None)
                        _reset_hardware_widget_state()
                        st.success(f"Configuration matériel chargée depuis {DEFAULT_HARDWARE_CONFIG_NAME}.")
                        st.rerun()
                    except (OSError, TypeError, ValueError) as exc:
                        st.error(f"Fichier matériel invalide : {exc}")
            with hw_c2:
                hw_file = st.file_uploader(
                    "Importer un fichier matériel JSON",
                    type=["json"],
                    key="import_hardware_file",
                    help="Charge des masses mesurées et les cotes de baie batterie (ex: config_materiel.json).",
                )
                if hw_file is not None and st.button(
                    "Appliquer le fichier matériel",
                    icon=":material/upload:",
                    type="secondary",
                    width="stretch",
                    key="apply_imported_hardware_btn",
                ):
                    try:
                        import_hardware_config_bytes(job, hw_file.getvalue(), hw_file.name)
                        st.session_state.pop("start_eval", None)
                        _reset_hardware_widget_state()
                        st.success(f"Matériel importé depuis {hw_file.name}.")
                        st.rerun()
                    except (UnicodeDecodeError, TypeError, ValueError) as exc:
                        st.error(f"Fichier matériel invalide : {exc}")

            number(
                "Activer l'inventaire massique [HYPOTHÈSE PROVISOIRE]",
                job.mass_breakdown,
                "enabled",
                help="Active la contrainte dure de centrage par déplacement de la batterie dans sa baie.",
            )
            if job.mass_breakdown.enabled:
                if job.mass_breakdown.source_is_provisional:
                    st.warning(
                        "[HYPOTHÈSE PROVISOIRE] Renseignez des masses et positions mesurées dans "
                        f"{DEFAULT_HARDWARE_CONFIG_NAME} avant toute conclusion de faisabilité du centrage."
                    )
                else:
                    src = job.mass_breakdown.hardware_config_path or DEFAULT_HARDWARE_CONFIG_NAME
                    st.success(f"Inventaire matériel mesuré actif ({src}).")

                inventory = st.data_editor(
                    pd.DataFrame(job.mass_breakdown.to_rows()),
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
                inv_err = apply_mass_inventory_rows(job, inventory.to_dict("records"))
                if inv_err:
                    st.error(inv_err)

                battery = job.mass_breakdown.battery
                st.caption("Dimensions de la batterie et cotes de la baie d'installation")
                b1, b2 = st.columns(2)
                with b1:
                    number("Longueur batterie (m)", battery, "dim_x_m", min_value=0.001,
                           step=0.005, key="battery.dim_x_m")
                    number("Largeur batterie (m)", battery, "dim_y_m", min_value=0.001,
                           step=0.005, key="battery.dim_y_m")
                    number("Épaisseur batterie (m)", battery, "dim_z_m", min_value=0.001,
                           step=0.005, key="battery.dim_z_m")
                    number("X minimum centre batterie (m)", battery, "x_min_m", min_value=0.0,
                           step=0.005, key="battery.x_min_m")
                    number("X maximum centre batterie (m)", battery, "x_max_m", min_value=0.0,
                           step=0.005, key="battery.x_max_m")
                with b2:
                    bay = ensure_battery_bay(job)
                    number("Baie : X avant (m)", bay, "x_min_m", min_value=0.0,
                           step=0.005, key="bay.x_min_m")
                    number("Baie : X arrière (m)", bay, "x_max_m", min_value=0.01,
                           step=0.005, key="bay.x_max_m")
                    number("Baie : largeur (m)", bay, "width_m", min_value=0.005,
                           step=0.005, key="bay.width_m")
                    number("Baie : hauteur (m)", bay, "height_m", min_value=0.005,
                           step=0.005, key="bay.height_m")

                env_err = validate_battery_envelope(job)
                if env_err:
                    st.error(env_err)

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
                st.caption("Contrainte dure de centrage active : l'optimiseur déplace la batterie dans sa baie et rejette tout design hors tolérance.")
                number(
                    "Tolérance d'écart au trim (fraction CMA)",
                    job.constraints,
                    "cg_tolerance_mac",
                    min_value=0.001,
                    max_value=0.10,
                    step=0.005,
                    format="%.3f",
                    key="Constraints.cg_tolerance_mac.inventory",
                )

                sv1, sv2 = st.columns(2)
                with sv1:
                    if st.button(
                        f"Enregistrer dans {DEFAULT_HARDWARE_CONFIG_NAME}",
                        icon=":material/save:",
                        type="secondary",
                        width="stretch",
                        key="save_default_hardware_btn",
                    ):
                        try:
                            job.mass_breakdown.source_is_provisional = False
                            save_hardware_config_file(job, hw_path)
                            st.success(f"Enregistré dans {DEFAULT_HARDWARE_CONFIG_NAME}.")
                        except (OSError, ValueError) as exc:
                            st.error(f"Impossible d'enregistrer : {exc}")
                with sv2:
                    st.download_button(
                        f"Exporter {DEFAULT_HARDWARE_CONFIG_NAME}",
                        export_hardware_config_json(job),
                        file_name=DEFAULT_HARDWARE_CONFIG_NAME,
                        mime="application/json",
                        width="stretch",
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

        with st.expander("Dérives & Empennage Vertical", expanded=False):
            _fin_mode_options = ["disabled", "central", "twin"]
            _fin_mode_labels = {
                "disabled": "Désactivé",
                "central": "Dérive centrale (Y=0)",
                "twin": "Double dérive (Twin)",
            }
            _cur_fin_mode = (
                "disabled"
                if not job.fins.enabled
                else ("central" if job.fins.layout == "central" else "twin")
            )
            fin_mode = st.radio(
                "Configuration d'empennage vertical",
                _fin_mode_options,
                index=_fin_mode_options.index(_cur_fin_mode),
                horizontal=True,
                format_func=lambda mode: _fin_mode_labels[mode],
                key="fins.mode",
            )
            job.fins.enabled = fin_mode != "disabled"
            if job.fins.enabled and fin_mode in ("central", "single", "twin"):
                job.fins.layout = fin_mode  # type: ignore[assignment]
                job.constraints.check_directional = True
                job.constraints.cnb_min = max(job.constraints.cnb_min, job.fins.cnb_min)
                job.fins.height_m = st.slider(
                    "Hauteur de dérive h_fin (m)",
                    min_value=0.05,
                    max_value=0.50,
                    value=float(min(max(job.fins.height_m, 0.05), 0.50)),
                    step=0.01,
                    key="fins.height_m",
                )
                job.fins.root_chord_m = st.slider(
                    "Corde à l'emplanture (m)",
                    min_value=0.05,
                    max_value=0.40,
                    value=float(min(max(job.fins.root_chord_m, 0.05), 0.40)),
                    step=0.01,
                    key="fins.root_chord_m",
                )
                job.fins.sweep_deg = st.slider(
                    "Flèche du bord d'attaque (°)",
                    min_value=0.0,
                    max_value=45.0,
                    value=float(min(max(job.fins.sweep_deg, 0.0), 45.0)),
                    step=1.0,
                    key="fins.sweep_deg",
                )
                if job.fins.layout == "twin":
                    span_pct = st.slider(
                        "Position en envergure (%)",
                        min_value=10,
                        max_value=80,
                        value=round(min(max(job.fins.span_fraction * 100.0, 10.0), 80.0)),
                        step=5,
                        key="fins.span_fraction_pct",
                    )
                    job.fins.span_fraction = span_pct / 100.0
                else:
                    job.fins.span_fraction = 0.0
                job.fins.optimize_fins = st.checkbox(
                    "Inclure les dérives dans l'optimisation NSGA-II",
                    value=bool(job.fins.optimize_fins),
                    key="fins.optimize_fins",
                )
                st.caption(
                    f"Garde-fou directionnel actif : Cn_beta ≥ {job.fins.cnb_min:.3f}/rad · "
                    f"Profil : {job.fins.airfoil_name}"
                )

    with right:
        st.subheader("Variables de conception")
        st.caption("Réglez la plage explorée et la valeur de départ. Cochez « Figé » pour garder une variable constante.")
        edited = st.data_editor(
            pd.DataFrame(bounds_table_rows(job)),
            hide_index=True,
            width="stretch",
            height=600,
            disabled=["Variable", "Unité"],
            key="var_editor",
            column_config={
                "Min": st.column_config.NumberColumn(format="%.3f"),
                "Départ": st.column_config.NumberColumn(format="%.3f"),
                "Max": st.column_config.NumberColumn(format="%.3f"),
                "Figé": st.column_config.CheckboxColumn(),
            },
        )
        errors = apply_bounds_rows(job, edited.to_dict("records"))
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
                st.session_state.start_eval = evaluate_start_design(job)
        r = st.session_state.get("start_eval")
        if r is not None:
            if not r["valid"]:
                st.error(f"Le calcul a échoué : {r['error'] or 'résultat non physique'}")
            else:
                (st.success if r["feasible"] else st.warning)(
                    "Le design de départ respecte toutes les contraintes." if r["feasible"]
                    else "Le design de départ viole des contraintes (normal : l'optimiseur part de là)."
                )
                if r["violated_constraints"]:
                    st.write("Contraintes violées : " + ", ".join(r["violated_constraints"]))
                a, b, c = st.columns(3)
                a.metric("Autonomie", f"{r['endurance_min']:.0f} min")
                b.metric("Marge statique", f"{r['static_margin_pct']:.1f} %")
                c.metric("Finesse", f"{r['finesse']:.1f}")
                st.dataframe(metrics_table(r, None), hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Optimisation
# --------------------------------------------------------------------------- #
with tab_opt:
    st.subheader("Objectifs de conception", icon=":material/tune:")
    labels = {k: v["label"] for k, v in OBJECTIVES.items()}
    chosen_obj = st.multiselect(
        "Objectifs (de 2 à 4)",
        list(labels),
        default=job.objectives,
        format_func=lambda k: f"{labels[k]} ({'maximiser' if OBJECTIVES[k]['maximize'] else 'minimiser'})",
        max_selections=4,
    )
    if len(chosen_obj) >= 2:
        job.objectives = chosen_obj
    else:
        st.info("Choisissez au moins deux objectifs : c'est ce qui crée un compromis à arbitrer.")

    c1, c2, c3 = st.columns(3)
    with c1:
        effort = st.selectbox("Niveau d'exploration", list(EFFORT_PRESETS), index=1)
    with c2:
        job.algo.n_workers = st.number_input("Cœurs utilisés (0 = automatique)", 0, 64, job.algo.n_workers)
    with c3:
        job.algo.time_limit_min = st.number_input("Durée max (min, 0 = aucune)", 0.0, 10000.0, job.algo.time_limit_min, step=10.0)
    job.apply_effort_preset(effort)
    st.caption(
        f"{job.algo.pop_size} designs par génération × {job.algo.n_gen} générations = environ "
        f"{job.total_evaluations_estimate():,} évaluations.".replace(",", " ")
    )

    runs_now = list_run_dirs(RUNS)
    active = st.session_state.get("active_run")
    ap = read_progress(RUNS / active) if active else None
    is_running = bool(ap and ap.get("status") == "running")

    b1, b2 = st.columns([1, 1])
    if b1.button("Lancer l'optimisation", type="primary", disabled=is_running or bool(errors) or bool(env_err) or len(job.objectives) < 2):
        st.session_state.active_run = launch_optimization_run(job, effort, RUNS, ROOT)
        st.rerun()
    if b2.button("Arrêter proprement", disabled=not is_running) and active:
        request_stop_run(RUNS / str(active))
        st.toast("Arrêt demandé : la génération en cours se termine avant la sauvegarde.")

    @st.fragment(run_every=2)
    def progress_panel():
        """Render live progress and completion status for the active run."""
        active_run = st.session_state.get("active_run")
        if not active_run:
            st.info(
                "Aucun calcul en cours. Réglez le projet puis lancez l'optimisation : le calcul tourne en arrière-plan, "
                "vous pouvez fermer l'onglet et revenir."
            )
            return
        p = read_progress(RUNS / active_run)
        if p is None:
            st.write("Démarrage du calcul…")
            log_tail = read_run_log_tail(RUNS / active_run, 1500)
            if log_tail:
                st.code(log_tail)
            return
        pm = parse_progress_metrics(p)
        st.progress(pm["fraction"], text=f"Génération {pm['gen']} sur {pm['n_gen']}")
        a, b, c, d_ = st.columns(4)
        a.metric("Évaluations", f"{pm['evals']:,}".replace(",", " "))
        b.metric("Designs valides", f"{pm['n_valid']:,}".replace(",", " "))
        c.metric("Designs faisables", f"{pm['n_feasible']:,}".replace(",", " "))
        d_.metric("Temps écoulé", f"{pm['elapsed_min']:.1f} min")
        status = pm["status"]
        if status.startswith("error"):
            st.error(f"Erreur du calcul : {pm['detail']}")
            log_tail = read_run_log_tail(RUNS / active_run, 2000)
            if log_tail:
                st.code(log_tail)
        elif status == "done":
            st.success("Optimisation terminée. Ouvrez l'onglet « Compromis ».")
        elif status == "stopped":
            st.warning("Calcul arrêté. Les résultats déjà obtenus sont disponibles dans « Compromis ».")
        elif pm["n_feasible"] == 0 and pm["gen"] >= 10:
            st.warning("Aucun design faisable pour l'instant. Si cela dure, assouplissez les contraintes ou élargissez les bornes.")

    progress_panel()

    if runs_now:
        with st.expander("Calculs précédents"):
            for d in runs_now:
                p = read_progress(d) or {}
                st.write(
                    f"**{d.name}** : {p.get('status', '?')}, {p.get('evals', 0)} évaluations, "
                    f"{p.get('n_feasible', 0)} faisables"
                )

# --------------------------------------------------------------------------- #
# Compromis
# --------------------------------------------------------------------------- #
with tab_comp:
    runs = list_completed_runs(RUNS)
    if not runs:
        st.info("Aucun résultat pour l'instant. Lancez une optimisation dans l'onglet « Optimisation ».")
    else:
        run_names = [d.name for d in runs]
        default_idx = run_names.index(st.session_state["active_run"]) if st.session_state.get("active_run") in run_names else 0
        run = runs[st.selectbox("Calcul", range(len(runs)), index=default_idx, format_func=lambda i: runs[i].name)]
        hist = load_history(str(run / "history.csv"), (run / "history.csv").stat().st_mtime)
        analysis = load_run_analysis(run, hist)
        rjob = analysis["job"]
        objs = rjob.objectives

        if analysis["feasible"].empty:
            st.warning(
                "Aucun design faisable dans ce calcul. Assouplissez les contraintes (marge statique, plage de CG, "
                "rapport de décrochage) ou élargissez les bornes, puis relancez."
            )
            info = analysis["infeasible_info"]
            if info["best_gmax"] is not None:
                st.write("Contrainte la plus proche d'être satisfaite parmi les designs valides :")
                st.dataframe(
                    pd.DataFrame({"Grandeur": ["Dépassement normalisé du pire critère"], "Valeur": [info["best_gmax"]]}),
                    hide_index=True,
                )
            if info["top_errors"]:
                st.write("Erreurs les plus fréquentes :")
                st.code("\n".join(f"{n} × {e}" for e, n in info["top_errors"]))
        else:
            front = analysis["front"]
            st.subheader("Vos priorités")
            pc = st.columns(len(PRESETS) + 1)
            for i, name in enumerate(PRESETS):
                if pc[i].button(name, width="stretch"):
                    for k in objs:
                        st.session_state[f"w_{k}"] = float(PRESETS[name][k])
            sc = st.columns(len(objs))
            weights = {}
            for col, k in zip(sc, objs):
                if f"w_{k}" in st.session_state:
                    weights[k] = col.slider(str(OBJECTIVES[k]["label"]), 0.0, 10.0, step=0.5, key=f"w_{k}")
                else:
                    weights[k] = col.slider(str(OBJECTIVES[k]["label"]), 0.0, 10.0, value=5.0, step=0.5, key=f"w_{k}")
            method = st.radio(
                "Méthode de choix",
                ["tchebycheff", "somme"],
                horizontal=True,
                format_func=lambda m: "Équilibre optimal" if m == "tchebycheff" else "Somme pondérée",
            )

            with st.expander("Limites de mission (facultatif)"):
                lim = {}
                cols = st.columns(3)
                for i, spec in enumerate(analysis["slider_ranges"]):
                    lim[spec["key"]] = cols[i % 3].slider(
                        spec["label"],
                        spec["lo"],
                        spec["hi"],
                        (spec["lo"], spec["hi"]),
                        key=f"lim_{spec['key']}",
                    )

            cfd_batch_dir = run / "cfd_batch"
            cfd_cache_key = f"cfd_batch_results::{run.name}"
            if cfd_cache_key not in st.session_state:
                st.session_state[cfd_cache_key] = load_cfd_batch_summary(cfd_batch_dir)

            with st.container(border=True):
                st.subheader("Validation CFD Multi-Candidats (Top N)", icon=":material/science:")
                c_n, c_btn = st.columns([1, 2])
                with c_n:
                    top_n_cfd = int(
                        st.number_input(
                            "Nombre de candidats Top N à auditer",
                            min_value=1,
                            max_value=10,
                            value=3,
                            step=1,
                            key="cfd_batch.top_n",
                        )
                    )
                with c_btn:
                    st.write("")
                    launch_cfd_batch = st.button(
                        "Lancer la validation CFD sur le Top N",
                        type="primary",
                        width="stretch",
                        key="cfd_batch.launch",
                    )

                cfd_progress_slot = st.empty()
                if launch_cfd_batch:
                    vlm_seed = select_compromise(analysis, weights, method, lim)
                    if vlm_seed is None:
                        st.warning("Aucun design du front ne respecte les limites de mission pour lancer l'audit CFD.")
                    else:
                        prog_bar = cfd_progress_slot.progress(0.0, text="Préparation de l'audit CFD Top N…")

                        def _on_cfd_progress(cur: int, tot: int, name: str) -> None:
                            frac = min(1.0, max(0.0, float(cur) / float(max(tot, 1))))
                            prog_bar.progress(frac, text=f"Candidat {cur}/{tot} - {name}")

                        batch_out = run_pareto_cfd_batch(
                            rjob,
                            vlm_seed["ranked"],
                            output_dir=cfd_batch_dir,
                            top_n=top_n_cfd,
                            cfd_options=default_batch_cfd_options(rjob),
                            progress_callback=_on_cfd_progress,
                        )
                        prog_bar.progress(
                            1.0,
                            text=f"Validation CFD terminée ({len(batch_out['results'])}/{top_n_cfd})",
                        )
                        st.session_state[cfd_cache_key] = batch_out["results"]

                cfd_results = st.session_state.get(cfd_cache_key) or []
                ranking_mode = st.radio(
                    "Mode de classement actif",
                    ["vlm", "cfd"],
                    horizontal=True,
                    format_func=lambda m: (
                        "Classer selon VLM (Rapide)"
                        if m == "vlm"
                        else "Classer selon CFD (Haute Fidélité)"
                    ),
                    key="cfd_batch.ranking_mode",
                    disabled=not bool(cfd_results),
                )
                if not cfd_results:
                    st.caption("Lancez la validation CFD sur le Top N pour activer le classement Haute Fidélité.")

                compromise = resolve_compromise_selection(
                    analysis,
                    weights,
                    method,
                    lim,
                    ranking_mode=ranking_mode if cfd_results else "vlm",
                    cfd_results=cfd_results,
                    criteria=rjob.cfd_criteria,
                )
                if compromise is not None and not compromise["cfd_comparison_df"].empty:
                    st.caption("Comparatif côte à côte (VLM vs CFD)")
                    st.dataframe(compromise["cfd_comparison_df"], hide_index=True, width="stretch")
                    cal_stats = compromise.get("calibration_stats")
                    if cal_stats is not None:
                        st.caption(
                            f"Calibration Delta globale : ΔCD moyen = {cal_stats['avg_delta_cd']:+.5f}, "
                            f"facteur K_CL = {cal_stats['avg_ratio_cl']:.3f}"
                        )
                    if compromise.get("all_cfd_rejected"):
                        st.error(
                            "Tous les candidats CFD audités ont été rejetés par les garde-fous ; "
                            "maintien du classement VLM de secours."
                        )
                    elif compromise.get("ranking_mode_active") == "cfd":
                        st.success(
                            "Classement CFD Haute Fidélité actif : le tableau des résultats et l'export STL/CAD "
                            "sont mis à jour sur le meilleur candidat validé."
                        )

            if compromise is None:
                st.warning("Aucun design du front ne respecte ces limites. Élargissez-les.")
            else:
                best = compromise["best"]
                recomputed = compromise["recomputed"]
                st.session_state.chosen = compromise["chosen_state"]

                st.subheader("Design recommandé")
                m1, m2, m3, m4 = st.columns(4)
                delta = compromise["endurance_delta_pct"]
                m1.metric(
                    "Autonomie",
                    f"{best['endurance_min']:.0f} min",
                    f"{delta:+.0f} % vs départ" if delta is not None else None,
                )
                m2.metric("Marge statique", f"{best['static_margin_pct']:.1f} %")
                m3.metric("V décrochage / V max", f"{best['vstall_ms']:.1f} / {best['vmax_ms']:.0f} m/s")
                m4.metric("Masse · envergure", f"{best['mass_kg']:.2f} kg · {best['span_m']:.2f} m")

                n1, n2, n3, n4, n5 = st.columns(5)
                n1.metric("CL de croisière", f"{best['CL_cruise']:.3f}")
                cl_ratio = recomputed.get("cl_ratio_max_cruise", float("nan"))
                n2.metric(
                    "cl/clmax maximal",
                    f"{cl_ratio:.3f}" if math.isfinite(cl_ratio) else "Non calculable",
                )
                cnb = recomputed.get("cnb", float("nan"))
                n3.metric("Cn_beta", f"{cnb:.3f}" if math.isfinite(cnb) else "Non calculable")
                cm_trim = recomputed.get("cm_trim", float("nan"))
                n4.metric("Cm trim", f"{cm_trim:.4f}" if math.isfinite(cm_trim) else "Non calculable")
                n5.metric("Allongement", f"{recomputed.get('aspect_ratio', best['aspect_ratio']):.1f}")

                if recomputed.get("warnings"):
                    for warning in recomputed["warnings"]:
                        st.warning(warning)

                if rjob.mass_breakdown.enabled:
                    with st.container(border=True):
                        st.subheader("Bilan de masse & centrage")
                        if rjob.mass_breakdown.source_is_provisional:
                            st.warning(
                                "[HYPOTHÈSE PROVISOIRE] Ce bilan utilise des masses provisoires."
                            )
                        cg1, cg2, cg3, cg4 = st.columns(4)
                        cg1.metric("CG requis par le trim", f"{recomputed['x_cg_m']:.3f} m")
                        cg2.metric("CG physique atteint", f"{recomputed['physical_cg_x_m']:.3f} m")
                        cg3.metric("Écart au trim", f"{recomputed['cg_error_mac']:.1%} CMA")
                        bat_opt = recomputed.get("battery_x_opt_m", float("nan"))
                        cg4.metric(
                            "Position batterie optimale",
                            f"{bat_opt:.3f} m" if math.isfinite(bat_opt) else "Hors baie",
                        )
                        if recomputed["battery_position_feasible"]:
                            st.success(
                                "La batterie s'aligne dans la baie sur le CG de trim "
                                f"(±{rjob.constraints.cg_tolerance_mac:.1%} CMA)."
                            )
                        else:
                            st.error("Centrage impossible dans les limites physiques de la baie batterie.")
                        ixx = recomputed.get("Ixx_kg_m2", float("nan"))
                        iyy = recomputed.get("Iyy_kg_m2", float("nan"))
                        izz = recomputed.get("Izz_kg_m2", float("nan"))
                        if math.isfinite(ixx) and math.isfinite(iyy) and math.isfinite(izz):
                            in1, in2, in3 = st.columns(3)
                            in1.metric("Inertie roulis Ixx", f"{ixx:.4f} kg·m²")
                            in2.metric("Inertie tangage Iyy", f"{iyy:.4f} kg·m²")
                            in3.metric("Inertie lacet Izz", f"{izz:.4f} kg·m²")
                        st.dataframe(
                            pd.DataFrame(compromise["mass_inventory_rows"]),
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

                if rjob.fins.enabled:
                    fin_label = "centrale (Y=0)" if rjob.fins.layout == "central" else f"double ({rjob.fins.span_fraction * 100:.0f}%)"
                    st.caption(
                        f"Dérives ({fin_label}) : hauteur={rjob.fins.height_m:.2f} m, "
                        f"Cn_beta={recomputed['cnb']:.4f}/rad, "
                        f"masse={recomputed.get('fin_mass_kg', 0.0):.3f} kg."
                    )

                if compromise["near_bounds"]:
                    st.warning(
                        "Variables proches d'une borne (moins de 2 % de la plage) : "
                        + ", ".join(f"{name} — {bound}" for name, bound in compromise["near_bounds"])
                    )

                if compromise["active_constraints"]:
                    st.info("Contraintes actives (écart normalisé inférieur à 2 %) : " + ", ".join(compromise["active_constraints"]))

                if compromise["degrades_endurance"]:
                    st.warning("dégrade l'autonomie par rapport au départ, compromis choisi par les poids")

                g1, g2 = st.columns([1.1, 1], gap="large")
                with g1:
                    st.plotly_chart(
                        planform_fig(
                            compromise["chosen_x"],
                            best,
                            analysis["base_x"] if analysis["base_valid"] else None,
                            rjob.param_mode,
                        ),
                        width="stretch",
                    )
                with g2:
                    st.plotly_chart(
                        spanwise_fig(compromise["chosen_x"], rjob, best["CL_cruise"]),
                        width="stretch",
                    )

                with st.expander("Toutes les grandeurs et l'écart avec le design de départ"):
                    st.dataframe(
                        metrics_table(best, analysis["base_row"] if analysis["base_valid"] else None),
                        hide_index=True,
                        width="stretch",
                    )

                st.subheader("Le front des compromis")
                st.caption(
                    f"{len(front)} designs non dominés sur {len(analysis['feasible'])} designs faisables. "
                    "Chaque point est un compromis : en améliorer un critère dégrade au moins un autre."
                )
                ax_def = compromise["default_axes"]
                ax_opts = ax_def["opts"]
                c1, c2, c3 = st.columns(3)
                xcol = c1.selectbox("Axe horizontal", ax_opts, index=ax_def["x_idx"], format_func=lambda k: METRIC_LABELS[k][0])
                ycol = c2.selectbox("Axe vertical", ax_opts, index=ax_def["y_idx"], format_func=lambda k: METRIC_LABELS[k][0])
                ccol = c3.selectbox("Couleur", ax_opts, index=ax_def["c_idx"], format_func=lambda k: METRIC_LABELS[k][0])
                st.plotly_chart(
                    pareto_fig(compromise["sel"], xcol, ycol, ccol, best, compromise["feasible_sample"]),
                    width="stretch",
                )

                st.subheader("Les cinq meilleurs compromis pour vos priorités")
                st.dataframe(compromise["top_df"], hide_index=True, width="stretch")

# --------------------------------------------------------------------------- #
# Modèle 3D & CAO
# --------------------------------------------------------------------------- #
with tab_3d:
    st.subheader("Modèle 3D & CAO", icon=":material/view_in_ar:")
    if __name__ != "__mp_main__":
        from stpyvista import stpyvista

        chosen_3d = st.session_state.get("chosen")
        if chosen_3d is not None:
            viewer_source_label = st.segmented_control(
                "Géométrie affichée",
                ["Design retenu", "Design de départ"],
                default="Design retenu",
                key="viewer3d.source",
            )
            viewer_source = "start" if viewer_source_label == "Design de départ" else "chosen"
        else:
            viewer_source = "start"

        sample_vtu_path = ROOT / DEFAULT_SAMPLE_VTU_REL
        cfd_entries = list_available_cfd_results(CFD_CASES, sample_vtu_path)
        vtu_options: dict[str, Path] = {entry["label"]: entry["path"] for entry in cfd_entries}

        c_vtu1, c_vtu2 = st.columns([1.2, 1])
        with c_vtu1:
            selected_vtu_label = st.selectbox(
                "Source de champs CFD (.vtu / .vtk)",
                list(vtu_options.keys()) if vtu_options else ["Aucun fichier VTU"],
                key="cfd.vtu_selector",
            )
        with c_vtu2:
            uploaded_vtu = st.file_uploader(
                "Importer un résultat CFD (.vtu / .vtk)",
                type=["vtu", "vtk"],
                key="cfd.upload_vtu",
            )
        active_vtu_source = (
            uploaded_vtu.getvalue()
            if uploaded_vtu is not None
            else vtu_options.get(selected_vtu_label)
        )

        viewer_opts = build_viewer_3d_options(
            wireframe=viewer_wireframe,
            show_axes=viewer_axes,
            show_cg=viewer_cg,
            show_np=viewer_np,
            minimum_te_thickness=viewer_te_pct / 100.0,
            show_cp=viewer_show_cp,
            scalar_field=viewer_scalar_field,
            show_streamlines=viewer_show_streamlines,
            show_friction_vectors=viewer_show_friction,
            cmap=viewer_cmap,
            show_grid=viewer_show_grid,
        )
        viewer_ctx = prepare_3d_viewer_context(
            job,
            chosen=chosen_3d,
            start_eval=st.session_state.get("start_eval"),
            source=viewer_source,
            options=viewer_opts,
            vtu_source=active_vtu_source,
            include_cfd_comparison=True,
        )

        st.caption(viewer_ctx["design_label"])
        m1, m2, m3, m4 = st.columns(4)
        m1.metric("X_cg", f"{viewer_ctx['x_cg_m']:.3f} m")
        m2.metric("X_np", f"{viewer_ctx['x_np_m']:.3f} m")
        m3.metric("Triangles", f"{viewer_ctx['mesh_report']['n_cells']:,}".replace(",", " "))
        is_watertight = (
            viewer_ctx["mesh_report"]["is_manifold"]
            and viewer_ctx["mesh_report"]["n_open_edges"] == 0
        )
        m4.metric("Maillage étanche", "Manifold fermé" if is_watertight else "Ouvert")

        legend_note = (
            "Sphère rouge : centre de gravité (X_cg) · Octaèdre ambre : point neutre (X_np) · "
            "Axes : X rouge, Y vert, Z bleu · Souris : rotation, Shift+glisser : pan, molette : zoom."
        )
        if viewer_ctx["markers_source"] == "estimate":
            legend_note += " (Positions X_cg / X_np estimées avant calcul VLM.)"
        st.caption(legend_note)
        wl_diag = viewer_ctx.get("winglet_diagnostic")
        if wl_diag is not None:
            st.caption(
                f"Winglets continus : corde saumon = corde base = {wl_diag['winglet_root_chord_m'] * 1000:.1f} mm · "
                f"sommet = {wl_diag['winglet_tip_chord_m'] * 1000:.1f} mm · "
                f"cant = {wl_diag['cant_angle_deg']:.1f}° · toe-in = {wl_diag['toe_in_deg']:.1f}° · "
                f"coques = {wl_diag['n_connected_components']}."
            )

        try:
            stpyvista(
                viewer_ctx["plotter"],
                backend="panel",
                backend_kwargs={
                    "orientation_widget": True,
                    "interactive_orientation_widget": False,
                },
                width="stretch",
                key="viewer3d.stpyvista",
            )
        finally:
            viewer_ctx["plotter"].close()

        st.download_button(
            "Télécharger le modèle 3D (.stl)",
            data=viewer_ctx["stl_bytes"],
            file_name=viewer_ctx["file_name"],
            mime="model/stl",
            icon=":material/download:",
            type="primary",
            width="stretch",
            key="viewer3d.download_stl",
        )

        rs = viewer_ctx["render_strategy"]
        cfd_src = viewer_ctx.get("cfd_source_info")
        if rs["use_native_recommended"]:
            st.info(rs["reason"])
        elif cfd_src is not None:
            st.caption(
                f"{rs['reason']} · Type : {cfd_src['source_kind']} "
                f"({cfd_src['surface_n_cells']} faces peau"
                + (f", {cfd_src['volume_n_cells']} cellules volume)" if cfd_src["volume_n_cells"] else ")")
            )
        if isinstance(active_vtu_source, Path) and active_vtu_source.exists() and st.button(
            "Ouvrir dans la fenêtre 3D native (PyVista 60 FPS)",
            icon=":material/open_in_new:",
            width="stretch",
            key="viewer3d.open_native_btn",
        ):
            native_info = open_native_cfd_viewer(
                active_vtu_source,
                scalar_field=viewer_scalar_field,
                cmap=viewer_cmap,
                show_streamlines=True,
                show_volume_slice=True,
            )
            st.toast(f"Fenêtre native PyVista ouverte (PID {native_info['pid']}).")

        with st.container(border=True):
            st.subheader(
                "Soufflerie numérique CFD (RANS k-ω SST) & Validation VLM vs CFD",
                icon=":material/air:",
            )
            comp_df = viewer_ctx.get("comparison_df")
            if comp_df is not None and not comp_df.empty:
                cfd_m = viewer_ctx.get("cfd_metrics") or {}
                st.caption(
                    f"Comparaison à α = {cfd_m.get('alpha_deg', 3.0):.1f}° · "
                    f"V∞ = {cfd_m.get('v_inf_ms', 16.0):.1f} m/s"
                )
                st.dataframe(comp_df, hide_index=True, width="stretch")
            else:
                st.info("Chargez ou lancez un calcul CFD (.vtu) pour afficher le tableau comparatif VLM vs CFD.")

            with st.expander("Lancer un calcul CFD asynchrone", expanded=False):
                env_summary = get_runtime_environment_summary()
                solvers_info = env_summary["solvers"]
                render_info = env_summary["render_backend"]
                st.caption(
                    f"Rendu 3D : {render_info['gpu_backend']} ({render_info['mode']}) · "
                    f"CPU CFD alloués : {env_summary['recommended_cfd_cores']} / "
                    f"{env_summary['total_cpu_cores']} cœurs (réserve UI active)"
                )
                if solvers_info["has_native_solver"]:
                    st.success(f"Solveur local détecté : {solvers_info['preferred_solver'].upper()}")
                else:
                    st.info(
                        "Aucun solveur CFD local (SU2_CFD / simpleFoam) détecté : "
                        "génération du dossier prêt à l'emploi + mode fallback pré-calculé."
                    )
                cf1, cf2, cf3, cf4 = st.columns(4)
                cfd_id = cf1.text_input("Identifiant du cas", value="design_cfd_01", key="cfd.design_id")
                cfd_vinf = cf2.number_input("V∞ (m/s)", min_value=1.0, value=float(job.mission.v_cruise), step=0.5, key="cfd.v_inf")
                cfd_alpha = cf3.number_input("Incidence α (°)", min_value=-20.0, max_value=20.0, value=3.0, step=0.5, key="cfd.alpha")
                cfd_iters = cf4.number_input("Itérations max", min_value=10, max_value=5000, value=200, step=50, key="cfd.max_iters")

                active_cfd = st.session_state.get("active_cfd_case")
                cfd_status_now = get_cfd_simulation_status(Path(active_cfd)) if active_cfd else {}
                cfd_running = cfd_status_now.get("status") == "running"

                cb1, cb2 = st.columns(2)
                if cb1.button("Lancer le calcul CFD", type="primary", disabled=cfd_running, width="stretch", key="cfd.launch_btn"):
                    info = launch_cfd_simulation(
                        job,
                        chosen_3d if viewer_source == "chosen" else None,
                        cases_root=CFD_CASES,
                        design_id=cfd_id,
                        v_inf_ms=float(cfd_vinf),
                        alpha_deg=float(cfd_alpha),
                        max_iterations=int(cfd_iters),
                    )
                    st.session_state.active_cfd_case = str(info["case_dir"])
                    st.rerun()
                if cb2.button("Arrêter le calcul CFD", disabled=not cfd_running, width="stretch", key="cfd.stop_btn") and active_cfd:
                    stop_cfd_simulation(Path(str(active_cfd)))
                    st.toast("Arrêt du calcul CFD demandé.")

                @st.fragment(run_every=2)
                def cfd_progress_panel():
                    """Display asynchronous CFD solver progress and trailing solver.log."""
                    cdir_str = st.session_state.get("active_cfd_case")
                    if not cdir_str:
                        return
                    cdir = Path(cdir_str)
                    st_cfd = get_cfd_simulation_status(cdir)
                    st.progress(
                        min(1.0, max(0.0, float(st_cfd.get("fraction", 0.0)))),
                        text=f"Cas {st_cfd.get('design_id', cdir.name)} · {st_cfd.get('status', '')} ({st_cfd.get('mode', '')})",
                    )
                    if st_cfd.get("log_tail"):
                        st.code(st_cfd["log_tail"])
                    if st_cfd.get("status") == "done":
                        res_cfd = get_cfd_simulation_results(cdir)
                        if res_cfd:
                            s = res_cfd["summary"]
                            st.success(
                                f"Calcul CFD terminé : CL={s['CL']:.3f}, CD={s['CD']:.4f}, L/D={s['finesse']:.1f}."
                            )

                cfd_progress_panel()

# --------------------------------------------------------------------------- #
# Export
# --------------------------------------------------------------------------- #
with tab_exp:
    ch = st.session_state.get("chosen")
    if not ch:
        st.info("Choisissez d'abord un design dans l'onglet « Compromis ».")
    else:
        st.subheader(f"Design retenu ({ch['run']})")
        st.write("Exportez la géométrie pour la CAO ou l'impression 3D, puis validez par CFD ou en soufflerie avant de construire.")
        bundle = prepare_export_bundle(ch, RUNS)

        c1, c2, c3 = st.columns(3)
        c1.download_button("Design complet (JSON)", bundle["design_json"], file_name="design.json", mime="application/json", width="stretch")
        c2.download_button("Sections pour la CAO (CSV)", bundle["sections_csv"], file_name="sections.csv", mime="text/csv", width="stretch")
        c3.download_button(
            "Maillage de l'aile (STL, mm)",
            bundle["stl_bytes"],
            file_name="aile.stl",
            mime="model/stl",
            key="export.download_stl",
            width="stretch",
        )

        st.dataframe(bundle["sections_df"].round(4), hide_index=True, width="stretch")
        st.warning(
            "Le STL est la peau extérieure sans structure interne, avec le profil paramétrique (épaisseur NACA 4 chiffres, "
            "cambrure et réflexe). Placez le CG à la position indiquée : "
            f"x = {bundle['cg_mm']:.0f} mm derrière le bord d'attaque de l'emplanture."
        )
