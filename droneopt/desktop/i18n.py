"""Gestion légère de la langue (Français / English) pour DroneOpt Studio."""

from __future__ import annotations

from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from PySide6.QtWidgets import QWidget

SUPPORTED_LANGUAGES: tuple[str, ...] = ("fr", "en")
LANGUAGE_DISPLAY_NAMES: dict[str, str] = {
    "fr": "Français",
    "en": "English",
}

_LANGUAGE_ALIASES: dict[str, str] = {
    "fr": "fr",
    "fra": "fr",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "en": "en",
    "eng": "en",
    "english": "en",
    "anglais": "en",
}

_CURRENT_LANGUAGE: str = "fr"

_FR_TO_EN: dict[str, str] = {
    # TopBar & Workspace hosts
    "Préréglages": "Presets",
    "Ouvrir": "Open",
    "Charger un projet (.json)": "Load a project (.json)",
    "Importer…": "Import…",
    "Importer fiche technique…": "Import datasheet…",
    "Sauver": "Save",
    "Sauvegarder la configuration projet (.json)": "Save project configuration (.json)",
    "Afficher / masquer la console temps réel des solveurs": "Show / hide live solver console",
    "▶ Lancer Solveur": "▶ Run Solver",
    "■ Arrêter": "■ Stop",
    "■ Stopper Solveur": "■ Stop Solver",
    "Démarrer ou arrêter le solveur d'optimisation NSGA-II": "Start or stop the NSGA-II optimization solver",
    "Télémétrie système temps réel": "Real-time system telemetry",
    "Réintégrer ici": "Reattach here",
    "Détacher en fenêtre indépendante (ou Ctrl + Clic)": "Detach into a separate window (or Ctrl + Click)",
    "Outliner": "Outliner",
    "Propriétés": "Properties",
    "Tiroir Analytique": "Analytics Drawer",
    "Audit CFD Top N": "Top N CFD Audit",
    "Export & Fabrication": "Export & Manufacturing",
    "Console Solveurs (VLM / NSGA-II / Gmsh / SU2_CFD)": "Solver Console (VLM / NSGA-II / Gmsh / SU2_CFD)",
    "Effacer": "Clear",
    "Prêt": "Ready",
    "Modélisation": "Modeling",
    # CFD Tunnel side panel
    "Champs CFD": "CFD Fields",
    "Ouvrir .vtu": "Open .vtu",
    "Plan coupe": "Slice Plane",
    "Streamlines": "Streamlines",
    "Iso-surface": "Isosurface",
    "Charger un résultat CFD (.vtu / .vtk)": "Load CFD result (.vtu / .vtk)",
    "Fichiers VTU/VTK (*.vtu *.vtk);;Tous les fichiers (*)": "VTU/VTK files (*.vtu *.vtk);;All files (*)",
    # CFD Batch Drawer
    "Audit CFD RANS (Gmsh + SU2)": "RANS CFD Audit (Gmsh + SU2)",
    "Charger Dernier Pareto": "Load Latest Pareto",
    "Installer CFD": "Install CFD",
    "CFD à vérifier": "CFD unverified",
    "Vérification CFD…": "Checking CFD…",
    "Auditer Géométrie Courante": "Audit Current Design",
    "Évaluer en VLM": "Evaluate in VLM",
    "Auditer Top N": "Audit Top N",
    "Reclasser Pareto (CFD)": "Re-rank Pareto (CFD)",
    "Candidat": "Candidate",
    "Statut": "Status",
    "Convergé": "Converged",
    "Convergé (Cache)": "Converged (Cached)",
    "Non convergé": "Not Converged",
    "Erreur": "Error",
    "En attente": "Pending",
    "En cours…": "Running…",
    "Audit RANS": "RANS Audit",
    "Installez SU2 pour auditer le front.": "Install SU2 to audit the Pareto front.",
    "Les audits Top N nécessitent SU2. OpenFOAM est disponible pour les cas compatibles.": (
        "Top N audits require SU2. OpenFOAM is available for compatible cases."
    ),
    # Export & Fab panel
    "Export & Fabrication — Audit Géométrique Étanche": "Export & Manufacturing — Watertight Geometry Audit",
    "Contrôle Topologique & Fabrication": "Topology & Manufacturing Check",
    "Épaisseur bord de fuite : — mm": "Trailing edge thickness: — mm",
    "Volume net fermé : — cm³": "Closed net volume: — cm³",
    "Étanchéité STL : —": "STL watertightness: —",
    "Sortie :": "Output:",
    "Options d'assemblage": "Assembly Options",
    "Inclure cône et pales d'hélice arrière": "Include rear spinner and propeller blades",
    "Inclure maillage volumique .su2 dans l'archive": "Include .su2 volume mesh in archive",
    "Livrables CAO, CFD & Homologation": "CAD, CFD & Certification Deliverables",
    "Exporter projet DroneOpt v2 (.json)": "Export DroneOpt v2 Project (.json)",
    "Exporter STL Binaire Étanche (.stl)": "Export Watertight Binary STL (.stl)",
    "Exporter Solide B-Rep STEP (.step)": "Export B-Rep Solid STEP (.step)",
    "Exporter Package SU2 Autonome (.zip)": "Export Standalone SU2 Package (.zip)",
    "Exporter Rapport Technique (.md)": "Export Technical Report (.md)",
    "Générer Dossier Technique PDF (.pdf)": "Generate Technical Report PDF (.pdf)",
    "Prêt pour l'audit et la génération des livrables.": "Ready for audit and deliverable generation.",
    # Outliner Editor
    "Outliner — Collections Scène": "Outliner — Scene Collections",
    "Collection Aile Principale": "Main Wing Collection",
    "Surfaces Aérodynamiques": "Aerodynamic Surfaces",
    "Ossature Interne": "Internal Structure",
    "Repère Centrage": "CG & NP Markers",
    "Collection Appendages": "Appendages Collection",
    "Winglets": "Winglets",
    "Dérives & Empennages": "Fins & Empennage",
    "Dérives & Empennages (Aucune)": "Fins & Empennage (None)",
    "Dérives & Empennages (Simple)": "Fins & Empennage (Single)",
    "Dérives & Empennages (Double)": "Fins & Empennage (Twin)",
    "Arrière-corps & Queue C2": "Afterbody & C2 Tail",
    "Carénage arrière": "Rear fairing",
    "Poutres": "Booms",
    "Poutres jumelles": "Twin booms",
    "Poutre centrale": "Central boom",
    "Empennage": "Empennage",
    "Fuselage central": "Central pod",
    "Cône / Poutre de Queue": "Tail Cone / Boom",
    "Cône / Poutre de Queue (Cône)": "Tail Cone / Boom (Cone)",
    "Cône / Poutre de Queue (Poutre)": "Tail Cone / Boom (Boom)",
    "Propulsion intégrée": "Integrated Propulsion",
    "Cône de queue & Moyeu": "Tail Cone & Hub",
    "Pales d'Hélice": "Propeller Blades",
    "Nacelle & Tuyère Réacteur": "Jet Nacelle & Nozzle",
    "Nacelle & Tuyère Réacteur (EDF)": "Jet Nacelle & Nozzle (EDF)",
    "Nacelle & Tuyère Réacteur (Turbine)": "Jet Nacelle & Nozzle (Turbine)",
    "Enveloppe moteur": "Engine envelope",
    "Disque Actuateur CFD": "CFD Actuator Disk",
    "Prévisualisation import": "Import Preview",
    "Surimpression 3D": "3D Overlay",
    "Collection Soufflerie CFD": "CFD Wind Tunnel Collection",
    "Maillage Volumique Gmsh": "Gmsh Volume Mesh",
    "Plans de Coupe Scalaires": "Scalar Slice Planes",
    "Lignes de Courant (Streamlines)": "Streamlines",
    "Afficher / masquer dans le Viewport 3D": "Show / hide in 3D Viewport",
    "Forcer le rendu filaire / rayon-X local": "Force local wireframe / X-Ray override",
    # Properties Editor tabs & sections
    "Mission & Atmosphère": "Mission & Atmosphere",
    "Géométrie Aile": "Wing Geometry",
    "Appendages": "Appendages",
    "Propulsion & Queue": "Propulsion & Tail",
    "Structure & Centrage": "Structure & Balance",
    "Solveurs & Simulation": "Solvers & Simulation",
    "Paramétrage avancé d’importation": "Advanced Import Settings",
    "Conditions de Vol & ISA": "Flight Conditions & ISA",
    "Chaîne Énergétique": "Energy Chain",
    "Évaluation VLM Rapide": "Quick VLM Evaluation",
    "Évaluer VLM (Polaire & Point de vol)": "Evaluate VLM (Polar & Flight Point)",
    "Plan de Forme Aile": "Wing Planform",
    "Profils & Vrillage": "Airfoils & Twist",
    "Optimiser géométrie dérives (NSGA-II)": "Optimize fin geometry (NSGA-II)",
    "Monter la dérive centrale sur la queue": "Mount central fin on tail",
    "Deux EDF intégrées à l’aile": "Twin wing-integrated EDFs",
    "Modèle EDF à puissance de jet constante": "Constant jet-power EDF model",
    "Matériaux & Longerons Carbone": "Materials & Carbon Spars",
    "Répartition des Masses & Marge Statique": "Mass Distribution & Static Margin",
    "Activer l’inventaire massique": "Enable mass inventory",
    "Modifier l’inventaire par composant…": "Edit component mass inventory…",
    "Contraintes de Conception": "Design Constraints",
    "Vérifier stabilité directionnelle VLM": "Check VLM directional stability",
    "Maillage VLM": "VLM Mesh",
    "Hyperparamètres NSGA-II": "NSGA-II Hyperparameters",
    "Bornes Variables NSGA-II": "NSGA-II Variable Bounds",
    "Convergence SU2 & Garde-Fous": "SU2 Convergence & Guardrails",
    "Exporter maillage volumique VTU (ParaView)": "Export VTU volume mesh (ParaView)",
    "Exécution des Solveurs": "Solver Execution",
    "Évaluer Aérodynamique (VLM)": "Evaluate Aerodynamics (VLM)",
    "Lancer Optimisation NSGA-II": "Run NSGA-II Optimization",
    "Lancer Audit CFD (SU2)": "Run CFD Audit (SU2)",
    "Personnalisé": "Custom",
    "Identique emplanture": "Same as Root",
    "Aucune": "None",
    "Simple dérive": "Single Fin",
    "Double dérive": "Twin Fins",
    "Planeur": "Glider",
    "Hélice Pusher": "Pusher Propeller",
    "Réacteur-EDF": "Jet / EDF",
    "Disque de Froude": "Froude Actuator Disk",
    "BEMT · polaire analytique": "BEMT · Analytical Polar",
    # Import & Mass Inventory Editors
    "Déposer une fiche technique ici": "Drop a datasheet here",
    "Nettoyer le maillage de prévisualisation": "Clean preview mesh",
    "Prévisualiser Diff 3D": "Preview 3D Diff",
    "Injecter dans le modèle actif": "Apply to Active Model",
    "Annuler l’injection": "Rollback Import",
    "Inventaire massique par composant": "Component Mass Inventory",
    "Utiliser la nomenclature complète de l’aéronef": "Use full aircraft bill of materials",
    "Ajouter un composant": "Add component",
    "Supprimer la sélection": "Remove selected",
    # Analytics Drawer
    "Tiroir Analytique — Convergence & Pareto": "Analytics Drawer — Convergence & Pareto",
    "Lancer NSGA-II": "Run NSGA-II",
    "Arrêter": "Stop",
    "Évaluer instantanément le design courant avec le solveur VLM": "Evaluate current design instantly with VLM solver",
    "Aucun candidat Pareto actif.": "No active Pareto candidate.",
    # Profile Selector Bar
    "Équilibré": "Balanced",
    "Docile": "Docile",
    "Autonomie": "Endurance",
    "Vitesse": "Speed",
    # Timeline Editor
    "CFD Particules": "CFD Particles",
    "Boucle": "Loop",
    "Saut au début (|<)": "Jump to Start (|<)",
    "Pas arrière (<)": "Step Back (<)",
    "Lecture / Arrêt (Espace)": "Play / Pause (Space)",
    "Pas avant (>)": "Step Forward (>)",
    "Saut à la fin (>|)": "Jump to End (>|)",
    "Non dominé": "Non-dominated",
    # Viewport 3D Studio (T-Panel / N-Panel / HUD)
    "Caméra & Projection": "Camera & Projection",
    "Focale": "Focal Length",
    "Angle FOV": "FOV Angle",
    "Plan de Coupe Actif": "Active Slice Plane",
    "Afficher plan de coupe": "Show slice plane",
    "Masquer plan": "Hide plane",
    "Peigne Lignes de Courant": "Streamline Rake",
    "Afficher peigne & filets": "Show rake & streamlines",
    "Hauteur Z": "Height Z",
    "Largeur": "Width",
    "Sondes": "Seeds",
    "Réglage Métrique 3D": "3D Metric Ruler",
    "Grille métrique 3D": "3D Metric Grid",
    "Effacer mesure": "Clear measurement",
    "Saturation Colormap CFD": "CFD Colormap Range",
    "Distance : —": "Distance: —",
    "Règle 3D : mesure réinitialisée — cliquez P1 (Échap pour quitter)": (
        "3D Ruler: measurement reset — click P1 (Esc to exit)"
    ),
    "Scène réinitialisée.": "Scene reset.",
    # Solver Setup Dialog
    "Solveurs CFD facultatifs": "Optional CFD Solvers",
    "Non vérifié": "Unchecked",
    "Les calculs internes VLM/BEMT restent disponibles.": "Internal VLM/BEMT solvers remain available.",
    "Installer le solveur sélectionné": "Install selected solver",
    "Vérifier à nouveau": "Check again",
    "Utiliser les solveurs vérifiés": "Use verified solvers",
    "Annuler et continuer avec VLM/BEMT": "Cancel and continue with VLM/BEMT",
    "Choix": "Selection",
    "Source": "Source",
    # PropertiesEditor sliders, sections & AnalyticsDrawer labels
    "Vitesse V∞": "Airspeed V∞",
    "Incidence α": "AoA α",
    "Altitude": "Altitude",
    "Masse utile": "Payload Mass",
    "Batterie": "Battery",
    "Puissance max": "Max Power",
    "Rendement η": "Efficiency η",
    "Avionique": "Avionics",
    "Traînée parasite": "Parasitic Drag",
    "Envergure": "Span",
    "Corde racine": "Root Chord",
    "Flèche": "Sweep",
    "Effilement": "Taper",
    "Vrillage bout": "Tip Twist",
    "Cambrure": "Camber",
    "Épaisseur t/c": "Thickness t/c",
    "Clmax profil": "Section Clmax",
    "Laminarité": "Laminar Fraction",
    "Facteur traînée": "Drag Factor",
    "Rendement Oswald": "Oswald Efficiency",
    "Winglets (WingletConfig)": "Winglets (WingletConfig)",
    "Hauteur": "Height",
    "Dérives & Empennages (FinConfig)": "Fins & Empennage (FinConfig)",
    "Mode dérives :": "Fin Mode:",
    "Hauteur dérive": "Fin Height",
    "Corde base": "Root Chord",
    "Corde sommet": "Tip Chord",
    "Effilement dérive": "Fin Taper",
    "Pos. envergure": "Span Position",
    "Déport latéral Y": "Lateral Offset Y",
    "Pos. corde X": "Chord Offset X",
    "Flèche dérive": "Fin Sweep",
    "Dièdre dérive": "Fin Cant",
    "Pincement dérive": "Fin Toe-in",
    "Fuselage et empennage": "Fuselage & Empennage",
    "Longueur queue": "Tail Length",
    "Diamètre emplanture": "Root Diameter",
    "Diamètre extrémité": "Tip Diameter",
    "Décalage Z queue": "Tail Z Offset",
    "Épaisseur paroi": "Wall Thickness",
    "Diamètre poutre": "Boom Diameter",
    "Fraction nacelle": "Pod Fraction",
    "Avant du fuselage": "Forebody Length",
    "Entraxe poutres": "Boom Spacing",
    "Longueur poutres": "Boom Length",
    "Envergure stabilisateur": "Stabilizer Span",
    "Corde empennage": "Tail Chord",
    "Propulsion :": "Propulsion:",
    "Hélice Pusher (PropellerConfig)": "Pusher Propeller (PropellerConfig)",
    "Diamètre D": "Diameter D",
    "Pas p": "Pitch p",
    "Diamètre moyeu": "Hub Diameter",
    "Longueur cône": "Spinner Length",
    "Garde BF": "TE Clearance",
    "Décalage Z": "Z Offset",
    "Décalage X": "X Offset",
    "Calage poussée": "Thrust Tilt",
    "Masse moteur": "Motor Mass",
    "Masse hélice": "Propeller Mass",
    "Masse ESC": "ESC Mass",
    "Garde au sol min": "Min Ground Clearance",
    "Réacteur / EDF (JetConfig)": "Jet / EDF (JetConfig)",
    "Entraxe EDF": "EDF Spacing",
    "Poussée statique totale": "Total Static Thrust",
    "Diamètre entrée": "Inlet Diameter",
    "Diamètre tuyère": "Nozzle Diameter",
    "Longueur nacelle": "Nacelle Length",
    "Masse carburant": "Fuel Mass",
    "Rendement EDF": "EDF Efficiency",
    "Masse sèche totale": "Total Dry Mass",
    "Calage tuyère": "Nozzle Tilt",
    "Densité peau": "Skin Density",
    "Facteur charge n": "Load Factor n",
    "Flèche max": "Max Deflection",
    "σ admissible": "Allowable σ",
    "Facteur knockdown": "Knockdown Factor",
    "Masse batterie": "Battery Mass",
    "Batterie X": "Battery X",
    "Ratio V/Vstall min": "Min V/Vstall Ratio",
    "Ratio Vmax/V min": "Min Vmax/V Ratio",
    "Masse max (0=off)": "Max Mass (0=off)",
    "Panneaux envergure": "Spanwise Panels",
    "Panneaux corde": "Chordwise Panels",
    "Générations": "Generations",
    "Limite durée (0=∞)": "Time Limit (0=∞)",
    "Objectifs NSGA-II :": "NSGA-II Objectives:",
    "Itérations SU2 max": "Max SU2 Iterations",
    "Nombre CFL": "CFL Number",
    "Rayon farfield": "Farfield Radius",
    "Processus MPI": "MPI Processes",
    "Top N audit CFD": "CFD Audit Top N",
    "Chute CL max": "Max CL Drop",
    "Optimisation & Pareto": "Optimization & Pareto",
    "Polaires VLM 2D/3D": "2D/3D VLM Polars",
    "Génération": "Generation",
    "Incidence α (°)": "AoA α (°)",
    "Demi-envergure y (m)": "Semi-span y (m)",
    "Masse Totale (kg)": "Total Mass (kg)",
    "Finesse (L/D)": "Glide Ratio (L/D)",
    "Traînée CD": "Drag CD",
    "Portance CL": "Lift CL",
    "Queue : inactive": "Tail: inactive",
    "Réacteur : inactif": "Jet: inactive",
    "Masse et poussée pour la paire. Diamètres par moteur. SU2 modélise uniquement l’écoulement extérieur.": (
        "Mass and thrust for the pair. Diameters per motor. SU2 models external flow only."
    ),
}

_DYNAMIC_REPLACEMENTS: tuple[tuple[str, str], ...] = (
    ("Plan de coupe :", "Slice plane:"),
    ("Peigne (", "Rake ("),
    (" lignes | ", " lines | "),
    ("flux aperçu", "preview flow"),
    ("VLM + flux", "VLM + flow"),
    ("coupe)", "slice)"),
    ("Sonde (", "Probe ("),
    ("hors géométrie", "outside geometry"),
    ("Règle 3D :", "3D Ruler:"),
    ("Distance :", "Distance:"),
    ("Dérives ajustées", "Adjusted fins"),
    ("Priorité de la prochaine optimisation", "Next optimization priority"),
    ("Chargé (", "Loaded ("),
    (" — champ ", " — field "),
    ("Champ :", "Field:"),
    ("Palette :", "Colormap:"),
    ("Échelle :", "Range:"),
    ("Audit CFD terminé", "CFD audit complete"),
    ("Audit CFD ·", "CFD Audit ·"),
    ("Projet sauvegardé :", "Project saved:"),
    ("CPU système :", "System CPU:"),
    ("RAM système :", "System RAM:"),
    ("Arborescence Studio", "Studio process tree"),
    ("Processus Studio", "Studio process"),
    ("Enfants actifs :", "Active children:"),
    ("détaché en fenêtre indépendante", "detached into a separate window"),
    ("Recalage Δ=", "Recalibration Δ="),
    ("Activer / désactiver ", "Enable / disable "),
    ("Masse totale :", "Total mass:"),
    ("Centre de gravité", "Center of gravity"),
    ("Marge statique SM :", "Static margin SM:"),
    ("Queue :", "Tail:"),
    ("Polaires VLM :", "VLM Polars:"),
)


def normalize_language(lang: str | None, *, default: str = "fr") -> str:
    """Normalize a language code or label onto ``'fr'`` or ``'en'``."""
    if lang is None:
        return default
    key = str(lang).strip().lower()
    if not key:
        return default
    return _LANGUAGE_ALIASES.get(key, default)


def set_language(lang: str | None) -> str:
    """Set active UI language (``'fr'`` or ``'en'``) and return the normalized code."""
    global _CURRENT_LANGUAGE
    _CURRENT_LANGUAGE = normalize_language(lang, default="fr")
    return _CURRENT_LANGUAGE


def get_language() -> str:
    """Return the active UI language code (``'fr'`` or ``'en'``)."""
    return _CURRENT_LANGUAGE


def is_english() -> bool:
    """Return True when the active UI language is English."""
    return _CURRENT_LANGUAGE == "en"


def tr(text: str, **kwargs: Any) -> str:
    """Translate a French UI string into English when ``get_language() == 'en'``."""
    out = text
    if _CURRENT_LANGUAGE == "en" and text:
        exact = _FR_TO_EN.get(text)
        if exact is not None:
            out = exact
        else:
            for src, dst in _DYNAMIC_REPLACEMENTS:
                if src in out:
                    out = out.replace(src, dst)
    if kwargs:
        return out.format(**kwargs)
    return out


def translate_widget_tree(root: QWidget) -> None:
    """Recursively translate static widget labels, tooltips, headers, and items into English."""
    if not is_english():
        return
    from PySide6.QtWidgets import (
        QAbstractButton,
        QComboBox,
        QGroupBox,
        QLabel,
        QLineEdit,
        QTableWidget,
        QTabWidget,
        QTreeWidget,
        QWidget,
    )

    def _apply_one(widget: QWidget) -> None:
        if widget.property("i18nSkip"):
            return
        tip = widget.toolTip()
        if tip:
            widget.setToolTip(tr(tip))
        status_tip = widget.statusTip()
        if status_tip:
            widget.setStatusTip(tr(status_tip))
        win_title = widget.windowTitle()
        if win_title:
            widget.setWindowTitle(tr(win_title))

        if isinstance(widget, QLabel):
            txt = widget.text()
            if txt:
                widget.setText(tr(txt))
        elif isinstance(widget, QGroupBox):
            title = widget.title()
            if title:
                widget.setTitle(tr(title))
        elif isinstance(widget, QLineEdit):
            ph = widget.placeholderText()
            if ph:
                widget.setPlaceholderText(tr(ph))
        elif isinstance(widget, QAbstractButton):
            txt = widget.text()
            if txt:
                widget.setText(tr(txt))
        elif isinstance(widget, QComboBox):
            if widget.property("i18nTranslateItems"):
                for idx in range(widget.count()):
                    widget.setItemText(idx, tr(widget.itemText(idx)))
        elif isinstance(widget, QTabWidget):
            for idx in range(widget.count()):
                widget.setTabText(idx, tr(widget.tabText(idx)))
        elif isinstance(widget, QTableWidget):
            for col in range(widget.columnCount()):
                item = widget.horizontalHeaderItem(col)
                if item is not None:
                    item.setText(tr(item.text()))
        elif isinstance(widget, QTreeWidget):
            header = widget.headerItem()
            if header is not None:
                for col in range(widget.columnCount()):
                    if header.text(col):
                        header.setText(col, tr(header.text(col)))

            def _walk_tree_item(titem: Any) -> None:
                for col in range(widget.columnCount()):
                    val = titem.text(col)
                    if val:
                        titem.setText(col, tr(val))
                    tt = titem.toolTip(col)
                    if tt:
                        titem.setToolTip(col, tr(tt))
                for child_idx in range(titem.childCount()):
                    _walk_tree_item(titem.child(child_idx))

            for top_idx in range(widget.topLevelItemCount()):
                _walk_tree_item(widget.topLevelItem(top_idx))

        if hasattr(widget, "_title") and hasattr(widget, "_apply_expanded_state") and hasattr(widget, "is_expanded"):
            widget._title = tr(str(widget._title))
            widget._apply_expanded_state(bool(widget.is_expanded), animate=False)
        elif hasattr(widget, "formatted_text") and isinstance(label_val := getattr(widget, "label", None), str):
            widget.label = tr(label_val)  # type: ignore[attr-defined]
            widget.update()

    _apply_one(root)
    for child in root.findChildren(QWidget):
        _apply_one(child)
