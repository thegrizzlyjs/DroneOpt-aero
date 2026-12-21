# Historique de DroneOPT

## 1.0.2

- Correction du détachement de l’hélice propulsive sur l’architecture *Twin-Boom* dans l’onglet `CFD Tunnel` lors de l’activation du plan de coupe : lecture de `case_metadata.json`, transmission de `x_te_root`, `tail` et `propeller_cfg` à `load_flow_results` / `attach_propeller_mesh`, liaison de l’acteur hélice à l’Outliner et réapplication des couches actives (`plan de coupe`, `streamlines`, `iso-surface`).
- Correction de l’échelle des lignes de courant (*streamlines*) et du plan de coupe sur les candidats audités dans `CFD Tunnel` : priorité à `mesh_surface` (avec union de l’hélice et garde-fou farfield) dans `_active_scene_bounds()`, découpage local `clip_box` préservant les scalaires pour la coupe CFD, pas d’intégration RK45 affinés et utilisation de `_reference_scene_bounds()` pour les particules et barres d’outils.
- Ajout d’un sélecteur de langue modal au démarrage (`Français` / `English`, persisté dans `WorkspaceState.language`, surchargeable via `--lang` / `DRONEOPT_LANG`, non bloquant en mode headless) et couche i18n complète couvrant la TopBar, l’Outliner, `PropertiesEditor`, `AnalyticsDrawer`, `TimelineEditor`, `CFD Tunnel`, `CfdBatchDrawer`, `SolverSetupDialog` et les widgets personnalisés (`CollapsibleSection`, `StudioDragSlider`, `ProfileSelectorBar`).

## 1.0.1

- Restauration de la physique aérodynamique des lignes de courant dans le Studio (vortex lié suivant la flèche du quart de corde et le dièdre réel, correction du signe des tourbillons marginaux pour produire un vrai *downwash* aval et l'enroulement aux bouts d'aile/winglets, grille `32×40×24`, largeur par défaut du Peigne à `0.95` et test unitaire physique dédié).
- Amélioration du rendu des streamlines CFD SU2 et aperçu dans `viewport_3d.py` : pas d'intégration RK45 affinés, tubes lissés (`n_sides=10`, `smooth_shading=True`, `opacity=0.88`, spéculaire doux) et calibrage automatique des couleurs par percentiles `2 %–98 %` sur `Velocity_Magnitude`.
- Unification et tri des stations VLM `spanwise` (`y`/`cl` et `y_m`/`cl_local`) pour la modulation du champ aperçu et des flèches du Peigne.

## 1.0.0

### Bloc 10

- Priorités Équilibré, Docile, Autonomie et Vitesse pour NSGA-II. Séparation du choix de modèle et de la priorité de recherche.
- Préréglages civils, fuselage Twin-Boom, deux EDF intégrées, raccords des winglets et des dérives, inventaire de masse et contrôles de stabilité.
- Gestion de l’état du Studio, interruption des tâches, contrôles des données et reproductibilité des calculs.
- Détection et assistant d’installation des solveurs externes, contrôle des téléchargements et mode interne hors ligne.
- Calcul BEMT facultatif et conservation du modèle de Froude pour les anciens projets.
- Autotest, exécutable autonome multi-OS, empreintes SHA-256 et préparation de la distribution AGPL.
- Chargement différé du rendu 3D et du maillage, contrôle parallèle des bibliothèques sur macOS et chronométrage du démarrage.
- Fermeture des flux et récupération des processus CFD, migration vers la propriété `FEAS` de PyMOO et vérification des avertissements dans la chaîne de publication.

### Travaux antérieurs intégrés

- Bloc 9 · Studio natif, import de fiches techniques, arrière-corps multi-stations et modèles de propulsion électrique.
- Blocs précédents · géométrie paramétrique, VLM, optimisation multicritère, export CAO, préparation des cas CFD, contrôle du maillage et lecture VTU.

Les versions antérieures ne sont pas présentées comme des releases publiques en l’absence de tags de version.
