# Historique de DroneOPT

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
