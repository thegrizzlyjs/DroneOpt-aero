# DroneOpt — Flying Wing Optimizer

**DroneOpt** est un logiciel de conception, d'optimisation aéro-structurale multi-objectif et de validation CFD pour ailes volantes, doté d'une interface desktop native multi-plateforme (macOS, Linux, Windows).

> <!-- PHOTO 1 : Aperçu principal de l'application (Workspace Modeling avec l'aile volante en vue 3D, Outliner et Éditeur de propriétés) -->
> ![Aperçu de DroneOpt Studio 3D](docs/images/overview_studio.png)
> *Emplacement photo : Capture d'écran de l'interface principale (Workspace Modeling).*

---

## Fonctionnalités principales

- **Conception paramétrique 3D** : Modélisation d'ailes volantes (B-splines, cambrure, vrillage non-linéaire, profils réflexes), winglets, dérives verticales (`FinConfig` : aucune, centrale ou double dérive) et groupe propulsif arrière (`PropellerConfig` : cône ogival, moyeu et pales vrillées).
- **Bilan massique & stabilité** : Calcul automatique de la masse totale, des moments d'inertie ($I_{xx}, I_{yy}, I_{zz}$), du centre de gravité ($X_{CG}, Z_{CG}$), de la marge statique (SM cible entre 3 % et 8 %) et de la stabilité directionnelle ($C_{n_\beta}$).
- **Optimisation multi-objectif (NSGA-II)** : Couplage entre le solveur aérodynamique AeroSandbox (VLM + polaires 2D) et un algorithme génétique parallélisé avec suivi en direct du front de Pareto.
- **Soufflerie numérique CFD (Gmsh + SU2)** : Génération automatique du maillage volumique (API OpenCASCADE de Gmsh), simulation RANS via `SU2_CFD` (avec disque actuateur `MARKER_ACTDISK` pour l'hélice) et validation batch multi-candidats.
- **Interface Studio 3D (style Blender)** :
  - **4 Workspaces** : *Modeling*, *Optimization*, *CFD Tunnel*, *Export & Fab*.
  - **4 modes d'ombrage** : *Wireframe*, *Solid Clay*, *X-Ray* (visualisation interne et repères CG / foyer), *CFD Physics* (champs $C_p$, Mach, vitesse).
  - **Timeline / Dope Sheet** : Navigation dans l'historique des générations NSGA-II avec morphing 3D et animation des particules CFD.
- **Export CAO & Fabrication** : Export STL étanche (*watertight*) pour impression 3D, export STEP B-Rep, archive CFD autonome (`config.cfg`, `mesh.su2`) et rapport de synthèse (PDF / Markdown).

---

## Prérequis

### Dépendances Python
Les bibliothèques principales (listées dans `requirements.txt`) incluent :
- `PySide6 >= 6.6.0`
- `pyvistaqt >= 0.11.1`, `pyvista`
- `pyqtgraph >= 0.13.3`
- `qtawesome >= 1.3.0`
- `gmsh`
- `AeroSandbox`
- `pytest-qt >= 4.3.1` (pour les tests)

### Outils externes (optionnels — pour la CFD RANS)
- **Gmsh** (`gmsh` / `gmsh.exe`)
- **SU2** (`SU2_CFD`) et environnement MPI (`mpirun` ou `mpiexec`) accessibles dans le `PATH` système.

> **Note :** Si `SU2_CFD` n'est pas installé localement, DroneOpt reste 100 % fonctionnel pour la modélisation 3D, le solveur VLM, le bilan structural, l'optimisation NSGA-II et l'export CAO.

---

## Installation

1. **Cloner le dépôt** :
   ```bash
   git clone <URL_DU_REPO>
   cd droneopt
   ```

2. **Créer un environnement virtuel et installer les dépendances** :
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows

   pip install -r requirements.txt
   ```

3. **Vérifier l'installation (optionnel)** :
   ```bash
   pytest --tb=short -v tests/
   ```
   *(En environnement sans affichage graphique / CI : `QT_QPA_PLATFORM=offscreen pytest --tb=short -v tests/`)*

---

## Utilisation rapide

### 1. Lancer l'application Desktop
```bash
python run_desktop.py
```

### 2. Workflow type dans l'interface
1. **Configurer le drone (*Workspace Modeling*)** : Réglez la mission (vitesse, altitude, charge utile), la géométrie de l'aile, les winglets/dérives et l'hélice arrière via l'éditeur de propriétés. Vérifiez en temps réel les badges de **Marge Statique (SM)** et de **Masse Totale** dans le header.
   > <!-- PHOTO 2 : Vue X-Ray montrant l'ossature interne, les composants et les sphères CG / Foyer -->
   > ![Mode X-Ray et Bilan de Centrage](docs/images/xray_cg.png)
   > *Emplacement photo : Mode X-Ray avec visualisation du centre de gravité et du foyer aérodynamique.*

2. **Optimiser (*Workspace Optimization*)** : Lancez l'algorithme NSGA-II pour explorer le compromis finesse / masse / stabilité et suivez la convergence en direct sur les graphiques PyQtGraph ou via la *Timeline*.
   > <!-- PHOTO 3 : Workspace Optimization avec le front de Pareto PyQtGraph et la Timeline -->
   > ![Optimisation NSGA-II et Front de Pareto](docs/images/optimization_pareto.png)
   > *Emplacement photo : Workspace Optimization affichant les courbes de convergence et le front de Pareto.*

3. **Valider en soufflerie (*Workspace CFD Tunnel*)** : Sélectionnez les meilleurs candidats du front de Pareto, lancez le maillage Gmsh et le calcul `SU2_CFD`, puis inspectez les champs de pression ($C_p$), plans de coupe et lignes de courant (*streamlines*).
   > <!-- PHOTO 4 : Workspace CFD Tunnel avec champ Cp et lignes de courant autour de l'aile et de l'hélice -->
   > ![Soufflerie Numérique 3D](docs/images/cfd_tunnel.png)
   > *Emplacement photo : Post-traitement CFD 3D (champ de pression Cp et lignes de courant).*

4. **Exporter (*Workspace Export & Fab*)** : Générez le fichier `.stl` étanche (avec ou sans pales d'hélice) ou `.step` pour la fabrication, ou exportez le cas CFD et le rapport technique.
   > <!-- PHOTO 5 : Export STL étanche / impression 3D -->
   > ![Export CAO STL](docs/images/export_stl.png)
   > *Emplacement photo : Modèle 3D prêt pour l'export STL/STEP.*

### 3. Validation autonome en ligne de commande
Pour exécuter une analyse aérodynamique indépendante (polaires $CL, CD, C_m, C_n$) avec un inventaire de masse personnalisé :
```bash
python validation.py --mass-breakdown <chemin_fichier_masses>
```

---

## Architecture du projet

```text
droneopt/
├── run_desktop.py              # Point d'entrée de l'application desktop native
├── validation.py               # Script de validation aérodynamique autonome (CLI)
├── droneopt.spec               # Configuration PyInstaller (packaging multi-OS)
├── requirements.txt            # Dépendances Python
├── droneopt/
│   ├── config.py               # Dataclasses de configuration (PropellerConfig, FinConfig, etc.)
│   ├── geometry.py             # Définition paramétrique de l'aile (VLM)
│   ├── geometry_3d.py          # Reconstruction 3D, export STL/STEP, disque actuateur & maillage Gmsh
│   ├── structure.py            # Bilan massique (MassBreakdown), inerties et centrage
│   ├── aero.py                 # Solveur AeroSandbox (VLM) et dérivées de stabilité
│   ├── evaluate.py             # Fonction d'évaluation et garde-fous physiques
│   ├── optimizer.py            # Moteur d'optimisation NSGA-II
│   ├── cfd_runner.py           # Orchestration asynchrone Gmsh / SU2_CFD
│   ├── selection.py            # Classement hybride VLM + CFD du front de Pareto
│   ├── service.py              # Couche de service métier
│   └── desktop/                # Interface graphique native PySide6 / PyVistaQt / PyQtGraph
│       ├── main_window.py      # Fenêtre principale, header KPI et docks
│       ├── theme_blender.py    # Thème graphique QSS (Sombre / Clair)
│       ├── workspaces.py       # Gestionnaire des 4 Workspaces
│       ├── widgets/            # Composants UI (sliders, HUD, pie menu, timeline)
│       ├── editors/            # Outliner, Properties, Viewport 3D, Analytics, Timeline
│       └── tabs/               # Vues métier (Projet, Optimisation, Pareto CFD, 3D, Export)
└── tests/                      # Suite de tests unitaires, d'intégration et UI (pytest)
```
