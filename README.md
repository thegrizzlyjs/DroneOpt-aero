# DroneOpt — optimisation d'aile volante

DroneOpt configure et optimise une aile volante par algorithme multi-objectifs NSGA-II (`pymoo`), avec évaluation aérodynamique VLM (`AeroSandbox`). L'application Streamlit permet de suivre le calcul, comparer les solutions du front de Pareto, examiner la géométrie en 3D et exporter le design retenu.

## Fonctionnalités

- **Conception et mission** : géométrie paramétrique en mode lisse à 11 variables ou mode historique à 16 variables, paramètres de mission, profil, propulsion et bornes de conception modifiables.
- **Masse et centrage** : estimation ou saisie de la masse structurale, inventaire des composants, baie et déplacement de batterie, vérification du centrage physique et du CG requis pour le trim. L'inventaire peut être chargé depuis ou enregistré dans `config_materiel.json`.
- **Aérodynamique et structure** : évaluation VLM, traînée de profil, estimation du décrochage, masse structurale et contraintes configurables. Les winglets sont optionnels.
- **Optimisation et compromis** : objectifs combinables (autonomie, finesse, stabilité, vitesse maximale, vitesse de décrochage et masse), suivi de progression, arrêt d'un calcul, exploration du front de Pareto et classement des designs selon les priorités et limites choisies.
- **Géométrie 3D et CAO** : visualisation du design, génération de géométrie/maillage et export des sections ainsi que du modèle STL.
- **CFD** : génération et suivi asynchrone de cas RANS k-ω SST, lecture de résultats VTU/VTK, visualisation de champs et comparaison des résultats VLM/CFD lorsqu'un résultat compatible est disponible.
- **Validation indépendante** : `droneopt.validation` réévalue un design avec des objets VLM natifs AeroSandbox et produit un rapport avec analyse de sensibilité.

## Installation et lancement

Python 3.11 est utilisé par la CI. Sur macOS, depuis la racine du dépôt :

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

Lancer l'interface dans un navigateur :

```bash
streamlit run app.py
```

Sur macOS, le lanceur suivant ouvre aussi l'application dans une fenêtre native :

```bash
python run_desktop.py
```

## Parcours conseillé

1. Dans **Projet**, renseignez mission, contraintes, plages de variables et inventaire matériel. Vérifiez les masses et coordonnées réelles avant d'activer une contrainte stricte de centrage.
2. Cliquez sur **Évaluer le design de départ** pour contrôler le calcul aérodynamique et identifier les contraintes déjà violées.
3. Dans **Optimisation**, choisissez les objectifs et le niveau d'effort, puis lancez le calcul. Les historiques et états des calculs sont conservés dans `runs/`.
4. Dans **Compromis**, explorez le front de Pareto, appliquez vos limites et sélectionnez le design à examiner.
5. Dans **Modèle 3D & CAO**, consultez la géométrie, chargez un résultat CFD ou lancez un cas si un solveur est disponible.
6. Dans **Export**, téléchargez le design retenu en JSON, les sections CAO en CSV et le maillage de l'aile en STL.

## Calculs CFD et visualisation

L'application recherche des solveurs locaux (notamment `SU2_CFD` et `simpleFoam`) et sait préparer les fichiers de cas et de maillage nécessaires. Des chemins d'exécution OpenFOAM via Docker ou WSL peuvent également être détectés selon l'environnement. Les cas et leurs résultats sont enregistrés dans `cfd_cases/`; la progression et les journaux sont consultables depuis l'interface. Un fichier d'exemple est fourni dans `data/sample_cfd_result.vtu`.

Un solveur CFD installé et fonctionnel est nécessaire pour obtenir un véritable résultat CFD. Sans solveur compatible, l'application peut préparer un cas prêt à l'emploi et proposer un mode de repli produisant des données synthétiques : ces données servent au test de l'interface, pas à valider l'aérodynamique. La visualisation VTU/VTK dépend du support graphique disponible sur la machine.

Pour lancer la validation indépendante d'un run existant :

```bash
python -m droneopt.validation --run-dir runs/NOM_DU_RUN --criterion endurance
```

Remplacez `runs/NOM_DU_RUN` par le dossier du calcul. Le critère peut être `endurance` ou `vmax`; par défaut, les rapports sont écrits dans le sous-dossier `independent_validation` du run.

## Tests

La suite couvre l'interface, les calculs, les exports 3D, la portabilité et le pipeline CFD. Pour les exécutions sans écran (comme dans la CI) :

```bash
PYVISTA_OFF_SCREEN=true VTK_SILENT_OUTPUT=1 python -m pytest tests/ -v
```

La CI exécute également ces tests sous Linux, macOS et Windows avec Python 3.11. Sur Linux, PyVista/Gmsh peuvent nécessiter les bibliothèques système OpenGL/X11 utilisées dans `.github/workflows/ci.yml`.

## Architecture

| Fichier | Rôle |
|---|---|
| `app.py` | Interface Streamlit : projet, optimisation, compromis, 3D/CAO, CFD et export |
| `run_desktop.py` | Lanceur macOS en fenêtre native |
| `droneopt/config.py` | Mission, géométrie, paramètres, contraintes, masses, winglets et objectifs |
| `droneopt/aero.py` | Modèle aérodynamique VLM, traînée de profil et estimation du décrochage |
| `droneopt/structure.py` | Estimation de masse et dimensionnement simplifié de la structure |
| `droneopt/evaluate.py` | Évaluation des designs, métriques et contraintes |
| `droneopt/optimizer.py` | Optimisation NSGA-II parallèle et persistance de la progression/historique |
| `droneopt/selection.py` | Analyse du front de Pareto et sélection d'un compromis |
| `droneopt/geometry.py` | Géométrie, sections CAO et export STL |
| `droneopt/geometry_3d.py` | Géométrie et maillages 3D, validation SU2 et visualisation CFD PyVista |
| `droneopt/cfd_runner.py` | Préparation, exécution, suivi et lecture des cas CFD |
| `droneopt/validation.py` | Validation VLM indépendante et analyse de sensibilité |
| `droneopt/service.py` | Orchestration entre interface, calculs, runs, CFD et exports |
| `droneopt/plots.py` | Graphiques et tableaux de métriques |
| `tests/` | Tests unitaires et d'intégration |

## Hypothèses et limites

- **Trim** : aucune gouverne n'est modélisée. Le modèle recherche le CG qui annule le moment au point de fonctionnement; ce CG doit respecter les contraintes et la marge statique demandée.
- **Traînée** : la traînée induite provient du VLM et la traînée de profil d'un modèle de frottement par bandes avec Reynolds local. Le modèle ne simule ni décollement ni bulbe laminaire.
- **Décrochage** : estimation de Schrenk corrigée par le vrillage et le Reynolds local; elle ne remplace pas un essai ou une analyse spécialisée.
- **Structure** : modèle simplifié de peau et de semelles de longeron. Étalonnez les propriétés et marges sur vos matériaux; une masse structurale sous-estimée peut favoriser des géométries irréalistes.
- **Masses et centrage** : les valeurs présentes dans `config_materiel.json` sont un point de départ à vérifier. Le bilan ne prouve pas que les composants peuvent être réellement installés aux coordonnées indiquées. Utilisez des mesures avant de conclure à la faisabilité du CG.
- **Winglets et configuration** : les winglets sont désactivés par défaut. Leur géométrie, leur masse et les autres hypothèses doivent être vérifiées pour le véhicule réel.
- **Domaine du modèle** : pas de fuselage ni d'empennage séparé; la vitesse maximale est calculée pour l'aile seule, sans traînée de braquage des gouvernes.
- **Validation** : les solutions optimisées exploitent les hypothèses du modèle. Vérifiez plusieurs finalistes avec un outil indépendant, un solveur CFD réel ou un essai en soufflerie avant toute décision de construction.

