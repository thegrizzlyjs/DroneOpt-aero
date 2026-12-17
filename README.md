# DroneOPT 1.0.0 — conception aérodynamique civile

DroneOpt configure et optimise une aile volante par algorithme multi-objectifs NSGA-II (`pymoo`), avec évaluation aérodynamique VLM (`AeroSandbox`). Le Studio 3D natif PySide6 permet de suivre le calcul, comparer les solutions du front de Pareto, examiner la géométrie en 3D et exporter le design retenu.

## Fonctionnalités

- **Conception et mission** : géométrie paramétrique en mode lisse à 11 variables ou mode historique à 16 variables, paramètres de mission, profil, propulsion et bornes de conception modifiables.
- **Masse et centrage** : estimation ou saisie de la masse structurale, inventaire des composants, baie et déplacement de batterie, vérification du centrage physique et du CG requis pour le trim. L'inventaire peut être chargé depuis ou enregistré dans `config_materiel.json`.
- **Aérodynamique et structure** : évaluation VLM, traînée de profil, estimation du décrochage, masse structurale et contraintes configurables. Les winglets sont optionnels.
- **Optimisation et compromis** : objectifs combinables (autonomie, finesse, stabilité, vitesse maximale, vitesse de décrochage et masse), suivi de progression, arrêt d'un calcul, exploration du front de Pareto et classement des designs selon les priorités et limites choisies.
- **Géométrie 3D et CAO** : visualisation du design, génération de géométrie/maillage et export des sections ainsi que du modèle STL.
- **CFD** : génération et suivi asynchrone de cas RANS k-ω SST, lecture de résultats VTU/VTK, visualisation de champs et comparaison des résultats VLM/CFD lorsqu'un résultat compatible est disponible.
- **Validation indépendante** : `droneopt.validation` réévalue un design avec des objets VLM natifs AeroSandbox et produit un rapport avec analyse de sensibilité.

## Lancer DroneOPT 1.0.0

Dans les [versions publiées](https://github.com/thegrizzlyjs/OFPMOPS/releases), choisissez le fichier de votre système dès sa mise en ligne. Aucun environnement Python séparé n’est nécessaire. Comparez son empreinte avec `SHA256SUMS.txt` avant la première ouverture.

| Plateforme | Fichier | Vérification locale |
|---|---|---|
| Windows x64 | `droneopt-windows-x64.exe` | `Get-FileHash .\droneopt-windows-x64.exe -Algorithm SHA256` |
| macOS Apple Silicon | `droneopt-macos-arm64` | `shasum -a 256 droneopt-macos-arm64` |
| Linux x86_64 | `droneopt-linux-x86_64` | `sha256sum droneopt-linux-x86_64` |

Ouvrez l’exécutable sous Windows. Sur macOS ou Linux, donnez-lui le droit d’exécution si nécessaire avec `chmod +x droneopt-macos-arm64` ou `chmod +x droneopt-linux-x86_64`, puis lancez-le. À chaque démarrage, le binaire mono-fichier extrait ses bibliothèques dans un répertoire temporaire. Les pilotes graphiques et bibliothèques système restent nécessaires. Les builds actuels ne bénéficient pas d’une signature de distribution Windows ou d’une notarisation Apple.

Pour travailler depuis les sources, lancez `uv sync --locked` puis `uv run python -m droneopt`. Les options `--version` et `--self-test` fonctionnent aussi sur les binaires. L’autotest hors ligne contrôle les ressources, le calcul, un export STL et les quatre profils dans le Studio. Un code de sortie 1 indique un échec.

![Aile à deux EDF intégrées, vue arrière et raccord de winglet](docs/apercu-bireacteur.png)

## Modèles internes hors ligne

Le Studio permet de travailler sans SU2 ni OpenFOAM. L’aile utilise un modèle VLM et l’arrière-corps peut suivre une loi quintique C². Pour une hélice, choisissez **BEMT** dans les réglages de propulsion pour calculer les efforts par éléments de pale. Le disque de Froude reste la valeur par défaut des projets sans choix explicite. Les EDF suivent un modèle dédié. Les hypothèses et la [comparaison numérique](#modèle-bemt) bornent l’interprétation des résultats.

## Choisir un modèle et une priorité d’optimisation

Choisissez **Préréglages → Drone à deux réacteurs intégrés**. Dans le panneau de propulsion, **Deux EDF intégrées à l’aile** active la paire de turbines électriques carénées et **Entraxe EDF** règle leur écartement. Les diamètres concernent chaque moteur. La poussée et la masse sèche indiquées sont celles de la paire.

Le [rendu du Studio](docs/apercu-bireacteur.png) montre les deux sorties arrière et le raccord des winglets. La vue **X-Ray** révèle les moteurs. L’optimisation et les exports utilisent le corps central épaissi. L’entraxe reste fixe pendant la recherche. SU2 traite uniquement l’écoulement extérieur sans poussée. Voir les [limites du modèle](#deux-edf-intégrées).

Pour une aile à hélice arrière et empennage en H, choisissez **Préréglages → Endurance Twin-Boom**. Le panneau **Fuselage et empennage** permet de choisir **Twin-Boom** et de régler la longueur avant, le diamètre, la longueur et l’entraxe des poutres ainsi que les dimensions de l’empennage. [Voir le rendu du Studio](docs/apercu-twin-boom.png) et [les limites du modèle](#endurance-twin-boom).

Les quatre boutons de la barre supérieure et du tiroir **Optimization** règlent la priorité du prochain lancement de NSGA-II. Ils conservent le modèle 3D, le préréglage, les objectifs cochés, les plages de recherche et le point Pareto affiché. Une optimisation en cours garde sa priorité initiale.

| Priorité | Finesse | Autonomie | Vitesse | Docilité |
|---|---:|---:|---:|---:|
| Équilibré | 30 % | 25 % | 25 % | 20 % |
| Docile | 10 % | 15 % | 10 % | 65 % |
| Autonomie | 25 % | 60 % | 5 % | 10 % |
| Vitesse | 15 % | 5 % | 70 % | 10 % |

Lors des tournois de sélection des parents, ces poids départagent les candidats admissibles de même rang Pareto. Sans priorité, NSGA-II conserve sa sélection habituelle. Le fichier `job.json` de chaque calcul conserve la priorité sous `algo.profile`. La docilité combine la proximité de 8 % de marge statique (40 %), la stabilité directionnelle Cnβ (30 %) et une faible vitesse de décrochage (30 %). Les critères constants ou incomplets ne départagent personne.

## Interpréter les résultats

### Modèle BEMT

La loi de corde et le pas sont communs au calcul et à la CAO. Le calcul en vol axial positif équilibre les efforts des sections avec les flux de quantité de mouvement axiale et tangentielle. La discrétisation utilise 32 anneaux, une correction de pertes en bout et une polaire analytique saturée. Voir les [équations de référence de la BEMT](https://pybemt.readthedocs.io/en/latest/theory.html). Le modèle construit une courbe normalisée à 1 m/s et 1 kg/m³ puis interpole la puissance d’arbre en fonction de la poussée. En mode BEMT, le rendement de mission représente la chaîne électrique en amont de l’arbre.

Le calcul écarte les sections dont le résidu d’induction dépasse 10⁻⁵, les incidences absolues à partir de 28° et les vitesses résultantes de bout de pale à partir de 260 m/s. Ces limites de calcul sont conventionnelles. Les effets de Reynolds sur les polaires, le fonctionnement statique, le décrochage détaillé et les interactions avec le fuselage ne sont pas étalonnés.

Sur l’hélice du préréglage Twin-Boom, pour 2 N, 16 m/s et 1,225 kg/m³, les puissances d’arbre obtenues à 16, 32 et 64 anneaux valent 48,203 W, 48,208 W et 48,213 W. Au point de croisière initial du préréglage, le rapport puissance utile sur puissance électrique hors avionique passe de 0,515 avec Froude à 0,369 avec la BEMT. Cette comparaison mesure la sensibilité aux hypothèses. Une qualification physique demanderait des données de banc.

### Deux EDF intégrées

Le Studio, le calcul aérodynamique et les exports utilisent les mêmes sections du corps central. Le bilan de masse simplifié répartit la masse de la paire symétriquement de part et d’autre du centre et tient compte de l’entraxe dans les inerties. Si l’inventaire détaillé est actif, vérifier les masses et les positions renseignées dans celui-ci.

NSGA-II fait varier la géométrie de l’aile pour la motorisation choisie. Le modèle électrique estime les performances à partir des caractéristiques de la paire. Le contrôle géométrique écarte les configurations dont les sorties sont obstruées. Les sorties arrière sont représentées par des évidements. En l’absence de prises d’air, aucun conduit traversant ne relie une entrée aux sorties. SU2 modélise l’écoulement extérieur sans poussée et ne valide donc ni le débit interne ni les performances propulsives. Un calcul terminé sans convergence ne permet pas de confirmer les coefficients aérodynamiques.

### Endurance Twin-Boom

Le préréglage associe une aile de 2 m, un fuselage central continu, une hélice propulsive et deux poutres portant un empennage en H. La longueur avant se mesure du nez au bord de fuite à l’emplanture. La longueur de queue va de ce bord de fuite à la face arrière du fuselage. Le diamètre de poutre correspond à la section nominale, hors raccords profilés.

Le modèle de coque estime les masses et les inerties à partir des sections utilisées par le Studio et la CAO. La traînée de frottement est une approximation globale sur les surfaces des composants, sans retrancher les intersections. Le VLM représente séparément les deux demi-surfaces du stabilisateur et les deux dérives. NSGA-II fait varier les paramètres de l’aile en conservant les réglages du fuselage et de l’empennage. Les contrôles d’encombrement écartent notamment un disque d’hélice trop large pour l’entraxe ou placé au niveau de l’empennage. Ils ne constituent pas une analyse exhaustive des collisions ni une validation en vol.

L’export STL avec hélice conserve deux pièces fermées pour le préréglage, la cellule et l’hélice avec son moyeu.

### Ancrage des doubles dérives

En mode double, les réglages X et Y donnent la position souhaitée du bord d’attaque de l’emplanture. Sur chaque aile, le logiciel recherche une zone commune aux sections couvertes par le pied de dérive, avec une réserve de 5 % à l’avant et de 8 % à l’arrière. Ces marges géométriques limitent l’ancrage dans les zones très minces. Le calcul ajuste d’abord X, puis rapproche les deux dérives du centre si nécessaire, sans changer leur corde. Le Studio indique les coordonnées retenues lorsque le placement change. Les réglages saisis restent disponibles pour le candidat suivant.

L’ancrage tient compte du vrillage, du profil et de l’épaisseur locale. Le calcul contrôle les sommets du contour de base entre intrados et extrados. Si le montage est impossible, le candidat est déclaré invalide et le Studio masque les dérives en affichant la raison. Ce contrôle géométrique ne dimensionne pas les fixations mécaniques.

[Voir le raccord en aperçu Cp et en vue solide](docs/apercu-derives.png)

### Comparer un front enregistré

Le classement hors ligne avec `select_profile` utilise le rapport CL/CD pour la finesse, CL^1,5 × η/CD pour l’autonomie relative et V/CD pour la vitesse. Pour la docilité, il combine la marge statique, Cnβ et la réserve au décrochage. En cas d’égalité, la méthode TOPSIS départage les solutions avant de retenir l’ordre du front.

Les anciens historiques peuvent mélanger les coefficients de traînée à la vitesse de croisière et à celle d’endurance. Relancez le calcul pour obtenir des données homogènes. Le modèle de trim recherche la position du centre de gravité. Le contrôle de braquage nécessite des mesures et une limite dans la même unité.

## Détecter ou installer un solveur facultatif

Au démarrage du Studio, la vérification des solveurs s’exécute en arrière-plan. Si SU2 est absent, trop ancien ou inutilisable, le Studio propose l’assistant. Pour le rouvrir, choisissez **CFD Tunnel → Installer CFD**. La commande **Vérifier à nouveau** permet de détecter une installation effectuée pendant la session.

1. Consultez l’état, la version et le mode d’exécution des deux solveurs. Survolez chaque état pour voir le chemin de l’exécutable.
2. Sélectionnez **SU2** ou **OpenFOAM**. Le dialogue indique la source, son empreinte et le volume à prévoir. L’installation ne démarre qu’après un clic sur **Installer le solveur sélectionné**.
3. Suivez la progression et le journal. Après vérification, cliquez sur **Utiliser les solveurs vérifiés**. **Annuler et continuer avec VLM/BEMT** rend immédiatement la main au calcul interne. Un transfert en cours s’arrête au prochain contrôle d’annulation. Le moteur Docker peut conserver les couches déjà reçues.

### SU2

La version de référence retenue pour les audits est [SU2 8.6.0](https://github.com/su2code/SU2/releases/tag/v8.6.0). Le Studio cherche une version 8.6 ou supérieure. Cette limite est un choix de compatibilité de l’application. La sonde exécute `SU2_CFD --help` sans lancer de simulation.

| Plateforme | Archive sélectionnée | Volume décompressé approximatif |
|---|---|---:|
| Linux x86-64 | linux64-omp | 82 Mo |
| Windows x86-64 | win64-omp | 87 Mo |
| Mac Intel | macos64 | 59 Mo |
| Mac Apple Silicon | macos64 avec Rosetta | 59 Mo |

Sur Apple Silicon, une installation native opérationnelle est utilisable directement. Le catalogue de cette version ne contient pas de ZIP natif ARM64 vérifié. Prévoyez 125 Mo libres pour le téléchargement et l’extraction. L’assistant compare le SHA-256 du flux à l’empreinte embarquée avant toute extraction, refuse les chemins dangereux et les liens symboliques, puis teste le binaire avant de publier le répertoire. Il vérifie encore le binaire à son emplacement définitif.

Les installations locales se trouvent sous `~/.local/share/droneopt/solvers/` sur macOS et Linux ou `%LOCALAPPDATA%\\droneopt\\solvers\\` sur Windows. L’ancien répertoire `~/.droneopt/solvers/` reste détectable. L’assistant n’écrase pas une installation existante. Il met à jour les variables de la session sans modifier les profils du shell.

### OpenFOAM

L’installation proposée utilise [l’image OpenCFD](https://hub.docker.com/r/opencfd/openfoam-default) identifiée par son empreinte SHA-256. Docker doit être installé et démarré. Le transfert représente environ 386 à 478 Mo selon l’architecture, auxquels s’ajoute l’espace nécessaire aux couches décompressées. Le journal affiche les opérations Docker. La vérification lance `simpleFoam -help` dans un conteneur temporaire sans réseau. Les audits Top N du Studio restent spécifiques à SU2. OpenFOAM est destiné aux cas compatibles avec ce moteur.

La détection examine les variables `SU2_RUN`, `SU2_HOME`, `FOAM_APPBIN`, `WM_PROJECT_DIR` et `FOAM_RUN`, puis le PATH, les dépôts applicatifs et les répertoires système. Selon la plateforme, elle consulte Homebrew, les bases de paquets Debian, RPM ou Pacman, le registre Windows, Winget et les distributions Ubuntu sous WSL2. La détection seule n’installe aucun paquet. Les sondes exécutent les programmes trouvés dans ces emplacements. Utilisez des répertoires de confiance.

## Compiler un exécutable autonome

```bash
uv sync --locked
uv run python packaging/build_onefile.py --verify
```

La commande vérifie l’autotest, la version et huit évaluations NSGA-II dans un répertoire isolé. Elle dépose le fichier natif et son empreinte dans `dist/`. Le délai de 20 s couvre les imports applicatifs et les contrôles Python. Le temps de lancement complet est mesuré séparément. La ligne `Bootloader + extraction + initialisation Python` mesure le délai avant le point d’entrée Python. La ligne `--self-test wall` inclut aussi le nettoyage final. Les sous-étapes parallèles se recouvrent, leurs temps ne doivent donc pas être additionnés.

Sur macOS, des processus auxiliaires contrôlent en parallèle les dépendances natives extraites pendant que le processus principal prépare le Studio. Leur nombre est limité à douze et au nombre de processeurs logiques disponibles. L’autotest chronomètre aussi leur arrêt. Si ce contrôle échoue, le lancement interactif peut reprendre avec le chargement standard. La validation de publication, elle, échoue.

Le [workflow de distribution](.github/workflows/release.yml) produit des artefacts de test sur demande. Un tag de version concordant déclenche la publication des trois exécutables et du manifeste après succès des contrôles multi-OS.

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
QT_QPA_PLATFORM=offscreen PYVISTA_OFF_SCREEN=true uv run pytest -W error -v tests/
```

La CI de développement utilise Python 3.11. Le workflow de distribution compile et vérifie les exécutables avec Python 3.15 sur Linux, macOS et Windows. Sur Linux, PyVista/Gmsh peuvent nécessiter les bibliothèques système OpenGL/X11 utilisées dans `.github/workflows/ci.yml`.

## Architecture

| Fichier | Rôle |
|---|---|
| `droneopt/__main__.py`, `run_desktop.py` | Lanceurs du Studio 3D natif |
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
| `tests/` | Tests unitaires et d'intégration |

## Hypothèses et limites

- **Trim** : aucune gouverne n'est modélisée. Le modèle recherche le CG qui annule le moment au point de fonctionnement; ce CG doit respecter les contraintes et la marge statique demandée.
- **Traînée** : la traînée induite provient du VLM et la traînée de profil d'un modèle de frottement par bandes avec Reynolds local. Le modèle ne simule ni décollement ni bulbe laminaire.
- **Décrochage** : estimation de Schrenk corrigée par le vrillage et le Reynolds local; elle ne remplace pas un essai ou une analyse spécialisée.
- **Structure** : modèle simplifié de peau et de semelles de longeron. Étalonnez les propriétés et marges sur vos matériaux; une masse structurale sous-estimée peut favoriser des géométries irréalistes.
- **Masses et centrage** : les valeurs présentes dans `config_materiel.json` sont un point de départ à vérifier. Le bilan ne prouve pas que les composants peuvent être réellement installés aux coordonnées indiquées. Utilisez des mesures avant de conclure à la faisabilité du CG.
- **Winglets et configuration** : les winglets sont désactivés par défaut. Leur géométrie, leur masse et les autres hypothèses doivent être vérifiées pour le véhicule réel.
- **Domaine du modèle** : la présence d’un arrière-corps ou d’un empennage dans la vue 3D ne garantit pas la modélisation de toutes les interactions aérodynamiques. La traînée de braquage des gouvernes est absente.
- **Validation** : les solutions optimisées exploitent les hypothèses du modèle. Vérifiez plusieurs finalistes avec un outil indépendant, un solveur CFD réel ou un essai en soufflerie avant toute décision de construction.


## Licence et citation

Projet civil de [thegrizzlyjs](https://github.com/thegrizzlyjs) sous [AGPL-3.0-or-later](LICENSE). Consultez les [notices des dépendances](THIRD_PARTY_NOTICES.md), les [conventions de contribution](CONTRIBUTING.md), l’[historique](CHANGELOG.md) et les [métadonnées de citation](CITATION.cff).
