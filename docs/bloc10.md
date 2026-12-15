# Vérification scientifique et limites du Bloc 10

## Priorités du Studio

La priorité choisie dans le Studio intervient dans le tournoi de sélection des parents NSGA-II entre individus admissibles de même rang. Les critères sont normalisés sur la population admissible de la génération. Le moteur privilégie une finesse, une autonomie et une vitesse maximale élevées. La docilité combine la proximité de 8 % de marge statique (40 %), un Cnβ élevé (30 %) et une faible vitesse de décrochage (30 %). Un critère incomplet ou constant ne départage personne. À égalité, la sélection standard de NSGA-II s’applique. Le calcul du front de Pareto reste fondé sur les objectifs du projet.

## Classement hors ligne d’un front avec `select_profile`

La fonction indépendante compare les lignes d’un même front. Il lit en priorité les coefficients recalés par CFD. Il écarte les lignes explicitement invalides, infaisables ou rejetées par l’audit. Pour chaque grandeur commune, la normalisation soustrait le minimum et divise par l’étendue. Un critère constant ou incomplet ne départage personne.

| Grandeur | Calcul avant normalisation | Convention |
|---|---|---|
| Finesse | CL / CD | Coefficients sans dimension au même point de vol |
| Autonomie | CL^1,5 × η / CD | Indicateur d’endurance relative en vol horizontal |
| Vitesse | V / CD | Vitesse vraie en m/s, avant normalisation |
| Marge statique | 1 − abs(SM − 0,08) / 0,08 | SM positive si le foyer est derrière le CG, fraction de corde moyenne aérodynamique |
| Stabilité directionnelle | Cnβ | Dérivée du coefficient de lacet par radian de dérapage |
| Réserve au décrochage | 1 − CL / CLmax | Coefficients de l’aile entière |

La docilité combine les trois dernières lignes normalisées à 40 %, 30 % et 30 %. Les quatre poids du profil s’appliquent ensuite à la finesse, à l’autonomie, à la vitesse et à la docilité. Le score perd 1 000 points si le CG est hors limites ou si la valeur absolue du braquage dépasse sa limite. Si tous les scores sont négatifs, la fonction ne renvoie aucun indice. Les égalités sont départagées par la proximité relative TOPSIS dans l’espace pondéré, puis par l’ordre du front. Cette méthode ne garantit pas un genou géométrique.

Le point de croisière vérifie q = ρV²/2, L = q S CL et D = q S CD avec q en Pa, S en m² et les efforts en N. Les nouveaux historiques séparent CD_cruise de CD au point d’endurance. En électrique, η = D V / (Pélec − Pavionique), avec les puissances en W. Pour un ancien historique sans rendement, le facteur vaut 1. La vitesse peut être reconstruite par le produit du rapport de décrochage et de la vitesse de décrochage. Un ancien fichier sans CD_cruise reprend CD, ce qui peut mélanger deux points de vol. Relancer le calcul pour une comparaison homogène.

Le modèle de trim courant recherche la position du CG. Il ne prédit pas le braquage de profondeur. Le contrôle de braquage ne s’applique donc qu’aux jeux de données fournissant cet angle et sa limite dans la même unité. Pour un planeur ou une turbine à carburant, ne pas interpréter le score électrique comme une durée en minutes. Une estimation de durée requiert aussi la masse, la surface, la densité et l’énergie utilisable.

## Deux EDF intégrées

Le Studio, le calcul aérodynamique et les exports utilisent les mêmes sections du corps central. Le bilan de masse simplifié répartit la masse de la paire symétriquement de part et d’autre du centre et tient compte de l’entraxe dans les inerties. Si l’inventaire détaillé est actif, vérifier les masses et les positions renseignées dans celui-ci.

NSGA-II fait varier la géométrie de l’aile pour la motorisation choisie. Le modèle électrique estime les performances à partir des caractéristiques de la paire. Le contrôle géométrique écarte les configurations dont les sorties sont obstruées. Les sorties arrière sont représentées par des évidements. En l’absence de prises d’air, aucun conduit traversant ne relie une entrée aux sorties. SU2 modélise l’écoulement extérieur sans poussée et ne valide donc ni le débit interne ni les performances propulsives. Un calcul terminé sans convergence ne permet pas de confirmer les coefficients aérodynamiques.

## Endurance Twin-Boom

Le préréglage associe une aile de 2 m, un fuselage central continu, une hélice propulsive et deux poutres portant un empennage en H. La longueur avant se mesure du nez au bord de fuite à l’emplanture. La longueur de queue va de ce bord de fuite à la face arrière du fuselage. Le diamètre de poutre correspond à la section nominale, hors raccords profilés.

Le modèle de coque estime les masses et les inerties à partir des sections utilisées par le Studio et la CAO. La traînée de frottement est une approximation globale sur les surfaces des composants, sans retrancher les intersections. Le VLM représente séparément les deux demi-surfaces du stabilisateur et les deux dérives. NSGA-II fait varier les paramètres de l’aile en conservant les réglages du fuselage et de l’empennage. Les contrôles d’encombrement écartent notamment un disque d’hélice trop large pour l’entraxe ou placé au niveau de l’empennage. Ils ne constituent pas une analyse exhaustive des collisions ni une validation en vol.

L’export STL avec hélice conserve deux pièces fermées pour le préréglage, la cellule et l’hélice avec son moyeu.

## Ancrage des doubles dérives

En mode double, les réglages X et Y donnent la position souhaitée du bord d’attaque de l’emplanture. Sur chaque aile, le logiciel recherche une zone commune aux sections couvertes par le pied de dérive, avec une réserve de 5 % à l’avant et de 8 % à l’arrière. Ces marges géométriques limitent l’ancrage dans les zones très minces. Le calcul ajuste d’abord X, puis rapproche les deux dérives du centre si nécessaire, sans changer leur corde. Le Studio indique les coordonnées retenues lorsque le placement change. Les réglages saisis restent disponibles pour le candidat suivant.

L’ancrage tient compte du vrillage, du profil et de l’épaisseur locale. Le calcul contrôle les sommets du contour de base entre intrados et extrados. Si le montage est impossible, le candidat est déclaré invalide et le Studio masque les dérives en affichant la raison. Ce contrôle géométrique ne dimensionne pas les fixations mécaniques.

[Voir le raccord en aperçu Cp et en vue solide](apercu-derives.png)

## Contrôle des bases de départ

Les valeurs ci-dessous proviennent de l’évaluation de chaque vecteur initial par le modèle interne. Les cinq exemples respectent leurs contraintes numériques. Les résultats décrivent les hypothèses du logiciel et ne constituent pas une qualification en vol.

| Base | Envergure (m) | V (m/s) | SM (% CMA) | CL | CD en croisière |
|---|---:|---:|---:|---:|---:|
| Biréacteur EDF intégré | 1,60 | 16 | 8,23 | 0,36654 | 0,02532 |
| Ancien FPV | 1,15 | 14 | 8,31 | 0,19111 | 0,02669 |
| Planeur haute stabilité | 2,20 | 16 | 8,74 | 0,30193 | 0,01867 |
| Endurance Twin-Boom | 2,00 | 16 | 5,67 | 0,35374 | 0,02601 |
| Aile rapide | 1,20 | 24 | 7,21 | 0,20412 | 0,01916 |

Pour reproduire le contrôle, lancer les commandes suivantes à la racine du dépôt.

```bash
uv run ruff check .
uv run mypy --strict droneopt/
QT_QPA_PLATFORM=offscreen uv run pytest --tb=short -v tests/
uv run ruff check --select C901 droneopt/
```

La dernière commande est un contrôle supplémentaire du nombre de branches. Elle identifie 65 fonctions au-dessus du seuil McCabe de 10. Les principales concentrations se trouvent dans l’exécution CFD, la génération des configurations SU2 et l’évaluation des designs. Les bibliothèques scientifiques externes partiellement typées nécessitent encore des conversions explicites et des interfaces locales dans `typings/`. La vérification statique ne prouve pas l’exactitude des modèles physiques.

## Références de méthode

- C. L. Hwang et K. Yoon, *Multiple Attribute Decision Making*, Springer, 1981. Méthode de proximité au point idéal.
- J. D. Anderson, *Aircraft Performance and Design*, McGraw-Hill, 1999. Vol horizontal, puissance requise et endurance.
- B. Etkin et L. D. Reid, *Dynamics of Flight*, 3e édition, Wiley, 1996. Marges et dérivées de stabilité.

Les poids des profils et la cible de 8 % relèvent du cahier des charges du Bloc 10.

## Audit du code et du Studio

La commande `uv run pytest -q tests/test_bloc10_audit.py` contrôle les interceptions génériques, les imports de l’ancien framework, les imports relatifs et les cycles au chargement des modules. Les imports dynamiques et les symboles chargés par les extensions natives échappent à ce graphe statique. Ruff vérifie entre autres les noms non définis, les imports inutilisés et certaines affectations inutilisées. Ces vérifications ne prouvent pas l’absence de tout code mort.

Chaque dossier de calcul contient un fichier `seeds.json` qui consigne les graines Python, NumPy, échantillonnage latin et pymoo. Le test de répétabilité compare les octets de deux fichiers `history.csv` produits par deux générations de quatre candidats avec un seul processus de calcul. Il ne compare pas les durées, les horodatages ni les sorties de différentes architectures ou versions de BLAS.

La convention géométrique est X vers l’arrière, Y vers l’aile droite et Z vers le haut. Les dérivées sont exprimées par radian. Le trim utilise les radians en interne et conserve une valeur en degrés pour les interfaces existantes. AeroSandbox requiert des degrés à son entrée. Les interfaces historiques de géométrie, de propulsion et de validation indépendante conservent aussi des angles en degrés. Le contrôle de pression dynamique rejette les valeurs non finies ou inférieures ou égales à 10⁻⁹ Pa.

Les indicateurs de stabilité exigent Cmα négatif et SM positive, puis Cnβ positif et Clβ négatif quand les dérivées latérales sont disponibles. Une alerte signale les signes incompatibles. Les contraintes configurables de l’optimiseur restent distinctes de ce diagnostic. Le CD de référence VLM additionne CD0 et CDi. La comparaison CFD utilise le CD calculé par le solveur sans lui ajouter à nouveau CD0. Le dépôt ne fournit pas de modèle d’ingestion de couche limite ni d’interpolation de tables XFoil.

Les fichiers de travail Gmsh et les écritures temporaires de l’optimiseur et de l’état Qt sont isolés dans des répertoires temporaires. Le maillage SU2 d’un cas exporté ou réutilisable reste un livrable. Les historiques, journaux et résultats restent sur disque. Un arrêt brutal du système peut interrompre le nettoyage.

### Contraste des textes du thème sombre

| Usage | Teinte | Fond #303030 | Fond #242424 |
|---|---|---:|---:|
| Principal | #E6E6E6 | 10,57 | 12,44 |
| Secondaire | #9E9E9E | 4,93 | 5,79 |
| Succès | #6BBF4E | 5,77 | 6,79 |
| Avertissement | #E87D0D | 4,63 | 5,45 |
| Erreur | #FF8585 | 5,62 | 6,61 |

Les rapports sont calculés à partir des luminances relatives sRGB. Ce contrôle porte sur les cinq couleurs de texte du thème. Les surcharges locales, les icônes et les états de survol nécessitent une inspection séparée.

La version 2 de `workspace_state.json` accepte les fichiers de version 1, y compris les anciens noms `workspace` et `splitter_sizes`. Le Studio vérifie les valeurs, applique les valeurs par défaut nécessaires et enregistre la nouvelle version à la sauvegarde suivante. Un fichier de version inconnue déclenche le retour aux réglages par défaut.

## Modèle BEMT

La loi de corde et le pas sont communs au calcul et à la CAO. Le calcul en vol axial positif équilibre les efforts des sections avec les flux de quantité de mouvement axiale et tangentielle. La discrétisation utilise 32 anneaux, une correction de pertes en bout et une polaire analytique saturée. Voir les [équations de référence de la BEMT](https://pybemt.readthedocs.io/en/latest/theory.html). Le modèle construit une courbe normalisée à 1 m/s et 1 kg/m³ puis interpole la puissance d’arbre en fonction de la poussée. En mode BEMT, le rendement de mission représente la chaîne électrique en amont de l’arbre.

Le calcul écarte les sections dont le résidu d’induction dépasse 10⁻⁵, les incidences absolues à partir de 28° et les vitesses résultantes de bout de pale à partir de 260 m/s. Ces limites de calcul sont conventionnelles. Les effets de Reynolds sur les polaires, le fonctionnement statique, le décrochage détaillé et les interactions avec le fuselage ne sont pas étalonnés.

Sur l’hélice du préréglage Twin-Boom, pour 2 N, 16 m/s et 1,225 kg/m³, les puissances d’arbre obtenues à 16, 32 et 64 anneaux valent 48,203 W, 48,208 W et 48,213 W. Au point de croisière initial du préréglage, le rapport puissance utile sur puissance électrique hors avionique passe de 0,515 avec Froude à 0,369 avec la BEMT. Cette comparaison mesure la sensibilité aux hypothèses. Une qualification physique demanderait des données de banc.
