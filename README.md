# Forme optimale d'une aile volante

Optimisation multi-objectifs (NSGA-II) d'une aile volante à 16 variables, évaluée par VLM (AeroSandbox),
avec modèle de masse structurale, trim par position du CG et interface graphique pour choisir le compromis.

## Installation (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python -m pytest tests -v            # tests d'intégration AeroSandbox réel et UI Streamlit
streamlit run app.py
```

## Lancer en fenêtre native

```bash
source .venv/bin/activate
python run_desktop.py
```

Cette commande lance Streamlit comme serveur local invisible et ouvre l'application dans une fenêtre macOS native.

## Vérifier AeroSandbox et les tests

Les tests aérodynamiques utilisent AeroSandbox réel. Avant de lancer un long calcul :

1. Onglet Projet, bouton « Évaluer le design de départ » : doit retourner des valeurs plausibles
   (CL de croisière 0,2 à 0,5 ; finesse 10 à 25 ; marge statique de quelques %).
2. Si une erreur apparaît, elle est affichée telle quelle. Les points les plus probables : noms de clés
   renvoyées par `VortexLatticeMethod.run()` (`aero.py`, fonction `_vlm`) et signature des constructeurs
   selon votre version d'AeroSandbox.
3. Vérifiez le signe de Cm / de la marge statique sur un cas connu (aile à flèche positive et vrillage négatif :
   marge statique positive attendue).

## Architecture

| Fichier | Rôle |
|---|---|
| `droneopt/config.py` | 11 variables smooth / 16 legacy, mission, contraintes, inventaire de masses, winglets |
| `droneopt/geometry.py` | profil paramétrique, géométrie AeroSandbox, surfaces optionnelles de winglets, maillage STL |
| `droneopt/structure.py` | masse : peau + semelles de longeron (résistance et rigidité), point fixe sur la masse |
| `droneopt/aero.py` | traînée de profil par bandes, estimation du décrochage, 3 calculs VLM et trim par CG |
| `droneopt/evaluate.py` | métriques, contraintes (14, nouvelles contraintes optionnelles), objectifs |
| `droneopt/optimizer.py` | NSGA-II parallèle, historique complet, arrêt propre |
| `droneopt/selection.py` | front de Pareto, filtres, classement selon vos priorités |
| `app.py` | interface : Projet, Optimisation, Compromis, Export |

## Ce que le modèle fait, et ne fait pas

- **Trim** : pas de gouverne modélisée. Pour chaque design, le CG qui annule le moment au CL de croisière est calculé ;
  il doit tomber dans la plage autorisée (contrainte) et donner la marge statique demandée.
- **Traînée** : induite par VLM + traînée de profil par frottement (Reynolds local de chaque bande). Ni décollement ni bulbe laminaire.
- **Décrochage** : estimation de Schrenk avec correction de vrillage, Reynolds local. C'est une approximation :
  validez les finalistes par CFD ou soufflerie.
- **Structure** : modèle simplifié, à étalonner sur vos matériaux (`Mission` : masse surfacique, contrainte, module, majoration).
  Sans cet étalonnage, l'optimiseur favorisera des envergures trop grandes.
- **Masses et centrage** : le panneau « Bilan de masse & centrage » permet de saisir les composants et leurs coordonnées.
  Les valeurs initiales et la masse des winglets sont des `[HYPOTHÈSE PROVISOIRE]`; elles ne prouvent pas que la batterie
  ou l'avionique peuvent être installées à ces positions. N'activez la contrainte de CG physique qu'avec un inventaire mesuré.
- **Winglets** : optionnels et désactivés par défaut pour préserver les anciens jobs. En mode smooth, leur activation ajoute
  deux surfaces VLM (hauteur, cant, taper et toe-in) et active le seuil `Cn_beta >= 0,001/rad`; le modèle ne comprend
  toujours ni fuselage ni empennage séparé.
- **Vitesse max** : aile seule, gouvernes supposées compensant le moment, sans traînée de braquage.
- Les formes que l'optimiseur trouve exploitent le modèle : validez toujours les 3 à 5 finalistes avec un autre outil (XFoil/AVL, puis SU2).

## Étapes suivantes recommandées

1. La configuration initiale est étalonnée sur l'aile MH 60 fournie : masse hors aile, épaisseur du profil,
   masse surfacique et majoration des longerons. Les écarts entre les données déclarées sont signalés par
   `droneopt/calibration.py` avant toute validation à 10 %.
2. Valider 3 finalistes en CFD (SU2) pour établir l'écart avec le VLM.
3. Ajouter un fuselage ou une bosse centrale si votre « carlingue » en a une (le VLM ne le voit pas).
