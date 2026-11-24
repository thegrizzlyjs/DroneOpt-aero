# Forme optimale d'une aile volante

Optimisation multi-objectifs (NSGA-II) d'une aile volante à 16 variables, évaluée par VLM (AeroSandbox),
avec modèle de masse structurale, trim par position du CG et interface graphique pour choisir le compromis.

## Installation (macOS)

```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
python tests/test_pipeline.py        # tests de plomberie (utilisent un faux solveur, sans AeroSandbox)
streamlit run app.py
```

## Lancer en fenêtre native

```bash
source .venv/bin/activate
python run_desktop.py
```

Cette commande lance Streamlit comme serveur local invisible et ouvre l'application dans une fenêtre macOS native.


## Architecture

| Fichier | Rôle |
|---|---|
| `droneopt/config.py` | 16 variables, mission, contraintes, objectifs, (dé)sérialisation |
| `droneopt/geometry.py` | profil paramétrique, objet AeroSandbox, maillage STL |
| `droneopt/structure.py` | masse : peau + semelles de longeron (résistance et rigidité), point fixe sur la masse |
| `droneopt/aero.py` | traînée de profil par bandes, estimation du décrochage, 3 calculs VLM et trim par CG |
| `droneopt/evaluate.py` | métriques, contraintes (11), objectifs |
| `droneopt/optimizer.py` | NSGA-II parallèle, historique complet, arrêt propre |
| `droneopt/selection.py` | front de Pareto, filtres, classement selon vos priorités |
| `app.py` | interface : Projet, Optimisation, Compromis, Export |
