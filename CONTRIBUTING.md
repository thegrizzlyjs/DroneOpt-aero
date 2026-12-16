# Contribuer à DroneOPT

Les contributions portent sur l’aéronautique civile, les outils pédagogiques, la reproductibilité et la CAO. Décrivez le cas d’usage, les limites et les mesures de référence dans la demande de modification. Respectez les droits sur les données, illustrations et logiciels tiers. Les contributions au code original suivent l’AGPL-3.0-or-later.

## Environnement reproductible

Installez [uv](https://docs.astral.sh/uv/), puis lancez ces commandes depuis la racine.

```bash
uv sync --locked
uv run ruff check .
uv run mypy --strict droneopt/ packaging/build_onefile.py
export QT_QPA_PLATFORM=offscreen
uv run pytest -W error --tb=short -v tests/
uv run python -m droneopt --self-test
uv run python packaging/build_onefile.py --verify
```

Sous PowerShell, utilisez `$env:QT_QPA_PLATFORM = "offscreen"`. Sous Linux sans serveur graphique, installez les bibliothèques GL et Qt listées dans le workflow de distribution et utilisez `xvfb-run -a` devant les tests graphiques.

## Règles de revue

- Fournissez les tests de non-régression, la graine et les paramètres des comparaisons. Pour toute évolution du modèle, distinguez convergence numérique et validation expérimentale.
- Utilisez les unités SI dans les nouveaux calculs. Signalez les conversions des interfaces historiques en degrés, tr/min, Wh ou minutes. Le repère de calcul a X vers l’arrière, Y à droite et Z vers le haut.
- Documentez les entrées, sorties, unités et exceptions des fonctions modifiées. Isolez les fichiers intermédiaires dans des répertoires temporaires. Gardez les opérations longues hors du fil Qt principal.
- Ne versionnez ni secrets, chemins personnels, profils IDE, résultats locaux, ni binaires. Laissez les choix de télémétrie et d’installation à l’utilisateur.
- Avant un tag, contrôlez les trois artefacts issus du déclenchement manuel, les licences des bibliothèques natives et les sources correspondantes. Examinez séparément la confidentialité de l’historique avant tout changement de visibilité.
