# SWARM STATUS — `droneopt` Mission Rigor, Propulsion, SU2 CFD & Studio UI

- **Branche d'intégration active :** `fix/swarm-rigor-propulsion-cfd-ui`
- **Contrat d'interface figé (`droneopt/config.py`) :** commit `25b7650` (`FinConfig` single/central/twin + `y_offset_m`/`tip_chord_m`, `TailConfig` cone/boom_pod, `PropellerConfig`, `JetConfig` micro_turbine/edf, `PropulsionConfig` synced on `JobConfig`).

## Lots Parallèles

- [x] **Lot 1 — Studio UI (Télémétrie temps réel, 4 outils T-Panel, Contrôles Double Dérive / Queue / Réacteur)**
  - Branche worker : `swarm-studio-ui-07ac4ec6`
  - Commit worker : `46ff214`
  - Commit merge intégration : `212a5c0`
  - Validation : Zero-Overlap Ownership vérifié (7 fichiers uniquement : 6 `droneopt/desktop/*` + `tests/test_studio_tools_and_telemetry.py`), suite Studio/Desktop 67/67 PASSED (`QT_QPA_PLATFORM=offscreen`), `mypy` corrigé sur les 6 modules édités.
- [ ] **Lot 2 — Physique, Géométrie 3D & Audit Scientifique**
  - Branche worker : `swarm-physics-6e792ef3` (commit `9b226b4` prêt pour audit/vérification)
- [ ] **Lot 3 — Pipeline CFD SU2 8.6.0, Gmsh & Résolution Crash `MPI_ABORT`**
  - Branche worker : `swarm-cfd-d060bfef` (à exécuter sur `Gemini 4 Hydrogen (XHigh)` après intégration Lot 2)
- [ ] **Phase 3 — Intégration Bout-en-Bout & Homologation Finale (`ruff`, `mypy`, `pytest`)**
