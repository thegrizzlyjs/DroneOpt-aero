# SWARM STATUS — `droneopt` Mission Rigor, Propulsion, SU2 CFD & Studio UI

- **Branche d'intégration active :** `fix/swarm-rigor-propulsion-cfd-ui`
- **Contrat d'interface figé (`droneopt/config.py`) :** commit `25b7650` (`FinConfig` single/central/twin + `y_offset_m`/`tip_chord_m`, `TailConfig` cone/boom_pod, `PropellerConfig`, `JetConfig` micro_turbine/edf, `PropulsionConfig` synced on `JobConfig`).

## Lots Parallèles

- [x] **Lot 1 — Studio UI (Télémétrie temps réel, 4 outils T-Panel, Contrôles Double Dérive / Queue / Réacteur)**
  - Branche worker : `swarm-studio-ui-07ac4ec6`
  - Commit worker : `46ff214`
  - Commit merge intégration : `212a5c0`
  - Validation : Zero-Overlap Ownership vérifié (7 fichiers uniquement : 6 `droneopt/desktop/*` + `tests/test_studio_tools_and_telemetry.py`), suite Studio/Desktop 67/67 PASSED (`QT_QPA_PLATFORM=offscreen`), `mypy` corrigé sur les 6 modules édités.
- [x] **Lot 2 — Physique, Géométrie 3D & Audit Scientifique**
  - Branche worker : `swarm-physics-6e792ef3`
  - Commit worker : `9b226b4`
  - Commit merge intégration : `c595f4c`
  - Validation : Zero-Overlap Ownership vérifié (8 fichiers uniquement : `geometry.py`, `geometry_3d.py`, `aero.py`, `structure.py`, `evaluate.py`, `optimizer.py`, `selection.py`, `tests/test_scientific_rigor_and_propulsion.py`), 91/91 PASSED (dont 18/18 nouveaux tests de rigueur scientifique & propulsion, double dérive étanche/VLM/masse, queue + hélice/réacteur, Prandtl-Glauert `M > 0.3`, poutre analytique, NSGA-II in-process sans blocage), import `gmsh` redondant nettoyé (`F811`).
- [x] **Lot 3 — Pipeline CFD SU2 8.6.0, Gmsh & Résolution Crash `MPI_ABORT`**
  - Branche worker : `swarm-cfd-d060bfef`
  - Commit worker : `5a5eea1`
  - Commit merge intégration : `a32a55e`
  - Validation : Zero-Overlap Ownership vérifié (3 fichiers uniquement : `droneopt/cfd_runner.py`, `droneopt/cfd_su2_mesh.py`, `tests/test_cfd_mpi_and_propulsion_bc.py`), 33/33 PASSED dont exécutions réelles `/usr/local/bin/SU2_CFD` 8.6.0 + Gmsh sur double dérive + queue + hélice ET double dérive + queue + réacteur (`status == "SUCCESS"`, `CL`/`CD` finis, 0 tétraèdre négatif, 0 face mal orientée).
- [x] **Phase 3 — Intégration Bout-en-Bout & Homologation Finale (`ruff`, `mypy`, `pytest`)**
  - Raccordement complet **UI ↔ Service ↔ Physique ↔ CFD** dans `droneopt/service.py` (`tail`, `jet`, `propulsion` transmis à `launch_cfd_case`, `CandidateResult`, `build_wing_mesh`, `build_airplane_3d`, `profile_cd0`, `export_assembly_stl`, `export_assembly_step`, `export_standalone_cfd_package`, `build_certification_report_markdown`).
  - Correction géométrique OCC `droneopt/cfd_su2_mesh.py` : débouché de tuyère (+6 mm en cas de coplanarité avec l'extrémité du cône de queue) + classification planaire tolérante à `thrust_tilt_deg`.
  - Nouveau test bout-en-bout `tests/test_e2e_swarm_integration.py` (2/2 PASSED sur vrai `/usr/local/bin/SU2_CFD` pour *Double dérive + Queue + Hélice* et *Double dérive + Queue + Réacteur*).
  - Validation QA finale :
    - `uv run ruff check .` : **All checks passed! (0 erreur)**
    - `uv run mypy .` : **Success: no issues found in 80 source files (0 erreur)**
    - `QT_QPA_PLATFORM=offscreen uv run pytest --tb=short -v tests/` : **244 passed / 250** (100 % des 244 tests Physique, 3D, Structure, Optimiseur, Sélection, CFD SU2 réel, Packaging, Studio UI & E2E verts ; les 6 échecs proviennent exclusivement du chargement macOS hôte de `pyarrow==26.0.1` `libarrow.2600.dylib` `errno=1` dans `streamlit.testing.v1.AppTest`, indépendant du code).
  - Hygiène Git : aucun worktree orphelin (`git worktree list` propre).
