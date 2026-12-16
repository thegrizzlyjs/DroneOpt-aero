"""Offline, non-interactive health checks for the native distribution."""

import math
import os
import sys
import tempfile
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path


@contextmanager
def _step(name: str) -> Iterator[None]:
    """Report each elapsed check in seconds, including failed checks."""
    start = time.perf_counter()
    status = "FAIL"
    try:
        yield
        status = "OK"
    finally:
        print(f"[{status}] {name} {time.perf_counter() - start:.3f} s", flush=True)


def _require(condition: bool, message: str) -> None:
    """Raise a diagnostic even when Python assertions are disabled."""
    if not condition:
        raise RuntimeError(message)


def run(started: float) -> int:
    """Run offline validation and enforce the twenty-second Python runtime budget."""
    try:
        launch = os.environ.get("DRONEOPT_LAUNCH_NS")
        if launch and launch.isdecimal() and hasattr(sys, "_MEIPASS"):
            print(f"[INFO] Bootloader + extraction + initialisation Python {started - int(launch) / 1e9:.3f} s")
        print(f"[OK] Imports CLI {time.perf_counter() - started:.3f} s")
        from .native_check import check_macos_libraries

        with tempfile.TemporaryDirectory(prefix="droneopt-check-") as tmp:
            with _step("Contrôle natif et calculs en parallèle"), check_macos_libraries():
                with _step("Import Qt6"):
                    from .desktop.smoke import create_application

                with _step("Gmsh"):
                    import gmsh

                    gmsh.initialize(interruptible=False)
                    try:
                        _require(bool(gmsh.isInitialized()), "Gmsh indisponible")
                    finally:
                        gmsh.finalize()
                with _step("Ressources"):
                    from .resources import get_resource_path

                    get_resource_path("config_materiel.json")
                    sample = get_resource_path("data/sample_cfd_result.vtu")
                with _step("Import PyVista et VTK"):
                    import pyvista as pv
                with _step("Lecture VTU"):
                    _require(pv.read(sample).n_points > 0, "VTU vide")
                with _step("Imports scientifiques"):
                    from .evaluate import evaluate_design
                    from .presets import endurance_twin_boom

                with _step("VLM + BEMT"):
                    job = endurance_twin_boom()
                    job.propeller.model = "bemt"
                    result = evaluate_design(job.start(), job)
                    _require(
                        result["valid"] and result.get("propulsion_model") == "bemt", result["error"] or "BEMT indisponible"
                    )
                    for key, sign in (
                        ("finesse", 1),
                        ("cm_alpha_per_rad", -1),
                        ("static_margin_pct", 1),
                        ("cnb", 1),
                        ("eta_prop", 1),
                    ):
                        value = float(result[key])
                        _require(math.isfinite(value) and sign * value > 0, f"{key}={value}")
                with _step("Enveloppe STL"):
                    from .geometry import export_wing_stl

                    path = Path(tmp) / "wing.stl"
                    export_wing_stl(str(path), job.start(), job.mission, job.param_mode)
                    mesh = pv.read(path)
                    _require(mesh.n_cells > 0 and mesh.n_open_edges == 0 and mesh.volume > 0, "Maillage STL invalide")
            with _step("Initialisation Qt6"):
                app = create_application()
            try:
                with _step("Imports Studio"):
                    from .desktop.workspaces import StudioWorkspaceManager
                    from .solvers_manager import quick_inventory

                with _step("Construction Studio"):
                    window = StudioWorkspaceManager(
                        job=job,
                        state_path=Path(tmp) / "state.json",
                        auto_persist_state=False,
                        auto_eval_vlm_on_start=False,
                    )
                try:
                    with _step("Studio et quatre profils"):
                        app.processEvents()
                        before = window.properties_editor.job_config.to_dict()
                        for name in ("Équilibré", "Docile", "Autonomie", "Vitesse"):
                            window.top_bar.profiles.buttons[name].click()
                            _require(
                                window.analytics_drawer.profiles.buttons[name].isChecked()
                                and window._optimization_profile == name,
                                name,
                            )
                            _require(
                                window.properties_editor.job_config.to_dict() == before,
                                "Le profil modifie la géométrie",
                            )
                    with _step("Solveurs locaux"):
                        for name, probe in quick_inventory().items():
                            print(name, probe.version if probe.ready else "facultatif, indisponible")
                finally:
                    with _step("Fermeture Studio"):
                        window.close()
                        app.processEvents()
                        _require(window.thread_pool.waitForDone(500), "Workers Qt encore actifs")
            finally:
                app.quit()
        elapsed = time.perf_counter() - started
        budget_s = 20.0
        if not getattr(sys, "frozen", False):
            raw_budget = os.environ.get("DRONEOPT_SELFTEST_BUDGET_S")
            if raw_budget:
                budget_s = max(1.0, float(raw_budget))
        _require(elapsed < budget_s, f"Budget de {budget_s:g} s dépassé ({elapsed:.3f} s)")
        print(f"SELF-TEST OK {elapsed:.3f} s", flush=True)
        return 0
    except (
        RuntimeError,
        ValueError,
        ImportError,
        OSError,
        ArithmeticError,
        KeyError,
        TypeError,
        NameError,
        AttributeError,
        AssertionError,
    ) as exc:
        print(f"SELF-TEST FAIL {type(exc).__name__} {exc}", file=sys.stderr, flush=True)
        return 1
