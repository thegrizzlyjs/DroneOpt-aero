"""Tests unitaires Sous-Étape 6 : portabilité multi-OS, dégradation CFD, droneopt.spec et pathlib."""

from __future__ import annotations

import ast
import os
import stat
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtWidgets import QApplication

from droneopt.cfd_runner import (
    SolverAvailability,
    default_standard_binary_dirs,
    detect_cfd_solvers,
    resolve_resource_path,
)
from droneopt.desktop.main_window import DroneOptMainWindow


def test_standard_binary_dirs_and_cross_platform_discovery(tmp_path: Path) -> None:
    """Vérifie la détection automatique dans les dossiers standards macOS, Linux et Windows."""
    mac_dirs = default_standard_binary_dirs("darwin")
    assert Path("/opt/homebrew/bin") in mac_dirs
    assert Path("/usr/local/bin") in mac_dirs
    assert Path("/Applications/Gmsh.app/Contents/MacOS") in mac_dirs

    linux_dirs = default_standard_binary_dirs("linux")
    assert Path("/usr/local/bin") in linux_dirs
    assert Path("/usr/bin") in linux_dirs
    assert Path("/opt/su2/bin") in linux_dirs

    win_dirs = default_standard_binary_dirs(
        "win32",
        env={
            "ProgramFiles": "C:/Program Files",
            "ProgramFiles(x86)": "C:/Program Files (x86)",
            "LOCALAPPDATA": "C:/Sandbox/AppData/Local",
            "SU2_RUN": "D:/Tools/SU2/bin",
        },
    )
    assert Path("D:/Tools/SU2/bin") in win_dirs
    assert Path("C:/Program Files/SU2/bin") in win_dirs
    assert Path("C:/Program Files/Gmsh") in win_dirs
    assert Path("C:/Program Files/Microsoft MPI/Bin") in win_dirs

    # Sans standard_dirs et PATH vide -> repli fallback préservé
    empty_avail = detect_cfd_solvers(search_path="", platform_name="darwin")
    assert empty_avail.preferred_solver == "fallback"
    assert empty_avail.su2_cfd is None

    # Création de binaires factices POSIX (macOS / Linux) hors PATH
    posix_dir = tmp_path / "homebrew_bin"
    posix_dir.mkdir()
    for exe_name in ("gmsh", "SU2_CFD", "mpirun"):
        exe_path = posix_dir / exe_name
        exe_path.write_text("#!/bin/sh\nexit 0\n", encoding="utf-8")
        exe_path.chmod(exe_path.stat().st_mode | stat.S_IXUSR)

    mac_found = detect_cfd_solvers(
        search_path="",
        platform_name="darwin",
        standard_dirs=[posix_dir],
    )
    assert mac_found.has_su2 is True
    assert mac_found.has_gmsh_cli is True
    assert mac_found.has_mpi is True
    assert mac_found.preferred_solver == "su2"
    assert Path(str(mac_found.su2_cfd)) == posix_dir / "SU2_CFD"
    assert Path(str(mac_found.gmsh)) == posix_dir / "gmsh"

    # Création d'exécutables Windows .exe hors PATH
    win_dir = tmp_path / "win_bin"
    win_dir.mkdir()
    for exe_name in ("gmsh.exe", "SU2_CFD.exe", "mpiexec.exe"):
        (win_dir / exe_name).write_bytes(b"MZ")

    win_found = detect_cfd_solvers(
        search_path="",
        platform_name="win32",
        standard_dirs=[win_dir],
    )
    assert win_found.has_su2 is True
    assert win_found.has_gmsh_cli is True
    assert win_found.has_mpi is True
    assert Path(str(win_found.su2_cfd)).name == "SU2_CFD.exe"
    assert Path(str(win_found.gmsh)).name == "gmsh.exe"
    assert Path(str(win_found.mpirun)).name == "mpiexec.exe"


def test_graceful_ui_degradation_when_cfd_binaries_missing(qtbot, tmp_path: Path) -> None:
    """Sans binaires SU2/Gmsh, les actions CFD se désactivent proprement et le reste reste 100 % actif."""
    no_cfd = SolverAvailability(
        su2_cfd=None,
        simple_foam=None,
        block_mesh=None,
        snappy_hex_mesh=None,
        gmsh=None,
        mpirun=None,
        platform_name="linux",
    )
    window = DroneOptMainWindow(solver_availability=no_cfd)
    qtbot.addWidget(window)
    window.show()
    QApplication.processEvents()

    # Vérifie la dégradation ciblée de la couche Navier-Stokes SU2
    assert window.cfd_binaries_available is False
    assert window.badge_solver.value_text == "IDLE"
    assert "cœurs" in window.badge_mpi.value_text
    assert window.badge_mpi.status == "warn"
    assert window.pareto_cfd_tab.cfd_available is False
    assert window.pareto_cfd_tab.btn_audit_cfd.isEnabled() is False
    assert window.pareto_cfd_tab.spin_top_n.isEnabled() is False
    assert window.pareto_cfd_tab.lbl_cfd_unavailable_banner.isHidden() is False
    assert window.pareto_cfd_tab.launch_top_n_audit() is None
    assert "non détectés" in window.log_console.toPlainText()

    # Vérifie la désactivation du maillage volumique / STEP quand python-gmsh aussi est absent
    window.apply_solver_availability(no_cfd, python_gmsh_available=False)
    assert window.export_tab.chk_include_volume_mesh.isEnabled() is False
    assert window.export_tab.chk_include_volume_mesh.isChecked() is False
    assert window.export_tab.btn_export_step.isEnabled() is False
    # STL, archive config/job et rapport restent pleinement opérationnels
    assert window.export_tab.btn_export_stl.isEnabled() is True
    assert window.export_tab.btn_export_cfd_package.isEnabled() is True
    assert window.export_tab.btn_export_report.isEnabled() is True

    # Vérifie que VLM + dimensionnement structural + NSGA-II + PyVista 3D restent 100 % actifs
    window.project_tab.chk_propeller_enabled.setChecked(True)
    QApplication.processEvents()
    assert window.job.propeller.enabled is True
    assert window.project_tab.mass_summary["total_mass_kg"] > 0.0
    assert window.optimizer_tab.btn_start.isEnabled() is True

    window.pareto_cfd_tab.populate_pareto_results(
        [{"id": "#001", "CL_cruise": 0.44, "CD": 0.018, "mass_kg": 1.9, "static_margin_pct": 5.0}]
    )
    assert window.pareto_cfd_tab.candidates_table.rowCount() == 1

    sample_vtu = resolve_resource_path("data/sample_cfd_result.vtu")
    assert sample_vtu.exists()
    window.viewport_3d.load_flow_results(sample_vtu)
    assert window.viewport_3d.mesh_surface is not None
    assert window.viewport_3d.mesh_surface.n_cells > 0

    window.export_tab.set_output_dir(tmp_path)
    stl_out = window.export_tab.trigger_stl_export(tmp_path / "fallback_wing.stl")
    assert stl_out.exists() and stl_out.stat().st_size > 84
    window.export_tab.combo_report_format.setCurrentText("Markdown (.md)")
    md_out = window.export_tab.trigger_report_export(tmp_path / "dossier.md")
    assert md_out.exists() and "Dossier Technique" in md_out.read_text(encoding="utf-8")

    # Réactivation dynamique si SU2_CFD redevient disponible
    with_su2 = SolverAvailability(
        su2_cfd="/usr/local/bin/SU2_CFD",
        simple_foam=None,
        block_mesh=None,
        snappy_hex_mesh=None,
        gmsh="/opt/homebrew/bin/gmsh",
        mpirun="/opt/homebrew/bin/mpirun",
        platform_name="darwin",
    )
    window.apply_solver_availability(with_su2)
    assert window.cfd_binaries_available is True
    assert window.badge_mpi.status == "info"
    assert window.pareto_cfd_tab.btn_audit_cfd.isEnabled() is True
    assert window.pareto_cfd_tab.lbl_cfd_unavailable_banner.isHidden() is True


def test_droneopt_spec_validity_and_frozen_resource_path(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Valide droneopt.spec (AST + bibliothèques Qt6/VTK/OpenCASCADE) et resolve_resource_path."""
    root = Path(__file__).resolve().parents[1]
    spec_path = root / "packaging" / "droneopt.spec"
    assert spec_path.exists()

    spec_src = spec_path.read_text(encoding="utf-8")
    tree = ast.parse(spec_src)
    assert tree is not None

    spec_src += (root / "packaging/hooks/hook-droneopt.py").read_text(encoding="utf-8")
    for expected_token in (
        "run_desktop.py",
        "PySide6",
        "shiboken6",
        "vtkmodules",
        "pyvista",
        "pyvistaqt",
        "pyqtgraph",
        "qtawesome",
        "gmsh",
        "sample_cfd_result.vtu",
        "config_materiel.json",
        "Analysis",
        "PYZ",
        "EXE",
        "console=False",
        "upx=False",
    ):
        assert expected_token in spec_src, f"Symbole ou dépendance manquant dans droneopt.spec : {expected_token}"

    # Résolution standard depuis le dépôt
    vtu_dev = resolve_resource_path("data/sample_cfd_result.vtu")
    assert vtu_dev.exists()

    # Résolution simulée dans un exécutable figé PyInstaller (_MEIPASS)
    bundled_vtu = tmp_path / "data" / "sample_cfd_result.vtu"
    bundled_vtu.parent.mkdir(parents=True)
    bundled_vtu.write_text("<VTKFile/>", encoding="utf-8")
    monkeypatch.setattr(sys, "frozen", True, raising=False)
    monkeypatch.setattr(sys, "_MEIPASS", str(tmp_path), raising=False)
    assert resolve_resource_path("data/sample_cfd_result.vtu") == bundled_vtu


def test_repository_wide_pathlib_compliance() -> None:
    """Vérifie par analyse AST que tout le dépôt utilise pathlib.Path et bannit os.path."""
    root = Path(__file__).resolve().parents[1]
    targets = (
        sorted((root / "droneopt").rglob("*.py"))
        + sorted((root / "tests").rglob("*.py"))
        + [root / "run_desktop.py", root / "packaging" / "droneopt.spec"]
    )
    for py_path in targets:
        tree = ast.parse(py_path.read_text(encoding="utf-8"), filename=str(py_path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "os.path" for alias in node.names), (
                    f"Import os.path interdit dans {py_path.relative_to(root)}"
                )
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "os.path", f"Import os.path interdit dans {py_path.relative_to(root)}"
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr == "path"
            ):
                raise AssertionError(f"Appel os.path interdit dans {py_path.relative_to(root)}")
