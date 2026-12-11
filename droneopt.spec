# -*- mode: python ; coding: utf-8 -*-
"""Configuration PyInstaller multi-plateforme (macOS, Linux, Windows) pour DroneOpt."""
from __future__ import annotations

import sys
from pathlib import Path

from PyInstaller.utils.hooks import (
    collect_data_files,
    collect_dynamic_libs,
    collect_submodules,
)

PROJECT_ROOT = Path(globals().get("SPECPATH", Path.cwd())).resolve()
ENTRY_SCRIPT = PROJECT_ROOT / "run_desktop.py"


def _safe_collect_submodules(pkg: str) -> list[str]:
    try:
        return list(collect_submodules(pkg))
    except Exception:
        return [pkg]


def _safe_collect_data_files(pkg: str, **kwargs: object) -> list[tuple[str, str]]:
    try:
        return list(collect_data_files(pkg, **kwargs))
    except Exception:
        return []


def _safe_collect_dynamic_libs(pkg: str) -> list[tuple[str, str]]:
    try:
        return list(collect_dynamic_libs(pkg))
    except Exception:
        return []


# Ressources projet (maillages d'exemple, configuration matériel, charte graphique QSS)
datas: list[tuple[str, str]] = [
    (str(PROJECT_ROOT / "data" / "sample_cfd_result.vtu"), "data"),
    (str(PROJECT_ROOT / "config_materiel.json"), "."),
    (str(PROJECT_ROOT / "droneopt" / "desktop" / "theme.py"), "droneopt/desktop"),
]

for pkg in ("qtawesome", "pyvista", "pyvistaqt", "pyqtgraph", "aerosandbox", "casadi"):
    datas.extend(_safe_collect_data_files(pkg))
datas.extend(_safe_collect_data_files("PySide6", includes=["**/*.qss", "**/*.qm", "**/*.svg", "**/*.png"]))

# Bibliothèques dynamiques natives (Qt6, VTK, OpenCASCADE / Gmsh, CasADi)
binaries: list[tuple[str, str]] = []
for pkg in ("PySide6", "shiboken6", "vtkmodules", "gmsh", "casadi"):
    binaries.extend(_safe_collect_dynamic_libs(pkg))

# Imports cachés critiques (Qt6 OpenGL/Widgets/PrintSupport, VTK, Gmsh OpenCASCADE, DroneOpt)
hiddenimports: list[str] = [
    "PySide6.QtCore",
    "PySide6.QtGui",
    "PySide6.QtWidgets",
    "PySide6.QtOpenGL",
    "PySide6.QtOpenGLWidgets",
    "PySide6.QtPrintSupport",
    "PySide6.QtSvg",
    "shiboken6",
    "vtkmodules",
    "vtkmodules.all",
    "vtkmodules.qt.QVTKRenderWindowInteractor",
    "vtkmodules.util.numpy_support",
    "pyvista",
    "pyvistaqt",
    "pyqtgraph",
    "qtawesome",
    "gmsh",
    "aerosandbox",
    "casadi",
    "pymoo",
    "scipy.integrate",
    "scipy.interpolate",
    "scipy.optimize",
    "droneopt",
    "droneopt.desktop",
    "droneopt.desktop.tabs",
]
for pkg in ("droneopt", "PySide6", "vtkmodules", "pyvistaqt", "pyqtgraph", "qtawesome"):
    hiddenimports.extend(_safe_collect_submodules(pkg))
hiddenimports = sorted(set(hiddenimports))

block_cipher = None

a = Analysis(
    [str(ENTRY_SCRIPT)],
    pathex=[str(PROJECT_ROOT)],
    binaries=binaries,
    datas=datas,
    hiddenimports=hiddenimports,
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=["tkinter", "PyQt5", "PyQt6"],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    [],
    exclude_binaries=True,
    name="droneopt",
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=False,
    console=False,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
)

coll = COLLECT(
    exe,
    a.binaries,
    a.zipfiles,
    a.datas,
    strip=False,
    upx=False,
    upx_exclude=[],
    name="droneopt",
)

if sys.platform == "darwin":
    app = BUNDLE(
        coll,
        name="DroneOpt.app",
        icon=None,
        bundle_identifier="org.droneopt.studio",
        info_plist={
            "CFBundleDisplayName": "DroneOpt Studio",
            "CFBundleShortVersionString": "1.0.0",
            "NSHighResolutionCapable": True,
            "NSSupportsAutomaticGraphicsSwitching": True,
        },
    )
