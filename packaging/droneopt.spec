"""Build the native one-file Studio with no UPX or GUI console."""

import sys
from pathlib import Path

root = Path(SPECPATH).parent
a = Analysis(
    [str(root / "run_desktop.py")],
    pathex=[str(root)],
    hookspath=[str(root / "packaging/hooks")],
    excludes=["mypy", "vtkmodules.vtkAcceleratorsVTKmCore",
              "vtkmodules.vtkAcceleratorsVTKmDataModel", "vtkmodules.vtkAcceleratorsVTKmFilters",
              "vtkmodules.vtkIOImport", "vtkmodules.vtkIOExportPDF", "vtkmodules.vtkIOExportGL2PS",
              "pyarrow", "tkinter", "PyQt5", "PyQt6", "matplotlib.tests",
              "scipy.tests", "IPython", "notebook", "pytest", "stpyvista", "bokeh", "streamlit"],
)
exe = EXE(
    PYZ(a.pure), a.scripts, a.binaries, a.datas, [],
    name="DroneOPT" if sys.platform == "darwin" else "droneopt",
    console=False, upx=False,
)
