"""One-file Studio build, executed by PyInstaller."""
import sys
from pathlib import Path
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata

root = Path(SPECPATH).parent
datas = [(str(root / "config_materiel.json"), "."), (str(root / "data/sample_cfd_result.vtu"), "data")]
datas.extend(copy_metadata("moocore"))
datas.extend(copy_metadata("pymoo"))
for package in ("moocore", "aerosandbox", "qtawesome", "pyvista", "casadi"):
    datas.extend(collect_data_files(package))
a = Analysis([str(root / "run_desktop.py")], pathex=[str(root)], datas=datas,
             hookspath=[str(root / "packaging/hooks")],
             hiddenimports=collect_submodules("droneopt") + collect_submodules("pymoo")
             + ["vtkmodules.all", "gmsh", "PySide6.QtOpenGLWidgets", "PySide6.QtSvg"],
             excludes=["mypy", "pyarrow", "tkinter", "PyQt5", "PyQt6"])
exe = EXE(PYZ(a.pure), a.scripts, a.binaries, a.datas, [],
          name="DroneOPT" if sys.platform == "darwin" else "droneopt",
          console=False, upx=False)
