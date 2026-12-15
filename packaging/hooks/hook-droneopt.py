"""Bundle Studio data, dynamically imported modules and portable fonts."""

from importlib.metadata import distributions
from pathlib import Path

from PyInstaller.config import CONF
from PyInstaller.utils.hooks import collect_data_files, collect_submodules, copy_metadata


def _font_cache() -> Path:
    """Build a relocatable Matplotlib cache containing only its bundled fonts."""
    from copy import copy

    import matplotlib
    from matplotlib import font_manager

    manager = copy(font_manager.fontManager)
    root = Path(matplotlib.get_data_path()).resolve()
    for name in ("ttflist", "afmlist"):
        entries = [item for item in getattr(manager, name) if Path(item.fname).resolve().is_relative_to(root)]
        setattr(manager, name, entries)
    cache = Path(CONF["workpath"]) / f"fontlist-v{manager.__version__}.json"
    font_manager.json_dump(manager, str(cache))
    return cache


root = Path(__file__).resolve().parents[2]
datas = [
    (str(root / "config_materiel.json"), "."),
    (str(root / "data/sample_cfd_result.vtu"), "data"),
    (str(_font_cache()), "."),
    (str(root / "LICENSE"), "."),
    (str(root / "packaging/licenses"), "licenses"),
    (str(root / "THIRD_PARTY_NOTICES.md"), "."),
]
for package in ("moocore", "pymoo"):
    datas.extend(copy_metadata(package))
for package in ("droneopt", "moocore", "aerosandbox", "qtawesome", "pyvista"):
    datas.extend(collect_data_files(package, excludes=["**/tests/**", "**/__pycache__/**"]))
datas.extend(collect_data_files("casadi", includes=["include/licenses/**"]))
hiddenimports = (
    collect_submodules("droneopt")
    + collect_submodules("pymoo")
    + [
        "vtkmodules.all",
        "gmsh",
        "pyvistaqt",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtSvg",
        "PySide6.QtSvgWidgets",
        "shiboken6",
        "pyqtgraph",
    ]
)
# Include upstream notices without copying local installation metadata.
for dist in distributions():
    for item in dist.files or ():
        if dist.name.lower() == "gmsh" and item.name in {"LICENSE.txt", "CREDITS.txt"}:
            datas.append((str(dist.locate_file(item)), "licenses/gmsh"))
            continue
        if ".dist-info" not in item.parts[0] or not item.name.lower().startswith(
            ("license", "copying", "notice", "copyright")
        ):
            continue
        path = Path(dist.locate_file(item))
        if path.is_file():
            datas.append((str(path), str(Path("licenses") / item.parent)))
