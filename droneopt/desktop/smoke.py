"""Frozen Studio startup check for native libraries and packaged assets."""

import aerosandbox
import gmsh
import pyvista
from PySide6.QtWidgets import QApplication

from .workspaces import WorkspaceTopBar


def create_application() -> QApplication:
    """Start an isolated Qt application for a command-line check."""
    return QApplication([])


def check_runtime() -> None:
    """Load Qt icons, Gmsh, VTK and an AeroSandbox airfoil without a display."""
    app = create_application()
    bar = WorkspaceTopBar()
    gmsh.initialize([])
    gmsh.finalize()
    assert pyvista.Sphere().n_points and aerosandbox.Airfoil("naca0012").coordinates.size
    bar.close()
    app.quit()
