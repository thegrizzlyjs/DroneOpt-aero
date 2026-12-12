"""Sous-package des 5 onglets spécialisés de DroneOpt Desktop."""

from __future__ import annotations

from .export_tab import ExportTab
from .optimizer_tab import OptimizerTab
from .pareto_cfd_tab import ParetoCfdTab
from .postproc_3d_tab import PostProc3DTab
from .project_tab import ProjectTab

__all__ = [
    "ExportTab",
    "OptimizerTab",
    "ParetoCfdTab",
    "PostProc3DTab",
    "ProjectTab",
]
