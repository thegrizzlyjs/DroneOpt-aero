"""Éditeurs modulaires de l'espace de travail spatial style Blender 4.x pour DroneOpt Desktop.

Modules cibles du Bloc 8 :
- ``outliner_editor.py`` : ``OutlinerEditor`` (arborescence hiérarchique des collections 3D).
- ``properties_editor.py`` : ``PropertiesEditor`` (éditeur de propriétés à onglets verticaux).
- ``viewport_3d_studio.py`` : ``Viewport3DStudio`` (viewport 3D central, T-Panel, N-Panel, Gizmo).
- ``timeline_editor.py`` : ``TimelineEditor`` (timeline interactive et morphing inter-générations).
- ``analytics_drawer.py`` : ``AnalyticsDrawer`` (tiroir analytique PyQtGraph et comparaison CFD/VLM).
"""
from __future__ import annotations

from .analytics_drawer import AnalyticsDrawer
from .outliner_editor import OutlinerEditor
from .properties_editor import PropertiesEditor
from .timeline_editor import TimelineEditor, TimelineKeyframe
from .viewport_3d_studio import OrientationGizmoWidget, Viewport3DStudio

__all__ = [
    "AnalyticsDrawer",
    "OrientationGizmoWidget",
    "OutlinerEditor",
    "PropertiesEditor",
    "TimelineEditor",
    "TimelineKeyframe",
    "Viewport3DStudio",
]
