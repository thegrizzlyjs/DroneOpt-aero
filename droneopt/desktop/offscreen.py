"""Offscreen renderer loaded only for a headless 3D viewport."""

from __future__ import annotations

from typing import TYPE_CHECKING

import pyvista as pv
from PySide6.QtWidgets import QWidget

from .viewport_3d import _OffscreenInteractorWidget

if TYPE_CHECKING:
    from .viewport_3d import AerodynamicViewport3D


class _HeadlessQtPlotter(pv.Plotter):
    """Offscreen pv.Plotter exposing a live QWidget `.interactor` without OpenGL context crashes."""

    def __init__(
        self,
        parent: QWidget,
        *,
        viewport: AerodynamicViewport3D,
        window_size: tuple[int, int] = (960, 640),
    ) -> None:
        super().__init__(off_screen=True, window_size=list(window_size))
        self.interactor = _OffscreenInteractorWidget(parent, plotter=self, viewport=viewport)
