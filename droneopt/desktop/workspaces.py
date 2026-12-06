"""Orchestrateur spatial de Workspaces style Blender 4.x et fenêtres détachables."""
from __future__ import annotations

import math
import os
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from PySide6.QtCore import QEvent, QObject, Qt, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QMouseEvent, QPageSize, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (
    QButtonGroup,
    QComboBox,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QPushButton,
    QSizePolicy,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig, decode, planform
from droneopt.desktop.editors.analytics_drawer import AnalyticsDrawer
from droneopt.desktop.editors.outliner_editor import OutlinerEditor
from droneopt.desktop.editors.properties_editor import PropertiesEditor
from droneopt.desktop.editors.timeline_editor import (
    MODE_CFD_PARTICLES,
    MODE_EVOLUTION,
    TimelineEditor,
)
from droneopt.desktop.theme_blender import apply_blender_theme, blender_icon
from droneopt.desktop.viewport_3d import is_headless_qt
from droneopt.desktop.workspace_state import (
    DEFAULT_SHORTCUTS,
    MAX_RECENT_PROJECTS,
    WorkspaceState,
    default_workspace_state_path,
    load_workspace_state,
    save_workspace_state as persist_workspace_state,
)
from droneopt.service import (
    DEFAULT_MIN_TE_THICKNESS,
    build_certification_report_markdown,
    build_fast_aircraft_preview_mesh,
    export_assembly_step,
    export_assembly_stl,
    validate_mesh,
)

SHADING_MODES: tuple[str, ...] = ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics")
WORKSPACES: tuple[str, ...] = ("Modeling", "Optimization", "CFD Tunnel", "Export & Fab")

WORKSPACE_RATIOS: dict[str, tuple[float, float]] = {
    "Modeling": (0.70, 0.30),
    "Optimization": (0.45, 0.55),
    "CFD Tunnel": (0.88, 0.12),
    "Export & Fab": (0.60, 0.40),
}

_WORKSPACE_ALIASES: dict[str, str] = {
    "modeling": "Modeling",
    "conception": "Modeling",
    "optimization": "Optimization",
    "optimisation": "Optimization",
    "nsga-ii": "Optimization",
    "cfd tunnel": "CFD Tunnel",
    "cfd": "CFD Tunnel",
    "soufflerie": "CFD Tunnel",
    "export & fab": "Export & Fab",
    "export": "Export & Fab",
    "fabrication": "Export & Fab",
}


def _read_system_telemetry() -> str:
    """Read lightweight CPU load and process RAM usage without external psutil dependency."""
    cpu_txt = "CPU: —"
    getloadavg = getattr(os, "getloadavg", None)
    if callable(getloadavg):
        try:
            load1 = float(getloadavg()[0])
            cores = max(1, int(os.cpu_count() or 1))
            cpu_pct = min(100.0, max(0.0, (load1 / cores) * 100.0))
            cpu_txt = f"CPU: {cpu_pct:.0f}%"
        except OSError:
            pass

    ram_txt = "RAM: —"
    try:
        import resource

        rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
        rss_bytes = rss_raw if sys.platform == "darwin" else rss_raw * 1024.0
        ram_gb = rss_bytes / (1024.0 ** 3)
        ram_txt = f"RAM: {ram_gb:.2f}G"
    except Exception:  # noqa: BLE001
        pass

    return f"{cpu_txt}  {ram_txt}"


class _HostHeaderClickFilter(QObject):
    """Trigger DetachablePanelHost detachment on Ctrl/Cmd + LeftClick on the panel header."""

    def __init__(self, host: DetachablePanelHost) -> None:
        super().__init__(host)
        self._host = host

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
            and (
                event.modifiers()
                & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier)
            )
        ):
            QTimer.singleShot(0, self._host.toggle_detach)
            return True
        return super().eventFilter(watched, event)


class WorkspaceTopBar(QFrame):
    """Unified 32 px Blender 4.x TopBar with workspace switcher, shading pills, and CPU/RAM monitor."""

    workspaceSelected = Signal(str)
    shadingSelected = Signal(str)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the 32 px TopBar ribbon."""
        super().__init__(parent)
        self.setObjectName("BlenderTopBar")
        self.setProperty("blenderHeader", True)
        self.setFixedHeight(32)
        self.setStyleSheet(
            "QFrame#BlenderTopBar {"
            " background-color: #242424;"
            " border-bottom: 1px solid #181818;"
            "}"
        )

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 10, 2)
        layout.setSpacing(6)

        self.lbl_project_title = QLabel("droneopt  |  Studio 3D", self)
        self.lbl_project_title.setObjectName("TopBarProjectTitle")
        self.lbl_project_title.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 12px;")
        layout.addWidget(self.lbl_project_title)

        layout.addSpacing(8)

        # Sélecteur de Workspaces (Modeling | Optimization | CFD Tunnel | Export & Fab)
        self.workspace_group = QButtonGroup(self)
        self.workspace_group.setExclusive(True)
        self.workspace_buttons: dict[str, QPushButton] = {}
        for ws_name in WORKSPACES:
            btn = QPushButton(ws_name, self)
            btn.setObjectName(f"WorkspaceBtn_{ws_name.replace(' ', '_')}")
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.setStyleSheet(
                "QPushButton { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; padding: 2px 10px; font-size: 11px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _c=False, w=ws_name: self.workspaceSelected.emit(w))
            self.workspace_group.addButton(btn)
            layout.addWidget(btn)
            self.workspace_buttons[ws_name] = btn
        self.workspace_buttons["Modeling"].setChecked(True)

        layout.addStretch(1)

        # Sélecteur rapide de modes d'ombrage
        self.shading_group = QButtonGroup(self)
        self.shading_group.setExclusive(True)
        self.shading_buttons: dict[str, QPushButton] = {}
        for sh_name in SHADING_MODES:
            sbtn = QPushButton(sh_name, self)
            sbtn.setObjectName(f"TopBarShadingBtn_{sh_name.replace(' ', '_')}")
            sbtn.setCheckable(True)
            sbtn.setFixedHeight(22)
            sbtn.setStyleSheet(
                "QPushButton { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; padding: 1px 8px; font-size: 11px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #E87D0D; border-color: #E87D0D; color: #1A1A1A; }"
            )
            sbtn.clicked.connect(lambda _c=False, s=sh_name: self.shadingSelected.emit(s))
            self.shading_group.addButton(sbtn)
            layout.addWidget(sbtn)
            self.shading_buttons[sh_name] = sbtn
        self.shading_buttons["Solid Clay"].setChecked(True)

        layout.addSpacing(8)

        self.lbl_system_status = QLabel(_read_system_telemetry(), self)
        self.lbl_system_status.setObjectName("TopBarSystemStatus")
        self.lbl_system_status.setStyleSheet("color: #9E9E9E; font-size: 11px;")
        layout.addWidget(self.lbl_system_status)

    def set_active_workspace(self, workspace_name: str) -> None:
        """Sync segmented button state to the active workspace."""
        btn = self.workspace_buttons.get(workspace_name)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def set_active_shading(self, shading_mode: str) -> None:
        """Sync TopBar shading pill to the active Viewport3DStudio mode."""
        btn = self.shading_buttons.get(shading_mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def refresh_telemetry(self) -> None:
        """Update CPU/RAM resource string."""
        self.lbl_system_status.setText(_read_system_telemetry())


class DetachablePanelHost(QFrame):
    """Multi-monitor container wrapping an editor with Ctrl+Click / button detachment."""

    detachedChanged = Signal(bool)

    def __init__(
        self,
        title: str,
        editor: QWidget,
        *,
        show_header: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize detachable host slot for an embedded studio editor."""
        super().__init__(parent)
        self.setObjectName(f"DetachableHost_{title.replace(' ', '_')}")
        self._title = str(title)
        self.editor = editor
        self._is_detached: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_frame = QFrame(self)
        self.header_frame.setFixedHeight(22)
        self.header_frame.setStyleSheet(
            "background-color: #242424; border-bottom: 1px solid #222222;"
        )
        hdr_layout = QHBoxLayout(self.header_frame)
        hdr_layout.setContentsMargins(8, 0, 4, 0)
        hdr_layout.setSpacing(4)
        self.lbl_title = QLabel(self._title, self.header_frame)
        self.lbl_title.setStyleSheet("color: #CCCCCC; font-size: 10px; font-weight: 700;")
        hdr_layout.addWidget(self.lbl_title)
        hdr_layout.addStretch(1)

        self.btn_detach = QPushButton(self.header_frame)
        self.btn_detach.setFixedSize(18, 18)
        self.btn_detach.setToolTip("Détacher / Réintégrer ce panneau (Ctrl + Clic)")
        ico = blender_icon("fa5s.external-link-alt", "#CCCCCC")
        if not ico.isNull():
            self.btn_detach.setIcon(ico)
        else:
            self.btn_detach.setText("↗")
        self.btn_detach.clicked.connect(self.toggle_detach)
        hdr_layout.addWidget(self.btn_detach)

        self._header_filter = _HostHeaderClickFilter(self)
        self.header_frame.installEventFilter(self._header_filter)
        self.header_frame.setVisible(bool(show_header))
        root.addWidget(self.header_frame)

        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(0)
        self.content_layout.addWidget(self.editor)

        self.placeholder = QFrame(self)
        self.placeholder.setStyleSheet("background-color: #262626;")
        ph_layout = QVBoxLayout(self.placeholder)
        ph_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ph_lbl = QLabel(f"« {self._title} » détaché en fenêtre indépendante", self.placeholder)
        ph_lbl.setStyleSheet("color: #9E9E9E; font-size: 11px;")
        self.btn_reattach = QPushButton("Réintégrer ici", self.placeholder)
        self.btn_reattach.clicked.connect(self.reattach)
        ph_layout.addWidget(ph_lbl)
        ph_layout.addWidget(self.btn_reattach)
        self.placeholder.hide()
        self.content_layout.addWidget(self.placeholder)

        root.addLayout(self.content_layout, stretch=1)

    @property
    def is_detached(self) -> bool:
        """Return True when the hosted editor currently floats as a top-level window."""
        return self._is_detached

    def detach(self) -> QWidget:
        """Extract the editor into an independent native window (`setParent(None)`)."""
        if self._is_detached:
            return self.editor
        self.content_layout.removeWidget(self.editor)
        self.editor.hide()
        self.editor.setParent(None, Qt.WindowType.Window)
        self.editor.setWindowTitle(f"droneopt — {self._title}")
        self.editor.resize(560, 620)
        self.editor.show()
        self.editor.raise_()
        self.placeholder.show()
        self._is_detached = True
        self.detachedChanged.emit(True)
        return self.editor

    def reattach(self) -> QWidget:
        """Reinsert the floating editor cleanly back into the host layout."""
        if not self._is_detached and self.editor.parentWidget() is self:
            return self.editor
        self.placeholder.hide()
        self.editor.hide()
        self.editor.setParent(self, Qt.WindowType.Widget)
        self.content_layout.insertWidget(0, self.editor)
        self.editor.show()
        self._is_detached = False
        self.detachedChanged.emit(False)
        return self.editor

    def toggle_detach(self) -> bool:
        """Toggle between embedded slot and independent floating window."""
        if self._is_detached:
            self.reattach()
        else:
            self.detach()
        return self._is_detached


class ExportFabPanel(QFrame):
    """Watertight geometry audit (TE thickness, volume, manifold) and CAD/PDF exporter."""

    exportCompleted = Signal(str)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the Export & Fab audit card and STL/STEP/PDF triggers."""
        super().__init__(parent)
        self.setObjectName("ExportFabPanel")
        self.setProperty("blenderEditor", True)
        self._job: JobConfig = job if job is not None else JobConfig()
        self.last_audit: dict[str, Any] = {}
        self.last_exported_path: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        title = QLabel("Export & Fabrication — Audit Géométrique Étanche", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        audit_box = QGroupBox("Contrôle Topologique & Fabrication", self)
        audit_layout = QVBoxLayout(audit_box)
        self.lbl_te_thickness = QLabel("Épaisseur bord de fuite : — mm", audit_box)
        self.lbl_net_volume = QLabel("Volume net fermé : — cm³", audit_box)
        self.lbl_manifold = QLabel("Étanchéité STL : —", audit_box)
        for lbl in (self.lbl_te_thickness, self.lbl_net_volume, self.lbl_manifold):
            audit_layout.addWidget(lbl)
        root.addWidget(audit_box)

        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Sortie :", self))
        self.edit_output_dir = QLineEdit(str(Path("runs") / "exports"), self)
        dir_row.addWidget(self.edit_output_dir, stretch=1)
        root.addLayout(dir_row)

        btns_box = QGroupBox("Livrables CAO & Homologation", self)
        btns_layout = QVBoxLayout(btns_box)
        self.btn_export_stl = QPushButton("Exporter STL Binaire Étanche (.stl)", btns_box)
        self.btn_export_step = QPushButton("Exporter Solide B-Rep STEP (.step)", btns_box)
        self.btn_export_pdf = QPushButton("Générer Dossier Technique PDF (.pdf)", btns_box)
        self.btn_export_stl.clicked.connect(lambda: self.export_stl())
        self.btn_export_step.clicked.connect(lambda: self.export_step())
        self.btn_export_pdf.clicked.connect(lambda: self.export_pdf_report())
        btns_layout.addWidget(self.btn_export_stl)
        btns_layout.addWidget(self.btn_export_step)
        btns_layout.addWidget(self.btn_export_pdf)
        root.addWidget(btns_box)

        self.lbl_status = QLabel("Prêt pour l'audit et la génération des livrables.", self)
        self.lbl_status.setProperty("muted", True)
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)
        root.addStretch(1)

        self.refresh_audit(self._job)

    def set_job_config(self, job: JobConfig) -> None:
        """Update active JobConfig and recompute watertight CAD audit."""
        self._job = job
        self.refresh_audit(job)

    def refresh_audit(self, job: JobConfig | None = None) -> dict[str, Any]:
        """Compute live trailing-edge thickness, volume, and manifold metrics."""
        target = job if job is not None else self._job
        try:
            design = decode(target.start(), target.param_mode)
            pf = planform(design)
            mesh = build_fast_aircraft_preview_mesh(
                design,
                mission=target.mission,
                winglets=target.winglets,
                fins=target.fins,
                propeller=target.propeller,
            )
            report = validate_mesh(mesh)
            te_mm = float(DEFAULT_MIN_TE_THICKNESS) * float(pf.c[0]) * 1e3
            vol = report.get("volume", float("nan"))
            vol_cm3 = float(vol) * 1e6 if math.isfinite(float(vol)) else float("nan")
            n_open = int(report.get("n_open_edges", 0))
            is_watertight = bool(report.get("is_manifold", False)) and n_open == 0

            self.lbl_te_thickness.setText(f"Épaisseur bord de fuite : {te_mm:.2f} mm (min {DEFAULT_MIN_TE_THICKNESS * 100:.2f}% corde)")
            self.lbl_net_volume.setText(
                f"Volume net fermé : {vol_cm3:.1f} cm³" if math.isfinite(vol_cm3) else "Volume net fermé : N/A"
            )
            state_txt = (
                f"Étanche / Manifold ({report['n_cells']} triangles)"
                if is_watertight
                else f"Ouvert ({n_open} arêtes libres, {report['n_cells']} triangles)"
            )
            self.lbl_manifold.setText(f"Étanchéité STL : {state_txt}")
            self.last_audit = {
                "te_thickness_mm": te_mm,
                "volume_cm3": vol_cm3,
                "watertight": is_watertight,
                "n_cells": int(report["n_cells"]),
            }
        except Exception as exc:  # noqa: BLE001
            self.lbl_status.setText(f"Audit géométrique indisponible : {exc}")
            self.last_audit = {}
        return dict(self.last_audit)

    def export_stl(self, filepath: Path | str | None = None) -> Path:
        """Export watertight binary STL for the active design."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}.stl"
        res = export_assembly_stl(self._job, target)
        self.last_exported_path = res
        self.lbl_status.setText(f"STL exporté : {res}")
        self.exportCompleted.emit(str(res))
        return res

    def export_step(self, filepath: Path | str | None = None) -> Path:
        """Export ISO-10303-21 STEP solid assembly."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}.step"
        res = export_assembly_step(self._job, target)
        self.last_exported_path = res
        self.lbl_status.setText(f"STEP exporté : {res}")
        self.exportCompleted.emit(str(res))
        return res

    def export_pdf_report(self, filepath: Path | str | None = None) -> Path:
        """Generate a technical PDF certification report via QPdfWriter."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}_homologation.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        md_text = build_certification_report_markdown(self._job)
        writer = QPdfWriter(str(target))
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        doc = QTextDocument()
        doc.setMarkdown(md_text)
        doc.print_(writer)
        self.last_exported_path = target
        self.lbl_status.setText(f"PDF exporté : {target}")
        self.exportCompleted.emit(str(target))
        return target


class CfdBatchDrawer(QFrame):
    """Compact bottom drawer inside CFD Tunnel workspace for Top-N SU2 audit inspection."""

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CfdBatchDrawer")
        self.setStyleSheet(
            "QFrame#CfdBatchDrawer { background-color: #2A2A2A; border-top: 1px solid #222222; }"
        )
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 6)
        root.setSpacing(4)

        bar = QHBoxLayout()
        lbl = QLabel("Audit CFD Batch Top N (SU2 Navier-Stokes)", self)
        lbl.setStyleSheet("color: #E6E6E6; font-size: 11px; font-weight: 700;")
        bar.addWidget(lbl)
        bar.addStretch(1)
        bar.addWidget(QLabel("Top N :", self))
        self.spin_top_n = QSpinBox(self)
        self.spin_top_n.setRange(1, 10)
        self.spin_top_n.setValue(3)
        bar.addWidget(self.spin_top_n)
        self.btn_launch_batch = QPushButton("Auditer Top N", self)
        bar.addWidget(self.btn_launch_batch)
        root.addLayout(bar)

        self.table = QTableWidget(0, 5, self)
        self.table.setHorizontalHeaderLabels(["Candidat", "CL (CFD)", "CD (CFD)", "L/D", "Statut"])
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        root.addWidget(self.table, stretch=1)

    def populate_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Populate compact Top-N CFD audit summary table."""
        self.table.setRowCount(len(rows))
        for r_idx, row in enumerate(rows):
            cl = float(row.get("cl_cfd", row.get("CL_cruise", 0.0)) or 0.0)
            cd = float(row.get("cd_cfd", row.get("CD", 0.02)) or 0.02)
            ld = cl / max(cd, 1e-6)
            vals = (
                str(row.get("id", f"#{r_idx + 1:03d}")),
                f"{cl:.3f}",
                f"{cd:.4f}",
                f"{ld:.2f}",
                str(row.get("status", "Prêt")),
            )
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(r_idx, c_idx, it)


class StudioWorkspaceManager(QWidget):
    """Blender 4.x spatial workspace orchestrator unifying TopBar, 3D Viewport, Outliner, Properties, Analytics, and Export."""

    workspaceChanged = Signal(str)
    pareto3dUpdated = Signal(object)
    timelineMorphUpdated = Signal(dict)
    probePointReceived = Signal(dict)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
        *,
        dark_mode: bool = True,
        viewport: QWidget | None = None,
        state_path: Path | str | None = None,
        auto_persist_state: bool | None = None,
    ) -> None:
        """Construct the multi-workspace Blender studio shell and wire all cross-editor signals."""
        super().__init__(parent)
        self.setObjectName("StudioWorkspaceManager")
        self.resize(1400, 860)
        self.setMinimumSize(900, 560)
        self._dark_mode = bool(dark_mode)
        self._job: JobConfig = job if job is not None else JobConfig()
        self._active_workspace: str = "Modeling"
        self._hosts_by_name: dict[str, DetachablePanelHost] = {}
        self.last_probe_point: dict[str, Any] | None = None

        self._state_path: Path = (
            Path(state_path) if state_path is not None else default_workspace_state_path()
        )
        if auto_persist_state is None:
            self._auto_persist_state: bool = (state_path is not None) or (
                not is_headless_qt() and "PYTEST_CURRENT_TEST" not in os.environ
            )
        else:
            self._auto_persist_state = bool(auto_persist_state)
        self._used_state_fallback: bool = False
        self._resources_closed: bool = False
        self._custom_shortcuts: dict[str, str] = dict(DEFAULT_SHORTCUTS)
        self._recent_projects: list[str] = []
        self._t_panel_width: int = 42
        self._n_panel_width: int = 220
        self._last_splitter_sizes: dict[str, list[int]] = WorkspaceState.factory_defaults().splitters

        apply_blender_theme(self, dark_mode=self._dark_mode)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # -- TopBar Unifiée 32 px ---------------------------------------- #
        self.top_bar = WorkspaceTopBar(self)
        self.top_bar.workspaceSelected.connect(self.set_workspace)
        root.addWidget(self.top_bar)

        # -- Splitter Principal Horizontal ------------------------------- #
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setObjectName("WorkspaceMainSplitter")
        self.main_splitter.setHandleWidth(2)
        self.main_splitter.setChildrenCollapsible(False)

        # Zone gauche : Viewport 3D Studio + tiroir bas CFD Tunnel
        self.center_splitter = QSplitter(Qt.Orientation.Vertical, self.main_splitter)
        self.center_splitter.setObjectName("WorkspaceCenterSplitter")
        self.center_splitter.setHandleWidth(2)

        if viewport is not None:
            self.viewport_studio: Any = viewport
        else:
            from droneopt.desktop.editors import viewport_3d_studio as _vp_mod

            vp_cls = getattr(_vp_mod, "AerodynamicViewportStudio", None) or getattr(
                _vp_mod, "Viewport3DStudio"
            )
            self.viewport_studio = vp_cls(self._job, self.center_splitter, dark_mode=self._dark_mode)
        self.viewport_studio.setMinimumWidth(200)
        self.center_splitter.addWidget(self.viewport_studio)

        self.cfd_drawer = CfdBatchDrawer()
        self.cfd_drawer_host = DetachablePanelHost("Audit CFD Top N", self.cfd_drawer, parent=self.center_splitter)
        self.cfd_drawer_host.hide()
        self.center_splitter.addWidget(self.cfd_drawer_host)
        self.center_splitter.setStretchFactor(0, 4)
        self.center_splitter.setStretchFactor(1, 1)
        self.main_splitter.addWidget(self.center_splitter)

        # Zone droite : Pile d'éditeurs selon le Workspace actif
        self.right_stack = QStackedWidget(self.main_splitter)
        self.right_stack.setObjectName("WorkspaceRightStack")
        self.right_stack.setMinimumWidth(40)
        self.right_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        # Page 0 : Modeling (Outliner haut + Properties bas)
        self.modeling_right_splitter = QSplitter(Qt.Orientation.Vertical, self.right_stack)
        self.modeling_right_splitter.setHandleWidth(2)
        self.modeling_right_splitter.setMinimumWidth(40)
        self.outliner_editor = OutlinerEditor(self._job)
        self.properties_editor = PropertiesEditor(self._job)
        self.outliner_host = DetachablePanelHost("Outliner", self.outliner_editor, show_header=True)
        self.properties_host = DetachablePanelHost("Propriétés", self.properties_editor, show_header=True)
        self.modeling_right_splitter.addWidget(self.outliner_host)
        self.modeling_right_splitter.addWidget(self.properties_host)
        self.modeling_right_splitter.setStretchFactor(0, 3)
        self.modeling_right_splitter.setStretchFactor(1, 5)
        self.right_stack.addWidget(self.modeling_right_splitter)

        # Page 1 : Optimization (AnalyticsDrawer PyQtGraph)
        self.analytics_drawer = AnalyticsDrawer()
        self.analytics_host = DetachablePanelHost("Tiroir Analytique", self.analytics_drawer, show_header=False)
        self.analytics_host.setMinimumWidth(40)
        self.analytics_drawer.detachRequested.connect(self.analytics_host.toggle_detach)
        self.right_stack.addWidget(self.analytics_host)

        # Page 2 : CFD Tunnel (Bandeau inspection compact 12 %)
        self.cfd_side_panel = QFrame(self.right_stack)
        self.cfd_side_panel.setObjectName("CfdTunnelSidePanel")
        self.cfd_side_panel.setMinimumWidth(40)
        self.cfd_side_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.cfd_side_panel.setStyleSheet("background-color: #303030; border-left: 1px solid #222222;")
        cfd_side_layout = QVBoxLayout(self.cfd_side_panel)
        cfd_side_layout.setContentsMargins(6, 8, 6, 8)
        cfd_side_layout.setSpacing(6)
        lbl_cfd_side = QLabel("Champs CFD", self.cfd_side_panel)
        lbl_cfd_side.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 11px;")
        cfd_side_layout.addWidget(lbl_cfd_side)
        self.combo_tunnel_scalar = QComboBox(self.cfd_side_panel)
        self.combo_tunnel_scalar.addItems(["Cp", "Mach", "|V|", "Pressure"])
        self.combo_tunnel_scalar.setMinimumWidth(40)
        cfd_side_layout.addWidget(self.combo_tunnel_scalar)
        cfd_side_layout.addStretch(1)
        self.right_stack.addWidget(self.cfd_side_panel)

        # Page 3 : Export & Fab
        self.export_panel = ExportFabPanel(self._job)
        self.export_host = DetachablePanelHost("Export & Fabrication", self.export_panel, show_header=True)
        self.export_host.setMinimumWidth(40)
        self.right_stack.addWidget(self.export_host)

        self.main_splitter.addWidget(self.right_stack)
        root.addWidget(self.main_splitter, stretch=1)

        # -- Dope Sheet / Timeline Interactive (95 px) ------------------- #
        self.timeline_editor = TimelineEditor(self)
        root.addWidget(self.timeline_editor)

        self._hosts_by_name = {
            "outliner": self.outliner_host,
            "properties": self.properties_host,
            "analytics": self.analytics_host,
            "export": self.export_host,
            "cfd_drawer": self.cfd_drawer_host,
        }

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(2000)
        self._telemetry_timer.timeout.connect(self.top_bar.refresh_telemetry)

        self._wire_cross_editors()
        if self._auto_persist_state:
            self.restore_workspace_state()
        else:
            self.set_workspace("Modeling")

    @property
    def active_workspace(self) -> str:
        """Return currently active workspace name."""
        return self._active_workspace

    @property
    def job_config(self) -> JobConfig:
        """Return active JobConfig across all studio editors."""
        return self._job

    @property
    def state_path(self) -> Path:
        """Return target JSON path for workspace state persistence."""
        return self._state_path

    @property
    def used_state_fallback(self) -> bool:
        """Return True when last workspace state restore fell back to factory defaults."""
        return self._used_state_fallback

    @property
    def custom_shortcuts(self) -> dict[str, str]:
        """Return configured studio keyboard shortcuts."""
        return dict(self._custom_shortcuts)

    def set_custom_shortcut(self, action: str, key_sequence: str) -> None:
        """Assign a custom keyboard shortcut for a studio action."""
        act = str(action).strip()
        seq = str(key_sequence).strip()
        if act and seq:
            self._custom_shortcuts[act] = seq

    def reset_custom_shortcuts(self) -> None:
        """Restore default studio keyboard shortcuts."""
        self._custom_shortcuts = dict(DEFAULT_SHORTCUTS)

    @property
    def recent_projects(self) -> list[str]:
        """Return recently explored project file paths (most recent first)."""
        return list(self._recent_projects)

    def add_recent_project(self, project_path: Path | str) -> list[str]:
        """Record a project file path at the front of the deduplicated MRU history."""
        cleaned = str(project_path).strip()
        if not cleaned:
            return list(self._recent_projects)
        self._recent_projects = [p for p in self._recent_projects if p != cleaned]
        self._recent_projects.insert(0, cleaned)
        self._recent_projects = self._recent_projects[:MAX_RECENT_PROJECTS]
        return list(self._recent_projects)

    def clear_recent_projects(self) -> None:
        """Clear the recently opened projects list."""
        self._recent_projects.clear()

    def _wire_cross_editors(self) -> None:
        self.properties_editor.bind_outliner(self.outliner_editor)
        self.properties_editor.jobChanged.connect(self._on_job_edited)
        self.outliner_editor.visibilityChanged.connect(self._on_outliner_visibility_changed)
        self.outliner_editor.wireframeToggled.connect(self._on_outliner_wireframe_toggled)

        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading):
            self.top_bar.shadingSelected.connect(set_shading)

        shading_sig = getattr(self.viewport_studio, "shadingModeChanged", None)
        if shading_sig is not None and hasattr(shading_sig, "connect"):
            shading_sig.connect(self.top_bar.set_active_shading)

        probe_sig = getattr(self.viewport_studio, "probePointSelected", None)
        if probe_sig is not None and hasattr(probe_sig, "connect"):
            probe_sig.connect(self._on_viewport_probe_selected)

        self.combo_tunnel_scalar.currentTextChanged.connect(self._on_tunnel_scalar_changed)

        self.analytics_drawer.candidateHovered.connect(self._on_pareto_candidate_activated)
        self.analytics_drawer.candidateSelected.connect(self._on_pareto_candidate_activated)

        self.timeline_editor.geometryMorphRequested.connect(self._on_timeline_geometry_morph)
        self.timeline_editor.cfdParticlePayloadRequested.connect(self._on_timeline_cfd_particles)

        for host in self._hosts_by_name.values():
            host.detachedChanged.connect(lambda _detached: self._apply_splitter_ratios(self._active_workspace))

    def _on_viewport_probe_selected(self, payload: Mapping[str, Any]) -> None:
        self.last_probe_point = dict(payload)
        self.probePointReceived.emit(dict(payload))

    def _on_tunnel_scalar_changed(self, scalar_name: str) -> None:
        combo = getattr(self.viewport_studio, "combo_scalar", None)
        if combo is not None and hasattr(combo, "setCurrentText"):
            combo.setCurrentText(scalar_name)
        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading) and self._active_workspace == "CFD Tunnel":
            set_shading("CFD Physics")

    def _on_job_edited(self, updated_job: JobConfig) -> None:
        self._job = updated_job
        set_job = getattr(self.viewport_studio, "set_job_config", None)
        if callable(set_job):
            set_job(updated_job, reset_camera=False)
        else:
            loader = getattr(self.viewport_studio, "load_candidate_geometry", None)
            if callable(loader):
                loader({"x": [float(v) for v in updated_job.start()], "name": updated_job.name})
        self.outliner_editor.populate_from_job(updated_job)
        self.export_panel.set_job_config(updated_job)

    def _on_outliner_visibility_changed(self, item_key: str, visible: bool) -> None:
        actor_map = {
            "wing_surfaces": getattr(self.viewport_studio, "main_surface_actor", None),
            "internal_structure": getattr(self.viewport_studio, "internal_spars_actor", None),
            "cg_markers": getattr(self.viewport_studio, "cg_actor", None),
            "prop_blades": getattr(self.viewport_studio, "propeller_actor", None),
        }
        actor = actor_map.get(item_key)
        if actor is not None and hasattr(actor, "SetVisibility"):
            actor.SetVisibility(bool(visible))
            plotter = getattr(self.viewport_studio, "plotter", None)
            if plotter is not None and hasattr(plotter, "render"):
                plotter.render()

    def _on_outliner_wireframe_toggled(self, item_key: str, wireframe: bool) -> None:
        main_actor = getattr(self.viewport_studio, "main_surface_actor", None)
        if item_key == "wing_surfaces" and main_actor is not None:
            prop = main_actor.GetProperty()
            if wireframe:
                prop.SetRepresentationToWireframe()
            else:
                prop.SetRepresentationToSurface()
            plotter = getattr(self.viewport_studio, "plotter", None)
            if plotter is not None and hasattr(plotter, "render"):
                plotter.render()

    def _dispatch_candidate_to_viewport(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(candidate)
        raw_x = payload.get("x", payload.get("vector"))
        dna_vec = (
            [float(v) for v in raw_x]
            if isinstance(raw_x, Sequence) and not isinstance(raw_x, (str, bytes))
            else []
        )

        loader = getattr(self.viewport_studio, "load_candidate_geometry", None)
        if callable(loader):
            loader(payload)
        else:
            updater = getattr(self.viewport_studio, "update_from_vector", None)
            if callable(updater) and dna_vec:
                updater(dna_vec, self._job, metrics=payload)
            else:
                hud_updater = getattr(self.viewport_studio, "update_hud_metrics", None)
                if callable(hud_updater):
                    hud_updater(payload)
        return payload

    def _on_pareto_candidate_activated(self, candidate: Mapping[str, Any]) -> None:
        payload = self._dispatch_candidate_to_viewport(candidate)
        self.pareto3dUpdated.emit(payload)

    def _on_timeline_geometry_morph(self, payload: Mapping[str, Any]) -> None:
        dispatched = self._dispatch_candidate_to_viewport(payload)
        self.timelineMorphUpdated.emit(dispatched)

    def _on_timeline_cfd_particles(self, payload: Mapping[str, Any]) -> None:
        TimelineEditor.dispatch_cfd_particle_step(self.viewport_studio, payload)

    def _set_viewport_panel_visible(self, panel_attr: str, toggle_method: str, visible: bool) -> None:
        """Safely synchronize a viewport T/N panel visibility via duck-typing."""
        panel = getattr(self.viewport_studio, panel_attr, None)
        toggle_fn = getattr(self.viewport_studio, toggle_method, None)

        if panel is not None and hasattr(panel, "isHidden") and hasattr(panel, "setVisible"):
            current_vis = not bool(panel.isHidden())
            if current_vis != visible:
                if callable(toggle_fn):
                    toggle_fn()
                if (not bool(panel.isHidden())) != visible:
                    panel.setVisible(visible)
            return

        state_attr = f"{panel_attr}_visible"
        if hasattr(self.viewport_studio, state_attr):
            current_vis = bool(getattr(self.viewport_studio, state_attr))
            if current_vis != visible and callable(toggle_fn):
                toggle_fn()

    def _apply_splitter_ratios(self, workspace_name: str) -> tuple[int, int]:
        r_left, r_right = WORKSPACE_RATIOS[workspace_name]
        # Avoid QStackedWidget inactive-page minimumSizeHint clamping narrow panes (e.g. 88% / 12%)
        for idx in range(self.right_stack.count()):
            page = self.right_stack.widget(idx)
            if idx == self.right_stack.currentIndex():
                page.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
            else:
                page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        total_w = sum(self.main_splitter.sizes())
        if total_w <= 100:
            total_w = max(1000, self.width())
        left_px = max(200, int(round(total_w * r_left)))
        right_px = max(40, total_w - left_px)
        self.main_splitter.setSizes([left_px, right_px])
        return (left_px, right_px)

    def set_workspace(self, workspace_name: str) -> tuple[int, int]:
        """Switch active workspace layout and apply exact Blender splitter proportions."""
        norm = _WORKSPACE_ALIASES.get(str(workspace_name).strip().lower(), workspace_name)
        if norm not in WORKSPACE_RATIOS:
            raise ValueError(f"Workspace inconnu : {workspace_name!r} (attendu {WORKSPACES})")
        self._active_workspace = norm
        self.top_bar.set_active_workspace(norm)

        page_idx = WORKSPACES.index(norm)
        self.right_stack.setCurrentIndex(page_idx)

        in_cfd = norm == "CFD Tunnel"
        self.cfd_drawer_host.setVisible(in_cfd)
        self.timeline_editor.set_mode(MODE_CFD_PARTICLES if in_cfd else MODE_EVOLUTION)
        if in_cfd:
            self._set_viewport_panel_visible("t_panel", "toggle_t_panel", True)
            self._set_viewport_panel_visible("n_panel", "toggle_n_panel", False)
            total_h = max(600, sum(self.center_splitter.sizes()) or self.height())
            self.center_splitter.setSizes([int(round(0.78 * total_h)), int(round(0.22 * total_h))])
        else:
            self._set_viewport_panel_visible("n_panel", "toggle_n_panel", False)

        sizes = self._apply_splitter_ratios(norm)
        self.workspaceChanged.emit(norm)
        return sizes

    def _resolve_host(self, target: str | QWidget) -> DetachablePanelHost:
        if isinstance(target, str):
            key = target.strip().lower()
            if key in self._hosts_by_name:
                return self._hosts_by_name[key]
            for host in self._hosts_by_name.values():
                if key in host._title.lower():
                    return host
            raise KeyError(f"Éditeur introuvable : {target!r}")
        for host in self._hosts_by_name.values():
            if target is host or target is host.editor:
                return host
        raise KeyError(f"Hôte détachable introuvable pour {target!r}")

    def detach_editor(self, target: str | QWidget) -> QWidget:
        """Detach the specified editor into a standalone multi-monitor window."""
        host = self._resolve_host(target)
        return host.detach()

    def reattach_editor(self, target: str | QWidget) -> QWidget:
        """Reinsert a floating editor cleanly back into its workspace slot."""
        host = self._resolve_host(target)
        widget = host.reattach()
        self._apply_splitter_ratios(self._active_workspace)
        return widget

    def _read_viewport_panel_state(
        self,
        panel_attr: str,
        width_attr: str,
        default_vis: bool,
        default_width: int,
    ) -> tuple[bool, int]:
        """Safely read T/N panel visibility and width from viewport_studio via duck-typing."""
        panel = getattr(self.viewport_studio, panel_attr, None)
        stored_w = int(getattr(self, width_attr, default_width))
        if panel is not None and hasattr(panel, "isHidden"):
            visible = not bool(panel.isHidden())
            width = stored_w
            if hasattr(panel, "minimumWidth") and hasattr(panel, "maximumWidth"):
                min_w = int(panel.minimumWidth())
                max_w = int(panel.maximumWidth())
                if 0 < min_w == max_w < 10000:
                    width = max_w
                elif visible and self.isVisible() and hasattr(panel, "width") and int(panel.width()) > 0:
                    width = int(panel.width())
            elif visible and self.isVisible() and hasattr(panel, "width") and int(panel.width()) > 0:
                width = int(panel.width())
            return (visible, width)

        state_attr = f"{panel_attr}_visible"
        visible = bool(getattr(self.viewport_studio, state_attr, default_vis))
        return (visible, stored_w)

    def _apply_viewport_panel_width(self, panel_attr: str, width_attr: str, width: int) -> None:
        """Apply persisted T/N panel width safely via duck-typing."""
        setattr(self, width_attr, int(width))
        panel = getattr(self.viewport_studio, panel_attr, None)
        if panel is not None and hasattr(panel, "setFixedWidth"):
            panel.setFixedWidth(int(width))
            reposition = getattr(self.viewport_studio, "_reposition_overlays", None)
            if callable(reposition):
                reposition()

    def _read_splitter_sizes(self, name: str, splitter: QSplitter | None) -> list[int]:
        """Read positive QSplitter pane sizes, falling back to last known valid sizes."""
        if splitter is not None:
            sizes = [int(s) for s in splitter.sizes()]
            if len(sizes) >= 2 and sum(sizes) > 0 and all(s > 0 for s in sizes):
                self._last_splitter_sizes[name] = sizes
                return sizes
        return list(self._last_splitter_sizes.get(name, [100, 100]))

    def capture_workspace_state(self) -> WorkspaceState:
        """Capture current QSplitter ratios, T/N panel geometry, shading, shortcuts, and MRU."""
        splitters = {
            "main_splitter": self._read_splitter_sizes("main_splitter", self.main_splitter),
            "center_splitter": self._read_splitter_sizes("center_splitter", self.center_splitter),
            "modeling_right_splitter": self._read_splitter_sizes(
                "modeling_right_splitter", self.modeling_right_splitter
            ),
            "analytics_plots_splitter": self._read_splitter_sizes(
                "analytics_plots_splitter",
                getattr(self.analytics_drawer, "plots_splitter", None),
            ),
        }
        t_vis, t_width = self._read_viewport_panel_state("t_panel", "_t_panel_width", True, 42)
        n_vis, n_width = self._read_viewport_panel_state("n_panel", "_n_panel_width", False, 220)

        shading_mode = str(getattr(self.viewport_studio, "shading_mode", "Solid Clay"))
        if shading_mode not in ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics"):
            shading_mode = "Solid Clay"

        cfd_field = str(
            getattr(self.viewport_studio, "active_cfd_field", "")
            or self.combo_tunnel_scalar.currentText()
            or "Cp"
        )

        win_w = max(900, int(self.width()))
        win_h = max(560, int(self.height()))
        return WorkspaceState(
            active_workspace=self._active_workspace,
            dark_mode=self._dark_mode,
            window_size=(win_w, win_h),
            splitters=splitters,
            t_panel_visible=t_vis,
            t_panel_width=t_width,
            n_panel_visible=n_vis,
            n_panel_width=n_width,
            shading_mode=shading_mode,
            cfd_scalar_field=cfd_field,
            custom_shortcuts=dict(self._custom_shortcuts),
            recent_projects=list(self._recent_projects),
        )

    def apply_workspace_state(self, state: WorkspaceState) -> None:
        """Restore a validated ``WorkspaceState`` cleanly across all editors and splitters."""
        self._custom_shortcuts = dict(state.custom_shortcuts)
        self._recent_projects = list(state.recent_projects)
        self._last_splitter_sizes = {k: list(v) for k, v in state.splitters.items()}

        if bool(state.dark_mode) != self._dark_mode:
            self._dark_mode = bool(state.dark_mode)
            apply_blender_theme(self, dark_mode=self._dark_mode)

        self.resize(int(state.window_size[0]), int(state.window_size[1]))
        self.set_workspace(state.active_workspace)

        self._apply_viewport_panel_width("t_panel", "_t_panel_width", state.t_panel_width)
        self._apply_viewport_panel_width("n_panel", "_n_panel_width", state.n_panel_width)
        self._set_viewport_panel_visible("t_panel", "toggle_t_panel", state.t_panel_visible)
        self._set_viewport_panel_visible("n_panel", "toggle_n_panel", state.n_panel_visible)

        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading):
            try:
                set_shading(state.shading_mode)
            except Exception:  # noqa: BLE001
                pass
        self.top_bar.set_active_shading(state.shading_mode)

        set_cfd_field = getattr(self.viewport_studio, "set_cfd_scalar_field", None)
        if callable(set_cfd_field) and state.cfd_scalar_field:
            try:
                set_cfd_field(state.cfd_scalar_field)
            except Exception:  # noqa: BLE001
                pass

        splitter_map: dict[str, QSplitter | None] = {
            "main_splitter": self.main_splitter,
            "center_splitter": self.center_splitter,
            "modeling_right_splitter": self.modeling_right_splitter,
            "analytics_plots_splitter": getattr(self.analytics_drawer, "plots_splitter", None),
        }
        for sp_name, sp_widget in splitter_map.items():
            sizes = state.splitters.get(sp_name)
            if (
                sp_widget is not None
                and isinstance(sizes, list)
                and len(sizes) == sp_widget.count()
                and all(s > 0 for s in sizes)
            ):
                sp_widget.setSizes([int(s) for s in sizes])

    def save_workspace_state(self, path: Path | str | None = None) -> Path:
        """Persist current workspace layout, T/N geometry, shading, shortcuts, and MRU to JSON."""
        target = Path(path) if path is not None else self._state_path
        state = self.capture_workspace_state()
        return persist_workspace_state(state, target)

    def restore_workspace_state(
        self,
        path: Path | str | None = None,
    ) -> tuple[WorkspaceState, bool]:
        """Restore workspace state from JSON, falling back cleanly to factory defaults if invalid."""
        target = Path(path) if path is not None else self._state_path
        state, used_fallback = load_workspace_state(target)
        self._used_state_fallback = used_fallback
        self.apply_workspace_state(state)
        return (state, used_fallback)

    def close_resources(self) -> None:
        """Persist workspace state, stop timers, reattach floating windows, and release VTK plotter."""
        if self._resources_closed:
            return
        if self._auto_persist_state:
            try:
                self.save_workspace_state()
            except OSError:
                pass
        self._resources_closed = True
        self.timeline_editor.stop()
        if self._telemetry_timer.isActive():
            self._telemetry_timer.stop()
        for host in self._hosts_by_name.values():
            if host.is_detached:
                host.reattach()
        close_fn = getattr(self.viewport_studio, "close_resources", None)
        if callable(close_fn):
            close_fn()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release studio resources cleanly on window close."""
        self.close_resources()
        super().closeEvent(event)


WorkspaceOrchestrator = StudioWorkspaceManager
