"""Onglet 3 : Nuage de Pareto interactif, silhouette géométrique et audit CFD SU2."""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pyqtgraph as pg  # type: ignore[import-untyped]
from PySide6.QtCore import Qt, QThreadPool, Signal
from PySide6.QtWidgets import (
    QComboBox,
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QPushButton,
    QSpinBox,
    QSplitter,
    QStyledItemDelegate,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig, decode, planform
from droneopt.desktop.theme import get_palette
from droneopt.desktop.workers import WorkerRunnable
from droneopt.service import (
    rank_pareto_with_cfd,
    run_pareto_cfd_batch,
)


class _NumericFormatDelegate(QStyledItemDelegate):
    """Render numeric float cells with custom engineering format strings while keeping native C++ sorting."""

    def __init__(self, fmt: str, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self._fmt = fmt

    def displayText(self, value: Any, locale: Any) -> str:
        """Format float cell values cleanly without subclassing QTableWidgetItem."""
        if isinstance(value, (int, float)) and not isinstance(value, bool):
            return format(float(value), self._fmt)
        return super().displayText(value, locale)


def compute_delta_ld_pct(
    cl_vlm: float,
    cd_vlm: float,
    cl_cfd: float | None,
    cd_cfd: float | None,
) -> float | None:
    """Compute exact relative efficiency delta ((L/D)_CFD - (L/D)_VLM) / (L/D)_VLM * 100."""
    if cl_cfd is None or cd_cfd is None:
        return None
    if not (
        np.isfinite(cl_vlm)
        and np.isfinite(cd_vlm)
        and np.isfinite(cl_cfd)
        and np.isfinite(cd_cfd)
    ):
        return None
    if abs(cd_vlm) <= 1e-12 or abs(cd_cfd) <= 1e-12:
        return None
    ld_vlm = float(cl_vlm) / float(cd_vlm)
    ld_cfd = float(cl_cfd) / float(cd_cfd)
    if abs(ld_vlm) <= 1e-12:
        return None
    return float(((ld_cfd - ld_vlm) / abs(ld_vlm)) * 100.0)


class ParetoCfdTab(QWidget):
    """Tab 3 managing interactive 2D Pareto scatter plot, wing silhouette, and SU2 Top-N CFD audit."""

    sig_candidate_selected = Signal(dict)
    sig_reranked = Signal(list)

    TABLE_COLUMNS: tuple[str, ...] = (
        "Candidat",
        "CL (VLM)",
        "CD (VLM)",
        "CL (CFD)",
        "CD (CFD)",
        "Δ(L/D) %",
        "Statut",
    )

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the split Pareto scatter + planform silhouette view and CFD comparison table."""
        super().__init__(parent)
        self.setObjectName("ParetoCfdTab")

        self._job: JobConfig = JobConfig()
        self._thread_pool: QThreadPool | None = None
        self._records: list[dict[str, Any]] = []
        self._cfd_results: list[Any] = []
        self._cfd_available: bool = True
        self.selected_candidate: dict[str, Any] | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(12, 12, 12, 12)
        root.setSpacing(10)

        # -- Header & Contrôles Audit CFD -------------------------------- #
        hdr_card = QFrame(self)
        hdr_card.setProperty("card", True)
        hdr_layout = QVBoxLayout(hdr_card)
        hdr_layout.setContentsMargins(12, 10, 12, 10)
        hdr_layout.setSpacing(8)

        title_row = QHBoxLayout()
        title = QLabel("Nuage de Pareto Interactif & Audit CFD Multi-Candidats", hdr_card)
        title.setProperty("sectionTitle", True)
        self.lbl_cfd_summary = QLabel("Critères CFD : —", hdr_card)
        self.lbl_cfd_summary.setProperty("muted", True)
        title_row.addWidget(title)
        title_row.addStretch(1)
        title_row.addWidget(self.lbl_cfd_summary)
        hdr_layout.addLayout(title_row)

        ctrl_row = QHBoxLayout()
        ctrl_row.addWidget(QLabel("Abscisse :", hdr_card))
        self.combo_x_axis = QComboBox(hdr_card)
        self.combo_x_axis.addItems(["CD", "mass_kg"])
        self.combo_x_axis.currentTextChanged.connect(lambda _t: self._refresh_scatter_plot())
        ctrl_row.addWidget(self.combo_x_axis)

        ctrl_row.addWidget(QLabel("Ordonnée :", hdr_card))
        self.combo_y_axis = QComboBox(hdr_card)
        self.combo_y_axis.addItems(["CL_cruise", "finesse"])
        self.combo_y_axis.currentTextChanged.connect(lambda _t: self._refresh_scatter_plot())
        ctrl_row.addWidget(self.combo_y_axis)

        ctrl_row.addSpacing(12)
        ctrl_row.addWidget(QLabel("Top N :", hdr_card))
        self.spin_top_n = QSpinBox(hdr_card)
        self.spin_top_n.setRange(1, 10)
        self.spin_top_n.setValue(3)
        ctrl_row.addWidget(self.spin_top_n)

        self.btn_audit_cfd = QPushButton("Auditer le Top N Pareto en CFD SU2", hdr_card)
        self.btn_audit_cfd.setObjectName("AuditTopNButton")
        self.btn_audit_cfd.setProperty("accent", True)
        self.btn_audit_cfd.clicked.connect(lambda: self.launch_top_n_audit())
        ctrl_row.addWidget(self.btn_audit_cfd)

        self.btn_rerank_cfd = QPushButton("Reclasser le Front de Pareto selon la fidélité CFD", hdr_card)
        self.btn_rerank_cfd.setObjectName("RerankParetoButton")
        self.btn_rerank_cfd.clicked.connect(self.apply_cfd_reranking)
        ctrl_row.addWidget(self.btn_rerank_cfd)
        ctrl_row.addStretch(1)
        hdr_layout.addLayout(ctrl_row)

        self.lbl_cfd_unavailable_banner = QLabel("", hdr_card)
        self.lbl_cfd_unavailable_banner.setObjectName("CfdUnavailableBanner")
        self.lbl_cfd_unavailable_banner.setWordWrap(True)
        self.lbl_cfd_unavailable_banner.setStyleSheet("color: #F59E0B; font-weight: 600;")
        self.lbl_cfd_unavailable_banner.setVisible(False)
        hdr_layout.addWidget(self.lbl_cfd_unavailable_banner)
        root.addWidget(hdr_card)

        # -- Splitter Nuage Pareto (gauche) / Fiche & Silhouette (droite) #
        top_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.pareto_plot = pg.PlotWidget(title="Front de Pareto (clic sur candidat)")
        self.pareto_plot.setObjectName("ParetoScatterPlot")
        self.pareto_plot.showGrid(x=True, y=True, alpha=0.25)
        self.scatter_item = pg.ScatterPlotItem(size=10, hoverable=True)
        self.scatter_item.sigClicked.connect(self._on_scatter_clicked)
        self.pareto_plot.addItem(self.scatter_item)

        detail_panel = QFrame(top_splitter)
        detail_panel.setProperty("card", True)
        detail_layout = QVBoxLayout(detail_panel)
        detail_layout.setContentsMargins(10, 8, 10, 8)
        detail_layout.setSpacing(6)

        self.lbl_candidate_detail = QLabel("Aucun candidat sélectionné.", detail_panel)
        self.lbl_candidate_detail.setWordWrap(True)
        detail_layout.addWidget(self.lbl_candidate_detail)

        self.silhouette_plot = pg.PlotWidget(title="Silhouette Géométrique (Vue en plan)")
        self.silhouette_plot.setObjectName("CandidateSilhouettePlot")
        self.silhouette_plot.showGrid(x=True, y=True, alpha=0.2)
        self.silhouette_plot.setAspectLocked(True)
        self.silhouette_plot.setLabel("bottom", "Envergure Y (m)")
        self.silhouette_plot.setLabel("left", "Longitudinal X (m)")
        detail_layout.addWidget(self.silhouette_plot, stretch=1)

        top_splitter.addWidget(self.pareto_plot)
        top_splitter.addWidget(detail_panel)
        top_splitter.setStretchFactor(0, 6)
        top_splitter.setStretchFactor(1, 4)
        root.addWidget(top_splitter, stretch=3)

        # -- Tableau Comparatif Multi-Candidats -------------------------- #
        self.candidates_table = QTableWidget(0, len(self.TABLE_COLUMNS), self)
        self.candidates_table.setObjectName("ParetoCfdTable")
        self.candidates_table.setHorizontalHeaderLabels(list(self.TABLE_COLUMNS))
        self.candidates_table.verticalHeader().setVisible(False)
        self.candidates_table.setAlternatingRowColors(True)
        self.candidates_table.setSortingEnabled(True)
        self.candidates_table.setItemDelegateForColumn(1, _NumericFormatDelegate(".3f", self.candidates_table))
        self.candidates_table.setItemDelegateForColumn(2, _NumericFormatDelegate(".4f", self.candidates_table))
        self.candidates_table.setItemDelegateForColumn(3, _NumericFormatDelegate(".3f", self.candidates_table))
        self.candidates_table.setItemDelegateForColumn(4, _NumericFormatDelegate(".4f", self.candidates_table))
        self.candidates_table.setItemDelegateForColumn(5, _NumericFormatDelegate("+.1f", self.candidates_table))
        header = self.candidates_table.horizontalHeader()
        header.setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.candidates_table.cellClicked.connect(self._on_table_row_clicked)
        root.addWidget(self.candidates_table, stretch=2)

    @property
    def cfd_available(self) -> bool:
        """Return True when an external Navier-Stokes CFD solver (SU2/OpenFOAM) is detected."""
        return self._cfd_available

    def apply_solver_availability(self, availability: Any) -> None:
        """Gracefully disable live CFD runs when external Navier-Stokes binaries are absent."""
        if isinstance(availability, Mapping):
            cfd_ok = bool(availability.get("su2_cfd")) or bool(
                availability.get("has_native_solver")
            )
        elif availability is None:
            cfd_ok = False
        else:
            cfd_ok = bool(getattr(availability, "su2_cfd", None)) or bool(
                getattr(availability, "has_native_solver", False)
            )

        self._cfd_available = cfd_ok
        self.btn_audit_cfd.setEnabled(cfd_ok)
        self.spin_top_n.setEnabled(cfd_ok)
        if cfd_ok:
            self.btn_audit_cfd.setToolTip(
                "Lancer l'audit RANS Navier-Stokes SU2 sur les N meilleurs candidats Pareto."
            )
            self.lbl_cfd_unavailable_banner.clear()
            self.lbl_cfd_unavailable_banner.setVisible(False)
        else:
            self.btn_audit_cfd.setToolTip(
                "Binaires CFD (SU2_CFD) non détectés : calculs Navier-Stokes désactivés. "
                "Les calculs VLM, le dimensionnement structural, NSGA-II et l'affichage 3D "
                "restent 100 % opérationnels."
            )
            self.lbl_cfd_unavailable_banner.setText(
                "Solveur CFD externe (SU2_CFD) non détecté — Audit Navier-Stokes désactivé ; "
                "calculs VLM, dimensionnement structural, NSGA-II et vue 3D 100 % actifs."
            )
            self.lbl_cfd_unavailable_banner.setVisible(True)

    def bind_thread_pool(self, thread_pool: QThreadPool) -> None:
        """Bind a QThreadPool for non-blocking SU2 Top-N batch CFD runs."""
        self._thread_pool = thread_pool

    def populate_pareto_results(self, records: Sequence[Mapping[str, Any]]) -> None:
        """Populate scatter plot and comparative table with exact numeric sorting."""
        self._records = [dict(r) for r in records]
        self.candidates_table.setSortingEnabled(False)
        self.candidates_table.setRowCount(len(self._records))

        for row_idx, rec in enumerate(self._records):
            cid = str(rec.get("id") or rec.get("design_id") or f"#{row_idx + 1:03d}")
            cl_vlm = float(rec.get("cl_vlm", rec.get("CL_cruise", rec.get("cl", 0.0))) or 0.0)
            cd_vlm = float(rec.get("cd_vlm", rec.get("CD", rec.get("cd", 0.0))) or 0.0)

            raw_cl_cfd = rec.get("cl_cfd", rec.get("CL_cfd"))
            raw_cd_cfd = rec.get("cd_cfd", rec.get("CD_cfd"))
            cl_cfd = float(raw_cl_cfd) if raw_cl_cfd is not None and np.isfinite(float(raw_cl_cfd)) else None
            cd_cfd = float(raw_cd_cfd) if raw_cd_cfd is not None and np.isfinite(float(raw_cd_cfd)) else None

            raw_delta = rec.get("delta_ld_pct")
            delta_ld: float | None
            if raw_delta is not None and np.isfinite(float(raw_delta)):
                delta_ld = float(raw_delta)
            else:
                delta_ld = compute_delta_ld_pct(cl_vlm, cd_vlm, cl_cfd, cd_cfd)

            status = str(rec.get("status") or ("CONVERGÉ" if cl_cfd is not None else "En attente"))

            # Store original record index in UserRole+1 on standard C++ QTableWidgetItem
            item_id = QTableWidgetItem(cid)
            item_id.setData(Qt.ItemDataRole.UserRole + 1, row_idx)

            def _num_item(val: float | None) -> QTableWidgetItem:
                it = QTableWidgetItem()
                if val is not None and np.isfinite(float(val)):
                    it.setData(Qt.ItemDataRole.EditRole, float(val))
                    it.setData(Qt.ItemDataRole.UserRole, float(val))
                else:
                    it.setText("—")
                return it

            item_cl_vlm = _num_item(cl_vlm)
            item_cd_vlm = _num_item(cd_vlm)
            item_cl_cfd = _num_item(cl_cfd)
            item_cd_cfd = _num_item(cd_cfd)
            item_delta = _num_item(delta_ld)
            item_status = QTableWidgetItem(status)

            for col_idx, item in enumerate(
                (item_id, item_cl_vlm, item_cd_vlm, item_cl_cfd, item_cd_cfd, item_delta, item_status)
            ):
                item.setFlags(item.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.candidates_table.setItem(row_idx, col_idx, item)

        self.candidates_table.setSortingEnabled(True)
        self._refresh_scatter_plot()
        if self._records:
            self.select_candidate(0)

    def _refresh_scatter_plot(self) -> None:
        """Update Pareto scatter plot coordinates for the chosen X/Y axes."""
        if not self._records:
            self.scatter_item.setData([])
            return

        x_key = self.combo_x_axis.currentText()
        y_key = self.combo_y_axis.currentText()
        self.pareto_plot.setLabel("bottom", x_key)
        self.pareto_plot.setLabel("left", y_key)

        spots: list[dict[str, Any]] = []
        for idx, rec in enumerate(self._records):
            if x_key == "CD":
                x_val = float(rec.get("CD", rec.get("cd_vlm", rec.get("cd", 0.0))) or 0.0)
            else:
                x_val = float(rec.get("mass_kg", 2.0) or 2.0)

            if y_key == "CL_cruise":
                y_val = float(rec.get("CL_cruise", rec.get("cl_vlm", rec.get("cl", 0.0))) or 0.0)
            else:
                cd_v = float(rec.get("CD", rec.get("cd_vlm", rec.get("cd", 1.0))) or 1.0)
                cl_v = float(rec.get("CL_cruise", rec.get("cl_vlm", rec.get("cl", 0.0))) or 0.0)
                y_val = float(rec.get("finesse", cl_v / max(cd_v, 1e-6)))

            has_cfd = rec.get("cl_cfd") is not None or str(rec.get("status", "")).upper().startswith("CONVERG")
            brush = pg.mkBrush("#22C55E" if has_cfd else "#38BDF8")
            spots.append({"pos": (x_val, y_val), "data": idx, "brush": brush})

        self.scatter_item.setData(spots)

    def _on_scatter_clicked(self, _plot_item: Any, points: Any) -> None:
        """Handle clicks on Pareto scatter markers safely for lists and NumPy arrays."""
        if points is None or len(points) == 0:
            return
        idx = points[0].data()
        if isinstance(idx, (int, np.integer)) and not isinstance(idx, bool):
            self.select_candidate(int(idx))

    def _on_table_row_clicked(self, row: int, _col: int) -> None:
        """Select candidate matching the clicked table row regardless of active sort order."""
        item = self.candidates_table.item(row, 0)
        if item is None:
            return
        rec_idx = item.data(Qt.ItemDataRole.UserRole + 1)
        if isinstance(rec_idx, int) and 0 <= rec_idx < len(self._records):
            self.select_candidate(rec_idx)

    def select_candidate(self, index: int) -> dict[str, Any] | None:
        """Update descriptive detail panel and 2D wing silhouette for the chosen candidate."""
        if not (0 <= index < len(self._records)):
            return None
        rec = self._records[index]
        self.selected_candidate = rec

        cid = str(rec.get("id") or rec.get("design_id") or f"#{index + 1:03d}")
        cl_vlm = float(rec.get("cl_vlm", rec.get("CL_cruise", rec.get("cl", 0.0))) or 0.0)
        cd_vlm = float(rec.get("cd_vlm", rec.get("CD", rec.get("cd", 0.0))) or 0.0)
        ld_vlm = cl_vlm / max(cd_vlm, 1e-9)
        mass = float(rec.get("mass_kg", self._job.mission.fixed_mass_kg) or 0.0)
        sm = float(rec.get("static_margin_pct", float("nan")))

        sm_txt = f"{sm:.2f} %" if np.isfinite(sm) else "—"
        self.lbl_candidate_detail.setText(
            f"<b>Candidat {cid}</b> | M_tot : {mass:.2f} kg | SM : {sm_txt}<br>"
            f"CL_VLM : {cl_vlm:.3f} | CD_VLM : {cd_vlm:.4f} | Finesse (L/D) : {ld_vlm:.2f}"
        )

        self.silhouette_plot.clear()
        design_keys = [
            "span", "c0", "r1", "r2", "r3", "r4",
            "sweep_inner", "sweep_outer", "tw_tip", "camber", "reflex",
        ]
        if all(k in rec for k in design_keys):
            pf = planform(decode([float(rec[k]) for k in design_keys], "smooth"))
        else:
            pf = planform(decode(self._job.start(), self._job.param_mode))

        y_le = np.concatenate([-pf.y[:0:-1], pf.y])
        x_le = np.concatenate([pf.x_le[:0:-1], pf.x_le])
        c_full = np.concatenate([pf.c[:0:-1], pf.c])
        x_te = x_le + c_full

        poly_y = np.concatenate([y_le, y_le[::-1], [y_le[0]]])
        poly_x = np.concatenate([x_le, x_te[::-1], [x_le[0]]])
        self.silhouette_plot.plot(
            poly_y,
            poly_x,
            pen=pg.mkPen("#38BDF8", width=2),
            fillLevel=0.0,
        )
        self.sig_candidate_selected.emit(rec)
        return rec

    def set_row_status(self, candidate_id: str, status: str) -> None:
        """Update table and record status string for a given candidate identifier."""
        for rec in self._records:
            cid = str(rec.get("id") or rec.get("design_id") or "")
            if cid == candidate_id:
                rec["status"] = status
                break
        for row in range(self.candidates_table.rowCount()):
            cell0 = self.candidates_table.item(row, 0)
            if cell0 is not None and cell0.text() == candidate_id:
                cell_st = self.candidates_table.item(row, 6)
                if cell_st is not None:
                    cell_st.setText(str(status))
                break

    def launch_top_n_audit(self, *, output_dir: Path | str | None = None) -> WorkerRunnable | None:
        """Dispatch run_pareto_cfd_batch for top N candidates onto QThreadPool."""
        if not self._cfd_available or not self._records:
            return None
        top_n = int(self.spin_top_n.value())
        for rec in self._records[:top_n]:
            cid = str(rec.get("id") or rec.get("design_id") or "")
            if cid:
                self.set_row_status(cid, "Maillage")

        if self._thread_pool is None:
            return None

        out_dir = Path(output_dir) if output_dir is not None else Path("runs") / "desktop_cfd_batch"
        batch_recs = [dict(r) for r in self._records[:top_n]]

        def _batch_task(progress_callback: Callable[[float, str], None] | None = None) -> dict[str, Any]:
            """Run the top-N audit in the background worker."""
            return run_pareto_cfd_batch(
                self._job,
                batch_recs,
                output_dir=out_dir,
                top_n=top_n,
                progress_callback=progress_callback,
            )

        worker = WorkerRunnable(_batch_task)
        worker.signals.sig_result.connect(self._on_cfd_batch_completed)
        self._thread_pool.start(worker)
        return worker

    def _on_cfd_batch_completed(self, payload: Mapping[str, Any]) -> None:
        """Merge finished SU2 CFD metrics into the table and refresh rankings."""
        results = list(payload.get("results", []))
        self._cfd_results = results
        by_id = {str(getattr(r, "design_id", "")): r for r in results}
        updated: list[dict[str, Any]] = []
        for rec in self._records:
            cid = str(rec.get("id") or rec.get("design_id") or "")
            merged = dict(rec)
            res = by_id.get(cid)
            if res is not None:
                merged["cl_cfd"] = float(res.cl_cfd) if np.isfinite(res.cl_cfd) else None
                merged["cd_cfd"] = float(res.cd_cfd) if np.isfinite(res.cd_cfd) else None
                merged["status"] = "CONVERGÉ" if res.status == "SUCCESS" else str(res.status)
            updated.append(merged)
        self.populate_pareto_results(updated)

    def apply_cfd_reranking(self, cfd_results: Sequence[Any] | None = None) -> list[dict[str, Any]]:
        """Re-rank Pareto candidates using rank_pareto_with_cfd fidelity rules."""
        if not self._records:
            return []
        source_cfd = list(cfd_results) if cfd_results is not None else self._cfd_results
        if not source_cfd:
            # Synthesize from table rows that already contain CFD values
            source_cfd = [
                {
                    "design_id": str(r.get("id") or r.get("design_id") or f"#{i + 1:03d}"),
                    "cl_vlm": r.get("cl_vlm", r.get("CL_cruise")),
                    "cd_vlm": r.get("cd_vlm", r.get("CD")),
                    "cl_cfd": r.get("cl_cfd"),
                    "cd_cfd": r.get("cd_cfd"),
                    "cauchy_converged": True,
                    "status": "SUCCESS",
                }
                for i, r in enumerate(self._records)
                if r.get("cl_cfd") is not None and r.get("cd_cfd") is not None
            ]
        if not source_cfd:
            return list(self._records)

        ranked_cands, _ = rank_pareto_with_cfd(
            self._records,
            source_cfd,
            self._job.cfd_criteria,
        )
        by_id = {str(r.get("id") or r.get("design_id") or f"#{i + 1:03d}"): r for i, r in enumerate(self._records)}
        reordered: list[dict[str, Any]] = []
        for rc in ranked_cands:
            base = dict(by_id.get(rc.candidate_id, {"id": rc.candidate_id}))
            base["final_rank"] = rc.final_rank
            if rc.is_cfd_simulated and np.isfinite(rc.cl_final):
                base["cl_cfd"] = float(rc.cl_final)
            if rc.is_cfd_simulated and np.isfinite(rc.cd_final):
                base["cd_cfd"] = float(rc.cd_final)
            if rc.is_rejected:
                base["status"] = f"REJET ({rc.rejection_reason})"
            elif rc.is_cfd_simulated or base.get("cl_cfd") is not None:
                base["status"] = "CONVERGÉ"
            reordered.append(base)
        self.populate_pareto_results(reordered)
        self.sig_reranked.emit(reordered)
        return reordered

    def set_job_config(self, job: JobConfig, metrics: Mapping[str, Any] | None = None) -> None:
        """Synchronize active CFD selection guardrails from JobConfig."""
        del metrics
        self._job = job
        crit = job.cfd_criteria
        self.lbl_cfd_summary.setText(
            f"Décrochage max : {crit.max_cl_drop_pct:.1f}% | "
            f"Plage SM CFD : [{crit.sm_min * 100:.1f}%, {crit.sm_max * 100:.1f}%]"
        )

    def set_dark_mode(self, dark_mode: bool) -> None:
        """Update PyQtGraph plot backgrounds cleanly on dark/light switch."""
        palette = get_palette(dark_mode)
        for plot in (self.pareto_plot, self.silhouette_plot):
            plot.setBackground(palette.bg_surface)
            for axis_name in ("left", "bottom"):
                axis = plot.getPlotItem().getAxis(axis_name)
                axis.setPen(palette.border)
                axis.setTextPen(palette.text_secondary)
