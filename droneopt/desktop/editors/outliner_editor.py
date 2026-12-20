"""Éditeur Outliner hiérarchique pour DroneOpt Studio."""

from __future__ import annotations

from typing import Any

from PySide6.QtCore import Qt, Signal
from PySide6.QtWidgets import (
    QFrame,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QTreeWidget,
    QTreeWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.config import JobConfig
from droneopt.desktop.i18n import tr, translate_widget_tree
from droneopt.desktop.theme_studio import studio_icon

ROLE_KEY = int(Qt.ItemDataRole.UserRole)
ROLE_CONTEXT = int(Qt.ItemDataRole.UserRole) + 1
ROLE_VISIBLE = int(Qt.ItemDataRole.UserRole) + 2
ROLE_WIREFRAME = int(Qt.ItemDataRole.UserRole) + 3

OUTLINER_COLLECTIONS_SPEC: tuple[tuple[str, str, str, str, tuple[tuple[str, str, str, str], ...]], ...] = (
    (
        "collection_wing",
        "Collection Aile Principale",
        "wing",
        "fa5s.folder",
        (
            ("wing_surfaces", "Surfaces Aérodynamiques", "wing", "fa5s.fighter-jet"),
            ("internal_structure", "Ossature Interne", "structure", "fa5s.layer-group"),
            ("cg_markers", "Repère Centrage", "structure", "fa5s.crosshairs"),
        ),
    ),
    (
        "collection_appendages",
        "Collection Appendages",
        "appendages",
        "fa5s.folder",
        (
            ("winglets", "Winglets", "appendages", "fa5s.shapes"),
            ("fins", "Dérives & Empennages", "appendages", "fa5s.shapes"),
        ),
    ),
    (
        "collection_afterbody",
        "Arrière-corps & Queue C2",
        "propulsion",
        "fa5s.folder",
        (
            ("tail_cone", "Carénage arrière", "propulsion", "fa5s.cube"),
            ("tail_booms", "Poutres", "propulsion", "fa5s.grip-lines"),
            ("tail_empennage", "Empennage", "propulsion", "fa5s.shapes"),
        ),
    ),
    (
        "collection_propulsion",
        "Propulsion intégrée",
        "propulsion",
        "fa5s.folder",
        (
            ("prop_hub", "Cône de queue & Moyeu", "propulsion", "fa5s.cube"),
            ("prop_blades", "Pales d'Hélice", "propulsion", "fa5s.fan"),
            ("jet_nacelle", "Nacelle & Tuyère Réacteur", "propulsion", "fa5s.fire"),
            ("engine_envelope", "Enveloppe moteur", "propulsion", "fa5s.cube"),
            ("actuator_disk", "Disque Actuateur CFD", "propulsion", "fa5s.wind"),
        ),
    ),
    (
        "collection_import",
        "Prévisualisation import",
        "import_advanced",
        "fa5s.folder",
        (("import_ghost", "Surimpression 3D", "import_advanced", "fa5s.cube"),),
    ),
    (
        "collection_cfd",
        "Collection Soufflerie CFD",
        "solvers",
        "fa5s.folder",
        (
            ("cfd_volume_mesh", "Maillage Volumique Gmsh", "solvers", "fa5s.border-all"),
            ("cfd_slices", "Plans de Coupe Scalaires", "solvers", "fa5s.cut"),
            ("cfd_streamlines", "Lignes de Courant (Streamlines)", "solvers", "fa5s.wind"),
        ),
    ),
)


class OutlinerEditor(QFrame):
    """Hierarchical scene collection tree with per-item eye visibility and wireframe toggles."""

    visibilityChanged = Signal(str, bool)
    wireframeToggled = Signal(str, bool)
    itemSelected = Signal(str, str)
    contextRequested = Signal(str)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the Outliner header and 3-column QTreeWidget."""
        super().__init__(parent)
        self.setObjectName("OutlinerEditor")
        self.setProperty("studioEditor", True)

        self._items_by_key: dict[str, QTreeWidgetItem] = {}
        self._bound_actors: dict[str, Any] = {}
        self._job: JobConfig = job if job is not None else JobConfig()

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_frame = QFrame(self)
        self.header_frame.setObjectName("OutlinerHeader")
        self.header_frame.setFixedHeight(24)
        self.header_frame.setProperty("studioHeader", True)
        self.header_frame.setStyleSheet(
            "QFrame#OutlinerHeader { background-color: #242424; border-bottom: 1px solid #222222; }"
        )
        hdr_layout = QHBoxLayout(self.header_frame)
        hdr_layout.setContentsMargins(8, 0, 8, 0)
        hdr_layout.setSpacing(6)

        hdr_lbl = QLabel("Outliner — Collections Scène", self.header_frame)
        hdr_lbl.setStyleSheet("color: #E6E6E6; font-size: 11px; font-weight: 700;")
        hdr_layout.addWidget(hdr_lbl)
        hdr_layout.addStretch(1)
        root.addWidget(self.header_frame)

        self.tree = QTreeWidget(self)
        self.tree.setObjectName("OutlinerTree")
        self.tree.setColumnCount(3)
        self.tree.setHeaderHidden(True)
        self.tree.setIndentation(14)
        self.tree.setAnimated(False)
        self.tree.setStyleSheet(
            "QTreeWidget#OutlinerTree {"
            " background-color: #303030;"
            " color: #E6E6E6;"
            " border: none;"
            " outline: 0;"
            " font-size: 12px;"
            "}"
            "QTreeWidget#OutlinerTree::item {"
            " height: 22px;"
            " padding: 1px 4px;"
            " border: 1px solid transparent;"
            " border-radius: 3px;"
            "}"
            "QTreeWidget#OutlinerTree::item:hover {"
            " background-color: #3D3D3D;"
            "}"
            "QTreeWidget#OutlinerTree::item:selected {"
            " background-color: rgba(232, 125, 13, 48);"
            " border: 1px solid #E87D0D;"
            " color: #FFFFFF;"
            "}"
        )

        header = self.tree.header()
        header.setStretchLastSection(False)
        header.setSectionResizeMode(0, QHeaderView.ResizeMode.Stretch)
        header.setSectionResizeMode(1, QHeaderView.ResizeMode.Fixed)
        header.setSectionResizeMode(2, QHeaderView.ResizeMode.Fixed)
        self.tree.setColumnWidth(1, 28)
        self.tree.setColumnWidth(2, 28)

        self.tree.itemClicked.connect(self._on_item_clicked)
        self.tree.currentItemChanged.connect(self._on_current_item_changed)
        root.addWidget(self.tree, stretch=1)

        self.populate_from_job(self._job)
        translate_widget_tree(self)

    @property
    def collection_count(self) -> int:
        """Return number of top-level collections in the Outliner."""
        return self.tree.topLevelItemCount()

    def populate_from_job(self, job: JobConfig | None = None) -> None:
        """Populate or refresh the scene collections from JobConfig."""
        if job is not None:
            self._job = job

        prev_vis = {k: bool(item.data(0, ROLE_VISIBLE)) for k, item in self._items_by_key.items()}
        prev_wire = {k: bool(item.data(0, ROLE_WIREFRAME)) for k, item in self._items_by_key.items()}

        self.tree.blockSignals(True)
        try:
            self.tree.clear()
            self._items_by_key.clear()

            for col_key, col_label, col_ctx, col_icon, children in OUTLINER_COLLECTIONS_SPEC:
                vis_col = prev_vis.get(col_key, True)
                wire_col = prev_wire.get(col_key, False)
                col_item = self._make_tree_item(
                    key=col_key,
                    label=tr(col_label),
                    context=col_ctx,
                    icon_name=col_icon,
                    visible=vis_col,
                    wireframe=wire_col,
                )
                self.tree.addTopLevelItem(col_item)
                self._items_by_key[col_key] = col_item

                for ch_key, ch_label, ch_ctx, ch_icon in children:
                    dyn_label = tr(self._resolve_item_label(ch_key, ch_label, self._job))
                    vis_ch = prev_vis.get(ch_key, True)
                    wire_ch = prev_wire.get(ch_key, False)
                    ch_item = self._make_tree_item(
                        key=ch_key,
                        label=dyn_label,
                        context=ch_ctx,
                        icon_name=ch_icon,
                        visible=vis_ch,
                        wireframe=wire_ch,
                    )
                    col_item.addChild(ch_item)
                    self._items_by_key[ch_key] = ch_item

                col_item.setExpanded(True)
        finally:
            self.tree.blockSignals(False)

    @staticmethod
    def _resolve_item_label(item_key: str, base_label: str, job: JobConfig) -> str:
        """Compute dynamic Outliner item label reflecting fin, tail, and propulsion states."""
        if item_key == "fins":
            if not job.fins.enabled:
                return "Dérives & Empennages (Aucune)"
            if job.fins.is_twin:
                return "Dérives & Empennages (Double)"
            return "Dérives & Empennages (Simple)"
        advanced = job.tail.afterbody
        if job.tail.enabled and advanced is not None:
            if item_key == "tail_booms" and advanced.architecture in {"single_boom", "twin_boom"}:
                return "Poutres jumelles" if advanced.architecture == "twin_boom" else "Poutre centrale"
            if item_key == "tail_empennage" and advanced.empennage_type != "none":
                return f"Empennage · {advanced.empennage_type}"
            if item_key == "tail_cone":
                if advanced.architecture == "twin_boom":
                    return "Fuselage central"
                return f"Carénage · {advanced.profile_law}"
        if item_key == "tail_cone":
            if not job.tail.enabled:
                return "Cône / Poutre de Queue"
            style_tag = "Poutre" if job.tail.style == "boom_pod" else "Cône"
            return f"Cône / Poutre de Queue ({style_tag})"
        if item_key == "jet_nacelle":
            if job.active_propulsion_mode != "jet":
                return "Nacelle & Tuyère Réacteur"
            sub_tag = "EDF" if job.jet.subtype == "edf" else "Turbine"
            return f"Nacelle & Tuyère Réacteur ({sub_tag})"
        return base_label

    def _make_tree_item(
        self,
        *,
        key: str,
        label: str,
        context: str,
        icon_name: str,
        visible: bool,
        wireframe: bool,
    ) -> QTreeWidgetItem:
        item = QTreeWidgetItem([label, "", ""])
        item.setData(0, ROLE_KEY, key)
        item.setData(0, ROLE_CONTEXT, context)
        item.setIcon(0, studio_icon(icon_name, "#CCCCCC"))
        item.setTextAlignment(1, Qt.AlignmentFlag.AlignCenter)
        item.setTextAlignment(2, Qt.AlignmentFlag.AlignCenter)
        self._refresh_item_action_columns(item, visible=visible, wireframe=wireframe)
        return item

    def _refresh_item_action_columns(
        self,
        item: QTreeWidgetItem,
        *,
        visible: bool,
        wireframe: bool,
    ) -> None:
        item.setData(0, ROLE_VISIBLE, bool(visible))
        item.setData(0, ROLE_WIREFRAME, bool(wireframe))

        eye_icon = studio_icon(
            "fa5s.eye" if visible else "fa5s.eye-slash",
            "#E6E6E6" if visible else "#6E6E6E",
        )
        if not eye_icon.isNull():
            item.setIcon(1, eye_icon)
            item.setText(1, "")
        else:
            item.setText(1, "👁" if visible else "—")
        item.setToolTip(1, tr("Afficher / masquer dans le Viewport 3D"))

        wire_icon = studio_icon(
            "fa5s.border-all",
            "#E87D0D" if wireframe else "#7A7A7A",
        )
        if not wire_icon.isNull():
            item.setIcon(2, wire_icon)
            item.setText(2, "")
        else:
            item.setText(2, "W" if wireframe else "·")
        item.setToolTip(2, tr("Forcer le rendu filaire / rayon-X local"))

    def find_item(self, key_or_label: str) -> QTreeWidgetItem | None:
        """Resolve an Outliner item by exact key, canonical label, or translated label substring."""
        needle = str(key_or_label).strip()
        if not needle:
            return None
        if needle in self._items_by_key:
            return self._items_by_key[needle]
        lowered = needle.lower()
        for item in self._items_by_key.values():
            if lowered in item.text(0).lower():
                return item
        for col_key, col_label, _ctx, _icon, children in OUTLINER_COLLECTIONS_SPEC:
            if lowered in col_label.lower() and col_key in self._items_by_key:
                return self._items_by_key[col_key]
            for ch_key, ch_label, _c_ctx, _c_icon in children:
                if lowered in ch_label.lower() and ch_key in self._items_by_key:
                    return self._items_by_key[ch_key]
        return None

    def bind_actor(self, key_or_label: str, actor: Any) -> None:
        """Bind a VTK 3D actor (supporting SetVisibility) to an Outliner item."""
        item = self.find_item(key_or_label)
        key = str(item.data(0, ROLE_KEY)) if item is not None else str(key_or_label)
        self._bound_actors[key] = actor
        if item is not None and actor is not None and hasattr(actor, "SetVisibility"):
            actor.SetVisibility(bool(item.data(0, ROLE_VISIBLE)))

    def is_item_visible(self, key_or_label: str) -> bool:
        """Return True if the specified Outliner item is marked visible."""
        item = self.find_item(key_or_label)
        if item is None:
            raise KeyError(f"Élément Outliner introuvable : {key_or_label!r}")
        return bool(item.data(0, ROLE_VISIBLE))

    def is_item_wireframe(self, key_or_label: str) -> bool:
        """Return True if local wireframe/X-Ray override is active on the item."""
        item = self.find_item(key_or_label)
        if item is None:
            raise KeyError(f"Élément Outliner introuvable : {key_or_label!r}")
        return bool(item.data(0, ROLE_WIREFRAME))

    def set_item_visibility(self, key_or_label: str, visible: bool) -> bool:
        """Set item visibility, update bound 3D actors, and emit visibilityChanged."""
        item = self.find_item(key_or_label)
        if item is None:
            raise KeyError(f"Élément Outliner introuvable : {key_or_label!r}")
        self._apply_visibility_to_item(item, bool(visible))
        return bool(visible)

    def toggle_item_visibility(self, key_or_label: str) -> bool:
        """Toggle the eye column state on an item and return its new visibility."""
        item = self.find_item(key_or_label)
        if item is None:
            raise KeyError(f"Élément Outliner introuvable : {key_or_label!r}")
        new_vis = not bool(item.data(0, ROLE_VISIBLE))
        self._apply_visibility_to_item(item, new_vis)
        return new_vis

    def _apply_wireframe_to_item(self, item: QTreeWidgetItem, wireframe: bool) -> None:
        """Apply wireframe state to item, bound actor, and child items recursively."""
        vis = bool(item.data(0, ROLE_VISIBLE))
        self._refresh_item_action_columns(item, visible=vis, wireframe=bool(wireframe))
        key = str(item.data(0, ROLE_KEY))
        actor = self._bound_actors.get(key)
        if actor is not None and hasattr(actor, "GetProperty"):
            prop = actor.GetProperty()
            if wireframe and hasattr(prop, "SetRepresentationToWireframe"):
                prop.SetRepresentationToWireframe()
            elif not wireframe and hasattr(prop, "SetRepresentationToSurface"):
                prop.SetRepresentationToSurface()
        self.wireframeToggled.emit(key, bool(wireframe))

        for idx in range(item.childCount()):
            child = item.child(idx)
            if child is not None:
                self._apply_wireframe_to_item(child, wireframe)

    def toggle_item_wireframe(self, key_or_label: str) -> bool:
        """Toggle the local wireframe/X-Ray column state on an item."""
        item = self.find_item(key_or_label)
        if item is None:
            raise KeyError(f"Élément Outliner introuvable : {key_or_label!r}")
        new_wire = not bool(item.data(0, ROLE_WIREFRAME))
        self._apply_wireframe_to_item(item, new_wire)
        return new_wire

    def select_item(self, key_or_label: str) -> QTreeWidgetItem | None:
        """Programmatically select an item in the tree and emit context signals."""
        item = self.find_item(key_or_label)
        if item is None:
            return None
        self.tree.setCurrentItem(item)
        return item

    def _apply_visibility_to_item(self, item: QTreeWidgetItem, visible: bool) -> None:
        wire = bool(item.data(0, ROLE_WIREFRAME))
        self._refresh_item_action_columns(item, visible=visible, wireframe=wire)
        key = str(item.data(0, ROLE_KEY))
        actor = self._bound_actors.get(key)
        if actor is not None and hasattr(actor, "SetVisibility"):
            actor.SetVisibility(bool(visible))
        self.visibilityChanged.emit(key, bool(visible))

        for idx in range(item.childCount()):
            child = item.child(idx)
            if child is not None:
                self._apply_visibility_to_item(child, visible)

    def _on_item_clicked(self, item: QTreeWidgetItem, column: int) -> None:
        if column == 1:
            new_vis = not bool(item.data(0, ROLE_VISIBLE))
            self._apply_visibility_to_item(item, new_vis)
        elif column == 2:
            key = str(item.data(0, ROLE_KEY))
            self.toggle_item_wireframe(key)
        else:
            self._emit_selection(item)

    def _on_current_item_changed(
        self,
        current: QTreeWidgetItem | None,
        _previous: QTreeWidgetItem | None,
    ) -> None:
        if current is not None:
            self._emit_selection(current)

    def _emit_selection(self, item: QTreeWidgetItem) -> None:
        key = str(item.data(0, ROLE_KEY) or "")
        ctx = str(item.data(0, ROLE_CONTEXT) or "")
        if key:
            self.itemSelected.emit(key, ctx)
        if ctx:
            self.contextRequested.emit(ctx)
