"""Panneau accordéon compact Studio avec case d'activation optionnelle."""

from __future__ import annotations

from PySide6.QtCore import QEasingCurve, QPropertyAnimation, Signal
from PySide6.QtWidgets import (
    QCheckBox,
    QFrame,
    QHBoxLayout,
    QLayout,
    QPushButton,
    QVBoxLayout,
    QWidget,
)

from droneopt.desktop.i18n import tr


class CollapsibleSection(QFrame):
    """Compact 24 px collapsible section with optional header enable checkbox."""

    toggled = Signal(bool)
    enableToggled = Signal(bool)

    def __init__(
        self,
        title: str,
        *,
        expanded: bool = True,
        checkable_enable: bool = False,
        enabled_checked: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        """Build the compact collapsible section container and optional header checkbox."""
        super().__init__(parent)
        self.setObjectName("StudioCollapsibleSection")
        self.setProperty("studioEditor", True)
        self.setStyleSheet(
            "QFrame#StudioCollapsibleSection {"
            " background-color: #2B2B2B;"
            " border: 1px solid #222222;"
            " border-radius: 4px;"
            "}"
        )

        self._title = tr(str(title))
        self._expanded = bool(expanded)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # Bandeau d'en-tête compact 24 px
        self.header_frame = QFrame(self)
        self.header_frame.setObjectName("CollapsibleHeader")
        self.header_frame.setFixedHeight(24)
        self.header_frame.setStyleSheet(
            "QFrame#CollapsibleHeader {"
            " background-color: #242424;"
            " border-bottom: 1px solid #222222;"
            " border-top-left-radius: 4px;"
            " border-top-right-radius: 4px;"
            "}"
        )
        hdr_layout = QHBoxLayout(self.header_frame)
        hdr_layout.setContentsMargins(6, 0, 6, 0)
        hdr_layout.setSpacing(4)

        self.toggle_btn = QPushButton(self.header_frame)
        self.toggle_btn.setObjectName("CollapsibleToggleButton")
        self.toggle_btn.setCheckable(True)
        self.toggle_btn.setChecked(self._expanded)
        self.toggle_btn.setFlat(True)
        self.toggle_btn.setStyleSheet(
            "QPushButton#CollapsibleToggleButton {"
            " background: transparent;"
            " border: none;"
            " text-align: left;"
            " color: #E6E6E6;"
            " font-weight: 700;"
            " font-size: 11px;"
            " padding: 0px 2px;"
            "}"
            "QPushButton#CollapsibleToggleButton:hover {"
            " color: #FFFFFF;"
            "}"
        )
        self.toggle_btn.toggled.connect(self._on_toggle_btn)
        hdr_layout.addWidget(self.toggle_btn, stretch=1)

        self.enable_checkbox: QCheckBox | None = None
        if checkable_enable:
            self.enable_checkbox = QCheckBox(self.header_frame)
            self.enable_checkbox.setObjectName("CollapsibleEnableCheckbox")
            self.enable_checkbox.setChecked(bool(enabled_checked))
            self.enable_checkbox.setToolTip(tr(f"Activer / désactiver {self._title}"))
            self.enable_checkbox.toggled.connect(self._on_enable_toggled)
            hdr_layout.addWidget(self.enable_checkbox)

        root.addWidget(self.header_frame)

        # Contenu interne à marge réduite 4 px
        self.content_widget = QWidget(self)
        self.content_widget.setObjectName("CollapsibleContent")
        self.body = self.content_widget
        self.content_layout = QVBoxLayout(self.content_widget)
        self.content_layout.setContentsMargins(4, 4, 4, 4)
        self.content_layout.setSpacing(4)
        root.addWidget(self.content_widget)

        self._height_anim = QPropertyAnimation(self.content_widget, b"maximumHeight", self)
        self._height_anim.setDuration(110)
        self._height_anim.setEasingCurve(QEasingCurve.Type.OutCubic)
        self._height_anim.finished.connect(self._on_animation_finished)

        self._apply_expanded_state(self._expanded, animate=False)
        if self.enable_checkbox is not None:
            self.content_widget.setEnabled(bool(enabled_checked))

    @property
    def is_expanded(self) -> bool:
        """Return True when section contents are currently expanded."""
        return self._expanded

    @property
    def is_section_enabled(self) -> bool:
        """Return True when the optional header enable checkbox is checked (or absent)."""
        if self.enable_checkbox is None:
            return True
        return bool(self.enable_checkbox.isChecked())

    def set_section_enabled(self, enabled: bool) -> None:
        """Set optional header checkbox state programmatically."""
        if self.enable_checkbox is not None:
            self.enable_checkbox.setChecked(bool(enabled))
        self.content_widget.setEnabled(bool(enabled))

    def add_widget(self, widget: QWidget) -> None:
        """Append a child widget inside the 4 px padded content layout."""
        self.content_layout.addWidget(widget)

    def add_layout(self, layout: QLayout) -> None:
        """Append a child layout inside the 4 px padded content layout."""
        self.content_layout.addLayout(layout)

    def set_expanded(self, expanded: bool, *, animate: bool = False) -> None:
        """Expand or collapse the section contents cleanly."""
        target = bool(expanded)
        if self.toggle_btn.isChecked() != target:
            self.toggle_btn.setChecked(target)
        else:
            self._apply_expanded_state(target, animate=animate)

    def toggle(self) -> bool:
        """Toggle expanded state and return the new state."""
        self.set_expanded(not self._expanded)
        return self._expanded

    def _on_toggle_btn(self, checked: bool) -> None:
        self._apply_expanded_state(bool(checked), animate=self.isVisible())
        self.toggled.emit(bool(checked))

    def _on_enable_toggled(self, checked: bool) -> None:
        self.content_widget.setEnabled(bool(checked))
        self.enableToggled.emit(bool(checked))

    def _apply_expanded_state(self, expanded: bool, *, animate: bool) -> None:
        self._expanded = bool(expanded)
        arrow = "▾" if self._expanded else "▸"
        self.toggle_btn.setText(f"{arrow}  {self._title}")

        # Set visibility synchronously so headless & unit checks always see immediate state.
        self._height_anim.stop()
        if self._expanded:
            self.content_widget.setVisible(True)
            if animate and self.content_layout.count() > 0:
                target_h = max(24, self.content_widget.sizeHint().height())
                self._height_anim.setStartValue(0)
                self._height_anim.setEndValue(target_h)
                self._height_anim.start()
            else:
                self.content_widget.setMaximumHeight(16777215)
        else:
            self.content_widget.setVisible(False)
            self.content_widget.setMaximumHeight(16777215)

    def _on_animation_finished(self) -> None:
        if self._expanded:
            self.content_widget.setMaximumHeight(16777215)
