"""Tests unitaires Qt6 (pytest-qt) du thème Blender 4.x et des widgets atomiques (Sous-Étape 1)."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtCore import QEvent, QPoint, QPointF, Qt
from PySide6.QtGui import QFocusEvent, QMouseEvent
from PySide6.QtWidgets import QApplication, QLabel

from droneopt.desktop.theme_blender import (
    BLENDER_DARK_TOKENS,
    apply_blender_theme,
    build_blender_stylesheet,
)
from droneopt.desktop.widgets import BlenderDragSlider, CollapsibleSection


def _send_mouse(
    widget,
    event_type: QEvent.Type,
    pos: QPoint,
    *,
    button: Qt.MouseButton = Qt.MouseButton.LeftButton,
    buttons: Qt.MouseButton = Qt.MouseButton.LeftButton,
    modifiers: Qt.KeyboardModifier = Qt.KeyboardModifier.NoModifier,
) -> None:
    """Dispatch a Qt6 QMouseEvent cleanly to a target widget."""
    ev = QMouseEvent(
        event_type,
        QPointF(pos),
        QPointF(widget.mapToGlobal(pos)),
        button,
        buttons,
        modifiers,
    )
    QApplication.sendEvent(widget, ev)


def test_blender_theme_tokens_and_stylesheet(qtbot) -> None:
    """Valide les jetons chromatiques Blender 4.x et l'application QSS."""
    assert BLENDER_DARK_TOKENS.viewport_bg_bottom == "#1D1D1D"
    assert BLENDER_DARK_TOKENS.viewport_bg_top == "#2B2B2B"
    assert BLENDER_DARK_TOKENS.bg_editor == "#303030"
    assert BLENDER_DARK_TOKENS.bg_header == "#242424"
    assert BLENDER_DARK_TOKENS.splitter_bg == "#181818"
    assert BLENDER_DARK_TOKENS.accent_focus == "#4772B3"
    assert BLENDER_DARK_TOKENS.accent_active == "#E87D0D"

    qss = build_blender_stylesheet(dark_mode=True)
    assert "/* droneopt-blender-theme: dark */" in qss
    assert "#303030" in qss
    assert "#242424" in qss
    assert "#181818" in qss
    assert "width: 2px;" in qss
    assert "border-radius: 4px;" in qss

    probe_widget = QLabel("Blender Studio")
    qtbot.addWidget(probe_widget)
    applied = apply_blender_theme(probe_widget, dark_mode=True)
    assert applied == qss
    assert probe_widget.property("theme_name") == "blender_dark"


def test_drag_slider_mouse_drag_nominal(qtbot) -> None:
    """Simule un clic gauche glissé horizontal et vérifie le recalcul linéaire et valueChanged."""
    slider = BlenderDragSlider("Envergure", 1.50, 0.0, 4.0, step=0.05, unit="m")
    qtbot.addWidget(slider)
    slider.resize(200, 22)
    slider.show()
    qtbot.waitExposed(slider)

    assert slider.height() == 22

    emitted: list[float] = []
    slider.valueChanged.connect(emitted.append)

    _send_mouse(slider, QEvent.Type.MouseButtonPress, QPoint(40, 11))
    _send_mouse(slider, QEvent.Type.MouseMove, QPoint(90, 11))
    _send_mouse(
        slider,
        QEvent.Type.MouseButtonRelease,
        QPoint(90, 11),
        buttons=Qt.MouseButton.NoButton,
    )
    QApplication.processEvents()

    # delta_x = +50 px sur 200 px => + (50/200) * 4.0 = +1.00 => 2.50
    assert slider.value == pytest.approx(2.50, abs=1e-6)
    assert emitted and emitted[-1] == pytest.approx(2.50, abs=1e-6)
    assert not slider.line_edit.isVisible()


def test_drag_slider_shift_modifier_precision(qtbot) -> None:
    """Confirme mathématiquement le ratio de sensibilité réduit à 1:10 avec Shift."""
    s_normal = BlenderDragSlider("Flèche", 10.0, 0.0, 50.0, step=0.5, unit="°")
    s_shift = BlenderDragSlider("Flèche", 10.0, 0.0, 50.0, step=0.5, unit="°")
    qtbot.addWidget(s_normal)
    qtbot.addWidget(s_shift)
    s_normal.resize(250, 22)
    s_shift.resize(250, 22)
    s_normal.show()
    s_shift.show()

    # Déplacement de +50 px sans Shift
    _send_mouse(s_normal, QEvent.Type.MouseButtonPress, QPoint(50, 11))
    _send_mouse(s_normal, QEvent.Type.MouseMove, QPoint(100, 11))
    _send_mouse(
        s_normal,
        QEvent.Type.MouseButtonRelease,
        QPoint(100, 11),
        buttons=Qt.MouseButton.NoButton,
    )

    # Déplacement identique de +50 px avec ShiftModifier
    _send_mouse(
        s_shift,
        QEvent.Type.MouseButtonPress,
        QPoint(50, 11),
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    _send_mouse(
        s_shift,
        QEvent.Type.MouseMove,
        QPoint(100, 11),
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )
    _send_mouse(
        s_shift,
        QEvent.Type.MouseButtonRelease,
        QPoint(100, 11),
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.ShiftModifier,
    )

    delta_normal = s_normal.value - 10.0
    delta_shift = s_shift.value - 10.0
    assert delta_normal == pytest.approx(10.0, abs=1e-6)
    assert delta_shift == pytest.approx(1.0, abs=1e-6)
    assert delta_shift / delta_normal == pytest.approx(0.10, rel=1e-6)


def test_drag_slider_ctrl_snap(qtbot) -> None:
    """Vérifie l'arrondi discret au pas unitaire (step) avec ControlModifier."""
    slider = BlenderDragSlider("Pas", 0.20, 0.0, 1.0, step=0.05, unit="m")
    qtbot.addWidget(slider)
    slider.resize(200, 22)
    slider.show()

    # delta_x = +27 px sur 200 px => +0.135 => brut 0.335 -> snappé à 0.35 (step=0.05)
    _send_mouse(
        slider,
        QEvent.Type.MouseButtonPress,
        QPoint(50, 11),
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    _send_mouse(
        slider,
        QEvent.Type.MouseMove,
        QPoint(77, 11),
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )
    _send_mouse(
        slider,
        QEvent.Type.MouseButtonRelease,
        QPoint(77, 11),
        buttons=Qt.MouseButton.NoButton,
        modifiers=Qt.KeyboardModifier.ControlModifier,
    )

    assert slider.value == pytest.approx(0.35, abs=1e-6)
    ratio = slider.value / slider.step
    assert ratio == pytest.approx(round(ratio), abs=1e-6)


def test_drag_slider_click_to_line_edit(qtbot) -> None:
    """Vérifie le basculement sur QLineEdit, la validation Entrée/FocusOut et l'annulation Échap."""
    slider = BlenderDragSlider("Span", 1.60, 0.5, 3.5, step=0.01, unit="m")
    qtbot.addWidget(slider)
    slider.resize(200, 22)
    slider.show()
    qtbot.waitExposed(slider)

    # Clic statique au centre => affichage du QLineEdit centré et sélectionné
    qtbot.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(100, 11))
    QApplication.processEvents()
    assert slider.line_edit.isVisible() is True
    assert slider.line_edit.selectedText() != ""

    # Saisie valide + validation par Entrée
    qtbot.keyClicks(slider.line_edit, "2.40")
    qtbot.keyClick(slider.line_edit, Qt.Key.Key_Return)
    QApplication.processEvents()
    assert slider.line_edit.isVisible() is False
    assert slider.value == pytest.approx(2.40, abs=1e-6)
    assert slider.formatted_text() == "Span: 2.40 m"

    # Deuxième édition annulée par Échap => restauration valeur 2.40
    qtbot.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(100, 11))
    QApplication.processEvents()
    assert slider.line_edit.isVisible() is True
    qtbot.keyClicks(slider.line_edit, "3.10")
    qtbot.keyClick(slider.line_edit, Qt.Key.Key_Escape)
    QApplication.processEvents()
    assert slider.line_edit.isVisible() is False
    assert slider.value == pytest.approx(2.40, abs=1e-6)

    # Troisième édition validée par perte de focus
    qtbot.mouseClick(slider, Qt.MouseButton.LeftButton, pos=QPoint(100, 11))
    QApplication.processEvents()
    qtbot.keyClicks(slider.line_edit, "1.85")
    QApplication.sendEvent(slider.line_edit, QFocusEvent(QEvent.Type.FocusOut))
    QApplication.processEvents()
    assert slider.line_edit.isVisible() is False
    assert slider.value == pytest.approx(1.85, abs=1e-6)


def test_drag_slider_bounds_clamping(qtbot) -> None:
    """Injecte des déplacements extrêmes et garantit le bornage strict [min_val, max_val]."""
    slider = BlenderDragSlider("Camber", 2.0, 0.0, 6.0, step=0.1, unit="%")
    qtbot.addWidget(slider)
    slider.resize(150, 22)
    slider.show()

    # Glissement extrême vers la droite (+2000 px)
    _send_mouse(slider, QEvent.Type.MouseButtonPress, QPoint(75, 11))
    _send_mouse(slider, QEvent.Type.MouseMove, QPoint(2075, 11))
    _send_mouse(
        slider,
        QEvent.Type.MouseButtonRelease,
        QPoint(2075, 11),
        buttons=Qt.MouseButton.NoButton,
    )
    assert slider.value == pytest.approx(6.0, abs=1e-9)

    # Glissement extrême vers la gauche (-2000 px)
    _send_mouse(slider, QEvent.Type.MouseButtonPress, QPoint(75, 11))
    _send_mouse(slider, QEvent.Type.MouseMove, QPoint(-1925, 11))
    _send_mouse(
        slider,
        QEvent.Type.MouseButtonRelease,
        QPoint(-1925, 11),
        buttons=Qt.MouseButton.NoButton,
    )
    assert slider.value == pytest.approx(0.0, abs=1e-9)

    # Saisie manuelle hors bornes
    slider.value = 99.0
    assert slider.value == pytest.approx(6.0, abs=1e-9)
    slider.value = -42.0
    assert slider.value == pytest.approx(0.0, abs=1e-9)


def test_collapsible_section_toggle(qtbot) -> None:
    """Vérifie le repliement/déploiement de CollapsibleSection et sa case d'activation."""
    sec = CollapsibleSection(
        "Propulsion Pusher",
        expanded=True,
        checkable_enable=True,
        enabled_checked=True,
    )
    child = QLabel("Diamètre hélice", sec.content_widget)
    sec.add_widget(child)
    qtbot.addWidget(sec)
    sec.show()
    qtbot.waitExposed(sec)

    assert sec.header_frame.height() == 24
    assert sec.is_expanded is True
    assert sec.content_widget.isVisible() is True
    assert sec.toggle_btn.text().startswith("▾")

    # Clic sur le bandeau de titre => repli immédiat
    qtbot.mouseClick(sec.toggle_btn, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert sec.is_expanded is False
    assert sec.content_widget.isVisible() is False
    assert sec.toggle_btn.text().startswith("▸")

    # Second clic => déploiement immédiat
    qtbot.mouseClick(sec.toggle_btn, Qt.MouseButton.LeftButton)
    QApplication.processEvents()
    assert sec.is_expanded is True
    assert sec.content_widget.isVisible() is True
    assert sec.toggle_btn.text().startswith("▾")

    # Désactivation via case à cocher intégrée dans le bandeau
    assert sec.enable_checkbox is not None
    enable_events: list[bool] = []
    sec.enableToggled.connect(enable_events.append)
    sec.enable_checkbox.setChecked(False)
    QApplication.processEvents()
    assert sec.is_section_enabled is False
    assert sec.content_widget.isEnabled() is False
    assert enable_events == [False]
