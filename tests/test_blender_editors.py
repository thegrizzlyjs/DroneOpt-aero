"""Tests unitaires Qt6 (pytest-qt) de l'Outliner et de l'Éditeur de Propriétés Blender 4.x."""
from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest
from PySide6.QtCore import Qt
from PySide6.QtWidgets import QApplication

from droneopt.config import FinConfig, JobConfig, PropellerConfig, WingletConfig
from droneopt.desktop.editors import OutlinerEditor, PropertiesEditor


class _MockVtkActor:
    """Lightweight mock VTK actor recording SetVisibility calls."""

    def __init__(self) -> None:
        self.visible: bool = True

    def SetVisibility(self, flag: bool) -> None:  # noqa: N802 - VTK C++ method naming
        self.visible = bool(flag)


def test_outliner_tree_population(qtbot) -> None:
    """Instancie OutlinerEditor avec un modèle complet et vérifie les 4 collections et sous-items."""
    job = JobConfig(
        name="drone_studio",
        winglets=WingletConfig(enabled=True),
        fins=FinConfig(enabled=True, layout="twin", span_fraction=0.7),
        propeller=PropellerConfig(enabled=True, num_blades=3),
    )
    outliner = OutlinerEditor(job)
    qtbot.addWidget(outliner)
    outliner.show()

    assert outliner.collection_count == 4
    collection_titles = [
        outliner.tree.topLevelItem(i).text(0) for i in range(outliner.collection_count)
    ]
    assert collection_titles == [
        "Collection Aile Principale",
        "Collection Appendages",
        "Collection Propulsion Pusher",
        "Collection Soufflerie CFD",
    ]

    expected_children = (
        "Surfaces Aérodynamiques",
        "Ossature Interne",
        "Repère Centrage",
        "Winglets",
        "Dérives & Empennages",
        "Cône de queue & Moyeu",
        "Pales d'Hélice",
        "Disque Actuateur CFD",
        "Maillage Volumique Gmsh",
        "Plans de Coupe Scalaires",
        "Lignes de Courant (Streamlines)",
    )
    for label in expected_children:
        item = outliner.find_item(label)
        assert item is not None, f"Sous-élément manquant dans l'Outliner : {label}"
        assert outliner.is_item_visible(label) is True


def test_outliner_visibility_toggle(qtbot) -> None:
    """Clique sur la colonne 'Œil' de 'Pales d'Hélice' et vérifie l'état, le signal et l'acteur 3D."""
    outliner = OutlinerEditor(JobConfig(propeller=PropellerConfig(enabled=True)))
    qtbot.addWidget(outliner)
    outliner.resize(320, 420)
    outliner.show()

    mock_prop_actor = _MockVtkActor()
    outliner.bind_actor("Pales d'Hélice", mock_prop_actor)
    assert mock_prop_actor.visible is True

    events: list[tuple[str, bool]] = []
    outliner.visibilityChanged.connect(lambda key, vis: events.append((key, vis)))

    blades_item = outliner.find_item("Pales d'Hélice")
    assert blades_item is not None

    # Déclenchement du clic sur la colonne 1 ("Œil")
    outliner.tree.itemClicked.emit(blades_item, 1)
    QApplication.processEvents()

    assert outliner.is_item_visible("Pales d'Hélice") is False
    assert mock_prop_actor.visible is False
    assert events[-1] == ("prop_blades", False)

    # Second clic => réactivation
    outliner.tree.itemClicked.emit(blades_item, 1)
    QApplication.processEvents()

    assert outliner.is_item_visible("Pales d'Hélice") is True
    assert mock_prop_actor.visible is True
    assert events[-1] == ("prop_blades", True)


def test_properties_tab_switching(qtbot) -> None:
    """Simule l'activation des 6 boutons de la barre verticale et vérifie QStackedLayout."""
    props = PropertiesEditor(JobConfig())
    qtbot.addWidget(props)
    props.show()
    qtbot.waitExposed(props)

    assert props.tab_rail.width() == 34
    assert len(props.tab_button_list) == 6
    expected_keys = ["mission", "wing", "appendages", "propulsion", "structure", "solvers"]

    for expected_idx, expected_key in enumerate(expected_keys):
        qtbot.mouseClick(props.tab_button_list[expected_idx], Qt.MouseButton.LeftButton)
        QApplication.processEvents()
        assert props.stacked_layout.currentIndex() == expected_idx
        assert props.active_tab_index == expected_idx
        assert props.active_tab_key == expected_key


def test_bidirectional_sync_outliner_properties(qtbot) -> None:
    """Sélectionne 'Dérives' dans l'Outliner et vérifie le basculement sur la page 'Appendages'."""
    outliner = OutlinerEditor(JobConfig())
    props = PropertiesEditor(JobConfig())
    props.bind_outliner(outliner)
    qtbot.addWidget(outliner)
    qtbot.addWidget(props)
    outliner.show()
    props.show()

    assert props.active_tab_key == "mission"

    fins_item = outliner.select_item("Dérives")
    QApplication.processEvents()
    assert fins_item is not None
    assert props.active_tab_key == "appendages"
    assert props.stacked_layout.currentIndex() == 2

    # Sélection de Pales d'Hélice -> bascule sur Propulsion Arrière (index 3)
    outliner.select_item("Pales d'Hélice")
    QApplication.processEvents()
    assert props.active_tab_key == "propulsion"
    assert props.stacked_layout.currentIndex() == 3


def test_properties_slider_mutation(qtbot) -> None:
    """Modifie un BlenderDragSlider dans PropertiesEditor et vérifie la propagation vers JobConfig."""
    props = PropertiesEditor(JobConfig())
    qtbot.addWidget(props)

    emitted_jobs: list[JobConfig] = []
    emitted_params: list[tuple[str, float]] = []
    props.jobChanged.connect(emitted_jobs.append)
    props.parameterChanged.connect(lambda k, v: emitted_params.append((k, v)))

    # Mutation de l'envergure via le BlenderDragSlider dédié
    props.sliders["span"].value = 2.40
    QApplication.processEvents()

    assert len(emitted_jobs) == 1
    _, _, new_span, _ = props.job_config.bounds_for("span")
    assert new_span == pytest.approx(2.40, abs=1e-6)
    assert emitted_params[-1] == ("span", pytest.approx(2.40, abs=1e-6))

    # Activation et mutation du diamètre d'hélice pusher
    props.sec_prop.set_section_enabled(True)
    props.sliders["prop_diameter"].value = 0.320
    QApplication.processEvents()

    assert props.job_config.propeller.enabled is True
    assert props.job_config.propeller.diameter_m == pytest.approx(0.320, abs=1e-6)
