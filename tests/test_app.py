"""Streamlit UI integration tests for mass accounting and winglet controls."""
from pathlib import Path

from streamlit.testing.v1 import AppTest


def test_mass_and_winglet_controls_render_and_enable():
    """The project page exposes functional winglet and provisional-mass controls."""
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception

    app.checkbox(key="WingletConfig.enabled").set_value(True).run()
    assert not app.exception
    assert {widget.label for widget in app.slider} >= {
        "Hauteur du winglet (m)",
        "Cant depuis l'horizontale (°)",
        "Rapport de corde au sommet",
        "Toe-in (°)",
    }

    app.checkbox(key="MassBreakdown.enabled").set_value(True).run()
    assert not app.exception
    assert app.get_by_key("mass_breakdown_editor") is not None
    assert any("[HYPOTHÈSE PROVISOIRE]" in warning.value for warning in app.warning)
