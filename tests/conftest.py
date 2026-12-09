"""Pytest session/test teardown helpers keeping Qt/VTK cyclic GC on MainThread."""
from __future__ import annotations

import gc
import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pytest


@pytest.fixture(autouse=True)
def _flush_qt_and_gc_on_main_thread():
    """Flush Qt events and run cyclic GC on MainThread after every test.

    Prevents Shiboken/QWidget reference cycles left over from Qt tests from being
    collected later on secondary worker threads (e.g., Streamlit's ScriptRunner).
    """
    yield
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents()
    except Exception:  # noqa: BLE001
        pass
    gc.collect()
