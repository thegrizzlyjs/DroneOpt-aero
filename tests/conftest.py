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
    collected later on background threads.
    """
    yield
    try:
        from PySide6.QtWidgets import QApplication

        app = QApplication.instance()
        if app is not None:
            app.processEvents()
    except Exception:
        pass
    gc.collect()


@pytest.fixture(scope="session", autouse=True)
def _prevent_worker_cycle_collection():
    """Let the per-test main-thread fixture collect cycles, including stale Qt menus."""
    enabled = gc.isenabled()
    gc.disable()
    try:
        yield
    finally:
        if enabled:
            gc.enable()
