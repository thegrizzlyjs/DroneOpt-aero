"""Keep cyclic destruction of PySide wrappers on the Qt event thread."""

import gc
from collections.abc import Iterator
from contextlib import contextmanager

from PySide6.QtCore import QTimer


@contextmanager
def main_thread_collection() -> Iterator[None]:
    """Collect young cycles every five seconds and all generations once a minute."""
    if not gc.isenabled():
        yield
        return
    timer = QTimer()
    ticks = 0

    def _collect() -> None:
        nonlocal ticks
        ticks += 1
        gc.collect(2 if ticks % 12 == 0 else 0)

    timer.timeout.connect(_collect)
    timer.start(5000)
    gc.disable()
    try:
        yield
    finally:
        timer.stop()
        gc.enable()
