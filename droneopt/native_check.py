"""Parallel macOS loader checks for freshly extracted one-file extensions."""

import ctypes
import os
import subprocess
import sys
import time
from collections.abc import Iterator
from contextlib import contextmanager
from importlib import import_module

from .resources import runtime_root


class NativeCheckError(RuntimeError):
    """A macOS preloading worker failed or exceeded its time budget."""


def _workers() -> int:
    """Bound simultaneous loader processes on smaller Macs."""
    return min(12, os.cpu_count() or 1)


def check_group(index: int) -> None:
    """Resolve one group of native dependencies from the signed bundle."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False) or not 0 <= index < _workers():
        raise ValueError("Invalid native check")
    root = runtime_root().resolve()
    entries = (root / "native-check.txt").read_text(encoding="utf-8").splitlines()
    paths = []
    for name in entries[index :: _workers()]:
        path = (root / name).resolve()
        if not path.is_relative_to(root) or path.suffix not in {".so", ".dylib"}:
            raise ValueError(f"Invalid extension {name}")
        paths.append(path)
    # These plugins require their Python initialization sequence. Resolve them
    # normally in separate processes while the array libraries are checked.
    imports = (
        "AppKit",
        "casadi",
        "PySide6.QtSvg",
        "PySide6.QtOpenGLWidgets",
        "PySide6.QtTest",
        "PySide6.QtDataVisualization",
        "matplotlib.ft2font",
    )
    # The main process needs VTK first, then the numerical stack and Studio.
    for path in paths:
        ctypes.CDLL(str(path), mode=os.RTLD_LAZY)
    if index < len(imports):
        import_module(imports[index])


@contextmanager
def check_macos_libraries() -> Iterator[None]:
    """Check independent extension groups using the bootloader's shared extraction."""
    if sys.platform != "darwin" or not getattr(sys, "frozen", False):
        yield
        return
    processes: list[subprocess.Popen[bytes]] = []
    deadline = time.monotonic() + 10
    try:
        for index in range(_workers()):
            try:
                processes.append(subprocess.Popen([sys.executable, "--native-check", str(index)]))
            except OSError as exc:
                raise NativeCheckError(f"Chargement natif impossible dans le groupe {index}") from exc
        yield
        for index, child in enumerate(processes):
            code = child.wait(timeout=max(0, deadline - time.monotonic()))
            if code:
                raise NativeCheckError(f"Échec du chargement natif du groupe {index} (code {code})")
    except subprocess.TimeoutExpired as exc:
        raise NativeCheckError("Chargement parallèle supérieur à 10 s") from exc
    finally:
        for child in processes:
            if child.poll() is None:
                child.kill()
            child.wait()
