"""Shared entry point for the desktop, diagnostics and frozen workers."""

import os
import shutil
import sys
import time
from pathlib import Path


def _streams() -> None:
    """Restore inherited pipes or attach to a parent Windows terminal for diagnostics."""
    if sys.platform != "win32" or not getattr(sys, "frozen", False):
        return
    import ctypes
    import msvcrt

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)
    kernel.GetStdHandle.restype = ctypes.c_void_p
    for name, number in (("stdout", -11), ("stderr", -12)):
        if getattr(sys, name) is not None:
            continue
        handle = kernel.GetStdHandle(number)
        if not handle or handle == ctypes.c_void_p(-1).value:
            kernel.AttachConsole(-1)
            handle = kernel.GetStdHandle(number)
        if handle and handle != ctypes.c_void_p(-1).value:
            fd = msvcrt.open_osfhandle(handle, os.O_WRONLY)
            setattr(sys, name, os.fdopen(fd, "w", encoding="utf-8", buffering=1))


def main(argv: list[str] | None = None, *, started: float | None = None) -> int:
    """Dispatch CLI arguments without importing Qt for version and worker commands."""
    start = started if started is not None else time.perf_counter()
    args = sys.argv[1:] if argv is None else argv
    if sys.platform == "darwin" and getattr(sys, "frozen", False) and args[:1] == ["--native-check"]:
        from .native_check import check_group

        if len(args) != 2 or not args[1].isdecimal():
            return 2
        check_group(int(args[1]))
        return 0
    if getattr(sys, "frozen", False) and os.environ.get("MPLCONFIGDIR"):
        # PyInstaller isolates the font cache in a fresh directory at every launch.
        for cache in Path(getattr(sys, "_MEIPASS", "")).glob("fontlist-v*.json"):
            target = Path(os.environ["MPLCONFIGDIR"]) / cache.name
            if not target.exists():
                shutil.copyfile(cache, target)
    if args:
        _streams()
    if args == ["--version"]:
        from . import __version__

        print(__version__, flush=True)
        return 0
    if args in (["--self-test"], ["--smoke-test"]):
        os.environ.update(QT_QPA_PLATFORM="offscreen", PYVISTA_OFF_SCREEN="true")
        if args == ["--smoke-test"]:
            from .desktop.smoke import check_runtime

            check_runtime()
            return 0
        from .selftest import run

        return run(start)
    if (
        args[:1] == ["-m"]
        and len(args) > 1
        and args[1] in {"droneopt.run", "droneopt.cfd_runner", "droneopt.geometry_3d"}
    ):
        import runpy

        sys.argv = args[1:]
        runpy.run_module(args[1], run_name="__main__")
        return 0
    from .native_check import NativeCheckError, check_macos_libraries

    try:
        with check_macos_libraries():
            from .desktop.launcher import main as launch
    except NativeCheckError as exc:
        # The GUI can still load libraries normally on constrained systems.
        if sys.stderr is not None:
            print(exc, file=sys.stderr)
        from .desktop.launcher import main as launch

    return launch([sys.argv[0], *args])
