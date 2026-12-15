"""Read-only application assets and worker launch directory."""

import sys
import sysconfig
from pathlib import Path, PureWindowsPath


def runtime_root() -> Path:
    """Return the directory from which a packaged or source worker can start."""
    return Path(getattr(sys, "_MEIPASS", Path(__file__).resolve().parents[1]))


def get_resource_path(relative_path: str | Path) -> Path:
    """Locate a bundled regular file without escaping its resource directory.

    Raises:
        ValueError: The path is absolute or traverses outside the application.
        FileNotFoundError: The requested asset is missing.
    """
    rel = Path(relative_path)
    win = PureWindowsPath(relative_path)
    if rel.is_absolute() or win.anchor or ".." in win.parts:
        raise ValueError(f"Chemin de ressource interdit {rel}")
    root = runtime_root()
    if not hasattr(sys, "_MEIPASS") and not (root / "pyproject.toml").is_file():
        root = Path(sysconfig.get_path("data")) / "share" / "droneopt"
    root = root.resolve()
    target = (root / rel).resolve()
    if not target.is_relative_to(root):
        raise ValueError(f"Ressource hors répertoire {rel}")
    if not target.is_file():
        raise FileNotFoundError(f"Ressource DroneOPT introuvable {rel} dans {root}")
    return target
