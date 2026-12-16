"""Record native modules exercised by the complete offline check at build time."""

import sys
import sysconfig
import time
from pathlib import Path

from droneopt.selftest import run


def main() -> None:
    """List extension paths relative to the installed package root on macOS."""
    if run(time.perf_counter()):
        raise SystemExit("Native reference test failed")
    root = Path(sysconfig.get_path("platlib")).resolve()
    paths = []
    for module in list(sys.modules.values()):
        filename = getattr(module, "__file__", None)
        if not filename or not filename.endswith(".so"):
            continue
        path = Path(filename).resolve()
        if not path.is_relative_to(root):
            continue
        rel = path.relative_to(root)
        if rel.parts[0] in {
            "vtkmodules",
            "scipy",
            "pandas",
            "numpy",
            "PIL",
            "pydantic_core",
            "charset_normalizer",
            "yaml",
            "pyvista_validation",
            "kiwisolver",
        }:
            paths.append(rel.as_posix())
    ordered = sorted(set(paths), key=lambda name: (not name.startswith("vtkmodules/"), name))
    Path(sys.argv[1]).write_text("\n".join(ordered), encoding="utf-8")


if __name__ == "__main__":
    main()
