"""Bundle the native library installed outside site-packages by gmsh wheels."""

from pathlib import Path

import gmsh

library = Path(gmsh.libpath)
if not library.is_file():
    raise FileNotFoundError(library)
binaries = [(str(library), ".")]
