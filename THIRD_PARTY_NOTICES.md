# Composants redistribués avec DroneOPT

Le code original de DroneOPT est distribué sous AGPL-3.0-or-later. Les bibliothèques conservent leurs licences respectives. Les textes fournis dans les métadonnées des distributions sont embarqués dans le dossier `licenses` extrait pendant l’exécution. Les [textes GPL et LGPL](packaging/licenses) sont aussi fournis avec les notices de Gmsh et des composants de CasADi. Le fichier `uv.lock` du tag donne versions, provenances et empreintes des distributions. Les sources du Studio, les hooks et le script de reconstruction sont disponibles avec chaque tag sur [GitHub](https://github.com/thegrizzlyjs/OFPMOPS/releases).

| Composants | Licence ou régime de distribution | Sources et notices |
|---|---|---|
| Python | PSF | [CPython](https://github.com/python/cpython) |
| PyInstaller | GPL-2.0-or-later avec exception de distribution du chargeur | [PyInstaller](https://github.com/pyinstaller/pyinstaller) |
| Gmsh | GPL-2.0-or-later avec exception de liaison, distribution sous GPLv3 | [Gmsh](https://gmsh.info/) |
| Qt et PySide6, Shiboken | GPLv3 pour la distribution libre des composants disponibles sous cette licence | [Qt](https://download.qt.io/official_releases/Qt/), [Qt for Python](https://download.qt.io/official_releases/QtForPython/) |
| CasADi | LGPL-3.0-or-later | [CasADi](https://github.com/casadi/casadi) |
| moocore | LGPL-2.1-or-later | [moocore](https://github.com/multi-objective/moocore) |
| pymoo | Apache-2.0 | [pymoo](https://github.com/anyoptimization/pymoo) |
| AeroSandbox | MIT | [AeroSandbox](https://github.com/peterdsharpe/AeroSandbox) |
| NumPy, SciPy, pandas | BSD, avec notices complémentaires des roues natives | [NumPy](https://github.com/numpy/numpy), [SciPy](https://github.com/scipy/scipy), [pandas](https://github.com/pandas-dev/pandas) |
| VTK, PyVista, PyVistaQt | BSD ou MIT selon le composant | [VTK](https://gitlab.kitware.com/vtk/vtk), [PyVista](https://github.com/pyvista) |
| Matplotlib et polices | Licence Matplotlib et licences propres à chaque police | [Matplotlib](https://github.com/matplotlib/matplotlib) |
| PyQtGraph, QtAwesome | MIT, polices sous licences distinctes | [PyQtGraph](https://github.com/pyqtgraph/pyqtgraph), [QtAwesome](https://github.com/spyder-ide/qtawesome) |
| Pydantic, Pint, PyYAML | MIT, BSD, MIT | [Pydantic](https://github.com/pydantic/pydantic), [Pint](https://github.com/hgrecco/pint), [PyYAML](https://github.com/yaml/pyyaml) |

SU2 et OpenFOAM sont des applications externes facultatives, installées séparément. Pour reconstruire avec une bibliothèque modifiée, installer sa version compatible dans l’environnement uv puis exécuter `uv run --no-sync python packaging/build_onefile.py --verify`. Vérifier les licences des greffons natifs et la disponibilité des sources correspondantes de chaque plateforme avant diffusion.
