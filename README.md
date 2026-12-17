# DroneOpt — Flying Wing Optimizer

**DroneOpt** is a design, multi-objective aero-structural optimization, and CFD validation software tool for flying wings, featuring a native cross-platform desktop interface (macOS, Linux, Windows).

> <!-- PHOTO 1: Main application overview (Modeling workspace with the flying wing in 3D view, Outliner, and Properties Editor) -->
> ![DroneOpt Studio 3D overview](docs/images/overview_studio.png)

---

## Key Features

- **3D Parametric Design**: Modeling of flying wings (B-splines, camber, nonlinear twist, reflex airfoils), winglets, vertical fins (`FinConfig`: none, central, or twin fin), and rear propulsion unit (`PropellerConfig`: ogive spinner, hub, and twisted blades).
- **Mass Breakdown & Stability**: Automatic calculation of total mass, moments of inertia ($I_{xx}, I_{yy}, I_{zz}$), center of gravity ($X_{CG}, Z_{CG}$), static margin (target SM between 3% and 8%), and directional stability ($C_{n_\beta}$).
- **Multi-Objective Optimization (NSGA-II)**: Coupling between the AeroSandbox aerodynamic solver (VLM + 2D polars) and a parallelized genetic algorithm with live Pareto front tracking.
- **CFD Wind Tunnel (Gmsh + SU2)**: Automatic volumetric mesh generation (Gmsh OpenCASCADE API), RANS simulation via `SU2_CFD` (with `MARKER_ACTDISK` actuator disk for the propeller), and multi-candidate batch validation.
- **3D Studio Interface (Blender-style)**:
  - **4 Workspaces**: *Modeling*, *Optimization*, *CFD Tunnel*, *Export & Fab*.
  - **4 shading modes**: *Wireframe*, *Solid Clay*, *X-Ray* (internal view and CG / aerodynamic center markers), *CFD Physics* ($C_p$, Mach, and velocity fields).
  - **Timeline / Dope Sheet**: Navigation through the NSGA-II generation history with 3D morphing and CFD particle animation.
- **CAD & Manufacturing Export**: Watertight STL export for 3D printing, STEP B-Rep export, standalone CFD archive (`config.cfg`, `mesh.su2`), and summary report (PDF / Markdown).

---

## Prerequisites

### Python Dependencies
The core libraries (listed in `requirements.txt`) include:
- `PySide6 >= 6.6.0`
- `pyvistaqt >= 0.11.1`, `pyvista`
- `pyqtgraph >= 0.13.3`
- `qtawesome >= 1.3.0`
- `gmsh`
- `AeroSandbox`
- `pytest-qt >= 4.3.1` (for testing)

### External Tools (Optional — for RANS CFD)
- **Gmsh** (`gmsh` / `gmsh.exe`)
- **SU2** (`SU2_CFD`) and an MPI environment (`mpirun` or `mpiexec`) available in the system `PATH`.

> **Note:** If `SU2_CFD` is not installed locally, DroneOpt remains 100% functional for 3D modeling, the VLM solver, structural analysis, NSGA-II optimization, and CAD export.

---

## Installation

1. **Clone the repository**:
   ```bash
   git clone <REPO_URL>
   cd droneopt
   ```

2. **Create a virtual environment and install dependencies**:
   ```bash
   python -m venv .venv
   source .venv/bin/activate        # macOS / Linux
   # .venv\Scripts\activate         # Windows

   pip install -r requirements.txt
   ```

3. **Verify the installation (optional)**:
   ```bash
   pytest --tb=short -v tests/
   ```
   *(In a headless / CI environment: `QT_QPA_PLATFORM=offscreen pytest --tb=short -v tests/`)*

---

## Quick Start

### 1. Launch the Desktop Application
```bash
python run_desktop.py
```

### 2. Typical Interface Workflow
1. **Configure the drone (*Modeling workspace*)**: Set the mission parameters (speed, altitude, payload), wing geometry, winglets/fins, and rear propeller via the Properties Editor. Check the **Static Margin (SM)** and **Total Mass** badges in the header in real time.
   > <!-- PHOTO 2: X-Ray view showing the internal structure, components, and CG / aerodynamic center spheres -->
   > ![X-Ray mode and balance analysis](docs/images/xray_cg.png)

2. **Optimize (*Optimization workspace*)**: Run the NSGA-II algorithm to explore the lift-to-drag / mass / stability trade-off and track convergence live on the PyQtGraph charts or via the *Timeline*.
   > <!-- PHOTO 3: Optimization workspace with the PyQtGraph Pareto front and Timeline -->
   > ![NSGA-II optimization and Pareto front](docs/images/optimization_pareto.png)

3. **Validate in the wind tunnel (*CFD Tunnel workspace*)**: Select the best candidates from the Pareto front, run Gmsh meshing and the `SU2_CFD` simulation, then inspect pressure fields ($C_p$), slice planes, and streamlines.
   > <!-- PHOTO 4: CFD Tunnel workspace with Cp field and streamlines around the wing and propeller -->
   > ![3D digital wind tunnel](docs/images/cfd_tunnel.png)

4. **Export (*Export & Fab workspace*)**: Generate the watertight `.stl` file (with or without propeller blades) or `.step` file for manufacturing, or export the CFD case and technical report.
   > <!-- PHOTO 5: Watertight STL export / 3D printing -->
   > ![STL CAD export](docs/images/export_stl.png)

### 3. Standalone Command-Line Validation
To run an independent aerodynamic analysis ($CL, CD, C_m, C_n$ polars) with a custom mass inventory:
```bash
python validation.py --mass-breakdown <mass_breakdown_file_path>
```

---

## Project Architecture

```text
droneopt/
├── run_desktop.py              # Native desktop application entry point
├── validation.py               # Standalone aerodynamic validation script (CLI)
├── droneopt.spec               # PyInstaller configuration (cross-OS packaging)
├── requirements.txt            # Python dependencies
├── droneopt/
│   ├── config.py               # Configuration dataclasses (PropellerConfig, FinConfig, etc.)
│   ├── geometry.py             # Parametric wing definition (VLM)
│   ├── geometry_3d.py          # 3D reconstruction, STL/STEP export, actuator disk & Gmsh meshing
│   ├── structure.py            # Mass breakdown (MassBreakdown), inertias, and balance
│   ├── aero.py                 # AeroSandbox solver (VLM) and stability derivatives
│   ├── evaluate.py             # Evaluation function and physical guardrails
│   ├── optimizer.py            # NSGA-II optimization engine
│   ├── cfd_runner.py           # Asynchronous Gmsh / SU2_CFD orchestration
│   ├── selection.py            # Hybrid VLM + CFD Pareto front ranking
│   ├── service.py              # Business service layer
│   └── desktop/                # Native GUI (PySide6 / PyVistaQt / PyQtGraph)
│       ├── main_window.py      # Main window, KPI header, and docks
│       ├── theme_blender.py    # QSS graphical theme (Dark / Light)
│       ├── workspaces.py       # Manager for the 4 workspaces
│       ├── widgets/            # UI components (sliders, HUD, pie menu, timeline)
│       ├── editors/            # Outliner, Properties, 3D Viewport, Analytics, Timeline
│       └── tabs/               # Feature views (Project, Optimization, CFD Pareto, 3D, Export)
└── tests/                      # Unit, integration, and UI test suite (pytest)
```
