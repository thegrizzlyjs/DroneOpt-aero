"""3D aircraft reconstruction, PyVista PolyData mesh extraction, and watertight STL export."""

from __future__ import annotations

import atexit
import ctypes.util
import itertools
import json
import os
import shutil
import subprocess
import sys
import tempfile
import threading
from collections import OrderedDict
from collections.abc import Callable, Iterator, Mapping, Sequence
from contextlib import contextmanager
from dataclasses import asdict, dataclass, is_dataclass
from pathlib import Path
from typing import Any, Literal, TypeVar, cast

import aerosandbox as asb
import numpy as np
import pyvista as pv

from .cancellation import checkpoint
from .config import (
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    PropellerConfig,
    TailConfig,
    WingDesign,
    WingletConfig,
    decode,
    infer_param_mode,
    keys_for,
    planform,
)
from .errors import MeshGenerationError
from .geometry import airfoil_coordinates, body_section

_TData = TypeVar("_TData", bound=pv.DataSet)


def _read_polydata_clean(path: str | Path, tolerance: float = 1e-7) -> pv.PolyData:
    """Read a surface mesh file (e.g. STL) as a cleaned PyVista PolyData."""
    raw = pv.read(str(path))
    poly = raw if isinstance(raw, pv.PolyData) else raw.extract_surface(algorithm="dataset_surface")
    cleaned = poly.clean(tolerance=tolerance, absolute=True)
    return cast(pv.PolyData, cleaned if cleaned is not None else poly)


DEFAULT_MIN_TE_THICKNESS: float = 0.002
DEFAULT_FIN_ANCHOR_DEPTH_M: float = 0.003
MIN_FIN_ANCHOR_DEPTH_M: float = 0.002
MAX_FIN_ANCHOR_DEPTH_M: float = 0.005
DEFAULT_WEB_MAX_CELLS: int = 25_000

_GMSH_LOCK = threading.RLock()
_GMSH_ATEXIT_REGISTERED = False
_GMSH_DEFAULT_OPTIONS: dict[str, float] = {
    "General.Terminal": 0,
    "Mesh.ElementOrder": 1,
    "Mesh.MeshSizeMin": 0.0,
    "Mesh.MeshSizeMax": 1e22,
    "Mesh.MeshSizeFromPoints": 1,
    "Mesh.MeshSizeFromCurvature": 0,
    "Mesh.MeshSizeExtendFromBoundary": 1,
    "Mesh.Algorithm3D": 1,
    "Mesh.Optimize": 1,
    "Mesh.OptimizeThreshold": 0.3,
    "Mesh.SaveAll": 0,
}

_FUSED_MESH_CACHE: OrderedDict[str, pv.PolyData] = OrderedDict()
_FUSED_MESH_CACHE_LOCK = threading.Lock()
_FUSED_MESH_CACHE_MAX = 8

_PROPELLER_MESH_CACHE: OrderedDict[str, pv.PolyData] = OrderedDict()
_PROPELLER_MESH_CACHE_LOCK = threading.Lock()
_PROPELLER_MESH_CACHE_MAX = 8


def _finalize_gmsh_at_exit() -> None:
    """Finalize the singleton Gmsh runtime cleanly once at interpreter exit."""
    try:
        import gmsh

        if gmsh.isInitialized():
            gmsh.finalize()
    except (RuntimeError, OSError):
        pass


@contextmanager
def _gmsh_session(model_name: str) -> Iterator[Any]:
    """Serialize access to a persistent Gmsh runtime without repeated finalize/re-init cycles."""
    global _GMSH_ATEXIT_REGISTERED
    with _GMSH_LOCK:
        import gmsh

        if not gmsh.isInitialized():
            gmsh.initialize(interruptible=False)
            if not _GMSH_ATEXIT_REGISTERED:
                atexit.register(_finalize_gmsh_at_exit)
                _GMSH_ATEXIT_REGISTERED = True

        for opt_name, opt_val in _GMSH_DEFAULT_OPTIONS.items():
            gmsh.option.setNumber(opt_name, opt_val)
        gmsh.model.add(model_name)
        try:
            yield gmsh
        finally:
            try:
                gmsh.model.remove()
            except (RuntimeError, OSError):
                pass


def _is_main_thread() -> bool:
    """Return True when executing on the Python interpreter main thread."""
    return threading.current_thread() is threading.main_thread()


def _wing_design_to_dict(wing_design: WingDesign) -> dict[str, Any]:
    """Serialize a canonical WingDesign into plain JSON-safe primitives."""
    return {
        "span": float(wing_design.span),
        "chords": [float(v) for v in wing_design.chords],
        "sweeps": [float(v) for v in wing_design.sweeps],
        "eta": None if wing_design.eta is None else wing_design.eta.tolist(),
        "edf_spacing_m": wing_design.edf_spacing_m,
        "twists": [float(v) for v in wing_design.twists],
        "camber": float(wing_design.camber),
        "reflex": float(wing_design.reflex),
    }


def _run_gmsh_subprocess_job(payload: dict[str, Any]) -> dict[str, Any]:
    """Execute a Gmsh/OCC job inside an isolated child process on its main thread."""
    project_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ)
    env["PYVISTA_OFF_SCREEN"] = "true"
    env["VTK_SILENT_OUTPUT"] = "1"
    env["PYTHONUTF8"] = "1"
    env["PYTHONIOENCODING"] = "utf-8"
    env.setdefault("MPLCONFIGDIR", str(Path(tempfile.gettempdir()) / "mpl"))
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else str(project_root)

    with tempfile.TemporaryDirectory() as tmpdir:
        tmp_dir = Path(tmpdir)
        job_path = tmp_dir / "gmsh_job.json"
        out_path = tmp_dir / "gmsh_out.json"
        job_path.write_text(json.dumps(payload), encoding="utf-8")

        checkpoint()
        with subprocess.Popen(
            [
                sys.executable,
                "-m",
                "droneopt.geometry_3d",
                "--gmsh-job",
                str(job_path),
                "--gmsh-out",
                str(out_path),
            ],
            cwd=str(project_root),
            env=env,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
            encoding="utf-8",
            errors="replace",
        ) as proc:
            try:
                while True:
                    checkpoint()
                    try:
                        stdout, stderr = proc.communicate(timeout=0.25)
                        break
                    except subprocess.TimeoutExpired:
                        continue
            finally:
                if proc.poll() is None:
                    proc.kill()
                    proc.communicate()

        if proc.returncode != 0:
            detail = (stderr or stdout or "").strip()
            raise MeshGenerationError(f"Sous-processus Gmsh échoué (code={proc.returncode}): {detail}")
        if out_path.exists():
            return dict(json.loads(out_path.read_text(encoding="utf-8")))
        return {}


def _execute_gmsh_job_cli(job_path: Path, out_path: Path | None) -> None:
    """Run a serialized Gmsh/OCC job payload inside the CLI child process main thread."""
    payload = json.loads(Path(job_path).read_text(encoding="utf-8"))
    task = str(payload["task"])

    wing_design = None
    if payload.get("wing_design") is not None:
        wd = payload["wing_design"]
        wing_design = WingDesign(
            span=float(wd["span"]),
            chords=np.asarray(wd["chords"], dtype=float),
            sweeps=np.asarray(wd["sweeps"], dtype=float),
            twists=np.asarray(wd["twists"], dtype=float),
            camber=float(wd["camber"]),
            reflex=float(wd["reflex"]),
            eta=wd.get("eta"),
            edf_spacing_m=wd.get("edf_spacing_m", 0.0),
        )
    mission = (
        Mission(thickness_ratio=float(payload["thickness_ratio"]))
        if payload.get("thickness_ratio") is not None
        else None
    )
    resolved_winglets = WingletConfig(**payload["winglets"]) if payload.get("winglets") is not None else None
    fin_cfg = FinConfig(**payload["fin_cfg"]) if payload.get("fin_cfg") is not None else None
    tail_cfg = TailConfig(**payload["tail_cfg"]) if payload.get("tail_cfg") is not None else None
    prop_cfg = PropellerConfig(**payload["prop_cfg"]) if payload.get("prop_cfg") is not None else None
    jet_cfg = JetConfig(**payload["jet_cfg"]) if payload.get("jet_cfg") is not None else None

    if task == "single_fin":
        if fin_cfg is None:
            raise ValueError("fin_cfg manquant pour la tâche single_fin.")
        mesh = build_single_fin_mesh(
            fin_cfg,
            float(payload["y_pos"]),
            wing_design,
            mission=mission,
            tail=tail_cfg,
            dihedral_deg=float(payload["dihedral_deg"]),
            minimum_te_thickness=float(payload["minimum_te_thickness"]),
            n_airfoil_points=int(payload["n_airfoil_points"]),
            anchor_depth_m=float(payload["anchor_depth_m"]),
            mesh_size_min=float(payload["mesh_size_min"]),
            mesh_size_max=float(payload["mesh_size_max"]),
        )
        stl_out = Path(payload["stl_out"])
        stl_out.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(str(stl_out), binary=True)
        result: dict[str, Any] = {"stl_out": str(stl_out)}
    elif task == "propeller_assembly":
        assert prop_cfg is not None
        mesh = build_propeller_3d_assembly(
            prop_cfg,
            x_te_root=float(payload["x_te_root"]),
            output_stl_path=payload.get("stl_out"),
            tail=tail_cfg,
            mesh_size_min=float(payload["mesh_size_min"]),
            mesh_size_max=float(payload["mesh_size_max"]),
            n_radial_stations=int(payload["n_radial_stations"]),
            n_airfoil_points=int(payload["n_airfoil_points"]),
            binary=True,
        )
        result = {"n_cells": int(mesh.n_cells)}
    elif task == "fused_aircraft":
        stl_out = Path(payload["stl_out"])
        build_airplane_3d_with_fins(
            wing_design,
            fin_cfg,
            output_stl_path=stl_out,
            mission=mission,
            winglets=resolved_winglets,
            tail=tail_cfg,
            jet=jet_cfg,
            dihedral_deg=float(payload["dihedral_deg"]),
            minimum_te_thickness=float(payload["minimum_te_thickness"]),
            n_airfoil_points=int(payload["n_airfoil_points"]),
            anchor_depth_m=float(payload["anchor_depth_m"]),
            mesh_size_min=float(payload["mesh_size_min"]),
            mesh_size_max=float(payload["mesh_size_max"]),
            binary=True,
        )
        result = {"stl_out": str(stl_out)}
    elif task == "volume_mesh":
        su2_out = generate_volume_mesh(
            payload["stl_path"],
            payload["output_su2_path"],
            farfield_radius=float(payload["farfield_radius"]),
            wall_mesh_size=payload.get("wall_mesh_size"),
            farfield_mesh_size=payload.get("farfield_mesh_size"),
            wall_marker=str(payload["wall_marker"]),
            farfield_marker=str(payload["farfield_marker"]),
            fluid_marker=str(payload["fluid_marker"]),
            algorithm_3d=int(payload["algorithm_3d"]),
            propeller=prop_cfg,
            tail=tail_cfg,
            jet=jet_cfg,
            x_te_root=payload.get("x_te_root"),
            actdisk_inlet_marker=str(payload.get("actdisk_inlet_marker", "actdisk_inlet")),
            actdisk_outlet_marker=str(payload.get("actdisk_outlet_marker", "actdisk_outlet")),
            actdisk_rim_marker=str(payload.get("actdisk_rim_marker", "actdisk_rim")),
            jet_inlet_marker=payload.get("jet_inlet_marker"),
            jet_outlet_marker=payload.get("jet_outlet_marker"),
        )
        result = {"output_su2_path": str(su2_out)}
    elif task == "cad_step_assembly":
        step_out = Path(payload["step_out"])
        export_cad_step_assembly(
            wing_design,
            step_out,
            mission=mission,
            winglets=resolved_winglets,
            fins=fin_cfg,
            tail=tail_cfg,
            propeller=prop_cfg,
            jet=jet_cfg,
            dihedral_deg=payload.get("dihedral_deg"),
            minimum_te_thickness=float(payload["minimum_te_thickness"]),
            n_airfoil_points=int(payload["n_airfoil_points"]),
            anchor_depth_m=float(payload["anchor_depth_m"]),
            include_propeller_blades=bool(payload.get("include_propeller_blades", True)),
        )
        result = {"step_out": str(step_out)}
    elif task == "su2_with_fins":
        result = generate_su2_mesh_with_fins(
            payload["stl_path"],
            payload["output_su2_path"],
            mesh_size_farfield=payload.get("mesh_size_farfield"),
            mesh_size_wall=payload.get("mesh_size_wall"),
            wing_geom=wing_design,
            fin_config=fin_cfg,
            propeller=prop_cfg,
            tail=tail_cfg,
            jet=jet_cfg,
            mission=mission,
            winglets=resolved_winglets,
            dihedral_deg=payload.get("dihedral_deg"),
            farfield_radius=float(payload["farfield_radius"]),
            minimum_te_thickness=float(payload["minimum_te_thickness"]),
            n_airfoil_points=int(payload["n_airfoil_points"]),
            anchor_depth_m=float(payload["anchor_depth_m"]),
            wall_marker=str(payload["wall_marker"]),
            farfield_marker=str(payload["farfield_marker"]),
            fluid_marker=str(payload["fluid_marker"]),
            algorithm_3d=int(payload["algorithm_3d"]),
            actdisk_inlet_marker=str(payload.get("actdisk_inlet_marker", "actdisk_inlet")),
            actdisk_outlet_marker=str(payload.get("actdisk_outlet_marker", "actdisk_outlet")),
            actdisk_rim_marker=str(payload.get("actdisk_rim_marker", "actdisk_rim")),
            jet_inlet_marker=payload.get("jet_inlet_marker"),
            jet_outlet_marker=payload.get("jet_outlet_marker"),
        )
    else:
        raise ValueError(f"Tâche Gmsh inconnue : {task!r}")

    if out_path is not None:
        out_p = Path(out_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(result), encoding="utf-8")


ALLOWED_CFD_SCALARS: tuple[str, ...] = ("Cp", "p", "Mach", "U_mag")
ALLOWED_CFD_CMAPS: tuple[str, ...] = ("coolwarm", "jet", "turbo", "viridis", "RdBu_r")
_SCALAR_TITLES: dict[str, str] = {
    "Cp": "Cp",
    "p": "p (Pa)",
    "Mach": "Mach",
    "U_mag": "|U| (m/s)",
}


@dataclass(frozen=True)
class Viewer3DOptions:
    """Configuration options controlling the interactive 3D PyVista scene."""

    wireframe: bool = False
    show_axes: bool = True
    show_cg: bool = True
    show_np: bool = True
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS
    dihedral_deg: float = 0.0
    background: str = "#f7f9fc"
    window_size: tuple[int, int] = (900, 560)
    show_cp: bool = False
    scalar_field: str = "Cp"
    show_streamlines: bool = False
    show_friction_vectors: bool = False
    cmap: str = "coolwarm"
    show_grid: bool = True

    def __post_init__(self) -> None:
        min_te = _validate_finite_non_negative(self.minimum_te_thickness, "minimum_te_thickness")
        dihedral = float(self.dihedral_deg)
        if not np.isfinite(dihedral) or not (-45.0 < dihedral < 45.0):
            raise ValueError(f"dihedral_deg doit être fini et compris dans ]-45°, 45°[ (reçu {self.dihedral_deg!r}).")
        if len(self.window_size) != 2:
            raise ValueError("window_size doit contenir exactement deux entiers (largeur, hauteur).")
        width, height = int(self.window_size[0]), int(self.window_size[1])
        if width <= 0 or height <= 0:
            raise ValueError("window_size doit contenir des dimensions strictement positives.")
        if self.scalar_field not in ALLOWED_CFD_SCALARS:
            raise ValueError(f"scalar_field doit appartenir à {ALLOWED_CFD_SCALARS} (reçu {self.scalar_field!r}).")
        if self.cmap not in ALLOWED_CFD_CMAPS:
            raise ValueError(f"cmap doit appartenir à {ALLOWED_CFD_CMAPS} (reçu {self.cmap!r}).")
        object.__setattr__(self, "wireframe", bool(self.wireframe))
        object.__setattr__(self, "show_axes", bool(self.show_axes))
        object.__setattr__(self, "show_cg", bool(self.show_cg))
        object.__setattr__(self, "show_np", bool(self.show_np))
        object.__setattr__(self, "minimum_te_thickness", min_te)
        object.__setattr__(self, "dihedral_deg", dihedral)
        object.__setattr__(self, "window_size", (width, height))
        object.__setattr__(self, "show_cp", bool(self.show_cp))
        object.__setattr__(self, "show_streamlines", bool(self.show_streamlines))
        object.__setattr__(self, "show_friction_vectors", bool(self.show_friction_vectors))
        object.__setattr__(self, "show_grid", bool(self.show_grid))


@dataclass
class CFDFieldDataset:
    """Ingested 3D CFD surface, streamline, and optional volume fields."""

    surface_mesh: pv.PolyData
    streamlines_mesh: pv.PolyData | None
    volume_mesh: pv.DataSet | None
    available_scalars: list[str]
    available_vectors: list[str]
    global_metrics: dict[str, float]
    source_path: str | None = None
    source_kind: Literal["volume", "surface", "hybrid"] = "surface"
    volume_n_cells: int = 0
    surface_n_cells: int = 0


@dataclass(frozen=True)
class RenderBackendConfig:
    """Resolved PyVista/VTK rendering and GPU acceleration strategy."""

    platform: str
    mode: Literal[
        "gpu_interactive",
        "offscreen_gpu",
        "offscreen_osmesa",
        "offscreen_egl",
        "offscreen_xvfb",
    ]
    gpu_backend: str
    gpu_name: str | None
    hardware_accelerated: bool
    off_screen: bool
    headless: bool
    vtk_silent_output: str
    opengl_window: str | None

    def to_dict(self) -> dict[str, Any]:
        """Serialize rendering backend settings to a plain dictionary."""
        return asdict(self)


def _probe_nvidia_gpu_name(which_fn: Callable[[str], str | None] | None = None) -> str | None:
    """Query nvidia-smi for a GPU name without raising or blocking."""
    which = shutil.which if which_fn is None else which_fn
    smi_bin = which("nvidia-smi")
    if not smi_bin:
        return None
    try:
        res = subprocess.run(
            [smi_bin, "--query-gpu=name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            timeout=2.0,
        )
        if res.returncode == 0 and res.stdout.strip():
            return res.stdout.strip().splitlines()[0].strip()
    except (OSError, subprocess.SubprocessError, IndexError):
        return None
    return None


def detect_gpu_acceleration(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    nvidia_smi_output: str | None = None,
    find_library_fn: Callable[[str], str | None] | None = None,
) -> tuple[bool, str, str | None]:
    """Detect available GPU hardware acceleration across Windows, macOS, and Linux."""
    plat = platform_name or sys.platform
    env_map = os.environ if env is None else env
    which = shutil.which if which_fn is None else which_fn
    find_lib = ctypes.util.find_library if find_library_fn is None else find_library_fn

    if plat.startswith("win"):
        gpu_name = (
            nvidia_smi_output.strip().splitlines()[0].strip()
            if nvidia_smi_output and nvidia_smi_output.strip()
            else _probe_nvidia_gpu_name(which)
        )
        if gpu_name:
            return True, f"NVIDIA CUDA / OpenGL ({gpu_name})", gpu_name
        return True, "Direct3D / OpenGL (Windows GPU)", None

    if plat == "darwin":
        return True, "Metal / Cocoa (macOS GPU)", "Apple Metal"

    has_display = bool(env_map.get("DISPLAY") or env_map.get("WAYLAND_DISPLAY"))
    gpu_name = (
        nvidia_smi_output.strip().splitlines()[0].strip()
        if nvidia_smi_output and nvidia_smi_output.strip()
        else (_probe_nvidia_gpu_name(which) if nvidia_smi_output is None else None)
    )
    if gpu_name:
        return True, f"NVIDIA EGL / OpenGL ({gpu_name})", gpu_name
    if has_display:
        return True, "X11 / Wayland OpenGL (Linux GPU)", None
    if find_lib("EGL"):
        return True, "EGL GPU Off-screen (Linux)", None
    return False, "OSMesa / Xvfb (CPU off-screen)", None


def select_render_backend(
    *,
    interactive: bool = False,
    force_off_screen: bool | None = None,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
    find_library_fn: Callable[[str], str | None] | None = None,
    which_fn: Callable[[str], str | None] | None = None,
    nvidia_smi_output: str | None = None,
) -> RenderBackendConfig:
    """Select GPU interactive or headless off-screen rendering backend for the current OS."""
    plat = platform_name or sys.platform
    env_map = os.environ if env is None else env
    which = shutil.which if which_fn is None else which_fn
    find_lib = ctypes.util.find_library if find_library_fn is None else find_library_fn
    is_linux = plat.startswith("linux")
    has_display = bool(env_map.get("DISPLAY") or env_map.get("WAYLAND_DISPLAY"))
    headless = bool(is_linux and not has_display)

    hw_accel, gpu_backend, gpu_name = detect_gpu_acceleration(
        platform_name=plat,
        env=env_map,
        which_fn=which,
        nvidia_smi_output=nvidia_smi_output,
        find_library_fn=find_lib,
    )
    silent_val = env_map.get("VTK_SILENT_OUTPUT", "1")

    if interactive and not headless and force_off_screen is not True:
        if plat.startswith("win"):
            opengl_win: str | None = "vtkWin32OpenGLRenderWindow"
        elif plat == "darwin":
            opengl_win = "vtkCocoaRenderWindow"
        else:
            opengl_win = None
        return RenderBackendConfig(
            platform=plat,
            mode="gpu_interactive",
            gpu_backend=gpu_backend,
            gpu_name=gpu_name,
            hardware_accelerated=hw_accel,
            off_screen=False,
            headless=False,
            vtk_silent_output=silent_val,
            opengl_window=opengl_win,
        )

    if plat.startswith("win"):
        return RenderBackendConfig(
            platform=plat,
            mode="offscreen_gpu",
            gpu_backend=gpu_backend,
            gpu_name=gpu_name,
            hardware_accelerated=hw_accel,
            off_screen=True,
            headless=False,
            vtk_silent_output=silent_val,
            opengl_window="vtkWin32OpenGLRenderWindow",
        )

    if plat == "darwin":
        return RenderBackendConfig(
            platform=plat,
            mode="offscreen_gpu",
            gpu_backend=gpu_backend,
            gpu_name=gpu_name,
            hardware_accelerated=hw_accel,
            off_screen=True,
            headless=False,
            vtk_silent_output=silent_val,
            opengl_window="vtkCocoaRenderWindow",
        )

    if headless:
        if find_lib("EGL"):
            return RenderBackendConfig(
                platform=plat,
                mode="offscreen_egl",
                gpu_backend=gpu_backend,
                gpu_name=gpu_name,
                hardware_accelerated=hw_accel,
                off_screen=True,
                headless=True,
                vtk_silent_output=silent_val,
                opengl_window="vtkEGLRenderWindow",
            )
        if find_lib("OSMesa"):
            return RenderBackendConfig(
                platform=plat,
                mode="offscreen_osmesa",
                gpu_backend=gpu_backend,
                gpu_name=gpu_name,
                hardware_accelerated=False,
                off_screen=True,
                headless=True,
                vtk_silent_output=silent_val,
                opengl_window="vtkOSOpenGLRenderWindow",
            )
        if which("Xvfb") or which("xvfb-run"):
            return RenderBackendConfig(
                platform=plat,
                mode="offscreen_xvfb",
                gpu_backend="Xvfb virtual display",
                gpu_name=None,
                hardware_accelerated=False,
                off_screen=True,
                headless=True,
                vtk_silent_output=silent_val,
                opengl_window=None,
            )
        return RenderBackendConfig(
            platform=plat,
            mode="offscreen_osmesa",
            gpu_backend=gpu_backend,
            gpu_name=gpu_name,
            hardware_accelerated=False,
            off_screen=True,
            headless=True,
            vtk_silent_output=silent_val,
            opengl_window="vtkOSOpenGLRenderWindow",
        )

    return RenderBackendConfig(
        platform=plat,
        mode="offscreen_gpu" if hw_accel else "offscreen_osmesa",
        gpu_backend=gpu_backend,
        gpu_name=gpu_name,
        hardware_accelerated=hw_accel,
        off_screen=True,
        headless=False,
        vtk_silent_output=silent_val,
        opengl_window=None,
    )


def configure_headless_vtk(
    *,
    force_off_screen: bool = True,
    interactive: bool = False,
) -> dict[str, Any]:
    """Configure VTK and PyVista environment variables for GPU or headless rendering."""
    os.environ.setdefault("VTK_SILENT_OUTPUT", "1")
    try:
        import vtk

        vtk.vtkObject.GlobalWarningDisplayOff()
    except (AttributeError, RuntimeError, ImportError):
        pass

    backend = select_render_backend(
        interactive=interactive,
        force_off_screen=force_off_screen,
    )

    if backend.off_screen:
        os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
        pv.OFF_SCREEN = True
    else:
        pv.OFF_SCREEN = False

    if backend.headless and "VTK_DEFAULT_OPENGL_WINDOW" not in os.environ and backend.opengl_window:
        os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = backend.opengl_window

    if backend.mode == "offscreen_xvfb":
        try:
            pv.start_xvfb()
        except (OSError, RuntimeError, AttributeError):
            pass

    info = backend.to_dict()
    info["vtk_silent_output"] = os.environ.get("VTK_SILENT_OUTPUT", "")
    if backend.headless:
        info["opengl_window"] = os.environ.get("VTK_DEFAULT_OPENGL_WINDOW")
    return info


def _validate_finite_non_negative(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite and non-negative."""
    val = float(value)
    if not np.isfinite(val) or val < 0.0:
        raise ValueError(f"{name} doit être fini et >= 0 (reçu {value!r}).")
    return val


def _validate_finite_positive(value: float, name: str) -> float:
    """Validate that a numeric parameter is finite and strictly positive."""
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} doit être fini et > 0 (reçu {value!r}).")
    return val


def _is_dataclass_named(obj: Any, cls: type) -> bool:
    """Return True if obj is an instance of cls or a reloaded dataclass copy with the same name and module."""
    if isinstance(obj, cls):
        return True
    return (
        is_dataclass(obj)
        and not isinstance(obj, type)
        and type(obj).__name__ == cls.__name__
        and type(obj).__module__ == cls.__module__
    )


def _coerce_mission(raw_mission: Mission | Mapping[str, Any] | None) -> Mission | None:
    """Normalize a Mission dataclass (including reloaded copies) or mapping into Mission."""
    if raw_mission is None:
        return None
    if isinstance(raw_mission, Mission):
        return raw_mission
    if _is_dataclass_named(raw_mission, Mission):
        return Mission(**asdict(cast(Any, raw_mission)))
    if isinstance(raw_mission, Mapping):
        return Mission(**dict(raw_mission))
    raise ValueError(f"mission doit être une instance de Mission, un dict ou None (reçu {type(raw_mission).__name__}).")


def _coerce_job_config(raw_job: Any) -> JobConfig:
    """Normalize a JobConfig dataclass (including reloaded copies) or mapping into JobConfig."""
    if isinstance(raw_job, JobConfig):
        return raw_job
    if _is_dataclass_named(raw_job, JobConfig):
        return JobConfig.from_dict(raw_job.to_dict())
    if isinstance(raw_job, Mapping):
        return JobConfig.from_dict(dict(raw_job))
    raise ValueError(f"job doit être une instance de JobConfig ou un dict (reçu {type(raw_job).__name__}).")


_ConfigT = TypeVar("_ConfigT")


def _resolve_dataclass_config(raw: Any, cls: type[_ConfigT], label: str) -> _ConfigT | None:
    """Normalize an optional dataclass (including reloaded copies) or mapping into cls."""
    if raw is None:
        return None
    if isinstance(raw, cls):
        return raw
    if _is_dataclass_named(raw, cls):
        return cls(**asdict(raw))
    if isinstance(raw, Mapping):
        return cls(**dict(raw))
    raise ValueError(f"{label} doit être une instance de {cls.__name__}, un dict ou None (reçu {type(raw).__name__}).")


def _extract_embedded_config(
    design: Any, field_name: str, cls: type[_ConfigT], explicit: Any = None
) -> _ConfigT | None:
    """Resolve an optional sub-config from explicit argument, JobConfig, Mapping, or Airplane context."""
    resolved = _resolve_dataclass_config(explicit, cls, field_name)
    if resolved is not None:
        return resolved
    if _is_dataclass_named(design, JobConfig):
        return _resolve_dataclass_config(getattr(design, field_name, None), cls, field_name)
    if isinstance(design, Mapping):
        if design.get(field_name) is not None:
            return _resolve_dataclass_config(design[field_name], cls, field_name)
        raw_propulsion = design.get("propulsion")
        if (
            field_name in {"propeller", "jet"}
            and isinstance(raw_propulsion, Mapping)
            and raw_propulsion.get(field_name) is not None
        ):
            return _resolve_dataclass_config(raw_propulsion[field_name], cls, field_name)
        raw_job = design.get("job")
        if raw_job is not None and (_is_dataclass_named(raw_job, JobConfig) or isinstance(raw_job, Mapping)):
            val = getattr(raw_job, field_name, None) if not isinstance(raw_job, Mapping) else raw_job.get(field_name)
            if val is not None:
                return _resolve_dataclass_config(val, cls, field_name)
    ctx = getattr(design, "_droneopt_fins_ctx", None)
    if isinstance(ctx, Mapping) and ctx.get(field_name) is not None:
        return _resolve_dataclass_config(ctx[field_name], cls, field_name)
    return None


def _resolve_winglet_config(
    raw_winglets: WingletConfig | Mapping[str, Any] | None,
) -> WingletConfig | None:
    """Normalize an optional WingletConfig (including reloaded copies) or mapping into WingletConfig."""
    return _resolve_dataclass_config(raw_winglets, WingletConfig, "winglets")


def _resolve_fin_config(
    raw_fins: FinConfig | Mapping[str, Any] | None,
) -> FinConfig | None:
    """Normalize an optional FinConfig (including reloaded copies) or mapping into FinConfig."""
    return _resolve_dataclass_config(raw_fins, FinConfig, "fins")


def _extract_fins_from_design(
    design: Any,
    explicit_fins: FinConfig | Mapping[str, Any] | None = None,
) -> FinConfig | None:
    """Resolve FinConfig from explicit argument or embedded JobConfig/Mapping/Airplane metadata."""
    return _extract_embedded_config(design, "fins", FinConfig, explicit_fins)


def _resolve_tail_config(
    raw_tail: TailConfig | Mapping[str, Any] | None,
) -> TailConfig | None:
    """Normalize an optional TailConfig (including reloaded copies) or mapping."""
    return _resolve_dataclass_config(raw_tail, TailConfig, "tail")


def _extract_tail_from_design(
    design: Any,
    explicit_tail: TailConfig | Mapping[str, Any] | None = None,
) -> TailConfig | None:
    """Resolve TailConfig from explicit argument or embedded JobConfig/Mapping/Airplane metadata."""
    return _extract_embedded_config(design, "tail", TailConfig, explicit_tail)


def _resolve_propeller_config(
    raw_propeller: PropellerConfig | Mapping[str, Any] | None,
) -> PropellerConfig | None:
    """Normalize an optional PropellerConfig (including reloaded copies) or mapping."""
    return _resolve_dataclass_config(raw_propeller, PropellerConfig, "propeller")


def _extract_propeller_from_design(
    design: Any,
    explicit_propeller: PropellerConfig | Mapping[str, Any] | None = None,
) -> PropellerConfig | None:
    """Resolve PropellerConfig from explicit argument or embedded JobConfig/Mapping/Airplane metadata."""
    if explicit_propeller is None and _is_dataclass_named(design, JobConfig):
        mode = getattr(design, "active_propulsion_mode", None)
        if mode == "jet":
            return PropellerConfig(enabled=False)
    return _extract_embedded_config(design, "propeller", PropellerConfig, explicit_propeller)


def _resolve_jet_config(
    raw_jet: JetConfig | Mapping[str, Any] | None,
) -> JetConfig | None:
    """Normalize an optional JetConfig (including reloaded copies) or mapping."""
    return _resolve_dataclass_config(raw_jet, JetConfig, "jet")


def _extract_jet_from_design(
    design: Any,
    explicit_jet: JetConfig | Mapping[str, Any] | None = None,
) -> JetConfig | None:
    """Resolve JetConfig from explicit argument or embedded JobConfig/Mapping/Airplane metadata."""
    if explicit_jet is None and _is_dataclass_named(design, JobConfig):
        mode = getattr(design, "active_propulsion_mode", None)
        if mode == "propeller":
            return JetConfig(enabled=False)
    return _extract_embedded_config(design, "jet", JetConfig, explicit_jet)


def _normalize_design_inputs(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
) -> tuple[WingDesign, float, WingletConfig | None, float]:
    """Normalize supported design inputs into (WingDesign, thickness_ratio, WingletConfig | None, dihedral_deg)."""
    resolved_mission = _coerce_mission(mission)
    resolved_winglets = _resolve_winglet_config(winglets)
    resolved_dihedral = 0.0 if dihedral_deg is None else float(dihedral_deg)
    thickness_override: float | None = None

    if isinstance(design, WingDesign):
        wing_design = design
    elif _is_dataclass_named(design, WingDesign):
        wing_design = WingDesign(
            span=float(design.span),
            chords=np.asarray(design.chords, dtype=float),
            sweeps=np.asarray(design.sweeps, dtype=float),
            twists=np.asarray(design.twists, dtype=float),
            camber=float(design.camber),
            reflex=float(design.reflex),
            eta=getattr(design, "eta", None),
            edf_spacing_m=getattr(design, "edf_spacing_m", 0.0),
        )
    elif _is_dataclass_named(design, JobConfig):
        job_cfg = _coerce_job_config(design)
        if resolved_mission is None:
            resolved_mission = _coerce_mission(job_cfg.mission)
        if resolved_winglets is None:
            resolved_winglets = _resolve_winglet_config(job_cfg.winglets)
        wing_design = decode(job_cfg.start(), job_cfg.param_mode, job_cfg.mission)
    elif isinstance(design, Mapping):
        if "mission" in design and resolved_mission is None and design["mission"] is not None:
            resolved_mission = _coerce_mission(design["mission"])
        if "winglets" in design and resolved_winglets is None and design["winglets"] is not None:
            resolved_winglets = _resolve_winglet_config(design["winglets"])
        if dihedral_deg is None and "dihedral_deg" in design and design["dihedral_deg"] is not None:
            resolved_dihedral = float(design["dihedral_deg"])
        if "thickness_ratio" in design and design["thickness_ratio"] is not None:
            thickness_override = float(design["thickness_ratio"])

        if "x" in design:
            raw_job = design.get("job")
            if raw_job is not None and (_is_dataclass_named(raw_job, JobConfig) or isinstance(raw_job, Mapping)):
                job_cfg = _coerce_job_config(raw_job)
                if resolved_mission is None:
                    resolved_mission = _coerce_mission(job_cfg.mission)
                if resolved_winglets is None:
                    resolved_winglets = _resolve_winglet_config(job_cfg.winglets)
                mode = str(design.get("param_mode", job_cfg.param_mode))
            else:
                mode = str(design.get("param_mode", param_mode))
            wing_design = decode(design["x"], mode, resolved_mission)
        elif {"span", "chords", "sweeps"}.issubset(design.keys()):
            wing_design = WingDesign(
                span=float(design["span"]),
                chords=np.asarray(design["chords"], dtype=float),
                sweeps=np.asarray(design["sweeps"], dtype=float),
                twists=np.asarray(design.get("twists", np.zeros_like(design["chords"])), dtype=float),
                eta=design.get("eta"),
                edf_spacing_m=design.get("edf_spacing_m", 0.0),
                camber=float(design.get("camber", 0.015)),
                reflex=float(design.get("reflex", 0.010)),
            )
        else:
            inferred_mode = infer_param_mode(design.keys(), fallback=param_mode)
            mode_keys = keys_for(inferred_mode)
            if all(k in design for k in mode_keys):
                vec = [float(design[k]) for k in mode_keys]
                wing_design = decode(vec, inferred_mode, resolved_mission)
            else:
                raise ValueError(
                    "Dictionnaire de géométrie incomplet : fournissez WingDesign, 'x', "
                    "les clés de planform ('span', 'chords', 'sweeps') ou toutes les variables d'optimisation."
                )
    elif isinstance(design, (Sequence, np.ndarray)) and not isinstance(design, (str, bytes)):
        wing_design = decode(design, param_mode, resolved_mission)
    else:
        raise ValueError(f"Type de conception non pris en charge pour la reconstruction 3D : {type(design).__name__}.")

    if not np.isfinite(resolved_dihedral) or not (-45.0 < resolved_dihedral < 45.0):
        raise ValueError(f"dihedral_deg doit être fini et compris dans ]-45°, 45°[ (reçu {resolved_dihedral!r}).")

    thickness_ratio = (
        thickness_override
        if thickness_override is not None
        else (resolved_mission.thickness_ratio if resolved_mission is not None else Mission().thickness_ratio)
    )
    if not np.isfinite(thickness_ratio) or not (0.0 < thickness_ratio <= 0.5):
        raise ValueError(f"thickness_ratio doit être fini et compris dans ]0, 0.5] (reçu {thickness_ratio!r}).")

    return wing_design, float(thickness_ratio), resolved_winglets, float(resolved_dihedral)


def enforce_minimum_te_thickness(
    airfoil: asb.Airfoil,
    minimum_airfoil_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
) -> asb.Airfoil:
    """Return an airfoil whose nondimensional trailing-edge thickness meets the requested minimum."""
    min_te = _validate_finite_non_negative(minimum_airfoil_TE_thickness, "minimum_airfoil_TE_thickness")
    max_th = float(airfoil.max_thickness())
    if min_te > 0.0 and np.isfinite(max_th) and max_th > 0.0 and min_te >= 0.8 * max_th:
        raise ValueError(
            f"minimum_airfoil_TE_thickness ({min_te:.4f}) doit être strictement inférieur "
            f"à 80 % de l'épaisseur maximale du profil ({0.8 * max_th:.4f}) pour éviter toute inversion de faces."
        )
    if min_te > 0.0 and float(airfoil.TE_thickness()) < min_te:
        coords = np.asarray(airfoil.coordinates, dtype=float)
        if coords.ndim == 2 and coords.shape[0] >= 3 and coords[0, 1] <= coords[-1, 1]:
            # Avoid numerical sign inversion at sharp TE (e.g. +/-1e-17) causing set_TE_thickness() to cross surfaces.
            coords = coords.copy()
            te_mid = 0.5 * (coords[0, 1] + coords[-1, 1])
            coords[0, 1] = te_mid + 1e-12
            coords[-1, 1] = te_mid - 1e-12
            airfoil = asb.Airfoil(name=airfoil.name, coordinates=coords)
        return airfoil.set_TE_thickness(thickness=min_te)
    return airfoil


def build_airplane_3d(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    minimum_airfoil_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 60,
    name: str = "aile_volante",
) -> asb.Airplane:
    """Build a full-span AeroSandbox Airplane model suitable for watertight 3D meshing."""
    if not isinstance(n_airfoil_points, (int, np.integer)) or int(n_airfoil_points) < 3:
        raise ValueError(f"n_airfoil_points doit être un entier >= 3 (reçu {n_airfoil_points!r}).")
    min_te = _validate_finite_non_negative(minimum_airfoil_TE_thickness, "minimum_airfoil_TE_thickness")

    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
    )
    resolved_fins = _extract_fins_from_design(design, fins)
    resolved_tail = _extract_tail_from_design(design, tail)
    resolved_propeller = _extract_propeller_from_design(design, propeller)
    resolved_jet = _extract_jet_from_design(design, jet)
    p = planform(wing_design)

    coords = airfoil_coordinates(
        wing_design.camber,
        wing_design.reflex,
        thickness_ratio,
        n=int(n_airfoil_points),
    )
    main_airfoil = enforce_minimum_te_thickness(
        asb.Airfoil(name="custom", coordinates=coords),
        min_te,
    )

    # Full-span wing built with symmetric=False from left tip (-b/2) to right tip (+b/2)
    # so mesh_body() creates one continuous closed shell without overlapping center-root caps.
    y_full = np.concatenate([-p.y[:0:-1], p.y])
    x_le_full = np.concatenate([p.x_le[:0:-1], p.x_le])
    c_full = np.concatenate([p.c[:0:-1], p.c])
    twists = wing_design.twist_at(p.y)
    tw_full = np.concatenate([twists[:0:-1], twists])
    z_le_full = np.abs(y_full) * float(np.tan(np.radians(resolved_dihedral)))

    xsecs = [
        asb.WingXSec(
            xyz_le=[float(xk), float(yk), float(zk)],
            chord=float(ck),
            twist=float(tk),
            airfoil=asb.Airfoil(
                name="edf",
                coordinates=body_section(np.asarray(main_airfoil.coordinates), yk, wing_design.edf_spacing_m),
            )
            if wing_design.edf_spacing_m
            else main_airfoil,
        )
        for xk, yk, zk, ck, tk in zip(x_le_full, y_full, z_le_full, c_full, tw_full)
    ]

    if resolved_winglets is not None and resolved_winglets.enabled:
        half_span = float(p.span) / 2.0
        tip_chord = float(p.c[-1])
        tip_x_le = float(p.x_le[-1])
        tip_z = half_span * float(np.tan(np.radians(resolved_dihedral)))
        cant_rad = float(np.radians(resolved_winglets.cant_angle_deg))
        dy = float(resolved_winglets.height_m) / float(np.tan(cant_rad))
        tip_wl_chord = tip_chord * float(resolved_winglets.taper_ratio)
        winglet_airfoil = enforce_minimum_te_thickness(asb.Airfoil(name="naca0009"), min_te)

        # Extend main wing xsecs continuously through both tips so wingtip chord/LE/twist serve
        # directly as winglet root, avoiding any cant/toe-in gap or overlapping root caps.
        left_wl_tip = asb.WingXSec(
            xyz_le=[tip_x_le, -(half_span + dy), tip_z + float(resolved_winglets.height_m)],
            chord=tip_wl_chord,
            twist=float(resolved_winglets.toe_in_deg),
            airfoil=winglet_airfoil,
        )
        right_wl_tip = asb.WingXSec(
            xyz_le=[tip_x_le, half_span + dy, tip_z + float(resolved_winglets.height_m)],
            chord=tip_wl_chord,
            twist=float(resolved_winglets.toe_in_deg),
            airfoil=winglet_airfoil,
        )
        xsecs = [left_wl_tip, *xsecs, right_wl_tip]

    main_wing = asb.Wing(
        name="Aile",
        symmetric=False,
        xsecs=xsecs,
    )
    wings: list[asb.Wing] = [main_wing]

    x_ref = 0.30 * float(p.c[0])
    airplane = asb.Airplane(name=name, wings=wings, xyz_ref=[x_ref, 0.0, 0.0])
    if (
        (resolved_fins is not None and resolved_fins.enabled)
        or (resolved_tail is not None and resolved_tail.enabled)
        or (resolved_propeller is not None and resolved_propeller.enabled)
        or (resolved_jet is not None and resolved_jet.enabled)
    ):
        airplane._droneopt_fins_ctx = {
            "wing_design": wing_design,
            "thickness_ratio": thickness_ratio,
            "winglets": resolved_winglets,
            "fins": resolved_fins,
            "tail": resolved_tail,
            "propeller": resolved_propeller,
            "jet": resolved_jet,
            "dihedral_deg": resolved_dihedral,
            "minimum_te_thickness": min_te,
            "n_airfoil_points": int(n_airfoil_points),
        }
    return airplane


def _add_airfoil_wire_occ(gmsh_mod: Any, pts_3d: np.ndarray, le_idx: int) -> int:
    """Create a closed OpenCASCADE wire from upper-TE -> LE -> lower-TE airfoil section points."""
    p_tags = [gmsh_mod.model.occ.addPoint(float(x), float(y), float(z)) for x, y, z in pts_3d]
    c_up = gmsh_mod.model.occ.addBSpline(p_tags[: le_idx + 1])
    c_lo = gmsh_mod.model.occ.addBSpline(p_tags[le_idx:])
    curves = [c_up, c_lo]
    if float(np.linalg.norm(pts_3d[-1] - pts_3d[0])) > 1e-9:
        curves.append(gmsh_mod.model.occ.addLine(p_tags[-1], p_tags[0]))
    return int(gmsh_mod.model.occ.addWire(curves))


def _wing_section_points_3d(
    af_xy: np.ndarray,
    x_le: float,
    y_sec: float,
    z_le: float,
    chord: float,
    twist_deg: float,
    roll_rad: float = 0.0,
) -> np.ndarray:
    """Compute 3D airfoil ring points matching AeroSandbox WingXSec twist and dihedral orientation."""
    px = af_xy[:, 0] * float(chord)
    pz = af_xy[:, 1] * float(chord)
    th = float(np.radians(twist_deg))
    xr = px * float(np.cos(th)) + pz * float(np.sin(th))
    zn = -px * float(np.sin(th)) + pz * float(np.cos(th))
    yr = -zn * float(np.sin(roll_rad))
    zr = zn * float(np.cos(roll_rad))
    return np.column_stack([float(x_le) + xr, float(y_sec) + yr, float(z_le) + zr])


def _fin_section_points_3d(
    fin_xy: np.ndarray,
    origin_xyz: Sequence[float],
    chord: float,
    *,
    side: float,
    cant_deg: float,
    toe_in_deg: float,
    z_chord_offset: np.ndarray | None = None,
) -> np.ndarray:
    """Compute 3D points for a vertical/canted fin cross-section with symmetric toe-in and cant."""
    ux = fin_xy[:, 0]
    un = fin_xy[:, 1]
    if side == 0.0:
        ec = np.array([1.0, 0.0, 0.0], dtype=float)
        en = np.array([0.0, 1.0, 0.0], dtype=float)
    else:
        cant_rad = float(np.radians(cant_deg))
        toe_rad = float(np.radians(toe_in_deg))
        ec0 = np.array([1.0, 0.0, 0.0], dtype=float)
        en0 = np.array([0.0, float(np.cos(cant_rad)), -float(side) * float(np.sin(cant_rad))], dtype=float)
        ec = float(np.cos(toe_rad)) * ec0 - float(side) * float(np.sin(toe_rad)) * en0
        en = float(side) * float(np.sin(toe_rad)) * ec0 + float(np.cos(toe_rad)) * en0

    pts = (
        np.asarray(origin_xyz, dtype=float)[None, :] + np.outer(ux * float(chord), ec) + np.outer(un * float(chord), en)
    )
    if z_chord_offset is not None:
        pts[:, 2] += z_chord_offset
    return pts


def _compute_fin_anchor_z_profile(
    sec_wing: np.ndarray,
    le_idx_wing: int,
    x_fin_le: float,
    c_fin_root: float,
    ux_fin: np.ndarray,
    *,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
    normal_z_pad: float = 0.0,
) -> np.ndarray:
    """Compute planar root Z anchor points penetrating 2-5 mm into the closed wing interior."""
    depth = float(anchor_depth_m)
    if not np.isfinite(depth) or not (MIN_FIN_ANCHOR_DEPTH_M <= depth <= MAX_FIN_ANCHOR_DEPTH_M):
        raise ValueError(
            f"anchor_depth_m doit être compris dans [{MIN_FIN_ANCHOR_DEPTH_M}, {MAX_FIN_ANCHOR_DEPTH_M}] m (reçu {anchor_depth_m!r})."
        )
    up_pts = sec_wing[: le_idx_wing + 1][::-1]
    lo_pts = sec_wing[le_idx_wing:]
    x0 = float(np.clip(x_fin_le, up_pts[0, 0], up_pts[-1, 0]))
    x1 = float(np.clip(x_fin_le + c_fin_root, up_pts[0, 0], up_pts[-1, 0]))

    z_ends = []
    for xc in (x0, x1):
        zu = float(np.interp(xc, up_pts[:, 0], up_pts[:, 2]))
        zl = float(np.interp(xc, lo_pts[:, 0], lo_pts[:, 2]))
        zmid = 0.5 * (zu + zl)
        z_ends.append(max(zu - (depth + float(normal_z_pad)), zmid))
    z_a0, z_a1 = z_ends
    return z_a0 + (z_a1 - z_a0) * np.asarray(ux_fin, dtype=float)


def _fin_side_entries(fins: FinConfig, half_span: float) -> list[tuple[float, float]]:
    """Return list of (side_sign, eta_abs) entries for single/central or symmetric twin fins."""
    if fins.is_single:
        return [(0.0, 0.0)]
    eta = float(fins.resolve_span_fraction(half_span))
    if eta == 0.0 and abs(float(fins.cant_deg)) < 1e-6:
        eta = min(1.0, max(1e-3 / max(half_span, 1e-3), 1e-4))
    return [(-1.0, eta), (1.0, eta)]


def _populate_occ_streamlined_pylon(
    gmsh_mod: Any,
    x_le: float,
    chord: float,
    z_start: float,
    z_end: float,
    *,
    airfoil_name: str = "naca0014",
    n_points: int = 24,
) -> list[tuple[int, int]]:
    """Build an OCC solid NACA-00xx support pylon connecting z_start to z_end at y=0."""
    af_pylon = enforce_minimum_te_thickness(asb.Airfoil(name=airfoil_name), 0.002)
    xy_p = np.asarray(af_pylon.coordinates, dtype=float)
    le_p = int(np.argmin(xy_p[:, 0]))
    z0, z1 = min(float(z_start), float(z_end)), max(float(z_start), float(z_end))
    pts0 = _fin_section_points_3d(xy_p, (float(x_le), 0.0, z0), float(chord), side=0.0, cant_deg=0.0, toe_in_deg=0.0)
    pts1 = _fin_section_points_3d(xy_p, (float(x_le), 0.0, z1), float(chord), side=0.0, cant_deg=0.0, toe_in_deg=0.0)
    w0 = _add_airfoil_wire_occ(gmsh_mod, pts0, le_p)
    w1 = _add_airfoil_wire_occ(gmsh_mod, pts1, le_p)
    vols = gmsh_mod.model.occ.addThruSections([w0, w1], makeSolid=True, makeRuled=True)
    return [(int(d), int(t)) for d, t in vols]


def _populate_occ_tail(
    gmsh_mod: Any,
    tail_cfg: TailConfig,
    x_te_root: float,
    wing_chord_root: float,
    root_airfoil: np.ndarray,
) -> list[tuple[int, int]]:
    """Construct solid OCC B-Rep volume for rear cone or boom-pod tail and optional pylon."""
    if not tail_cfg.enabled:
        return []
    length = float(tail_cfg.length_m)
    z_tail = float(tail_cfg.z_offset_m)
    ov = min(max(0.012, float(tail_cfg.root_overlap_m)), 0.35 * max(float(wing_chord_root), 0.05))
    r_root = 0.5 * float(tail_cfg.root_diameter_m)
    r_tip = 0.5 * float(tail_cfg.tip_diameter_m)

    if tail_cfg.afterbody is not None:
        occ = gmsh_mod.model.occ
        volumes = []
        for component, rings in enumerate(tail_cfg.afterbody.components()):
            if component == 0 and tail_cfg.afterbody.architecture != "twin_boom":
                # The leading collar sits inside the actual root airfoil. Use its
                # ordinates at the attachment chord, including local camber.
                fraction = max(0.1, 1 - 2 * ov / wing_chord_root)
                le = int(np.argmin(root_airfoil[:, 0]))
                upper, lower = root_airfoil[: le + 1][::-1], root_airfoil[le:]
                zu = wing_chord_root * np.interp(fraction, upper[:, 0], upper[:, 1])
                zl = wing_chord_root * np.interp(fraction, lower[:, 0], lower[:, 1])
                collar = rings[0].copy()
                collar[:, 0] = -2 * ov
                collar[:, 2] *= 0.8 * (zu - zl) / tail_cfg.afterbody.root_height_m
                collar[:, 2] += (zu + zl) / 2 - z_tail
                rings = np.concatenate(([collar], rings))

            elif component > 0 and np.allclose(rings[0, :, 0], 0):
                rings[0, :, 0] -= 2 * ov
            section_wires = []
            for ring in rings:
                pts = [occ.addPoint(x_te_root + x, y, z_tail + z) for x, y, z in ring]
                if component == 0:
                    curves = [occ.addSpline([*pts, pts[0]])]
                else:
                    # Split short boom and panel lofts at the four meridians.
                    curves = []
                    for indices in np.array_split(np.arange(len(pts)), 4):
                        tags = [pts[i] for i in indices]
                        curves.append(occ.addSpline([*tags, pts[(indices[-1] + 1) % len(pts)]]))
                section_wires.append(occ.addWire(curves))
            volumes.extend(
                occ.addThruSections(section_wires, makeSolid=True, makeRuled=False, maxDegree=3, continuity="C2")
            )
        return volumes
    if tail_cfg.style == "cone":
        # Avoid placing a loft section edge directly on the wing TE line x=x_te_root
        r_ov = max(r_root + (r_root - r_tip) * (ov / max(length, 1e-6)), 0.004)
        xs_full = np.array([float(x_te_root) - ov, float(x_te_root) + length], dtype=float)
        rs_full = np.array([r_ov, max(r_tip, 0.002)], dtype=float)
    else:
        u_pod = max(0.25, 1.0 - float(tail_cfg.pod_length_fraction))
        u_samples = np.unique(
            np.concatenate(
                [
                    np.linspace(0.06, 0.16, 4),
                    np.linspace(0.16, u_pod, 4),
                    np.linspace(u_pod, 1.0, 8),
                ]
            )
        )
        xs = float(x_te_root) + u_samples * length
        rs = tail_cfg.radius_profile(u_samples)
        xs_full = np.concatenate([[float(x_te_root) - ov], xs])
        rs_full = np.concatenate([[max(r_root, 0.004)], np.maximum(rs, 0.002)])
        rs_full[-1] = max(r_tip, 0.002)

    wires: list[int] = []
    for xk, rk in zip(xs_full, rs_full):
        ctag = gmsh_mod.model.occ.addCircle(float(xk), 0.0, z_tail, float(rk), zAxis=(1.0, 0.0, 0.0))
        wires.append(int(gmsh_mod.model.occ.addCurveLoop([ctag])))
    vols = list(gmsh_mod.model.occ.addThruSections(wires, makeSolid=True, makeRuled=True))

    if abs(z_tail) > 0.45 * r_root:
        pylon_chord = min(max(ov * 1.4, 0.06), 0.35 * max(float(wing_chord_root), 0.10))
        pylon_vols = _populate_occ_streamlined_pylon(
            gmsh_mod,
            float(x_te_root) - 0.65 * pylon_chord,
            pylon_chord,
            0.0,
            z_tail,
        )
        vols, _ = gmsh_mod.model.occ.fuse(vols, pylon_vols)
    return [(int(d), int(t)) for d, t in vols]


def _populate_occ_jet_nacelle(
    gmsh_mod: Any,
    jet_cfg: JetConfig,
    x_te_root: float,
    *,
    tail: TailConfig | None = None,
    wing_chord_root: float = 0.36,
) -> list[tuple[int, int]]:
    """Construct solid watertight OCC B-Rep nacelle shroud, nozzle cavities, inner cones, and pylon."""
    if not jet_cfg.enabled:
        return []
    tail_active = tail is not None and tail.enabled
    tail_ext = float(tail.length_m) if (tail is not None and tail.enabled) else 0.0
    tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0

    length = float(jet_cfg.nacelle_length_m)
    x_exhaust = float(x_te_root) + tail_ext + float(jet_cfg.x_offset_m)
    x_inlet = x_exhaust - length
    z_jet = tail_z + float(jet_cfg.z_offset_m)
    x_mid = 0.5 * (x_inlet + x_exhaust)

    r_in = 0.5 * float(jet_cfg.inlet_diameter_m)
    r_ex = 0.5 * float(jet_cfg.exhaust_diameter_m)
    r_outer_in = 1.12 * r_in
    r_outer_ex = 1.12 * r_ex
    r_outer_mid = max(r_outer_in, r_outer_ex) * 1.03

    shroud_xs = [
        x_inlet,
        x_inlet + 0.25 * length,
        x_inlet + 0.72 * length,
        x_exhaust,
    ]
    shroud_rs = [r_outer_in, r_outer_mid, r_outer_mid, r_outer_ex]
    wires = [
        int(gmsh_mod.model.occ.addCurveLoop([gmsh_mod.model.occ.addCircle(xk, 0.0, z_jet, rk, zAxis=(1.0, 0.0, 0.0))]))
        for xk, rk in zip(shroud_xs, shroud_rs)
    ]
    shroud_dt = list(gmsh_mod.model.occ.addThruSections(wires, makeSolid=True, makeRuled=True))

    # Carve intake and convergent exhaust cavities using strictly positive-dx cones
    in_depth = min(0.22 * length, 0.045)
    ex_depth = min(0.24 * length, 0.050)
    c_ex = gmsh_mod.model.occ.addCone(
        x_exhaust - ex_depth,
        0.0,
        z_jet,
        ex_depth + 0.002,
        0.0,
        0.0,
        0.68 * r_ex,
        r_ex,
    )
    if jet_cfg.integrated_edf:
        # External envelope only. No inlet cavity or floating internal parts.
        nacelle_dt, _ = gmsh_mod.model.occ.cut(shroud_dt, [(3, c_ex)])
    else:
        c_in = gmsh_mod.model.occ.addCone(
            x_inlet - 0.002,
            0.0,
            z_jet,
            in_depth + 0.002,
            0.0,
            0.0,
            r_in,
            0.74 * r_in,
        )
        cut_res, _ = gmsh_mod.model.occ.cut(shroud_dt, [(3, c_in), (3, c_ex)])

        # Add centered intake bullet and exhaust plug overlapped by >= 4 mm into solid core
        bullet_len = max(0.15 * length, 0.015)
        plug_len = max(0.17 * length, 0.015)
        c_bullet = gmsh_mod.model.occ.addCone(
            x_inlet + 0.02 * length,
            0.0,
            z_jet,
            bullet_len + 0.004,
            0.0,
            0.0,
            0.001,
            0.38 * r_in,
        )
        c_plug = gmsh_mod.model.occ.addCone(
            x_exhaust - plug_len - 0.004,
            0.0,
            z_jet,
            plug_len,
            0.0,
            0.0,
            0.40 * r_ex,
            0.002,
        )
        nacelle_dt, _ = gmsh_mod.model.occ.fuse(cut_res, [(3, c_bullet), (3, c_plug)])

    if abs(float(jet_cfg.thrust_tilt_deg)) > 1e-9:
        gmsh_mod.model.occ.rotate(
            nacelle_dt,
            x_mid,
            0.0,
            z_jet,
            0.0,
            1.0,
            0.0,
            float(np.radians(-float(jet_cfg.thrust_tilt_deg))),
        )

    # Ensure single connected manifold assembly via streamlined support pylon when offset from host centerline
    z_host = tail_z if (tail_active and x_exhaust > float(x_te_root)) else 0.0
    if abs(z_jet - z_host) > 0.003:
        x_attach_max = float(x_te_root) + tail_ext - 0.005 if tail_active else float(x_te_root) - 0.005
        x_p_start = min(
            max(x_inlet + 0.16 * length, float(x_te_root) - 0.50 * float(wing_chord_root)), x_attach_max - 0.03
        )
        x_p_end = min(x_exhaust - 0.16 * length, x_attach_max)
        pylon_chord = max(0.04, x_p_end - x_p_start)
        if x_p_end <= x_p_start + 0.02:
            x_p_start = float(x_te_root) + 0.5 * tail_ext - 0.5 * pylon_chord
        z_sign = 1.0 if z_jet >= z_host else -1.0
        z_lo = z_host - z_sign * 0.002
        z_hi = z_jet - z_sign * max(0.001, 0.35 * min(r_outer_in, r_outer_ex))
        pylon_dt = _populate_occ_streamlined_pylon(gmsh_mod, x_p_start, pylon_chord, z_lo, z_hi)
        nacelle_dt, _ = gmsh_mod.model.occ.fuse(nacelle_dt, pylon_dt)

    if jet_cfg.pair_spacing_m:
        left, right = jet_cfg.lateral_centers
        other = gmsh_mod.model.occ.copy(nacelle_dt)
        gmsh_mod.model.occ.translate(nacelle_dt, 0, left, 0)
        gmsh_mod.model.occ.translate(other, 0, right, 0)
        nacelle_dt.extend(other)
    return [(int(d), int(t)) for d, t in nacelle_dt]


def _populate_fused_occ_aircraft(
    gmsh_mod: Any,
    wing_design: WingDesign,
    thickness_ratio: float,
    *,
    winglets: WingletConfig | None,
    fins: FinConfig | None,
    tail: TailConfig | None = None,
    jet: JetConfig | None = None,
    dihedral_deg: float = 0.0,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 50,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
) -> tuple[list[tuple[int, int]], dict[str, Any]]:
    """Construct solid OCC volumes for wing, winglets, tail, jet nacelle, and fins and fuse them."""
    pf = planform(wing_design)
    coords = airfoil_coordinates(
        wing_design.camber,
        wing_design.reflex,
        thickness_ratio,
        n=int(n_airfoil_points),
    )
    af = enforce_minimum_te_thickness(asb.Airfoil(name="custom", coordinates=coords), minimum_te_thickness)
    af_xy = np.asarray(af.coordinates, dtype=float)
    le_idx_w = int(np.argmin(af_xy[:, 0]))

    y_full = np.concatenate([-pf.y[:0:-1], pf.y])
    x_full = np.concatenate([pf.x_le[:0:-1], pf.x_le])
    c_full = np.concatenate([pf.c[:0:-1], pf.c])
    twists = wing_design.twist_at(pf.y)
    tw_full = np.concatenate([twists[:0:-1], twists])
    z_full = np.abs(y_full) * float(np.tan(np.radians(dihedral_deg)))

    if tail is not None and tail.enabled and tail.afterbody is not None:
        # Recess the central trailing edge; keep the outer wing stations fixed.
        width = tail.afterbody.root_width_m
        c_full = c_full - tail.afterbody.notch_depth_m * np.exp(-((y_full / width) ** 2))
    wing_wires = [
        _add_airfoil_wire_occ(
            gmsh_mod,
            _wing_section_points_3d(body_section(af_xy, yk, wing_design.edf_spacing_m), xk, yk, zk, ck, tk),
            le_idx_w,
        )
        for xk, yk, zk, ck, tk in zip(x_full, y_full, z_full, c_full, tw_full)
    ]
    wing_vols = list(gmsh_mod.model.occ.addThruSections(wing_wires, makeSolid=True, makeRuled=True))
    tool_dimtags: list[tuple[int, int]] = []

    half_span = float(pf.span) / 2.0
    tan_dih = float(np.tan(np.radians(dihedral_deg)))
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    c_root = float(pf.c[0])

    if winglets is not None and winglets.enabled:
        wl_af = enforce_minimum_te_thickness(asb.Airfoil(name="naca0009"), minimum_te_thickness)
        wl_xy = np.asarray(wl_af.coordinates, dtype=float)
        le_idx_wl = int(np.argmin(wl_xy[:, 0]))
        cant_wl = float(np.radians(winglets.cant_angle_deg))
        dy_wl = float(winglets.height_m) / float(np.tan(cant_wl))
        tip_c = float(pf.c[-1])
        tip_x = float(pf.x_le[-1])
        tip_tw = float(wing_design.twists[-1])
        y_overlap = half_span
        for side in (-1.0, 1.0):
            pts_r = _wing_section_points_3d(af_xy, tip_x, side * y_overlap, y_overlap * tan_dih, tip_c, tip_tw)
            pts_t = _wing_section_points_3d(
                wl_xy,
                tip_x,
                side * (half_span + dy_wl),
                half_span * tan_dih + float(winglets.height_m),
                tip_c * float(winglets.taper_ratio),
                float(winglets.toe_in_deg),
                roll_rad=side * cant_wl,
            )
            w_r = _add_airfoil_wire_occ(gmsh_mod, pts_r, le_idx_w)
            w_t = _add_airfoil_wire_occ(gmsh_mod, pts_t, le_idx_wl)
            tool_dimtags.extend(gmsh_mod.model.occ.addThruSections([w_r, w_t], makeSolid=True, makeRuled=True))

    tail_active = tail is not None and tail.enabled
    if tail_active and tail is not None:
        tool_dimtags.extend(_populate_occ_tail(gmsh_mod, tail, x_te_root, c_root, af_xy))

    if jet is not None and jet.enabled:
        tool_dimtags.extend(
            _populate_occ_jet_nacelle(
                gmsh_mod,
                jet,
                x_te_root,
                tail=tail if tail_active else None,
                wing_chord_root=c_root,
            )
        )

    z_extrados_max = float("-inf")
    if fins is not None and fins.enabled:
        fin_af = enforce_minimum_te_thickness(
            asb.Airfoil(name=fins.airfoil_name.lower()),
            minimum_te_thickness,
        )
        fin_xy = np.asarray(fin_af.coordinates, dtype=float)
        le_idx_f = int(np.argmin(fin_xy[:, 0]))
        fin_half_thick_m = float(np.max(np.abs(fin_xy[:, 1]))) * float(fins.root_chord_m)
        mount_on_tail = bool(tail_active and tail is not None and tail.mount_fins_on_tail and fins.is_single)

        for side, eta_abs in _fin_side_entries(fins, half_span):
            y_abs = eta_abs * half_span
            y_pos = side * y_abs
            x_w_le = float(np.interp(y_abs, pf.y, pf.x_le))
            c_w = float(np.interp(y_abs, pf.y, pf.c))
            tw_w = float(wing_design.twist_at(y_abs))
            z_w_le = y_abs * tan_dih
            sec_w = _wing_section_points_3d(af_xy, x_w_le, y_pos, z_w_le, c_w, tw_w)

            c_fin_root = float(fins.root_chord_m)
            c_fin_tip = float(fins.resolved_tip_chord_m)
            cant_deg_eff = 0.0 if side == 0.0 else float(fins.cant_deg)
            toe_deg_eff = 0.0 if side == 0.0 else float(fins.toe_in_deg)
            cant_rad = float(np.radians(cant_deg_eff))

            if mount_on_tail and tail is not None:
                x_fin_le = x_te_root + float(tail.length_m) - c_fin_root
                x_pts = x_fin_le + fin_xy[:, 0] * c_fin_root
                u_tail = np.clip((x_pts - x_te_root) / max(float(tail.length_m), 1e-6), 0.0, 1.0)
                r_tail_u = tail.radius_profile(u_tail)
                z_tail_top = float(tail.z_offset_m) + r_tail_u
                z_anchor = z_tail_top - np.minimum(float(anchor_depth_m), 0.45 * np.maximum(r_tail_u, 1e-3))
                z_extrados = float(np.max(z_tail_top))
            else:
                z_extrados = float(np.max(sec_w[:, 2]))
                x_fin_le = x_w_le + float(fins.x_offset_fraction) * c_w
                normal_z_pad = fin_half_thick_m * abs(float(np.sin(cant_rad)))
                z_anchor = _compute_fin_anchor_z_profile(
                    sec_w,
                    le_idx_w,
                    x_fin_le,
                    c_fin_root,
                    fin_xy[:, 0],
                    anchor_depth_m=anchor_depth_m,
                    normal_z_pad=normal_z_pad,
                )

            z_extrados_max = max(z_extrados_max, z_extrados)
            pts_fin_root = _fin_section_points_3d(
                fin_xy,
                (x_fin_le, y_pos, 0.0),
                c_fin_root,
                side=side,
                cant_deg=cant_deg_eff,
                toe_in_deg=toe_deg_eff,
                z_chord_offset=z_anchor,
            )

            dx_sw = float(fins.height_m) * float(np.tan(np.radians(fins.sweep_deg)))
            dy_tip = 0.0 if side == 0.0 else side * float(fins.height_m) * float(np.sin(cant_rad))
            dz_tip = float(fins.height_m) * float(np.cos(cant_rad))
            pts_fin_tip = _fin_section_points_3d(
                fin_xy,
                (x_fin_le + dx_sw, y_pos + dy_tip, z_extrados + dz_tip),
                c_fin_tip,
                side=side,
                cant_deg=cant_deg_eff,
                toe_in_deg=toe_deg_eff,
            )
            w_fr = _add_airfoil_wire_occ(gmsh_mod, pts_fin_root, le_idx_f)
            w_ft = _add_airfoil_wire_occ(gmsh_mod, pts_fin_tip, le_idx_f)
            tool_dimtags.extend(gmsh_mod.model.occ.addThruSections([w_fr, w_ft], makeSolid=True, makeRuled=True))

    if tool_dimtags:
        fused_dimtags, _ = gmsh_mod.model.occ.fuse(wing_vols, tool_dimtags)
    else:
        fused_dimtags = wing_vols
    meta = {
        "planform": pf,
        "z_extrados_max": z_extrados_max,
        "half_span": half_span,
    }
    return [(int(d), int(t)) for d, t in fused_dimtags], meta


def build_single_fin_mesh(
    fin_config: FinConfig | Mapping[str, Any],
    y_pos: float,
    wing_geom: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    tail: TailConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float = 0.0,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 45,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
    mesh_size_min: float = 0.0025,
    mesh_size_max: float = 0.025,
) -> pv.PolyData:
    """Build a standalone watertight PolyData surface mesh for a single vertical fin anchored into the wing."""
    fin_cfg = _resolve_fin_config(fin_config)
    if fin_cfg is None:
        raise ValueError("fin_config ne peut pas être None.")
    tail_cfg = _extract_tail_from_design(wing_geom, tail)
    wing_design, thickness_ratio, _, resolved_dihedral = _normalize_design_inputs(
        wing_geom,
        mission=mission,
        param_mode=param_mode,
        dihedral_deg=dihedral_deg,
    )
    pf = planform(wing_design)
    coords = airfoil_coordinates(wing_design.camber, wing_design.reflex, thickness_ratio, n=int(n_airfoil_points))
    af = enforce_minimum_te_thickness(asb.Airfoil(name="custom", coordinates=coords), minimum_te_thickness)
    af_xy = np.asarray(af.coordinates, dtype=float)
    le_idx_w = int(np.argmin(af_xy[:, 0]))

    fin_af = enforce_minimum_te_thickness(asb.Airfoil(name=fin_cfg.airfoil_name.lower()), minimum_te_thickness)
    fin_xy = np.asarray(fin_af.coordinates, dtype=float)
    le_idx_f = int(np.argmin(fin_xy[:, 0]))

    y_val = float(y_pos)
    y_abs = min(abs(y_val), float(pf.span) / 2.0)
    side = 0.0 if abs(y_val) < 1e-9 else (1.0 if y_val > 0.0 else -1.0)
    x_w_le = float(np.interp(y_abs, pf.y, pf.x_le))
    c_w = float(np.interp(y_abs, pf.y, pf.c))
    tw_w = float(wing_design.twist_at(y_abs))
    z_w_le = y_abs * float(np.tan(np.radians(resolved_dihedral)))
    sec_w = _wing_section_points_3d(af_xy, x_w_le, y_val, z_w_le, c_w, tw_w)

    c_fin_root = float(fin_cfg.root_chord_m)
    c_fin_tip = float(fin_cfg.resolved_tip_chord_m)
    cant_deg_eff = 0.0 if side == 0.0 else float(fin_cfg.cant_deg)
    toe_deg_eff = 0.0 if side == 0.0 else float(fin_cfg.toe_in_deg)
    cant_rad = float(np.radians(cant_deg_eff))
    fin_half_thick = float(np.max(np.abs(fin_xy[:, 1]))) * c_fin_root

    mount_on_tail = bool(
        tail_cfg is not None and tail_cfg.enabled and tail_cfg.mount_fins_on_tail and fin_cfg.is_single and side == 0.0
    )
    if mount_on_tail and tail_cfg is not None:
        x_te_root = float(pf.x_le[0]) + float(pf.c[0])
        x_fin_le = x_te_root + float(tail_cfg.length_m) - c_fin_root
        u_tail = np.clip(
            (x_fin_le + fin_xy[:, 0] * c_fin_root - x_te_root) / max(float(tail_cfg.length_m), 1e-6), 0.0, 1.0
        )
        r_tail_u = tail_cfg.radius_profile(u_tail)
        z_tail_top = float(tail_cfg.z_offset_m) + r_tail_u
        z_anchor = z_tail_top - np.minimum(float(anchor_depth_m), 0.45 * np.maximum(r_tail_u, 1e-3))
        z_extrados = float(np.max(z_tail_top))
    else:
        z_extrados = float(np.max(sec_w[:, 2]))
        x_fin_le = x_w_le + float(fin_cfg.x_offset_fraction) * c_w
        z_anchor = _compute_fin_anchor_z_profile(
            sec_w,
            le_idx_w,
            x_fin_le,
            c_fin_root,
            fin_xy[:, 0],
            anchor_depth_m=anchor_depth_m,
            normal_z_pad=fin_half_thick * abs(float(np.sin(cant_rad))),
        )
    pts_root = _fin_section_points_3d(
        fin_xy,
        (x_fin_le, y_val, 0.0),
        c_fin_root,
        side=side,
        cant_deg=cant_deg_eff,
        toe_in_deg=toe_deg_eff,
        z_chord_offset=z_anchor,
    )
    dx_sw = float(fin_cfg.height_m) * float(np.tan(np.radians(fin_cfg.sweep_deg)))
    dy_tip = 0.0 if side == 0.0 else side * float(fin_cfg.height_m) * float(np.sin(cant_rad))
    dz_tip = float(fin_cfg.height_m) * float(np.cos(cant_rad))
    pts_tip = _fin_section_points_3d(
        fin_xy,
        (x_fin_le + dx_sw, y_val + dy_tip, z_extrados + dz_tip),
        c_fin_tip,
        side=side,
        cant_deg=cant_deg_eff,
        toe_in_deg=toe_deg_eff,
    )

    if not _is_main_thread():
        with tempfile.TemporaryDirectory() as tmpdir:
            stl_tmp = Path(tmpdir) / "fin.stl"
            _run_gmsh_subprocess_job(
                {
                    "task": "single_fin",
                    "fin_cfg": asdict(fin_cfg),
                    "tail_cfg": asdict(tail_cfg) if tail_cfg is not None else None,
                    "y_pos": float(y_pos),
                    "wing_design": _wing_design_to_dict(wing_design),
                    "thickness_ratio": float(thickness_ratio),
                    "dihedral_deg": float(resolved_dihedral),
                    "minimum_te_thickness": float(minimum_te_thickness),
                    "n_airfoil_points": int(n_airfoil_points),
                    "anchor_depth_m": float(anchor_depth_m),
                    "mesh_size_min": float(mesh_size_min),
                    "mesh_size_max": float(mesh_size_max),
                    "stl_out": str(stl_tmp),
                }
            )
            mesh = _read_polydata_clean(stl_tmp)
    else:
        with _gmsh_session("droneopt_single_fin") as gmsh:
            w_r = _add_airfoil_wire_occ(gmsh, pts_root, le_idx_f)
            w_t = _add_airfoil_wire_occ(gmsh, pts_tip, le_idx_f)
            gmsh.model.occ.addThruSections([w_r, w_t], makeSolid=True, makeRuled=True)
            gmsh.model.occ.synchronize()
            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
            gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
            gmsh.model.mesh.generate(2)
            with tempfile.TemporaryDirectory() as tmpdir:
                stl_tmp = Path(tmpdir) / "fin.stl"
                gmsh.write(str(stl_tmp))
                mesh = _read_polydata_clean(stl_tmp)

    if not mesh.is_all_triangles:
        mesh = cast(pv.PolyData, mesh.triangulate().clean(tolerance=1e-7, absolute=True))
    return cast(
        pv.PolyData,
        mesh.compute_normals(
            cell_normals=True,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            split_vertices=False,
        ),
    )


def _fused_mesh_cache_key(
    wing_design: WingDesign,
    thickness_ratio: float,
    winglets: WingletConfig | None,
    fins: FinConfig | None,
    tail: TailConfig | None,
    jet: JetConfig | None,
    dihedral_deg: float,
    min_te: float,
    n_airfoil_points: int,
    anchor_depth_m: float,
    mesh_size_min: float,
    mesh_size_max: float,
) -> str:
    """Build a deterministic JSON cache key for fused 3D wing+tail+jet+fin PolyData meshes."""
    payload = {
        "span": float(wing_design.span),
        "chords": [float(v) for v in wing_design.chords],
        "sweeps": [float(v) for v in wing_design.sweeps],
        "eta": None if wing_design.eta is None else wing_design.eta.tolist(),
        "edf_spacing_m": wing_design.edf_spacing_m,
        "twists": [float(v) for v in wing_design.twists],
        "camber": float(wing_design.camber),
        "reflex": float(wing_design.reflex),
        "thickness_ratio": float(thickness_ratio),
        "winglets": asdict(winglets) if winglets is not None else None,
        "fins": asdict(fins) if fins is not None else None,
        "tail": asdict(tail) if tail is not None else None,
        "jet": asdict(jet) if jet is not None else None,
        "dihedral_deg": float(dihedral_deg),
        "min_te": float(min_te),
        "n_airfoil_points": int(n_airfoil_points),
        "anchor_depth_m": float(anchor_depth_m),
        "mesh_size_min": float(mesh_size_min),
        "mesh_size_max": float(mesh_size_max),
    }
    return json.dumps(payload, sort_keys=True)


def build_airplane_3d_with_fins(
    wing_geom: Any,
    fin_config: FinConfig | Mapping[str, Any] | None,
    output_stl_path: str | Path | None = None,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 60,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
    mesh_size_min: float = 0.0025,
    mesh_size_max: float = 0.025,
    binary: bool = True,
) -> pv.PolyData:
    """Build a watertight 3D fused surface mesh (wing, winglets, fins, tail, jet nacelle) and save STL."""
    fin_cfg = _extract_fins_from_design(wing_geom, fin_config)
    tail_cfg = _extract_tail_from_design(wing_geom, tail)
    jet_cfg = _extract_jet_from_design(wing_geom, jet)
    has_fin = fin_cfg is not None and fin_cfg.enabled
    has_tail = tail_cfg is not None and tail_cfg.enabled
    has_jet = jet_cfg is not None and jet_cfg.enabled

    if not (has_fin or has_tail or has_jet):
        wing_mesh = build_wing_mesh(
            wing_geom,
            mission=mission,
            param_mode=param_mode,
            winglets=winglets,
            dihedral_deg=dihedral_deg,
            minimum_airfoil_TE_thickness=minimum_te_thickness,
            n_airfoil_points=n_airfoil_points,
        )
        if output_stl_path is not None:
            out_p = Path(output_stl_path)
            out_p.parent.mkdir(parents=True, exist_ok=True)
            wing_mesh.save(str(out_p), binary=binary)
        return wing_mesh

    min_te = _validate_finite_non_negative(minimum_te_thickness, "minimum_te_thickness")
    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        wing_geom,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
    )

    cache_key = _fused_mesh_cache_key(
        wing_design,
        thickness_ratio,
        resolved_winglets,
        fin_cfg if has_fin else None,
        tail_cfg if has_tail else None,
        jet_cfg if has_jet else None,
        resolved_dihedral,
        min_te,
        int(n_airfoil_points),
        float(anchor_depth_m),
        float(mesh_size_min),
        float(mesh_size_max),
    )
    with _FUSED_MESH_CACHE_LOCK:
        cached = _FUSED_MESH_CACHE.get(cache_key)
        if cached is not None:
            _FUSED_MESH_CACHE.move_to_end(cache_key)
            mesh = cached.copy(deep=True)
        else:
            mesh = None

    if mesh is None:
        if not _is_main_thread():
            with tempfile.TemporaryDirectory() as tmpdir:
                stl_tmp = Path(tmpdir) / "fused_aircraft.stl"
                _run_gmsh_subprocess_job(
                    {
                        "task": "fused_aircraft",
                        "wing_design": _wing_design_to_dict(wing_design),
                        "thickness_ratio": float(thickness_ratio),
                        "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
                        "fin_cfg": asdict(fin_cfg) if has_fin and fin_cfg is not None else None,
                        "tail_cfg": asdict(tail_cfg) if has_tail and tail_cfg is not None else None,
                        "jet_cfg": asdict(jet_cfg) if has_jet and jet_cfg is not None else None,
                        "dihedral_deg": float(resolved_dihedral),
                        "minimum_te_thickness": float(min_te),
                        "n_airfoil_points": int(n_airfoil_points),
                        "anchor_depth_m": float(anchor_depth_m),
                        "mesh_size_min": float(mesh_size_min),
                        "mesh_size_max": float(mesh_size_max),
                        "stl_out": str(stl_tmp),
                    }
                )
                mesh = _read_polydata_clean(stl_tmp)
        else:
            with _gmsh_session("droneopt_wing_with_fins") as gmsh:
                _populate_fused_occ_aircraft(
                    gmsh,
                    wing_design,
                    thickness_ratio,
                    winglets=resolved_winglets,
                    fins=fin_cfg if has_fin else None,
                    tail=tail_cfg if has_tail else None,
                    jet=jet_cfg if has_jet else None,
                    dihedral_deg=resolved_dihedral,
                    minimum_te_thickness=min_te,
                    n_airfoil_points=int(n_airfoil_points),
                    anchor_depth_m=anchor_depth_m,
                )
                gmsh.model.occ.synchronize()
                gmsh.option.setNumber("Mesh.ElementOrder", 1)
                gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
                gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 12)
                gmsh.model.mesh.generate(2)
                with tempfile.TemporaryDirectory() as tmpdir:
                    stl_tmp = Path(tmpdir) / "fused_aircraft.stl"
                    gmsh.write(str(stl_tmp))
                    mesh = _read_polydata_clean(stl_tmp)

        if not mesh.is_all_triangles:
            mesh = cast(pv.PolyData, mesh.triangulate().clean(tolerance=1e-7, absolute=True))
        mesh = mesh.compute_normals(
            cell_normals=True,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            split_vertices=False,
        )
        with _FUSED_MESH_CACHE_LOCK:
            _FUSED_MESH_CACHE[cache_key] = mesh.copy(deep=True)
            _FUSED_MESH_CACHE.move_to_end(cache_key)
            while len(_FUSED_MESH_CACHE) > _FUSED_MESH_CACHE_MAX:
                _FUSED_MESH_CACHE.popitem(last=False)

    if output_stl_path is not None:
        out_p = Path(output_stl_path)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(str(out_p), binary=binary)
    return mesh


def naca4412_modified_coordinates(n_points: int = 40, te_thickness: float = 0.018) -> np.ndarray:
    """Return modified NACA 4412 coordinates ordered upper-TE -> LE -> lower-TE."""
    n_pts = int(n_points)
    if n_pts < 6:
        raise ValueError(f"n_points doit être >= 6 (reçu {n_points!r}).")
    te = _validate_finite_non_negative(te_thickness, "te_thickness")
    beta = np.linspace(0.0, np.pi, n_pts)
    x = 0.5 * (1.0 - np.cos(beta))
    m, p, t = 0.04, 0.40, 0.12
    yc = np.where(
        x < p,
        (m / (p**2)) * (2.0 * p * x - x**2),
        (m / ((1.0 - p) ** 2)) * ((1.0 - 2.0 * p) + 2.0 * p * x - x**2),
    )
    dyc = np.where(
        x < p,
        (2.0 * m / (p**2)) * (p - x),
        (2.0 * m / ((1.0 - p) ** 2)) * (p - x),
    )
    yt = 5.0 * t * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4) + 0.5 * te * x
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    return np.column_stack([np.concatenate([xu[::-1], xl[1:]]), np.concatenate([yu[::-1], yl[1:]])])


def propeller_blade_chord(r_m: float, prop_cfg: PropellerConfig) -> float:
    """Return truncated-ellipse blade chord c(r) from hub radius to blade tip."""
    r_tip = 0.5 * float(prop_cfg.diameter_m)
    r_hub = 0.5 * float(prop_cfg.hub_diameter_m)
    xi = float(np.clip((float(r_m) - r_hub) / max(r_tip - r_hub, 1e-6), 0.0, 1.0))
    xi_eff = 0.985 * xi
    c_max = 0.13 * float(prop_cfg.diameter_m)
    return float(max(0.004, c_max * float(np.sqrt(max(0.0, 1.0 - 0.88 * (2.0 * xi_eff - 1.0) ** 2)))))


def propeller_blade_pitch_rad(r_m: float, prop_cfg: PropellerConfig) -> float:
    """Return constant-pitch aerodynamic blade twist angle beta(r) = arctan(pitch / (2*pi*r))."""
    return float(np.arctan(float(prop_cfg.pitch_m) / (2.0 * np.pi * max(float(r_m), 1e-4))))


def _build_revolved_polydata(
    xs: np.ndarray,
    rs: np.ndarray,
    z_center: float,
    *,
    n_theta: int = 36,
) -> pv.PolyData:
    """Build a watertight 2-manifold closed surface-of-revolution PolyData around axis y=0, z=z_center."""
    xs_arr = np.asarray(xs, dtype=float)
    rs_arr = np.asarray(rs, dtype=float)
    if len(xs_arr) < 2 or len(xs_arr) != len(rs_arr):
        raise ValueError("xs et rs doivent contenir au moins 2 points de même longueur.")

    # Separate interior rings (r > 0) from front/back axis apex coordinates to guarantee a closed manifold
    x_front = float(xs_arr[0])
    x_back = float(xs_arr[-1])
    keep = rs_arr > 1e-6
    xs_ring = xs_arr[keep]
    rs_ring = np.maximum(rs_arr[keep], 1e-4)
    if len(xs_ring) == 0:
        return pv.PolyData()

    thetas = np.linspace(0.0, 2.0 * np.pi, int(n_theta), endpoint=False)
    cos_t = np.cos(thetas)
    sin_t = np.sin(thetas)

    pts_list: list[np.ndarray] = [np.array([[x_front, 0.0, float(z_center)]], dtype=float)]
    for xk, rk in zip(xs_ring, rs_ring):
        ring = np.column_stack(
            [
                np.full(int(n_theta), float(xk), dtype=float),
                float(rk) * cos_t,
                float(z_center) + float(rk) * sin_t,
            ]
        )
        pts_list.append(ring)
    pts_list.append(np.array([[x_back, 0.0, float(z_center)]], dtype=float))
    pts = np.vstack(pts_list)

    n_rings = len(xs_ring)
    back_pole_idx = 1 + n_rings * int(n_theta)
    faces: list[int] = []
    # Front cap triangles
    for j in range(int(n_theta)):
        jn = (j + 1) % int(n_theta)
        faces.extend([3, 0, 1 + jn, 1 + j])
    # Side quads split cleanly into triangles
    for i in range(n_rings - 1):
        off0 = 1 + i * int(n_theta)
        off1 = 1 + (i + 1) * int(n_theta)
        for j in range(int(n_theta)):
            jn = (j + 1) % int(n_theta)
            p00, p01 = off0 + j, off0 + jn
            p10, p11 = off1 + j, off1 + jn
            faces.extend([3, p00, p01, p11, 3, p00, p11, p10])
    # Back cap triangles
    last_off = 1 + (n_rings - 1) * int(n_theta)
    for j in range(int(n_theta)):
        jn = (j + 1) % int(n_theta)
        faces.extend([3, back_pole_idx, last_off + j, last_off + jn])

    mesh = pv.PolyData(pts, faces).clean(tolerance=1e-9, absolute=True)
    if not mesh.is_all_triangles:
        mesh = mesh.triangulate()
    return cast(
        pv.PolyData,
        mesh.compute_normals(
            cell_normals=True,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            split_vertices=False,
        ),
    )


def build_tail_preview_mesh(
    tail_cfg: TailConfig | Mapping[str, Any],
    x_te_root: float = 0.36,
    *,
    n_theta: int = 32,
) -> pv.PolyData:
    """Build a lightweight watertight 3D PolyData mesh for TailConfig cone or boom-pod geometry."""
    cfg = _resolve_tail_config(tail_cfg)
    if cfg is None:
        raise ValueError("tail_cfg ne peut pas être None.")
    if not cfg.enabled:
        return pv.PolyData()

    if cfg.afterbody is not None:
        return cast(pv.PolyData, pv.merge(list(build_afterbody_preview_parts(cfg, x_te_root).values())))
    u = np.linspace(0.0, 1.0, 36 if cfg.style == "boom_pod" else 10)
    xs = float(x_te_root) + u * float(cfg.length_m)
    rs = cfg.radius_profile(u)
    return _build_revolved_polydata(xs, rs, float(cfg.z_offset_m), n_theta=int(n_theta))


def build_afterbody_preview_parts(cfg: TailConfig, x_te_root: float) -> dict[str, pv.PolyData]:
    """Build separate capped preview surfaces for the fairing, booms and empennage."""
    advanced = cfg.afterbody
    if not cfg.enabled or advanced is None:
        return {}
    boom_count = {"single_boom": 1, "twin_boom": 2}.get(advanced.architecture, 0)
    groups: dict[str, list[pv.PolyData]] = {}
    for index, rings in enumerate(advanced.components()):
        key = "tail_cone" if index == 0 else "tail_booms" if index <= boom_count else "tail_empennage"
        if advanced.architecture == "twin_boom" and index > 0:
            # Keep cap normals local to the ends, even for long spars.
            rings = np.concatenate(
                [np.linspace(a, b, 5, endpoint=False) for a, b in itertools.pairwise(rings)] + [rings[-1:]]
            )
        count, size, _ = rings.shape
        faces = []
        for station in range(count - 1):
            for point in range(size):
                next_point = (point + 1) % size
                faces.extend(
                    [
                        4,
                        station * size + point,
                        station * size + next_point,
                        (station + 1) * size + next_point,
                        (station + 1) * size + point,
                    ]
                )
        faces.extend([size, *reversed(range(size)), size, *range((count - 1) * size, count * size)])
        points = rings.reshape(-1, 3) + np.array([x_te_root, 0, cfg.z_offset_m])
        groups.setdefault(key, []).append(pv.PolyData(points, faces).triangulate())
    return {key: pv.merge(meshes) for key, meshes in groups.items()}


def build_jet_preview_mesh(
    jet_cfg: JetConfig | Mapping[str, Any],
    x_te_root: float = 0.36,
    *,
    tail: TailConfig | Mapping[str, Any] | None = None,
    n_theta: int = 36,
) -> pv.PolyData:
    """Build a lightweight watertight 3D PolyData mesh for JetConfig nacelle (intake, nozzle, inner plug)."""
    cfg = _resolve_jet_config(jet_cfg)
    if cfg is None:
        raise ValueError("jet_cfg ne peut pas être None.")
    if not cfg.enabled:
        return pv.PolyData()

    tail_cfg = _resolve_tail_config(tail)
    tail_ext = float(tail_cfg.length_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0
    tail_z = float(tail_cfg.z_offset_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0

    length = float(cfg.nacelle_length_m)
    x_exhaust = float(x_te_root) + tail_ext + float(cfg.x_offset_m)
    x_inlet = x_exhaust - length
    z_jet = tail_z + float(cfg.z_offset_m)
    x_mid = 0.5 * (x_inlet + x_exhaust)

    r_in = 0.5 * float(cfg.inlet_diameter_m)
    r_ex = 0.5 * float(cfg.exhaust_diameter_m)
    r_outer_in = 1.12 * r_in
    r_outer_ex = 1.12 * r_ex
    r_outer_mid = 1.03 * max(r_outer_in, r_outer_ex)

    xs = np.array(
        [
            x_inlet + 0.02 * length,  # Front bullet apex
            x_inlet + 0.16 * length,  # Bullet shoulder
            x_inlet + 0.18 * length,  # Intake cavity base
            x_inlet,  # Intake inner lip
            x_inlet,  # Intake outer lip
            x_inlet + 0.25 * length,  # Outer barrel forward
            x_inlet + 0.72 * length,  # Outer barrel aft
            x_exhaust,  # Nozzle outer lip
            x_exhaust,  # Nozzle inner lip
            x_exhaust - 0.18 * length,  # Nozzle cavity base
            x_exhaust - 0.16 * length,  # Exhaust plug base
            x_exhaust - 0.01 * length,  # Exhaust plug apex
        ],
        dtype=float,
    )
    rs = np.array(
        [
            0.0,
            0.36 * r_in,
            0.72 * r_in,
            r_in,
            r_outer_in,
            r_outer_mid,
            r_outer_mid,
            r_outer_ex,
            r_ex,
            0.66 * r_ex,
            0.38 * r_ex,
            0.0,
        ],
        dtype=float,
    )
    if cfg.integrated_edf:
        # Match the closed front and recessed rear of the CAD envelope.
        xs = np.r_[x_inlet, xs[4:9], x_exhaust - min(0.24 * length, 0.050), x_exhaust - min(0.24 * length, 0.050)]
        rs = np.r_[0.0, rs[4:9], 0.68 * r_ex, 0.0]
    mesh = _build_revolved_polydata(xs, rs, z_jet, n_theta=int(n_theta))
    if abs(float(cfg.thrust_tilt_deg)) > 1e-9:
        mesh = mesh.rotate_y(
            -float(cfg.thrust_tilt_deg),
            point=(x_mid, 0.0, z_jet),
            inplace=False,
        )
    if cfg.pair_spacing_m:
        left, right = cfg.lateral_centers
        mesh = mesh.translate((0, left, 0), inplace=False).merge(mesh.translate((0, right, 0), inplace=False))
    return mesh


def _propeller_mesh_cache_key(
    prop_cfg: PropellerConfig,
    x_te_root: float,
    mesh_size_min: float,
    mesh_size_max: float,
    n_radial_stations: int,
    n_airfoil_points: int,
    tail: TailConfig | None = None,
) -> str:
    """Build deterministic cache key for propeller 3D surface PolyData."""
    return json.dumps(
        {
            "prop": asdict(prop_cfg),
            "tail": asdict(tail) if tail is not None else None,
            "x_te_root": float(x_te_root),
            "mesh_size_min": float(mesh_size_min),
            "mesh_size_max": float(mesh_size_max),
            "n_radial_stations": int(n_radial_stations),
            "n_airfoil_points": int(n_airfoil_points),
        },
        sort_keys=True,
    )


def _populate_occ_propeller_assembly(
    gmsh_mod: Any,
    prop_cfg: PropellerConfig,
    x_te_root: float = 0.0,
    *,
    tail: TailConfig | None = None,
    n_radial_stations: int = 8,
    n_airfoil_points: int = 40,
    include_blades: bool = True,
) -> list[tuple[int, int]]:
    """Construct solid OCC B-Rep volumes for hub, ellipsoidal spinner, and N twisted blades."""
    d_prop = float(prop_cfg.diameter_m)
    r_tip = 0.5 * d_prop
    r_hub = 0.5 * float(prop_cfg.hub_diameter_m)
    l_spin = float(prop_cfg.spinner_length_m)
    tail_ext = float(tail.length_m) if (tail is not None and tail.enabled) else 0.0
    tail_z = float(tail.z_offset_m) if (tail is not None and tail.enabled) else 0.0
    x_prop = float(x_te_root) + tail_ext + float(prop_cfg.x_clearance_m)
    z_off = tail_z + float(prop_cfg.z_offset_m)
    n_blades = int(prop_cfg.num_blades)

    x_hub0, x_base = prop_cfg.hub_extent(x_prop, tail)
    l_hub = x_base - x_hub0

    cyl = gmsh_mod.model.occ.addCylinder(x_hub0, 0.0, z_off, l_hub, 0.0, 0.0, r_hub)
    if l_spin > 1e-6:
        sph = gmsh_mod.model.occ.addSphere(x_base - 0.002, 0.0, z_off, r_hub)
        cut_box = gmsh_mod.model.occ.addBox(
            x_base - 2.0 * r_hub - 0.01,
            -2.0 * r_hub,
            z_off - 2.0 * r_hub,
            2.0 * r_hub + 0.01,
            4.0 * r_hub,
            4.0 * r_hub,
        )
        hemi_dt, _ = gmsh_mod.model.occ.cut([(3, sph)], [(3, cut_box)])
        gmsh_mod.model.occ.dilate(hemi_dt, x_base, 0.0, z_off, l_spin / r_hub, 1.0, 1.0)
        hub_dt, _ = gmsh_mod.model.occ.fuse([(3, cyl)], hemi_dt)
    else:
        hub_dt = [(3, cyl)]

    af = naca4412_modified_coordinates(n_points=int(n_airfoil_points), te_thickness=0.018)
    le_idx = int(np.argmin(af[:, 0]))
    r_root = max(0.35 * r_hub, r_hub - 0.004)
    r_stations = np.linspace(r_root, r_tip, max(4, int(n_radial_stations)))

    def _blade_section_points(r_val: float, theta_rad: float) -> np.ndarray:
        chord = propeller_blade_chord(r_val, prop_cfg)
        beta = propeller_blade_pitch_rad(r_val, prop_cfg)
        er = np.array([0.0, float(np.cos(theta_rad)), float(np.sin(theta_rad))], dtype=float)
        et = np.array([0.0, -float(np.sin(theta_rad)), float(np.cos(theta_rad))], dtype=float)
        ex = np.array([1.0, 0.0, 0.0], dtype=float)
        ec = float(np.sin(beta)) * ex - float(np.cos(beta)) * et
        en = -float(np.cos(beta)) * ex - float(np.sin(beta)) * et
        p_qc = np.array([x_prop, 0.0, z_off], dtype=float) + float(r_val) * er
        return p_qc[None, :] + np.outer((af[:, 0] - 0.25) * chord, ec) + np.outer(af[:, 1] * chord, en)

    # Calibrate outer station radius so the maximum tip envelope matches diameter_m / 2
    pts_tip0 = _blade_section_points(r_tip, 0.0)
    rho_tip0 = float(np.max(np.hypot(pts_tip0[:, 1], pts_tip0[:, 2] - z_off)))
    r_tip_calibrated = max(r_root + 1e-3, r_tip - (rho_tip0 - r_tip))

    blade_dts: list[tuple[int, int]] = []
    if include_blades:
        for k in range(n_blades):
            theta_k = float(np.radians(k * (360.0 / n_blades)))
            wires: list[int] = []
            for idx_s, r_s in enumerate(r_stations):
                r_eff = r_tip_calibrated if idx_s == len(r_stations) - 1 else float(r_s)
                pts = _blade_section_points(r_eff, theta_k)
                wires.append(_add_airfoil_wire_occ(gmsh_mod, pts, le_idx))
            blade_dts.extend(gmsh_mod.model.occ.addThruSections(wires, makeSolid=True, makeRuled=False))
        fused_dt, _ = gmsh_mod.model.occ.fuse(hub_dt, blade_dts)
    else:
        fused_dt = hub_dt
    if abs(float(prop_cfg.thrust_tilt_deg)) > 1e-9:
        gmsh_mod.model.occ.rotate(
            fused_dt,
            x_prop,
            0.0,
            z_off,
            0.0,
            1.0,
            0.0,
            float(np.radians(-float(prop_cfg.thrust_tilt_deg))),
        )
    return [(int(d), int(t)) for d, t in fused_dt]


def build_propeller_3d_assembly(
    prop_config: PropellerConfig | Mapping[str, Any],
    x_te_root: Any = 0.0,
    output_stl_path: str | Path | None = None,
    *,
    wing_geom: Any = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    param_mode: str = "smooth",
    mesh_size_min: float = 0.0008,
    mesh_size_max: float = 0.006,
    n_radial_stations: int = 8,
    n_airfoil_points: int = 40,
    binary: bool = True,
) -> pv.PolyData:
    """Build a watertight 3D B-Rep mesh (spinner, hub, twisted blades) and optionally save STL."""
    prop_cfg = _resolve_propeller_config(prop_config)
    if prop_cfg is None:
        raise ValueError("prop_config ne peut pas être None.")

    resolved_stl_out = output_stl_path
    if isinstance(x_te_root, (str, Path)) and resolved_stl_out is None:
        resolved_stl_out = x_te_root
        geom_src = wing_geom
    elif isinstance(x_te_root, (int, float, np.integer, np.floating)):
        geom_src = wing_geom
    else:
        geom_src = x_te_root if wing_geom is None else wing_geom

    tail_cfg = _extract_tail_from_design(geom_src, tail)

    if geom_src is not None:
        wing_design, _, _, _ = _normalize_design_inputs(geom_src, param_mode=param_mode)
        pf = planform(wing_design)
        x_te_val = float(pf.x_le[0]) + float(pf.c[0])
    elif isinstance(x_te_root, (int, float, np.integer, np.floating)):
        x_te_val = float(x_te_root)
    else:
        x_te_val = 0.0

    if not np.isfinite(x_te_val):
        raise ValueError(f"x_te_root doit être fini (reçu {x_te_val!r}).")

    cache_key = _propeller_mesh_cache_key(
        prop_cfg,
        x_te_val,
        float(mesh_size_min),
        float(mesh_size_max),
        int(n_radial_stations),
        int(n_airfoil_points),
        tail=tail_cfg if (tail_cfg is not None and tail_cfg.enabled) else None,
    )
    with _PROPELLER_MESH_CACHE_LOCK:
        cached = _PROPELLER_MESH_CACHE.get(cache_key)
        if cached is not None:
            _PROPELLER_MESH_CACHE.move_to_end(cache_key)
            mesh = cached.copy(deep=True)
        else:
            mesh = None

    if mesh is None:
        if not _is_main_thread():
            with tempfile.TemporaryDirectory() as tmpdir:
                stl_tmp = Path(tmpdir) / "propeller.stl"
                _run_gmsh_subprocess_job(
                    {
                        "task": "propeller_assembly",
                        "prop_cfg": asdict(prop_cfg),
                        "tail_cfg": asdict(tail_cfg) if (tail_cfg is not None and tail_cfg.enabled) else None,
                        "x_te_root": float(x_te_val),
                        "mesh_size_min": float(mesh_size_min),
                        "mesh_size_max": float(mesh_size_max),
                        "n_radial_stations": int(n_radial_stations),
                        "n_airfoil_points": int(n_airfoil_points),
                        "stl_out": str(stl_tmp),
                    }
                )
                mesh = _read_polydata_clean(stl_tmp)
        else:
            with _gmsh_session("droneopt_propeller_assembly") as gmsh:
                _populate_occ_propeller_assembly(
                    gmsh,
                    prop_cfg,
                    x_te_root=x_te_val,
                    tail=tail_cfg,
                    n_radial_stations=int(n_radial_stations),
                    n_airfoil_points=int(n_airfoil_points),
                )
                gmsh.model.occ.synchronize()
                gmsh.option.setNumber("Mesh.ElementOrder", 1)
                gmsh.option.setNumber("Mesh.MeshSizeMin", float(mesh_size_min))
                gmsh.option.setNumber("Mesh.MeshSizeMax", float(mesh_size_max))
                gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 16)
                gmsh.model.mesh.generate(2)
                with tempfile.TemporaryDirectory() as tmpdir:
                    stl_tmp = Path(tmpdir) / "propeller.stl"
                    gmsh.write(str(stl_tmp))
                    mesh = _read_polydata_clean(stl_tmp)

        if not mesh.is_all_triangles:
            mesh = cast(pv.PolyData, mesh.triangulate().clean(tolerance=1e-7, absolute=True))
        mesh = mesh.compute_normals(
            cell_normals=True,
            point_normals=True,
            consistent_normals=True,
            auto_orient_normals=True,
            split_vertices=False,
        )
        with _PROPELLER_MESH_CACHE_LOCK:
            _PROPELLER_MESH_CACHE[cache_key] = mesh.copy(deep=True)
            _PROPELLER_MESH_CACHE.move_to_end(cache_key)
            while len(_PROPELLER_MESH_CACHE) > _PROPELLER_MESH_CACHE_MAX:
                _PROPELLER_MESH_CACHE.popitem(last=False)

    if resolved_stl_out is not None:
        out_p = Path(resolved_stl_out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        mesh.save(str(out_p), binary=binary)
    return mesh


def build_fast_propeller_preview_mesh(
    prop_config: PropellerConfig | Mapping[str, Any],
    x_te_root: float = 0.36,
    *,
    tail: TailConfig | Mapping[str, Any] | None = None,
    n_radial_stations: int = 5,
    n_airfoil_points: int = 10,
) -> pv.PolyData:
    """Build a lightweight analytical 3D propeller mesh (< 5 ms) for real-time slider previews."""
    prop_cfg = _resolve_propeller_config(prop_config)
    if prop_cfg is None:
        raise ValueError("prop_config ne peut pas être None.")

    tail_cfg = _resolve_tail_config(tail)
    tail_ext = float(tail_cfg.length_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0
    tail_z = float(tail_cfg.z_offset_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0

    r_tip = 0.5 * float(prop_cfg.diameter_m)
    r_hub = 0.5 * float(prop_cfg.hub_diameter_m)
    l_spin = float(prop_cfg.spinner_length_m)
    x_prop = float(x_te_root) + tail_ext + float(prop_cfg.x_clearance_m)
    z_off = tail_z + float(prop_cfg.z_offset_m)
    n_blades = int(prop_cfg.num_blades)

    x_hub0, x_base = prop_cfg.hub_extent(x_prop, tail_cfg)
    l_hub = x_base - x_hub0

    parts: list[pv.PolyData] = [
        pv.Cylinder(
            center=(x_hub0 + 0.5 * l_hub, 0.0, z_off),
            direction=(1.0, 0.0, 0.0),
            radius=r_hub,
            height=l_hub,
            resolution=16,
        ).triangulate()
    ]
    if l_spin > 1e-6:
        spinner = pv.ParametricEllipsoid(
            xradius=l_spin,
            yradius=r_hub,
            zradius=r_hub,
            max_u=0.5 * np.pi,
            u_res=10,
            v_res=16,
        )
        # Keep only downstream half (x >= 0) then translate to x_base
        spinner = spinner.clip(normal="-x", origin=(0.0, 0.0, 0.0)).extract_surface(algorithm="dataset_surface")
        if spinner.n_cells > 0:
            spinner = spinner.translate([x_base, 0.0, z_off], inplace=False).triangulate()
            parts.append(spinner)

    af = naca4412_modified_coordinates(n_points=int(n_airfoil_points), te_thickness=0.018)
    n_sec = len(af)
    r_root = max(0.35 * r_hub, r_hub - 0.003)
    r_stations = np.linspace(r_root, r_tip, max(4, int(n_radial_stations)))

    for k in range(n_blades):
        theta_k = float(np.radians(k * (360.0 / n_blades)))
        er = np.array([0.0, float(np.cos(theta_k)), float(np.sin(theta_k))], dtype=float)
        et = np.array([0.0, -float(np.sin(theta_k)), float(np.cos(theta_k))], dtype=float)
        ex = np.array([1.0, 0.0, 0.0], dtype=float)

        ring_pts: list[np.ndarray] = []
        for r_val in r_stations:
            chord = propeller_blade_chord(float(r_val), prop_cfg)
            beta = propeller_blade_pitch_rad(float(r_val), prop_cfg)
            ec = float(np.sin(beta)) * ex - float(np.cos(beta)) * et
            en = -float(np.cos(beta)) * ex - float(np.sin(beta)) * et
            p_qc = np.array([x_prop, 0.0, z_off], dtype=float) + float(r_val) * er
            ring = p_qc[None, :] + np.outer((af[:, 0] - 0.25) * chord, ec) + np.outer(af[:, 1] * chord, en)
            ring_pts.append(ring)

        pts = np.vstack(ring_pts)
        faces: list[int] = []
        n_r = len(r_stations)
        for i in range(n_r - 1):
            off0 = i * n_sec
            off1 = (i + 1) * n_sec
            for j in range(n_sec):
                jn = (j + 1) % n_sec
                p00, p01 = off0 + j, off0 + jn
                p10, p11 = off1 + j, off1 + jn
                faces.extend([3, p00, p10, p11, 3, p00, p11, p01])
        parts.append(pv.PolyData(pts, faces))

    merged = pv.merge(parts, merge_points=False).extract_surface(algorithm="dataset_surface")
    if not merged.is_all_triangles:
        merged = merged.triangulate()
    if abs(float(prop_cfg.thrust_tilt_deg)) > 1e-9:
        merged = merged.rotate_y(
            -float(prop_cfg.thrust_tilt_deg),
            point=(x_prop, 0.0, z_off),
            inplace=False,
        )
    return cast(pv.PolyData, merged)


def build_fast_aircraft_preview_mesh(
    wing_geom: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    n_airfoil_points: int = 24,
) -> pv.PolyData:
    """Build an ultra-fast (< 10 ms) 3D PolyData preview of wing, winglets, fins, tail, and propulsion."""
    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        wing_geom,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
    )
    resolved_fins = _extract_fins_from_design(wing_geom, fins)
    resolved_tail = _extract_tail_from_design(wing_geom, tail)
    resolved_prop = _extract_propeller_from_design(wing_geom, propeller)
    resolved_jet = _extract_jet_from_design(wing_geom, jet)

    airplane = build_airplane_3d(
        wing_design,
        mission=Mission(thickness_ratio=thickness_ratio),
        param_mode=param_mode,
        winglets=resolved_winglets,
        fins=None,
        tail=None,
        propeller=None,
        jet=None,
        dihedral_deg=resolved_dihedral,
        minimum_airfoil_TE_thickness=DEFAULT_MIN_TE_THICKNESS,
        n_airfoil_points=int(n_airfoil_points),
    )
    parts: list[pv.PolyData] = [airplane_to_polydata(airplane, clean_tolerance=1e-7)]
    pf = planform(wing_design)
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    tail_active = resolved_tail is not None and resolved_tail.enabled

    if tail_active and resolved_tail is not None:
        tail_mesh = build_tail_preview_mesh(resolved_tail, x_te_root=x_te_root)
        if tail_mesh.n_cells > 0:
            parts.append(tail_mesh)

    if resolved_fins is not None and resolved_fins.enabled:
        fin_xy = np.asarray(
            enforce_minimum_te_thickness(asb.Airfoil(name=resolved_fins.airfoil_name.lower()), 0.001).coordinates,
            dtype=float,
        )
        half_span = 0.5 * float(pf.span)
        tan_dih = float(np.tan(np.radians(resolved_dihedral)))
        n_sec = len(fin_xy)
        mount_on_tail = bool(
            tail_active and resolved_tail is not None and resolved_tail.mount_fins_on_tail and resolved_fins.is_single
        )
        for side, eta_abs in _fin_side_entries(resolved_fins, half_span):
            y_abs = eta_abs * half_span
            y_pos = side * y_abs
            x_w_le = float(np.interp(y_abs, pf.y, pf.x_le))
            c_w = float(np.interp(y_abs, pf.y, pf.c))
            c_root = float(resolved_fins.root_chord_m)
            c_tip = float(resolved_fins.resolved_tip_chord_m)
            if mount_on_tail and resolved_tail is not None:
                x_fin_le = x_te_root + float(resolved_tail.length_m) - c_root
                u_mid = float(
                    np.clip((x_fin_le + 0.5 * c_root - x_te_root) / max(float(resolved_tail.length_m), 1e-6), 0.0, 1.0)
                )
                z_w = float(resolved_tail.z_offset_m) + float(
                    resolved_tail.radius_profile(np.asarray([u_mid], dtype=float))[0]
                )
            else:
                z_w = y_abs * tan_dih + 0.04 * c_w
                x_fin_le = x_w_le + float(resolved_fins.x_offset_fraction) * c_w
            cant_deg_eff = 0.0 if side == 0.0 else float(resolved_fins.cant_deg)
            toe_deg_eff = 0.0 if side == 0.0 else float(resolved_fins.toe_in_deg)
            cant_rad = float(np.radians(cant_deg_eff))
            dx_sw = float(resolved_fins.height_m) * float(np.tan(np.radians(resolved_fins.sweep_deg)))
            dy_tip = 0.0 if side == 0.0 else side * float(resolved_fins.height_m) * float(np.sin(cant_rad))
            dz_tip = float(resolved_fins.height_m) * float(np.cos(cant_rad))

            pts0 = _fin_section_points_3d(
                fin_xy,
                (x_fin_le, y_pos, z_w),
                c_root,
                side=side,
                cant_deg=cant_deg_eff,
                toe_in_deg=toe_deg_eff,
            )
            pts1 = _fin_section_points_3d(
                fin_xy,
                (x_fin_le + dx_sw, y_pos + dy_tip, z_w + dz_tip),
                c_tip,
                side=side,
                cant_deg=cant_deg_eff,
                toe_in_deg=toe_deg_eff,
            )
            pts = np.vstack([pts0, pts1])
            faces: list[int] = []
            for j in range(n_sec):
                jn = (j + 1) % n_sec
                faces.extend([3, j, n_sec + j, n_sec + jn, 3, j, n_sec + jn, jn])
            for j in range(1, n_sec - 1):
                faces.extend([3, 0, j + 1, j, 3, n_sec, n_sec + j, n_sec + j + 1])
            parts.append(pv.PolyData(pts, faces))

    jet_active = resolved_jet is not None and resolved_jet.enabled
    if jet_active and resolved_jet is not None:
        jet_mesh = build_jet_preview_mesh(
            resolved_jet, x_te_root=x_te_root, tail=resolved_tail if tail_active else None
        )
        if jet_mesh.n_cells > 0:
            parts.append(jet_mesh)
    elif resolved_prop is not None and resolved_prop.enabled:
        parts.append(
            build_fast_propeller_preview_mesh(
                resolved_prop,
                x_te_root=x_te_root,
                tail=resolved_tail if tail_active else None,
            )
        )

    merged = pv.merge(parts, merge_points=False).extract_surface(algorithm="dataset_surface")
    return cast(pv.PolyData, merged.triangulate() if not merged.is_all_triangles else merged)


def export_cad_step_assembly(
    wing_geom: Any,
    output_step_path: str | Path,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 36,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
    include_propeller_blades: bool = True,
) -> Path:
    """Export an ISO-10303-21 STEP B-Rep CAD assembly of wing, winglets, fins, tail, and propulsion."""
    out_p = Path(output_step_path)
    out_p.parent.mkdir(parents=True, exist_ok=True)
    min_te = _validate_finite_non_negative(minimum_te_thickness, "minimum_te_thickness")
    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        wing_geom,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
    )
    resolved_fins = _extract_fins_from_design(wing_geom, fins)
    resolved_tail = _extract_tail_from_design(wing_geom, tail)
    resolved_prop = _extract_propeller_from_design(wing_geom, propeller)
    resolved_jet = _extract_jet_from_design(wing_geom, jet)
    jet_active = resolved_jet is not None and resolved_jet.enabled

    if not _is_main_thread():
        _run_gmsh_subprocess_job(
            {
                "task": "cad_step_assembly",
                "wing_design": _wing_design_to_dict(wing_design),
                "thickness_ratio": float(thickness_ratio),
                "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
                "fin_cfg": asdict(resolved_fins) if resolved_fins is not None else None,
                "tail_cfg": asdict(resolved_tail) if resolved_tail is not None else None,
                "prop_cfg": asdict(resolved_prop) if (resolved_prop is not None and not jet_active) else None,
                "jet_cfg": asdict(resolved_jet) if (jet_active and resolved_jet is not None) else None,
                "dihedral_deg": float(resolved_dihedral),
                "minimum_te_thickness": float(min_te),
                "n_airfoil_points": int(n_airfoil_points),
                "anchor_depth_m": float(anchor_depth_m),
                "include_propeller_blades": bool(include_propeller_blades),
                "step_out": str(out_p),
            }
        )
        return out_p

    with _gmsh_session("droneopt_cad_step_assembly") as gmsh:
        _, meta = _populate_fused_occ_aircraft(
            gmsh,
            wing_design,
            thickness_ratio,
            winglets=resolved_winglets,
            fins=resolved_fins,
            tail=resolved_tail,
            jet=resolved_jet if jet_active else None,
            dihedral_deg=resolved_dihedral,
            minimum_te_thickness=min_te,
            n_airfoil_points=int(n_airfoil_points),
            anchor_depth_m=float(anchor_depth_m),
        )
        if not jet_active and resolved_prop is not None and resolved_prop.enabled:
            pf_obj = meta["planform"]
            x_te_val = float(pf_obj.x_le[0]) + float(pf_obj.c[0])
            _populate_occ_propeller_assembly(
                gmsh,
                resolved_prop,
                x_te_root=x_te_val,
                tail=resolved_tail,
                n_radial_stations=6,
                n_airfoil_points=28,
                include_blades=bool(include_propeller_blades),
            )
        gmsh.model.occ.synchronize()
        gmsh.write(str(out_p))
    return out_p


def _create_actuator_disk_occ_entities(
    gmsh_mod: Any,
    prop_cfg: PropellerConfig,
    x_te_root: float,
    *,
    tail: TailConfig | Mapping[str, Any] | None = None,
    thickness: float = 0.005,
) -> tuple[int, int, int, list[int]]:
    """Create thin OCC actuator disk cylinder and return (vol_tag, inlet_tag, outlet_tag, rim_tags)."""
    tail_cfg = _resolve_tail_config(tail)
    tail_ext = float(tail_cfg.length_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0
    tail_z = float(tail_cfg.z_offset_m) if (tail_cfg is not None and tail_cfg.enabled) else 0.0
    x_center = float(x_te_root) + tail_ext + float(prop_cfg.x_clearance_m)
    y_center = 0.0
    z_center = tail_z + float(prop_cfg.z_offset_m)
    radius = 0.5 * float(prop_cfg.diameter_m)
    half_t = 0.5 * float(thickness)
    tilt_rad = float(np.radians(float(prop_cfg.thrust_tilt_deg)))
    axis_vec = np.array([float(np.cos(tilt_rad)), 0.0, float(np.sin(tilt_rad))], dtype=float)
    center = np.array([x_center, y_center, z_center], dtype=float)

    disk_vol = int(
        gmsh_mod.model.occ.addCylinder(
            x_center - half_t,
            y_center,
            z_center,
            float(thickness),
            0.0,
            0.0,
            radius,
        )
    )
    if abs(float(prop_cfg.thrust_tilt_deg)) > 1e-9:
        gmsh_mod.model.occ.rotate(
            [(3, disk_vol)],
            x_center,
            y_center,
            z_center,
            0.0,
            1.0,
            0.0,
            -tilt_rad,
        )
    gmsh_mod.model.occ.synchronize()

    bnd = gmsh_mod.model.getBoundary([(3, disk_vol)], oriented=False, recursive=False)
    inlet_tag = -1
    outlet_tag = -1
    rim_tags: list[int] = []
    for dim, s_tag in bnd:
        if dim != 2:
            continue
        com = np.asarray(gmsh_mod.model.occ.getCenterOfMass(2, int(s_tag)), dtype=float)
        proj = float(np.dot(com - center, axis_vec))
        if abs(proj + half_t) <= 1e-4:
            inlet_tag = int(s_tag)
        elif abs(proj - half_t) <= 1e-4:
            outlet_tag = int(s_tag)
        else:
            rim_tags.append(int(s_tag))

    if inlet_tag <= 0 or outlet_tag <= 0:
        raise RuntimeError(
            f"Impossible d'identifier les faces inlet/outlet du disque actuateur OCC (inlet={inlet_tag}, outlet={outlet_tag})."
        )
    return disk_vol, inlet_tag, outlet_tag, rim_tags


def create_actuator_disk_geometry(prop_cfg: PropellerConfig, x_te_root: float) -> tuple[int, int]:
    """Create thin actuator-disk OCC surfaces in the active Gmsh model and return (tag_inlet, tag_outlet)."""
    import gmsh

    if not gmsh.isInitialized():
        gmsh.initialize(interruptible=False)
        gmsh.option.setNumber("General.Terminal", 0)
        gmsh.model.add("actuator_disk")
    elif not gmsh.model.list():
        gmsh.model.add("actuator_disk")

    _, inlet_tag, outlet_tag, _ = _create_actuator_disk_occ_entities(
        gmsh,
        prop_cfg,
        float(x_te_root),
        thickness=0.005,
    )
    return int(inlet_tag), int(outlet_tag)


def _ensure_airplane_te_thickness(
    airplane: asb.Airplane,
    minimum_airfoil_TE_thickness: float,
) -> asb.Airplane:
    """Return an Airplane whose wing airfoils satisfy minimum_airfoil_TE_thickness."""
    min_te = _validate_finite_non_negative(minimum_airfoil_TE_thickness, "minimum_airfoil_TE_thickness")
    if min_te == 0.0:
        return airplane

    changed = False
    new_wings: list[asb.Wing] = []
    for wing in airplane.wings:
        new_xsecs: list[asb.WingXSec] = []
        wing_changed = False
        for xsec in wing.xsecs:
            af = enforce_minimum_te_thickness(xsec.airfoil, min_te)
            if af is not xsec.airfoil:
                wing_changed = True
                new_xsecs.append(
                    asb.WingXSec(
                        xyz_le=xsec.xyz_le,
                        chord=xsec.chord,
                        twist=xsec.twist,
                        airfoil=af,
                    )
                )
            else:
                new_xsecs.append(xsec)
        if wing_changed:
            changed = True
            new_wings.append(
                asb.Wing(
                    name=wing.name,
                    symmetric=wing.symmetric,
                    xsecs=new_xsecs,
                )
            )
        else:
            new_wings.append(wing)

    if not changed:
        return airplane
    return asb.Airplane(
        name=airplane.name,
        wings=new_wings,
        fuselages=airplane.fuselages,
        xyz_ref=airplane.xyz_ref,
    )


def airplane_to_polydata(
    airplane: asb.Airplane,
    *,
    clean_tolerance: float = 1e-7,
) -> pv.PolyData:
    """Extract a 3D surface mesh from an AeroSandbox Airplane and return a cleaned PyVista PolyData."""
    tol = _validate_finite_non_negative(clean_tolerance, "clean_tolerance")
    points, faces = airplane.mesh_body(thin_wings=False, stack_meshes=True)

    pts_arr = np.asarray(points, dtype=np.float64)
    faces_arr = np.asarray(faces, dtype=np.int64)
    if pts_arr.ndim != 2 or pts_arr.shape[1] != 3 or pts_arr.shape[0] == 0:
        raise ValueError("Le maillage extrait par mesh_body() ne contient pas de sommets 3D valides.")
    if faces_arr.ndim != 2 or faces_arr.shape[0] == 0 or faces_arr.shape[1] < 3:
        raise ValueError("Le maillage extrait par mesh_body() ne contient pas de faces valides.")
    if not np.all(np.isfinite(pts_arr)):
        raise ValueError("Le maillage extrait contient des coordonnées non finies.")

    n_verts = faces_arr.shape[1]
    pv_faces = np.hstack([np.full((faces_arr.shape[0], 1), n_verts, dtype=np.int64), faces_arr]).ravel()

    mesh = pv.PolyData(pts_arr, pv_faces)
    mesh = mesh.clean(tolerance=tol, absolute=True)
    if not mesh.is_all_triangles:
        mesh = mesh.triangulate()
        mesh = mesh.clean(tolerance=tol, absolute=True)
    mesh = mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
        split_vertices=False,
    )
    return cast(pv.PolyData, mesh)


def build_wing_mesh(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    minimum_airfoil_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 60,
    clean_tolerance: float = 1e-7,
) -> pv.PolyData:
    """Build and clean a triangulated PyVista PolyData surface mesh for a wing design or Airplane."""
    if isinstance(design, pv.PolyData):
        return design.copy(deep=True)
    if isinstance(design, asb.Airplane):
        fin_ctx = getattr(design, "_droneopt_fins_ctx", None)
        if isinstance(fin_ctx, Mapping):
            eff_fins = _resolve_fin_config(fins if fins is not None else fin_ctx.get("fins"))
            eff_tail = _resolve_tail_config(tail if tail is not None else fin_ctx.get("tail"))
            eff_jet = _resolve_jet_config(jet if jet is not None else fin_ctx.get("jet"))
            if (
                (eff_fins is not None and eff_fins.enabled)
                or (eff_tail is not None and eff_tail.enabled)
                or (eff_jet is not None and eff_jet.enabled)
            ):
                return build_airplane_3d_with_fins(
                    fin_ctx["wing_design"],
                    eff_fins,
                    mission=Mission(thickness_ratio=float(fin_ctx["thickness_ratio"])),
                    winglets=fin_ctx.get("winglets"),
                    tail=eff_tail,
                    jet=eff_jet,
                    dihedral_deg=float(fin_ctx.get("dihedral_deg", 0.0)),
                    minimum_te_thickness=minimum_airfoil_TE_thickness,
                    n_airfoil_points=int(fin_ctx.get("n_airfoil_points", n_airfoil_points)),
                )
        airplane = _ensure_airplane_te_thickness(design, minimum_airfoil_TE_thickness)
        return airplane_to_polydata(airplane, clean_tolerance=clean_tolerance)

    resolved_fins = _extract_fins_from_design(design, fins)
    resolved_tail = _extract_tail_from_design(design, tail)
    resolved_jet = _extract_jet_from_design(design, jet)
    if (
        (resolved_fins is not None and resolved_fins.enabled)
        or (resolved_tail is not None and resolved_tail.enabled)
        or (resolved_jet is not None and resolved_jet.enabled)
    ):
        return build_airplane_3d_with_fins(
            design,
            resolved_fins,
            mission=mission,
            param_mode=param_mode,
            winglets=winglets,
            tail=resolved_tail,
            jet=resolved_jet,
            dihedral_deg=dihedral_deg,
            minimum_te_thickness=minimum_airfoil_TE_thickness,
            n_airfoil_points=n_airfoil_points,
        )

    airplane = build_airplane_3d(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
        minimum_airfoil_TE_thickness=minimum_airfoil_TE_thickness,
        n_airfoil_points=n_airfoil_points,
    )
    return airplane_to_polydata(airplane, clean_tolerance=clean_tolerance)


def _referenced_point_indices(mesh: pv.PolyData) -> np.ndarray:
    """Return unique vertex indices referenced by polygon faces in a PyVista PolyData."""
    faces = np.asarray(mesh.faces, dtype=np.int64)
    if faces.size == 0:
        return np.empty(0, dtype=np.int64)
    referenced: list[np.ndarray] = []
    idx = 0
    size = faces.size
    while idx < size:
        count = int(faces[idx])
        referenced.append(faces[idx + 1 : idx + 1 + count])
        idx += 1 + count
    if not referenced:
        return np.empty(0, dtype=np.int64)
    return np.unique(np.concatenate(referenced))


def validate_mesh(mesh: pv.PolyData) -> dict[str, Any]:
    """Compute topological and geometric quality metrics for a PyVista PolyData surface mesh."""
    if not isinstance(mesh, pv.PolyData):
        raise ValueError(f"Un maillage pyvista.PolyData est attendu (reçu {type(mesh).__name__}).")

    n_points = int(mesh.n_points)
    n_cells = int(mesh.n_cells)
    referenced = _referenced_point_indices(mesh)
    n_isolated = int(max(0, n_points - int(referenced.size)))
    is_all_triangles = bool(mesh.is_all_triangles) if n_cells > 0 else False
    is_manifold = bool(mesh.is_manifold) if n_cells > 0 else False
    n_open_edges = int(mesh.n_open_edges)
    bounds = tuple(float(v) for v in mesh.bounds)
    surface_area = float(mesh.area) if n_cells > 0 else 0.0

    if n_cells > 0:
        areas = np.asarray(
            mesh.compute_cell_sizes(length=False, area=True, volume=False)["Area"],
            dtype=float,
        )
        min_cell_area = float(np.min(areas)) if areas.size > 0 else 0.0
        conn = mesh.connectivity()
        region_ids = np.asarray(conn["RegionId"], dtype=np.int64)
        n_connected_components = int(np.max(region_ids)) + 1 if region_ids.size > 0 else 0
    else:
        min_cell_area = 0.0
        n_connected_components = 0

    if is_manifold and n_open_edges == 0 and n_cells > 0:
        volume = float(mesh.volume)
    else:
        volume = float("nan")

    return {
        "n_points": n_points,
        "n_cells": n_cells,
        "is_all_triangles": is_all_triangles,
        "is_manifold": is_manifold,
        "n_open_edges": n_open_edges,
        "n_isolated_points": n_isolated,
        "n_connected_components": n_connected_components,
        "bounds": bounds,
        "surface_area": surface_area,
        "volume": volume,
        "min_cell_area": min_cell_area,
    }


def export_stl(
    design: Any,
    filepath: str | Path,
    minimum_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    n_airfoil_points: int = 60,
    clean_tolerance: float = 1e-7,
    scale: float = 1.0,
    binary: bool = True,
) -> Path:
    """Build a watertight cleaned 3D mesh and export it to an STL file."""
    min_te = _validate_finite_non_negative(minimum_TE_thickness, "minimum_TE_thickness")
    scale_val = _validate_finite_positive(scale, "scale")

    mesh = build_wing_mesh(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        fins=fins,
        tail=tail,
        jet=jet,
        dihedral_deg=dihedral_deg,
        minimum_airfoil_TE_thickness=min_te,
        n_airfoil_points=n_airfoil_points,
        clean_tolerance=clean_tolerance,
    )
    if scale_val != 1.0:
        mesh = mesh.scale([scale_val, scale_val, scale_val], inplace=False)

    out_path = Path(filepath)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    mesh.save(str(out_path), binary=binary)
    return out_path


def export_stl_bytes(
    design: Any,
    minimum_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    n_airfoil_points: int = 60,
    clean_tolerance: float = 1e-7,
    scale: float = 1.0,
    binary: bool = True,
) -> bytes:
    """Generate a watertight STL mesh and return its contents as raw bytes."""
    with tempfile.TemporaryDirectory() as tmpdir:
        stl_path = Path(tmpdir) / "wing.stl"
        export_stl(
            design,
            stl_path,
            minimum_TE_thickness=minimum_TE_thickness,
            mission=mission,
            param_mode=param_mode,
            winglets=winglets,
            fins=fins,
            tail=tail,
            jet=jet,
            dihedral_deg=dihedral_deg,
            n_airfoil_points=n_airfoil_points,
            clean_tolerance=clean_tolerance,
            scale=scale,
            binary=binary,
        )
        return stl_path.read_bytes()


def _valid_xyz(point: Sequence[float] | None) -> tuple[float, float, float] | None:
    """Return a finite 3D coordinate tuple or None when missing/non-finite."""
    if point is None or len(point) != 3:
        return None
    x, y, z = float(point[0]), float(point[1]), float(point[2])
    if not (np.isfinite(x) and np.isfinite(y) and np.isfinite(z)):
        return None
    return (x, y, z)


def build_3d_plotter(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    options: Viewer3DOptions | None = None,
    cg_xyz: tuple[float, float, float] | None = None,
    np_xyz: tuple[float, float, float] | None = None,
    cfd_data: CFDFieldDataset | None = None,
) -> pv.Plotter:
    """Build a configured off-screen PyVista Plotter with wing mesh, CFD overlays, axes, CG, and NP."""
    configure_headless_vtk(force_off_screen=True)
    opts = options or Viewer3DOptions()

    show_scalar_skin = (
        opts.show_cp
        and cfd_data is not None
        and opts.scalar_field in cfd_data.surface_mesh.point_data
        and not opts.wireframe
    )

    if show_scalar_skin and cfd_data is not None:
        mesh = cfd_data.surface_mesh
    else:
        mesh = (
            design
            if isinstance(design, pv.PolyData)
            else build_wing_mesh(
                design,
                mission=mission,
                param_mode=param_mode,
                winglets=winglets,
                fins=fins,
                tail=tail,
                jet=jet,
                dihedral_deg=opts.dihedral_deg,
                minimum_airfoil_TE_thickness=opts.minimum_te_thickness,
            )
        )

    plotter: Any = pv.Plotter(off_screen=True, window_size=list(opts.window_size))
    plotter.set_background(opts.background)

    if opts.wireframe:
        plotter.add_mesh(
            mesh,
            style="wireframe",
            color="#1e40af",
            line_width=1.2,
            name="wing_mesh",
        )
    elif show_scalar_skin:
        bar_title = _SCALAR_TITLES.get(opts.scalar_field, opts.scalar_field)
        plotter.add_mesh(
            mesh,
            scalars=opts.scalar_field,
            cmap=opts.cmap,
            style="surface",
            smooth_shading=True,
            specular=0.20,
            show_edges=False,
            show_scalar_bar=True,
            scalar_bar_args={"title": bar_title},
            name="wing_mesh",
        )
    else:
        plotter.add_mesh(
            mesh,
            style="surface",
            color="#3b82f6",
            smooth_shading=True,
            specular=0.25,
            show_edges=False,
            name="wing_mesh",
        )

    span = max(0.2, float(mesh.bounds[3] - mesh.bounds[2]))
    marker_radius = max(0.008, 0.015 * span)

    if (
        opts.show_streamlines
        and cfd_data is not None
        and cfd_data.streamlines_mesh is not None
        and cfd_data.streamlines_mesh.n_cells > 0
    ):
        sl_mesh = cfd_data.streamlines_mesh
        if not show_scalar_skin and "U_mag" in sl_mesh.point_data:
            plotter.add_mesh(
                sl_mesh,
                scalars="U_mag",
                cmap="viridis",
                line_width=2.8,
                show_scalar_bar=True,
                scalar_bar_args={"title": "|U| (m/s)"},
                name="cfd_streamlines",
            )
        else:
            plotter.add_mesh(
                sl_mesh,
                color="#0284c7",
                line_width=2.8,
                show_scalar_bar=False,
                name="cfd_streamlines",
            )

    if (
        opts.show_friction_vectors
        and cfd_data is not None
        and "wall_friction" in cfd_data.surface_mesh.point_data
        and cfd_data.surface_mesh.n_points > 0
    ):
        surf_vec = cfd_data.surface_mesh
        step = max(1, surf_vec.n_points // 80)
        sample_pts = surf_vec.points[::step]
        sample_vecs = np.asarray(surf_vec.point_data["wall_friction"], dtype=float)[::step]
        vec_cloud = pv.PolyData(sample_pts)
        vec_cloud["wall_friction"] = sample_vecs
        max_tau = float(np.max(np.linalg.norm(sample_vecs, axis=1))) if len(sample_vecs) else 0.0
        if max_tau > 0.0:
            glyph_scale = (0.04 * span) / max_tau
            arrows = vec_cloud.glyph(
                orient="wall_friction",
                scale="wall_friction",
                factor=glyph_scale,
            )
            if arrows.n_cells > 0:
                plotter.add_mesh(
                    arrows,
                    color="#ea580c",
                    show_scalar_bar=False,
                    name="friction_glyphs",
                )

    if opts.show_axes:
        plotter.add_axes(xlabel="X", ylabel="Y", zlabel="Z")
        axis_len = 0.20 * span
        for axis_name, direction, color in (
            ("axis_x", (1.0, 0.0, 0.0), "#dc2626"),
            ("axis_y", (0.0, 1.0, 0.0), "#16a34a"),
            ("axis_z", (0.0, 0.0, 1.0), "#2563eb"),
        ):
            plotter.add_mesh(
                pv.Arrow(start=(0.0, 0.0, 0.0), direction=direction, scale=axis_len),
                color=color,
                name=axis_name,
            )

    if opts.show_grid and mesh.n_cells > 0:
        plotter.show_grid(color="#64748b", font_size=10)

    cg_pt = _valid_xyz(cg_xyz)
    if opts.show_cg and cg_pt is not None:
        plotter.add_mesh(
            pv.Sphere(radius=marker_radius, center=cg_pt),
            color="#dc2626",
            smooth_shading=True,
            name="cg_marker",
        )

    np_pt = _valid_xyz(np_xyz)
    if opts.show_np and np_pt is not None:
        np_solid = pv.PlatonicSolid(
            "octahedron",
            radius=marker_radius * 1.25,
            center=np_pt,
        )
        np_solid.clear_data()
        plotter.add_mesh(
            np_solid,
            color="#d97706",
            smooth_shading=False,
            show_scalar_bar=False,
            name="np_marker",
        )

    plotter.view_isometric()
    plotter.reset_camera()
    return cast(pv.Plotter, plotter)


# --------------------------------------------------------------------------- #
# Post-traitement CFD VTK / VTU & génération de données synthétiques
# --------------------------------------------------------------------------- #
_SCALAR_P_ALIASES = ("p", "Pressure", "pressure", "Static_Pressure", "p_static")
_SCALAR_CP_ALIASES = ("Cp", "Pressure_Coefficient", "cp", "C_p")
_SCALAR_MACH_ALIASES = ("Mach", "mach", "Ma", "M")
_VECTOR_U_ALIASES = ("U", "Velocity", "velocity")
_VECTOR_FRICTION_ALIASES = (
    "wall_friction",
    "wallShearStress",
    "WallShearStress",
    "Skin_Friction_Coefficient",
    "tau_w",
)


def select_cfd_result_file(results_dir: str | Path) -> dict[str, Any] | None:
    """Locate the highest-detail CFD VTU/VTK file in a case or results directory, prioritizing flow.vtu."""
    base = Path(results_dir)
    if not base.exists() or not base.is_dir():
        return None
    target_dir = base / "results" if (base / "results").is_dir() else base

    flow_path = target_dir / "flow.vtu"
    surf_path = target_dir / "surface_flow.vtu"
    hybrid_path = target_dir / "flow_solution.vtu"

    if flow_path.is_file() and flow_path.stat().st_size > 0:
        companion = surf_path if (surf_path.is_file() and surf_path.stat().st_size > 0) else None
        return {
            "path": flow_path,
            "kind": "volume",
            "companion_surface_path": companion,
            "file_size_bytes": int(flow_path.stat().st_size),
        }

    if surf_path.is_file() and surf_path.stat().st_size > 0:
        return {
            "path": surf_path,
            "kind": "surface",
            "companion_surface_path": None,
            "file_size_bytes": int(surf_path.stat().st_size),
        }

    if hybrid_path.is_file() and hybrid_path.stat().st_size > 0:
        return {
            "path": hybrid_path,
            "kind": "hybrid",
            "companion_surface_path": None,
            "file_size_bytes": int(hybrid_path.stat().st_size),
        }

    candidates = [
        p for pattern in ("*.vtu", "*.vtk") for p in target_dir.glob(pattern) if p.is_file() and p.stat().st_size > 0
    ]
    if not candidates:
        return None
    best = max(candidates, key=lambda p: p.stat().st_size)
    return {
        "path": best,
        "kind": "hybrid",
        "companion_surface_path": None,
        "file_size_bytes": int(best.stat().st_size),
    }


def recommend_render_strategy(
    n_cells: int,
    *,
    threshold: int = DEFAULT_WEB_MAX_CELLS,
) -> dict[str, Any]:
    """Recommend embedded web rendering or detached native PyVista rendering based on mesh density."""
    cells = max(0, int(n_cells))
    limit = max(1, int(threshold))
    use_native = cells > limit
    mode: Literal["web", "native_recommended"] = "native_recommended" if use_native else "web"
    reason = (
        f"Maillage volumique dense ({cells:,} cellules > seuil {limit:,}) : "
        "fenêtre graphique native PyVista recommandée pour 60 FPS."
        if use_native
        else f"Maillage léger ({cells:,} cellules ≤ {limit:,}) : affichage web intégré fluide."
    ).replace(",", " ")
    return {
        "mode": mode,
        "n_cells": cells,
        "threshold": limit,
        "use_native_recommended": use_native,
        "reason": reason,
    }


def _pick_field_array(data_attrs: Any, aliases: tuple[str, ...]) -> np.ndarray | None:
    """Return the first matching field array for a list of canonical aliases."""
    for name in aliases:
        if name in data_attrs:
            return np.asarray(data_attrs[name], dtype=float)
    return None


def _normalize_cfd_fields(
    dataset: _TData,
    *,
    p_inf_pa: float,
    rho_inf_kg_m3: float,
    u_inf_ms: float,
    a_inf_ms: float = 340.0,
) -> _TData:
    """Normalize scalar (p, Cp, Mach, U_mag) and vector (U, wall_friction) arrays on point_data."""
    ds = dataset.copy(deep=True)
    if ds.n_cells > 0 and ds.cell_data.keys():
        ds = ds.cell_data_to_point_data(pass_cell_data=True)

    q_inf = 0.5 * float(rho_inf_kg_m3) * float(u_inf_ms) ** 2

    p_arr = _pick_field_array(ds.point_data, _SCALAR_P_ALIASES)
    cp_arr = _pick_field_array(ds.point_data, _SCALAR_CP_ALIASES)
    if cp_arr is None and p_arr is not None and q_inf > 0.0:
        cp_arr = (p_arr - float(p_inf_pa)) / q_inf
    if p_arr is None and cp_arr is not None and q_inf > 0.0:
        p_arr = float(p_inf_pa) + cp_arr * q_inf

    if p_arr is not None:
        ds.point_data["p"] = np.asarray(p_arr, dtype=float)
    if cp_arr is not None:
        ds.point_data["Cp"] = np.asarray(cp_arr, dtype=float)

    u_arr = _pick_field_array(ds.point_data, _VECTOR_U_ALIASES)
    if u_arr is None and "Momentum" in ds.point_data and "Density" in ds.point_data:
        rho_arr = np.clip(np.asarray(ds.point_data["Density"], dtype=float), 1e-6, None)
        u_arr = np.asarray(ds.point_data["Momentum"], dtype=float) / rho_arr[:, None]
    if u_arr is not None and u_arr.ndim == 2 and u_arr.shape[1] == 3:
        ds.point_data["U"] = np.asarray(u_arr, dtype=float)
        ds.point_data["U_mag"] = np.linalg.norm(u_arr, axis=1)

    mach_arr = _pick_field_array(ds.point_data, _SCALAR_MACH_ALIASES)
    if mach_arr is None and "U_mag" in ds.point_data and float(a_inf_ms) > 1.0:
        mach_arr = np.asarray(ds.point_data["U_mag"], dtype=float) / float(a_inf_ms)
    if mach_arr is not None:
        ds.point_data["Mach"] = np.asarray(mach_arr, dtype=float)

    tau_arr = _pick_field_array(ds.point_data, _VECTOR_FRICTION_ALIASES)
    if tau_arr is not None and tau_arr.ndim == 2 and tau_arr.shape[1] == 3:
        ds.point_data["wall_friction"] = np.asarray(tau_arr, dtype=float)
        ds.point_data["tau_w_mag"] = np.linalg.norm(tau_arr, axis=1)

    return ds


def integrate_surface_forces(
    surface_mesh: pv.PolyData,
    *,
    rho_inf_kg_m3: float = 1.213,
    u_inf_ms: float = 16.0,
    alpha_deg: float = 3.0,
    s_ref_m2: float | None = None,
    c_ref_m: float | None = None,
    x_cg_m: float = 0.18,
) -> dict[str, float]:
    """Integrate pressure and wall-friction forces over a wing skin PolyData."""
    if not isinstance(surface_mesh, pv.PolyData) or surface_mesh.n_cells == 0:
        raise ValueError("Un maillage surfacique PolyData non vide est requis pour l'intégration.")

    surf = surface_mesh.extract_surface(algorithm="dataset_surface")
    if "Normals" not in surf.cell_data:
        surf = surf.compute_normals(
            cell_normals=True,
            point_normals=False,
            consistent_normals=True,
            auto_orient_normals=True,
            split_vertices=False,
        )
    if "Cp" not in surf.cell_data and "Cp" in surf.point_data:
        surf = surf.point_data_to_cell_data(pass_point_data=True)

    areas = np.asarray(
        surf.compute_cell_sizes(length=False, area=True, volume=False)["Area"],
        dtype=float,
    )
    normals = np.asarray(surf.cell_data["Normals"], dtype=float)
    centers = np.asarray(surf.cell_centers().points, dtype=float)
    q_inf = 0.5 * float(rho_inf_kg_m3) * float(u_inf_ms) ** 2

    if "Cp" in surf.cell_data:
        cp_cell = np.asarray(surf.cell_data["Cp"], dtype=float)
    else:
        cp_cell = np.zeros(surf.n_cells, dtype=float)

    f_press = -q_inf * cp_cell[:, None] * areas[:, None] * normals
    if "wall_friction" in surf.cell_data:
        tau_cell = np.asarray(surf.cell_data["wall_friction"], dtype=float)
        f_visc = tau_cell * areas[:, None]
    else:
        f_visc = np.zeros_like(f_press)

    f_cells = f_press + f_visc
    f_tot = np.sum(f_cells, axis=0)

    alpha_rad = float(np.radians(alpha_deg))
    lift_n = float(-f_tot[0] * np.sin(alpha_rad) + f_tot[2] * np.cos(alpha_rad))
    drag_n = float(f_tot[0] * np.cos(alpha_rad) + f_tot[2] * np.sin(alpha_rad))
    my_nm = float(np.sum((float(x_cg_m) - centers[:, 0]) * f_cells[:, 2] - centers[:, 2] * f_cells[:, 0]))

    xmin, xmax, _, _, _, _ = surf.bounds
    s_ref = float(s_ref_m2) if (s_ref_m2 is not None and s_ref_m2 > 0.0) else max(1e-4, 0.5 * float(np.sum(areas)))
    c_ref = float(c_ref_m) if (c_ref_m is not None and c_ref_m > 0.0) else max(0.05, 0.7 * float(xmax - xmin))

    denom = max(1e-9, q_inf * s_ref)
    cl_val = float(lift_n / denom)
    cd_val = float(drag_n / denom)
    cm_val = float(my_nm / (denom * c_ref))
    finesse = float(cl_val / cd_val) if cd_val > 1e-9 else 0.0

    return {
        "CL": cl_val,
        "CD": cd_val,
        "Cm": cm_val,
        "finesse": finesse,
        "alpha_deg": float(alpha_deg),
        "v_inf_ms": float(u_inf_ms),
        "rho_inf_kg_m3": float(rho_inf_kg_m3),
    }


def _read_scalar_field_data(dataset: pv.DataSet, key: str) -> float | None:
    """Read a scalar float stored in VTK field_data if present and finite."""
    if key not in dataset.field_data:
        return None
    arr = np.asarray(dataset.field_data[key], dtype=float).ravel()
    if arr.size == 0 or not np.isfinite(arr[0]):
        return None
    return float(arr[0])


def ingest_cfd_vtk(
    filepath: str | Path,
    *,
    p_inf_pa: float | None = None,
    rho_inf_kg_m3: float | None = None,
    u_inf_ms: float | None = None,
    alpha_deg: float | None = None,
    s_ref_m2: float | None = None,
    c_ref_m: float | None = None,
    x_cg_m: float | None = None,
    wing_mesh: pv.PolyData | None = None,
    companion_surface_path: str | Path | None = None,
    n_streamlines: int = 24,
) -> CFDFieldDataset:
    """Read a VTK/VTU CFD file or results directory and normalize scalars, vectors, and streamlines."""
    raw_path = Path(filepath)
    if not raw_path.exists():
        raise FileNotFoundError(f"Fichier CFD introuvable : {raw_path}")

    companion_path = Path(companion_surface_path) if companion_surface_path is not None else None
    source_kind: Literal["volume", "surface", "hybrid"] = "surface"
    if raw_path.is_dir():
        picked = select_cfd_result_file(raw_path)
        if picked is None:
            raise FileNotFoundError(f"Aucun résultat CFD (.vtu / .vtk) trouvé dans : {raw_path}")
        path = Path(picked["path"])
        source_kind = picked["kind"]
        if companion_path is None and picked.get("companion_surface_path") is not None:
            companion_path = Path(picked["companion_surface_path"])
    else:
        path = raw_path
        if (
            companion_path is None
            and path.name == "flow.vtu"
            and (path.parent / "surface_flow.vtu").is_file()
            and (path.parent / "surface_flow.vtu").stat().st_size > 0
        ):
            companion_path = path.parent / "surface_flow.vtu"

    raw = pv.read(str(path))
    if isinstance(raw, pv.MultiBlock):
        blocks = [blk for blk in raw if blk is not None and blk.n_cells > 0]
        if not blocks:
            raise ValueError(f"Le fichier MultiBlock {path} ne contient aucun bloc non vide.")
        dataset = pv.merge(blocks, merge_points=False)
    else:
        dataset = raw

    if dataset.n_points == 0 or dataset.n_cells == 0:
        raise ValueError(f"Le fichier CFD {path} est vide.")

    fd_p = _read_scalar_field_data(dataset, "p_inf_pa")
    fd_rho = _read_scalar_field_data(dataset, "rho_inf_kg_m3")
    fd_u = _read_scalar_field_data(dataset, "v_inf_ms")
    fd_alpha = _read_scalar_field_data(dataset, "alpha_deg")
    fd_sref = _read_scalar_field_data(dataset, "s_ref_m2")
    fd_cref = _read_scalar_field_data(dataset, "c_ref_m")
    fd_xcg = _read_scalar_field_data(dataset, "x_cg_m")

    p_inf = float(p_inf_pa if p_inf_pa is not None else (fd_p if fd_p is not None else 100129.0))
    rho_inf = float(rho_inf_kg_m3 if rho_inf_kg_m3 is not None else (fd_rho if fd_rho is not None else 1.213))
    u_inf = float(u_inf_ms if u_inf_ms is not None else (fd_u if fd_u is not None else 16.0))
    alpha = float(alpha_deg if alpha_deg is not None else (fd_alpha if fd_alpha is not None else 3.0))
    s_ref = s_ref_m2 if s_ref_m2 is not None else fd_sref
    c_ref = c_ref_m if c_ref_m is not None else fd_cref
    xcg = float(x_cg_m if x_cg_m is not None else (fd_xcg if fd_xcg is not None else 0.18))

    volume_mesh: pv.DataSet | None = None
    streamlines_mesh: pv.PolyData | None = None

    if "region_id" in dataset.cell_data:
        source_kind = "hybrid"
        region_ids = np.asarray(dataset.cell_data["region_id"], dtype=int)
        skin_idx = np.where(region_ids == 1)[0]
        if skin_idx.size == 0:
            raise ValueError(f"Le fichier {path} contient region_id sans surface de peau (region_id == 1).")
        surface_raw = dataset.extract_cells(skin_idx).extract_surface(algorithm="dataset_surface")
        surface_mesh = _normalize_cfd_fields(surface_raw, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)

        stream_idx = np.where(region_ids == 2)[0]
        if stream_idx.size > 0:
            stream_raw = dataset.extract_cells(stream_idx).extract_surface(algorithm="dataset_surface")
            streamlines_mesh = _normalize_cfd_fields(stream_raw, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)
    else:
        has_3d_cells = False
        if not isinstance(dataset, pv.PolyData):
            cell_types = getattr(dataset, "celltypes", np.empty(0))
            if len(cell_types) > 0:
                has_3d_cells = bool(np.any(np.asarray(cell_types) >= 10))
        if has_3d_cells:
            source_kind = "volume"
            norm_vol = _normalize_cfd_fields(dataset, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)
            volume_mesh = norm_vol
            if companion_path is not None and companion_path.is_file() and companion_path.stat().st_size > 0:
                comp_surf = pv.read(str(companion_path)).extract_surface(algorithm="dataset_surface")
                surface_mesh = _normalize_cfd_fields(comp_surf, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)
            elif wing_mesh is not None:
                sampled = wing_mesh.sample(norm_vol)
                surface_mesh = _normalize_cfd_fields(sampled, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)
            else:
                surface_mesh = norm_vol.extract_surface(algorithm="dataset_surface")

            if "U" in norm_vol.point_data:
                vxmin, vxmax, vymin, vymax, vzmin, vzmax = (float(v) for v in norm_vol.bounds)
                if surface_mesh.n_cells > 0:
                    sxmin, sxmax, symin, symax, szmin, szmax = (float(v) for v in surface_mesh.bounds)
                else:
                    sxmin, sxmax, symin, symax, szmin, szmax = vxmin, vxmax, vymin, vymax, vzmin, vzmax
                wing_span = max(0.2, symax - symin)
                wing_chord = max(0.05, sxmax - sxmin)
                x_seed = max(vxmin + 0.05, sxmin - 0.30 * wing_chord)
                y_lo = max(vymin + 0.05, symin - 0.05 * wing_span)
                y_hi = min(vymax - 0.05, symax + 0.05 * wing_span)
                if y_hi <= y_lo:
                    y_lo, y_hi = vymin + 0.1 * (vymax - vymin), vymax - 0.1 * (vymax - vymin)
                z_seed = float(np.clip(0.5 * (szmin + szmax) + 0.02 * wing_chord, vzmin + 0.02, vzmax - 0.02))
                seed_line = pv.Line(
                    (x_seed, y_lo, z_seed),
                    (x_seed, y_hi, z_seed),
                    resolution=max(4, int(n_streamlines) - 1),
                )
                sl = norm_vol.streamlines_from_source(
                    seed_line,
                    vectors="U",
                    integration_direction="both",
                    max_length=max(1.5, 4.0 * max(wing_span, wing_chord)),
                )
                if sl.n_cells > 0:
                    streamlines_mesh = _normalize_cfd_fields(sl, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)
        else:
            source_kind = "surface"
            surf_raw = (
                dataset if isinstance(dataset, pv.PolyData) else dataset.extract_surface(algorithm="dataset_surface")
            )
            surface_mesh = _normalize_cfd_fields(surf_raw, p_inf_pa=p_inf, rho_inf_kg_m3=rho_inf, u_inf_ms=u_inf)

    fd_cl = _read_scalar_field_data(dataset, "CL")
    fd_cd = _read_scalar_field_data(dataset, "CD")
    fd_cm = _read_scalar_field_data(dataset, "Cm")
    if fd_cl is not None and fd_cd is not None and fd_cm is not None:
        fd_fin = _read_scalar_field_data(dataset, "finesse")
        global_metrics = {
            "CL": fd_cl,
            "CD": fd_cd,
            "Cm": fd_cm,
            "finesse": fd_fin if fd_fin is not None else (fd_cl / fd_cd if fd_cd > 1e-9 else 0.0),
            "alpha_deg": alpha,
            "v_inf_ms": u_inf,
            "p_inf_pa": p_inf,
            "rho_inf_kg_m3": rho_inf,
        }
    else:
        global_metrics = integrate_surface_forces(
            surface_mesh,
            rho_inf_kg_m3=rho_inf,
            u_inf_ms=u_inf,
            alpha_deg=alpha,
            s_ref_m2=s_ref,
            c_ref_m=c_ref,
            x_cg_m=xcg,
        )
        global_metrics["p_inf_pa"] = p_inf

    scalars = [k for k in ("Cp", "p", "Mach", "U_mag", "tau_w_mag") if k in surface_mesh.point_data]
    vectors = [k for k in ("U", "wall_friction") if k in surface_mesh.point_data]
    vol_cells = int(volume_mesh.n_cells) if volume_mesh is not None else 0
    surf_cells = int(surface_mesh.n_cells) if surface_mesh is not None else 0
    return CFDFieldDataset(
        surface_mesh=surface_mesh,
        streamlines_mesh=streamlines_mesh,
        volume_mesh=volume_mesh,
        available_scalars=scalars,
        available_vectors=vectors,
        global_metrics=global_metrics,
        source_path=str(path),
        source_kind=source_kind,
        volume_n_cells=vol_cells,
        surface_n_cells=surf_cells,
    )


def generate_synthetic_cfd_vtu(
    design: Any,
    output_path: str | Path | None = None,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float = 0.0,
    alpha_deg: float = 3.0,
    v_inf_ms: float = 16.0,
    altitude_m: float = 100.0,
    x_cg_m: float | None = None,
    n_streamlines: int = 26,
    override_summary: Mapping[str, Any] | None = None,
) -> pv.UnstructuredGrid:
    """Generate a lightweight synthetic RANS k-omega SST VTU dataset with skin Cp, friction, and 3D streamlines."""
    from .aero import isa, profile_cd0

    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
    )
    pf = planform(wing_design)
    eff_mission = mission or Mission(
        thickness_ratio=thickness_ratio,
        altitude_m=float(altitude_m),
        v_cruise=float(v_inf_ms),
    )
    xcg = float(x_cg_m) if (x_cg_m is not None and np.isfinite(x_cg_m)) else 0.30 * float(pf.c[0])

    # Compute physically calibrated aerodynamic reference metrics via VLM + viscous drag
    t_inf = 288.15 - 0.0065 * float(altitude_m)
    p_inf = float(101325.0 * (t_inf / 288.15) ** 5.25588)
    rho_inf, mu_inf = isa(float(altitude_m))
    q_inf = 0.5 * rho_inf * float(v_inf_ms) ** 2

    if override_summary is not None and all(k in override_summary for k in ("CL", "CD", "Cm")):
        cl_target = float(override_summary["CL"])
        cd_target = float(override_summary["CD"])
        cm_target = float(override_summary["Cm"])
    else:
        airplane = build_airplane_3d(
            wing_design,
            mission=eff_mission,
            winglets=resolved_winglets,
            dihedral_deg=resolved_dihedral,
        )
        airplane.xyz_ref = [xcg, 0.0, 0.0]
        op = asb.OperatingPoint(
            atmosphere=asb.Atmosphere(altitude=float(altitude_m)),
            velocity=float(v_inf_ms),
            alpha=float(alpha_deg),
            beta=0.0,
        )
        vlm_res = asb.VortexLatticeMethod(
            airplane=airplane,
            op_point=op,
            spanwise_resolution=6,
            chordwise_resolution=4,
        ).run()
        cl_vlm = float(np.asarray(vlm_res["CL"]).reshape(-1)[0])
        cdi_vlm = float(np.asarray(vlm_res.get("CD", vlm_res.get("CDi", 0.0))).reshape(-1)[0])
        cm_vlm = float(np.asarray(vlm_res["Cm"]).reshape(-1)[0])
        cd0 = float(profile_cd0(pf, eff_mission, float(v_inf_ms))[0])
        cl_target = 0.94 * cl_vlm
        cd_target = 1.08 * cd0 + max(0.0, 1.05 * cdi_vlm + 0.0025 * (cl_target**2))
        cm_target = 0.96 * cm_vlm

    finesse_target = float(cl_target / cd_target) if cd_target > 1e-9 else 0.0

    # Build clean wing surface mesh (including winglets if enabled)
    surf = build_wing_mesh(
        wing_design,
        mission=eff_mission,
        winglets=resolved_winglets,
        dihedral_deg=resolved_dihedral,
        minimum_airfoil_TE_thickness=DEFAULT_MIN_TE_THICKNESS,
    )
    pts = np.asarray(surf.points, dtype=float)
    pt_norms = np.asarray(surf.point_data["Normals"], dtype=float)
    half_span = 0.5 * float(pf.span)
    y_abs = np.abs(pts[:, 1])
    y_clamped = np.clip(y_abs, 0.0, half_span)
    c_loc = np.interp(y_clamped, pf.y, pf.c)
    x_le_loc = np.interp(y_clamped, pf.y, pf.x_le)
    xi = np.clip((pts[:, 0] - x_le_loc) / np.maximum(c_loc, 1e-4), 0.0, 1.0)

    ell = np.sqrt(np.clip(1.0 - (y_clamped / max(half_span, 1e-4)) ** 2, 0.05, 1.0))
    load_scale = max(0.25, abs(cl_target) / 0.35)
    nz = pt_norms[:, 2]
    upper_weight = 0.5 * (1.0 + np.tanh(3.5 * nz))

    cp_stag = 0.95 * np.exp(-xi / 0.025)
    cp_upper = -1.25 * load_scale * ell * (xi**0.25) * np.exp(-2.8 * xi) + 0.22 * (xi**3)
    cp_lower = 0.32 * load_scale * ell * np.exp(-1.8 * xi) + 0.08 * (1.0 - xi)
    cp_skin = cp_stag + (1.0 - np.exp(-xi / 0.03)) * (upper_weight * cp_upper + (1.0 - upper_weight) * cp_lower)

    if resolved_winglets is not None and resolved_winglets.enabled:
        wl_mask = (y_abs > half_span - 1e-4) & (pts[:, 2] > 0.005)
        wl_side = np.sign(pts[:, 1]) * pt_norms[:, 1]
        cp_skin[wl_mask] = cp_stag[wl_mask] - 0.38 * load_scale * wl_side[wl_mask] * np.exp(-2.2 * xi[wl_mask])

    p_skin = p_inf + cp_skin * q_inf

    alpha_rad = float(np.radians(alpha_deg))
    u_dir_inf = np.array([np.cos(alpha_rad), 0.0, np.sin(alpha_rad)], dtype=float)
    dot_un = np.sum(pt_norms * u_dir_inf[None, :], axis=1, keepdims=True)
    u_tan = u_dir_inf[None, :] - dot_un * pt_norms
    u_tan_norm = np.linalg.norm(u_tan, axis=1, keepdims=True)
    u_tan = np.divide(u_tan, u_tan_norm, out=np.broadcast_to(u_dir_inf, u_tan.shape).copy(), where=u_tan_norm > 1e-8)

    u_mag_skin = float(v_inf_ms) * np.sqrt(np.clip(1.0 - cp_skin, 0.04, 2.5))
    u_skin = u_tan * u_mag_skin[:, None]
    re_loc = np.clip(rho_inf * float(v_inf_ms) * c_loc / mu_inf, 1e4, None)
    cf_loc = 0.058 * (re_loc**-0.2)
    tau_skin = (0.5 * rho_inf * cf_loc * (u_mag_skin**2))[:, None] * u_tan

    surf.point_data["Cp"] = cp_skin
    surf.point_data["p"] = p_skin
    surf.point_data["U"] = u_skin
    surf.point_data["U_mag"] = u_mag_skin
    surf.point_data["wall_friction"] = tau_skin
    surf.point_data["tau_w_mag"] = np.linalg.norm(tau_skin, axis=1)
    surf.cell_data["region_id"] = np.ones(surf.n_cells, dtype=np.int32)

    # Lightweight 3D velocity grid for realistic streamlines around main wing & winglets
    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in surf.bounds)
    dx_dom = max(0.4, xmax - xmin)
    pad_x_up = 0.55 * float(pf.c[0])
    pad_x_dn = 1.35 * float(pf.c[0])
    pad_y = 0.18 * float(pf.span)
    pad_z = max(0.18, 0.25 * float(pf.span))

    nx, ny, nz_grid = 28, 36, 20
    gx0, gx1 = xmin - pad_x_up, xmax + pad_x_dn
    gy0, gy1 = ymin - pad_y, ymax + pad_y
    gz0, gz1 = zmin - pad_z, zmax + pad_z
    grid = pv.ImageData(
        dimensions=(nx, ny, nz_grid),
        spacing=((gx1 - gx0) / (nx - 1), (gy1 - gy0) / (ny - 1), (gz1 - gz0) / (nz_grid - 1)),
        origin=(gx0, gy0, gz0),
    )
    gpts = np.asarray(grid.points, dtype=float)
    gy_c = np.clip(np.abs(gpts[:, 1]), 0.0, half_span)
    gx_v = np.interp(gy_c, pf.y, pf.x_le) + 0.25 * np.interp(gy_c, pf.y, pf.c)
    gz_v = gy_c * float(np.tan(np.radians(resolved_dihedral)))

    dx_v = gpts[:, 0] - gx_v
    dz_v = gpts[:, 2] - gz_v
    r2_bound = dx_v**2 + dz_v**2 + (0.08 * float(pf.mac)) ** 2
    gamma_bound = 0.5 * float(v_inf_ms) * float(pf.mac) * max(0.15, abs(cl_target))
    span_decay = np.exp(-(np.maximum(0.0, np.abs(gpts[:, 1]) - half_span) ** 2) / (0.08 * float(pf.span)) ** 2)
    u_bound_x = (gamma_bound / (2.0 * np.pi)) * (dz_v / r2_bound) * span_decay
    u_bound_z = -(gamma_bound / (2.0 * np.pi)) * (dx_v / r2_bound) * span_decay

    # Tip / winglet trailing vortices (Lamb-Oseen) producing 3D tip roll-up
    tip_x_q = float(pf.x_le[-1]) + 0.25 * float(pf.c[-1])
    tip_z = half_span * float(np.tan(np.radians(resolved_dihedral)))
    if resolved_winglets is not None and resolved_winglets.enabled:
        tip_y = half_span + float(resolved_winglets.height_m) / float(
            np.tan(np.radians(resolved_winglets.cant_angle_deg))
        )
        tip_z += float(resolved_winglets.height_m)
    else:
        tip_y = half_span
    rc2 = (0.055 * float(pf.span)) ** 2
    gamma_tip = 0.65 * gamma_bound
    stream_factor = 0.5 * (1.0 + np.tanh((gpts[:, 0] - tip_x_q) / (0.15 * float(pf.mac))))

    dy_r, dz_r = gpts[:, 1] - tip_y, gpts[:, 2] - tip_z
    r2_r = dy_r**2 + dz_r**2 + rc2
    dy_l, dz_l = gpts[:, 1] + tip_y, gpts[:, 2] - tip_z
    r2_l = dy_l**2 + dz_l**2 + rc2

    u_tip_y = stream_factor * (gamma_tip / (2.0 * np.pi)) * (-dz_r / r2_r + dz_l / r2_l)
    u_tip_z = stream_factor * (gamma_tip / (2.0 * np.pi)) * (dy_r / r2_r - dy_l / r2_l)

    u_grid = np.column_stack(
        [
            float(v_inf_ms) * np.cos(alpha_rad) + u_bound_x,
            u_tip_y,
            float(v_inf_ms) * np.sin(alpha_rad) + u_bound_z + u_tip_z,
        ]
    )
    grid.point_data["U"] = u_grid

    n_main = max(8, round(0.6 * n_streamlines))
    n_tip = max(3, round(0.2 * n_streamlines))
    x_seed_main = xmin - 0.35 * float(pf.c[0])
    rake_main = pv.Line(
        (x_seed_main, -0.82 * half_span, 0.015 * float(pf.mac)),
        (x_seed_main, 0.82 * half_span, 0.015 * float(pf.mac)),
        resolution=n_main - 1,
    )
    rake_right = pv.Line(
        (float(pf.x_le[-1]) - 0.35 * float(pf.c[-1]), 0.88 * tip_y, tip_z - 0.06),
        (float(pf.x_le[-1]) - 0.35 * float(pf.c[-1]), 1.06 * tip_y, tip_z + 0.04),
        resolution=n_tip - 1,
    )
    rake_left = pv.Line(
        (float(pf.x_le[-1]) - 0.35 * float(pf.c[-1]), -1.06 * tip_y, tip_z + 0.04),
        (float(pf.x_le[-1]) - 0.35 * float(pf.c[-1]), -0.88 * tip_y, tip_z - 0.06),
        resolution=n_tip - 1,
    )
    seeds = pv.merge([rake_main, rake_right, rake_left], merge_points=False)
    streamlines = grid.streamlines_from_source(
        seeds,
        vectors="U",
        integration_direction="forward",
        max_length=1.8 * dx_dom + 1.2 * float(pf.c[0]),
    )
    sl_pts = np.asarray(streamlines.points, dtype=float)
    sl_u = np.asarray(streamlines.point_data["U"], dtype=float)
    sl_umag = np.linalg.norm(sl_u, axis=1)
    sl_cp = 1.0 - (sl_umag / float(v_inf_ms)) ** 2
    streamlines.point_data["Cp"] = sl_cp
    streamlines.point_data["p"] = p_inf + sl_cp * q_inf
    streamlines.point_data["U_mag"] = sl_umag
    streamlines.point_data["wall_friction"] = np.zeros_like(sl_u)
    streamlines.point_data["tau_w_mag"] = np.zeros(len(sl_pts), dtype=float)
    if "Normals" not in streamlines.point_data:
        streamlines.point_data["Normals"] = np.tile([0.0, 0.0, 1.0], (len(sl_pts), 1))
    streamlines.cell_data["region_id"] = np.full(streamlines.n_cells, 2, dtype=np.int32)

    # Keep only aligned point/cell arrays for clean VTU merge
    keep_point_keys = ("Cp", "p", "U", "U_mag", "wall_friction", "tau_w_mag")
    surf_clean = surf.copy(deep=True)
    for k in list(surf_clean.point_data.keys()):
        if k not in keep_point_keys:
            del surf_clean.point_data[k]
    for k in list(surf_clean.cell_data.keys()):
        if k != "region_id":
            del surf_clean.cell_data[k]

    sl_clean = streamlines.copy(deep=True)
    for k in list(sl_clean.point_data.keys()):
        if k not in keep_point_keys:
            del sl_clean.point_data[k]
    for k in list(sl_clean.cell_data.keys()):
        if k != "region_id":
            del sl_clean.cell_data[k]

    combined = pv.merge(
        [surf_clean.cast_to_unstructured_grid(), sl_clean.cast_to_unstructured_grid()], merge_points=False
    )
    combined.field_data["CL"] = np.array([cl_target], dtype=float)
    combined.field_data["CD"] = np.array([cd_target], dtype=float)
    combined.field_data["Cm"] = np.array([cm_target], dtype=float)
    combined.field_data["finesse"] = np.array([finesse_target], dtype=float)
    combined.field_data["alpha_deg"] = np.array([float(alpha_deg)], dtype=float)
    combined.field_data["v_inf_ms"] = np.array([float(v_inf_ms)], dtype=float)
    combined.field_data["p_inf_pa"] = np.array([p_inf], dtype=float)
    combined.field_data["rho_inf_kg_m3"] = np.array([rho_inf], dtype=float)
    combined.field_data["s_ref_m2"] = np.array([float(pf.S)], dtype=float)
    combined.field_data["c_ref_m"] = np.array([float(pf.mac)], dtype=float)
    combined.field_data["x_cg_m"] = np.array([xcg], dtype=float)

    if output_path is not None:
        out = Path(output_path)
        out.parent.mkdir(parents=True, exist_ok=True)
        combined.save(str(out), binary=True)
    return cast(pv.UnstructuredGrid, combined)


def _check_and_orient_su2_mesh(
    su2_path: Path,
    *,
    fix_in_place: bool = False,
) -> dict[str, Any]:
    """Validate (and optionally fix in place) SU2 tetrahedra signed volumes and boundary face normals."""
    lines = su2_path.read_text(encoding="utf-8", errors="replace").splitlines(keepends=True)
    n_lines = len(lines)
    idx = 0

    points: list[list[float]] = []
    tet_rows: list[tuple[int, int, int, int, int]] = []  # (line_idx, v0, v1, v2, v3)
    marker_faces: list[tuple[str, int, int, int, int]] = []  # (tag, line_idx, v0, v1, v2)

    while idx < n_lines:
        stripped = lines[idx].strip()
        if not stripped or stripped.startswith("%"):
            idx += 1
            continue
        if stripped.startswith("NELEM="):
            nelem = int(stripped.split("=", 1)[1].strip().split()[0])
            for k in range(nelem):
                li = idx + 1 + k
                if li >= n_lines:
                    break
                parts = lines[li].split()
                if len(parts) >= 5 and int(parts[0]) == 10:
                    tet_rows.append((li, int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
            idx += 1 + nelem
            continue
        if stripped.startswith("NPOIN="):
            npoin = int(stripped.split("=", 1)[1].strip().split()[0])
            for k in range(npoin):
                li = idx + 1 + k
                if li >= n_lines:
                    break
                parts = lines[li].split()
                if len(parts) >= 3:
                    points.append([float(parts[0]), float(parts[1]), float(parts[2])])
            idx += 1 + npoin
            continue
        if stripped.startswith("MARKER_TAG="):
            tag = stripped.split("=", 1)[1].strip()
            if idx + 1 < n_lines and lines[idx + 1].strip().startswith("MARKER_ELEMS="):
                ne_mark = int(lines[idx + 1].strip().split("=", 1)[1].strip().split()[0])
                for k in range(ne_mark):
                    li = idx + 2 + k
                    if li >= n_lines:
                        break
                    parts = lines[li].split()
                    if len(parts) >= 4 and int(parts[0]) == 5:
                        marker_faces.append((tag, li, int(parts[1]), int(parts[2]), int(parts[3])))
                idx += 2 + ne_mark
                continue
        idx += 1

    if not points or not tet_rows:
        zero_bounds = (0.0, 0.0, 0.0, 0.0, 0.0, 0.0)
        return {
            "n_negative_volume_tets": 0,
            "n_zero_volume_tets": 0,
            "neg_tets": 0,
            "zero_tets": 0,
            "min_tet_volume": 0.0,
            "n_misoriented_boundary_faces": 0,
            "bad_faces": 0,
            "wall_bad_faces": 0,
            "n_reoriented_tets": 0,
            "n_reoriented_faces": 0,
            "bounds": zero_bounds,
            "wall_bounds": zero_bounds,
        }

    pts_arr = np.asarray(points, dtype=float)
    overall_bounds = (
        float(np.min(pts_arr[:, 0])),
        float(np.max(pts_arr[:, 0])),
        float(np.min(pts_arr[:, 1])),
        float(np.max(pts_arr[:, 1])),
        float(np.min(pts_arr[:, 2])),
        float(np.max(pts_arr[:, 2])),
    )
    wall_verts = sorted({v for tag, _, a, b, c in marker_faces if tag == "WALL" for v in (a, b, c)})
    if wall_verts:
        wall_pts = pts_arr[wall_verts]
        wall_bounds = (
            float(np.min(wall_pts[:, 0])),
            float(np.max(wall_pts[:, 0])),
            float(np.min(wall_pts[:, 1])),
            float(np.max(wall_pts[:, 1])),
            float(np.min(wall_pts[:, 2])),
            float(np.max(wall_pts[:, 2])),
        )
    else:
        wall_bounds = overall_bounds

    tet_idx = np.asarray([[v0, v1, v2, v3] for _, v0, v1, v2, v3 in tet_rows], dtype=np.int64)
    p0 = pts_arr[tet_idx[:, 0]]
    p1 = pts_arr[tet_idx[:, 1]]
    p2 = pts_arr[tet_idx[:, 2]]
    p3 = pts_arr[tet_idx[:, 3]]
    signed_vols = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0

    neg_mask = signed_vols < 0.0
    zero_mask = signed_vols == 0.0
    n_reoriented_tets = 0

    if fix_in_place and np.any(neg_mask):
        for i in np.flatnonzero(neg_mask):
            li, v0, v1, v2, v3 = tet_rows[int(i)]
            parts = lines[li].split()
            parts[2], parts[3] = parts[3], parts[2]
            ending = "\n" if lines[li].endswith("\n") else ""
            lines[li] = " ".join(parts) + ending
            tet_rows[int(i)] = (li, v0, v2, v1, v3)
            signed_vols[int(i)] = -signed_vols[int(i)]
            n_reoriented_tets += 1
        neg_mask = signed_vols < 0.0

    # Map each boundary-touching triangular face to the 4th opposite vertex of its fluid tetrahedron
    boundary_verts = {v for _, _, a, b, c in marker_faces for v in (a, b, c)}
    face_to_opp: dict[tuple[int, int, int], int] = {}
    for _, v0, v1, v2, v3 in tet_rows:
        if ((v0 in boundary_verts) + (v1 in boundary_verts) + (v2 in boundary_verts) + (v3 in boundary_verts)) >= 3:
            for tri, opp in (((v0, v1, v2), v3), ((v0, v1, v3), v2), ((v0, v2, v3), v1), ((v1, v2, v3), v0)):
                s0, s1, s2 = sorted(tri)
                face_to_opp[(s0, s1, s2)] = opp

    n_misoriented_faces = 0
    n_wall_misoriented_faces = 0
    n_reoriented_faces = 0
    for _tag, li, a, b, c in marker_faces:
        s0, s1, s2 = sorted((a, b, c))
        opp_v = face_to_opp.get((s0, s1, s2))
        if opp_v is None:
            continue
        pa, pb, pc, popp = pts_arr[a], pts_arr[b], pts_arr[c], pts_arr[opp_v]
        # SU2 expects boundary face normals to point into the fluid domain (toward the opposite tet vertex)
        dot_inward = float(np.dot(np.cross(pb - pa, pc - pa), popp - pa))
        if dot_inward <= 0.0:
            if fix_in_place and dot_inward < 0.0:
                parts = lines[li].split()
                parts[2], parts[3] = parts[3], parts[2]
                ending = "\n" if lines[li].endswith("\n") else ""
                lines[li] = " ".join(parts) + ending
                n_reoriented_faces += 1
            else:
                n_misoriented_faces += 1
                if _tag == "WALL":
                    n_wall_misoriented_faces += 1

    if fix_in_place and (n_reoriented_tets > 0 or n_reoriented_faces > 0):
        tmp_path = su2_path.with_suffix(".su2.tmp")
        tmp_path.write_text("".join(lines), encoding="utf-8")
        tmp_path.replace(su2_path)

    n_neg = int(np.sum(neg_mask))
    n_zero = int(np.sum(zero_mask))
    return {
        "n_negative_volume_tets": n_neg,
        "n_zero_volume_tets": n_zero,
        "neg_tets": n_neg,
        "zero_tets": n_zero,
        "min_tet_volume": float(np.min(signed_vols)) if signed_vols.size else 0.0,
        "n_misoriented_boundary_faces": int(n_misoriented_faces),
        "bad_faces": int(n_misoriented_faces),
        "wall_bad_faces": int(n_wall_misoriented_faces),
        "n_reoriented_tets": int(n_reoriented_tets),
        "n_reoriented_faces": int(n_reoriented_faces),
        "bounds": overall_bounds,
        "wall_bounds": wall_bounds,
    }


def inspect_su2_mesh(
    su2_path: str | Path,
    *,
    check_orientation: bool = True,
) -> dict[str, Any]:
    """Parse an ASCII SU2 mesh header and return element, point, marker, and orientation metrics."""
    path = Path(su2_path)
    if not path.exists():
        raise FileNotFoundError(f"Maillage SU2 introuvable : {path}")
    file_size = int(path.stat().st_size)
    if file_size <= 0:
        raise ValueError(f"Le maillage SU2 est vide (0 octet) : {path}")

    ndime = 0
    nelem = 0
    npoin = 0
    nmark = 0
    markers: dict[str, int] = {}
    current_tag: str | None = None

    with path.open("r", encoding="utf-8", errors="replace") as fh:
        for raw_line in fh:
            line = raw_line.strip()
            if not line or line.startswith("%"):
                continue
            if line.startswith("NDIME="):
                ndime = int(line.split("=", 1)[1].strip())
            elif line.startswith("NELEM="):
                nelem = int(line.split("=", 1)[1].strip().split()[0])
            elif line.startswith("NPOIN="):
                npoin = int(line.split("=", 1)[1].strip().split()[0])
            elif line.startswith("NMARK="):
                nmark = int(line.split("=", 1)[1].strip().split()[0])
            elif line.startswith("MARKER_TAG="):
                current_tag = line.split("=", 1)[1].strip()
                markers.setdefault(current_tag, 0)
            elif line.startswith("MARKER_ELEMS=") and current_tag is not None:
                markers[current_tag] = int(line.split("=", 1)[1].strip().split()[0])
                current_tag = None

    result: dict[str, Any] = {
        "path": str(path),
        "file_size_bytes": file_size,
        "ndime": ndime,
        "nelem": nelem,
        "npoin": npoin,
        "nmark": nmark,
        "markers": markers,
    }
    if check_orientation:
        result.update(_check_and_orient_su2_mesh(path, fix_in_place=False))
    return result


def _add_farfield_box_geo(
    gmsh_mod: Any,
    center: tuple[float, float, float],
    radius: float,
    far_size: float,
) -> list[int]:
    """Create the six planar faces of the outer fluid farfield box in gmsh.model.geo."""
    cx, cy, cz = center
    x0, x1 = cx - radius, cx + radius
    y0, y1 = cy - radius, cy + radius
    z0, z1 = cz - radius, cz + radius

    pts = [gmsh_mod.model.geo.addPoint(x, y, z, far_size) for z in (z0, z1) for y in (y0, y1) for x in (x0, x1)]
    edges = [
        gmsh_mod.model.geo.addLine(pts[0], pts[1]),
        gmsh_mod.model.geo.addLine(pts[1], pts[3]),
        gmsh_mod.model.geo.addLine(pts[3], pts[2]),
        gmsh_mod.model.geo.addLine(pts[2], pts[0]),
        gmsh_mod.model.geo.addLine(pts[4], pts[5]),
        gmsh_mod.model.geo.addLine(pts[5], pts[7]),
        gmsh_mod.model.geo.addLine(pts[7], pts[6]),
        gmsh_mod.model.geo.addLine(pts[6], pts[4]),
        gmsh_mod.model.geo.addLine(pts[0], pts[4]),
        gmsh_mod.model.geo.addLine(pts[1], pts[5]),
        gmsh_mod.model.geo.addLine(pts[3], pts[7]),
        gmsh_mod.model.geo.addLine(pts[2], pts[6]),
    ]
    loops = [
        [-edges[0], -edges[3], -edges[2], -edges[1]],
        [edges[4], edges[5], edges[6], edges[7]],
        [edges[0], edges[9], -edges[4], -edges[8]],
        [edges[1], edges[10], -edges[5], -edges[9]],
        [edges[2], edges[11], -edges[6], -edges[10]],
        [edges[3], edges[8], -edges[7], -edges[11]],
    ]
    return [gmsh_mod.model.geo.addPlaneSurface([gmsh_mod.model.geo.addCurveLoop(loop)]) for loop in loops]


def _surface_sample_point_and_type(gmsh_mod: Any, tag: int) -> tuple[np.ndarray, str]:
    """Evaluate a point strictly on OCC/Gmsh surface `tag` at its parametric midpoint and return (xyz, type)."""
    u_min, u_max = gmsh_mod.model.getParametrizationBounds(2, int(tag))
    u_mid = 0.5 * (float(u_min[0]) + float(u_max[0]))
    v_mid = 0.5 * (float(u_min[1]) + float(u_max[1]))
    pt = np.asarray(gmsh_mod.model.getValue(2, int(tag), [u_mid, v_mid]), dtype=float)
    stype = str(gmsh_mod.model.getType(2, int(tag)))
    return pt, stype


def _classify_occ_fluid_boundaries(
    gmsh_mod: Any,
    boundary_surfs: Sequence[tuple[int, int]],
    *,
    domain_center: tuple[float, float, float],
    domain_radius: float,
    prop_cfg: PropellerConfig | None,
    x_te_val: float,
    tail: TailConfig | None,
    jet_cfg: JetConfig | None,
    disk_thickness: float = 0.005,
    classify_jet_ports: bool = False,
) -> dict[str, list[int]]:
    """Classify post-CSG 2D fluid boundary faces into farfield, wall, actuator-disk, and optional jet ports."""
    cx, cy, cz = domain_center
    far_surfs: list[int] = []
    wall_surfs: list[int] = []
    actdisk_inlet_surfs: list[int] = []
    actdisk_outlet_surfs: list[int] = []
    actdisk_rim_surfs: list[int] = []
    jet_inlet_surfs: list[int] = []
    jet_outlet_surfs: list[int] = []

    tail_active = tail is not None and tail.enabled
    tail_ext = float(tail.length_m) if (tail_active and tail is not None) else 0.0
    tail_z = float(tail.z_offset_m) if (tail_active and tail is not None) else 0.0

    jet_active = jet_cfg is not None and jet_cfg.enabled
    prop_active = (prop_cfg is not None and prop_cfg.enabled) and not jet_active

    disk_center: np.ndarray | None = None
    axis_vec: np.ndarray | None = None
    radius = 0.0
    half_t = 0.5 * float(disk_thickness)
    disk_bbox: tuple[float, float, float, float, float, float] | None = None
    if prop_active and prop_cfg is not None:
        xc = float(x_te_val) + tail_ext + float(prop_cfg.x_clearance_m)
        zc = tail_z + float(prop_cfg.z_offset_m)
        tilt_rad = float(np.radians(float(prop_cfg.thrust_tilt_deg)))
        axis_vec = np.array([float(np.cos(tilt_rad)), 0.0, float(np.sin(tilt_rad))], dtype=float)
        disk_center = np.array([xc, 0.0, zc], dtype=float)
        radius = 0.5 * float(prop_cfg.diameter_m)
        hx = abs(float(axis_vec[0])) * half_t + radius * float(np.sqrt(max(0.0, 1.0 - float(axis_vec[0]) ** 2)))
        hy = radius
        hz = abs(float(axis_vec[2])) * half_t + radius * float(np.sqrt(max(0.0, 1.0 - float(axis_vec[2]) ** 2)))
        pad = 2.0e-3
        disk_bbox = (xc - hx - pad, -hy - pad, zc - hz - pad, xc + hx + pad, hy + pad, zc + hz + pad)

    jet_geom: tuple[np.ndarray, np.ndarray, float, float, float, float] | None = None
    if classify_jet_ports and jet_active and jet_cfg is not None:
        j_len = float(jet_cfg.nacelle_length_m)
        x_ex = float(x_te_val) + tail_ext + float(jet_cfg.x_offset_m)
        x_in = x_ex - j_len
        z_j = tail_z + float(jet_cfg.z_offset_m)
        j_tilt = float(np.radians(float(jet_cfg.thrust_tilt_deg)))
        j_axis = np.array([float(np.cos(j_tilt)), 0.0, float(np.sin(j_tilt))], dtype=float)
        j_mid = np.array([0.5 * (x_in + x_ex), 0.0, z_j], dtype=float)
        jet_geom = (
            j_mid,
            j_axis,
            j_len,
            0.5 * float(jet_cfg.inlet_diameter_m),
            0.5 * float(jet_cfg.exhaust_diameter_m),
            z_j,
        )

    for dim, raw_tag in boundary_surfs:
        if dim != 2:
            continue
        tag = int(raw_tag)
        bx0, by0, bz0, bx1, by1, bz1 = gmsh_mod.model.getBoundingBox(2, tag)
        max_dist = max(abs(bx0 - cx), abs(bx1 - cx), abs(by0 - cy), abs(by1 - cy), abs(bz0 - cz), abs(bz1 - cz))
        if max_dist > 0.75 * float(domain_radius):
            far_surfs.append(tag)
            continue

        if disk_center is not None and axis_vec is not None and disk_bbox is not None:
            dx0, dy0, dz0, dx1, dy1, dz1 = disk_bbox
            if bx0 >= dx0 and bx1 <= dx1 and by0 >= dy0 and by1 <= dy1 and bz0 >= dz0 and bz1 <= dz1:
                pt, stype = _surface_sample_point_and_type(gmsh_mod, tag)
                rel = pt - disk_center
                proj = float(np.dot(rel, axis_vec))
                radial = float(np.linalg.norm(rel - proj * axis_vec))
                if stype == "Plane" and abs(proj + half_t) <= 6.0e-4 and radial <= radius + 6.0e-4:
                    actdisk_inlet_surfs.append(tag)
                    continue
                if stype == "Plane" and abs(proj - half_t) <= 6.0e-4 and radial <= radius + 6.0e-4:
                    actdisk_outlet_surfs.append(tag)
                    continue
                if abs(proj) <= half_t + 6.0e-4 and abs(radial - radius) <= 1.2e-3:
                    actdisk_rim_surfs.append(tag)
                    continue

        if jet_geom is not None:
            j_mid, j_axis, j_len, r_in, r_ex, _z_j = jet_geom
            j_pt, _ = _surface_sample_point_and_type(gmsh_mod, tag)
            j_rel = j_pt - j_mid
            if jet_cfg is not None and jet_cfg.pair_spacing_m:
                j_rel[1] = abs(j_rel[1]) - jet_cfg.pair_spacing_m / 2
            j_s = float(np.dot(j_rel, j_axis))
            j_rad = float(np.linalg.norm(j_rel - j_s * j_axis))
            if (-0.5 * j_len - 2e-3) <= j_s <= (-0.5 * j_len + 0.22 * j_len) and j_rad <= 0.99 * r_in:
                jet_inlet_surfs.append(tag)
                continue
            if (0.5 * j_len - 0.24 * j_len) <= j_s <= (0.5 * j_len + 2e-3) and j_rad <= 0.99 * r_ex:
                jet_outlet_surfs.append(tag)
                continue

        wall_surfs.append(tag)

    return {
        "farfield": far_surfs,
        "wall": wall_surfs,
        "actdisk_inlet": actdisk_inlet_surfs,
        "actdisk_outlet": actdisk_outlet_surfs,
        "actdisk_rim": actdisk_rim_surfs,
        "jet_inlet": jet_inlet_surfs,
        "jet_outlet": jet_outlet_surfs,
    }


def generate_volume_mesh(
    stl_path: str | Path,
    output_su2_path: str | Path,
    farfield_radius: float = 10.0,
    *,
    wall_mesh_size: float | None = None,
    farfield_mesh_size: float | None = None,
    wall_marker: str = "WALL",
    farfield_marker: str = "FARFIELD",
    fluid_marker: str = "FLUID",
    algorithm_3d: int = 1,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    x_te_root: float | None = None,
    actdisk_inlet_marker: str = "actdisk_inlet",
    actdisk_outlet_marker: str = "actdisk_outlet",
    actdisk_rim_marker: str = "actdisk_rim",
    jet_inlet_marker: str | None = None,
    jet_outlet_marker: str | None = None,
) -> Path:
    """Generate a 3D CFD tetrahedral fluid volume mesh (.su2) around a watertight wing STL via Gmsh."""
    stl = Path(stl_path)
    if not stl.exists():
        raise FileNotFoundError(f"Fichier STL introuvable : {stl}")
    if stl.stat().st_size <= 0:
        raise ValueError(f"Le fichier STL est vide : {stl}")

    far_factor = float(farfield_radius)
    if not np.isfinite(far_factor) or far_factor <= 1.0:
        raise ValueError(f"farfield_radius doit être fini et > 1.0 (reçu {farfield_radius!r}).")

    if not wall_marker or not farfield_marker:
        raise ValueError("Les marqueurs wall_marker et farfield_marker doivent être non vides.")

    tail_cfg = _resolve_tail_config(tail)
    tail_active = tail_cfg is not None and tail_cfg.enabled
    jet_cfg = _resolve_jet_config(jet)
    jet_active = jet_cfg is not None and jet_cfg.enabled
    prop_cfg = _resolve_propeller_config(propeller)
    prop_active = (prop_cfg is not None and prop_cfg.enabled) and not jet_active

    surf_probe = pv.read(str(stl))
    if surf_probe.n_cells <= 0 or surf_probe.n_points <= 0:
        raise ValueError(f"Le maillage STL ne contient aucune face valide : {stl}")
    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in surf_probe.bounds)
    if not all(np.isfinite(v) for v in (xmin, xmax, ymin, ymax, zmin, zmax)):
        raise ValueError(f"Bornes STL non finies : {stl}")

    tail_ext = float(tail_cfg.length_m) if (tail_active and tail_cfg is not None) else 0.0
    tail_z = float(tail_cfg.z_offset_m) if (tail_active and tail_cfg is not None) else 0.0
    if x_te_root is not None and np.isfinite(float(x_te_root)):
        x_te_val = float(x_te_root)
        tail_for_disk = tail_cfg if tail_active else None
    else:
        pts_probe = np.asarray(surf_probe.points, dtype=float)
        sym_band = max(0.02, 0.05 * max(ymax - ymin, 1e-3))
        sym_mask = np.abs(pts_probe[:, 1]) <= sym_band
        if tail_active and tail_cfg is not None:
            sym_mask = sym_mask & (np.abs(pts_probe[:, 2] - tail_z) <= max(0.03, float(tail_cfg.tip_diameter_m)))
        sym_pts = pts_probe[sym_mask]
        x_te_val = float(np.max(sym_pts[:, 0])) if len(sym_pts) > 0 else xmax
        tail_for_disk = None  # STL already includes tail length when probed directly from geometry

    center = (0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax))
    ref_span = max(ymax - ymin, xmax - xmin, zmax - zmin, 1e-3)
    domain_radius = far_factor * ref_span

    wall_size = (
        _validate_finite_positive(wall_mesh_size, "wall_mesh_size")
        if wall_mesh_size is not None
        else max(0.025 * ref_span, 1e-4)
    )
    far_size = (
        _validate_finite_positive(farfield_mesh_size, "farfield_mesh_size")
        if farfield_mesh_size is not None
        else max(0.35 * domain_radius, 5.0 * wall_size)
    )

    out_path = Path(output_su2_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    if not _is_main_thread():
        _run_gmsh_subprocess_job(
            {
                "task": "volume_mesh",
                "stl_path": str(stl),
                "output_su2_path": str(out_path),
                "farfield_radius": float(far_factor),
                "wall_mesh_size": wall_mesh_size,
                "farfield_mesh_size": farfield_mesh_size,
                "wall_marker": str(wall_marker),
                "farfield_marker": str(farfield_marker),
                "fluid_marker": str(fluid_marker),
                "algorithm_3d": int(algorithm_3d),
                "prop_cfg": asdict(prop_cfg) if prop_active and prop_cfg is not None else None,
                "tail_cfg": asdict(tail_for_disk) if tail_for_disk is not None else None,
                "jet_cfg": asdict(jet_cfg) if jet_active and jet_cfg is not None else None,
                "x_te_root": float(x_te_val) if (prop_active or jet_active) else None,
                "actdisk_inlet_marker": str(actdisk_inlet_marker),
                "actdisk_outlet_marker": str(actdisk_outlet_marker),
                "actdisk_rim_marker": str(actdisk_rim_marker),
                "jet_inlet_marker": jet_inlet_marker,
                "jet_outlet_marker": jet_outlet_marker,
            }
        )
        return out_path

    with _gmsh_session("droneopt_cfd_volume") as gmsh:
        disk_surfs: list[int] = []
        inlet_tag = -1
        outlet_tag = -1
        rim_tags: list[int] = []
        if prop_active and prop_cfg is not None:
            disk_vol, inlet_tag, outlet_tag, rim_tags = _create_actuator_disk_occ_entities(
                gmsh,
                prop_cfg,
                x_te_val,
                tail=tail_for_disk,
                thickness=0.005,
            )
            gmsh.model.occ.remove([(3, disk_vol)], recursive=False)
            gmsh.model.occ.synchronize()
            disk_surfs = [inlet_tag, outlet_tag, *rim_tags]

        gmsh.merge(str(stl))
        gmsh.model.mesh.removeDuplicateNodes()

        disk_surf_set = set(disk_surfs)
        wing_surfs = [int(tag) for _dim, tag in gmsh.model.getEntities(2) if int(tag) not in disk_surf_set]
        if not wing_surfs:
            raise ValueError(f"Aucune surface 2D importée depuis {stl}")

        far_surfs = _add_farfield_box_geo(gmsh, center, domain_radius, far_size)
        sl_far = gmsh.model.geo.addSurfaceLoop(far_surfs)
        sl_wing = gmsh.model.geo.addSurfaceLoop(wing_surfs)
        loops = [sl_far, sl_wing]
        if prop_active and disk_surfs:
            loops.append(gmsh.model.geo.addSurfaceLoop(disk_surfs))
        fluid_vol = gmsh.model.geo.addVolume(loops)
        gmsh.model.geo.synchronize()

        # Box size field centered tightly on the wing and near wake; expands smoothly to farfield
        box_field = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(box_field, "VIn", wall_size)
        gmsh.model.mesh.field.setNumber(box_field, "VOut", far_size)
        gmsh.model.mesh.field.setNumber(box_field, "XMin", xmin - 0.05 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "XMax", xmax + 0.25 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "YMin", ymin - 0.05 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "YMax", ymax + 0.05 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "ZMin", zmin - 0.05 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "ZMax", zmax + 0.05 * ref_span)
        gmsh.model.mesh.field.setNumber(box_field, "Thickness", 0.45 * domain_radius)

        if prop_active and prop_cfg is not None:
            r_disk = 0.5 * float(prop_cfg.diameter_m)
            eff_ext = tail_ext if tail_for_disk is not None else 0.0
            eff_z = tail_z if tail_for_disk is not None else (tail_z if tail_active else 0.0)
            x_disk = x_te_val + eff_ext + float(prop_cfg.x_clearance_m)
            z_disk = eff_z + float(prop_cfg.z_offset_m)
            disk_size = min(wall_size, max(0.004, 0.12 * r_disk))
            disk_field = gmsh.model.mesh.field.add("Box")
            gmsh.model.mesh.field.setNumber(disk_field, "VIn", disk_size)
            gmsh.model.mesh.field.setNumber(disk_field, "VOut", far_size)
            gmsh.model.mesh.field.setNumber(disk_field, "XMin", x_disk - 0.04)
            gmsh.model.mesh.field.setNumber(disk_field, "XMax", x_disk + 0.06)
            gmsh.model.mesh.field.setNumber(disk_field, "YMin", -r_disk - 0.04)
            gmsh.model.mesh.field.setNumber(disk_field, "YMax", r_disk + 0.04)
            gmsh.model.mesh.field.setNumber(disk_field, "ZMin", z_disk - r_disk - 0.04)
            gmsh.model.mesh.field.setNumber(disk_field, "ZMax", z_disk + r_disk + 0.04)
            gmsh.model.mesh.field.setNumber(disk_field, "Thickness", 0.35 * domain_radius)
            min_field = gmsh.model.mesh.field.add("Min")
            gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [box_field, disk_field])
            gmsh.model.mesh.field.setAsBackgroundMesh(min_field)
        else:
            gmsh.model.mesh.field.setAsBackgroundMesh(box_field)

        # Force linear 4-node tetrahedra (SU2 type 10) and quality optimization; Gmsh 4.x has no
        # Mesh.ReorientVolumeElements option, so orientation of tets & markers is enforced below.
        gmsh.option.setNumber("Mesh.ElementOrder", 1)
        gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
        gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
        gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
        gmsh.option.setNumber("Mesh.Algorithm3D", int(algorithm_3d))
        gmsh.option.setNumber("Mesh.Optimize", 1)
        gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.3)
        gmsh.option.setNumber("Mesh.SaveAll", 0)

        pg_wall = gmsh.model.addPhysicalGroup(2, wing_surfs)
        gmsh.model.setPhysicalName(2, pg_wall, wall_marker)
        pg_far = gmsh.model.addPhysicalGroup(2, far_surfs)
        gmsh.model.setPhysicalName(2, pg_far, farfield_marker)
        if prop_active and disk_surfs:
            pg_in = gmsh.model.addPhysicalGroup(2, [inlet_tag])
            gmsh.model.setPhysicalName(2, pg_in, actdisk_inlet_marker)
            pg_out = gmsh.model.addPhysicalGroup(2, [outlet_tag])
            gmsh.model.setPhysicalName(2, pg_out, actdisk_outlet_marker)
            if rim_tags:
                pg_rim = gmsh.model.addPhysicalGroup(2, rim_tags)
                gmsh.model.setPhysicalName(2, pg_rim, actdisk_rim_marker)
        pg_fluid = gmsh.model.addPhysicalGroup(3, [fluid_vol])
        gmsh.model.setPhysicalName(3, pg_fluid, fluid_marker)

        gmsh.model.mesh.generate(3)
        # Re-orient outer farfield triangles inward into the fluid domain (matching WALL orientation for SU2)
        gmsh.model.mesh.reverse([(2, tag) for tag in far_surfs])
        gmsh.write(str(out_path))

    orient_info = _check_and_orient_su2_mesh(out_path, fix_in_place=True)
    if (
        orient_info["n_negative_volume_tets"] > 0
        or orient_info["n_zero_volume_tets"] > 0
        or orient_info["n_misoriented_boundary_faces"] > 0
    ):
        raise MeshGenerationError(f"Échec de ré-orientation du maillage SU2 {out_path} : {orient_info}")

    su2_info = inspect_su2_mesh(out_path, check_orientation=False)
    if su2_info["nelem"] <= 0 or su2_info["npoin"] <= 0:
        raise MeshGenerationError(f"Le maillage SU2 généré ne contient aucun élément : {out_path}")
    if wall_marker not in su2_info["markers"] or farfield_marker not in su2_info["markers"]:
        raise MeshGenerationError(
            f"Marqueurs attendus ({wall_marker}, {farfield_marker}) absents dans {out_path} : {su2_info['markers']}"
        )
    if prop_active:
        for req_mark in (actdisk_inlet_marker, actdisk_outlet_marker):
            if int(su2_info["markers"].get(req_mark, 0)) <= 0:
                raise MeshGenerationError(
                    f"Marqueur disque actuateur manquant ou vide ({req_mark}) dans {out_path} : {su2_info['markers']}"
                )
    return out_path


def generate_su2_mesh_with_fins(
    stl_path: str | Path,
    output_su2_path: str | Path,
    mesh_size_farfield: float | None = 6.0,
    mesh_size_wall: float | None = 0.025,
    *,
    wing_geom: Any = None,
    fin_config: FinConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    farfield_radius: float = 10.0,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 50,
    anchor_depth_m: float = DEFAULT_FIN_ANCHOR_DEPTH_M,
    wall_marker: str = "WALL",
    farfield_marker: str = "FARFIELD",
    fluid_marker: str = "FLUID",
    algorithm_3d: int = 1,
    actdisk_inlet_marker: str = "actdisk_inlet",
    actdisk_outlet_marker: str = "actdisk_outlet",
    actdisk_rim_marker: str = "actdisk_rim",
    jet_inlet_marker: str | None = None,
    jet_outlet_marker: str | None = None,
) -> dict[str, Any]:
    """Generate and verify a 3D tetrahedral SU2 volume mesh for wing + fins + tail + propulsion via Gmsh OCC."""
    out_path = Path(output_su2_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    stl_p = Path(stl_path) if stl_path is not None else (out_path.parent / "geometry.stl")

    fin_cfg = _extract_fins_from_design(wing_geom, fin_config)
    tail_cfg = _extract_tail_from_design(wing_geom, tail)
    jet_cfg = _extract_jet_from_design(wing_geom, jet)
    prop_cfg = _extract_propeller_from_design(wing_geom, propeller)

    fin_active = fin_cfg is not None and fin_cfg.enabled
    tail_active = tail_cfg is not None and tail_cfg.enabled
    jet_active = jet_cfg is not None and jet_cfg.enabled
    prop_active = (prop_cfg is not None and prop_cfg.enabled) and not jet_active
    use_occ_direct = wing_geom is not None and (fin_active or tail_active or jet_active)

    if use_occ_direct:
        far_factor = float(farfield_radius)
        if not np.isfinite(far_factor) or far_factor <= 1.0:
            raise ValueError(f"farfield_radius doit être fini et > 1.0 (reçu {farfield_radius!r}).")
        if not wall_marker or not farfield_marker:
            raise ValueError("Les marqueurs wall_marker et farfield_marker doivent être non vides.")

        min_te = _validate_finite_non_negative(minimum_te_thickness, "minimum_te_thickness")
        wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
            wing_geom,
            mission=mission,
            param_mode=param_mode,
            winglets=winglets,
            dihedral_deg=dihedral_deg,
        )

        if not _is_main_thread():
            res = _run_gmsh_subprocess_job(
                {
                    "task": "su2_with_fins",
                    "stl_path": str(stl_p),
                    "output_su2_path": str(out_path),
                    "mesh_size_farfield": mesh_size_farfield,
                    "mesh_size_wall": mesh_size_wall,
                    "wing_design": _wing_design_to_dict(wing_design),
                    "thickness_ratio": float(thickness_ratio),
                    "fin_cfg": asdict(fin_cfg) if fin_active and fin_cfg is not None else None,
                    "tail_cfg": asdict(tail_cfg) if tail_active and tail_cfg is not None else None,
                    "prop_cfg": asdict(prop_cfg) if prop_active and prop_cfg is not None else None,
                    "jet_cfg": asdict(jet_cfg) if jet_active and jet_cfg is not None else None,
                    "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
                    "dihedral_deg": float(resolved_dihedral),
                    "farfield_radius": float(far_factor),
                    "minimum_te_thickness": float(min_te),
                    "n_airfoil_points": int(n_airfoil_points),
                    "anchor_depth_m": float(anchor_depth_m),
                    "wall_marker": str(wall_marker),
                    "farfield_marker": str(farfield_marker),
                    "fluid_marker": str(fluid_marker),
                    "algorithm_3d": int(algorithm_3d),
                    "actdisk_inlet_marker": str(actdisk_inlet_marker),
                    "actdisk_outlet_marker": str(actdisk_outlet_marker),
                    "actdisk_rim_marker": str(actdisk_rim_marker),
                    "jet_inlet_marker": jet_inlet_marker,
                    "jet_outlet_marker": jet_outlet_marker,
                }
            )
            res["wall_bounds"] = tuple(res["wall_bounds"])
            res["bounds"] = tuple(res["bounds"])
            return res

        if not stl_p.exists():
            build_airplane_3d_with_fins(
                wing_design,
                fin_cfg if fin_active else None,
                stl_p,
                mission=Mission(thickness_ratio=thickness_ratio),
                winglets=resolved_winglets,
                tail=tail_cfg if tail_active else None,
                jet=jet_cfg if jet_active else None,
                dihedral_deg=resolved_dihedral,
                minimum_te_thickness=min_te,
                n_airfoil_points=n_airfoil_points,
                anchor_depth_m=anchor_depth_m,
            )

        with _gmsh_session("drone_with_fins") as gmsh:
            fused_dimtags, meta = _populate_fused_occ_aircraft(
                gmsh,
                wing_design,
                thickness_ratio,
                winglets=resolved_winglets,
                fins=fin_cfg if fin_active else None,
                tail=tail_cfg if tail_active else None,
                jet=jet_cfg if jet_active else None,
                dihedral_deg=resolved_dihedral,
                minimum_te_thickness=min_te,
                n_airfoil_points=int(n_airfoil_points),
                anchor_depth_m=anchor_depth_m,
            )
            gmsh.model.occ.synchronize()
            bxs = [gmsh.model.getBoundingBox(dim, tag) for dim, tag in fused_dimtags]
            xmin = min(b[0] for b in bxs)
            ymin = min(b[1] for b in bxs)
            zmin = min(b[2] for b in bxs)
            xmax = max(b[3] for b in bxs)
            ymax = max(b[4] for b in bxs)
            zmax = max(b[5] for b in bxs)

            cx, cy, cz = 0.5 * (xmin + xmax), 0.5 * (ymin + ymax), 0.5 * (zmin + zmax)
            ref_span = max(ymax - ymin, xmax - xmin, zmax - zmin, 1e-3)
            domain_radius = far_factor * ref_span

            wall_size = (
                _validate_finite_positive(mesh_size_wall, "mesh_size_wall")
                if mesh_size_wall is not None
                else max(0.025 * ref_span, 1e-4)
            )
            far_size = (
                _validate_finite_positive(mesh_size_farfield, "mesh_size_farfield")
                if mesh_size_farfield is not None
                else max(0.35 * domain_radius, 5.0 * wall_size)
            )

            cut_tools = list(fused_dimtags)
            pf_meta = meta["planform"]
            x_te_val = float(pf_meta.x_le[0]) + float(pf_meta.c[0])
            if prop_active and prop_cfg is not None:
                disk_vol, _, _, _ = _create_actuator_disk_occ_entities(
                    gmsh,
                    prop_cfg,
                    x_te_val,
                    tail=tail_cfg if tail_active else None,
                    thickness=0.005,
                )
                cut_tools.append((3, disk_vol))

            far_box = gmsh.model.occ.addBox(
                cx - domain_radius,
                cy - domain_radius,
                cz - domain_radius,
                2.0 * domain_radius,
                2.0 * domain_radius,
                2.0 * domain_radius,
            )
            fluid_dimtags, _ = gmsh.model.occ.cut([(3, far_box)], cut_tools)
            gmsh.model.occ.synchronize()

            boundary_surfs = gmsh.model.getBoundary(fluid_dimtags, oriented=False, recursive=False)
            groups = _classify_occ_fluid_boundaries(
                gmsh,
                boundary_surfs,
                domain_center=(cx, cy, cz),
                domain_radius=domain_radius,
                prop_cfg=prop_cfg if prop_active else None,
                x_te_val=x_te_val,
                tail=tail_cfg if tail_active else None,
                jet_cfg=jet_cfg if jet_active else None,
                disk_thickness=0.005,
                classify_jet_ports=bool(jet_inlet_marker or jet_outlet_marker),
            )
            far_surfs = groups["farfield"]
            wall_surfs = groups["wall"]
            actdisk_inlet_surfs = groups["actdisk_inlet"]
            actdisk_outlet_surfs = groups["actdisk_outlet"]
            actdisk_rim_surfs = groups["actdisk_rim"]
            jet_inlet_surfs = groups["jet_inlet"]
            jet_outlet_surfs = groups["jet_outlet"]
            if not jet_inlet_marker and jet_inlet_surfs:
                wall_surfs.extend(jet_inlet_surfs)
                jet_inlet_surfs = []
            if not jet_outlet_marker and jet_outlet_surfs:
                wall_surfs.extend(jet_outlet_surfs)
                jet_outlet_surfs = []

            if not wall_surfs or not far_surfs:
                raise MeshGenerationError(
                    "Impossible d'identifier les frontières WALL et FARFIELD après fusion CSG OCC."
                )
            if prop_active and (not actdisk_inlet_surfs or not actdisk_outlet_surfs):
                raise MeshGenerationError(
                    "Impossible d'identifier actdisk_inlet / actdisk_outlet après découpe CSG OCC."
                )

            pg_wall = gmsh.model.addPhysicalGroup(2, wall_surfs)
            gmsh.model.setPhysicalName(2, pg_wall, wall_marker)
            pg_far = gmsh.model.addPhysicalGroup(2, far_surfs)
            gmsh.model.setPhysicalName(2, pg_far, farfield_marker)
            if prop_active:
                pg_in = gmsh.model.addPhysicalGroup(2, actdisk_inlet_surfs)
                gmsh.model.setPhysicalName(2, pg_in, actdisk_inlet_marker)
                pg_out = gmsh.model.addPhysicalGroup(2, actdisk_outlet_surfs)
                gmsh.model.setPhysicalName(2, pg_out, actdisk_outlet_marker)
                if actdisk_rim_surfs:
                    pg_rim = gmsh.model.addPhysicalGroup(2, actdisk_rim_surfs)
                    gmsh.model.setPhysicalName(2, pg_rim, actdisk_rim_marker)
            if jet_active:
                if jet_inlet_marker and jet_inlet_surfs:
                    pg_jin = gmsh.model.addPhysicalGroup(2, jet_inlet_surfs)
                    gmsh.model.setPhysicalName(2, pg_jin, str(jet_inlet_marker))
                if jet_outlet_marker and jet_outlet_surfs:
                    pg_jout = gmsh.model.addPhysicalGroup(2, jet_outlet_surfs)
                    gmsh.model.setPhysicalName(2, pg_jout, str(jet_outlet_marker))
            pg_fluid = gmsh.model.addPhysicalGroup(3, [int(tag) for _d, tag in fluid_dimtags])
            gmsh.model.setPhysicalName(3, pg_fluid, fluid_marker)

            box_field = gmsh.model.mesh.field.add("Box")
            gmsh.model.mesh.field.setNumber(box_field, "VIn", wall_size)
            gmsh.model.mesh.field.setNumber(box_field, "VOut", far_size)
            gmsh.model.mesh.field.setNumber(box_field, "XMin", xmin - 0.05 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "XMax", xmax + 0.25 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "YMin", ymin - 0.05 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "YMax", ymax + 0.05 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "ZMin", zmin - 0.05 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "ZMax", zmax + 0.05 * ref_span)
            gmsh.model.mesh.field.setNumber(box_field, "Thickness", 0.45 * domain_radius)

            if prop_active and prop_cfg is not None:
                r_disk = 0.5 * float(prop_cfg.diameter_m)
                tail_ext = float(tail_cfg.length_m) if (tail_active and tail_cfg is not None) else 0.0
                tail_z = float(tail_cfg.z_offset_m) if (tail_active and tail_cfg is not None) else 0.0
                x_disk = x_te_val + tail_ext + float(prop_cfg.x_clearance_m)
                z_disk = tail_z + float(prop_cfg.z_offset_m)
                disk_size = min(wall_size, max(0.004, 0.12 * r_disk))
                disk_field = gmsh.model.mesh.field.add("Box")
                gmsh.model.mesh.field.setNumber(disk_field, "VIn", disk_size)
                gmsh.model.mesh.field.setNumber(disk_field, "VOut", far_size)
                gmsh.model.mesh.field.setNumber(disk_field, "XMin", x_disk - 0.04)
                gmsh.model.mesh.field.setNumber(disk_field, "XMax", x_disk + 0.06)
                gmsh.model.mesh.field.setNumber(disk_field, "YMin", -r_disk - 0.04)
                gmsh.model.mesh.field.setNumber(disk_field, "YMax", r_disk + 0.04)
                gmsh.model.mesh.field.setNumber(disk_field, "ZMin", z_disk - r_disk - 0.04)
                gmsh.model.mesh.field.setNumber(disk_field, "ZMax", z_disk + r_disk + 0.04)
                gmsh.model.mesh.field.setNumber(disk_field, "Thickness", 0.35 * domain_radius)
                min_field = gmsh.model.mesh.field.add("Min")
                gmsh.model.mesh.field.setNumbers(min_field, "FieldsList", [box_field, disk_field])
                gmsh.model.mesh.field.setAsBackgroundMesh(min_field)
            else:
                gmsh.model.mesh.field.setAsBackgroundMesh(box_field)

            gmsh.option.setNumber("Mesh.ElementOrder", 1)
            gmsh.option.setNumber("Mesh.MeshSizeFromPoints", 0)
            gmsh.option.setNumber("Mesh.MeshSizeFromCurvature", 0)
            gmsh.option.setNumber("Mesh.MeshSizeExtendFromBoundary", 0)
            gmsh.option.setNumber("Mesh.Algorithm3D", int(algorithm_3d))
            gmsh.option.setNumber("Mesh.Optimize", 1)
            gmsh.option.setNumber("Mesh.OptimizeThreshold", 0.3)
            gmsh.option.setNumber("Mesh.SaveAll", 0)

            gmsh.model.mesh.generate(3)
            gmsh.write(str(out_path))

        orient_info = _check_and_orient_su2_mesh(out_path, fix_in_place=True)
        if orient_info["neg_tets"] > 0 or orient_info["zero_tets"] > 0 or orient_info["bad_faces"] > 0:
            raise MeshGenerationError(f"Échec d'orientation du maillage SU2 {out_path} : {orient_info}")
    else:
        if not stl_p.exists() and wing_geom is not None:
            build_airplane_3d_with_fins(
                wing_geom,
                fin_cfg,
                stl_p,
                mission=mission,
                param_mode=param_mode,
                winglets=winglets,
                tail=tail_cfg,
                jet=jet_cfg,
                dihedral_deg=dihedral_deg,
                minimum_te_thickness=minimum_te_thickness,
                n_airfoil_points=n_airfoil_points,
                anchor_depth_m=anchor_depth_m,
            )
        x_te_val_opt: float | None = None
        if (prop_active or jet_active) and wing_geom is not None:
            wd_tmp, _, _, _ = _normalize_design_inputs(
                wing_geom,
                mission=mission,
                param_mode=param_mode,
                winglets=winglets,
                dihedral_deg=dihedral_deg,
            )
            pf_tmp = planform(wd_tmp)
            x_te_val_opt = float(pf_tmp.x_le[0]) + float(pf_tmp.c[0])
        generate_volume_mesh(
            stl_p,
            out_path,
            farfield_radius=farfield_radius,
            wall_mesh_size=mesh_size_wall,
            farfield_mesh_size=mesh_size_farfield,
            wall_marker=wall_marker,
            farfield_marker=farfield_marker,
            fluid_marker=fluid_marker,
            algorithm_3d=algorithm_3d,
            propeller=prop_cfg,
            tail=tail_cfg,
            jet=jet_cfg,
            x_te_root=x_te_val_opt,
            actdisk_inlet_marker=actdisk_inlet_marker,
            actdisk_outlet_marker=actdisk_outlet_marker,
            actdisk_rim_marker=actdisk_rim_marker,
            jet_inlet_marker=jet_inlet_marker,
            jet_outlet_marker=jet_outlet_marker,
        )

    info = inspect_su2_mesh(out_path, check_orientation=True)
    if info["neg_tets"] > 0 or info["zero_tets"] > 0 or info["bad_faces"] > 0:
        raise MeshGenerationError(f"Maillage SU2 invalide après vérification : {info}")

    return {
        "status": "SUCCESS",
        "output_su2_path": str(out_path),
        "stl_path": str(stl_p),
        "neg_tets": int(info["neg_tets"]),
        "zero_tets": int(info["zero_tets"]),
        "bad_faces": int(info["bad_faces"]),
        "wall_bad_faces": int(info["wall_bad_faces"]),
        "nelem": int(info["nelem"]),
        "npoin": int(info["npoin"]),
        "markers": dict(info["markers"]),
        "wall_bounds": info["wall_bounds"],
        "bounds": info["bounds"],
    }


def build_native_cfd_plotter(
    vtu_path: str | Path,
    *,
    scalar_field: str = "Cp",
    cmap: str = "coolwarm",
    show_streamlines: bool = True,
    show_volume_slice: bool = True,
    show_axes: bool = True,
    show_grid: bool = True,
    off_screen: bool = False,
    window_size: tuple[int, int] = (1280, 800),
) -> pv.Plotter:
    """Build a dedicated high-FPS native PyVista Plotter for dense volumetric CFD results."""
    if scalar_field not in ALLOWED_CFD_SCALARS:
        raise ValueError(f"scalar_field doit appartenir à {ALLOWED_CFD_SCALARS} (reçu {scalar_field!r}).")
    if cmap not in ALLOWED_CFD_CMAPS:
        raise ValueError(f"cmap doit appartenir à {ALLOWED_CFD_CMAPS} (reçu {cmap!r}).")

    configure_headless_vtk(force_off_screen=off_screen)
    cfd_data = ingest_cfd_vtk(vtu_path)
    surf = cfd_data.surface_mesh

    active_field = (
        scalar_field
        if scalar_field in surf.point_data
        else (cfd_data.available_scalars[0] if cfd_data.available_scalars else None)
    )
    bar_title = _SCALAR_TITLES.get(active_field or "", active_field or "Champ")

    plotter: Any = pv.Plotter(off_screen=off_screen, window_size=list(window_size))
    plotter.set_background("#f7f9fc")

    if active_field is not None:
        plotter.add_mesh(
            surf,
            scalars=active_field,
            cmap=cmap,
            smooth_shading=True,
            specular=0.2,
            show_scalar_bar=True,
            scalar_bar_args={"title": bar_title},
            name="wing_mesh",
        )
    else:
        plotter.add_mesh(surf, color="#3b82f6", smooth_shading=True, name="wing_mesh")

    if (
        show_volume_slice
        and cfd_data.volume_mesh is not None
        and active_field is not None
        and active_field in cfd_data.volume_mesh.point_data
    ):
        xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in surf.bounds)
        span = max(0.2, ymax - ymin)
        chord = max(0.1, xmax - xmin)
        clip_bounds = (
            xmin - 0.5 * chord,
            xmax + 1.5 * chord,
            ymin - 0.25 * span,
            ymax + 0.25 * span,
            zmin - 0.5 * chord,
            zmax + 0.5 * chord,
        )
        near_vol = cfd_data.volume_mesh.clip_box(clip_bounds, invert=False)
        if near_vol.n_cells > 0:
            sym_slice = near_vol.slice(normal="y", origin=(0.0, 0.0, 0.0))
            if sym_slice.n_cells > 0:
                plotter.add_mesh(
                    sym_slice,
                    scalars=active_field,
                    cmap=cmap,
                    opacity=0.65,
                    show_scalar_bar=False,
                    name="volume_slice_y0",
                )

    if show_streamlines and cfd_data.streamlines_mesh is not None and cfd_data.streamlines_mesh.n_cells > 0:
        plotter.add_mesh(
            cfd_data.streamlines_mesh,
            color="#0284c7",
            line_width=2.5,
            show_scalar_bar=False,
            name="cfd_streamlines",
        )

    if show_axes:
        plotter.add_axes(xlabel="X", ylabel="Y", zlabel="Z")
    if show_grid and surf.n_cells > 0:
        plotter.show_grid(color="#64748b", font_size=10)

    plotter.view_isometric()
    plotter.reset_camera()
    return cast(pv.Plotter, plotter)


def launch_native_cfd_viewer(
    vtu_path: str | Path,
    *,
    scalar_field: str = "Cp",
    cmap: str = "coolwarm",
    show_streamlines: bool = True,
    show_volume_slice: bool = True,
    popen_fn: Callable[..., Any] | None = None,
) -> dict[str, Any]:
    """Spawn a detached native PyVista desktop window for responsive 60 FPS CFD inspection."""
    if scalar_field not in ALLOWED_CFD_SCALARS:
        raise ValueError(f"scalar_field doit appartenir à {ALLOWED_CFD_SCALARS} (reçu {scalar_field!r}).")
    if cmap not in ALLOWED_CFD_CMAPS:
        raise ValueError(f"cmap doit appartenir à {ALLOWED_CFD_CMAPS} (reçu {cmap!r}).")

    target = Path(vtu_path)
    if not target.exists():
        raise FileNotFoundError(f"Source CFD introuvable : {target}")
    if target.is_dir():
        picked = select_cfd_result_file(target)
        if picked is None:
            raise FileNotFoundError(f"Aucun fichier VTU/VTK valide dans : {target}")
        resolved = Path(picked["path"])
    else:
        resolved = target

    cmd = [
        sys.executable,
        "-m",
        "droneopt.geometry_3d",
        "--view-vtu",
        str(resolved),
        "--scalar",
        scalar_field,
        "--cmap",
        cmap,
    ]
    if not show_streamlines:
        cmd.append("--no-streamlines")
    if not show_volume_slice:
        cmd.append("--no-slice")

    project_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, PYVISTA_OFF_SCREEN="false")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else str(project_root)

    launcher = popen_fn or subprocess.Popen
    detach_kw = (
        {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
        if sys.platform.startswith("win")
        else {"start_new_session": True}
    )
    proc = launcher(cmd, cwd=str(project_root), env=env, **detach_kw)
    return {
        "pid": int(getattr(proc, "pid", 0)),
        "vtu_path": str(resolved),
        "command": cmd,
    }


def _main_cli() -> None:
    """CLI entrypoint for launching the standalone native PyVista CFD window or Gmsh jobs."""
    import argparse

    parser = argparse.ArgumentParser(description="Visionneuse 3D PyVista native pour résultats CFD")
    parser.add_argument("--view-vtu", required=False, help="Chemin du fichier VTU/VTK ou du dossier de cas CFD")
    parser.add_argument("--scalar", default="Cp", choices=list(ALLOWED_CFD_SCALARS))
    parser.add_argument("--cmap", default="coolwarm", choices=list(ALLOWED_CFD_CMAPS))
    parser.add_argument("--no-streamlines", action="store_true")
    parser.add_argument("--no-slice", action="store_true")
    parser.add_argument("--gmsh-job", required=False, help="Chemin du fichier JSON de tâche Gmsh à exécuter")
    parser.add_argument("--gmsh-out", required=False, help="Chemin du fichier JSON de sortie Gmsh")
    args = parser.parse_args()

    if args.gmsh_job:
        _execute_gmsh_job_cli(
            Path(args.gmsh_job),
            Path(args.gmsh_out) if args.gmsh_out else None,
        )
        return

    if not args.view_vtu:
        parser.error("Un des arguments --view-vtu ou --gmsh-job est requis.")

    plotter = build_native_cfd_plotter(
        Path(args.view_vtu),
        scalar_field=args.scalar,
        cmap=args.cmap,
        show_streamlines=not args.no_streamlines,
        show_volume_slice=not args.no_slice,
        off_screen=False,
    )
    plotter.show(title=f"DroneOpt CFD — {Path(args.view_vtu).name}")


if __name__ == "__main__":
    _main_cli()
