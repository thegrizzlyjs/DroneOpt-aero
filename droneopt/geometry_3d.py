"""3D aircraft reconstruction, PyVista PolyData mesh extraction, and watertight STL export."""
from __future__ import annotations

import ctypes.util
import os
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aerosandbox as asb
import numpy as np
import pyvista as pv

from .config import (
    JobConfig,
    Mission,
    WingDesign,
    WingletConfig,
    decode,
    infer_param_mode,
    keys_for,
    planform,
)
from .geometry import airfoil_coordinates

DEFAULT_MIN_TE_THICKNESS: float = 0.002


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

    def __post_init__(self) -> None:
        min_te = _validate_finite_non_negative(self.minimum_te_thickness, "minimum_te_thickness")
        dihedral = float(self.dihedral_deg)
        if not np.isfinite(dihedral) or not (-45.0 < dihedral < 45.0):
            raise ValueError(
                f"dihedral_deg doit être fini et compris dans ]-45°, 45°[ (reçu {self.dihedral_deg!r})."
            )
        if len(self.window_size) != 2:
            raise ValueError("window_size doit contenir exactement deux entiers (largeur, hauteur).")
        width, height = int(self.window_size[0]), int(self.window_size[1])
        if width <= 0 or height <= 0:
            raise ValueError("window_size doit contenir des dimensions strictement positives.")
        object.__setattr__(self, "wireframe", bool(self.wireframe))
        object.__setattr__(self, "show_axes", bool(self.show_axes))
        object.__setattr__(self, "show_cg", bool(self.show_cg))
        object.__setattr__(self, "show_np", bool(self.show_np))
        object.__setattr__(self, "minimum_te_thickness", min_te)
        object.__setattr__(self, "dihedral_deg", dihedral)
        object.__setattr__(self, "window_size", (width, height))


def configure_headless_vtk(*, force_off_screen: bool = True) -> dict[str, Any]:
    """Configure VTK and PyVista environment variables for quiet headless rendering."""
    os.environ.setdefault("VTK_SILENT_OUTPUT", "1")
    try:
        import vtk

        vtk.vtkObject.GlobalWarningDisplayOff()
    except Exception:
        pass

    if force_off_screen:
        os.environ.setdefault("PYVISTA_OFF_SCREEN", "true")
        pv.OFF_SCREEN = True

    is_linux = sys.platform.startswith("linux")
    has_display = bool(os.environ.get("DISPLAY") or os.environ.get("WAYLAND_DISPLAY"))
    headless = bool(is_linux and not has_display)

    if headless and "VTK_DEFAULT_OPENGL_WINDOW" not in os.environ:
        if ctypes.util.find_library("EGL"):
            os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkEGLRenderWindow"
        elif ctypes.util.find_library("OSMesa"):
            os.environ["VTK_DEFAULT_OPENGL_WINDOW"] = "vtkOSOpenGLRenderWindow"

    return {
        "platform": sys.platform,
        "headless": headless,
        "vtk_silent_output": os.environ.get("VTK_SILENT_OUTPUT", ""),
        "opengl_window": os.environ.get("VTK_DEFAULT_OPENGL_WINDOW"),
        "off_screen": bool(pv.OFF_SCREEN),
    }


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


def _resolve_winglet_config(
    raw_winglets: WingletConfig | Mapping[str, Any] | None,
) -> WingletConfig | None:
    """Normalize an optional WingletConfig or mapping into a validated WingletConfig."""
    if raw_winglets is None:
        return None
    if isinstance(raw_winglets, WingletConfig):
        return raw_winglets
    if isinstance(raw_winglets, Mapping):
        return WingletConfig(**dict(raw_winglets))
    raise ValueError(
        f"winglets doit être une instance de WingletConfig, un dict ou None (reçu {type(raw_winglets).__name__})."
    )


def _normalize_design_inputs(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
) -> tuple[WingDesign, float, WingletConfig | None, float]:
    """Normalize supported design inputs into (WingDesign, thickness_ratio, WingletConfig | None, dihedral_deg)."""
    resolved_mission = mission
    resolved_winglets = _resolve_winglet_config(winglets)
    resolved_dihedral = 0.0 if dihedral_deg is None else float(dihedral_deg)
    thickness_override: float | None = None

    if isinstance(design, WingDesign):
        wing_design = design
    elif isinstance(design, JobConfig):
        if resolved_mission is None:
            resolved_mission = design.mission
        if resolved_winglets is None:
            resolved_winglets = design.winglets
        wing_design = decode(design.start(), design.param_mode)
    elif isinstance(design, Mapping):
        if "mission" in design and resolved_mission is None and design["mission"] is not None:
            raw_m = design["mission"]
            resolved_mission = raw_m if isinstance(raw_m, Mission) else Mission(**dict(raw_m))
        if "winglets" in design and resolved_winglets is None and design["winglets"] is not None:
            resolved_winglets = _resolve_winglet_config(design["winglets"])
        if dihedral_deg is None and "dihedral_deg" in design and design["dihedral_deg"] is not None:
            resolved_dihedral = float(design["dihedral_deg"])
        if "thickness_ratio" in design and design["thickness_ratio"] is not None:
            thickness_override = float(design["thickness_ratio"])

        if "x" in design:
            raw_job = design.get("job")
            if isinstance(raw_job, JobConfig):
                job_cfg = raw_job
            elif isinstance(raw_job, Mapping):
                job_cfg = JobConfig.from_dict(dict(raw_job))
            else:
                job_cfg = None
            if job_cfg is not None:
                if resolved_mission is None:
                    resolved_mission = job_cfg.mission
                if resolved_winglets is None:
                    resolved_winglets = job_cfg.winglets
                mode = str(design.get("param_mode", job_cfg.param_mode))
            else:
                mode = str(design.get("param_mode", param_mode))
            wing_design = decode(design["x"], mode)
        elif {"span", "chords", "sweeps"}.issubset(design.keys()):
            wing_design = WingDesign(
                span=float(design["span"]),
                chords=np.asarray(design["chords"], dtype=float),
                sweeps=np.asarray(design["sweeps"], dtype=float),
                twists=np.asarray(design.get("twists", np.zeros(5)), dtype=float),
                camber=float(design.get("camber", 0.015)),
                reflex=float(design.get("reflex", 0.010)),
            )
        else:
            inferred_mode = infer_param_mode(design.keys(), fallback=param_mode)
            mode_keys = keys_for(inferred_mode)
            if all(k in design for k in mode_keys):
                vec = [float(design[k]) for k in mode_keys]
                wing_design = decode(vec, inferred_mode)
            else:
                raise ValueError(
                    "Dictionnaire de géométrie incomplet : fournissez WingDesign, 'x', "
                    "les clés de planform ('span', 'chords', 'sweeps') ou toutes les variables d'optimisation."
                )
    elif isinstance(design, (Sequence, np.ndarray)) and not isinstance(design, (str, bytes)):
        wing_design = decode(design, param_mode)
    else:
        raise ValueError(
            f"Type de conception non pris en charge pour la reconstruction 3D : {type(design).__name__}."
        )

    if not np.isfinite(resolved_dihedral) or not (-45.0 < resolved_dihedral < 45.0):
        raise ValueError(
            f"dihedral_deg doit être fini et compris dans ]-45°, 45°[ (reçu {resolved_dihedral!r})."
        )

    thickness_ratio = (
        thickness_override
        if thickness_override is not None
        else (resolved_mission.thickness_ratio if resolved_mission is not None else Mission().thickness_ratio)
    )
    if not np.isfinite(thickness_ratio) or not (0.0 < thickness_ratio <= 0.5):
        raise ValueError(
            f"thickness_ratio doit être fini et compris dans ]0, 0.5] (reçu {thickness_ratio!r})."
        )

    return wing_design, float(thickness_ratio), resolved_winglets, float(resolved_dihedral)


def enforce_minimum_te_thickness(
    airfoil: asb.Airfoil,
    minimum_airfoil_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
) -> asb.Airfoil:
    """Return an airfoil whose nondimensional trailing-edge thickness meets the requested minimum."""
    min_te = _validate_finite_non_negative(minimum_airfoil_TE_thickness, "minimum_airfoil_TE_thickness")
    if min_te > 0.0 and float(airfoil.TE_thickness()) < min_te:
        return airfoil.set_TE_thickness(thickness=min_te)
    return airfoil


def build_airplane_3d(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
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
    tw_full = np.concatenate([wing_design.twists[:0:-1], wing_design.twists])
    z_le_full = np.abs(y_full) * float(np.tan(np.radians(resolved_dihedral)))

    main_wing = asb.Wing(
        name="Aile",
        symmetric=False,
        xsecs=[
            asb.WingXSec(
                xyz_le=[float(xk), float(yk), float(zk)],
                chord=float(ck),
                twist=float(tk),
                airfoil=main_airfoil,
            )
            for xk, yk, zk, ck, tk in zip(x_le_full, y_full, z_le_full, c_full, tw_full)
        ],
    )

    wings: list[asb.Wing] = [main_wing]
    if resolved_winglets is not None and resolved_winglets.enabled:
        half_span = float(p.span) / 2.0
        tip_chord = float(p.c[-1])
        tip_x_le = float(p.x_le[-1])
        tip_z = half_span * float(np.tan(np.radians(resolved_dihedral)))
        cant_rad = float(np.radians(resolved_winglets.cant_angle_deg))
        dy = float(resolved_winglets.height_m) / float(np.tan(cant_rad))
        tip_wl_chord = tip_chord * float(resolved_winglets.taper_ratio)
        winglet_airfoil = enforce_minimum_te_thickness(asb.Airfoil(name="naca0009"), min_te)

        right_winglet = asb.Wing(
            name="Winglet_Right",
            symmetric=False,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[tip_x_le, half_span, tip_z],
                    chord=tip_chord,
                    twist=float(resolved_winglets.toe_in_deg),
                    airfoil=winglet_airfoil,
                ),
                asb.WingXSec(
                    xyz_le=[tip_x_le, half_span + dy, tip_z + float(resolved_winglets.height_m)],
                    chord=tip_wl_chord,
                    twist=float(resolved_winglets.toe_in_deg),
                    airfoil=winglet_airfoil,
                ),
            ],
        )
        # Left winglet ordered tip-to-root so the local frame mirrors Winglet_Right with consistent outward normals.
        left_winglet = asb.Wing(
            name="Winglet_Left",
            symmetric=False,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[tip_x_le, -(half_span + dy), tip_z + float(resolved_winglets.height_m)],
                    chord=tip_wl_chord,
                    twist=float(resolved_winglets.toe_in_deg),
                    airfoil=winglet_airfoil,
                ),
                asb.WingXSec(
                    xyz_le=[tip_x_le, -half_span, tip_z],
                    chord=tip_chord,
                    twist=float(resolved_winglets.toe_in_deg),
                    airfoil=winglet_airfoil,
                ),
            ],
        )
        wings.extend([right_winglet, left_winglet])

    x_ref = 0.30 * float(p.c[0])
    return asb.Airplane(name=name, wings=wings, xyz_ref=[x_ref, 0.0, 0.0])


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
    pv_faces = np.hstack(
        [np.full((faces_arr.shape[0], 1), n_verts, dtype=np.int64), faces_arr]
    ).ravel()

    mesh = pv.PolyData(pts_arr, pv_faces)
    mesh = mesh.clean(tolerance=tol, absolute=True)
    mesh = mesh.triangulate()
    mesh = mesh.clean(tolerance=tol, absolute=True)
    mesh = mesh.compute_normals(
        cell_normals=True,
        point_normals=True,
        consistent_normals=True,
        auto_orient_normals=True,
        split_vertices=False,
    )
    return mesh


def build_wing_mesh(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    dihedral_deg: float | None = None,
    minimum_airfoil_TE_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    n_airfoil_points: int = 60,
    clean_tolerance: float = 1e-7,
) -> pv.PolyData:
    """Build and clean a triangulated PyVista PolyData surface mesh for a wing design or Airplane."""
    if isinstance(design, pv.PolyData):
        return design.copy(deep=True)
    if isinstance(design, asb.Airplane):
        airplane = _ensure_airplane_te_thickness(design, minimum_airfoil_TE_thickness)
    else:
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
    else:
        min_cell_area = 0.0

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
    coords = tuple(float(v) for v in point)
    if not all(np.isfinite(v) for v in coords):
        return None
    return coords


def build_3d_plotter(
    design: Any,
    *,
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    options: Viewer3DOptions | None = None,
    cg_xyz: tuple[float, float, float] | None = None,
    np_xyz: tuple[float, float, float] | None = None,
) -> pv.Plotter:
    """Build a configured off-screen PyVista Plotter with wing mesh, axes, CG, and NP markers."""
    configure_headless_vtk(force_off_screen=True)
    opts = options or Viewer3DOptions()

    mesh = (
        design
        if isinstance(design, pv.PolyData)
        else build_wing_mesh(
            design,
            mission=mission,
            param_mode=param_mode,
            winglets=winglets,
            dihedral_deg=opts.dihedral_deg,
            minimum_airfoil_TE_thickness=opts.minimum_te_thickness,
        )
    )

    plotter = pv.Plotter(off_screen=True, window_size=opts.window_size)
    plotter.set_background(opts.background)

    if opts.wireframe:
        plotter.add_mesh(
            mesh,
            style="wireframe",
            color="#1e40af",
            line_width=1.2,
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
    return plotter
