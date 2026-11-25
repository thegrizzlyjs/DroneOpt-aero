"""Asynchronous RANS k-omega SST CFD case generator, runner, and fallback pipeline."""
from __future__ import annotations

import json
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import time
from collections.abc import Callable, Mapping
from dataclasses import asdict, dataclass
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal

import numpy as np
import pandas as pd

from .aero import isa, profile_cd0
from .config import Mission, WingDesign, WingletConfig, planform
from .geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS,
    _normalize_design_inputs,
    build_airplane_3d,
    build_wing_mesh,
    export_stl,
    generate_synthetic_cfd_vtu,
    generate_volume_mesh,
    inspect_su2_mesh,
)

SolverMode = Literal["auto", "su2", "openfoam", "openfoam_docker", "openfoam_wsl", "fallback"]
_DESIGN_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_-]{0,63}$")
_WINDOWS_DRIVE_RE = re.compile(r"^([A-Za-z]):(?:[\\/](.*))?$")

_ITER_PATTERNS = (
    re.compile(r"^\s*Time\s*=\s*([0-9]+(?:\.[0-9]+)?)", re.IGNORECASE),
    re.compile(r"^\s*(?:Iter(?:ation)?|Step)\s*[:=#]?\s*([0-9]+)\b", re.IGNORECASE),
    re.compile(r"^\|\s*([0-9]+)\s*\|"),
)
_CL_PATTERN = re.compile(r"\bC[lL]\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
_CD_PATTERN = re.compile(r"\bC[dD]\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
_CM_PATTERN = re.compile(r"\bC[mM](?:y)?\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?)")
_RES_PATTERN = re.compile(
    r"(?:Solving for\s+(\w+).*?Initial residual\s*=\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))"
    r"|(?:rms\[(\w+)\]\s*[:=]\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?))",
    re.IGNORECASE,
)


def _validate_design_id(design_id: str) -> str:
    """Validate that design_id is a safe single-segment directory identifier."""
    if not isinstance(design_id, str) or not _DESIGN_ID_RE.match(design_id):
        raise ValueError(
            "design_id doit contenir entre 1 et 64 caractères alphanumériques, '-' ou '_' "
            f"(reçu {design_id!r})."
        )
    return design_id


def _require_finite_positive(value: float, name: str) -> float:
    """Validate that a numeric value is finite and strictly positive."""
    val = float(value)
    if not np.isfinite(val) or val <= 0.0:
        raise ValueError(f"{name} doit être fini et strictement positif (reçu {value!r}).")
    return val


def _require_finite_range(value: float, lo: float, hi: float, name: str) -> float:
    """Validate that a finite numeric value lies inside [lo, hi]."""
    val = float(value)
    if not np.isfinite(val) or not (lo <= val <= hi):
        raise ValueError(f"{name} doit être fini et dans [{lo}, {hi}] (reçu {value!r}).")
    return val


def _atomic_write_json(path: Path, data: Mapping[str, Any]) -> None:
    """Atomically write a JSON dictionary to disk."""
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(dict(data), indent=2, ensure_ascii=False), encoding="utf-8")
    tmp.replace(path)


def normalize_host_path(path: str | Path) -> Path:
    """Normalize a string or Path into an expanded pathlib.Path instance."""
    return (path if isinstance(path, Path) else Path(str(path))).expanduser()


def to_posix_path(path: str | Path) -> str:
    """Convert a POSIX or Windows path into a forward-slash POSIX string."""
    raw = str(path)
    if "\\" in raw or _WINDOWS_DRIVE_RE.match(raw):
        return PureWindowsPath(raw).as_posix()
    return PurePosixPath(raw).as_posix()


def to_wsl_path(path: str | Path) -> str:
    """Convert a Windows drive path (e.g. C:\\cases\\run) into a WSL2 /mnt/<drive> path."""
    raw = str(path)
    match = _WINDOWS_DRIVE_RE.match(raw)
    if match:
        drive = match.group(1).lower()
        tail = (match.group(2) or "").replace("\\", "/").lstrip("/")
        return f"/mnt/{drive}/{tail}" if tail else f"/mnt/{drive}"
    return PurePosixPath(raw.replace("\\", "/")).as_posix()


def to_docker_mount_path(path: str | Path) -> str:
    """Format a host directory path for Docker `-v <host>:/case` bind mounts."""
    raw = str(path)
    if _WINDOWS_DRIVE_RE.match(raw) or "\\" in raw:
        return PureWindowsPath(raw).as_posix()
    return normalize_host_path(raw).resolve().as_posix()


def allocate_cfd_cpu_cores(
    requested: int = 0,
    *,
    cpu_count: int | None = None,
    reserve_for_ui: int = 2,
    max_cores: int | None = None,
) -> int:
    """Allocate CPU cores for CFD while reserving headroom for the Streamlit UI."""
    req = int(requested)
    res_ui = int(reserve_for_ui)
    if req < 0:
        raise ValueError(f"requested doit être >= 0 (reçu {requested!r}).")
    if res_ui < 0:
        raise ValueError(f"reserve_for_ui doit être >= 0 (reçu {reserve_for_ui!r}).")

    total = max(1, int(cpu_count if cpu_count is not None else (os.cpu_count() or 1)))
    if req == 0:
        if total <= 2:
            cores = 1
        elif total <= 4:
            cores = max(1, total - 1)
        else:
            cores = max(1, total - res_ui)
    else:
        cap = 1 if total == 1 else max(1, total - 1)
        cores = min(req, cap)

    if max_cores is not None:
        cores = min(cores, max(1, int(max_cores)))
    return max(1, int(cores))


@dataclass(frozen=True)
class CFDConfig:
    """Validated RANS k-omega SST simulation parameters."""

    design_id: str = "design_001"
    v_inf_ms: float = 16.0
    alpha_deg: float = 3.0
    beta_deg: float = 0.0
    altitude_m: float = 100.0
    turbulence_intensity: float = 0.01
    turbulent_viscosity_ratio: float = 1.0
    max_iterations: int = 400
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS
    dihedral_deg: float = 0.0
    farfield_radius: float = 10.0
    preferred_solver: SolverMode = "auto"
    n_procs: int = 0

    def __post_init__(self) -> None:
        object.__setattr__(self, "design_id", _validate_design_id(self.design_id))
        object.__setattr__(self, "v_inf_ms", _require_finite_positive(self.v_inf_ms, "v_inf_ms"))
        object.__setattr__(self, "alpha_deg", _require_finite_range(self.alpha_deg, -30.0, 30.0, "alpha_deg"))
        object.__setattr__(self, "beta_deg", _require_finite_range(self.beta_deg, -30.0, 30.0, "beta_deg"))
        alt = float(self.altitude_m)
        if not np.isfinite(alt) or not (0.0 <= alt < 44000.0):
            raise ValueError(f"altitude_m doit être dans [0, 44000[ (reçu {self.altitude_m!r}).")
        object.__setattr__(self, "altitude_m", alt)

        ti = float(self.turbulence_intensity)
        if not np.isfinite(ti) or not (0.0 < ti <= 0.50):
            raise ValueError(f"turbulence_intensity doit être dans ]0, 0.50] (reçu {self.turbulence_intensity!r}).")
        object.__setattr__(self, "turbulence_intensity", ti)

        object.__setattr__(
            self,
            "turbulent_viscosity_ratio",
            _require_finite_positive(self.turbulent_viscosity_ratio, "turbulent_viscosity_ratio"),
        )
        max_it = int(self.max_iterations)
        if max_it < 10:
            raise ValueError(f"max_iterations doit être >= 10 (reçu {self.max_iterations!r}).")
        object.__setattr__(self, "max_iterations", max_it)

        te = float(self.minimum_te_thickness)
        if not np.isfinite(te) or te < 0.0:
            raise ValueError(f"minimum_te_thickness doit être >= 0 et fini (reçu {self.minimum_te_thickness!r}).")
        object.__setattr__(self, "minimum_te_thickness", te)

        dih = float(self.dihedral_deg)
        if not np.isfinite(dih) or not (-45.0 < dih < 45.0):
            raise ValueError(f"dihedral_deg doit être dans ]-45, 45[ (reçu {self.dihedral_deg!r}).")
        object.__setattr__(self, "dihedral_deg", dih)

        ff_rad = float(self.farfield_radius)
        if not np.isfinite(ff_rad) or ff_rad <= 1.0:
            raise ValueError(f"farfield_radius doit être fini et > 1.0 (reçu {self.farfield_radius!r}).")
        object.__setattr__(self, "farfield_radius", ff_rad)

        if self.preferred_solver not in {"auto", "su2", "openfoam", "openfoam_docker", "openfoam_wsl", "fallback"}:
            raise ValueError(f"preferred_solver invalide : {self.preferred_solver!r}.")

        procs = int(self.n_procs)
        if procs < 0:
            raise ValueError(f"n_procs doit être >= 0 (reçu {self.n_procs!r}).")
        object.__setattr__(self, "n_procs", procs)

    def effective_n_procs(self, cpu_count: int | None = None) -> int:
        """Return dynamically allocated CFD core count preserving UI responsiveness."""
        return allocate_cfd_cpu_cores(self.n_procs, cpu_count=cpu_count)


@dataclass(frozen=True)
class BoundaryConditions:
    """Freestream and k-omega SST turbulence boundary conditions."""

    u_inf_ms: float
    ux_ms: float
    uy_ms: float
    uz_ms: float
    p_inf_pa: float
    t_inf_k: float
    rho_inf_kg_m3: float
    mu_inf_pa_s: float
    nu_inf_m2_s: float
    a_inf_ms: float
    mach: float
    reynolds: float
    k_inf_m2_s2: float
    omega_inf_1_s: float
    nut_inf_m2_s: float
    y_plus_1_m: float


@dataclass(frozen=True)
class SolverAvailability:
    """Local availability of native, WSL2, and Docker CFD solvers and meshers."""

    su2_cfd: str | None
    simple_foam: str | None
    block_mesh: str | None
    snappy_hex_mesh: str | None
    gmsh: str | None
    docker: str | None = None
    wsl: str | None = None
    mpirun: str | None = None
    platform_name: str = sys.platform
    openfoam_docker_available: bool = False
    openfoam_wsl_available: bool = False
    openfoam_docker_image: str = "opencfd/openfoam-default"

    @property
    def has_native_solver(self) -> bool:
        """Return True when a native, WSL2, or Docker CFD solver is available."""
        return self.preferred_solver != "fallback"

    @property
    def preferred_solver(self) -> Literal["su2", "openfoam", "openfoam_wsl", "openfoam_docker", "fallback"]:
        """Return the highest-priority locally available solver or 'fallback'."""
        if self.su2_cfd:
            return "su2"
        if self.simple_foam:
            return "openfoam"
        if self.wsl and self.openfoam_wsl_available:
            return "openfoam_wsl"
        if self.docker and self.openfoam_docker_available:
            return "openfoam_docker"
        return "fallback"

    def to_dict(self) -> dict[str, Any]:
        """Serialize availability flags and paths to a plain dictionary."""
        return {
            "su2_cfd": self.su2_cfd,
            "simple_foam": self.simple_foam,
            "block_mesh": self.block_mesh,
            "snappy_hex_mesh": self.snappy_hex_mesh,
            "gmsh": self.gmsh,
            "docker": self.docker,
            "wsl": self.wsl,
            "mpirun": self.mpirun,
            "platform_name": self.platform_name,
            "openfoam_docker_available": self.openfoam_docker_available,
            "openfoam_wsl_available": self.openfoam_wsl_available,
            "openfoam_docker_image": self.openfoam_docker_image,
            "has_native_solver": self.has_native_solver,
            "preferred_solver": self.preferred_solver,
        }


def compute_rans_boundary_conditions(cfg: CFDConfig, ref_chord_m: float) -> BoundaryConditions:
    """Compute ISA freestream and k-omega SST turbulence inlet boundary quantities."""
    c_ref = _require_finite_positive(ref_chord_m, "ref_chord_m")
    t_inf = float(288.15 - 0.0065 * cfg.altitude_m)
    p_inf = float(101325.0 * (t_inf / 288.15) ** 5.25588)
    rho_inf, mu_inf = isa(cfg.altitude_m)
    nu_inf = float(mu_inf / rho_inf)
    a_inf = float(math.sqrt(1.4 * 287.053 * t_inf))
    mach = float(cfg.v_inf_ms / a_inf)
    reynolds = float(rho_inf * cfg.v_inf_ms * c_ref / mu_inf)

    alpha_rad = math.radians(cfg.alpha_deg)
    beta_rad = math.radians(cfg.beta_deg)
    ux = float(cfg.v_inf_ms * math.cos(alpha_rad) * math.cos(beta_rad))
    uy = float(-cfg.v_inf_ms * math.sin(beta_rad))
    uz = float(cfg.v_inf_ms * math.sin(alpha_rad) * math.cos(beta_rad))

    k_inf = float(max(1e-8, 1.5 * (cfg.v_inf_ms * cfg.turbulence_intensity) ** 2))
    nut_inf = float(max(1e-10, cfg.turbulent_viscosity_ratio * nu_inf))
    omega_inf = float(max(1e-4, k_inf / nut_inf))

    cf = 0.058 * (max(reynolds, 1e3) ** -0.2)
    u_tau = cfg.v_inf_ms * math.sqrt(cf / 2.0)
    y_plus_1 = float(np.clip(nu_inf / max(u_tau, 1e-6), 1e-5, 2e-3))

    return BoundaryConditions(
        u_inf_ms=float(cfg.v_inf_ms),
        ux_ms=ux,
        uy_ms=uy,
        uz_ms=uz,
        p_inf_pa=p_inf,
        t_inf_k=t_inf,
        rho_inf_kg_m3=float(rho_inf),
        mu_inf_pa_s=float(mu_inf),
        nu_inf_m2_s=nu_inf,
        a_inf_ms=a_inf,
        mach=mach,
        reynolds=reynolds,
        k_inf_m2_s2=k_inf,
        omega_inf_1_s=omega_inf,
        nut_inf_m2_s=nut_inf,
        y_plus_1_m=y_plus_1,
    )


def _which_any(
    names: tuple[str, ...],
    search_path: str | None = None,
    which_fn: Callable[..., str | None] | None = None,
) -> str | None:
    """Return the first matching executable across candidate names."""
    which = shutil.which if which_fn is None else which_fn
    which_kw: dict[str, Any] = {} if search_path is None else {"path": search_path}
    for name in names:
        hit = which(name, **which_kw)
        if hit:
            return hit
    return None


def _probe_wsl_openfoam(wsl_bin: str) -> bool:
    """Check whether OpenFOAM simpleFoam is available inside WSL2."""
    try:
        res = subprocess.run(
            [wsl_bin, "-e", "sh", "-lc", "command -v simpleFoam >/dev/null 2>&1"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return res.returncode == 0
    except Exception:
        return False


def _probe_docker_daemon(docker_bin: str) -> bool:
    """Check whether Docker CLI can communicate with an active daemon."""
    try:
        res = subprocess.run(
            [docker_bin, "info"],
            capture_output=True,
            text=True,
            timeout=3.0,
        )
        return res.returncode == 0
    except Exception:
        return False


def detect_cfd_solvers(
    search_path: str | None = None,
    *,
    platform_name: str | None = None,
    probe_containers: bool = False,
    docker_probe: Callable[[str], bool] | None = None,
    wsl_probe: Callable[[str], bool] | None = None,
    docker_image: str = "opencfd/openfoam-default",
    which_fn: Callable[..., str | None] | None = None,
) -> SolverAvailability:
    """Detect native SU2/OpenFOAM executables and optional Docker/WSL2 backends across OSes."""
    plat = platform_name or sys.platform
    is_win = plat.startswith("win")

    su2_names = ("SU2_CFD.exe", "SU2_CFD") if is_win else ("SU2_CFD",)
    foam_names = ("simpleFoam.exe", "simpleFoam") if is_win else ("simpleFoam",)
    block_names = ("blockMesh.exe", "blockMesh") if is_win else ("blockMesh",)
    snappy_names = ("snappyHexMesh.exe", "snappyHexMesh") if is_win else ("snappyHexMesh",)
    gmsh_names = ("gmsh.exe", "gmsh") if is_win else ("gmsh",)
    mpi_names = ("mpiexec.exe", "mpiexec", "mpirun") if is_win else ("mpirun", "mpiexec")
    docker_names = ("docker.exe", "docker") if is_win else ("docker",)
    wsl_names = ("wsl.exe", "wsl") if is_win else ()

    su2_bin = _which_any(su2_names, search_path, which_fn)
    foam_bin = _which_any(foam_names, search_path, which_fn)
    block_bin = _which_any(block_names, search_path, which_fn)
    snappy_bin = _which_any(snappy_names, search_path, which_fn)
    gmsh_bin = _which_any(gmsh_names, search_path, which_fn)
    mpi_bin = _which_any(mpi_names, search_path, which_fn)
    docker_bin = _which_any(docker_names, search_path, which_fn)
    wsl_bin = _which_any(wsl_names, search_path, which_fn) if wsl_names else None

    wsl_ok = False
    if wsl_bin:
        if wsl_probe is not None:
            wsl_ok = bool(wsl_probe(wsl_bin))
        elif probe_containers:
            wsl_ok = _probe_wsl_openfoam(wsl_bin)

    docker_ok = False
    if docker_bin:
        if docker_probe is not None:
            docker_ok = bool(docker_probe(docker_bin))
        elif probe_containers:
            docker_ok = _probe_docker_daemon(docker_bin)

    return SolverAvailability(
        su2_cfd=su2_bin,
        simple_foam=foam_bin,
        block_mesh=block_bin,
        snappy_hex_mesh=snappy_bin,
        gmsh=gmsh_bin,
        docker=docker_bin,
        wsl=wsl_bin,
        mpirun=mpi_bin,
        platform_name=plat,
        openfoam_docker_available=docker_ok,
        openfoam_wsl_available=wsl_ok,
        openfoam_docker_image=docker_image,
    )


def build_solver_command(
    mode: str,
    case_dir: str | Path,
    *,
    solver_executable: str | None = None,
    n_procs: int = 1,
    platform_name: str | None = None,
    docker_image: str = "opencfd/openfoam-default",
    mpirun_executable: str | None = None,
) -> list[str]:
    """Construct an OS-appropriate CFD command line for SU2, native OpenFOAM, WSL2, or Docker."""
    procs = max(1, int(n_procs))
    if mode == "su2":
        exe = solver_executable or ("SU2_CFD.exe" if (platform_name or sys.platform).startswith("win") else "SU2_CFD")
        if procs > 1 and mpirun_executable:
            return [mpirun_executable, "-np", str(procs), exe, "0/su2_config.cfg"]
        return [exe, "0/su2_config.cfg"]

    if mode == "openfoam":
        exe = solver_executable or "simpleFoam"
        if procs > 1 and mpirun_executable:
            return [mpirun_executable, "-np", str(procs), exe, "-parallel"]
        return [exe]

    if mode == "openfoam_docker":
        docker_bin = solver_executable or "docker"
        host_mount = to_docker_mount_path(case_dir)
        inner_cmd = "blockMesh && snappyHexMesh -overwrite && simpleFoam"
        if procs > 1:
            inner_cmd = (
                "blockMesh && snappyHexMesh -overwrite && decomposePar -force && "
                f"mpirun -np {procs} simpleFoam -parallel"
            )
        return [
            docker_bin,
            "run",
            "--rm",
            "-v",
            f"{host_mount}:/case",
            "-w",
            "/case",
            docker_image,
            "bash",
            "-lc",
            inner_cmd,
        ]

    if mode == "openfoam_wsl":
        wsl_bin = solver_executable or "wsl.exe"
        wsl_dir = to_wsl_path(case_dir)
        inner_cmd = f"cd '{wsl_dir}' && blockMesh && snappyHexMesh -overwrite && simpleFoam"
        if procs > 1:
            inner_cmd = (
                f"cd '{wsl_dir}' && blockMesh && snappyHexMesh -overwrite && "
                f"decomposePar -force && mpirun -np {procs} simpleFoam -parallel"
            )
        return [wsl_bin, "-e", "bash", "-lc", inner_cmd]

    raise ValueError(f"Mode de solveur CFD non exécutable en natif : {mode!r}.")


def _render_block_mesh_dict(domain_bounds: tuple[float, float, float, float, float, float]) -> str:
    """Generate OpenFOAM system/blockMeshDict content around the aircraft bounding box."""
    xmin, xmax, ymin, ymax, zmin, zmax = domain_bounds
    return f"""/*--------------------------------*- C++ -*----------------------------------*\\
| =========                 |                                                 |
| \\\\      /  F ield         | OpenFOAM: The Open Source CFD Toolbox           |
|  \\\\    /   O peration     | Generated by droneopt.cfd_runner                |
|   \\\\  /    A nd           |                                                 |
|    \\\\/     M anipulation  |                                                 |
\\*---------------------------------------------------------------------------*/
FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      blockMeshDict;
}}

convertToMeters 1.0;

vertices
(
    ({xmin:.6f} {ymin:.6f} {zmin:.6f})
    ({xmax:.6f} {ymin:.6f} {zmin:.6f})
    ({xmax:.6f} {ymax:.6f} {zmin:.6f})
    ({xmin:.6f} {ymax:.6f} {zmin:.6f})
    ({xmin:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymin:.6f} {zmax:.6f})
    ({xmax:.6f} {ymax:.6f} {zmax:.6f})
    ({xmin:.6f} {ymax:.6f} {zmax:.6f})
);

blocks
(
    hex (0 1 2 3 4 5 6 7) (48 32 32) simpleGrading (1 1 1)
);

edges
(
);

boundary
(
    inlet
    {{
        type patch;
        faces
        (
            (0 4 7 3)
        );
    }}
    outlet
    {{
        type patch;
        faces
        (
            (1 2 6 5)
        );
    }}
    farfield
    {{
        type patch;
        faces
        (
            (0 1 5 4)
            (3 7 6 2)
            (0 3 2 1)
            (4 5 6 7)
        );
    }}
);

mergePatchPairs
(
);
"""


def _render_snappy_hex_mesh_dict(
    wake_bounds: tuple[float, float, float, float, float, float],
    interior_pt: tuple[float, float, float],
    first_layer_m: float,
) -> str:
    """Generate OpenFOAM system/snappyHexMeshDict targeting geometry/geometry.stl."""
    wx0, wx1, wy0, wy1, wz0, wz1 = wake_bounds
    px, py, pz = interior_pt
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      snappyHexMeshDict;
}}

castellatedMesh true;
snap            true;
addLayers       true;

geometry
{{
    geometry.stl
    {{
        type triSurfaceMesh;
        file "../geometry/geometry.stl";
        name wing;
    }}
    wakeBox
    {{
        type searchableBox;
        min ({wx0:.6f} {wy0:.6f} {wz0:.6f});
        max ({wx1:.6f} {wy1:.6f} {wz1:.6f});
    }}
}}

castellatedMeshControls
{{
    maxLocalCells       500000;
    maxGlobalCells      2500000;
    minRefinementCells  10;
    maxLoadUnbalance    0.10;
    nCellsBetweenLevels 3;

    features ();

    refinementSurfaces
    {{
        wing
        {{
            level (4 6);
            patchInfo {{ type wall; }}
        }}
    }}

    resolveFeatureAngle 30;

    refinementRegions
    {{
        wakeBox
        {{
            mode inside;
            levels ((1E15 3));
        }}
    }}

    locationInMesh ({px:.6f} {py:.6f} {pz:.6f});
    allowFreeStandingZoneFaces true;
}}

snapControls
{{
    nSmoothPatch    3;
    tolerance       2.0;
    nSolveIter      50;
    nRelaxIter      5;
    nFeatureSnapIter 10;
}}

addLayersControls
{{
    relativeSizes       false;
    layers
    {{
        "wing.*"
        {{
            nSurfaceLayers 8;
        }}
    }}
    expansionRatio      1.2;
    firstLayerThickness {first_layer_m:.6e};
    minThickness        {0.25 * first_layer_m:.6e};
    nGrow               0;
    featureAngle        60;
    nRelaxIter          5;
    nSmoothSurfaceNormals 1;
    nSmoothNormals      3;
    nSmoothThickness    10;
    maxFaceThicknessRatio 0.5;
    maxThicknessToMedialRatio 0.3;
    minMedianAxisAngle  90;
    nBufferCellsNoExtrude 0;
    nLayerIter          50;
}}

meshQualityControls
{{
    maxNonOrtho         65;
    maxBoundarySkewness 20;
    maxInternalSkewness 4;
    maxConcave          80;
    minVol              1e-13;
    minTetQuality       1e-15;
    minArea             -1;
    minTwist            0.02;
    minDeterminant      0.001;
    minFaceWeight       0.02;
    minVolRatio         0.01;
    minTriangleTwist    -1;
    nSmoothScale        4;
    errorReduction      0.75;
}}

mergeTolerance 1e-6;
"""


def _render_mesh_dict(
    bc: BoundaryConditions,
    c_ref: float,
    span_m: float,
    domain_bounds: tuple[float, float, float, float, float, float],
) -> str:
    """Generate unified GMSH / SU2 / cfMesh meshing configuration system/meshDict."""
    dxmin, dxmax, dymin, dymax, dzmin, dzmax = domain_bounds
    surf_size = max(0.003, 0.02 * c_ref)
    far_size = max(0.20, 0.40 * span_m)
    return f"""// Unified GMSH / SU2 / cfMesh meshing configuration
// Generated by droneopt.cfd_runner for RANS k-omega SST

surfaceFile "../geometry/geometry.stl";
meshFormat  "su2";
outputMesh  "geometry/volume_mesh.su2";

maxCellSize       {far_size:.6f};
minCellSize       {surf_size * 0.5:.6f};
boundaryCellSize  {surf_size:.6f};

domainBox
{{
    xmin {dxmin:.6f};
    xmax {dxmax:.6f};
    ymin {dymin:.6f};
    ymax {dymax:.6f};
    zmin {dzmin:.6f};
    zmax {dzmax:.6f};
}}

boundaryLayers
{{
    nLayers             12;
    thicknessRatio      1.2;
    firstLayerThickness {bc.y_plus_1_m:.6e};
    targetYPlus         1.0;
}}

localRefinement
{{
    wing
    {{
        cellSize {surf_size:.6f};
    }}
}}
"""


def _render_control_dict(
    cfg: CFDConfig,
    bc: BoundaryConditions,
    s_ref: float,
    c_ref: float,
    x_cg_m: float,
) -> str:
    """Generate OpenFOAM system/controlDict with aerodynamic forceCoeffs."""
    alpha_rad = math.radians(cfg.alpha_deg)
    lift_x, lift_z = -math.sin(alpha_rad), math.cos(alpha_rad)
    drag_x, drag_z = math.cos(alpha_rad), math.sin(alpha_rad)
    write_interval = max(10, cfg.max_iterations // 10)
    return f"""FoamFile
{{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      controlDict;
}}

application     simpleFoam;
startFrom       startTime;
startTime       0;
stopAt          endTime;
endTime         {cfg.max_iterations};
deltaT          1;
writeControl    timeStep;
writeInterval   {write_interval};
purgeWrite      2;
writeFormat     ascii;
writePrecision  8;
timeFormat      general;
timePrecision   6;
runTimeModifiable true;

functions
{{
    forceCoeffs
    {{
        type            forceCoeffs;
        libs            ("libforces.so");
        writeControl    timeStep;
        writeInterval   1;
        patches         (wing);
        rho             rhoInf;
        rhoInf          {bc.rho_inf_kg_m3:.6f};
        CofR            ({x_cg_m:.6f} 0 0);
        liftDir         ({lift_x:.6f} 0 {lift_z:.6f});
        dragDir         ({drag_x:.6f} 0 {drag_z:.6f});
        pitchAxis       (0 1 0);
        magUInf         {bc.u_inf_ms:.6f};
        lRef            {c_ref:.6f};
        Aref            {s_ref:.6f};
    }}
}}
"""


def _render_fv_schemes() -> str:
    """Generate OpenFOAM system/fvSchemes for steady RANS k-omega SST."""
    return """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSchemes;
}

ddtSchemes      { default steadyState; }
gradSchemes     { default Gauss linear; grad(U) cellLimited Gauss linear 1; }
divSchemes
{
    default                         none;
    div(phi,U)                      bounded Gauss linearUpwind grad(U);
    div(phi,k)                      bounded Gauss upwind;
    div(phi,omega)                  bounded Gauss upwind;
    div((nuEff*dev2(T(grad(U)))))   Gauss linear;
}
laplacianSchemes { default Gauss linear corrected; }
interpolationSchemes { default linear; }
snGradSchemes   { default corrected; }
wallDist        { method meshWave; }
"""


def _render_fv_solution() -> str:
    """Generate OpenFOAM system/fvSolution for SIMPLE k-omega SST coupling."""
    return """FoamFile
{
    version     2.0;
    format      ascii;
    class       dictionary;
    object      fvSolution;
}

solvers
{
    p     { solver GAMG; tolerance 1e-6; relTol 0.01; smoother GaussSeidel; }
    U     { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; }
    k     { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; }
    omega { solver smoothSolver; smoother symGaussSeidel; tolerance 1e-6; relTol 0.05; }
}

SIMPLE
{
    nNonOrthogonalCorrectors 0;
    consistent               yes;
    residualControl
    {
        p     1e-5;
        U     1e-5;
        k     1e-5;
        omega 1e-5;
    }
}

relaxationFactors
{
    fields    { p 0.3; }
    equations { U 0.7; k 0.7; omega 0.7; }
}
"""


def _write_openfoam_zero_fields(zero_dir: Path, bc: BoundaryConditions) -> None:
    """Write initial and boundary fields U, p, k, omega, nut in 0/."""
    (zero_dir / "U").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class volVectorField;
    object U;
}}
dimensions [0 1 -1 0 0 0 0];
internalField uniform ({bc.ux_ms:.6f} {bc.uy_ms:.6f} {bc.uz_ms:.6f});
boundaryField
{{
    inlet    {{ type freestreamVelocity; freestreamValue uniform ({bc.ux_ms:.6f} {bc.uy_ms:.6f} {bc.uz_ms:.6f}); }}
    outlet   {{ type inletOutlet; inletValue uniform ({bc.ux_ms:.6f} {bc.uy_ms:.6f} {bc.uz_ms:.6f}); value uniform ({bc.ux_ms:.6f} {bc.uy_ms:.6f} {bc.uz_ms:.6f}); }}
    farfield {{ type freestreamVelocity; freestreamValue uniform ({bc.ux_ms:.6f} {bc.uy_ms:.6f} {bc.uz_ms:.6f}); }}
    wing     {{ type noSlip; }}
}}
""",
        encoding="utf-8",
    )
    (zero_dir / "p").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class volScalarField;
    object p;
}}
// Freestream static pressure p_inf_pa = {bc.p_inf_pa:.2f} Pa
dimensions [0 2 -2 0 0 0 0];
internalField uniform 0;
boundaryField
{{
    inlet    {{ type freestreamPressure; freestreamValue uniform 0; }}
    outlet   {{ type freestreamPressure; freestreamValue uniform 0; }}
    farfield {{ type freestreamPressure; freestreamValue uniform 0; }}
    wing     {{ type zeroGradient; }}
}}
""",
        encoding="utf-8",
    )
    (zero_dir / "k").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class volScalarField;
    object k;
}}
dimensions [0 2 -2 0 0 0 0];
internalField uniform {bc.k_inf_m2_s2:.6e};
boundaryField
{{
    inlet    {{ type fixedValue; value uniform {bc.k_inf_m2_s2:.6e}; }}
    outlet   {{ type zeroGradient; }}
    farfield {{ type fixedValue; value uniform {bc.k_inf_m2_s2:.6e}; }}
    wing     {{ type kqRWallFunction; value uniform {bc.k_inf_m2_s2:.6e}; }}
}}
""",
        encoding="utf-8",
    )
    (zero_dir / "omega").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class volScalarField;
    object omega;
}}
dimensions [0 0 -1 0 0 0 0];
internalField uniform {bc.omega_inf_1_s:.6e};
boundaryField
{{
    inlet    {{ type fixedValue; value uniform {bc.omega_inf_1_s:.6e}; }}
    outlet   {{ type zeroGradient; }}
    farfield {{ type fixedValue; value uniform {bc.omega_inf_1_s:.6e}; }}
    wing     {{ type omegaWallFunction; value uniform {bc.omega_inf_1_s:.6e}; }}
}}
""",
        encoding="utf-8",
    )
    (zero_dir / "nut").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class volScalarField;
    object nut;
}}
dimensions [0 2 -1 0 0 0 0];
internalField uniform {bc.nut_inf_m2_s:.6e};
boundaryField
{{
    inlet    {{ type calculated; value uniform {bc.nut_inf_m2_s:.6e}; }}
    outlet   {{ type calculated; value uniform {bc.nut_inf_m2_s:.6e}; }}
    farfield {{ type calculated; value uniform {bc.nut_inf_m2_s:.6e}; }}
    wing     {{ type nutkWallFunction; value uniform 0; }}
}}
""",
        encoding="utf-8",
    )


def _render_su2_config(
    cfg: CFDConfig,
    bc: BoundaryConditions,
    s_ref: float,
    c_ref: float,
    x_cg_m: float,
) -> str:
    """Generate SU2 RANS k-omega SST configuration file 0/su2_config.cfg."""
    low_diss_line = "ROE_LOW_DISSIPATION= FD\n" if bc.mach < 0.3 else ""
    return f"""% SU2 RANS k-omega SST configuration generated by droneopt.cfd_runner
SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

MACH_NUMBER= {bc.mach:.6f}
AOA= {cfg.alpha_deg:.4f}
SIDESLIP_ANGLE= {cfg.beta_deg:.4f}
FREESTREAM_OPTION= TEMPERATURE_FS
FREESTREAM_PRESSURE= {bc.p_inf_pa:.4f}
FREESTREAM_TEMPERATURE= {bc.t_inf_k:.4f}
REYNOLDS_NUMBER= {bc.reynolds:.2f}
REYNOLDS_LENGTH= {c_ref:.6f}
FREESTREAM_TURBULENCEINTENSITY= {cfg.turbulence_intensity:.6f}
FREESTREAM_TURB2LAMVISCRATIO= {cfg.turbulent_viscosity_ratio:.4f}

REF_ORIGIN_MOMENT_X= {x_cg_m:.6f}
REF_ORIGIN_MOMENT_Y= 0.0
REF_ORIGIN_MOMENT_Z= 0.0
REF_LENGTH= {c_ref:.6f}
REF_AREA= {s_ref:.6f}

MARKER_HEATFLUX= ( WALL, 0.0 )
MARKER_FAR= ( FARFIELD )
MARKER_PLOTTING= ( WALL )
MARKER_MONITORING= ( WALL )

CONV_NUM_METHOD_FLOW= ROE
{low_diss_line}MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= 2.0
CFL_ADAPT= YES
CFL_ADAPT_PARAM= ( 0.5, 1.1, 0.5, 10.0 )
ITER= {cfg.max_iterations}

SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_TKE, LIFT, DRAG, MOMENT_Y )
HISTORY_OUTPUT= ( ITER, RMS_RES, AERO_COEFF )
MESH_FILENAME= geometry/volume_mesh.su2
MESH_FORMAT= SU2
CONV_FILENAME= results/history
VOLUME_FILENAME= results/flow
SURFACE_FILENAME= results/surface_flow
OUTPUT_FILES= ( RESTART, PARAVIEW, SURFACE_PARAVIEW )
"""


def _write_run_scripts(case_dir: Path) -> None:
    """Write portable POSIX shell and Windows batch run scripts for the CFD case."""
    sh_path = case_dir / "run_cfd.sh"
    sh_path.write_text(
        """#!/bin/sh
set -eu
CASE_DIR="$(cd "$(dirname "$0")" && pwd)"
cd "$CASE_DIR"

if command -v SU2_CFD >/dev/null 2>&1; then
    if [ ! -s geometry/volume_mesh.su2 ]; then
        echo "[CFD] Erreur : geometry/volume_mesh.su2 manquant ou vide." | tee solver.log
        exit 1
    fi
    echo "[CFD] Lancement SU2_CFD (RANS k-omega SST)..." | tee solver.log
    SU2_CFD 0/su2_config.cfg >> solver.log 2>&1
elif command -v simpleFoam >/dev/null 2>&1; then
    echo "[CFD] Lancement OpenFOAM (RANS k-omega SST)..." | tee solver.log
    if command -v blockMesh >/dev/null 2>&1; then
        blockMesh >> solver.log 2>&1
    fi
    if command -v snappyHexMesh >/dev/null 2>&1; then
        snappyHexMesh -overwrite >> solver.log 2>&1
    fi
    simpleFoam >> solver.log 2>&1
elif command -v docker >/dev/null 2>&1 && docker info >/dev/null 2>&1; then
    echo "[CFD] Lancement OpenFOAM via Docker..." | tee solver.log
    docker run --rm -v "$CASE_DIR:/case" -w /case opencfd/openfoam-default bash -lc "blockMesh && snappyHexMesh -overwrite && simpleFoam" >> solver.log 2>&1
else
    echo "[CFD] Aucun solveur local (SU2_CFD / simpleFoam / Docker) detecte. Dossier pret pour export." | tee solver.log
    exit 0
fi
""",
        encoding="utf-8",
    )
    os.chmod(sh_path, 0o755)

    bat_path = case_dir / "run_cfd.bat"
    bat_path.write_text(
        """@echo off
cd /d "%~dp0"
where SU2_CFD >nul 2>nul
if %ERRORLEVEL%==0 (
    if not exist "geometry\\volume_mesh.su2" (
        echo [CFD] Erreur : geometry\\volume_mesh.su2 manquant ou vide. > solver.log
        exit /b 1
    )
    echo [CFD] Lancement SU2_CFD... > solver.log
    SU2_CFD 0\\su2_config.cfg >> solver.log 2>&1
    exit /b %ERRORLEVEL%
)
where simpleFoam >nul 2>nul
if %ERRORLEVEL%==0 (
    echo [CFD] Lancement OpenFOAM... > solver.log
    where blockMesh >nul 2>nul && blockMesh >> solver.log 2>&1
    where snappyHexMesh >nul 2>nul && snappyHexMesh -overwrite >> solver.log 2>&1
    simpleFoam >> solver.log 2>&1
    exit /b %ERRORLEVEL%
)
where wsl >nul 2>nul
if %ERRORLEVEL%==0 (
    wsl -e sh -lc "command -v simpleFoam >/dev/null 2>&1" >nul 2>nul
    if %ERRORLEVEL%==0 (
        echo [CFD] Lancement OpenFOAM via WSL2... > solver.log
        wsl -e bash -lc "cd \\"$(wslpath '%~dp0')\\" && blockMesh && snappyHexMesh -overwrite && simpleFoam" >> solver.log 2>&1
        exit /b %ERRORLEVEL%
    )
)
where docker >nul 2>nul
if %ERRORLEVEL%==0 (
    docker info >nul 2>nul
    if %ERRORLEVEL%==0 (
        echo [CFD] Lancement OpenFOAM via Docker... > solver.log
        docker run --rm -v "%CD%:/case" -w /case opencfd/openfoam-default bash -lc "blockMesh && snappyHexMesh -overwrite && simpleFoam" >> solver.log 2>&1
        exit /b %ERRORLEVEL%
    )
)
echo [CFD] Aucun solveur local (SU2_CFD / simpleFoam / WSL2 / Docker) detecte. > solver.log
exit /b 0
""",
        encoding="utf-8",
    )


def prepare_cfd_case(
    design: Any,
    config: CFDConfig | None = None,
    *,
    cases_root: str | Path = "cfd_cases",
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    x_cg_m: float | None = None,
    generate_su2_mesh: bool = False,
) -> Path:
    """Create a complete RANS k-omega SST CFD case directory ready for execution or export."""
    cfg = config or CFDConfig()
    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=cfg.dihedral_deg,
    )
    pf = planform(wing_design)
    s_ref = float(pf.S)
    c_ref = float(pf.mac)
    span_m = float(pf.span)
    cg_x = float(x_cg_m) if (x_cg_m is not None and np.isfinite(x_cg_m)) else 0.30 * float(pf.c[0])

    bc = compute_rans_boundary_conditions(cfg, ref_chord_m=c_ref)

    case_dir = normalize_host_path(cases_root) / cfg.design_id
    geom_dir = case_dir / "geometry"
    system_dir = case_dir / "system"
    constant_dir = case_dir / "constant"
    zero_dir = case_dir / "0"
    results_dir = case_dir / "results"
    for folder in (geom_dir, system_dir, constant_dir, zero_dir, results_dir):
        folder.mkdir(parents=True, exist_ok=True)

    stl_path = geom_dir / "geometry.stl"
    effective_mission = mission or Mission(thickness_ratio=thickness_ratio, altitude_m=cfg.altitude_m, v_cruise=cfg.v_inf_ms)
    wing_mesh = build_wing_mesh(
        wing_design,
        mission=effective_mission,
        winglets=resolved_winglets,
        dihedral_deg=resolved_dihedral,
        minimum_airfoil_TE_thickness=cfg.minimum_te_thickness,
    )
    export_stl(
        wing_mesh,
        stl_path,
        minimum_TE_thickness=cfg.minimum_te_thickness,
    )
    if generate_su2_mesh:
        generate_volume_mesh(
            stl_path,
            geom_dir / "volume_mesh.su2",
            farfield_radius=cfg.farfield_radius,
        )

    xmin, xmax, ymin, ymax, zmin, zmax = (float(v) for v in wing_mesh.bounds)
    pad = max(1.0, 5.0 * span_m)
    domain_bounds = (
        xmin - pad,
        xmax + 2.0 * pad,
        ymin - pad,
        ymax + pad,
        zmin - pad,
        zmax + pad,
    )
    wake_bounds = (
        xmin - 0.5 * c_ref,
        xmax + 4.0 * c_ref,
        ymin - 0.2 * span_m,
        ymax + 0.2 * span_m,
        zmin - 0.5 * c_ref,
        zmax + 0.5 * c_ref,
    )
    interior_pt = (domain_bounds[0] + 0.5, 0.0, domain_bounds[5] - 0.5)

    (system_dir / "blockMeshDict").write_text(_render_block_mesh_dict(domain_bounds), encoding="utf-8")
    (system_dir / "snappyHexMeshDict").write_text(
        _render_snappy_hex_mesh_dict(wake_bounds, interior_pt, bc.y_plus_1_m),
        encoding="utf-8",
    )
    (system_dir / "meshDict").write_text(
        _render_mesh_dict(bc, c_ref, span_m, domain_bounds),
        encoding="utf-8",
    )
    (system_dir / "controlDict").write_text(
        _render_control_dict(cfg, bc, s_ref, c_ref, cg_x),
        encoding="utf-8",
    )
    (system_dir / "fvSchemes").write_text(_render_fv_schemes(), encoding="utf-8")
    (system_dir / "fvSolution").write_text(_render_fv_solution(), encoding="utf-8")

    (constant_dir / "transportProperties").write_text(
        f"""FoamFile
{{
    version 2.0;
    format ascii;
    class dictionary;
    object transportProperties;
}}
transportModel Newtonian;
nu [0 2 -1 0 0 0 0] {bc.nu_inf_m2_s:.6e};
""",
        encoding="utf-8",
    )
    (constant_dir / "turbulenceProperties").write_text(
        """FoamFile
{
    version 2.0;
    format ascii;
    class dictionary;
    object turbulenceProperties;
}
simulationType RAS;
RAS
{
    RASModel        kOmegaSST;
    turbulence      on;
    printCoeffs     on;
}
""",
        encoding="utf-8",
    )

    _write_openfoam_zero_fields(zero_dir, bc)
    (zero_dir / "su2_config.cfg").write_text(
        _render_su2_config(cfg, bc, s_ref, c_ref, cg_x),
        encoding="utf-8",
    )
    _write_run_scripts(case_dir)

    metadata = {
        "config": asdict(cfg),
        "boundary_conditions": asdict(bc),
        "reference": {
            "s_ref_m2": s_ref,
            "c_ref_m": c_ref,
            "span_m": span_m,
            "x_cg_m": cg_x,
            "thickness_ratio": thickness_ratio,
        },
        "design": {
            "span": float(wing_design.span),
            "chords": [float(v) for v in wing_design.chords],
            "sweeps": [float(v) for v in wing_design.sweeps],
            "twists": [float(v) for v in wing_design.twists],
            "camber": float(wing_design.camber),
            "reflex": float(wing_design.reflex),
            "dihedral_deg": float(resolved_dihedral),
            "thickness_ratio": float(thickness_ratio),
        },
        "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
        "mode": "prepared",
        "solver_executable": None,
        "fallback_step_delay_s": 0.01,
    }
    _atomic_write_json(case_dir / "case_metadata.json", metadata)
    _atomic_write_json(
        case_dir / "cfd_status.json",
        {
            "design_id": cfg.design_id,
            "status": "prepared",
            "mode": "prepared",
            "is_fallback": False,
            "iteration": 0,
            "max_iterations": cfg.max_iterations,
            "fraction": 0.0,
            "pid": None,
            "cl": None,
            "cd": None,
            "cm": None,
            "residuals": {},
            "elapsed_s": 0.0,
            "error": "",
        },
    )
    return case_dir


def _popen_detached_kwargs(platform_name: str | None = None) -> dict[str, Any]:
    """Return OS-specific subprocess.Popen keyword arguments for detached background execution."""
    plat = platform_name or sys.platform
    if plat.startswith("win"):
        return {"creationflags": getattr(subprocess, "CREATE_NEW_PROCESS_GROUP", 0x00000200)}
    return {"start_new_session": True}


def _resolve_solver_mode(
    preferred_solver: SolverMode,
    solvers: SolverAvailability,
) -> tuple[Literal["su2", "openfoam", "openfoam_docker", "openfoam_wsl", "fallback"], str | None]:
    """Resolve effective execution mode and solver executable path."""
    if preferred_solver == "fallback":
        return "fallback", None
    if preferred_solver == "su2":
        return ("su2", solvers.su2_cfd) if solvers.su2_cfd else ("fallback", None)
    if preferred_solver == "openfoam":
        return ("openfoam", solvers.simple_foam) if solvers.simple_foam else ("fallback", None)
    if preferred_solver == "openfoam_wsl":
        if solvers.wsl and solvers.openfoam_wsl_available:
            return "openfoam_wsl", solvers.wsl
        return "fallback", None
    if preferred_solver == "openfoam_docker":
        if solvers.docker and solvers.openfoam_docker_available:
            return "openfoam_docker", solvers.docker
        return "fallback", None
    mode = solvers.preferred_solver
    if mode == "su2":
        return "su2", solvers.su2_cfd
    if mode == "openfoam":
        return "openfoam", solvers.simple_foam
    if mode == "openfoam_wsl":
        return "openfoam_wsl", solvers.wsl
    if mode == "openfoam_docker":
        return "openfoam_docker", solvers.docker
    return "fallback", None


def launch_cfd_case(
    design: Any,
    config: CFDConfig | None = None,
    *,
    cases_root: str | Path = "cfd_cases",
    mission: Mission | None = None,
    param_mode: str = "smooth",
    winglets: WingletConfig | Mapping[str, Any] | None = None,
    x_cg_m: float | None = None,
    solver_search_path: str | None = None,
    precomputed_results: Mapping[str, Any] | Path | str | None = None,
    fallback_step_delay_s: float = 0.01,
    probe_containers: bool = False,
) -> dict[str, Any]:
    """Prepare a CFD case directory and launch the non-blocking solver or fallback worker."""
    cfg = config or CFDConfig()
    delay = float(fallback_step_delay_s)
    if not np.isfinite(delay) or delay < 0.0:
        raise ValueError("fallback_step_delay_s doit être fini et >= 0.")

    case_dir = prepare_cfd_case(
        design,
        cfg,
        cases_root=cases_root,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        x_cg_m=x_cg_m,
    )

    solvers = detect_cfd_solvers(
        search_path=solver_search_path,
        probe_containers=probe_containers,
    )
    mode, solver_exe = _resolve_solver_mode(cfg.preferred_solver, solvers)
    is_fallback = mode == "fallback"
    n_procs_effective = cfg.effective_n_procs()

    if precomputed_results is not None:
        if isinstance(precomputed_results, (str, Path)):
            pre_data = json.loads(normalize_host_path(precomputed_results).read_text(encoding="utf-8"))
        else:
            pre_data = dict(precomputed_results)
        _atomic_write_json(case_dir / "results" / "precomputed_input.json", pre_data)

    meta_path = case_dir / "case_metadata.json"
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    meta["mode"] = mode
    meta["solver_executable"] = solver_exe
    meta["mpirun_executable"] = solvers.mpirun
    meta["docker_image"] = solvers.openfoam_docker_image
    meta["n_procs_effective"] = n_procs_effective
    meta["fallback_step_delay_s"] = delay
    _atomic_write_json(meta_path, meta)

    stop_file = case_dir / "STOP"
    if stop_file.exists():
        stop_file.unlink()

    _atomic_write_json(
        case_dir / "cfd_status.json",
        {
            "design_id": cfg.design_id,
            "status": "running",
            "mode": mode,
            "is_fallback": is_fallback,
            "iteration": 0,
            "max_iterations": cfg.max_iterations,
            "n_procs": n_procs_effective,
            "fraction": 0.0,
            "pid": None,
            "cl": None,
            "cd": None,
            "cm": None,
            "residuals": {},
            "elapsed_s": 0.0,
            "error": "",
        },
    )

    project_root = Path(__file__).resolve().parents[1]
    env = dict(os.environ, OMP_NUM_THREADS="1", OPENBLAS_NUM_THREADS="1")
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else str(project_root)
    if solver_search_path is not None:
        env["PATH"] = solver_search_path

    log_path = case_dir / "solver.log"
    with open(log_path, "w", encoding="utf-8") as log_file:
        proc = subprocess.Popen(
            [sys.executable, "-m", "droneopt.cfd_runner", str(case_dir)],
            cwd=str(project_root),
            env=env,
            stdout=log_file,
            stderr=subprocess.STDOUT,
            **_popen_detached_kwargs(),
        )

    status_path = case_dir / "cfd_status.json"
    cur_status = json.loads(status_path.read_text(encoding="utf-8"))
    if cur_status.get("status") == "running" and cur_status.get("pid") is None:
        cur_status["pid"] = int(proc.pid)
        _atomic_write_json(status_path, cur_status)

    return {
        "case_dir": case_dir,
        "design_id": cfg.design_id,
        "mode": mode,
        "is_fallback": is_fallback,
        "solver_executable": solver_exe,
        "n_procs": n_procs_effective,
        "pid": int(proc.pid),
        "log_path": log_path,
        "status_path": status_path,
    }


def _parse_solver_line(line: str, state: dict[str, Any]) -> None:
    """Extract iteration count, residuals, and aerodynamic coefficients from a solver output line."""
    for pat in _ITER_PATTERNS:
        m = pat.search(line)
        if m:
            state["iteration"] = int(float(m.group(1)))
            break
    if m_cl := _CL_PATTERN.search(line):
        state["cl"] = float(m_cl.group(1))
    if m_cd := _CD_PATTERN.search(line):
        state["cd"] = float(m_cd.group(1))
    if m_cm := _CM_PATTERN.search(line):
        state["cm"] = float(m_cm.group(1))
    for match in _RES_PATTERN.finditer(line):
        field_name = match.group(1) or match.group(3)
        res_val = match.group(2) or match.group(4)
        if field_name and res_val:
            state["residuals"][field_name] = float(res_val)


def _compute_calibrated_fallback_data(meta: Mapping[str, Any]) -> tuple[dict[str, Any], list[dict[str, Any]]]:
    """Compute physically calibrated k-omega SST fallback summary and polar using AeroSandbox VLM."""
    import aerosandbox as asb

    cfg_dict = meta["config"]
    bc_dict = meta["boundary_conditions"]
    ref = meta["reference"]
    design_dict = meta["design"]
    winglets_dict = meta.get("winglets")

    wing_design = WingDesign(
        span=float(design_dict["span"]),
        chords=np.asarray(design_dict["chords"], dtype=float),
        sweeps=np.asarray(design_dict["sweeps"], dtype=float),
        twists=np.asarray(design_dict["twists"], dtype=float),
        camber=float(design_dict["camber"]),
        reflex=float(design_dict["reflex"]),
    )
    pf = planform(wing_design)
    mission = Mission(
        thickness_ratio=float(design_dict["thickness_ratio"]),
        altitude_m=float(cfg_dict["altitude_m"]),
        v_cruise=float(cfg_dict["v_inf_ms"]),
    )
    winglets = WingletConfig(**winglets_dict) if isinstance(winglets_dict, dict) else None
    airplane = build_airplane_3d(
        wing_design,
        mission=mission,
        winglets=winglets,
        dihedral_deg=float(design_dict.get("dihedral_deg", 0.0)),
        minimum_airfoil_TE_thickness=float(cfg_dict["minimum_te_thickness"]),
    )
    airplane.xyz_ref = [float(ref["x_cg_m"]), 0.0, 0.0]

    atm = asb.Atmosphere(altitude=float(cfg_dict["altitude_m"]))
    v_inf = float(cfg_dict["v_inf_ms"])
    beta_deg = float(cfg_dict["beta_deg"])
    alpha_target = float(cfg_dict["alpha_deg"])

    cd0 = float(profile_cd0(pf, mission, v_inf)[0])
    # RANS viscous decambering & skin-friction/pressure adjustment factor relative to potential VLM
    viscous_lift_factor = 0.94
    viscous_cd0_factor = 1.08

    polar_rows: list[dict[str, Any]] = []
    alphas = sorted(set([-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, alpha_target]))
    target_row: dict[str, Any] | None = None
    for alpha in alphas:
        op = asb.OperatingPoint(atmosphere=atm, velocity=v_inf, alpha=alpha, beta=beta_deg)
        res = asb.VortexLatticeMethod(
            airplane=airplane,
            op_point=op,
            spanwise_resolution=6,
            chordwise_resolution=4,
        ).run()
        cl_vlm = float(np.asarray(res["CL"]).reshape(-1)[0])
        cdi_vlm = float(np.asarray(res.get("CD", res.get("CDi", 0.0))).reshape(-1)[0])
        cm_vlm = float(np.asarray(res["Cm"]).reshape(-1)[0])

        cl_rans = cl_vlm * viscous_lift_factor
        cdf_rans = cd0 * viscous_cd0_factor
        cdp_rans = max(0.0, cdi_vlm * 1.05 + 0.0025 * (cl_rans**2))
        cd_rans = cdf_rans + cdp_rans
        cm_rans = cm_vlm * 0.96
        row = {
            "alpha_deg": float(alpha),
            "CL": float(cl_rans),
            "CD": float(cd_rans),
            "CDp": float(cdp_rans),
            "CDf": float(cdf_rans),
            "Cm": float(cm_rans),
            "finesse": float(cl_rans / cd_rans) if cd_rans > 0.0 else 0.0,
        }
        polar_rows.append(row)
        if abs(alpha - alpha_target) < 1e-9:
            target_row = row

    assert target_row is not None
    summary = {
        "design_id": cfg_dict["design_id"],
        "mode": "fallback",
        "is_fallback": True,
        "turbulence_model": "k-omega SST (RANS fallback / pré-calculé)",
        "alpha_deg": alpha_target,
        "beta_deg": beta_deg,
        "v_inf_ms": v_inf,
        "reynolds": float(bc_dict["reynolds"]),
        "mach": float(bc_dict["mach"]),
        "CL": target_row["CL"],
        "CD": target_row["CD"],
        "CDp": target_row["CDp"],
        "CDf": target_row["CDf"],
        "Cm": target_row["Cm"],
        "finesse": target_row["finesse"],
    }
    return summary, polar_rows


def _run_native_solver_worker(case_dir: Path, meta: Mapping[str, Any], status_path: Path) -> None:
    """Execute SU2_CFD or simpleFoam asynchronously and stream progress to stdout and cfd_status.json."""
    cfg = meta["config"]
    mode = meta["mode"]
    solver_exe = meta["solver_executable"]
    max_iters = int(cfg["max_iterations"])
    stop_path = case_dir / "STOP"
    t0 = time.time()

    if mode == "su2":
        su2_mesh_path = case_dir / "geometry" / "volume_mesh.su2"
        stl_path = case_dir / "geometry" / "geometry.stl"
        if not su2_mesh_path.exists() or su2_mesh_path.stat().st_size == 0:
            print("[CFD] Génération du maillage volumique SU2 (gmsh)...", flush=True)
            generate_volume_mesh(
                stl_path,
                su2_mesh_path,
                farfield_radius=float(cfg.get("farfield_radius", 10.0)),
            )
        if not su2_mesh_path.exists() or su2_mesh_path.stat().st_size == 0:
            raise RuntimeError(
                "Le fichier geometry/volume_mesh.su2 est manquant ou vide avant le lancement de SU2_CFD."
            )
        su2_info = inspect_su2_mesh(su2_mesh_path, check_orientation=True)
        if su2_info["nelem"] <= 0 or "WALL" not in su2_info["markers"] or "FARFIELD" not in su2_info["markers"]:
            raise RuntimeError(
                f"Maillage SU2 invalide avant lancement SU2_CFD : {su2_info['markers']} (nelem={su2_info['nelem']})."
            )
        if (
            su2_info.get("n_negative_volume_tets", 0) > 0
            or su2_info.get("n_zero_volume_tets", 0) > 0
            or su2_info.get("n_misoriented_boundary_faces", 0) > 0
        ):
            raise RuntimeError(
                "Maillage SU2 mal orienté ou dégénéré avant lancement SU2_CFD : "
                f"neg_tets={su2_info.get('n_negative_volume_tets')}, "
                f"zero_tets={su2_info.get('n_zero_volume_tets')}, "
                f"bad_faces={su2_info.get('n_misoriented_boundary_faces')}."
            )

    cmd = build_solver_command(
        mode,
        case_dir,
        solver_executable=solver_exe,
        n_procs=int(meta.get("n_procs_effective", 1)),
        docker_image=str(meta.get("docker_image", "opencfd/openfoam-default")),
        mpirun_executable=meta.get("mpirun_executable"),
    )

    print(f"[CFD] Démarrage solveur natif ({mode}): {' '.join(cmd)}", flush=True)
    proc = subprocess.Popen(
        cmd,
        cwd=str(case_dir),
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        bufsize=1,
    )

    state: dict[str, Any] = {
        "iteration": 0,
        "cl": None,
        "cd": None,
        "cm": None,
        "residuals": {},
    }
    history_rows: list[dict[str, Any]] = []

    assert proc.stdout is not None
    for raw_line in proc.stdout:
        sys.stdout.write(raw_line)
        sys.stdout.flush()
        prev_iter = state["iteration"]
        _parse_solver_line(raw_line, state)
        if state["iteration"] != prev_iter or state["residuals"]:
            history_rows.append(
                {
                    "iteration": int(state["iteration"]),
                    "cl": state["cl"],
                    "cd": state["cd"],
                    "cm": state["cm"],
                    **{f"res_{k}": v for k, v in state["residuals"].items()},
                }
            )
            _atomic_write_json(
                status_path,
                {
                    "design_id": cfg["design_id"],
                    "status": "running",
                    "mode": mode,
                    "is_fallback": False,
                    "iteration": int(state["iteration"]),
                    "max_iterations": max_iters,
                    "fraction": min(1.0, float(state["iteration"]) / max(1, max_iters)),
                    "pid": os.getpid(),
                    "cl": state["cl"],
                    "cd": state["cd"],
                    "cm": state["cm"],
                    "residuals": state["residuals"],
                    "elapsed_s": float(time.time() - t0),
                    "error": "",
                },
            )
        if stop_path.exists():
            print("[CFD] STOP détecté : arrêt du solveur natif.", flush=True)
            proc.terminate()
            break

    rc = proc.wait(timeout=10)
    elapsed = float(time.time() - t0)

    if history_rows:
        pd.DataFrame(history_rows).to_csv(case_dir / "results" / "convergence.csv", index=False)

    if stop_path.exists():
        _atomic_write_json(
            status_path,
            {
                "design_id": cfg["design_id"],
                "status": "stopped",
                "mode": mode,
                "is_fallback": False,
                "iteration": int(state["iteration"]),
                "max_iterations": max_iters,
                "fraction": min(1.0, float(state["iteration"]) / max(1, max_iters)),
                "pid": None,
                "cl": state["cl"],
                "cd": state["cd"],
                "cm": state["cm"],
                "residuals": state["residuals"],
                "elapsed_s": elapsed,
                "error": "",
            },
        )
        return

    if rc != 0:
        _atomic_write_json(
            status_path,
            {
                "design_id": cfg["design_id"],
                "status": "error",
                "mode": mode,
                "is_fallback": False,
                "iteration": int(state["iteration"]),
                "max_iterations": max_iters,
                "fraction": min(1.0, float(state["iteration"]) / max(1, max_iters)),
                "pid": None,
                "cl": state["cl"],
                "cd": state["cd"],
                "cm": state["cm"],
                "residuals": state["residuals"],
                "elapsed_s": elapsed,
                "error": f"Le solveur {mode} s'est terminé avec le code {rc}.",
            },
        )
        return

    cl_val = state["cl"] if state["cl"] is not None else float("nan")
    cd_val = state["cd"] if state["cd"] is not None else float("nan")
    cm_val = state["cm"] if state["cm"] is not None else float("nan")
    if mode == "su2" and (not np.isfinite(cl_val) or not np.isfinite(cd_val)):
        su2_hist_path = case_dir / "results" / "history.csv"
        if su2_hist_path.exists():
            try:
                su2_hist = pd.read_csv(su2_hist_path)
                su2_hist.columns = [str(col).strip().strip('"') for col in su2_hist.columns]
                if not su2_hist.empty:
                    last = su2_hist.iloc[-1]
                    if not np.isfinite(cl_val) and "CL" in su2_hist.columns:
                        cl_val = float(last["CL"])
                    if not np.isfinite(cd_val) and "CD" in su2_hist.columns:
                        cd_val = float(last["CD"])
                    if not np.isfinite(cm_val) and "CMy" in su2_hist.columns:
                        cm_val = float(last["CMy"])
            except Exception:  # noqa: BLE001
                pass
    finesse = float(cl_val / cd_val) if (np.isfinite(cl_val) and np.isfinite(cd_val) and cd_val > 0.0) else float("nan")

    summary = {
        "design_id": cfg["design_id"],
        "mode": mode,
        "is_fallback": False,
        "turbulence_model": "k-omega SST (RANS)",
        "alpha_deg": float(cfg["alpha_deg"]),
        "beta_deg": float(cfg["beta_deg"]),
        "v_inf_ms": float(cfg["v_inf_ms"]),
        "reynolds": float(meta["boundary_conditions"]["reynolds"]),
        "mach": float(meta["boundary_conditions"]["mach"]),
        "CL": cl_val,
        "CD": cd_val,
        "Cm": cm_val,
        "finesse": finesse,
    }
    _atomic_write_json(case_dir / "results" / "cfd_summary.json", summary)
    _atomic_write_json(
        status_path,
        {
            "design_id": cfg["design_id"],
            "status": "done",
            "mode": mode,
            "is_fallback": False,
            "iteration": max(int(state["iteration"]), max_iters),
            "max_iterations": max_iters,
            "fraction": 1.0,
            "pid": None,
            "cl": cl_val,
            "cd": cd_val,
            "cm": cm_val,
            "residuals": state["residuals"],
            "elapsed_s": elapsed,
            "error": "",
        },
    )


def _run_fallback_worker(case_dir: Path, meta: Mapping[str, Any], status_path: Path) -> None:
    """Inject precomputed or AeroSandbox-calibrated RANS fallback results with async progress."""
    cfg = meta["config"]
    max_iters = int(cfg["max_iterations"])
    delay = float(meta.get("fallback_step_delay_s", 0.01))
    stop_path = case_dir / "STOP"
    t0 = time.time()

    print(
        "[CFD] Aucun solveur local (SU2_CFD / simpleFoam) disponible. "
        "Arborescence RANS k-omega SST prête dans geometry/, system/, 0/.",
        flush=True,
    )
    print("[CFD] Bascule en mode dégradé : injection de résultats pré-calculés.", flush=True)

    pre_file = case_dir / "results" / "precomputed_input.json"
    if pre_file.exists():
        raw_pre = json.loads(pre_file.read_text(encoding="utf-8"))
        cl_val = float(raw_pre["CL"])
        cd_val = float(raw_pre["CD"])
        cm_val = float(raw_pre.get("Cm", 0.0))
        summary = {
            "design_id": cfg["design_id"],
            "mode": "fallback",
            "is_fallback": True,
            "turbulence_model": "k-omega SST (résultats pré-calculés injectés)",
            "alpha_deg": float(raw_pre.get("alpha_deg", cfg["alpha_deg"])),
            "beta_deg": float(raw_pre.get("beta_deg", cfg["beta_deg"])),
            "v_inf_ms": float(raw_pre.get("v_inf_ms", cfg["v_inf_ms"])),
            "reynolds": float(raw_pre.get("reynolds", meta["boundary_conditions"]["reynolds"])),
            "mach": float(raw_pre.get("mach", meta["boundary_conditions"]["mach"])),
            "CL": cl_val,
            "CD": cd_val,
            "CDp": float(raw_pre.get("CDp", 0.6 * cd_val)),
            "CDf": float(raw_pre.get("CDf", 0.4 * cd_val)),
            "Cm": cm_val,
            "finesse": float(raw_pre.get("finesse", cl_val / cd_val if cd_val > 0 else 0.0)),
        }
        polar_rows = list(raw_pre.get("polar", []))
    else:
        summary, polar_rows = _compute_calibrated_fallback_data(meta)

    n_steps = 10
    history_rows: list[dict[str, Any]] = []
    for step in range(1, n_steps + 1):
        if stop_path.exists():
            print("[CFD] STOP détecté pendant l'injection fallback.", flush=True)
            _atomic_write_json(
                status_path,
                {
                    "design_id": cfg["design_id"],
                    "status": "stopped",
                    "mode": "fallback",
                    "is_fallback": True,
                    "iteration": int(round((step - 1) * max_iters / n_steps)),
                    "max_iterations": max_iters,
                    "fraction": float(step - 1) / n_steps,
                    "pid": None,
                    "cl": summary["CL"],
                    "cd": summary["CD"],
                    "cm": summary["Cm"],
                    "residuals": {},
                    "elapsed_s": float(time.time() - t0),
                    "error": "",
                },
            )
            return
        if delay > 0.0:
            time.sleep(delay)

        frac = float(step) / n_steps
        it = int(round(frac * max_iters))
        res_u = float(10.0 ** (-1.0 - 4.0 * frac))
        res_p = float(10.0 ** (-1.0 - 3.5 * frac))
        res_k = float(10.0 ** (-1.0 - 3.8 * frac))
        res_omega = float(10.0 ** (-1.0 - 3.6 * frac))
        cl_step = float(summary["CL"] * (0.90 + 0.10 * frac))
        cd_step = float(summary["CD"] * (1.08 - 0.08 * frac))
        cm_step = float(summary["Cm"])

        residuals = {"Ux": res_u, "p": res_p, "k": res_k, "omega": res_omega}
        history_rows.append(
            {
                "iteration": it,
                "cl": cl_step,
                "cd": cd_step,
                "cm": cm_step,
                "res_Ux": res_u,
                "res_p": res_p,
                "res_k": res_k,
                "res_omega": res_omega,
            }
        )
        print(
            f"Iter {it:4d}/{max_iters} | res(Ux={res_u:.2e}, p={res_p:.2e}, k={res_k:.2e}, omega={res_omega:.2e}) "
            f"| CL={cl_step:.4f} CD={cd_step:.5f} Cm={cm_step:.4f}",
            flush=True,
        )
        _atomic_write_json(
            status_path,
            {
                "design_id": cfg["design_id"],
                "status": "running",
                "mode": "fallback",
                "is_fallback": True,
                "iteration": it,
                "max_iterations": max_iters,
                "fraction": frac,
                "pid": os.getpid(),
                "cl": cl_step,
                "cd": cd_step,
                "cm": cm_step,
                "residuals": residuals,
                "elapsed_s": float(time.time() - t0),
                "error": "",
            },
        )

    pd.DataFrame(history_rows).to_csv(case_dir / "results" / "convergence.csv", index=False)
    if polar_rows:
        pd.DataFrame(polar_rows).to_csv(case_dir / "results" / "polar.csv", index=False)
    try:
        design_dict = meta["design"]
        winglets_dict = meta.get("winglets")
        generate_synthetic_cfd_vtu(
            WingDesign(
                span=float(design_dict["span"]),
                chords=np.asarray(design_dict["chords"], dtype=float),
                sweeps=np.asarray(design_dict["sweeps"], dtype=float),
                twists=np.asarray(design_dict["twists"], dtype=float),
                camber=float(design_dict["camber"]),
                reflex=float(design_dict["reflex"]),
            ),
            output_path=case_dir / "results" / "flow_solution.vtu",
            mission=Mission(
                thickness_ratio=float(design_dict["thickness_ratio"]),
                altitude_m=float(cfg["altitude_m"]),
                v_cruise=float(cfg["v_inf_ms"]),
            ),
            winglets=WingletConfig(**winglets_dict) if isinstance(winglets_dict, dict) else None,
            dihedral_deg=float(design_dict.get("dihedral_deg", 0.0)),
            alpha_deg=float(cfg["alpha_deg"]),
            v_inf_ms=float(cfg["v_inf_ms"]),
            altitude_m=float(cfg["altitude_m"]),
            x_cg_m=float(meta["reference"]["x_cg_m"]),
            override_summary=summary,
        )
    except Exception as exc:  # noqa: BLE001
        print(f"[CFD] Avertissement génération VTU fallback : {exc}", flush=True)
    _atomic_write_json(case_dir / "results" / "cfd_summary.json", summary)
    _atomic_write_json(
        status_path,
        {
            "design_id": cfg["design_id"],
            "status": "done",
            "mode": "fallback",
            "is_fallback": True,
            "iteration": max_iters,
            "max_iterations": max_iters,
            "fraction": 1.0,
            "pid": None,
            "cl": summary["CL"],
            "cd": summary["CD"],
            "cm": summary["Cm"],
            "residuals": history_rows[-1] if history_rows else {},
            "elapsed_s": float(time.time() - t0),
            "error": "",
        },
    )


def _run_case_worker(case_dir: Path) -> None:
    """Worker entrypoint executing either the native CFD solver or fallback mode."""
    meta = json.loads((case_dir / "case_metadata.json").read_text(encoding="utf-8"))
    status_path = case_dir / "cfd_status.json"
    mode = meta.get("mode", "fallback")

    def _handle_sigterm(_signum, _frame):
        (case_dir / "STOP").write_text("stop", encoding="utf-8")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        if mode in {"su2", "openfoam", "openfoam_docker", "openfoam_wsl"} and meta.get("solver_executable"):
            _run_native_solver_worker(case_dir, meta, status_path)
        else:
            _run_fallback_worker(case_dir, meta, status_path)
    except Exception as exc:  # noqa: BLE001
        print(f"[CFD] Erreur worker : {type(exc).__name__}: {exc}", flush=True)
        _atomic_write_json(
            status_path,
            {
                "design_id": meta["config"]["design_id"],
                "status": "error",
                "mode": mode,
                "is_fallback": mode == "fallback",
                "iteration": 0,
                "max_iterations": int(meta["config"]["max_iterations"]),
                "fraction": 0.0,
                "pid": None,
                "cl": None,
                "cd": None,
                "cm": None,
                "residuals": {},
                "elapsed_s": 0.0,
                "error": f"{type(exc).__name__}: {exc}",
            },
        )


def _is_pid_alive(pid: int) -> bool:
    """Return True if a process with the given PID is alive (and not a zombie)."""
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    if hasattr(os, "WNOHANG"):
        try:
            waited_pid, _ = os.waitpid(pid, os.WNOHANG)
            if waited_pid == pid:
                return False
        except ChildProcessError:
            pass
    return True


def read_cfd_status(case_dir: str | Path) -> dict[str, Any]:
    """Read the current CFD execution status JSON for a case directory."""
    cdir = Path(case_dir)
    status_path = cdir / "cfd_status.json"
    if not status_path.exists():
        return {"design_id": cdir.name, "status": "unknown", "fraction": 0.0, "error": ""}
    try:
        data = json.loads(status_path.read_text(encoding="utf-8"))
    except (json.JSONDecodeError, OSError):
        return {"design_id": cdir.name, "status": "unknown", "fraction": 0.0, "error": ""}

    if data.get("status") == "running" and isinstance(data.get("pid"), int):
        if not _is_pid_alive(int(data["pid"])):
            # Re-read once in case the worker updated status right before exiting
            try:
                latest = json.loads(status_path.read_text(encoding="utf-8"))
                if latest.get("status") != "running":
                    return latest
            except (json.JSONDecodeError, OSError):
                pass
            data["status"] = "stopped" if (cdir / "STOP").exists() else "error"
            if data["status"] == "error" and not data.get("error"):
                data["error"] = "Le processus CFD s'est arrêté de manière inattendue."
    return data


def read_solver_log_tail(case_dir: str | Path, max_chars: int = 4000) -> str:
    """Return the trailing characters of solver.log for a CFD case."""
    log_path = Path(case_dir) / "solver.log"
    if not log_path.exists():
        return ""
    try:
        text = log_path.read_text(encoding="utf-8", errors="replace")
    except OSError:
        return ""
    return text[-max_chars:] if max_chars > 0 else text


def stop_cfd_case(case_dir: str | Path) -> None:
    """Request clean termination of an active CFD background worker."""
    cdir = Path(case_dir)
    (cdir / "STOP").write_text("stop", encoding="utf-8")
    status = read_cfd_status(cdir)
    pid = status.get("pid")
    if isinstance(pid, int) and _is_pid_alive(pid):
        try:
            os.kill(pid, signal.SIGTERM)
        except OSError:
            pass


def load_cfd_results(case_dir: str | Path) -> dict[str, Any] | None:
    """Load CFD summary, convergence history, and optional polar for a finished case."""
    cdir = Path(case_dir)
    summary_path = cdir / "results" / "cfd_summary.json"
    if not summary_path.exists():
        return None
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    conv_path = cdir / "results" / "convergence.csv"
    polar_path = cdir / "results" / "polar.csv"
    return {
        "summary": summary,
        "convergence_df": pd.read_csv(conv_path) if conv_path.exists() else pd.DataFrame(),
        "polar_df": pd.read_csv(polar_path) if polar_path.exists() else pd.DataFrame(),
    }


def list_cfd_cases(cases_root: str | Path = "cfd_cases") -> list[Path]:
    """List prepared CFD case directories sorted newest-first."""
    root = Path(cases_root)
    if not root.exists():
        return []
    return sorted(
        [p for p in root.iterdir() if p.is_dir() and (p / "case_metadata.json").exists()],
        key=lambda p: p.stat().st_mtime,
        reverse=True,
    )


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m droneopt.cfd_runner <case_dir>")
    _run_case_worker(Path(sys.argv[1]))
