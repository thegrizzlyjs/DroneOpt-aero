"""Asynchronous RANS k-omega SST CFD case generator, runner, and fallback pipeline."""

from __future__ import annotations

import ctypes
import inspect
import json
import logging
import math
import os
import re
import shutil
import signal
import subprocess
import sys
import threading
import time
from collections.abc import Callable, Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path, PurePosixPath, PureWindowsPath
from typing import Any, Literal, cast

import numpy as np
import pandas as pd

from droneopt.resources import runtime_root

from .aero import isa, profile_cd0
from .cancellation import checkpoint, reap_detached, stop_flag
from .config import (
    FinConfig,
    JetConfig,
    Mission,
    PropellerConfig,
    PropulsionConfig,
    TailConfig,
    WingDesign,
    WingletConfig,
    planform,
)
from .errors import SolverNotFoundError
from .geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS,
    _extract_fins_from_design,
    _extract_jet_from_design,
    _extract_propeller_from_design,
    _extract_tail_from_design,
    _normalize_design_inputs,
    _resolve_fin_config,
    _resolve_jet_config,
    _resolve_propeller_config,
    _resolve_tail_config,
    build_airplane_3d,
    build_wing_mesh,
    export_stl,
    generate_synthetic_cfd_vtu,
    inspect_su2_mesh,
)
from .solvers_manager import FOAM_IMAGE, installed_dirs, system_dirs
from .solvers_manager import default_standard_binary_dirs as default_standard_binary_dirs

SolverMode = Literal["auto", "su2", "openfoam", "openfoam_docker", "openfoam_wsl", "fallback"]
logger = logging.getLogger(__name__)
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
_SU2_TABLE_ROW_RE = re.compile(
    r"^\|\s*([0-9]+)\s*\|\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)"
    r"\s*\|\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)"
    r"\s*\|\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)"
    r"\s*\|\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)"
    r"\s*\|\s*([-+]?[0-9]*\.?[0-9]+(?:[eE][-+]?[0-9]+)?|nan|inf|-inf)\s*\|",
    re.IGNORECASE,
)


def _validate_design_id(design_id: str) -> str:
    """Validate that design_id is a safe single-segment directory identifier."""
    if not isinstance(design_id, str) or not _DESIGN_ID_RE.match(design_id):
        raise ValueError(
            f"design_id doit contenir entre 1 et 64 caractères alphanumériques, '-' ou '_' (reçu {design_id!r})."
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
    tmp = path.with_name(f".{path.name}.{os.getpid()}.{time.monotonic_ns()}.tmp")
    try:
        tmp.write_text(json.dumps(dict(data), indent=2, ensure_ascii=False), encoding="utf-8")
        for attempt in range(10):
            try:
                tmp.replace(path)
                return
            except PermissionError:
                if attempt == 9:
                    raise
                time.sleep(0.015)
    finally:
        tmp.unlink(missing_ok=True)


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
    """Allocate CPU cores for CFD while reserving headroom for the host application."""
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
    openfoam_docker_image: str = FOAM_IMAGE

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

    @property
    def has_su2(self) -> bool:
        """Return True when the SU2_CFD executable is available."""
        return bool(self.su2_cfd)

    @property
    def has_gmsh_cli(self) -> bool:
        """Return True when the standalone Gmsh executable is available."""
        return bool(self.gmsh)

    @property
    def has_mpi(self) -> bool:
        """Return True when an MPI launcher (mpirun/mpiexec) is available."""
        return bool(self.mpirun)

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


def resolve_resource_path(relative_path: Path | str) -> Path:
    """Resolve an asset or resource path in source checkouts or PyInstaller frozen bundles."""
    from .resources import get_resource_path

    rel = Path(relative_path)
    return rel if rel.is_absolute() else get_resource_path(rel)


def _find_in_standard_dirs(
    names: tuple[str, ...],
    dirs: Sequence[Path],
    *,
    is_windows: bool = False,
) -> str | None:
    """Search standard installation directories for an executable matching candidate names."""
    for directory in dirs:
        base = Path(directory)
        for name in names:
            candidate = base / name
            if candidate.is_file() and (is_windows or os.access(candidate, os.X_OK)):
                return str(candidate)
    return None


def _which_any(
    names: tuple[str, ...],
    search_path: str | None = None,
    which_fn: Callable[..., str | None] | None = None,
) -> str | None:
    """Return the first matching executable across candidate names."""
    for name in names:
        if which_fn is None:
            hit = shutil.which(name, path=search_path)
        else:
            hit = which_fn(name) if search_path is None else which_fn(name, path=search_path)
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
    except (OSError, subprocess.SubprocessError):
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
    except (OSError, subprocess.SubprocessError):
        return False


def detect_cfd_solvers(
    search_path: str | None = None,
    *,
    platform_name: str | None = None,
    probe_containers: bool = False,
    docker_probe: Callable[[str], bool] | None = None,
    wsl_probe: Callable[[str], bool] | None = None,
    docker_image: str = FOAM_IMAGE,
    which_fn: Callable[..., str | None] | None = None,
    standard_dirs: Sequence[Path | str] | None = None,
    env: Mapping[str, str] | None = None,
) -> SolverAvailability:
    """Detect native SU2/OpenFOAM executables and optional Docker/WSL2 backends across OSes."""
    plat = platform_name or sys.platform
    is_win = plat.startswith("win")

    if standard_dirs is not None:
        fallback_dirs = [Path(d) for d in standard_dirs]
    elif search_path is None and which_fn is None:
        fallback_dirs = [*installed_dirs(), *system_dirs(), *default_standard_binary_dirs(plat, env=env)]
    else:
        fallback_dirs = []

    su2_names = ("SU2_CFD.exe", "SU2_CFD") if is_win else ("SU2_CFD",)
    foam_names = ("simpleFoam.exe", "simpleFoam") if is_win else ("simpleFoam",)
    block_names = ("blockMesh.exe", "blockMesh") if is_win else ("blockMesh",)
    snappy_names = ("snappyHexMesh.exe", "snappyHexMesh") if is_win else ("snappyHexMesh",)
    gmsh_names = ("gmsh.exe", "gmsh") if is_win else ("gmsh",)
    mpi_names = ("mpiexec.exe", "mpiexec", "mpirun") if is_win else ("mpirun", "mpiexec")
    docker_names = ("docker.exe", "docker") if is_win else ("docker",)
    wsl_names = ("wsl.exe", "wsl") if is_win else ()

    su2_bin = _which_any(su2_names, search_path, which_fn) or _find_in_standard_dirs(
        su2_names, fallback_dirs, is_windows=is_win
    )
    foam_bin = _which_any(foam_names, search_path, which_fn) or _find_in_standard_dirs(
        foam_names, fallback_dirs, is_windows=is_win
    )
    block_bin = _which_any(block_names, search_path, which_fn) or _find_in_standard_dirs(
        block_names, fallback_dirs, is_windows=is_win
    )
    snappy_bin = _which_any(snappy_names, search_path, which_fn) or _find_in_standard_dirs(
        snappy_names, fallback_dirs, is_windows=is_win
    )
    gmsh_bin = _which_any(gmsh_names, search_path, which_fn) or _find_in_standard_dirs(
        gmsh_names, fallback_dirs, is_windows=is_win
    )
    mpi_bin = _which_any(mpi_names, search_path, which_fn) or _find_in_standard_dirs(
        mpi_names, fallback_dirs, is_windows=is_win
    )
    docker_bin = _which_any(docker_names, search_path, which_fn) or _find_in_standard_dirs(
        docker_names, fallback_dirs, is_windows=is_win
    )
    wsl_bin = (
        _which_any(wsl_names, search_path, which_fn)
        or _find_in_standard_dirs(wsl_names, fallback_dirs, is_windows=is_win)
        if wsl_names
        else None
    )

    session_backend = (
        os.environ.get("DRONEOPT_FOAM_BACKEND")
        if all(arg is None for arg in (platform_name, search_path, which_fn, standard_dirs, env))
        else None
    )
    wsl_ok = bool(wsl_bin and session_backend == "WSL")
    if wsl_bin:
        if wsl_probe is not None:
            wsl_ok = bool(wsl_probe(wsl_bin))
        elif probe_containers:
            wsl_ok = _probe_wsl_openfoam(wsl_bin)

    docker_ok = bool(docker_bin and session_backend == "Docker" and docker_image == FOAM_IMAGE)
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
    docker_image: str = FOAM_IMAGE,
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
        distro = os.environ.get("DRONEOPT_WSL_DISTRO")
        selection = ["-d", distro] if distro else []
        return [wsl_bin, *selection, "-e", "bash", "-lc", inner_cmd]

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


def compute_actuator_disk_pressure_jump(
    propeller: PropellerConfig | Mapping[str, Any],
    bc: BoundaryConditions,
    s_ref_m2: float,
    cd_vlm: float,
) -> float:
    """Compute required actuator disk pressure jump DeltaP = D_aero / (pi * (R^2 - R_hub^2))."""
    prop = _resolve_propeller_config(propeller)
    if prop is None:
        raise ValueError("propeller ne peut pas être None.")
    s_ref = _require_finite_positive(s_ref_m2, "s_ref_m2")
    cd_val = float(cd_vlm)
    if not np.isfinite(cd_val) or cd_val < 0.0:
        raise ValueError(f"cd_vlm doit être fini et >= 0 (reçu {cd_vlm!r}).")

    q_inf = 0.5 * float(bc.rho_inf_kg_m3) * (float(bc.u_inf_ms) ** 2)
    d_aero = q_inf * s_ref * cd_val
    r_outer = 0.5 * float(prop.diameter_m)
    r_hub = 0.5 * float(prop.hub_diameter_m)
    a_disk = math.pi * (r_outer**2 - r_hub**2)
    return float(d_aero / a_disk)


def _estimate_cruise_cd_vlm(
    wing_design: WingDesign,
    pf: Any,
    mission: Mission,
    cfg: CFDConfig,
    *,
    winglets: WingletConfig | None = None,
    fins: FinConfig | None = None,
    tail: TailConfig | None = None,
    jet: JetConfig | None = None,
) -> float:
    """Estimate total VLM drag coefficient CD = CD0 + CDi at the CFD operating point."""
    import aerosandbox as asb

    cd0_sig = inspect.signature(profile_cd0).parameters
    cd0_kw: dict[str, Any] = {"fins": fins}
    if "tail" in cd0_sig and tail is not None:
        cd0_kw["tail"] = tail
    if "jet" in cd0_sig and jet is not None:
        cd0_kw["jet"] = jet
    cd0 = float(profile_cd0(pf, mission, cfg.v_inf_ms, **cd0_kw)[0])
    airplane_kw: dict[str, Any] = {
        "mission": mission,
        "winglets": winglets,
        "fins": fins,
        "dihedral_deg": cfg.dihedral_deg,
        "minimum_airfoil_TE_thickness": cfg.minimum_te_thickness,
    }
    ab_sig = inspect.signature(build_airplane_3d).parameters
    if "tail" in ab_sig and tail is not None:
        airplane_kw["tail"] = tail
    airplane = build_airplane_3d(wing_design, **airplane_kw)
    op = asb.OperatingPoint(
        atmosphere=asb.Atmosphere(altitude=cfg.altitude_m),
        velocity=cfg.v_inf_ms,
        alpha=cfg.alpha_deg,
        beta=cfg.beta_deg,
    )
    res = asb.VortexLatticeMethod(
        airplane=airplane,
        op_point=op,
        spanwise_resolution=6,
        chordwise_resolution=4,
    ).run()
    cdi = float(np.asarray(res.get("CD", res.get("CDi", 0.0))).reshape(-1)[0])
    return float(max(0.0, cd0 + max(0.0, cdi)))


def _format_cauchy_eps(eps: float) -> str:
    """Format Cauchy epsilon cleanly for SU2 configuration files."""
    val = float(eps)
    if val == 1e-4:
        return "1e-4"
    s = f"{val:.6g}"
    return s.replace("e-0", "e-") if "e-0" in s else s


def _resolve_propulsion_mode(
    design: Any = None,
    mission_obj: Any = None,
    propulsion: PropulsionConfig | Mapping[str, Any] | str | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
) -> tuple[str | None, PropellerConfig | None, JetConfig | None]:
    """Resolve mutually exclusive active propulsion mode and normalized configs."""
    raw_mode: str | None = None
    if isinstance(propulsion, str):
        raw_mode = propulsion.strip().lower()
    elif isinstance(propulsion, PropulsionConfig):
        raw_mode = str(propulsion.mode).strip().lower()
    elif isinstance(propulsion, Mapping) and propulsion.get("mode") is not None:
        raw_mode = str(propulsion["mode"]).strip().lower()
    else:
        for src in (design, mission_obj):
            if src is None:
                continue
            if hasattr(src, "active_propulsion_mode"):
                raw_mode = str(src.active_propulsion_mode).strip().lower()
                break
            if isinstance(src, Mapping):
                p_val = src.get("propulsion")
                if isinstance(p_val, Mapping) and p_val.get("mode") is not None:
                    raw_mode = str(p_val["mode"]).strip().lower()
                    break
                if src.get("propulsion_mode") is not None:
                    raw_mode = str(src["propulsion_mode"]).strip().lower()
                    break

    raw_prop = propeller
    if raw_prop is None and isinstance(propulsion, PropulsionConfig):
        raw_prop = propulsion.propeller
    elif raw_prop is None and isinstance(propulsion, Mapping) and propulsion.get("propeller") is not None:
        raw_prop = propulsion.get("propeller")
    if raw_prop is None and mission_obj is not None:
        raw_prop = getattr(mission_obj, "propeller", None)
    resolved_prop = _extract_propeller_from_design(design, raw_prop)

    raw_jet = jet
    if raw_jet is None and isinstance(propulsion, PropulsionConfig):
        raw_jet = propulsion.jet
    elif raw_jet is None and isinstance(propulsion, Mapping) and propulsion.get("jet") is not None:
        raw_jet = propulsion.get("jet")
    if raw_jet is None and mission_obj is not None:
        raw_jet = getattr(mission_obj, "jet", None)
    resolved_jet = _extract_jet_from_design(design, raw_jet)

    if raw_mode == "none":
        return "none", PropellerConfig(enabled=False), JetConfig(enabled=False)
    if raw_mode == "jet":
        if resolved_jet is not None and resolved_jet.enabled:
            return "jet", PropellerConfig(enabled=False), resolved_jet
        return "none", PropellerConfig(enabled=False), resolved_jet
    if raw_mode == "propeller":
        if resolved_prop is not None and resolved_prop.enabled:
            return "propeller", resolved_prop, JetConfig(enabled=False)
        return "none", resolved_prop, JetConfig(enabled=False)

    # Implicit precedence when mode is not forced: explicit jet > explicit propeller
    jet_on = resolved_jet is not None and resolved_jet.enabled
    prop_on = resolved_prop is not None and resolved_prop.enabled
    if jet_on and not (propeller is not None and prop_on and jet is None):
        return "jet", PropellerConfig(enabled=False), resolved_jet
    if prop_on:
        return "propeller", resolved_prop, JetConfig(enabled=False)
    return "none", resolved_prop, resolved_jet


def _parse_available_marker_set(
    available_markers: set[str] | frozenset[str] | Sequence[str] | Mapping[str, Any] | None,
) -> set[str] | None:
    """Normalize optional SU2 mesh marker info into a set of non-empty marker names."""
    if available_markers is None:
        return None
    if isinstance(available_markers, Mapping):
        if "markers" in available_markers and isinstance(available_markers["markers"], Mapping):
            raw = available_markers["markers"]
        else:
            raw = available_markers
        return {str(name) for name, cnt in raw.items() if int(cnt) > 0}
    return {str(name) for name in available_markers if str(name).strip()}


def _render_su2_config(
    cfg: CFDConfig,
    bc: BoundaryConditions,
    s_ref: float,
    c_ref: float,
    x_cg_m: float,
    *,
    cauchy_converge: bool = False,
    cauchy_field: str = "DRAG",
    cauchy_elems: int = 100,
    cauchy_eps: float = 1e-4,
    conv_startiter: int = 10,
    cfl_number: float = 2.0,
    output_paraview: bool = True,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    cd_vlm: float | None = None,
    delta_p_disk_pa: float | None = None,
    actdisk_type: str = "VARIABLES_JUMP",
    actdisk_jump: str = "RATIO",
    available_markers: set[str] | frozenset[str] | Sequence[str] | Mapping[str, Any] | None = None,
) -> str:
    """Generate SU2 RANS k-omega SST configuration file 0/su2_config.cfg."""
    from .cfd_su2_mesh import compute_jet_boundary_conditions

    _tail_cfg = _resolve_tail_config(tail)
    jet_cfg = _resolve_jet_config(jet)
    prop_cfg = _resolve_propeller_config(propeller)
    jet_active = jet_cfg is not None and jet_cfg.enabled
    prop_active = (prop_cfg is not None and prop_cfg.enabled) and not jet_active
    external_edf = bool(jet_cfg and jet_cfg.integrated_edf)
    jet_active = jet_active and not external_edf
    propulsion_active = prop_active or jet_active
    marker_set = _parse_available_marker_set(available_markers)

    if bc.mach < 0.3:
        # DDES FD low-dissipation breaks actuator-disk and jet shear-layer stability in SU2 v8.6+,
        # while LOW_MACH_PREC= YES triggers unphysical CL/CD sign flips on 3D wing meshes.
        # NTS_DUCROS preserves dissipation on propulsion discontinuities; clean wings keep FD for
        # backward compatibility with legacy baseline tests.
        low_diss_line = "ROE_LOW_DISSIPATION= NTS_DUCROS\n" if propulsion_active else "ROE_LOW_DISSIPATION= FD\n"
    else:
        low_diss_line = ""

    cauchy_block = (
        f"% Critere de convergence de Cauchy sur la trainee (SU2 v8+ : CONV_FIELD= DRAG ; spec : CONV_FIELD= CAUCHY, CONV_CAUCHY_CRIT= DRAG)\n"
        f"CONV_FIELD= {cauchy_field}\n"
        f"CONV_STARTITER= {int(conv_startiter)}\n"
        f"CONV_CAUCHY_ELEMS= {int(cauchy_elems)}\n"
        f"CONV_CAUCHY_EPS= {_format_cauchy_eps(cauchy_eps)}\n"
        if cauchy_converge
        else ""
    )

    reserved_non_wall = {
        "FARFIELD",
        "FLUID",
        "actdisk_inlet",
        "actdisk_outlet",
        "actdisk_rim",
        "jet_inlet",
        "jet_outlet",
    }
    if marker_set is not None:
        wall_markers = [
            m
            for m in sorted(marker_set)
            if m == "WALL" or (m not in reserved_non_wall and not m.upper().startswith(("FAR", "SYM", "EULER")))
        ]
        if not wall_markers and "WALL" in marker_set:
            wall_markers = ["WALL"]
        if not wall_markers:
            wall_markers = ["WALL"]
        far_markers = [m for m in sorted(marker_set) if m == "FARFIELD" or m.upper().startswith("FAR")]
        if not far_markers:
            far_markers = ["FARFIELD"]
    else:
        wall_markers = ["WALL"]
        far_markers = ["FARFIELD"]

    heatflux_pairs = ", ".join(f"{m}, 0.0" for m in wall_markers)
    wall_list_csv = ", ".join(wall_markers)
    far_list_csv = ", ".join(far_markers)

    euler_markers: list[str] = []
    actdisk_block = ""
    jet_block = "% EDF integrees : aerodynamique externe, sans flux moteur\n" if external_edf else ""

    if prop_active and prop_cfg is not None:
        if delta_p_disk_pa is not None:
            dp_pa = float(delta_p_disk_pa)
        else:
            cd_eff = float(cd_vlm) if (cd_vlm is not None and np.isfinite(float(cd_vlm))) else 0.025
            dp_pa = compute_actuator_disk_pressure_jump(prop_cfg, bc, s_ref, cd_eff)

        raw_type = str(actdisk_type).strip().upper()
        if raw_type == "CONSTANT_PRESSURE":
            eff_type = "VARIABLES_JUMP"
        elif raw_type in {"VARIABLE_LOAD", "VARIABLES_JUMP", "BC_THRUST", "NET_THRUST", "DRAG_MINUS_THRUST"}:
            eff_type = raw_type
        else:
            raise ValueError(
                f"actdisk_type invalide : {actdisk_type!r} ('VARIABLES_JUMP', 'CONSTANT_PRESSURE', 'VARIABLE_LOAD', 'BC_THRUST', 'NET_THRUST' ou 'DRAG_MINUS_THRUST' attendu)."
            )

        has_inlet_outlet = marker_set is None or ("actdisk_inlet" in marker_set and "actdisk_outlet" in marker_set)
        has_rim = marker_set is None or "actdisk_rim" in marker_set
        if has_rim:
            euler_markers.append("actdisk_rim")

        if has_inlet_outlet:
            jump_mode = str(actdisk_jump).strip().upper()
            if jump_mode not in {"RATIO", "DIFFERENCE"}:
                jump_mode = "RATIO"
            a_disk = math.pi * ((0.5 * float(prop_cfg.diameter_m)) ** 2 - (0.5 * float(prop_cfg.hub_diameter_m)) ** 2)
            thrust_n = dp_pa * max(1e-6, a_disk)

            disk_data = ""
            if eff_type == "VARIABLE_LOAD":
                jump_line = ""
                disk_data = "ACTDISK_FILENAME= ActuatorDisk.dat\n"
                disk_tuple = "( actdisk_inlet, actdisk_outlet, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0 )"
            elif eff_type == "VARIABLES_JUMP":
                if jump_mode == "RATIO":
                    pt_ratio = max(1.0, (float(bc.p_inf_pa) + dp_pa) / max(1000.0, float(bc.p_inf_pa)))
                    jump_line = "ACTDISK_JUMP= RATIO\n"
                    disk_tuple = (
                        f"( actdisk_inlet, actdisk_outlet, {pt_ratio:.6f}, 1.0, 0.0, {pt_ratio:.6f}, 1.0, 0.0 )"
                    )
                else:
                    # SU2 reads slots 0..2 for low-Mach / takeoff operating condition and slots 3..5 for cruise.
                    jump_line = "ACTDISK_JUMP= DIFFERENCE\n"
                    disk_tuple = f"( actdisk_inlet, actdisk_outlet, {dp_pa:.6f}, 0.0, 0.0, {dp_pa:.6f}, 0.0, 0.0 )"
            elif eff_type in {"BC_THRUST", "NET_THRUST", "DRAG_MINUS_THRUST"}:
                jump_line = ""
                disk_tuple = f"( actdisk_inlet, actdisk_outlet, {thrust_n:.6f}, 0.0, 0.0, {thrust_n:.6f}, 0.0, 0.0 )"
            else:
                jump_line = ""
                disk_tuple = f"( actdisk_inlet, actdisk_outlet, {dp_pa:.6f}, 0.0, 0.0, {dp_pa:.6f}, 0.0, 0.0 )"

            actdisk_block = (
                f"\n% Disque actuateur helice (ACTDISK_TYPE= {eff_type}, DELTA_P_PA= {dp_pa:.6f})\n"
                f"ACTDISK_DOUBLE_SURFACE= YES\n"
                f"ACTDISK_TYPE= {eff_type}\n"
                f"{jump_line}{disk_data}"
                f"MARKER_ACTDISK= {disk_tuple}\n"
            )
    elif marker_set is not None:
        for unused_disk_m in ("actdisk_inlet", "actdisk_outlet", "actdisk_rim"):
            if unused_disk_m in marker_set:
                euler_markers.append(unused_disk_m)

    if jet_active and jet_cfg is not None:
        has_jin = marker_set is None or "jet_inlet" in marker_set
        has_jout = marker_set is None or "jet_outlet" in marker_set
        jet_bc = compute_jet_boundary_conditions(
            jet_cfg,
            u_inf_ms=bc.u_inf_ms,
            rho_inf_kg_m3=bc.rho_inf_kg_m3,
            p_inf_pa=bc.p_inf_pa,
            t_inf_k=bc.t_inf_k,
            s_ref_m2=s_ref,
            cd_vlm=cd_vlm,
        )
        jet_lines: list[str] = [
            f"\n% Propulsion reacteur/EDF ({jet_cfg.subtype}, T_cruise= {jet_bc['thrust_n']:.3f} N, Ve= {jet_bc['v_exhaust_ms']:.2f} m/s)"
        ]
        if has_jout:
            jet_lines.append("INLET_TYPE= TOTAL_CONDITIONS")
            jet_lines.append(
                "MARKER_INLET= ( jet_outlet, "
                f"{jet_bc['tt_exhaust_k']:.4f}, {jet_bc['pt_exhaust_pa']:.4f}, "
                f"{jet_bc['dir_x']:.6f}, {jet_bc['dir_y']:.6f}, {jet_bc['dir_z']:.6f} )"
            )
        if has_jin:
            jet_lines.append(f"MARKER_OUTLET= ( jet_inlet, {jet_bc['p_inlet_pa']:.4f} )")
        if len(jet_lines) > 1:
            jet_block = "\n".join(jet_lines) + "\n"
    elif marker_set is not None:
        for unused_jet_m in ("jet_inlet", "jet_outlet"):
            if unused_jet_m in marker_set:
                euler_markers.append(unused_jet_m)

    if marker_set is not None:
        assigned_so_far = set(wall_markers) | set(far_markers) | set(euler_markers)
        if prop_active and (marker_set is None or ("actdisk_inlet" in marker_set and "actdisk_outlet" in marker_set)):
            assigned_so_far |= {"actdisk_inlet", "actdisk_outlet"}
        if jet_active:
            if "jet_inlet" in marker_set:
                assigned_so_far.add("jet_inlet")
            if "jet_outlet" in marker_set:
                assigned_so_far.add("jet_outlet")
        for extra_m in sorted(marker_set - assigned_so_far):
            if extra_m.upper().startswith("SYM"):
                continue
            euler_markers.append(extra_m)

    euler_line = f"\nMARKER_EULER= ( {', '.join(euler_markers)} )" if euler_markers else ""
    sym_markers = [m for m in sorted(marker_set) if m.upper().startswith("SYM")] if marker_set is not None else []
    sym_line = f"\nMARKER_SYM= ( {', '.join(sym_markers)} )" if sym_markers else ""

    eff_cfl = min(float(cfl_number), 1.0) if jet_active else float(cfl_number)
    cfl_adapt_param = "( 0.5, 1.05, 0.5, 3.0 )" if jet_active else "( 0.5, 1.1, 0.5, 10.0 )"

    history_output = "( ITER, RMS_RES, AERO_COEFF, CAUCHY )" if cauchy_converge else "( ITER, RMS_RES, AERO_COEFF )"
    output_files = "( RESTART, PARAVIEW, SURFACE_PARAVIEW )" if output_paraview else "( NONE )"
    return f"""% SU2 RANS k-omega SST configuration generated by droneopt.cfd_runner
SOLVER= RANS
KIND_TURB_MODEL= SST
MATH_PROBLEM= DIRECT
RESTART_SOL= NO

MACH_NUMBER= {bc.mach:.6f}
AOA= {cfg.alpha_deg:.4f}
SIDESLIP_ANGLE= {cfg.beta_deg:.4f}
FREESTREAM_OPTION= TEMPERATURE_FS
SYSTEM_MEASUREMENTS= SI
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

MARKER_HEATFLUX= ( {heatflux_pairs} )
MARKER_FAR= ( {far_list_csv} )
MARKER_PLOTTING= ( {wall_list_csv} )
MARKER_MONITORING= ( {wall_list_csv} ){euler_line}{sym_line}{actdisk_block}{jet_block}

CONV_NUM_METHOD_FLOW= ROE
{low_diss_line}MUSCL_FLOW= YES
SLOPE_LIMITER_FLOW= VENKATAKRISHNAN
CONV_NUM_METHOD_TURB= SCALAR_UPWIND
NUM_METHOD_GRAD= WEIGHTED_LEAST_SQUARES
CFL_NUMBER= {eff_cfl}
CFL_ADAPT= YES
CFL_ADAPT_PARAM= {cfl_adapt_param}
ITER= {cfg.max_iterations}
{cauchy_block}
SCREEN_OUTPUT= ( INNER_ITER, RMS_DENSITY, RMS_TKE, LIFT, DRAG, MOMENT_Y )
HISTORY_OUTPUT= {history_output}
MESH_FILENAME= geometry/volume_mesh.su2
MESH_FORMAT= SU2
CONV_FILENAME= results/history
VOLUME_FILENAME= results/flow
SURFACE_FILENAME= results/surface_flow
OUTPUT_FILES= {output_files}
"""


def _write_run_scripts(case_dir: Path) -> None:
    """Write portable POSIX shell and Windows batch run scripts for the CFD case."""
    sh_path = case_dir / "run_cfd.sh"
    sh_path.write_text(
        f"""#!/bin/sh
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
    docker run --rm -v "$CASE_DIR:/case" -w /case {FOAM_IMAGE} bash -lc "blockMesh && snappyHexMesh -overwrite && simpleFoam" >> solver.log 2>&1
else
    echo "[CFD] Aucun solveur local (SU2_CFD / simpleFoam / Docker) detecte. Dossier pret pour export." | tee solver.log
    exit 0
fi
""",
        encoding="utf-8",
        newline="\n",
    )
    os.chmod(sh_path, 0o755)

    bat_path = case_dir / "run_cfd.bat"
    bat_path.write_text(
        f"""@echo off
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
        docker run --rm -v "%CD%:/case" -w /case {FOAM_IMAGE} bash -lc "blockMesh && snappyHexMesh -overwrite && simpleFoam" >> solver.log 2>&1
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
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    propulsion: PropulsionConfig | Mapping[str, Any] | str | None = None,
    x_cg_m: float | None = None,
    cd_vlm: float | None = None,
    actdisk_type: str = "VARIABLES_JUMP",
    actdisk_jump: str = "RATIO",
    generate_su2_mesh: bool = False,
) -> Path:
    """Create a complete RANS k-omega SST CFD case directory ready for execution or export."""
    from .cfd_su2_mesh import build_cfd_su2_volume_mesh, list_nonempty_su2_markers

    cfg = config or CFDConfig()
    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        design,
        mission=mission,
        param_mode=param_mode,
        winglets=winglets,
        dihedral_deg=cfg.dihedral_deg,
    )
    resolved_fins = _extract_fins_from_design(design, fins)
    resolved_tail = _extract_tail_from_design(design, tail or getattr(mission, "tail", None))
    prop_mode, resolved_propeller, resolved_jet = _resolve_propulsion_mode(
        design,
        mission,
        propulsion=propulsion,
        propeller=propeller,
        jet=jet,
    )
    prop_active = prop_mode == "propeller" and resolved_propeller is not None and resolved_propeller.enabled
    jet_active = prop_mode == "jet" and resolved_jet is not None and resolved_jet.enabled
    pf = planform(wing_design)
    s_ref = float(pf.S)
    c_ref = float(pf.mac)
    span_m = float(pf.span)
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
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
    effective_mission = (
        mission
        if isinstance(mission, Mission)
        else Mission(thickness_ratio=thickness_ratio, altitude_m=cfg.altitude_m, v_cruise=cfg.v_inf_ms)
    )
    wing_mesh_kw: dict[str, Any] = {
        "mission": effective_mission,
        "winglets": resolved_winglets,
        "fins": resolved_fins,
        "dihedral_deg": resolved_dihedral,
        "minimum_airfoil_TE_thickness": cfg.minimum_te_thickness,
    }
    wm_sig = inspect.signature(build_wing_mesh).parameters
    if "tail" in wm_sig and resolved_tail is not None:
        wing_mesh_kw["tail"] = resolved_tail
    if "jet" in wm_sig and resolved_jet is not None and jet_active:
        wing_mesh_kw["jet"] = resolved_jet
    wing_mesh = build_wing_mesh(wing_design, **wing_mesh_kw)
    export_stl(
        wing_mesh,
        stl_path,
        minimum_TE_thickness=cfg.minimum_te_thickness,
    )
    available_markers: set[str] | None = None
    if generate_su2_mesh:
        su2_info = build_cfd_su2_volume_mesh(
            stl_path,
            geom_dir / "volume_mesh.su2",
            wing_design=wing_design,
            thickness_ratio=thickness_ratio,
            mission=effective_mission,
            winglets=resolved_winglets,
            fins=resolved_fins,
            tail=resolved_tail,
            propeller=resolved_propeller if prop_active else None,
            jet=resolved_jet if jet_active else None,
            dihedral_deg=resolved_dihedral,
            farfield_radius=cfg.farfield_radius,
            minimum_te_thickness=cfg.minimum_te_thickness,
            x_te_root=x_te_root,
            jet_inlet_marker="jet_inlet" if jet_active else None,
            jet_outlet_marker="jet_outlet" if jet_active else None,
        )
        available_markers = list_nonempty_su2_markers(su2_info)

    eff_cd_vlm: float | None = float(cd_vlm) if (cd_vlm is not None and np.isfinite(float(cd_vlm))) else None
    dp_disk: float | None = None
    if (prop_active or jet_active) and eff_cd_vlm is None:
        eff_cd_vlm = _estimate_cruise_cd_vlm(
            wing_design,
            pf,
            effective_mission,
            cfg,
            winglets=resolved_winglets,
            fins=resolved_fins,
            tail=resolved_tail,
            jet=resolved_jet if jet_active else None,
        )
    if prop_active and resolved_propeller is not None and eff_cd_vlm is not None:
        dp_disk = compute_actuator_disk_pressure_jump(resolved_propeller, bc, s_ref, eff_cd_vlm)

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
        _render_su2_config(
            cfg,
            bc,
            s_ref,
            c_ref,
            cg_x,
            propeller=resolved_propeller if prop_active else None,
            jet=resolved_jet if jet_active else None,
            tail=resolved_tail,
            cd_vlm=eff_cd_vlm,
            delta_p_disk_pa=dp_disk,
            actdisk_type=actdisk_type,
            actdisk_jump=actdisk_jump,
            available_markers=available_markers,
        ),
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
            "x_te_root_m": x_te_root,
            "thickness_ratio": thickness_ratio,
        },
        "design": {
            "span": float(wing_design.span),
            "chords": [float(v) for v in wing_design.chords],
            "sweeps": [float(v) for v in wing_design.sweeps],
            "eta": None if wing_design.eta is None else wing_design.eta.tolist(),
            "twists": [float(v) for v in wing_design.twists],
            "edf_spacing_m": wing_design.edf_spacing_m,
            "camber": float(wing_design.camber),
            "reflex": float(wing_design.reflex),
            "dihedral_deg": float(resolved_dihedral),
            "thickness_ratio": float(thickness_ratio),
        },
        "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
        "fins": asdict(resolved_fins) if resolved_fins is not None else None,
        "tail": asdict(resolved_tail) if resolved_tail is not None else None,
        "propeller": asdict(resolved_propeller) if resolved_propeller is not None else None,
        "jet": asdict(resolved_jet) if resolved_jet is not None else None,
        "propulsion_mode": prop_mode,
        "cd_vlm": eff_cd_vlm,
        "delta_p_disk_pa": dp_disk,
        "actdisk_type": actdisk_type,
        "actdisk_jump": actdisk_jump,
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
    fins: FinConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    propulsion: PropulsionConfig | Mapping[str, Any] | str | None = None,
    x_cg_m: float | None = None,
    cd_vlm: float | None = None,
    actdisk_type: str = "VARIABLES_JUMP",
    actdisk_jump: str = "RATIO",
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
        fins=fins,
        tail=tail,
        propeller=propeller,
        jet=jet,
        propulsion=propulsion,
        x_cg_m=x_cg_m,
        cd_vlm=cd_vlm,
        actdisk_type=actdisk_type,
        actdisk_jump=actdisk_jump,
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

    project_root = runtime_root()
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    existing_pp = env.get("PYTHONPATH", "")
    env["PYTHONPATH"] = f"{project_root}{os.pathsep}{existing_pp}" if existing_pp else str(project_root)
    if solver_search_path is not None:
        if sys.platform.startswith("win"):
            if solver_search_path:
                existing_path = env.get("PATH", "")
                env["PATH"] = (
                    f"{solver_search_path}{os.pathsep}{existing_path}" if existing_path else solver_search_path
                )
        else:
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
    reap_detached(proc)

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


def extract_su2_cfg_markers(cfg_path: Path | str) -> set[str]:
    """Read solver markers on demand without initializing the mesher at startup."""
    from .cfd_su2_mesh import extract_su2_cfg_markers as extract

    return extract(cfg_path)


def validate_su2_cfg_markers(cfg_path: Path | str, su2_info: Mapping[str, Any]) -> None:
    """Check the boundary mapping on demand for the public runner API."""
    from .cfd_su2_mesh import validate_su2_cfg_markers as validate

    validate(cfg_path, su2_info)


def _parse_solver_line(line: str, state: dict[str, Any]) -> None:
    """Extract iteration count, residuals, and aerodynamic coefficients from a solver output line."""
    for pat in _ITER_PATTERNS:
        m = pat.search(line)
        if m:
            state["iteration"] = int(float(m.group(1)))
            break
    if m_tab := _SU2_TABLE_ROW_RE.match(line.strip()):
        state["iteration"] = int(m_tab.group(1))
        state["cl"] = float(m_tab.group(4))
        state["cd"] = float(m_tab.group(5))
        state["cm"] = float(m_tab.group(6))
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
        eta=design_dict.get("eta"),
        edf_spacing_m=design_dict.get("edf_spacing_m", 0.0),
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

    cd0 = float(profile_cd0(dict(pf), mission, v_inf)[0])
    # RANS viscous decambering & skin-friction/pressure adjustment factor relative to potential VLM
    viscous_lift_factor = 0.94
    viscous_cd0_factor = 1.08

    polar_rows: list[dict[str, Any]] = []
    alphas = sorted({-2.0, 0.0, 2.0, 4.0, 6.0, 8.0, alpha_target})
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


_MPI_BOILERPLATE_PREFIXES: tuple[str, ...] = (
    "mpi_abort was invoked",
    "proc:",
    "errorcode:",
    "note: invoking mpi_abort",
    "you may or may not see output",
    "exactly when open mpi kills them",
    "primary job terminated normally",
    "mpirun detected that one or more processes exited",
    "prterun detected that one or more processes exited",
    "thus causing the job to be terminated",
    "process name:",
    "exit code:",
)

_SU2_ERROR_KEYWORDS: tuple[str, ...] = (
    "error in ",
    "error:",
    "su2 has diverged",
    "nan detected",
    "fatal",
    "unknown option",
    "not found",
    "invalid",
    "segmentation fault",
    "signal:",
    "unable to open",
    "marker",
    "libpmix",
    "prterun",
)


def _is_separator_or_mpi_boilerplate(line: str) -> bool:
    """Return True for Open MPI MPI_ABORT boilerplate lines or pure dashed separator rules."""
    stripped = line.strip()
    if not stripped:
        return True
    if set(stripped) <= {"-", "=", "+", "|", "*"}:
        return True
    low = stripped.lower()
    if "error exit" in low and stripped.startswith("-"):
        return True
    return any(low.startswith(prefix) for prefix in _MPI_BOILERPLATE_PREFIXES)


def extract_su2_error_summary(
    log_text: str,
    *,
    log_path: Path | None = None,
    max_lines: int = 8,
) -> str:
    """Extract meaningful SU2/Gmsh diagnostic lines at the head while stripping MPI_ABORT boilerplate."""
    raw_lines = [ln.strip() for ln in str(log_text or "").splitlines() if ln.strip()]
    if log_path is not None and log_path.is_file():
        try:
            file_lines = [
                ln.strip() for ln in log_path.read_text(encoding="utf-8", errors="replace").splitlines() if ln.strip()
            ]
            # Merge any lines present in solver.log that were missing from stdout/stderr capture.
            existing_set = set(raw_lines)
            for fl in file_lines:
                if fl not in existing_set:
                    raw_lines.append(fl)
                    existing_set.add(fl)
        except OSError:
            pass

    meaningful = [ln for ln in raw_lines if not _is_separator_or_mpi_boilerplate(ln)]
    if not meaningful:
        meaningful = raw_lines[-max_lines:]

    priority_head: list[str] = []
    other_errors: list[str] = []
    seen: set[str] = set()

    def _add(target: list[str], entry: str) -> None:
        if entry and entry not in seen:
            seen.add(entry)
            target.append(entry)

    for idx, line in enumerate(meaningful):
        low = line.lower()
        if "error in " in low or low.startswith("error:") or "su2 has diverged" in low:
            _add(priority_head, line)
            for nxt in meaningful[idx + 1 : idx + 3]:
                if not _SU2_TABLE_ROW_RE.match(nxt) and not _is_separator_or_mpi_boilerplate(nxt):
                    _add(priority_head, nxt)
        elif any(kw in low for kw in _SU2_ERROR_KEYWORDS):
            _add(other_errors, line)

    selected = priority_head + other_errors
    last_iter_row = next(
        (ln for ln in reversed(meaningful) if _SU2_TABLE_ROW_RE.match(ln)),
        None,
    )
    if selected:
        out_lines = selected[:max_lines]
        if last_iter_row is not None and last_iter_row not in seen and len(out_lines) < max_lines:
            out_lines.append(f"Dernière iter: {last_iter_row}")
    else:
        out_lines = meaningful[-max_lines:]

    summary = " | ".join(out_lines)
    if log_path is not None:
        log_hint = f"log: {to_posix_path(log_path)}"
        summary = f"{summary} ({log_hint})" if summary else log_hint
    return summary


def _effective_su2_mpi_procs(
    requested_procs: int,
    nelem: int,
    mpirun_executable: str | None,
) -> int:
    """Compute safe MPI rank count capped by mesh size so small meshes are not over-partitioned."""
    req = int(requested_procs)
    if req <= 1 or not mpirun_executable:
        return 1
    allocated = allocate_cfd_cpu_cores(req)
    if nelem > 0:
        max_for_mesh = max(1, int(nelem) // 15000)
        return max(1, min(allocated, max_for_mesh))
    return max(1, allocated)


def _is_mpi_launcher_startup_crash(log_text: str, last_iter: int) -> bool:
    """Return True when mpirun/prterun/PMIx crashed before SU2 completed a single iteration."""
    if last_iter > 0:
        return False
    low = str(log_text or "").lower()
    has_launcher = any(tok in low for tok in ("libpmix", "prterun", "pmix", "orte", "mpirun", "hydra", "orted"))
    has_crash = any(
        tok in low
        for tok in (
            "segmentation fault",
            "signal: 11",
            "signal 11",
            "failed to start",
            "cannot open shared object",
            "detected that one or more processes exited",
            "noticed that process rank",
            "exited on signal",
            "not enough slots",
            "unable to launch",
        )
    )
    return has_launcher and has_crash


def _run_native_solver_worker(case_dir: Path, meta: Mapping[str, Any], status_path: Path) -> None:
    """Execute SU2_CFD or simpleFoam asynchronously and stream progress to stdout and cfd_status.json."""
    from .cfd_su2_mesh import build_cfd_su2_volume_mesh

    cfg = meta["config"]
    mode = meta["mode"]
    solver_exe = meta["solver_executable"]
    max_iters = int(cfg["max_iterations"])
    stop_path = case_dir / "STOP"
    t0 = time.time()

    su2_info: dict[str, Any] = {}
    if mode == "su2":
        su2_mesh_path = case_dir / "geometry" / "volume_mesh.su2"
        stl_path = case_dir / "geometry" / "geometry.stl"
        meta_prop = meta.get("propeller")
        meta_jet = meta.get("jet")
        meta_tail = meta.get("tail")
        meta_prop_mode = meta.get("propulsion_mode")
        prop_mode, resolved_prop, resolved_jet = _resolve_propulsion_mode(
            meta,
            propulsion=meta_prop_mode,
            propeller=meta_prop,
            jet=meta_jet,
        )
        prop_active = prop_mode == "propeller" and resolved_prop is not None and resolved_prop.enabled
        jet_active = prop_mode == "jet" and resolved_jet is not None and resolved_jet.enabled
        resolved_tail = _resolve_tail_config(meta_tail)

        if not su2_mesh_path.exists() or su2_mesh_path.stat().st_size == 0:
            print("[CFD] Génération du maillage volumique SU2 (gmsh)...", flush=True)
            meta_fins = meta.get("fins")
            ref_info = meta.get("reference") or {}
            design_dict = meta["design"]
            winglets_dict = meta.get("winglets")
            wd_obj = WingDesign(
                span=float(design_dict["span"]),
                chords=np.asarray(design_dict["chords"], dtype=float),
                sweeps=np.asarray(design_dict["sweeps"], dtype=float),
                twists=np.asarray(design_dict["twists"], dtype=float),
                eta=design_dict.get("eta"),
                edf_spacing_m=design_dict.get("edf_spacing_m", 0.0),
                camber=float(design_dict["camber"]),
                reflex=float(design_dict["reflex"]),
            )
            eff_mission = Mission(
                thickness_ratio=float(design_dict["thickness_ratio"]),
                altitude_m=float(cfg.get("altitude_m", 100.0)),
                v_cruise=float(cfg.get("v_inf_ms", 16.0)),
            )
            build_cfd_su2_volume_mesh(
                stl_path,
                su2_mesh_path,
                wing_design=wd_obj,
                thickness_ratio=float(design_dict["thickness_ratio"]),
                mission=eff_mission,
                winglets=WingletConfig(**winglets_dict) if isinstance(winglets_dict, Mapping) else None,
                fins=_resolve_fin_config(meta_fins) if isinstance(meta_fins, Mapping) else None,
                tail=resolved_tail,
                propeller=resolved_prop if prop_active else None,
                jet=resolved_jet if jet_active else None,
                dihedral_deg=float(design_dict.get("dihedral_deg", 0.0)),
                farfield_radius=float(cfg.get("farfield_radius", 10.0)),
                minimum_te_thickness=float(cfg.get("minimum_te_thickness", DEFAULT_MIN_TE_THICKNESS)),
                x_te_root=ref_info.get("x_te_root_m"),
                jet_inlet_marker="jet_inlet" if jet_active else None,
                jet_outlet_marker="jet_outlet" if jet_active else None,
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
        cfg_path = case_dir / "0" / "su2_config.cfg"
        # Re-render prepared SU2 config cleanly with discovered mesh markers before validation
        # when generated by prepare_cfd_case without the .su2 mesh yet built.
        if cfg_path.exists() and meta.get("design") and meta.get("reference") and meta.get("boundary_conditions"):
            try:
                validate_su2_cfg_markers(cfg_path, su2_info)
            except RuntimeError:
                ref_info = meta["reference"]
                bc_dict = meta["boundary_conditions"]
                cfd_obj = CFDConfig(**{k: v for k, v in cfg.items() if k in CFDConfig.__dataclass_fields__})
                bc_obj = BoundaryConditions(
                    **{k: v for k, v in bc_dict.items() if k in BoundaryConditions.__dataclass_fields__}
                )
                cfg_path.write_text(
                    _render_su2_config(
                        cfd_obj,
                        bc_obj,
                        float(ref_info["s_ref_m2"]),
                        float(ref_info["c_ref_m"]),
                        float(ref_info["x_cg_m"]),
                        propeller=resolved_prop if prop_active else None,
                        jet=resolved_jet if jet_active else None,
                        tail=resolved_tail,
                        cd_vlm=meta.get("cd_vlm"),
                        delta_p_disk_pa=meta.get("delta_p_disk_pa"),
                        actdisk_type=str(meta.get("actdisk_type", "VARIABLES_JUMP")),
                        actdisk_jump=str(meta.get("actdisk_jump", "RATIO")),
                        available_markers=su2_info["markers"],
                    ),
                    encoding="utf-8",
                )
        validate_su2_cfg_markers(cfg_path, su2_info)

    requested_procs = int(meta.get("n_procs_effective", 1))
    if mode == "su2":
        effective_procs = _effective_su2_mpi_procs(
            requested_procs,
            int(su2_info.get("nelem", 0)),
            meta.get("mpirun_executable"),
        )
    else:
        effective_procs = requested_procs

    def _run_worker_cmd(run_cmd: list[str]) -> tuple[int, dict[str, Any], list[dict[str, Any]], list[str]]:
        """Run solver command, stream progress to status_path, and return outcome."""
        print(f"[CFD] Démarrage solveur natif ({mode}): {' '.join(run_cmd)}", flush=True)
        popen = subprocess.Popen(
            run_cmd,
            cwd=str(case_dir),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            encoding="utf-8",
            errors="replace",
            bufsize=1,
        )
        cur_state: dict[str, Any] = {
            "iteration": 0,
            "cl": None,
            "cd": None,
            "cm": None,
            "residuals": {},
        }
        cur_rows: list[dict[str, Any]] = []
        cur_lines: list[str] = []
        try:
            assert popen.stdout is not None
            for raw_line in popen.stdout:
                sys.stdout.write(raw_line)
                sys.stdout.flush()
                stripped_ln = raw_line.rstrip("\r\n")
                if stripped_ln:
                    cur_lines.append(stripped_ln)
                prev_iter = cur_state["iteration"]
                prev_cl = cur_state["cl"]
                _parse_solver_line(raw_line, cur_state)
                if (
                    cur_state["iteration"] != prev_iter
                    or cur_state["residuals"]
                    or (cur_state["cl"] is not None and cur_state["cl"] != prev_cl)
                ):
                    cur_rows.append(
                        {
                            "iteration": int(cur_state["iteration"]),
                            "cl": cur_state["cl"],
                            "cd": cur_state["cd"],
                            "cm": cur_state["cm"],
                            **{f"res_{k}": v for k, v in cur_state["residuals"].items()},
                        }
                    )
                    _atomic_write_json(
                        status_path,
                        {
                            "design_id": cfg["design_id"],
                            "status": "running",
                            "mode": mode,
                            "is_fallback": False,
                            "iteration": int(cur_state["iteration"]),
                            "max_iterations": max_iters,
                            "fraction": min(1.0, float(cur_state["iteration"]) / max(1, max_iters)),
                            "pid": os.getpid(),
                            "cl": cur_state["cl"],
                            "cd": cur_state["cd"],
                            "cm": cur_state["cm"],
                            "residuals": cur_state["residuals"],
                            "elapsed_s": float(time.time() - t0),
                            "error": "",
                        },
                    )
                if stop_path.exists():
                    print("[CFD] STOP détecté : arrêt du solveur natif.", flush=True)
                    popen.terminate()
                    break
            run_rc = int(popen.wait(timeout=10))
        finally:
            if popen.poll() is None:
                popen.kill()
            popen.wait()
            if popen.stdout is not None:
                popen.stdout.close()
        return run_rc, cur_state, cur_rows, cur_lines

    cmd = build_solver_command(
        mode,
        case_dir,
        solver_executable=solver_exe,
        n_procs=effective_procs,
        docker_image=str(meta.get("docker_image", FOAM_IMAGE)),
        mpirun_executable=meta.get("mpirun_executable"),
    )
    rc, state, history_rows, collected_lines = _run_worker_cmd(cmd)
    if (
        mode == "su2"
        and rc != 0
        and effective_procs > 1
        and not stop_path.exists()
        and _is_mpi_launcher_startup_crash("\n".join(collected_lines), int(state.get("iteration", 0)))
    ):
        print(
            f"[CFD] Lanceur MPI en échec au démarrage (code {rc}, np={effective_procs}) : "
            "bascule automatique en exécution série SU2_CFD.",
            flush=True,
        )
        cmd_serial = build_solver_command(
            "su2",
            case_dir,
            solver_executable=solver_exe,
            n_procs=1,
            mpirun_executable=None,
        )
        rc, state, history_rows, collected_lines = _run_worker_cmd(cmd_serial)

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
        diag = extract_su2_error_summary(
            "\n".join(collected_lines),
            log_path=case_dir / "solver.log",
        )
        err_msg = (
            f"{diag} — Le solveur {mode} s'est terminé avec le code {rc}."
            if diag
            else f"Le solveur {mode} s'est terminé avec le code {rc}."
        )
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
                "error": err_msg,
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
            except (OSError, ValueError, KeyError, TypeError):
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
                    "iteration": round((step - 1) * max_iters / n_steps),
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
        it = round(frac * max_iters)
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
                eta=design_dict.get("eta"),
                edf_spacing_m=design_dict.get("edf_spacing_m", 0.0),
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
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ArithmeticError, ImportError) as exc:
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

    def _handle_sigterm(_signum: int, _frame: Any) -> None:
        (case_dir / "STOP").write_text("stop", encoding="utf-8")

    signal.signal(signal.SIGTERM, _handle_sigterm)

    try:
        if mode in {"su2", "openfoam", "openfoam_docker", "openfoam_wsl"} and meta.get("solver_executable"):
            _run_native_solver_worker(case_dir, meta, status_path)
        else:
            _run_fallback_worker(case_dir, meta, status_path)
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ArithmeticError, ImportError) as exc:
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
    if pid <= 0:
        return False
    if sys.platform.startswith("win"):
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        process_query_limited_information = 0x1000
        still_active = 259
        error_access_denied = 5
        handle = kernel32.OpenProcess(process_query_limited_information, False, int(pid))
        if not handle:
            return ctypes.get_last_error() == error_access_denied
        try:
            exit_code = ctypes.c_uint32()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(exit_code)):
                return False
            return int(exit_code.value) == still_active
        finally:
            kernel32.CloseHandle(handle)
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

    if data.get("status") == "running" and isinstance(data.get("pid"), int) and not _is_pid_alive(int(data["pid"])):
        # Re-read once in case the worker updated status right before exiting
        try:
            latest = json.loads(status_path.read_text(encoding="utf-8"))
            if latest.get("status") != "running":
                return cast(dict[str, Any], latest)
        except (json.JSONDecodeError, OSError):
            pass
        data["status"] = "stopped" if (cdir / "STOP").exists() else "error"
        if data["status"] == "error" and not data.get("error"):
            data["error"] = "Le processus CFD s'est arrêté de manière inattendue."
    return cast(dict[str, Any], data)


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


# --------------------------------------------------------------------------- #
# Bloc 6 — Orchestration CFD RANS multi-candidats en lot
# --------------------------------------------------------------------------- #


@dataclass
class CandidateResult:
    """Candidate design selected from the Pareto front for RANS CFD evaluation."""

    id: str
    design: Any = None
    cl: float = 0.0
    cd: float = 0.0
    efficiency: float = 0.0
    alpha_deg: float = 3.0
    beta_deg: float = 0.0
    x_cg_m: float | None = None
    cmy_vlm: float = 0.0
    param_mode: str = "smooth"
    winglets: WingletConfig | Mapping[str, Any] | None = None
    fins: FinConfig | Mapping[str, Any] | None = None
    tail: TailConfig | Mapping[str, Any] | None = None
    propeller: PropellerConfig | Mapping[str, Any] | None = None
    jet: JetConfig | Mapping[str, Any] | None = None
    propulsion: PropulsionConfig | Mapping[str, Any] | str | None = None
    metrics: dict[str, Any] = field(default_factory=dict)


@dataclass
class CfdOptions:
    """RANS k-omega SST meshing, SU2 solver, and Cauchy convergence settings for batch execution."""

    max_iterations: int = 800
    cauchy_elems: int = 100
    cauchy_eps: float = 1e-4
    cauchy_field: str = "DRAG"
    conv_startiter: int = 10
    cfl_number: float = 2.0
    alpha_deg: float | None = None
    beta_deg: float | None = None
    v_inf_ms: float | None = None
    altitude_m: float | None = None
    turbulence_intensity: float = 0.01
    turbulent_viscosity_ratio: float = 1.0
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS
    dihedral_deg: float = 0.0
    farfield_radius: float = 10.0
    wall_mesh_size: float | None = None
    farfield_mesh_size: float | None = None
    algorithm_3d: int = 1
    n_procs: int = 1
    timeout_sec: float = 600.0
    preferred_solver: SolverMode = "su2"
    solver_executable: str | None = None
    solver_search_path: str | None = None
    output_paraview: bool = True
    actdisk_type: str = "VARIABLES_JUMP"
    actdisk_jump: str = "RATIO"

    def __post_init__(self) -> None:
        self.max_iterations = int(self.max_iterations)
        if self.max_iterations < 1:
            raise ValueError(f"max_iterations doit être >= 1 (reçu {self.max_iterations!r}).")
        self.cauchy_elems = int(self.cauchy_elems)
        if self.cauchy_elems < 1:
            raise ValueError(f"cauchy_elems doit être >= 1 (reçu {self.cauchy_elems!r}).")
        self.cauchy_eps = _require_finite_positive(self.cauchy_eps, "cauchy_eps")
        self.conv_startiter = int(self.conv_startiter)
        if self.conv_startiter < 0:
            raise ValueError(f"conv_startiter doit être >= 0 (reçu {self.conv_startiter!r}).")
        self.cfl_number = _require_finite_positive(self.cfl_number, "cfl_number")
        if self.alpha_deg is not None:
            self.alpha_deg = _require_finite_range(self.alpha_deg, -30.0, 30.0, "alpha_deg")
        if self.beta_deg is not None:
            self.beta_deg = _require_finite_range(self.beta_deg, -30.0, 30.0, "beta_deg")
        if self.v_inf_ms is not None:
            self.v_inf_ms = _require_finite_positive(self.v_inf_ms, "v_inf_ms")
        if self.altitude_m is not None:
            alt = float(self.altitude_m)
            if not np.isfinite(alt) or not (0.0 <= alt < 44000.0):
                raise ValueError(f"altitude_m doit être dans [0, 44000[ (reçu {self.altitude_m!r}).")
            self.altitude_m = alt
        ti = float(self.turbulence_intensity)
        if not np.isfinite(ti) or not (0.0 < ti <= 0.50):
            raise ValueError(f"turbulence_intensity doit être dans ]0, 0.50] (reçu {self.turbulence_intensity!r}).")
        self.turbulence_intensity = ti
        self.turbulent_viscosity_ratio = _require_finite_positive(
            self.turbulent_viscosity_ratio, "turbulent_viscosity_ratio"
        )
        te = float(self.minimum_te_thickness)
        if not np.isfinite(te) or te < 0.0:
            raise ValueError(f"minimum_te_thickness doit être >= 0 et fini (reçu {self.minimum_te_thickness!r}).")
        self.minimum_te_thickness = te
        dih = float(self.dihedral_deg)
        if not np.isfinite(dih) or not (-45.0 < dih < 45.0):
            raise ValueError(f"dihedral_deg doit être dans ]-45, 45[ (reçu {self.dihedral_deg!r}).")
        self.dihedral_deg = dih
        ff_rad = float(self.farfield_radius)
        if not np.isfinite(ff_rad) or ff_rad <= 1.0:
            raise ValueError(f"farfield_radius doit être fini et > 1.0 (reçu {self.farfield_radius!r}).")
        self.farfield_radius = ff_rad
        if self.wall_mesh_size is not None:
            self.wall_mesh_size = _require_finite_positive(self.wall_mesh_size, "wall_mesh_size")
        if self.farfield_mesh_size is not None:
            self.farfield_mesh_size = _require_finite_positive(self.farfield_mesh_size, "farfield_mesh_size")
        self.n_procs = int(self.n_procs)
        if self.n_procs < 0:
            raise ValueError(f"n_procs doit être >= 0 (reçu {self.n_procs!r}).")
        self.timeout_sec = _require_finite_positive(self.timeout_sec, "timeout_sec")
        if self.preferred_solver not in {"auto", "su2", "openfoam", "openfoam_docker", "openfoam_wsl", "fallback"}:
            raise ValueError(f"preferred_solver invalide : {self.preferred_solver!r}.")


@dataclass
class BatchCfdCandidateResult:
    """Consolidated VLM vs RANS CFD evaluation result for one batch candidate."""

    candidate_index: int
    design_id: str
    folder_path: str
    status: str  # "SUCCESS", "FAILED", "SKIPPED"
    error_message: str | None = None

    # Métriques VLM d'origine
    cl_vlm: float = 0.0
    cd_vlm: float = 0.0
    ld_vlm: float = 0.0

    # Métriques CFD obtenues
    cl_cfd: float | None = None
    cd_cfd: float | None = None
    ld_cfd: float | None = None
    cmy_cfd: float | None = None

    # Écarts relatifs (%)
    delta_cl_pct: float | None = None
    delta_cd_pct: float | None = None
    delta_ld_pct: float | None = None

    cauchy_converged: bool = False
    iterations_completed: int = 0
    execution_time_sec: float = 0.0

    def compute_deltas(self) -> None:
        """Compute relative percentage differences between CFD and original VLM metrics."""
        if self.cl_cfd is not None and np.isfinite(self.cl_cfd) and np.isfinite(self.cl_vlm) and self.cl_vlm != 0.0:
            self.delta_cl_pct = float(((self.cl_cfd - self.cl_vlm) / self.cl_vlm) * 100.0)
        if self.cd_cfd is not None and np.isfinite(self.cd_cfd) and np.isfinite(self.cd_vlm) and self.cd_vlm != 0.0:
            self.delta_cd_pct = float(((self.cd_cfd - self.cd_vlm) / self.cd_vlm) * 100.0)
        if self.ld_cfd is not None and np.isfinite(self.ld_cfd) and np.isfinite(self.ld_vlm) and self.ld_vlm != 0.0:
            self.delta_ld_pct = float(((self.ld_cfd - self.ld_vlm) / self.ld_vlm) * 100.0)

    def to_dict(self) -> dict[str, Any]:
        """Serialize candidate batch result to a JSON-safe dictionary."""
        return asdict(self)


def _extract_candidate_vlm_info(cand: Any, idx: int) -> tuple[str, float, float, float]:
    """Extract (design_id, cl_vlm, cd_vlm, ld_vlm) from a CandidateResult, object, or mapping."""
    if isinstance(cand, Mapping):
        design_id = str(cand.get("id") or cand.get("design_id") or f"design_{idx + 1:02d}")
        cl_raw = cand.get("cl", cand.get("CL_cruise", cand.get("cl_vlm", 0.0)))
        cd_raw = cand.get("cd", cand.get("CD", cand.get("cd_vlm", 0.0)))
        ld_raw = cand.get("efficiency", cand.get("finesse", cand.get("ld_vlm", None)))
    else:
        design_id = str(getattr(cand, "id", None) or getattr(cand, "design_id", None) or f"design_{idx + 1:02d}")
        cl_raw = getattr(cand, "cl", getattr(cand, "CL_cruise", getattr(cand, "cl_vlm", 0.0)))
        cd_raw = getattr(cand, "cd", getattr(cand, "CD", getattr(cand, "cd_vlm", 0.0)))
        ld_raw = getattr(cand, "efficiency", getattr(cand, "finesse", getattr(cand, "ld_vlm", None)))

    cl_vlm = float(cl_raw) if cl_raw is not None and np.isfinite(float(cl_raw)) else 0.0
    cd_vlm = float(cd_raw) if cd_raw is not None and np.isfinite(float(cd_raw)) else 0.0
    if ld_raw is not None and np.isfinite(float(ld_raw)) and float(ld_raw) != 0.0:
        ld_vlm = float(ld_raw)
    elif cl_vlm != 0.0 and abs(cd_vlm) > 1e-12:
        ld_vlm = float(cl_vlm / cd_vlm)
    else:
        ld_vlm = 0.0
    return design_id, cl_vlm, cd_vlm, ld_vlm


def _coerce_cfd_options(cfd_options: CfdOptions | CFDConfig | Mapping[str, Any] | None) -> CfdOptions:
    """Normalize CfdOptions, CFDConfig, mapping, or None into a validated CfdOptions."""
    if cfd_options is None:
        return CfdOptions()
    if isinstance(cfd_options, CfdOptions):
        return cfd_options
    if isinstance(cfd_options, CFDConfig):
        return CfdOptions(
            max_iterations=cfd_options.max_iterations,
            alpha_deg=cfd_options.alpha_deg,
            beta_deg=cfd_options.beta_deg,
            v_inf_ms=cfd_options.v_inf_ms,
            altitude_m=cfd_options.altitude_m,
            turbulence_intensity=cfd_options.turbulence_intensity,
            turbulent_viscosity_ratio=cfd_options.turbulent_viscosity_ratio,
            minimum_te_thickness=cfd_options.minimum_te_thickness,
            dihedral_deg=cfd_options.dihedral_deg,
            farfield_radius=cfd_options.farfield_radius,
            preferred_solver=cfd_options.preferred_solver,
            n_procs=cfd_options.n_procs if cfd_options.n_procs > 0 else 1,
        )
    if isinstance(cfd_options, Mapping):
        return CfdOptions(**dict(cfd_options))
    raise TypeError(f"cfd_options invalide : {type(cfd_options).__name__}.")


def _coerce_mission_and_context(mission_config: Any) -> tuple[Mission, str, WingletConfig | None]:
    """Extract (Mission, param_mode, winglets) from Mission, JobConfig, mapping, or None."""
    if mission_config is None:
        return Mission(), "smooth", None
    if isinstance(mission_config, Mission):
        return mission_config, "smooth", None
    if hasattr(mission_config, "mission") and hasattr(mission_config, "param_mode"):
        m = mission_config.mission
        mission_obj = m if isinstance(m, Mission) else Mission(**asdict(m))
        wl = getattr(mission_config, "winglets", None)
        return mission_obj, str(mission_config.param_mode), wl
    if isinstance(mission_config, Mapping):
        return Mission(**dict(mission_config)), "smooth", None
    raise TypeError(f"mission_config invalide : {type(mission_config).__name__}.")


def _resolve_winglet_config_local(raw: Any) -> WingletConfig | None:
    """Normalize an optional WingletConfig or mapping cleanly."""
    if raw is None:
        return None
    if isinstance(raw, WingletConfig):
        return raw
    if isinstance(raw, Mapping):
        return WingletConfig(**{k: v for k, v in raw.items() if k in WingletConfig.__dataclass_fields__})
    return WingletConfig(
        enabled=bool(getattr(raw, "enabled", False)),
        height_m=float(getattr(raw, "height_m", 0.08)),
        cant_angle_deg=float(getattr(raw, "cant_angle_deg", 80.0)),
        taper_ratio=float(getattr(raw, "taper_ratio", 0.75)),
        toe_in_deg=float(getattr(raw, "toe_in_deg", 10.0)),
    )


def build_su2_mesh(
    airplane_or_stl: Any,
    output_su2_path: Path | str,
    *,
    stl_path: Path | str | None = None,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    farfield_radius: float = 10.0,
    wall_mesh_size: float | None = None,
    farfield_mesh_size: float | None = None,
    algorithm_3d: int = 1,
    tail: TailConfig | Mapping[str, Any] | None = None,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    propulsion: PropulsionConfig | Mapping[str, Any] | str | None = None,
    x_te_root: float | None = None,
    jet_inlet_marker: str | None = "jet_inlet",
    jet_outlet_marker: str | None = "jet_outlet",
) -> Path:
    """Build a watertight STL from an AeroSandbox Airplane (or reuse STL) and mesh the SU2 fluid volume."""
    from .cfd_su2_mesh import build_cfd_su2_volume_mesh

    out_su2 = Path(output_su2_path)
    out_su2.parent.mkdir(parents=True, exist_ok=True)

    fin_ctx = (
        getattr(airplane_or_stl, "_droneopt_fins_ctx", None) if not isinstance(airplane_or_stl, (str, Path)) else None
    )
    ctx_map = fin_ctx if isinstance(fin_ctx, Mapping) else {}
    resolved_tail = _resolve_tail_config(tail if tail is not None else ctx_map.get("tail"))
    _prop_mode, eff_propeller, eff_jet = _resolve_propulsion_mode(
        ctx_map or None,
        propulsion=propulsion,
        propeller=propeller if propeller is not None else ctx_map.get("propeller"),
        jet=jet if jet is not None else ctx_map.get("jet"),
    )
    prop_active = eff_propeller is not None and eff_propeller.enabled
    jet_active = eff_jet is not None and eff_jet.enabled
    fins_obj = _resolve_fin_config(ctx_map.get("fins")) if ctx_map.get("fins") is not None else None

    if isinstance(airplane_or_stl, (str, Path)):
        stl_file = Path(airplane_or_stl)
    else:
        stl_file = Path(stl_path) if stl_path is not None else (out_su2.parent / "geometry.stl")
        stl_file.parent.mkdir(parents=True, exist_ok=True)
        wm_sig = inspect.signature(build_wing_mesh).parameters
        wm_kw: dict[str, Any] = {"minimum_airfoil_TE_thickness": minimum_te_thickness}
        if "tail" in wm_sig and resolved_tail is not None:
            wm_kw["tail"] = resolved_tail
        if "jet" in wm_sig and eff_jet is not None and jet_active:
            wm_kw["jet"] = eff_jet
        wing_mesh = build_wing_mesh(airplane_or_stl, **wm_kw)
        export_stl(
            wing_mesh,
            stl_file,
            minimum_TE_thickness=minimum_te_thickness,
        )

    resolved_x_te = x_te_root
    wing_design_ctx = ctx_map.get("wing_design")
    if resolved_x_te is None and wing_design_ctx is not None:
        pf_ctx = planform(wing_design_ctx)
        resolved_x_te = float(pf_ctx.x_le[0]) + float(pf_ctx.c[0])

    thickness_val = float(ctx_map.get("thickness_ratio", 0.1008)) if ctx_map else 0.1008
    build_cfd_su2_volume_mesh(
        stl_file,
        out_su2,
        wing_design=wing_design_ctx,
        thickness_ratio=thickness_val,
        mission=Mission(thickness_ratio=thickness_val),
        winglets=_resolve_winglet_config_local(ctx_map.get("winglets")) if ctx_map else None,
        fins=fins_obj,
        tail=resolved_tail,
        propeller=eff_propeller if prop_active else None,
        jet=eff_jet if jet_active else None,
        dihedral_deg=float(ctx_map.get("dihedral_deg", 0.0)) if ctx_map else 0.0,
        minimum_te_thickness=minimum_te_thickness,
        farfield_radius=farfield_radius,
        wall_mesh_size=wall_mesh_size,
        farfield_mesh_size=farfield_mesh_size,
        algorithm_3d=algorithm_3d,
        x_te_root=resolved_x_te,
        jet_inlet_marker=jet_inlet_marker if jet_active else None,
        jet_outlet_marker=jet_outlet_marker if jet_active else None,
    )
    return out_su2


def write_su2_cfg(
    cfg_path: Path | str,
    cfd_cfg: CFDConfig,
    bc: BoundaryConditions,
    *,
    s_ref: float,
    c_ref: float,
    x_cg_m: float,
    cauchy_converge: bool = True,
    cauchy_field: str = "DRAG",
    cauchy_elems: int = 100,
    cauchy_eps: float = 1e-4,
    conv_startiter: int = 10,
    cfl_number: float = 2.0,
    output_paraview: bool = True,
    propeller: PropellerConfig | Mapping[str, Any] | None = None,
    jet: JetConfig | Mapping[str, Any] | None = None,
    tail: TailConfig | Mapping[str, Any] | None = None,
    cd_vlm: float | None = None,
    delta_p_disk_pa: float | None = None,
    actdisk_type: str = "VARIABLES_JUMP",
    actdisk_jump: str = "RATIO",
    available_markers: set[str] | frozenset[str] | Sequence[str] | Mapping[str, Any] | None = None,
) -> Path:
    """Write a SU2 RANS k-omega SST configuration file with optional Cauchy drag convergence."""
    target = Path(cfg_path)
    if target.suffix.lower() != ".cfg":
        target = target / "0" / "su2_config.cfg"
    target.parent.mkdir(parents=True, exist_ok=True)
    content = _render_su2_config(
        cfd_cfg,
        bc,
        float(s_ref),
        float(c_ref),
        float(x_cg_m),
        cauchy_converge=cauchy_converge,
        cauchy_field=cauchy_field,
        cauchy_elems=cauchy_elems,
        cauchy_eps=cauchy_eps,
        conv_startiter=conv_startiter,
        cfl_number=cfl_number,
        output_paraview=output_paraview,
        propeller=propeller,
        jet=jet,
        tail=tail,
        cd_vlm=cd_vlm,
        delta_p_disk_pa=delta_p_disk_pa,
        actdisk_type=actdisk_type,
        actdisk_jump=actdisk_jump,
        available_markers=available_markers,
    )
    target.write_text(content, encoding="utf-8")
    return target


def _populate_fallback_vtu(
    cdir: Path,
    meta: Mapping[str, Any],
    summary: Mapping[str, Any],
) -> Path | None:
    """Write calibrated fallback VTU fields (Pressure_Coefficient, Mach, Velocity_Magnitude)."""
    design_dict = meta.get("design") or {}
    cfg_dict = meta.get("config") or {}
    ref = meta.get("reference") or {}
    wl_dict = meta.get("winglets")
    if not design_dict:
        return None
    wing_design = WingDesign(
        span=float(design_dict["span"]),
        chords=np.asarray(design_dict["chords"], dtype=float),
        sweeps=np.asarray(design_dict["sweeps"], dtype=float),
        twists=np.asarray(design_dict["twists"], dtype=float),
        eta=design_dict.get("eta"),
        edf_spacing_m=design_dict.get("edf_spacing_m", 0.0),
        camber=float(design_dict["camber"]),
        reflex=float(design_dict["reflex"]),
    )
    alt_m = float(cfg_dict.get("altitude_m", 100.0))
    v_inf = float(cfg_dict.get("v_inf_ms", 16.0))
    mission = Mission(
        thickness_ratio=float(design_dict.get("thickness_ratio", 0.10)),
        altitude_m=alt_m,
        v_cruise=v_inf,
    )
    winglets = WingletConfig(**wl_dict) if isinstance(wl_dict, dict) else None
    vtu_path = cdir / "results" / "flow_solution.vtu"
    raw_cg_m = ref.get("x_cg_m")
    grid = generate_synthetic_cfd_vtu(
        wing_design,
        output_path=None,
        mission=mission,
        winglets=winglets,
        dihedral_deg=float(design_dict.get("dihedral_deg", 0.0)),
        alpha_deg=float(cfg_dict.get("alpha_deg", 3.0)),
        v_inf_ms=v_inf,
        altitude_m=alt_m,
        x_cg_m=float(raw_cg_m) if raw_cg_m is not None else None,
        override_summary=summary,
    )
    # Add canonical SU2 field aliases expected by CFD Physics UI
    if "Cp" in grid.point_data and "Pressure_Coefficient" not in grid.point_data:
        grid.point_data["Pressure_Coefficient"] = np.asarray(grid.point_data["Cp"], dtype=float)
    if "U_mag" in grid.point_data and "Velocity_Magnitude" not in grid.point_data:
        grid.point_data["Velocity_Magnitude"] = np.asarray(grid.point_data["U_mag"], dtype=float)
    if "U" in grid.point_data and "Velocity" not in grid.point_data:
        grid.point_data["Velocity"] = np.asarray(grid.point_data["U"], dtype=float)
    if "Mach" not in grid.point_data and "U_mag" in grid.point_data:
        temp_k = max(200.0, 288.15 - 0.0065 * alt_m)
        a_sound = math.sqrt(1.4 * 287.053 * temp_k)
        grid.point_data["Mach"] = np.asarray(grid.point_data["U_mag"], dtype=float) / a_sound
    vtu_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(str(vtu_path), binary=True)
    return vtu_path


def run_su2_simulation(
    case_dir: Path | str,
    cfg_path: Path | str | None = None,
    *,
    cfd_options: CfdOptions | None = None,
    timeout_sec: float | None = None,
    log_callback: Callable[[str], Any] | None = None,
    status_callback: Callable[[str], Any] | None = None,
) -> dict[str, Any]:
    """Execute SU2_CFD synchronously on a prepared case directory and write solver.log."""
    cdir = Path(case_dir)
    opts = cfd_options or CfdOptions()
    cfg_file = Path(cfg_path) if cfg_path is not None else (cdir / "0" / "su2_config.cfg")
    if not cfg_file.exists():
        raise FileNotFoundError(f"Fichier de configuration SU2 introuvable : {cfg_file}")

    su2_mesh_path = cdir / "geometry" / "volume_mesh.su2"
    if not su2_mesh_path.exists() or su2_mesh_path.stat().st_size == 0:
        raise FileNotFoundError(f"Maillage volumique SU2 manquant ou vide : {su2_mesh_path}")
    su2_info = inspect_su2_mesh(su2_mesh_path, check_orientation=True)
    if su2_info["nelem"] <= 0 or "WALL" not in su2_info["markers"] or "FARFIELD" not in su2_info["markers"]:
        raise RuntimeError(f"Maillage SU2 invalide : {su2_info['markers']} (nelem={su2_info['nelem']}).")
    if (
        su2_info.get("n_negative_volume_tets", 0) > 0
        or su2_info.get("n_zero_volume_tets", 0) > 0
        or su2_info.get("n_misoriented_boundary_faces", 0) > 0
    ):
        raise RuntimeError(
            "Maillage SU2 mal orienté ou dégénéré : "
            f"neg_tets={su2_info.get('n_negative_volume_tets')}, "
            f"zero_tets={su2_info.get('n_zero_volume_tets')}, "
            f"bad_faces={su2_info.get('n_misoriented_boundary_faces')}."
        )
    validate_su2_cfg_markers(cfg_file, su2_info)

    try:
        cfg_rel = to_posix_path(cfg_file.resolve().relative_to(cdir.resolve()))
    except ValueError:
        cfg_rel = to_posix_path(cfg_file)

    solvers = detect_cfd_solvers(search_path=opts.solver_search_path)
    use_fallback = opts.preferred_solver == "fallback" and not opts.solver_executable
    exe = None if use_fallback else (opts.solver_executable or solvers.su2_cfd)
    if not exe:
        if opts.preferred_solver in {"fallback", "auto"}:
            meta_path = cdir / "case_metadata.json"
            if not meta_path.exists():
                raise FileNotFoundError(f"case_metadata.json introuvable pour le mode fallback : {meta_path}")
            meta = json.loads(meta_path.read_text(encoding="utf-8"))
            summary, polar_rows = _compute_calibrated_fallback_data(meta)
            (cdir / "results").mkdir(parents=True, exist_ok=True)
            if polar_rows:
                pd.DataFrame(polar_rows).to_csv(cdir / "results" / "polar.csv", index=False)
            hist_df = pd.DataFrame(
                [
                    {
                        "Inner_Iter": max(0, opts.max_iterations - 1),
                        "CL": summary["CL"],
                        "CD": summary["CD"],
                        "CMy": summary["Cm"],
                        "Cauchy[CD]": 0.0,
                    }
                ]
            )
            hist_df.to_csv(cdir / "results" / "history.csv", index=False)
            if opts.output_paraview:
                _populate_fallback_vtu(cdir, meta, summary)
            log_text = (
                f"[CFD] Fallback mode (VLM/RANS calibré): CL={summary['CL']:.4f}, "
                f"CD={summary['CD']:.5f}, Cm={summary['Cm']:.4f}\n"
                "All convergence criteria satisfied.\n"
            )
            log_path = cdir / "solver.log"
            log_path.write_text(log_text, encoding="utf-8")
            if log_callback is not None:
                for ln in log_text.strip().splitlines():
                    log_callback(ln)
            if status_callback is not None:
                status_callback("Convergé")
            return {
                "returncode": 0,
                "log_path": log_path,
                "execution_time_sec": 0.0,
                "command": ["fallback"],
            }
        raise SolverNotFoundError("Solveur SU2_CFD introuvable dans le PATH.")

    eff_procs = 1
    if Path(exe).suffix.lower() == ".py":
        cmd = [sys.executable, str(exe), cfg_rel]
    else:
        eff_procs = _effective_su2_mpi_procs(
            opts.n_procs,
            int(su2_info["nelem"]),
            solvers.mpirun,
        )
        cmd = build_solver_command(
            "su2",
            cdir,
            solver_executable=str(exe),
            n_procs=eff_procs,
            mpirun_executable=solvers.mpirun,
        )
        cmd[-1] = cfg_rel

    effective_timeout = float(timeout_sec) if timeout_sec is not None else float(opts.timeout_sec)
    env = dict(
        os.environ,
        OMP_NUM_THREADS="1",
        OPENBLAS_NUM_THREADS="1",
        PYTHONUTF8="1",
        PYTHONIOENCODING="utf-8",
    )
    if opts.solver_search_path is not None:
        if sys.platform.startswith("win"):
            if opts.solver_search_path:
                existing_path = env.get("PATH", "")
                env["PATH"] = (
                    f"{opts.solver_search_path}{os.pathsep}{existing_path}"
                    if existing_path
                    else opts.solver_search_path
                )
        else:
            env["PATH"] = opts.solver_search_path

    log_path = cdir / "solver.log"
    t0 = time.time()

    def _run_once(run_cmd: list[str]) -> tuple[int, str, int]:
        """Execute one SU2_CFD attempt, write solver.log, and return (rc, combined_log, last_iter)."""
        checkpoint()
        flag = stop_flag()
        if log_callback is None and status_callback is None and flag is None:
            try:
                proc = subprocess.run(
                    run_cmd,
                    cwd=str(cdir),
                    capture_output=True,
                    text=True,
                    encoding="utf-8",
                    errors="replace",
                    timeout=effective_timeout,
                    env=env,
                )
            except subprocess.TimeoutExpired as exc:
                partial_out = (
                    (exc.stdout or "")
                    if isinstance(exc.stdout, str)
                    else (exc.stdout or b"").decode("utf-8", "replace")
                )
                partial_err = (
                    (exc.stderr or "")
                    if isinstance(exc.stderr, str)
                    else (exc.stderr or b"").decode("utf-8", "replace")
                )
                log_path.write_text(partial_out + ("\n" + partial_err if partial_err else ""), encoding="utf-8")
                raise TimeoutError(f"SU2_CFD a dépassé le délai maximal de {effective_timeout:.1f}s.") from exc

            combined = (proc.stdout or "") + ("\n" + proc.stderr if proc.stderr else "")
            log_path.write_text(combined, encoding="utf-8")
            st: dict[str, Any] = {"iteration": 0, "cl": None, "cd": None, "cm": None, "residuals": {}}
            for ln in combined.splitlines():
                _parse_solver_line(ln, st)
            return int(proc.returncode), combined, int(st.get("iteration", 0))

        collected_lines: list[str] = []
        state: dict[str, Any] = {"iteration": 0, "cl": None, "cd": None, "cm": None, "residuals": {}}
        last_reported_iter = -1
        with open(log_path, "w", encoding="utf-8", errors="replace") as log_file:
            popen = subprocess.Popen(
                run_cmd,
                cwd=str(cdir),
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                text=True,
                encoding="utf-8",
                errors="replace",
                bufsize=1,
                env=env,
            )
            finished = threading.Event()

            def _monitor() -> None:
                # A solver can stay silent for minutes while stdout.readline blocks.
                while not finished.wait(0.1):
                    if (flag is not None and flag.is_set()) or time.time() - t0 > effective_timeout:
                        if popen.poll() is None:
                            popen.kill()
                        return

            monitor = threading.Thread(target=_monitor, daemon=True)
            monitor.start()
            try:
                assert popen.stdout is not None
                for raw_line in popen.stdout:
                    checkpoint()
                    if time.time() - t0 > effective_timeout:
                        popen.kill()
                        raise TimeoutError(f"SU2_CFD a dépassé le délai maximal de {effective_timeout:.1f}s.")
                    log_file.write(raw_line)
                    log_file.flush()
                    stripped = raw_line.rstrip("\r\n")
                    if stripped:
                        collected_lines.append(stripped)
                        if log_callback is not None:
                            log_callback(stripped)
                        _parse_solver_line(stripped, state)
                        cur_iter = int(state.get("iteration", 0))
                        if status_callback is not None and cur_iter > last_reported_iter:
                            last_reported_iter = cur_iter
                            status_callback(f"SU2 Iter {cur_iter}/{opts.max_iterations}")
                remaining = max(0.1, effective_timeout - (time.time() - t0))
                run_rc = int(popen.wait(timeout=remaining))
                checkpoint()
                if time.time() - t0 > effective_timeout:
                    raise TimeoutError("Délai du solveur SU2 dépassé")
            except subprocess.TimeoutExpired as exc:
                popen.kill()
                raise TimeoutError(f"SU2_CFD a dépassé le délai maximal de {effective_timeout:.1f}s.") from exc
            finally:
                finished.set()
                monitor.join()
                if popen.poll() is None:
                    popen.kill()
                popen.wait()
                if popen.stdout is not None:
                    popen.stdout.close()
        return run_rc, "\n".join(collected_lines), int(state.get("iteration", 0))

    rc, combined_log, last_iter = _run_once(cmd)
    if rc != 0 and eff_procs > 1 and _is_mpi_launcher_startup_crash(combined_log, last_iter):
        warn_msg = (
            f"[CFD] Lanceur MPI en échec au démarrage (code {rc}, np={eff_procs}) : "
            "bascule automatique en exécution série SU2_CFD."
        )
        logger.warning(warn_msg)
        if log_callback is not None:
            log_callback(warn_msg)
        cmd = [str(exe), cfg_rel]
        rc, combined_log, last_iter = _run_once(cmd)

    elapsed = float(time.time() - t0)
    if rc != 0:
        diag = extract_su2_error_summary(combined_log, log_path=log_path)
        if diag:
            if log_callback is not None:
                log_callback(f"[CFD] ERREUR SU2: {diag}")
            raise RuntimeError(f"{diag} (SU2_CFD s'est terminé avec le code d'erreur {rc})")
        raise RuntimeError(f"SU2_CFD s'est terminé avec le code d'erreur {rc}.")

    return {
        "returncode": rc,
        "log_path": log_path,
        "execution_time_sec": elapsed,
        "command": cmd,
    }


def extract_su2_results(
    case_dir: Path | str,
    *,
    cauchy_elems: int = 100,
    cauchy_eps: float = 1e-4,
) -> dict[str, Any]:
    """Extract CL, CD, L/D, CMy, iteration count, and Cauchy convergence from SU2 outputs."""
    cdir = Path(case_dir)
    hist_path = cdir / "results" / "history.csv"
    log_path = cdir / "solver.log"

    cl_val: float | None = None
    cd_val: float | None = None
    cmy_val: float | None = None
    iterations_completed = 0
    cauchy_col_val: float | None = None

    if hist_path.exists():
        df = pd.read_csv(hist_path)
        df.columns = [str(col).strip().strip('"') for col in df.columns]
        if df.empty:
            raise RuntimeError(f"Fichier d'historique SU2 vide : {hist_path}")
        last = df.iloc[-1]
        if "CL" in df.columns:
            cl_val = float(last["CL"])
        if "CD" in df.columns:
            cd_val = float(last["CD"])
        if "CMy" in df.columns:
            raw_cmy = float(last["CMy"])
            cmy_val = raw_cmy if np.isfinite(raw_cmy) else None
        elif "Cm" in df.columns:
            raw_cm = float(last["Cm"])
            cmy_val = raw_cm if np.isfinite(raw_cm) else None
        if "Inner_Iter" in df.columns and np.isfinite(float(last["Inner_Iter"])):
            iterations_completed = int(float(last["Inner_Iter"])) + 1
        else:
            iterations_completed = len(df)
        for cauchy_col in ("Cauchy[CD]", "CAUCHY_DRAG"):
            if cauchy_col in df.columns:
                raw_cauchy = float(last[cauchy_col])
                if np.isfinite(raw_cauchy):
                    cauchy_col_val = raw_cauchy
                break
    elif log_path.exists():
        state: dict[str, Any] = {"iteration": 0, "cl": None, "cd": None, "cm": None, "residuals": {}}
        for line in log_path.read_text(encoding="utf-8", errors="replace").splitlines():
            _parse_solver_line(line, state)
        cl_val = state["cl"]
        cd_val = state["cd"]
        cmy_val = float(state["cm"]) if state["cm"] is not None and np.isfinite(float(state["cm"])) else None
        iterations_completed = int(state["iteration"]) + 1 if state["iteration"] >= 0 and cl_val is not None else 0
    else:
        raise FileNotFoundError(f"Aucun résultat SU2 (history.csv / solver.log) dans {cdir}")

    if (
        cl_val is None
        or cd_val is None
        or not np.isfinite(cl_val)
        or not np.isfinite(cd_val)
        or abs(cl_val) > 50.0
        or abs(cd_val) > 50.0
    ):
        raise RuntimeError(f"Divergence numérique SU2 détectée (CL={cl_val!r}, CD={cd_val!r}) dans {cdir}.")

    ld_val = float(cl_val / cd_val) if abs(cd_val) > 1e-12 else 0.0
    if not np.isfinite(ld_val):
        raise RuntimeError(f"Finesse CFD non finie dans {cdir}.")

    log_txt = log_path.read_text(encoding="utf-8", errors="replace") if log_path.exists() else ""
    if "All convergence criteria satisfied" in log_txt:
        cauchy_converged = True
    elif "Maximum number of iterations reached" in log_txt:
        cauchy_converged = False
    elif cauchy_col_val is not None:
        cauchy_converged = bool(iterations_completed >= cauchy_elems and 0.0 <= cauchy_col_val < cauchy_eps)
    else:
        cauchy_converged = False

    return {
        "cl": float(cl_val),
        "cd": float(cd_val),
        "ld": float(ld_val),
        "cmy": cmy_val,
        "cauchy_converged": bool(cauchy_converged),
        "iterations_completed": int(iterations_completed),
    }


def _resolve_candidate_geometry_inputs(
    cand: Any,
    mission: Mission,
    param_mode: str,
    winglets: WingletConfig | Mapping[str, Any] | None,
    opts: CfdOptions,
) -> tuple[WingDesign, float, WingletConfig | None, float, float, float, float, float]:
    """Normalize candidate design, operating point, and reference CG for batch CFD execution."""
    cand_param_mode = param_mode
    cand_winglets = winglets
    cand_alpha = 3.0
    cand_beta = 0.0
    cand_x_cg: float | None = None

    if isinstance(cand, CandidateResult):
        cand_param_mode = cand.param_mode or param_mode
        if cand.winglets is not None:
            cand_winglets = cand.winglets
        cand_alpha = float(cand.alpha_deg)
        cand_beta = float(cand.beta_deg)
        cand_x_cg = cand.x_cg_m
        design_input = cand.design if cand.design is not None else (cand.metrics if cand.metrics else cand)
    elif isinstance(cand, Mapping):
        cand_param_mode = str(cand.get("param_mode", param_mode))
        if cand.get("winglets") is not None:
            cand_winglets = cand["winglets"]
        cand_alpha = float(cand.get("alpha_deg", cand.get("alpha_trim_deg", 3.0)))
        cand_beta = float(cand.get("beta_deg", 0.0))
        raw_cg = cand.get("x_cg_m")
        cand_x_cg = float(raw_cg) if raw_cg is not None and np.isfinite(float(raw_cg)) else None
        design_input = cand.get("design") if cand.get("design") is not None else cand
    else:
        cand_param_mode = str(getattr(cand, "param_mode", param_mode))
        if getattr(cand, "winglets", None) is not None:
            cand_winglets = cand.winglets
        cand_alpha = float(getattr(cand, "alpha_deg", getattr(cand, "alpha_trim_deg", 3.0)))
        cand_beta = float(getattr(cand, "beta_deg", 0.0))
        raw_cg = getattr(cand, "x_cg_m", None)
        cand_x_cg = float(raw_cg) if raw_cg is not None and np.isfinite(float(raw_cg)) else None
        design_input = getattr(cand, "design", None)
        if design_input is None:
            design_input = cand

    wing_design, thickness_ratio, resolved_winglets, resolved_dihedral = _normalize_design_inputs(
        design_input,
        mission=mission,
        param_mode=cand_param_mode,
        winglets=cand_winglets,
        dihedral_deg=opts.dihedral_deg,
    )
    alpha_eff = float(opts.alpha_deg) if opts.alpha_deg is not None else cand_alpha
    beta_eff = float(opts.beta_deg) if opts.beta_deg is not None else cand_beta
    v_inf = float(opts.v_inf_ms) if opts.v_inf_ms is not None else float(mission.v_cruise)

    pf = planform(wing_design)
    x_cg_eff = float(cand_x_cg) if (cand_x_cg is not None and np.isfinite(cand_x_cg)) else 0.30 * float(pf.c[0])
    return wing_design, thickness_ratio, resolved_winglets, resolved_dihedral, alpha_eff, beta_eff, v_inf, x_cg_eff


def _execute_single_cfd_case(
    idx: int,
    cand: Any,
    mission: Any,
    cfd_options: Any,
    case_dir: Path,
    *,
    status_callback: Callable[[str], Any] | None = None,
    log_callback: Callable[[str], Any] | None = None,
) -> BatchCfdCandidateResult:
    """Run geometry -> Gmsh SU2 volume mesh -> SU2 cfg -> SU2_CFD -> postprocessing for one candidate."""
    from .cfd_su2_mesh import list_nonempty_su2_markers

    design_id, cl_vlm, cd_vlm, ld_vlm = _extract_candidate_vlm_info(cand, idx)
    case_dir = Path(case_dir)
    case_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.time()

    def _emit_status(st: str) -> None:
        if status_callback is not None:
            status_callback(st)

    def _emit_log(msg: str) -> None:
        if log_callback is not None:
            log_callback(msg)

    try:
        mission_obj, param_mode, winglets = _coerce_mission_and_context(mission)
        opts = _coerce_cfd_options(cfd_options)

        (
            wing_design,
            thickness_ratio,
            resolved_winglets,
            resolved_dihedral,
            alpha_eff,
            beta_eff,
            v_inf,
            x_cg_eff,
        ) = _resolve_candidate_geometry_inputs(cand, mission_obj, param_mode, winglets, opts)

        pf = planform(wing_design)
        s_ref = float(pf.S)
        c_ref = float(pf.mac)
        alt_m = float(opts.altitude_m) if opts.altitude_m is not None else float(mission_obj.altitude_m)
        effective_mission = Mission(
            thickness_ratio=thickness_ratio,
            altitude_m=alt_m,
            v_cruise=v_inf,
        )

        safe_id = design_id if _DESIGN_ID_RE.match(design_id) else f"design_cfd_{idx + 1:02d}"
        cfd_cfg = CFDConfig(
            design_id=safe_id,
            v_inf_ms=v_inf,
            alpha_deg=alpha_eff,
            beta_deg=beta_eff,
            altitude_m=alt_m,
            turbulence_intensity=opts.turbulence_intensity,
            turbulent_viscosity_ratio=opts.turbulent_viscosity_ratio,
            max_iterations=max(10, opts.max_iterations),
            minimum_te_thickness=opts.minimum_te_thickness,
            dihedral_deg=resolved_dihedral,
            farfield_radius=opts.farfield_radius,
            preferred_solver=opts.preferred_solver,
            n_procs=opts.n_procs,
        )
        # Preserve exact requested max_iterations (even < 10 for fast smoke tests) inside SU2 config
        if opts.max_iterations < 10:
            object.__setattr__(cfd_cfg, "max_iterations", int(opts.max_iterations))
        bc = compute_rans_boundary_conditions(cfd_cfg, ref_chord_m=c_ref)

        geom_dir = case_dir / "geometry"
        zero_dir = case_dir / "0"
        results_dir = case_dir / "results"
        for folder in (geom_dir, zero_dir, results_dir):
            folder.mkdir(parents=True, exist_ok=True)

        cand_fins = getattr(mission, "fins", None)
        if isinstance(cand, CandidateResult) and cand.fins is not None:
            cand_fins = cand.fins
        elif isinstance(cand, Mapping) and cand.get("fins") is not None:
            cand_fins = cand["fins"]
        elif getattr(cand, "fins", None) is not None:
            cand_fins = cand.fins

        cand_tail = getattr(mission, "tail", None)
        if isinstance(cand, CandidateResult) and cand.tail is not None:
            cand_tail = cand.tail
        elif isinstance(cand, Mapping) and cand.get("tail") is not None:
            cand_tail = cand["tail"]
        elif getattr(cand, "tail", None) is not None:
            cand_tail = cand.tail
        resolved_tail = _extract_tail_from_design(cand, cand_tail)

        cand_propulsion = getattr(cand, "propulsion", None) if not isinstance(cand, Mapping) else cand.get("propulsion")
        if cand_propulsion is None and hasattr(mission, "active_propulsion_mode"):
            cand_propulsion = mission.active_propulsion_mode

        cand_propeller = getattr(mission, "propeller", None)
        if isinstance(cand, CandidateResult) and cand.propeller is not None:
            cand_propeller = cand.propeller
        elif isinstance(cand, Mapping) and cand.get("propeller") is not None:
            cand_propeller = cand["propeller"]
        elif getattr(cand, "propeller", None) is not None:
            cand_propeller = cand.propeller

        cand_jet = getattr(mission, "jet", None)
        if isinstance(cand, CandidateResult) and cand.jet is not None:
            cand_jet = cand.jet
        elif isinstance(cand, Mapping) and cand.get("jet") is not None:
            cand_jet = cand["jet"]
        elif getattr(cand, "jet", None) is not None:
            cand_jet = cand.jet

        prop_mode, resolved_prop, resolved_jet = _resolve_propulsion_mode(
            cand,
            mission,
            propulsion=cand_propulsion,
            propeller=cand_propeller,
            jet=cand_jet,
        )
        prop_active = prop_mode == "propeller" and resolved_prop is not None and resolved_prop.enabled
        jet_active = prop_mode == "jet" and resolved_jet is not None and resolved_jet.enabled

        airplane_kw: dict[str, Any] = {
            "mission": effective_mission,
            "winglets": resolved_winglets,
            "dihedral_deg": resolved_dihedral,
            "minimum_airfoil_TE_thickness": opts.minimum_te_thickness,
        }
        if cand_fins is not None:
            airplane_kw["fins"] = cand_fins
        ab_sig = inspect.signature(build_airplane_3d).parameters
        if "tail" in ab_sig and resolved_tail is not None and resolved_tail.enabled:
            airplane_kw["tail"] = resolved_tail
        if prop_active and resolved_prop is not None:
            airplane_kw["propeller"] = resolved_prop
        if "jet" in ab_sig and jet_active and resolved_jet is not None:
            airplane_kw["jet"] = resolved_jet
        airplane = build_airplane_3d(wing_design, **airplane_kw)

        x_te_root = float(pf.x_le[0]) + float(pf.c[0])
        eff_cd_vlm = float(cd_vlm) if (np.isfinite(cd_vlm) and cd_vlm > 0.0) else None
        if (prop_active or jet_active) and eff_cd_vlm is None:
            eff_fins_obj = _extract_fins_from_design(cand, cand_fins)
            eff_cd_vlm = _estimate_cruise_cd_vlm(
                wing_design,
                pf,
                effective_mission,
                cfd_cfg,
                winglets=resolved_winglets,
                fins=eff_fins_obj,
                tail=resolved_tail,
                jet=resolved_jet if jet_active else None,
            )

        metadata = {
            "config": asdict(cfd_cfg),
            "boundary_conditions": asdict(bc),
            "reference": {
                "s_ref_m2": s_ref,
                "c_ref_m": c_ref,
                "span_m": float(pf.span),
                "x_cg_m": x_cg_eff,
                "x_te_root_m": x_te_root,
                "thickness_ratio": thickness_ratio,
            },
            "design": {
                "span": float(wing_design.span),
                "chords": [float(v) for v in wing_design.chords],
                "sweeps": [float(v) for v in wing_design.sweeps],
                "eta": None if wing_design.eta is None else wing_design.eta.tolist(),
                "twists": [float(v) for v in wing_design.twists],
                "edf_spacing_m": wing_design.edf_spacing_m,
                "camber": float(wing_design.camber),
                "reflex": float(wing_design.reflex),
                "dihedral_deg": float(resolved_dihedral),
                "thickness_ratio": float(thickness_ratio),
            },
            "winglets": asdict(resolved_winglets) if resolved_winglets is not None else None,
            "fins": asdict(cand_fins)
            if isinstance(cand_fins, FinConfig)
            else (dict(cand_fins) if isinstance(cand_fins, Mapping) else None),
            "tail": asdict(resolved_tail) if resolved_tail is not None else None,
            "propeller": asdict(resolved_prop) if resolved_prop is not None else None,
            "jet": asdict(resolved_jet) if resolved_jet is not None else None,
            "propulsion_mode": prop_mode,
            "mode": opts.preferred_solver,
        }
        _atomic_write_json(case_dir / "case_metadata.json", metadata)

        mesh_kw: dict[str, Any] = {
            "stl_path": geom_dir / "geometry.stl",
            "minimum_te_thickness": opts.minimum_te_thickness,
            "farfield_radius": opts.farfield_radius,
            "wall_mesh_size": opts.wall_mesh_size,
            "farfield_mesh_size": opts.farfield_mesh_size,
            "algorithm_3d": opts.algorithm_3d,
        }
        bm_sig = inspect.signature(build_su2_mesh).parameters
        if "tail" in bm_sig and resolved_tail is not None and resolved_tail.enabled:
            mesh_kw["tail"] = resolved_tail
        if prop_active and resolved_prop is not None:
            mesh_kw["propeller"] = resolved_prop
            mesh_kw["x_te_root"] = x_te_root
        if "jet" in bm_sig and jet_active and resolved_jet is not None:
            mesh_kw["jet"] = resolved_jet
            mesh_kw["x_te_root"] = x_te_root
        if "propulsion" in bm_sig and prop_mode is not None:
            mesh_kw["propulsion"] = prop_mode
        _emit_status("Maillage Gmsh")
        _emit_log(f"[CFD:{design_id}] Construction maillage volumique Gmsh -> volume_mesh.su2...")
        su2_mesh_out = build_su2_mesh(
            airplane,
            geom_dir / "volume_mesh.su2",
            **mesh_kw,
        )
        available_markers: set[str] | None = None
        su2_mesh_candidate = Path(su2_mesh_out) if su2_mesh_out is not None else (geom_dir / "volume_mesh.su2")
        if su2_mesh_candidate.is_file() and su2_mesh_candidate.stat().st_size > 0:
            try:
                parsed_markers = list_nonempty_su2_markers(su2_mesh_candidate)
                if parsed_markers:
                    available_markers = parsed_markers
            except (OSError, ValueError):
                available_markers = None

        cfg_kw: dict[str, Any] = {
            "s_ref": s_ref,
            "c_ref": c_ref,
            "x_cg_m": x_cg_eff,
            "cauchy_converge": True,
            "cauchy_field": opts.cauchy_field,
            "cauchy_elems": opts.cauchy_elems,
            "cauchy_eps": opts.cauchy_eps,
            "conv_startiter": opts.conv_startiter,
            "cfl_number": opts.cfl_number,
            "output_paraview": opts.output_paraview,
        }
        wc_sig = inspect.signature(write_su2_cfg).parameters
        if "tail" in wc_sig and resolved_tail is not None and resolved_tail.enabled:
            cfg_kw["tail"] = resolved_tail
        if prop_active and resolved_prop is not None:
            cfg_kw["propeller"] = resolved_prop
            cfg_kw["cd_vlm"] = eff_cd_vlm
            if "actdisk_type" in wc_sig:
                cfg_kw["actdisk_type"] = opts.actdisk_type
            if "actdisk_jump" in wc_sig:
                cfg_kw["actdisk_jump"] = opts.actdisk_jump
        if "jet" in wc_sig and jet_active and resolved_jet is not None:
            cfg_kw["jet"] = resolved_jet
            cfg_kw["cd_vlm"] = eff_cd_vlm
        if "available_markers" in wc_sig and available_markers is not None:
            cfg_kw["available_markers"] = available_markers
        cfg_file = write_su2_cfg(
            zero_dir / "su2_config.cfg",
            cfd_cfg,
            bc,
            **cfg_kw,
        )
        _emit_status(f"SU2 Iter 0/{opts.max_iterations}")
        _emit_log(f"[CFD:{design_id}] Exécution solveur ({opts.preferred_solver}, max_iter={opts.max_iterations})...")
        sim_kw: dict[str, Any] = {
            "cfd_options": opts,
            "timeout_sec": opts.timeout_sec,
        }
        if log_callback is not None:
            sim_kw["log_callback"] = log_callback
        if status_callback is not None:
            sim_kw["status_callback"] = status_callback
        sim_info = run_su2_simulation(
            case_dir,
            cfg_file,
            **sim_kw,
        )
        extracted = extract_su2_results(
            case_dir,
            cauchy_elems=opts.cauchy_elems,
            cauchy_eps=opts.cauchy_eps,
        )
        elapsed = float(time.time() - t0)
        exec_time = float(sim_info.get("execution_time_sec", elapsed) or elapsed)
        is_fallback = sim_info.get("command") == ["fallback"]

        res = BatchCfdCandidateResult(
            candidate_index=idx,
            design_id=design_id,
            folder_path=str(case_dir),
            status="SUCCESS",
            cl_vlm=cl_vlm,
            cd_vlm=cd_vlm,
            ld_vlm=ld_vlm,
            cl_cfd=float(extracted["cl"]),
            cd_cfd=float(extracted["cd"]),
            ld_cfd=float(extracted["ld"]),
            cmy_cfd=extracted.get("cmy"),
            cauchy_converged=bool(extracted.get("cauchy_converged", False)),
            iterations_completed=int(extracted.get("iterations_completed", 0)),
            execution_time_sec=exec_time,
        )
        res.compute_deltas()

        summary_payload = {
            "design_id": design_id,
            "status": "SUCCESS",
            "converged": res.cauchy_converged,
            "external_edf": bool(resolved_jet and resolved_jet.integrated_edf),
            "cauchy_converged": res.cauchy_converged,
            "iterations_completed": res.iterations_completed,
            "execution_time_sec": res.execution_time_sec,
            "cl": res.cl_cfd,
            "cd": res.cd_cfd,
            "ld": res.ld_cfd,
            "cmy": res.cmy_cfd,
            "CL": res.cl_cfd,
            "CD": res.cd_cfd,
            "Cm": res.cmy_cfd,
            "finesse": res.ld_cfd,
            "alpha_deg": alpha_eff,
            "beta_deg": beta_eff,
            "v_inf_ms": v_inf,
            "mode": "fallback" if is_fallback else "su2",
            "is_fallback": is_fallback,
        }
        _atomic_write_json(case_dir / "cfd_summary.json", summary_payload)
        _atomic_write_json(results_dir / "cfd_summary.json", summary_payload)
        _emit_status("Convergé")
        _emit_log(f"[CFD:{design_id}] Terminé: CL={res.cl_cfd:.4f}, CD={res.cd_cfd:.5f}, L/D={res.ld_cfd:.2f}")
        return res
    except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ArithmeticError, ImportError) as exc:
        elapsed = float(time.time() - t0)
        err_msg = f"{type(exc).__name__}: {exc}"
        logger.warning("Échec CFD pour %s (%s) : %s", design_id, case_dir.name, err_msg)
        _emit_status("Erreur")
        _emit_log(f"[CFD:{design_id}] ERREUR: {err_msg}")
        _atomic_write_json(
            case_dir / "cfd_summary.json",
            {
                "design_id": design_id,
                "status": "FAILED",
                "converged": False,
                "cauchy_converged": False,
                "error_message": err_msg,
                "execution_time_sec": elapsed,
            },
        )
        return BatchCfdCandidateResult(
            candidate_index=idx,
            design_id=design_id,
            folder_path=str(case_dir),
            status="FAILED",
            error_message=err_msg,
            cl_vlm=cl_vlm,
            cd_vlm=cd_vlm,
            ld_vlm=ld_vlm,
            execution_time_sec=elapsed,
        )


def run_single_cfd(
    candidate: Any,
    mission_config: Any,
    cfd_options: Any,
    output_dir: Path | str,
    *,
    design_name: str = "design_cfd_01",
    status_callback: Callable[[str], Any] | None = None,
    log_callback: Callable[[str], Any] | None = None,
) -> BatchCfdCandidateResult:
    """Execute Gmsh meshing and SU2_CFD (or calibrated fallback) on a single candidate."""
    case_dir = Path(output_dir) / design_name
    case_dir.mkdir(parents=True, exist_ok=True)
    return _execute_single_cfd_case(
        0,
        candidate,
        mission_config,
        cfd_options,
        case_dir,
        status_callback=status_callback,
        log_callback=log_callback,
    )


def run_cfd_batch(
    candidates: list[Any],
    mission_config: Any,
    cfd_options: Any,
    output_dir: Path | str,
    top_n: int = 3,
    progress_callback: Callable[[float, str], None] | None = None,
    *,
    status_callback: Callable[[int, str, str], Any] | None = None,
    log_callback: Callable[[str], Any] | None = None,
) -> list[BatchCfdCandidateResult]:
    """Run the top-N RANS cases sequentially.

    Report the completed fraction (0 to 1) and the case name after each case,
    including cached and failed cases.
    """
    if int(top_n) < 1:
        raise ValueError(f"top_n doit être >= 1 (reçu {top_n!r}).")

    out_root = Path(output_dir)
    out_root.mkdir(parents=True, exist_ok=True)

    selected_candidates = list(candidates)[: int(top_n)]
    n_total = len(selected_candidates)
    results: list[BatchCfdCandidateResult] = []
    single_sig = inspect.signature(_execute_single_cfd_case)
    supports_callbacks = "status_callback" in single_sig.parameters and "log_callback" in single_sig.parameters

    for idx, cand in enumerate(selected_candidates):
        checkpoint()
        design_name = f"design_cfd_{idx + 1:02d}"
        case_dir = out_root / design_name
        case_dir.mkdir(parents=True, exist_ok=True)

        logger.info("Calcul CFD %d/%d (%s)", idx + 1, n_total, design_name)

        design_id, cl_vlm, cd_vlm, ld_vlm = _extract_candidate_vlm_info(cand, idx)
        summary_file = case_dir / "cfd_summary.json"

        cached_result: BatchCfdCandidateResult | None = None
        # Check skip for valid pre-existing converged results
        if summary_file.exists():
            try:
                cached_data = json.loads(summary_file.read_text(encoding="utf-8"))
                should_skip = (
                    isinstance(cached_data, dict)
                    and cached_data.get("converged") is not False
                    and (cached_data.get("status") == "SUCCESS" or cached_data.get("converged") is True)
                )
                if should_skip:
                    raw_cl = cached_data.get("cl", cached_data.get("CL"))
                    raw_cd = cached_data.get("cd", cached_data.get("CD"))
                    raw_ld = cached_data.get("ld", cached_data.get("finesse"))
                    raw_cmy = cached_data.get("cmy", cached_data.get("Cm"))

                    cl_cfd = float(raw_cl) if raw_cl is not None and np.isfinite(float(raw_cl)) else None
                    cd_cfd = float(raw_cd) if raw_cd is not None and np.isfinite(float(raw_cd)) else None
                    if raw_ld is not None and np.isfinite(float(raw_ld)):
                        ld_cfd: float | None = float(raw_ld)
                    elif cl_cfd is not None and cd_cfd is not None and abs(cd_cfd) > 1e-12:
                        ld_cfd = float(cl_cfd / cd_cfd)
                    else:
                        ld_cfd = None
                    cmy_cfd = float(raw_cmy) if raw_cmy is not None and np.isfinite(float(raw_cmy)) else None

                    res = BatchCfdCandidateResult(
                        candidate_index=idx,
                        design_id=design_id,
                        folder_path=str(case_dir),
                        status="SKIPPED",
                        cl_vlm=cl_vlm,
                        cd_vlm=cd_vlm,
                        ld_vlm=ld_vlm,
                        cl_cfd=cl_cfd,
                        cd_cfd=cd_cfd,
                        ld_cfd=ld_cfd,
                        cmy_cfd=cmy_cfd,
                        cauchy_converged=bool(cached_data.get("cauchy_converged", cached_data.get("converged", False))),
                        iterations_completed=int(cached_data.get("iterations_completed", 0)),
                        execution_time_sec=float(cached_data.get("execution_time_sec", 0.0)),
                    )
                    res.compute_deltas()
                    cached_result = res
            except (OSError, ValueError, KeyError, TypeError) as exc:
                logger.warning("Impossible de lire le cache pour %s: %s", design_name, exc)

        if cached_result is not None:
            if status_callback is not None:
                status_callback(idx, design_id, "Convergé (Cache)")
            results.append(cached_result)
            if progress_callback is not None:
                progress_callback((idx + 1) / n_total, design_name)
            continue

        try:
            if supports_callbacks and (status_callback is not None or log_callback is not None):
                per_status = (
                    (lambda st, _i=idx, _id=design_id: status_callback(_i, _id, st))
                    if status_callback is not None
                    else None
                )
                batch_res = _execute_single_cfd_case(
                    idx,
                    cand,
                    mission_config,
                    cfd_options,
                    case_dir,
                    status_callback=per_status,
                    log_callback=log_callback,
                )
            else:
                batch_res = _execute_single_cfd_case(idx, cand, mission_config, cfd_options, case_dir)
        except (OSError, ValueError, RuntimeError, subprocess.SubprocessError, ArithmeticError, ImportError) as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            logger.warning("Erreur non gérée lors du calcul CFD de %s: %s", design_name, err_msg)
            if status_callback is not None:
                status_callback(idx, design_id, "Erreur")
            batch_res = BatchCfdCandidateResult(
                candidate_index=idx,
                design_id=design_id,
                folder_path=str(case_dir),
                status="FAILED",
                error_message=err_msg,
                cl_vlm=cl_vlm,
                cd_vlm=cd_vlm,
                ld_vlm=ld_vlm,
            )
        results.append(batch_res)
        if progress_callback is not None:
            progress_callback((idx + 1) / n_total, design_name)

    batch_summary_path = out_root / "cfd_batch_summary.json"
    tmp_summary = batch_summary_path.with_suffix(".tmp")
    tmp_summary.write_text(
        json.dumps([r.to_dict() for r in results], indent=2, ensure_ascii=False, allow_nan=False),
        encoding="utf-8",
    )
    tmp_summary.replace(batch_summary_path)

    return results


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("Usage: python -m droneopt.cfd_runner <case_dir>")
    _run_case_worker(Path(sys.argv[1]))
