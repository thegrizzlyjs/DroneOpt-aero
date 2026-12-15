"""Unit tests for multi-OS CFD/GPU portability, CPU core allocation, and Path normalization."""

from __future__ import annotations

import ast
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import pytest

from droneopt.cfd_runner import (
    CFDConfig,
    _atomic_write_json,
    _is_pid_alive,
    _popen_detached_kwargs,
    _resolve_solver_mode,
    allocate_cfd_cpu_cores,
    build_solver_command,
    detect_cfd_solvers,
    normalize_host_path,
    to_docker_mount_path,
    to_posix_path,
    to_wsl_path,
)
from droneopt.geometry_3d import select_render_backend
from droneopt.service import get_runtime_environment_summary


def test_detect_cfd_solvers_and_commands_across_os_and_containers():
    """detect_cfd_solvers and build_solver_command handle macOS SU2, Windows SU2, WSL2, Docker, and fallback."""
    # 1) macOS native SU2 + mpirun
    mac_bins = {"SU2_CFD": "/opt/homebrew/bin/SU2_CFD", "mpirun": "/opt/homebrew/bin/mpirun"}
    mac_avail = detect_cfd_solvers(
        platform_name="darwin",
        which_fn=lambda name, **_kw: mac_bins.get(name),
    )
    assert mac_avail.preferred_solver == "su2"
    assert mac_avail.has_native_solver is True
    cmd_mac = build_solver_command(
        "su2",
        Path("/tmp/cfd_cases/wing_01"),
        solver_executable=mac_avail.su2_cfd,
        n_procs=4,
        platform_name="darwin",
        mpirun_executable=mac_avail.mpirun,
    )
    assert cmd_mac == ["/opt/homebrew/bin/mpirun", "-np", "4", "/opt/homebrew/bin/SU2_CFD", "0/su2_config.cfg"]

    # 2) Windows native SU2_CFD.exe
    win_bins = {"SU2_CFD.exe": r"C:\Program Files\SU2\SU2_CFD.exe"}
    win_avail = detect_cfd_solvers(
        platform_name="win32",
        which_fn=lambda name, **_kw: win_bins.get(name),
    )
    assert win_avail.preferred_solver == "su2"
    cmd_win = build_solver_command(
        "su2",
        r"C:\Users\pilot\cfd_cases\wing_01",
        solver_executable=win_avail.su2_cfd,
        n_procs=1,
        platform_name="win32",
    )
    assert cmd_win == [r"C:\Program Files\SU2\SU2_CFD.exe", "0/su2_config.cfg"]

    # 3) Windows WSL2 OpenFOAM fallback when native SU2/OpenFOAM are absent
    wsl_bins = {"wsl.exe": r"C:\Windows\System32\wsl.exe"}
    wsl_avail = detect_cfd_solvers(
        platform_name="win32",
        which_fn=lambda name, **_kw: wsl_bins.get(name),
        wsl_probe=lambda _bin: True,
    )
    assert wsl_avail.preferred_solver == "openfoam_wsl"
    mode_wsl, exe_wsl = _resolve_solver_mode("auto", wsl_avail)
    assert mode_wsl == "openfoam_wsl"
    assert exe_wsl == r"C:\Windows\System32\wsl.exe"
    cmd_wsl = build_solver_command(
        "openfoam_wsl",
        r"D:\Aero\cfd_cases\wing_01",
        solver_executable=exe_wsl,
        n_procs=4,
    )
    assert cmd_wsl[0] == r"C:\Windows\System32\wsl.exe"
    assert "/mnt/d/Aero/cfd_cases/wing_01" in cmd_wsl[-1]
    assert "mpirun -np 4 simpleFoam -parallel" in cmd_wsl[-1]

    # 4) Docker OpenFOAM container backend
    docker_bins = {"docker": "/usr/local/bin/docker"}
    docker_avail = detect_cfd_solvers(
        platform_name="linux",
        which_fn=lambda name, **_kw: docker_bins.get(name),
        docker_probe=lambda _bin: True,
    )
    assert docker_avail.preferred_solver == "openfoam_docker"
    cmd_docker = build_solver_command(
        "openfoam_docker",
        "/var/tmp/cfd_cases/wing_01",
        solver_executable="/usr/local/bin/docker",
        n_procs=1,
    )
    assert cmd_docker[:4] == ["/usr/local/bin/docker", "run", "--rm", "-v"]
    assert cmd_docker[4].endswith(":/case")
    assert "simpleFoam" in cmd_docker[-1]

    # 5) No solver at all -> fallback
    none_avail = detect_cfd_solvers(
        platform_name="linux",
        which_fn=lambda _name, **_kw: None,
    )
    assert none_avail.preferred_solver == "fallback"
    assert none_avail.has_native_solver is False


def test_dynamic_cpu_core_allocation_preserves_ui_headroom():
    """allocate_cfd_cpu_cores leaves CPU headroom for the interface across core counts."""
    assert allocate_cfd_cpu_cores(0, cpu_count=1) == 1
    assert allocate_cfd_cpu_cores(0, cpu_count=2) == 1
    assert allocate_cfd_cpu_cores(0, cpu_count=4) == 3
    assert allocate_cfd_cpu_cores(0, cpu_count=8) == 6
    assert allocate_cfd_cpu_cores(0, cpu_count=16) == 14

    # Explicit request is capped at total - 1 when total > 1
    assert allocate_cfd_cpu_cores(16, cpu_count=8) == 7
    assert allocate_cfd_cpu_cores(4, cpu_count=8) == 4
    assert allocate_cfd_cpu_cores(0, cpu_count=16, max_cores=6) == 6

    cfg = CFDConfig(n_procs=0)
    assert cfg.effective_n_procs(cpu_count=8) == 6

    with pytest.raises(ValueError):
        allocate_cfd_cpu_cores(-1)
    with pytest.raises(ValueError):
        CFDConfig(n_procs=-1)


def test_render_backend_selects_gpu_or_headless_per_os():
    """select_render_backend picks RTX/Metal GPU in desktop mode and EGL/OSMesa/Xvfb on headless servers."""
    # Windows desktop with RTX 5080
    win_interactive = select_render_backend(
        interactive=True,
        force_off_screen=False,
        platform_name="win32",
        env={},
        nvidia_smi_output="NVIDIA GeForce RTX 5080",
    )
    assert win_interactive.mode == "gpu_interactive"
    assert win_interactive.off_screen is False
    assert win_interactive.hardware_accelerated is True
    assert win_interactive.gpu_name == "NVIDIA GeForce RTX 5080"
    assert "RTX 5080" in win_interactive.gpu_backend
    assert win_interactive.opengl_window == "vtkWin32OpenGLRenderWindow"

    win_offscreen = select_render_backend(
        interactive=False,
        force_off_screen=True,
        platform_name="win32",
        env={},
        nvidia_smi_output="NVIDIA GeForce RTX 5080",
    )
    assert win_offscreen.mode == "offscreen_gpu"
    assert win_offscreen.off_screen is True
    assert win_offscreen.hardware_accelerated is True

    # macOS Metal GPU
    mac_interactive = select_render_backend(
        interactive=True,
        force_off_screen=False,
        platform_name="darwin",
        env={},
    )
    assert mac_interactive.mode == "gpu_interactive"
    assert "Metal" in mac_interactive.gpu_backend
    assert mac_interactive.opengl_window == "vtkCocoaRenderWindow"

    mac_offscreen = select_render_backend(
        interactive=False,
        force_off_screen=True,
        platform_name="darwin",
        env={},
    )
    assert mac_offscreen.mode == "offscreen_gpu"
    assert mac_offscreen.off_screen is True

    # Headless Linux server: EGL -> OSMesa -> Xvfb priority
    linux_egl = select_render_backend(
        interactive=True,
        platform_name="linux",
        env={},
        find_library_fn=lambda lib: "/usr/lib/libEGL.so" if lib == "EGL" else None,
        which_fn=lambda _n: None,
        nvidia_smi_output="",
    )
    assert linux_egl.headless is True
    assert linux_egl.off_screen is True
    assert linux_egl.mode == "offscreen_egl"
    assert linux_egl.opengl_window == "vtkEGLRenderWindow"

    linux_osmesa = select_render_backend(
        interactive=True,
        platform_name="linux",
        env={},
        find_library_fn=lambda lib: "/usr/lib/libOSMesa.so" if lib == "OSMesa" else None,
        which_fn=lambda _n: None,
        nvidia_smi_output="",
    )
    assert linux_osmesa.mode == "offscreen_osmesa"
    assert linux_osmesa.opengl_window == "vtkOSOpenGLRenderWindow"
    assert linux_osmesa.hardware_accelerated is False

    linux_xvfb = select_render_backend(
        interactive=True,
        platform_name="linux",
        env={},
        find_library_fn=lambda _lib: None,
        which_fn=lambda bin_name: "/usr/bin/Xvfb" if bin_name == "Xvfb" else None,
        nvidia_smi_output="",
    )
    assert linux_xvfb.mode == "offscreen_xvfb"
    assert linux_xvfb.off_screen is True


def test_path_normalization_subprocess_flags_and_no_os_path_usage():
    """Path helpers convert Windows/POSIX paths cleanly and Bloc 5 modules avoid os.path."""
    assert isinstance(normalize_host_path("~/cfd_cases"), Path)
    assert to_posix_path(r"C:\Sandbox\Aero\wing\geometry.stl") == "C:/Sandbox/Aero/wing/geometry.stl"
    assert to_wsl_path(r"C:\Sandbox\Aero\wing") == "/mnt/c/Sandbox/Aero/wing"
    assert to_wsl_path("/tmp/cfd_cases/w1") == "/tmp/cfd_cases/w1"
    assert to_docker_mount_path(r"D:\Projects\OFPMOPS\cfd_cases\w1") == "D:/Projects/OFPMOPS/cfd_cases/w1"

    win_kw = _popen_detached_kwargs("win32")
    assert "creationflags" in win_kw
    posix_kw = _popen_detached_kwargs("darwin")
    assert posix_kw == {"start_new_session": True}

    # Verify AST of Bloc 5 modules uses pathlib.Path and never os.path
    root = Path(__file__).parents[1]
    for rel in (
        "droneopt/geometry_3d.py",
        "droneopt/cfd_runner.py",
        "droneopt/service.py",
        "droneopt/__main__.py",
        "run_desktop.py",
    ):
        src = (root / rel).read_text(encoding="utf-8")
        tree = ast.parse(src)
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                assert all(alias.name != "os.path" for alias in node.names), f"os.path import in {rel}"
            elif isinstance(node, ast.ImportFrom):
                assert node.module != "os.path", f"os.path from-import in {rel}"
            elif (
                isinstance(node, ast.Attribute)
                and isinstance(node.value, ast.Name)
                and node.value.id == "os"
                and node.attr == "path"
            ):
                raise AssertionError(f"os.path usage found in {rel}")

    summary = get_runtime_environment_summary()
    assert summary["recommended_cfd_cores"] >= 1
    assert summary["total_cpu_cores"] >= 1
    assert "mode" in summary["render_backend"]
    assert "preferred_solver" in summary["solvers"]


def test_is_pid_alive_and_atomic_write_json_permission_retry(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
):
    """_is_pid_alive validates live/invalid PIDs and _atomic_write_json retries transient PermissionError."""
    assert _is_pid_alive(os.getpid()) is True
    assert _is_pid_alive(0) is False
    assert _is_pid_alive(-1) is False

    target = tmp_path / "status.json"
    orig_replace = Path.replace
    attempts = {"count": 0}

    def flaky_replace(self: Path, dst: Path) -> Path:
        attempts["count"] += 1
        if attempts["count"] <= 2:
            raise PermissionError("simulated Windows sharing violation")
        return orig_replace(self, dst)

    monkeypatch.setattr(Path, "replace", flaky_replace)
    _atomic_write_json(target, {"status": "done", "ok": True})
    assert attempts["count"] == 3
    assert json.loads(target.read_text(encoding="utf-8")) == {"status": "done", "ok": True}
    assert list(tmp_path.glob(".*.tmp")) == []
