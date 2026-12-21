"""Orchestrateur spatial de Workspaces Studio et fenêtres détachables."""

from __future__ import annotations

import ctypes
import inspect
import json
import math
import os
import subprocess
import sys
import time
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

import pandas as pd
from PySide6.QtCore import QEvent, QObject, Qt, QThreadPool, QTimer, Signal
from PySide6.QtGui import QCloseEvent, QDragEnterEvent, QDropEvent, QMouseEvent, QPageSize, QPdfWriter, QTextDocument
from PySide6.QtWidgets import (
    QButtonGroup,
    QCheckBox,
    QComboBox,
    QDoubleSpinBox,
    QFileDialog,
    QFrame,
    QGroupBox,
    QHBoxLayout,
    QHeaderView,
    QLabel,
    QLineEdit,
    QMessageBox,
    QPlainTextEdit,
    QPushButton,
    QSizePolicy,
    QSlider,
    QSpinBox,
    QSplitter,
    QStackedWidget,
    QTableWidget,
    QTableWidgetItem,
    QVBoxLayout,
    QWidget,
)

from droneopt.cfd_runner import (
    BatchCfdCandidateResult,
    CfdOptions,
    extract_su2_error_summary,
)
from droneopt.config import JobConfig, decode, keys_for, planform
from droneopt.desktop.dialogs.solver_setup_dialog import SolverSetupDialog
from droneopt.desktop.editors.analytics_drawer import AnalyticsDrawer
from droneopt.desktop.editors.import_advanced_editor import FILE_FILTER, accept_sheet_drag
from droneopt.desktop.editors.outliner_editor import OutlinerEditor
from droneopt.desktop.editors.properties_editor import PropertiesEditor
from droneopt.desktop.editors.timeline_editor import (
    MODE_CFD_PARTICLES,
    MODE_EVOLUTION,
    TimelineEditor,
)
from droneopt.desktop.i18n import get_language, set_language, tr, translate_widget_tree
from droneopt.desktop.theme_studio import apply_studio_theme, studio_icon
from droneopt.desktop.viewport_3d import is_headless_qt
from droneopt.desktop.widgets.profile_selector_bar import ProfileSelectorBar
from droneopt.desktop.workers import WorkerRunnable
from droneopt.desktop.workspace_state import (
    DEFAULT_SHORTCUTS,
    MAX_RECENT_PROJECTS,
    WorkspaceState,
    default_workspace_state_path,
    load_workspace_state,
)
from droneopt.desktop.workspace_state import (
    save_workspace_state as persist_workspace_state,
)
from droneopt.io.datasheet_importer import import_datasheet
from droneopt.presets import CIVIL_PRESETS
from droneopt.resources import runtime_root
from droneopt.selection import rank_pareto_with_cfd
from droneopt.service import (
    DEFAULT_MIN_TE_THICKNESS,
    build_certification_report_markdown,
    build_fast_aircraft_preview_mesh,
    evaluate_design_with_polar,
    export_assembly_step,
    export_assembly_stl,
    export_standalone_cfd_package,
    list_completed_runs,
    load_run_analysis,
    parse_progress_metrics,
    read_history_csv,
    read_progress,
    read_run_log_tail,
    run_pareto_cfd_batch,
    run_single_design_cfd,
    select_cfd_result_file,
    validate_mesh,
)
from droneopt.solvers_manager import Probe

SHADING_MODES: tuple[str, ...] = ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics")
WORKSPACES: tuple[str, ...] = ("Modeling", "Optimization", "CFD Tunnel", "Export & Fab")

WORKSPACE_RATIOS: dict[str, tuple[float, float]] = {
    "Modeling": (0.70, 0.30),
    "Optimization": (0.45, 0.55),
    "CFD Tunnel": (0.88, 0.12),
    "Export & Fab": (0.60, 0.40),
}

_WORKSPACE_ALIASES: dict[str, str] = {
    "modeling": "Modeling",
    "conception": "Modeling",
    "optimization": "Optimization",
    "optimisation": "Optimization",
    "nsga-ii": "Optimization",
    "cfd tunnel": "CFD Tunnel",
    "cfd": "CFD Tunnel",
    "soufflerie": "CFD Tunnel",
    "export & fab": "Export & Fab",
    "export": "Export & Fab",
    "fabrication": "Export & Fab",
}


class _MacOSVMStats64(ctypes.Structure):
    """Mach ``vm_statistics64_data_t`` layout for live macOS RAM telemetry."""

    _fields_ = [
        ("free_count", ctypes.c_uint32),
        ("active_count", ctypes.c_uint32),
        ("inactive_count", ctypes.c_uint32),
        ("wire_count", ctypes.c_uint32),
        ("zero_fill_count", ctypes.c_uint64),
        ("reactivations", ctypes.c_uint64),
        ("pageins", ctypes.c_uint64),
        ("pageouts", ctypes.c_uint64),
        ("faults", ctypes.c_uint64),
        ("cow_faults", ctypes.c_uint64),
        ("lookups", ctypes.c_uint64),
        ("hits", ctypes.c_uint64),
        ("purges", ctypes.c_uint64),
        ("purgeable_count", ctypes.c_uint32),
        ("speculative_count", ctypes.c_uint32),
        ("decompressions", ctypes.c_uint64),
        ("compressions", ctypes.c_uint64),
        ("swapins", ctypes.c_uint64),
        ("swapouts", ctypes.c_uint64),
        ("compressor_page_count", ctypes.c_uint32),
        ("throttled_count", ctypes.c_uint32),
        ("external_page_count", ctypes.c_uint32),
        ("internal_page_count", ctypes.c_uint32),
        ("total_uncompressed_pages_in_compressor", ctypes.c_uint64),
    ]


class _MacOSTimeValue(ctypes.Structure):
    """Mach ``time_value_t`` sub-structure inside ``mach_task_basic_info``."""

    _fields_ = [
        ("seconds", ctypes.c_int32),
        ("microseconds", ctypes.c_int32),
    ]


class _MacOSTaskBasicInfo(ctypes.Structure):
    """Mach ``mach_task_basic_info_data_t`` layout for live process resident memory."""

    _fields_ = [
        ("virtual_size", ctypes.c_uint64),
        ("resident_size", ctypes.c_uint64),
        ("resident_size_max", ctypes.c_uint64),
        ("user_time", _MacOSTimeValue),
        ("system_time", _MacOSTimeValue),
        ("policy", ctypes.c_int32),
        ("suspend_count", ctypes.c_int32),
    ]


class _WinMemoryStatusEx(ctypes.Structure):
    """Win32 ``MEMORYSTATUSEX`` structure for live Windows RAM telemetry."""

    _fields_ = [
        ("dwLength", ctypes.c_uint32),
        ("dwMemoryLoad", ctypes.c_uint32),
        ("ullTotalPhys", ctypes.c_uint64),
        ("ullAvailPhys", ctypes.c_uint64),
        ("ullTotalPageFile", ctypes.c_uint64),
        ("ullAvailPageFile", ctypes.c_uint64),
        ("ullTotalVirtual", ctypes.c_uint64),
        ("ullAvailVirtual", ctypes.c_uint64),
        ("ullAvailExtendedVirtual", ctypes.c_uint64),
    ]


class _WinFileTime(ctypes.Structure):
    """Win32 ``FILETIME`` structure for ``GetSystemTimes`` CPU tick deltas."""

    _fields_ = [
        ("dwLowDateTime", ctypes.c_uint32),
        ("dwHighDateTime", ctypes.c_uint32),
    ]


class _MacOSProcBSDInfo(ctypes.Structure):
    """Mach/BSD ``proc_bsdinfo`` layout for parent-child process tree traversal."""

    _fields_ = [
        ("pbi_flags", ctypes.c_uint32),
        ("pbi_status", ctypes.c_uint32),
        ("pbi_xstatus", ctypes.c_uint32),
        ("pbi_pid", ctypes.c_uint32),
        ("pbi_ppid", ctypes.c_uint32),
        ("pbi_uid", ctypes.c_uint32),
        ("pbi_gid", ctypes.c_uint32),
        ("pbi_ruid", ctypes.c_uint32),
        ("pbi_rgid", ctypes.c_uint32),
        ("pbi_svuid", ctypes.c_uint32),
        ("pbi_svgid", ctypes.c_uint32),
        ("rfu_1", ctypes.c_uint32),
        ("pbi_comm", ctypes.c_char * 16),
        ("pbi_name", ctypes.c_char * 32),
        ("pbi_nfiles", ctypes.c_uint32),
        ("pbi_pgid", ctypes.c_uint32),
        ("pbi_pjobc", ctypes.c_uint32),
        ("e_tdev", ctypes.c_uint32),
        ("e_tpgid", ctypes.c_uint32),
        ("pbi_nice", ctypes.c_int32),
        ("pbi_start_tvsec", ctypes.c_uint64),
        ("pbi_start_tvusec", ctypes.c_uint64),
    ]


class _MacOSProcTaskInfo(ctypes.Structure):
    """Mach/BSD ``proc_taskinfo`` layout for per-process RSS and CPU time."""

    _fields_ = [
        ("pti_virtual_size", ctypes.c_uint64),
        ("pti_resident_size", ctypes.c_uint64),
        ("pti_total_user", ctypes.c_uint64),
        ("pti_total_system", ctypes.c_uint64),
        ("pti_threads_user", ctypes.c_uint64),
        ("pti_threads_system", ctypes.c_uint64),
        ("pti_policy", ctypes.c_int32),
        ("pti_faults", ctypes.c_int32),
        ("pti_pageins", ctypes.c_int32),
        ("pti_cow_faults", ctypes.c_int32),
        ("pti_messages_sent", ctypes.c_int32),
        ("pti_messages_received", ctypes.c_int32),
        ("pti_syscalls_mach", ctypes.c_int32),
        ("pti_syscalls_unix", ctypes.c_int32),
        ("pti_csw", ctypes.c_int32),
        ("pti_threadnum", ctypes.c_int32),
        ("pti_numrunning", ctypes.c_int32),
        ("pti_priority", ctypes.c_int32),
    ]


class _MacOSProcTaskAllInfo(ctypes.Structure):
    """Combined macOS ``proc_taskallinfo`` structure for ``PROC_PIDTASKALLINFO``."""

    _fields_ = [("pbsd", _MacOSProcBSDInfo), ("ptinfo", _MacOSProcTaskInfo)]


class _MacOSTimebaseInfo(ctypes.Structure):
    """Mach ``mach_timebase_info_data_t`` converting Mach ticks to nanoseconds."""

    _fields_ = [("numer", ctypes.c_uint32), ("denom", ctypes.c_uint32)]


class _WinProcessEntry32W(ctypes.Structure):
    """Win32 ``PROCESSENTRY32W`` for recursive parent/child enumeration."""

    _fields_ = [
        ("dwSize", ctypes.c_uint32),
        ("cntUsage", ctypes.c_uint32),
        ("th32ProcessID", ctypes.c_uint32),
        ("th32DefaultHeapID", ctypes.c_size_t),
        ("th32ModuleID", ctypes.c_uint32),
        ("cntThreads", ctypes.c_uint32),
        ("th32ParentProcessID", ctypes.c_uint32),
        ("pcPriClassBase", ctypes.c_long),
        ("dwFlags", ctypes.c_uint32),
        ("szExeFile", ctypes.c_wchar * 260),
    ]


class _WinProcessMemoryCounters(ctypes.Structure):
    """Win32 ``PROCESS_MEMORY_COUNTERS`` layout for per-process WorkingSetSize."""

    _fields_ = [
        ("cb", ctypes.c_uint32),
        ("PageFaultCount", ctypes.c_uint32),
        ("PeakWorkingSetSize", ctypes.c_size_t),
        ("WorkingSetSize", ctypes.c_size_t),
        ("QuotaPeakPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPagedPoolUsage", ctypes.c_size_t),
        ("QuotaPeakNonPagedPoolUsage", ctypes.c_size_t),
        ("QuotaNonPagedPoolUsage", ctypes.c_size_t),
        ("PagefileUsage", ctypes.c_size_t),
        ("PeakPagefileUsage", ctypes.c_size_t),
    ]


class SystemTelemetrySampler:
    """Non-blocking cross-platform CPU and RAM sampler covering system and full solver process tree."""

    def __init__(self) -> None:
        """Initialize delta counters, process-tree cache, and lazy OS library handles."""
        self._prev_cpu_ticks: tuple[int, int] | None = None
        self._prev_proc_cpu_s: dict[int, tuple[float, float]] = {}
        self._psutil_proc_cache: dict[tuple[int, float], Any] = {}
        self._psutil: Any = None
        self._psutil_checked: bool = False
        self._darwin_libc: Any = None
        self._darwin_checked: bool = False
        self._darwin_timebase_ns: float = 1.0
        # Prime initial delta counters non-blockingly so first timer tick has valid deltas
        self._prev_cpu_ticks = self._read_cpu_ticks()
        self._sample_process_tree()

    def _get_psutil(self) -> Any:
        """Return optional ``psutil`` module if installed, caching lookup."""
        if not self._psutil_checked:
            self._psutil_checked = True
            try:
                import psutil

                psutil.cpu_percent(interval=None)
                self._psutil = psutil
            except ImportError:
                self._psutil = None
        return self._psutil

    def _get_darwin_libc(self) -> Any:
        """Return cached macOS ``libSystem`` CDLL handle with Mach and libproc signatures configured."""
        if not self._darwin_checked:
            self._darwin_checked = True
            if sys.platform == "darwin":
                try:
                    libc = ctypes.CDLL("/usr/lib/libSystem.B.dylib")
                    libc.mach_host_self.restype = ctypes.c_uint32
                    libc.mach_task_self.restype = ctypes.c_uint32
                    libc.host_statistics.argtypes = [
                        ctypes.c_uint32,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                    ]
                    libc.host_statistics.restype = ctypes.c_int
                    libc.host_statistics64.argtypes = [
                        ctypes.c_uint32,
                        ctypes.c_int,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                    ]
                    libc.host_statistics64.restype = ctypes.c_int
                    libc.task_info.argtypes = [
                        ctypes.c_uint32,
                        ctypes.c_uint32,
                        ctypes.c_void_p,
                        ctypes.POINTER(ctypes.c_uint32),
                    ]
                    libc.task_info.restype = ctypes.c_int
                    libc.mach_timebase_info.argtypes = [ctypes.c_void_p]
                    libc.mach_timebase_info.restype = ctypes.c_int
                    libc.proc_listchildpids.argtypes = [
                        ctypes.c_int32,
                        ctypes.c_void_p,
                        ctypes.c_int32,
                    ]
                    libc.proc_listchildpids.restype = ctypes.c_int32
                    libc.proc_pidinfo.argtypes = [
                        ctypes.c_int32,
                        ctypes.c_int32,
                        ctypes.c_uint64,
                        ctypes.c_void_p,
                        ctypes.c_int32,
                    ]
                    libc.proc_pidinfo.restype = ctypes.c_int32
                    tb = _MacOSTimebaseInfo()
                    if libc.mach_timebase_info(ctypes.byref(tb)) == 0 and tb.denom > 0:
                        self._darwin_timebase_ns = float(tb.numer) / float(tb.denom)
                    self._darwin_libc = libc
                except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                    self._darwin_libc = None
        return self._darwin_libc

    def _compute_proc_tree_cpu_pct(
        self,
        samples: list[tuple[int, float, float | None]],
        now_wall: float,
    ) -> float:
        """Compute aggregate CPU% across process tree from cumulative (pid, cpu_s, start_epoch) samples."""
        total_pct = 0.0
        new_prev: dict[int, tuple[float, float]] = {}
        max_pct = 100.0 * max(1, int(os.cpu_count() or 1))
        now_epoch = time.time()
        for pid, cpu_s, start_epoch in samples:
            new_prev[pid] = (now_wall, cpu_s)
            prev = self._prev_proc_cpu_s.get(pid)
            if prev is not None:
                dt = now_wall - prev[0]
                if dt > 1e-4:
                    d_cpu = max(0.0, cpu_s - prev[1])
                    total_pct += min(max_pct, (d_cpu / dt) * 100.0)
            elif start_epoch is not None and pid != os.getpid():
                age_s = now_epoch - start_epoch
                if 0.05 <= age_s <= 10.0:
                    total_pct += min(max_pct, (max(0.0, cpu_s) / age_s) * 100.0)
        self._prev_proc_cpu_s = new_prev
        return float(total_pct)

    def _sample_process_tree_psutil(self, psutil_mod: Any) -> dict[str, Any] | None:
        """Measure Studio + recursive child processes via psutil without blocking."""
        try:
            root_pid = os.getpid()
            root = psutil_mod.Process(root_pid)
            procs = [root, *root.children(recursive=True)]
        except (psutil_mod.Error, OSError, AttributeError, ValueError):
            return None

        now_wall = time.monotonic()
        total_rss_bytes = 0
        root_rss_bytes = 0
        cpu_samples: list[tuple[int, float, float | None]] = []
        child_names: list[str] = []
        active_keys: set[tuple[int, float]] = set()

        for proc in procs:
            try:
                pid = int(proc.pid)
                ctime = float(proc.create_time())
                key = (pid, ctime)
                active_keys.add(key)
                cached = self._psutil_proc_cache.get(key)
                if cached is None:
                    cached = proc
                    self._psutil_proc_cache[key] = cached
                mem = cached.memory_info()
                rss = int(getattr(mem, "rss", 0))
                total_rss_bytes += rss
                if pid == root_pid:
                    root_rss_bytes = rss
                else:
                    child_names.append(str(cached.name() or pid))
                ctimes = cached.cpu_times()
                cpu_s = float(getattr(ctimes, "user", 0.0) + getattr(ctimes, "system", 0.0))
                cpu_samples.append((pid, cpu_s, ctime))
            except (psutil_mod.Error, OSError, AttributeError, ValueError):
                continue

        for dead_key in [k for k in self._psutil_proc_cache if k not in active_keys]:
            self._psutil_proc_cache.pop(dead_key, None)

        tree_cpu_pct = self._compute_proc_tree_cpu_pct(cpu_samples, now_wall)
        return {
            "proc_rss_gb": float(root_rss_bytes) / (1024.0**3),
            "tree_rss_gb": float(total_rss_bytes) / (1024.0**3),
            "tree_cpu_pct": tree_cpu_pct,
            "child_count": len(child_names),
            "child_names": child_names,
        }

    def _sample_process_tree_darwin(self) -> dict[str, Any] | None:
        """Measure Studio + recursive child processes on macOS via zero-subprocess libproc."""
        libc = self._get_darwin_libc()
        if libc is None:
            return None

        root_pid = os.getpid()
        seen: set[int] = {root_pid}
        queue: list[int] = [root_pid]
        tree_pids: list[int] = []

        while queue:
            cur_pid = queue.pop(0)
            tree_pids.append(cur_pid)
            cap = 128
            while True:
                buf = (ctypes.c_int32 * cap)()
                n_children = int(libc.proc_listchildpids(cur_pid, buf, ctypes.sizeof(buf)))
                if n_children <= 0:
                    break
                if n_children >= cap and cap < 4096:
                    cap *= 2
                    continue
                for idx in range(min(n_children, cap)):
                    ch_pid = int(buf[idx])
                    if ch_pid > 0 and ch_pid not in seen:
                        seen.add(ch_pid)
                        queue.append(ch_pid)
                break

        now_wall = time.monotonic()
        total_rss_bytes = 0
        root_rss_bytes = 0
        cpu_samples: list[tuple[int, float, float | None]] = []
        child_names: list[str] = []
        tb_scale_s = self._darwin_timebase_ns * 1e-9

        for pid in tree_pids:
            info = _MacOSProcTaskAllInfo()
            rc = int(libc.proc_pidinfo(pid, 2, 0, ctypes.byref(info), ctypes.sizeof(info)))
            if rc <= 0:
                continue
            rss = int(info.ptinfo.pti_resident_size)
            total_rss_bytes += rss
            if pid == root_pid:
                root_rss_bytes = rss
            else:
                raw_name = info.pbsd.pbi_name or info.pbsd.pbi_comm
                name = raw_name.decode("utf-8", errors="replace").split("\x00", 1)[0].strip()
                child_names.append(name or str(pid))
            cpu_s = float(info.ptinfo.pti_total_user + info.ptinfo.pti_total_system) * tb_scale_s
            start_ep = float(info.pbsd.pbi_start_tvsec) + float(info.pbsd.pbi_start_tvusec) * 1e-6
            cpu_samples.append((pid, cpu_s, start_ep if start_ep > 0.0 else None))

        if not cpu_samples:
            return None
        tree_cpu_pct = self._compute_proc_tree_cpu_pct(cpu_samples, now_wall)
        return {
            "proc_rss_gb": float(root_rss_bytes) / (1024.0**3),
            "tree_rss_gb": float(total_rss_bytes) / (1024.0**3),
            "tree_cpu_pct": tree_cpu_pct,
            "child_count": len(child_names),
            "child_names": child_names,
        }

    def _sample_process_tree_linux(self) -> dict[str, Any] | None:
        """Measure Studio + recursive child processes on Linux via ``/proc``."""
        if not sys.platform.startswith("linux"):
            return None
        proc_root = Path("/proc")
        if not proc_root.is_dir():
            return None
        try:
            page_size = int(os.sysconf("SC_PAGE_SIZE"))
            clk_tck = float(max(1, int(os.sysconf("SC_CLK_TCK"))))
        except (ValueError, OSError):
            return None

        children_by_ppid: dict[int, list[int]] = {}
        proc_stats: dict[int, tuple[str, float, int]] = {}
        for entry in proc_root.iterdir():
            if not entry.name.isdigit():
                continue
            pid = int(entry.name)
            try:
                stat_txt = (entry / "stat").read_text(encoding="ascii", errors="ignore")
                lp = stat_txt.find("(")
                rp = stat_txt.rfind(")")
                if lp < 0 or rp <= lp:
                    continue
                comm = stat_txt[lp + 1 : rp]
                rest = stat_txt[rp + 2 :].split()
                if len(rest) <= 21:
                    continue
                ppid = int(rest[1])
                utime = int(rest[11])
                stime = int(rest[12])
                rss_pages = int(rest[21])
                children_by_ppid.setdefault(ppid, []).append(pid)
                proc_stats[pid] = (comm, (utime + stime) / clk_tck, max(0, rss_pages) * page_size)
            except OSError:
                continue

        root_pid = os.getpid()
        if root_pid not in proc_stats:
            return None

        seen: set[int] = {root_pid}
        queue: list[int] = [root_pid]
        tree_pids: list[int] = []
        while queue:
            cur = queue.pop(0)
            tree_pids.append(cur)
            for ch in children_by_ppid.get(cur, ()):
                if ch not in seen:
                    seen.add(ch)
                    queue.append(ch)

        now_wall = time.monotonic()
        total_rss = 0
        root_rss = 0
        cpu_samples: list[tuple[int, float, float | None]] = []
        child_names: list[str] = []
        for pid in tree_pids:
            item = proc_stats.get(pid)
            if item is None:
                continue
            comm, cpu_s, rss_b = item
            total_rss += rss_b
            if pid == root_pid:
                root_rss = rss_b
            else:
                child_names.append(comm)
            cpu_samples.append((pid, cpu_s, None))

        return {
            "proc_rss_gb": float(root_rss) / (1024.0**3),
            "tree_rss_gb": float(total_rss) / (1024.0**3),
            "tree_cpu_pct": self._compute_proc_tree_cpu_pct(cpu_samples, now_wall),
            "child_count": len(child_names),
            "child_names": child_names,
        }

    def _sample_process_tree_win32(self) -> dict[str, Any] | None:
        """Measure Studio + recursive child processes on Windows via Win32 Toolhelp & PSAPI."""
        if sys.platform != "win32":
            return None
        try:
            kernel32 = ctypes.windll.kernel32
            snap = kernel32.CreateToolhelp32Snapshot(0x00000002, 0)
            if snap in (0, -1):
                return None
            children_by_ppid: dict[int, list[int]] = {}
            names_by_pid: dict[int, str] = {}
            try:
                entry = _WinProcessEntry32W()
                entry.dwSize = ctypes.sizeof(entry)
                ok = kernel32.Process32FirstW(snap, ctypes.byref(entry))
                while ok:
                    pid = int(entry.th32ProcessID)
                    ppid = int(entry.th32ParentProcessID)
                    children_by_ppid.setdefault(ppid, []).append(pid)
                    names_by_pid[pid] = str(entry.szExeFile)
                    ok = kernel32.Process32NextW(snap, ctypes.byref(entry))
            finally:
                kernel32.CloseHandle(snap)

            root_pid = os.getpid()
            seen: set[int] = {root_pid}
            queue: list[int] = [root_pid]
            tree_pids: list[int] = []
            while queue:
                cur = queue.pop(0)
                tree_pids.append(cur)
                for ch in children_by_ppid.get(cur, ()):
                    if ch not in seen:
                        seen.add(ch)
                        queue.append(ch)

            now_wall = time.monotonic()
            total_rss = 0
            root_rss = 0
            cpu_samples: list[tuple[int, float, float | None]] = []
            child_names: list[str] = []
            k32_mem = getattr(kernel32, "K32GetProcessMemoryInfo", None)
            if k32_mem is None:
                k32_mem = ctypes.windll.psapi.GetProcessMemoryInfo

            for pid in tree_pids:
                handle = kernel32.OpenProcess(0x1000, False, pid)
                if not handle:
                    continue
                try:
                    pmc = _WinProcessMemoryCounters()
                    pmc.cb = ctypes.sizeof(pmc)
                    rss = int(pmc.WorkingSetSize) if k32_mem(handle, ctypes.byref(pmc), pmc.cb) else 0
                    total_rss += rss
                    if pid == root_pid:
                        root_rss = rss
                    else:
                        child_names.append(names_by_pid.get(pid, str(pid)))
                    c_ft, e_ft, k_ft, u_ft = _WinFileTime(), _WinFileTime(), _WinFileTime(), _WinFileTime()
                    if kernel32.GetProcessTimes(
                        handle, ctypes.byref(c_ft), ctypes.byref(e_ft), ctypes.byref(k_ft), ctypes.byref(u_ft)
                    ):
                        k_ticks = (k_ft.dwHighDateTime << 32) | k_ft.dwLowDateTime
                        u_ticks = (u_ft.dwHighDateTime << 32) | u_ft.dwLowDateTime
                        cpu_s = float(k_ticks + u_ticks) * 1e-7
                        cpu_samples.append((pid, cpu_s, None))
                finally:
                    kernel32.CloseHandle(handle)

            if not cpu_samples:
                return None
            return {
                "proc_rss_gb": float(root_rss) / (1024.0**3),
                "tree_rss_gb": float(total_rss) / (1024.0**3),
                "tree_cpu_pct": self._compute_proc_tree_cpu_pct(cpu_samples, now_wall),
                "child_count": len(child_names),
                "child_names": child_names,
            }
        except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
            return None

    def _sample_process_tree(self) -> dict[str, Any]:
        """Collect current process and all recursive child solver CPU/RAM usage without blocking."""
        psutil_mod = self._get_psutil()
        if psutil_mod is not None:
            tree = self._sample_process_tree_psutil(psutil_mod)
            if tree is not None:
                return tree

        if sys.platform == "darwin":
            tree = self._sample_process_tree_darwin()
            if tree is not None:
                return tree
        elif sys.platform.startswith("linux"):
            tree = self._sample_process_tree_linux()
            if tree is not None:
                return tree
        elif sys.platform.startswith("win"):
            tree = self._sample_process_tree_win32()
            if tree is not None:
                return tree

        rss_self = self._read_process_rss_gb()
        return {
            "proc_rss_gb": rss_self,
            "tree_rss_gb": rss_self,
            "tree_cpu_pct": None,
            "child_count": 0,
            "child_names": [],
        }

    def _read_cpu_ticks(self) -> tuple[int, int] | None:
        """Return cumulative ``(busy_ticks, total_ticks)`` from native OS counters."""
        if sys.platform == "darwin":
            libc = self._get_darwin_libc()
            if libc is not None:
                try:
                    arr = (ctypes.c_uint32 * 4)()
                    cnt = ctypes.c_uint32(4)
                    kr = int(libc.host_statistics(libc.mach_host_self(), 3, ctypes.byref(arr), ctypes.byref(cnt)))
                    if kr == 0:
                        busy = int(arr[0]) + int(arr[1]) + int(arr[3])
                        total = busy + int(arr[2])
                        return (busy, total)
                except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                    return None
        elif sys.platform.startswith("linux"):
            try:
                first_line = Path("/proc/stat").read_text(encoding="ascii", errors="ignore").splitlines()[0]
                parts = [int(tok) for tok in first_line.split()[1:9]]
                if len(parts) >= 4:
                    idle = parts[3] + (parts[4] if len(parts) > 4 else 0)
                    total = sum(parts)
                    return (max(0, total - idle), total)
            except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                return None
        elif sys.platform.startswith("win"):
            try:
                kernel32 = ctypes.windll.kernel32
                idle_ft, kernel_ft, user_ft = _WinFileTime(), _WinFileTime(), _WinFileTime()
                if kernel32.GetSystemTimes(ctypes.byref(idle_ft), ctypes.byref(kernel_ft), ctypes.byref(user_ft)):
                    idle = (idle_ft.dwHighDateTime << 32) | idle_ft.dwLowDateTime
                    kernel = (kernel_ft.dwHighDateTime << 32) | kernel_ft.dwLowDateTime
                    user = (user_ft.dwHighDateTime << 32) | user_ft.dwLowDateTime
                    total = kernel + user
                    busy = max(0, total - idle)
                    return (busy, total)
            except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                return None
        return None

    def _read_system_memory_gb(self) -> tuple[float | None, float | None]:
        """Return live ``(used_gb, total_gb)`` system memory from native OS counters."""
        if sys.platform == "darwin":
            libc = self._get_darwin_libc()
            if libc is not None:
                try:
                    total = ctypes.c_uint64(0)
                    sz = ctypes.c_size_t(ctypes.sizeof(total))
                    libc.sysctlbyname(b"hw.memsize", ctypes.byref(total), ctypes.byref(sz), None, 0)
                    stats = _MacOSVMStats64()
                    cnt = ctypes.c_uint32(ctypes.sizeof(stats) // 4)
                    kr = int(libc.host_statistics64(libc.mach_host_self(), 4, ctypes.byref(stats), ctypes.byref(cnt)))
                    if kr == 0 and total.value > 0:
                        page_size = int(os.sysconf("SC_PAGE_SIZE"))
                        used_pages = (
                            max(0, int(stats.internal_page_count) - int(stats.purgeable_count))
                            + int(stats.wire_count)
                            + int(stats.compressor_page_count)
                        )
                        used_gb = (used_pages * page_size) / (1024.0**3)
                        total_gb = float(total.value) / (1024.0**3)
                        return (used_gb, total_gb)
                except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                    return (None, None)
        elif sys.platform.startswith("linux"):
            try:
                meminfo: dict[str, int] = {}
                for line in Path("/proc/meminfo").read_text(encoding="ascii", errors="ignore").splitlines():
                    if ":" in line:
                        k, rest = line.split(":", 1)
                        val_tok = rest.strip().split()
                        if val_tok and val_tok[0].isdigit():
                            meminfo[k] = int(val_tok[0])
                total_kb = meminfo.get("MemTotal")
                avail_kb = meminfo.get("MemAvailable", meminfo.get("MemFree"))
                if total_kb and avail_kb is not None:
                    used_gb = max(0.0, float(total_kb - avail_kb)) / (1024.0**2)
                    total_gb = float(total_kb) / (1024.0**2)
                    return (used_gb, total_gb)
            except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                return (None, None)
        elif sys.platform.startswith("win"):
            try:
                kernel32 = ctypes.windll.kernel32
                mem = _WinMemoryStatusEx()
                mem.dwLength = ctypes.sizeof(mem)
                if kernel32.GlobalMemoryStatusEx(ctypes.byref(mem)) and mem.ullTotalPhys > 0:
                    used_gb = float(mem.ullTotalPhys - mem.ullAvailPhys) / (1024.0**3)
                    total_gb = float(mem.ullTotalPhys) / (1024.0**3)
                    return (used_gb, total_gb)
            except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                return (None, None)
        return (None, None)

    def _read_process_rss_gb(self) -> float | None:
        """Return current resident memory (GiB) of the Studio process."""
        if sys.platform == "darwin":
            libc = self._get_darwin_libc()
            if libc is not None:
                try:
                    info = _MacOSTaskBasicInfo()
                    cnt = ctypes.c_uint32(ctypes.sizeof(info) // 4)
                    kr = int(libc.task_info(libc.mach_task_self(), 20, ctypes.byref(info), ctypes.byref(cnt)))
                    if kr == 0 and info.resident_size > 0:
                        return float(info.resident_size) / (1024.0**3)
                except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                    pass
        elif sys.platform.startswith("linux"):
            try:
                parts = Path("/proc/self/statm").read_text(encoding="ascii", errors="ignore").split()
                if len(parts) >= 2:
                    rss_pages = int(parts[1])
                    return (rss_pages * int(os.sysconf("SC_PAGE_SIZE"))) / (1024.0**3)
            except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
                pass
        if sys.platform == "win32":
            return None
        try:
            import resource

            rss_raw = float(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)
            rss_bytes = rss_raw if sys.platform == "darwin" else rss_raw * 1024.0
            return rss_bytes / (1024.0**3)
        except (OSError, AttributeError, ValueError, IndexError, ArithmeticError, ctypes.ArgumentError):
            return None

    def sample(self) -> dict[str, Any]:
        """Collect a non-blocking real-time CPU/RAM snapshot across system and solver process tree."""
        cpu_pct: float | None = None
        ram_used_gb: float | None = None
        ram_total_gb: float | None = None

        psutil_mod = self._get_psutil()
        if psutil_mod is not None:
            try:
                cpu_pct = float(psutil_mod.cpu_percent(interval=None))
                vm = psutil_mod.virtual_memory()
                ram_used_gb = float(vm.used) / (1024.0**3)
                ram_total_gb = float(vm.total) / (1024.0**3)
            except (psutil_mod.Error, OSError, AttributeError, ValueError):
                pass

        tree = self._sample_process_tree()
        proc_rss_gb: float | None = tree.get("proc_rss_gb")
        tree_rss_gb: float | None = tree.get("tree_rss_gb")
        tree_cpu_pct: float | None = tree.get("tree_cpu_pct")
        child_count: int = int(tree.get("child_count", 0))
        child_names: list[str] = list(tree.get("child_names", []))

        if cpu_pct is None:
            ticks = self._read_cpu_ticks()
            if ticks is not None:
                prev = self._prev_cpu_ticks
                self._prev_cpu_ticks = ticks
                if prev is not None:
                    d_busy = ticks[0] - prev[0]
                    d_total = ticks[1] - prev[1]
                    if d_total > 0:
                        cpu_pct = min(100.0, max(0.0, (float(d_busy) / float(d_total)) * 100.0))

        if cpu_pct is None:
            getloadavg = getattr(os, "getloadavg", None)
            if callable(getloadavg):
                try:
                    load1 = float(getloadavg()[0])
                    cores = max(1, int(os.cpu_count() or 1))
                    cpu_pct = min(100.0, max(0.0, (load1 / cores) * 100.0))
                except OSError:
                    pass

        if ram_used_gb is None:
            ram_used_gb, ram_total_gb = self._read_system_memory_gb()
        if proc_rss_gb is None:
            proc_rss_gb = self._read_process_rss_gb()
        if tree_rss_gb is None:
            tree_rss_gb = proc_rss_gb

        if cpu_pct is not None and math.isfinite(cpu_pct):
            if tree_cpu_pct is not None and math.isfinite(tree_cpu_pct):
                if child_count > 0:
                    cpu_txt = f"CPU: {cpu_pct:.0f}% (+{child_count}: {tree_cpu_pct:.0f}%)"
                else:
                    cpu_txt = f"CPU: {cpu_pct:.0f}% (App {tree_cpu_pct:.0f}%)"
            else:
                cpu_txt = f"CPU: {cpu_pct:.0f}%"
        elif tree_cpu_pct is not None and math.isfinite(tree_cpu_pct):
            cpu_txt = f"CPU: App {tree_cpu_pct:.0f}%"
        else:
            cpu_txt = "CPU: —"

        if (
            ram_used_gb is not None
            and ram_total_gb is not None
            and math.isfinite(ram_used_gb)
            and math.isfinite(ram_total_gb)
            and ram_total_gb > 0.0
        ):
            if tree_rss_gb is not None and math.isfinite(tree_rss_gb):
                ram_txt = f"RAM: {ram_used_gb:.1f}/{ram_total_gb:.0f}G (App {tree_rss_gb:.2f}G)"
            else:
                ram_txt = f"RAM: {ram_used_gb:.1f}/{ram_total_gb:.0f}G"
        elif tree_rss_gb is not None and math.isfinite(tree_rss_gb):
            ram_txt = f"RAM: {tree_rss_gb:.2f}G"
        else:
            ram_txt = "RAM: —"

        tooltip_parts: list[str] = []
        if cpu_pct is not None and math.isfinite(cpu_pct):
            tooltip_parts.append(f"CPU système : {cpu_pct:.1f}%")
        if ram_used_gb is not None and ram_total_gb is not None:
            tooltip_parts.append(f"RAM système : {ram_used_gb:.2f} / {ram_total_gb:.1f} Go")
        if tree_rss_gb is not None and math.isfinite(tree_rss_gb):
            tree_desc = f"Arborescence Studio (+{child_count} enfant(s))" if child_count > 0 else "Processus Studio"
            if tree_cpu_pct is not None and math.isfinite(tree_cpu_pct):
                tooltip_parts.append(f"{tree_desc} : CPU {tree_cpu_pct:.1f}% | RAM {tree_rss_gb:.2f} Go")
            else:
                tooltip_parts.append(f"{tree_desc} : RAM {tree_rss_gb:.2f} Go")
        if child_names:
            counts: dict[str, int] = {}
            for cname in child_names:
                counts[cname] = counts.get(cname, 0) + 1
            summary = ", ".join(f"{cname} (x{cnt})" if cnt > 1 else cname for cname, cnt in sorted(counts.items()))
            tooltip_parts.append(f"Enfants actifs : {summary}")
        tooltip = " | ".join(tooltip_parts) if tooltip_parts else "Télémétrie système temps réel"

        return {
            "cpu_pct": cpu_pct,
            "ram_used_gb": ram_used_gb,
            "ram_total_gb": ram_total_gb,
            "proc_rss_gb": proc_rss_gb,
            "tree_cpu_pct": tree_cpu_pct,
            "tree_rss_gb": tree_rss_gb,
            "child_count": child_count,
            "child_names": child_names,
            "text": f"{cpu_txt}  {ram_txt}",
            "tooltip": tooltip,
        }


class _HostHeaderClickFilter(QObject):
    """Trigger DetachablePanelHost detachment on Ctrl/Cmd + LeftClick on the panel header."""

    def __init__(self, host: DetachablePanelHost) -> None:
        super().__init__(host)
        self._host = host

    def eventFilter(self, watched: QObject, event: QEvent) -> bool:
        """Detach the panel on a modified left click in its header."""
        if (
            event.type() == QEvent.Type.MouseButtonPress
            and isinstance(event, QMouseEvent)
            and event.button() == Qt.MouseButton.LeftButton
            and (event.modifiers() & (Qt.KeyboardModifier.ControlModifier | Qt.KeyboardModifier.MetaModifier))
        ):
            QTimer.singleShot(0, self._host.toggle_detach)
            return True
        return super().eventFilter(watched, event)


class WorkspaceTopBar(QFrame):
    """Unified 32 px Studio TopBar with workspace switcher, solver trigger, shading pills, and CPU/RAM monitor."""

    workspaceSelected = Signal(str)
    shadingSelected = Signal(str)
    runSolverToggled = Signal()
    openProjectRequested = Signal()
    importDatasheetRequested = Signal()
    saveProjectRequested = Signal()
    toggleLogsRequested = Signal(bool)

    def __init__(self, parent: QWidget | None = None) -> None:
        """Build the 32 px TopBar ribbon."""
        super().__init__(parent)
        self.setObjectName("StudioTopBar")
        self.setProperty("studioHeader", True)
        self.setFixedHeight(32)
        self.setStyleSheet("QFrame#StudioTopBar { background-color: #242424; border-bottom: 1px solid #181818;}")

        layout = QHBoxLayout(self)
        layout.setContentsMargins(10, 2, 10, 2)
        layout.setSpacing(6)

        self.lbl_project_title = QLabel("droneopt  |  Studio 3D", self)
        self.lbl_project_title.setObjectName("TopBarProjectTitle")
        self.lbl_project_title.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 12px;")
        layout.addWidget(self.lbl_project_title)
        self.preset_selector = QComboBox(self)
        self.preset_selector.addItems([tr("Préréglages"), *CIVIL_PRESETS])
        layout.addWidget(self.preset_selector)

        io_btn_style = (
            "QPushButton { background-color: #2B2B2B; border: 1px solid #222222;"
            " border-radius: 4px; padding: 1px 7px; font-size: 11px; color: #CCCCCC; }"
            "QPushButton:hover { background-color: #3D3D3D; }"
            "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
        )
        self.btn_open_project = QPushButton("Ouvrir", self)
        self.btn_open_project.setObjectName("TopBarOpenProjectBtn")
        self.btn_open_project.setFixedHeight(22)
        self.btn_open_project.setToolTip("Charger un projet (.json)")
        self.btn_open_project.setStyleSheet(io_btn_style)
        self.btn_open_project.clicked.connect(self.openProjectRequested.emit)
        layout.addWidget(self.btn_open_project)
        self.btn_import_datasheet = QPushButton("Importer…", self)
        self.btn_import_datasheet.setToolTip("Importer fiche technique…")
        self.btn_import_datasheet.setObjectName("TopBarImportDatasheetBtn")
        self.btn_import_datasheet.setFixedHeight(22)
        self.btn_import_datasheet.setStyleSheet(io_btn_style)
        self.btn_import_datasheet.clicked.connect(self.importDatasheetRequested.emit)
        layout.addWidget(self.btn_import_datasheet)

        self.btn_save_project = QPushButton("Sauver", self)
        self.btn_save_project.setObjectName("TopBarSaveProjectBtn")
        self.btn_save_project.setFixedHeight(22)
        self.btn_save_project.setToolTip("Sauvegarder la configuration projet (.json)")
        self.btn_save_project.setStyleSheet(io_btn_style)
        self.btn_save_project.clicked.connect(self.saveProjectRequested.emit)
        layout.addWidget(self.btn_save_project)

        self.btn_toggle_logs = QPushButton("Logs", self)
        self.btn_toggle_logs.setObjectName("TopBarToggleLogsBtn")
        self.btn_toggle_logs.setCheckable(True)
        self.btn_toggle_logs.setFixedHeight(22)
        self.btn_toggle_logs.setToolTip("Afficher / masquer la console temps réel des solveurs")
        self.btn_toggle_logs.setStyleSheet(io_btn_style)
        self.btn_toggle_logs.toggled.connect(self.toggleLogsRequested.emit)
        layout.addWidget(self.btn_toggle_logs)

        layout.addSpacing(4)

        # Sélecteur de Workspaces (Modeling | Optimization | CFD Tunnel | Export & Fab)
        self.workspace_group = QButtonGroup(self)
        self.workspace_group.setExclusive(True)
        self.workspace_buttons: dict[str, QPushButton] = {}
        for ws_name in WORKSPACES:
            btn = QPushButton(ws_name, self)
            btn.setObjectName(f"WorkspaceBtn_{ws_name.replace(' ', '_')}")
            btn.setCheckable(True)
            btn.setFixedHeight(24)
            btn.setStyleSheet(
                "QPushButton { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; padding: 2px 10px; font-size: 11px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #4772B3; border-color: #4772B3; color: #FFFFFF; }"
            )
            btn.clicked.connect(lambda _c=False, w=ws_name: self.workspaceSelected.emit(w))
            self.workspace_group.addButton(btn)
            layout.addWidget(btn)
            self.workspace_buttons[ws_name] = btn
        self.workspace_buttons["Modeling"].setChecked(True)
        self.profiles = ProfileSelectorBar(self, compact=True)
        layout.addWidget(self.profiles)

        layout.addSpacing(8)
        self.btn_run_solver = QPushButton("▶ Lancer Solveur", self)
        self.btn_run_solver.setObjectName("TopBarRunSolverBtn")
        self.btn_run_solver.setFixedHeight(24)
        self.btn_run_solver.setToolTip("Démarrer ou arrêter le solveur d'optimisation NSGA-II")
        self._apply_run_solver_style(running=False)
        self.btn_run_solver.clicked.connect(self.runSolverToggled.emit)
        layout.addWidget(self.btn_run_solver)

        layout.addStretch(1)

        # Sélecteur rapide de modes d'ombrage
        self.shading_group = QButtonGroup(self)
        self.shading_group.setExclusive(True)
        self.shading_buttons: dict[str, QPushButton] = {}
        for sh_name in SHADING_MODES:
            sbtn = QPushButton(sh_name, self)
            sbtn.setObjectName(f"TopBarShadingBtn_{sh_name.replace(' ', '_')}")
            sbtn.setCheckable(True)
            sbtn.setFixedHeight(22)
            sbtn.setStyleSheet(
                "QPushButton { background-color: #2B2B2B; border: 1px solid #222222; border-radius: 4px; padding: 1px 8px; font-size: 11px; }"
                "QPushButton:hover { background-color: #3D3D3D; }"
                "QPushButton:checked { background-color: #E87D0D; border-color: #E87D0D; color: #1A1A1A; }"
            )
            sbtn.clicked.connect(lambda _c=False, s=sh_name: self.shadingSelected.emit(s))
            self.shading_group.addButton(sbtn)
            layout.addWidget(sbtn)
            self.shading_buttons[sh_name] = sbtn
        self.shading_buttons["Solid Clay"].setChecked(True)

        layout.addSpacing(8)

        self._telemetry_sampler = SystemTelemetrySampler()
        self.last_telemetry_snapshot: dict[str, Any] = {}
        self.lbl_system_status = QLabel("", self)
        self.lbl_system_status.setObjectName("TopBarSystemStatus")
        self.lbl_system_status.setStyleSheet("color: #9E9E9E; font-size: 11px;")
        layout.addWidget(self.lbl_system_status)
        self.refresh_telemetry()

    def set_active_workspace(self, workspace_name: str) -> None:
        """Sync segmented button state to the active workspace."""
        btn = self.workspace_buttons.get(workspace_name)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def set_active_shading(self, shading_mode: str) -> None:
        """Sync TopBar shading pill to the active Viewport3DStudio mode."""
        btn = self.shading_buttons.get(shading_mode)
        if btn is not None and not btn.isChecked():
            btn.setChecked(True)

    def refresh_telemetry(self) -> str:
        """Update real-time CPU/RAM resource string and detailed tooltip."""
        snapshot = self._telemetry_sampler.sample()
        self.last_telemetry_snapshot = snapshot
        text = str(snapshot["text"])
        self.lbl_system_status.setText(text)
        self.lbl_system_status.setToolTip(tr(str(snapshot["tooltip"])))
        return text

    def _apply_run_solver_style(self, *, running: bool) -> None:
        if running:
            self.btn_run_solver.setText(tr("■ Arrêter"))
            self.btn_run_solver.setStyleSheet(
                "QPushButton { background-color: #E05252; border: 1px solid #E05252;"
                " border-radius: 4px; padding: 2px 10px; font-size: 11px; font-weight: 700; color: #FFFFFF; }"
                "QPushButton:hover { background-color: #EF4444; }"
            )
        else:
            self.btn_run_solver.setText(tr("▶ Lancer Solveur"))
            self.btn_run_solver.setStyleSheet(
                "QPushButton { background-color: #E87D0D; border: 1px solid #E87D0D;"
                " border-radius: 4px; padding: 2px 10px; font-size: 11px; font-weight: 700; color: #1A1A1A; }"
                "QPushButton:hover { background-color: #F59E0B; }"
            )

    def set_solver_running(self, running: bool) -> None:
        """Update TopBar run button state between idle (launch) and running (stop)."""
        self._apply_run_solver_style(running=bool(running))


class DetachablePanelHost(QFrame):
    """Multi-monitor container wrapping an editor with Ctrl+Click / button detachment."""

    detachedChanged = Signal(bool)

    def __init__(
        self,
        title: str,
        editor: QWidget,
        *,
        show_header: bool = True,
        parent: QWidget | None = None,
    ) -> None:
        """Initialize detachable host slot for an embedded studio editor."""
        super().__init__(parent)
        self.setObjectName(f"DetachableHost_{title.replace(' ', '_')}")
        self._title = str(title)
        self.editor = editor
        self._is_detached: bool = False

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        self.header_frame = QFrame(self)
        self.header_frame.setFixedHeight(22)
        self.header_frame.setStyleSheet("background-color: #242424; border-bottom: 1px solid #222222;")
        hdr_layout = QHBoxLayout(self.header_frame)
        hdr_layout.setContentsMargins(8, 0, 4, 0)
        hdr_layout.setSpacing(4)
        self.lbl_title = QLabel(self._title, self.header_frame)
        self.lbl_title.setStyleSheet("color: #CCCCCC; font-size: 10px; font-weight: 700;")
        hdr_layout.addWidget(self.lbl_title)
        hdr_layout.addStretch(1)

        self.btn_detach = QPushButton(self.header_frame)
        self.btn_detach.setFixedSize(18, 18)
        self.btn_detach.setToolTip("Détacher / Réintégrer ce panneau (Ctrl + Clic)")
        ico = studio_icon("fa5s.external-link-alt", "#CCCCCC")
        if not ico.isNull():
            self.btn_detach.setIcon(ico)
        else:
            self.btn_detach.setText("↗")
        self.btn_detach.clicked.connect(self.toggle_detach)
        hdr_layout.addWidget(self.btn_detach)

        self._header_filter = _HostHeaderClickFilter(self)
        self.header_frame.installEventFilter(self._header_filter)
        self.header_frame.setVisible(bool(show_header))
        root.addWidget(self.header_frame)

        self.content_layout = QVBoxLayout()
        self.content_layout.setContentsMargins(0, 0, 0, 0)
        self.content_layout.setSpacing(0)
        self.content_layout.addWidget(self.editor)

        self.placeholder = QFrame(self)
        self.placeholder.setStyleSheet("background-color: #262626;")
        ph_layout = QVBoxLayout(self.placeholder)
        ph_layout.setAlignment(Qt.AlignmentFlag.AlignCenter)
        ph_lbl = QLabel(f"« {self._title} » détaché en fenêtre indépendante", self.placeholder)
        ph_lbl.setStyleSheet("color: #9E9E9E; font-size: 11px;")
        self.btn_reattach = QPushButton("Réintégrer ici", self.placeholder)
        self.btn_reattach.clicked.connect(self.reattach)
        ph_layout.addWidget(ph_lbl)
        ph_layout.addWidget(self.btn_reattach)
        self.placeholder.hide()
        self.content_layout.addWidget(self.placeholder)

        root.addLayout(self.content_layout, stretch=1)

    @property
    def is_detached(self) -> bool:
        """Return True when the hosted editor currently floats as a top-level window."""
        return self._is_detached

    def detach(self) -> QWidget:
        """Extract the editor into an independent native window (`setParent(None)`)."""
        if self._is_detached:
            return self.editor
        self.content_layout.removeWidget(self.editor)
        self.editor.hide()
        self.editor.setParent(None, Qt.WindowType.Window)
        self.editor.setWindowTitle(f"droneopt — {self._title}")
        self.editor.resize(560, 620)
        self.editor.show()
        self.editor.raise_()
        self.placeholder.show()
        self._is_detached = True
        self.detachedChanged.emit(True)
        return self.editor

    def reattach(self) -> QWidget:
        """Reinsert the floating editor cleanly back into the host layout."""
        if not self._is_detached and self.editor.parentWidget() is self:
            return self.editor
        self.placeholder.hide()
        self.editor.hide()
        self.editor.setParent(self, Qt.WindowType.Widget)
        self.content_layout.insertWidget(0, self.editor)
        self.editor.show()
        self._is_detached = False
        self.detachedChanged.emit(False)
        return self.editor

    def toggle_detach(self) -> bool:
        """Toggle between embedded slot and independent floating window."""
        if self._is_detached:
            self.reattach()
        else:
            self.detach()
        return self._is_detached


class ExportFabPanel(QFrame):
    """Watertight geometry audit (TE thickness, volume, manifold) and CAD/SU2/PDF/MD exporter."""

    exportCompleted = Signal(str)
    exportError = Signal(str)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
    ) -> None:
        """Build the Export & Fab audit card and STL/STEP/SU2/PDF/MD triggers."""
        super().__init__(parent)
        self.setObjectName("ExportFabPanel")
        self.setProperty("studioEditor", True)
        self._job: JobConfig = job if job is not None else JobConfig()
        self.last_audit: dict[str, Any] = {}
        self.last_exported_path: Path | None = None
        self._last_metrics: dict[str, Any] | None = None
        self._last_cfd_rows: list[dict[str, Any]] | None = None
        self._last_cfd_case_dir: Path | None = None

        root = QVBoxLayout(self)
        root.setContentsMargins(8, 8, 8, 8)
        root.setSpacing(8)

        title = QLabel("Export & Fabrication — Audit Géométrique Étanche", self)
        title.setProperty("sectionTitle", True)
        root.addWidget(title)

        audit_box = QGroupBox("Contrôle Topologique & Fabrication", self)
        audit_layout = QVBoxLayout(audit_box)
        self.lbl_te_thickness = QLabel("Épaisseur bord de fuite : — mm", audit_box)
        self.lbl_net_volume = QLabel("Volume net fermé : — cm³", audit_box)
        self.lbl_manifold = QLabel("Étanchéité STL : —", audit_box)
        for lbl in (self.lbl_te_thickness, self.lbl_net_volume, self.lbl_manifold):
            audit_layout.addWidget(lbl)
        root.addWidget(audit_box)

        dir_row = QHBoxLayout()
        dir_row.addWidget(QLabel("Sortie :", self))
        self.edit_output_dir = QLineEdit(str(Path("runs") / "exports"), self)
        dir_row.addWidget(self.edit_output_dir, stretch=1)
        root.addLayout(dir_row)

        opts_box = QGroupBox("Options d'assemblage", self)
        opts_layout = QVBoxLayout(opts_box)
        self.chk_include_propeller = QCheckBox("Inclure cône et pales d'hélice arrière", opts_box)
        self.chk_include_propeller.setChecked(True)
        self.chk_include_volume_mesh = QCheckBox("Inclure maillage volumique .su2 dans l'archive", opts_box)
        self.chk_include_volume_mesh.setChecked(True)
        opts_layout.addWidget(self.chk_include_propeller)
        opts_layout.addWidget(self.chk_include_volume_mesh)
        root.addWidget(opts_box)

        btns_box = QGroupBox("Livrables CAO, CFD & Homologation", self)
        btns_layout = QVBoxLayout(btns_box)
        self.btn_export_json = QPushButton("Exporter projet DroneOpt v2 (.json)", btns_box)
        self.btn_export_stl = QPushButton("Exporter STL Binaire Étanche (.stl)", btns_box)
        self.btn_export_step = QPushButton("Exporter Solide B-Rep STEP (.step)", btns_box)
        self.btn_export_su2_pkg = QPushButton("Exporter Package SU2 Autonome (.zip)", btns_box)
        self.btn_export_md = QPushButton("Exporter Rapport Technique (.md)", btns_box)
        self.btn_export_pdf = QPushButton("Générer Dossier Technique PDF (.pdf)", btns_box)
        self.btn_export_json.clicked.connect(lambda: self._run_export(self.export_project_json))
        self._exports: set[WorkerRunnable] = set()
        self.btn_export_stl.clicked.connect(lambda: self._queue_geometry("stl"))
        self.btn_export_step.clicked.connect(lambda: self._queue_geometry("step"))
        self.btn_export_su2_pkg.clicked.connect(lambda: self._queue_geometry("su2_pkg.zip"))
        self.btn_export_md.clicked.connect(lambda: self._run_export(self.export_markdown_report))
        self.btn_export_pdf.clicked.connect(lambda: self._run_export(self.export_pdf_report))
        btns_layout.addWidget(self.btn_export_json)
        btns_layout.addWidget(self.btn_export_stl)
        btns_layout.addWidget(self.btn_export_step)
        btns_layout.addWidget(self.btn_export_su2_pkg)
        btns_layout.addWidget(self.btn_export_md)
        btns_layout.addWidget(self.btn_export_pdf)
        root.addWidget(btns_box)

        self.lbl_status = QLabel("Prêt pour l'audit et la génération des livrables.", self)
        self.lbl_status.setProperty("muted", True)
        self.lbl_status.setWordWrap(True)
        root.addWidget(self.lbl_status)
        root.addStretch(1)

        self.refresh_audit(self._job)

    def cancel_exports(self) -> None:
        """Cancel pending geometry work without blocking the GUI thread."""
        for worker in self._exports:
            worker.cancel()

    def _queue_geometry(self, kind: str) -> None:
        job = JobConfig.from_dict(self._job.to_dict())
        folder = Path(self.edit_output_dir.text().strip() or "runs/exports")
        target = folder / ((job.name or "drone") + ("_" if kind.endswith("zip") else ".") + kind)
        prop = self.chk_include_propeller.isChecked()
        mesh = self.chk_include_volume_mesh.isChecked()
        case = self._last_cfd_case_dir

        def _export() -> Path:
            if kind == "step":
                return export_assembly_step(job, target, include_propeller_blades=prop)
            if kind == "stl":
                return export_assembly_stl(job, target, include_propeller=prop)
            return export_standalone_cfd_package(
                job, target, source_case_dir=case, include_volume_mesh=mesh, alpha_deg=job.mission.alpha_deg
            )

        worker = WorkerRunnable(_export)
        self._exports.add(worker)
        worker.signals.sig_result.connect(self._export_done)
        worker.signals.sig_error.connect(self._export_failed)
        worker.signals.sig_finished.connect(self._export_finished)
        self.setEnabled(False)
        QThreadPool.globalInstance().start(worker)

    def _export_finished(self) -> None:
        self._exports = {w for w in self._exports if w.signals is not self.sender()}
        self.setEnabled(not self._exports)

    def _export_done(self, result: Path) -> None:
        self.last_exported_path = result
        self.lbl_status.setText(f"Export terminé — {result}")
        self.exportCompleted.emit(str(result))

    def _export_failed(self, message: str, trace: str) -> None:
        self.lbl_status.setText(message)
        self.exportError.emit(message)

    def _run_export(self, fn: Any) -> None:
        try:
            fn()
        except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError) as exc:
            msg = f"Échec export : {exc}"
            self.lbl_status.setText(msg)
            self.lbl_status.setStyleSheet("color: #E05252; font-weight: 600;")
            self.exportError.emit(msg)

    def set_telemetry_context(
        self,
        *,
        metrics: Mapping[str, Any] | None = None,
        cfd_rows: Sequence[Mapping[str, Any]] | None = None,
        cfd_case_dir: Path | str | None = None,
    ) -> None:
        """Store latest VLM/CFD telemetry to enrich exported packages and reports."""
        if metrics is not None:
            self._last_metrics = dict(metrics)
        if cfd_rows is not None:
            self._last_cfd_rows = [dict(r) for r in cfd_rows]
        if cfd_case_dir is not None:
            self._last_cfd_case_dir = Path(cfd_case_dir)

    def set_job_config(self, job: JobConfig) -> None:
        """Update active JobConfig and recompute watertight CAD audit."""
        if job.to_dict() != self._job.to_dict():
            self._last_metrics = None
            self._last_cfd_rows = None
            self._last_cfd_case_dir = None
        self._job = job
        self.refresh_audit(job)

    def refresh_audit(self, job: JobConfig | None = None) -> dict[str, Any]:
        """Compute live trailing-edge thickness, volume, and manifold metrics."""
        target = job if job is not None else self._job
        try:
            design = decode(target.start(), target.param_mode, target.mission)
            pf = planform(design)
            sig = inspect.signature(build_fast_aircraft_preview_mesh)
            preview_kwargs: dict[str, Any] = {
                "mission": target.mission,
                "winglets": target.winglets,
                "fins": target.fins,
                "propeller": target.propeller if target.active_propulsion_mode == "propeller" else None,
            }
            if "tail" in sig.parameters:
                preview_kwargs["tail"] = target.tail
            if "jet" in sig.parameters:
                preview_kwargs["jet"] = target.jet if target.active_propulsion_mode == "jet" else None
            mesh = build_fast_aircraft_preview_mesh(design, **preview_kwargs)
            report = validate_mesh(mesh)
            te_mm = float(DEFAULT_MIN_TE_THICKNESS) * float(pf.c[0]) * 1e3
            vol = report.get("volume", float("nan"))
            vol_cm3 = float(vol) * 1e6 if math.isfinite(float(vol)) else float("nan")
            n_open = int(report.get("n_open_edges", 0))
            is_watertight = bool(report.get("is_manifold", False)) and n_open == 0

            self.lbl_te_thickness.setText(
                f"Épaisseur bord de fuite : {te_mm:.2f} mm (min {DEFAULT_MIN_TE_THICKNESS * 100:.2f}% corde)"
            )
            self.lbl_net_volume.setText(
                f"Volume net fermé : {vol_cm3:.1f} cm³" if math.isfinite(vol_cm3) else "Volume net fermé : N/A"
            )
            state_txt = (
                f"Étanche / Manifold ({report['n_cells']} triangles)"
                if is_watertight
                else f"Ouvert ({n_open} arêtes libres, {report['n_cells']} triangles)"
            )
            self.lbl_manifold.setText(f"Étanchéité STL : {state_txt}")
            self.last_audit = {
                "te_thickness_mm": te_mm,
                "volume_cm3": vol_cm3,
                "watertight": is_watertight,
                "n_cells": int(report["n_cells"]),
            }
        except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError) as exc:
            self.lbl_status.setText(f"Audit géométrique indisponible : {exc}")
            self.last_audit = {}
        return dict(self.last_audit)

    def export_project_json(self, filepath: Path | str | None = None) -> Path:
        """Write the active aircraft as a reimportable DroneOpt v2 project."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}.json"
        target.parent.mkdir(parents=True, exist_ok=True)
        record = {"schema_version": "2.0", "kind": "aircraft", "name": self._job.name, "project": self._job.to_dict()}
        target.write_text(json.dumps(record, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")
        self.last_exported_path = target
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"Projet v2 exporté : {target}")
        self.exportCompleted.emit(str(target))
        return target

    def export_stl(self, filepath: Path | str | None = None) -> Path:
        """Export watertight binary STL for the active design."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}.stl"
        res = export_assembly_stl(
            self._job,
            target,
            include_propeller=bool(self.chk_include_propeller.isChecked()),
        )
        self.last_exported_path = res
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"STL exporté : {res}")
        self.exportCompleted.emit(str(res))
        return res

    def export_step(self, filepath: Path | str | None = None) -> Path:
        """Export ISO-10303-21 STEP solid assembly."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}.step"
        res = export_assembly_step(
            self._job,
            target,
            include_propeller_blades=bool(self.chk_include_propeller.isChecked()),
        )
        self.last_exported_path = res
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"STEP exporté : {res}")
        self.exportCompleted.emit(str(res))
        return res

    def export_su2_package(self, filepath: Path | str | None = None) -> Path:
        """Export standalone SU2 archive (.zip with .cfg, .su2 volume mesh, run script)."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}_su2_pkg.zip"
        res = export_standalone_cfd_package(
            self._job,
            target,
            source_case_dir=self._last_cfd_case_dir,
            include_volume_mesh=bool(self.chk_include_volume_mesh.isChecked()),
            alpha_deg=float(getattr(self._job.mission, "alpha_deg", 3.0)),
        )
        self.last_exported_path = res
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"Package SU2 exporté : {res}")
        self.exportCompleted.emit(str(res))
        return res

    def export_markdown_report(self, filepath: Path | str | None = None) -> Path:
        """Generate a technical certification Markdown report."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}_homologation.md"
        target.parent.mkdir(parents=True, exist_ok=True)
        md_text = build_certification_report_markdown(
            self._job,
            metrics=self._last_metrics,
            cfd_rows=self._last_cfd_rows,
        )
        target.write_text(md_text, encoding="utf-8")
        self.last_exported_path = target
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"Rapport Markdown exporté : {target}")
        self.exportCompleted.emit(str(target))
        return target

    def export_pdf_report(self, filepath: Path | str | None = None) -> Path:
        """Generate a technical PDF certification report via QPdfWriter."""
        out_dir = Path(self.edit_output_dir.text().strip() or (Path("runs") / "exports"))
        out_dir.mkdir(parents=True, exist_ok=True)
        target = Path(filepath) if filepath is not None else out_dir / f"{self._job.name or 'drone'}_homologation.pdf"
        target.parent.mkdir(parents=True, exist_ok=True)
        md_text = build_certification_report_markdown(
            self._job,
            metrics=self._last_metrics,
            cfd_rows=self._last_cfd_rows,
        )
        writer = QPdfWriter(str(target))
        writer.setPageSize(QPageSize(QPageSize.PageSizeId.A4))
        doc = QTextDocument()
        doc.setMarkdown(md_text)
        doc.print_(writer)
        self.last_exported_path = target
        self.lbl_status.setStyleSheet("")
        self.lbl_status.setText(f"PDF exporté : {target}")
        self.exportCompleted.emit(str(target))
        return target


class CfdBatchDrawer(QFrame):
    """Bottom drawer inside CFD Tunnel workspace for Top-N SU2 audit, current audit, and reranking."""

    auditCurrentRequested = Signal()
    loadLatestParetoRequested = Signal()
    rerankParetoRequested = Signal()
    candidateRowSelected = Signal(int)

    def __init__(self, parent: QWidget | None = None) -> None:
        super().__init__(parent)
        self.setObjectName("CfdBatchDrawer")
        self.setMinimumWidth(200)
        self.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.setStyleSheet("QFrame#CfdBatchDrawer { background-color: #2A2A2A; border-top: 1px solid #222222; }")
        self._rows_data: list[dict[str, Any]] = []
        root = QVBoxLayout(self)
        root.setContentsMargins(8, 4, 8, 6)
        root.setSpacing(4)

        bar = QHBoxLayout()
        bar.setSpacing(6)
        lbl = QLabel("Audit CFD RANS (Gmsh + SU2)", self)
        lbl.setStyleSheet("color: #E6E6E6; font-size: 11px; font-weight: 700;")
        bar.addWidget(lbl)

        self.btn_load_latest_pareto = QPushButton("Charger Dernier Pareto", self)
        self.btn_load_latest_pareto.setObjectName("CfdLoadLatestParetoBtn")
        self.btn_load_latest_pareto.clicked.connect(self.loadLatestParetoRequested.emit)
        bar.addWidget(self.btn_load_latest_pareto)
        self.setup_dialog = SolverSetupDialog(self)
        self.setup_button = QPushButton("Installer CFD", self)
        self.setup_button.clicked.connect(self.setup_dialog.open)
        self.solver_indicator = QLabel("CFD à vérifier", self)
        bar.addWidget(self.solver_indicator)
        bar.addWidget(self.setup_button)

        self.btn_audit_current = QPushButton("Auditer Géométrie Courante", self)
        self.btn_audit_current.setObjectName("CfdAuditCurrentBtn")
        self.btn_audit_current.clicked.connect(self.auditCurrentRequested.emit)
        bar.addWidget(self.btn_audit_current)

        bar.addStretch(1)
        bar.addWidget(QLabel("Top N :", self))
        self.spin_top_n = QSpinBox(self)
        self.spin_top_n.setRange(1, 20)
        self.spin_top_n.setValue(3)
        bar.addWidget(self.spin_top_n)

        self.btn_launch_batch = QPushButton("Auditer Top N", self)
        self.btn_launch_batch.setObjectName("CfdLaunchBatchBtn")
        self.btn_launch_batch.setProperty("accentActive", True)
        bar.addWidget(self.btn_launch_batch)

        self.btn_rerank_cfd = QPushButton("Reclasser Pareto (CFD)", self)
        self.btn_rerank_cfd.setObjectName("CfdRerankParetoBtn")
        self.btn_rerank_cfd.setEnabled(False)
        self.btn_rerank_cfd.clicked.connect(self.rerankParetoRequested.emit)
        bar.addWidget(self.btn_rerank_cfd)
        root.addLayout(bar)

        self.table = QTableWidget(0, 7, self)
        self.table.setObjectName("CfdComparisonTable")
        self.table.setHorizontalHeaderLabels(
            ["Candidat", "Statut", "CL (VLM)", "CD (VLM)", "CL (CFD)", "CD (CFD)", "Δ(L/D) %"]
        )
        self.table.verticalHeader().setVisible(False)
        self.table.horizontalHeader().setSectionResizeMode(QHeaderView.ResizeMode.Stretch)
        self.table.cellClicked.connect(lambda r, _c: self.candidateRowSelected.emit(int(r)))
        root.addWidget(self.table, stretch=1)

    @staticmethod
    def _fmt_num(val: Any, fmt: str) -> str:
        if val is None or isinstance(val, bool):
            return "—"
        try:
            fval = float(val)
        except (TypeError, ValueError):
            return "—"
        return format(fval, fmt) if math.isfinite(fval) else "—"

    def set_candidate_status(self, idx: int, design_id: str, status_text: str) -> None:
        """Update live candidate status string in the CFD table."""
        status_disp = tr(status_text)
        if 0 <= idx < self.table.rowCount():
            it_id = self.table.item(idx, 0)
            if it_id is not None and not it_id.text():
                it_id.setText(design_id)
            it_st = self.table.item(idx, 1)
            if it_st is None:
                it_st = QTableWidgetItem(status_disp)
                it_st.setFlags(it_st.flags() & ~Qt.ItemFlag.ItemIsEditable)
                self.table.setItem(idx, 1, it_st)
            else:
                it_st.setText(status_disp)
        if 0 <= idx < len(self._rows_data):
            self._rows_data[idx]["status"] = status_disp

    def populate_rows(self, rows: Sequence[Mapping[str, Any]]) -> None:
        """Populate 7-column VLM vs CFD comparison table without failing on None/NaN values."""
        self._rows_data = [dict(r) for r in rows]
        self.table.setRowCount(len(self._rows_data))
        for r_idx, row in enumerate(self._rows_data):
            cl_vlm = row.get("cl_vlm", row.get("CL_cruise", row.get("cl")))
            cd_vlm = row.get("cd_vlm", row.get("CD", row.get("cd")))
            cl_cfd = row.get("cl_cfd")
            cd_cfd = row.get("cd_cfd")

            ld_vlm = row.get("ld_vlm", row.get("finesse", row.get("efficiency")))
            if ld_vlm is None and cl_vlm is not None and cd_vlm not in (None, 0):
                try:
                    ld_vlm = float(cl_vlm) / float(cd_vlm)
                except (TypeError, ValueError, ZeroDivisionError):
                    ld_vlm = None
            ld_cfd = row.get("ld_cfd")
            if ld_cfd is None and cl_cfd is not None and cd_cfd not in (None, 0):
                try:
                    ld_cfd = float(cl_cfd) / float(cd_cfd)
                except (TypeError, ValueError, ZeroDivisionError):
                    ld_cfd = None

            delta_ld_pct = row.get("delta_ld_pct")
            if delta_ld_pct is None and ld_vlm not in (None, 0) and ld_cfd is not None:
                try:
                    lv, lc = float(ld_vlm), float(ld_cfd)
                    if math.isfinite(lv) and math.isfinite(lc) and abs(lv) > 1e-12:
                        delta_ld_pct = ((lc / lv) - 1.0) * 100.0
                except (TypeError, ValueError):
                    delta_ld_pct = None

            status_str = tr(str(row.get("status", "En attente")))
            err_msg = str(row.get("error_message") or "")
            vals = (
                str(row.get("id") or row.get("design_id") or f"#{r_idx + 1:03d}"),
                status_str,
                self._fmt_num(cl_vlm, ".3f"),
                self._fmt_num(cd_vlm, ".4f"),
                self._fmt_num(cl_cfd, ".3f"),
                self._fmt_num(cd_cfd, ".4f"),
                (
                    f"{float(delta_ld_pct):+.1f} %"
                    if delta_ld_pct is not None and math.isfinite(float(delta_ld_pct))
                    else "—"
                ),
            )
            for c_idx, txt in enumerate(vals):
                it = QTableWidgetItem(txt)
                it.setFlags(it.flags() & ~Qt.ItemFlag.ItemIsEditable)
                if err_msg and c_idx == 1:
                    it.setToolTip(err_msg)
                self.table.setItem(r_idx, c_idx, it)


class StudioWorkspaceManager(QWidget):
    """Studio spatial workspace orchestrator unifying TopBar, 3D Viewport, Outliner, Properties, Analytics, and Export."""

    workspaceChanged = Signal(str)
    pareto3dUpdated = Signal(object)
    timelineMorphUpdated = Signal(dict)
    probePointReceived = Signal(dict)
    solverStateChanged = Signal(str)
    solverError = Signal(str)
    vlmEvaluated = Signal(dict)
    cfdAuditFinished = Signal(dict)
    paretoReranked = Signal(object)
    projectLoaded = Signal(str)
    projectSaved = Signal(str)
    _cfdStatusEvent = Signal(int, str, str)

    def __init__(
        self,
        job: JobConfig | None = None,
        parent: QWidget | None = None,
        *,
        dark_mode: bool = True,
        viewport: QWidget | None = None,
        state_path: Path | str | None = None,
        auto_persist_state: bool | None = None,
        auto_eval_vlm_on_start: bool | None = None,
    ) -> None:
        """Construct the multi-workspace Studio shell and wire all cross-editor signals."""
        super().__init__(parent)
        self.setObjectName("StudioWorkspaceManager")
        self.setAcceptDrops(True)
        self._import_snapshot: tuple[dict[str, Any], list[float] | None] | None = None
        self.resize(1400, 860)
        self.setMinimumSize(900, 560)
        self._dark_mode = bool(dark_mode)
        self._job: JobConfig = job if job is not None else JobConfig()
        self._active_workspace: str = "Modeling"
        self._hosts_by_name: dict[str, DetachablePanelHost] = {}
        self.last_probe_point: dict[str, Any] | None = None

        self._state_path: Path = Path(state_path) if state_path is not None else default_workspace_state_path()
        if auto_persist_state is None:
            self._auto_persist_state: bool = (state_path is not None) or (
                not is_headless_qt() and "PYTEST_CURRENT_TEST" not in os.environ
            )
        else:
            self._auto_persist_state = bool(auto_persist_state)
        if auto_eval_vlm_on_start is None:
            self._auto_eval_vlm_on_start = not is_headless_qt() and "PYTEST_CURRENT_TEST" not in os.environ
        else:
            self._auto_eval_vlm_on_start = bool(auto_eval_vlm_on_start)
        self._used_state_fallback: bool = False
        self._resources_closed: bool = False
        self._vlm_request_seq: int = 0
        self._active_design_vector: list[float] | None = None
        self._last_vlm_payload: dict[str, Any] | None = None
        self._last_cfd_results: list[BatchCfdCandidateResult] = []
        self._last_cfd_rows: list[dict[str, Any]] = []
        self._last_cfd_vtu_paths: list[Path | None] = []
        self._nsga2_log_offset: int = 0
        self._custom_shortcuts: dict[str, str] = dict(DEFAULT_SHORTCUTS)
        self._recent_projects: list[str] = []
        self._t_panel_width: int = 42
        self._n_panel_width: int = 220
        self._last_splitter_sizes: dict[str, list[int]] = WorkspaceState.factory_defaults().splitters

        apply_studio_theme(self, dark_mode=self._dark_mode)

        root = QVBoxLayout(self)
        root.setContentsMargins(0, 0, 0, 0)
        root.setSpacing(0)

        # -- TopBar Unifiée 32 px ---------------------------------------- #
        self.top_bar = WorkspaceTopBar(self)
        self.top_bar.workspaceSelected.connect(self.set_workspace)
        root.addWidget(self.top_bar)

        # -- Splitter Principal Horizontal ------------------------------- #
        self.main_splitter = QSplitter(Qt.Orientation.Horizontal, self)
        self.main_splitter.setObjectName("WorkspaceMainSplitter")
        self.main_splitter.setHandleWidth(2)
        self.main_splitter.setChildrenCollapsible(False)

        # Zone gauche : Viewport 3D Studio + tiroir bas CFD Tunnel
        self.center_splitter = QSplitter(Qt.Orientation.Vertical, self.main_splitter)
        self.center_splitter.setObjectName("WorkspaceCenterSplitter")
        self.center_splitter.setHandleWidth(2)
        self.center_splitter.setMinimumWidth(200)
        self.center_splitter.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)

        if viewport is not None:
            self.viewport_studio: Any = viewport
        else:
            from droneopt.desktop.editors import viewport_3d_studio as _vp_mod

            vp_cls = getattr(_vp_mod, "AerodynamicViewportStudio", None) or _vp_mod.Viewport3DStudio
            self.viewport_studio = vp_cls(self._job, self.center_splitter, dark_mode=self._dark_mode)
        self.viewport_studio.setMinimumWidth(200)
        self.center_splitter.addWidget(self.viewport_studio)

        self.cfd_drawer = CfdBatchDrawer()
        self.cfd_drawer_host = DetachablePanelHost("Audit CFD Top N", self.cfd_drawer, parent=self.center_splitter)
        self.cfd_drawer_host.setMinimumWidth(200)
        self.cfd_drawer_host.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Preferred)
        self.cfd_drawer_host.hide()
        self.center_splitter.addWidget(self.cfd_drawer_host)
        self.center_splitter.setStretchFactor(0, 4)
        self.center_splitter.setStretchFactor(1, 1)
        self.main_splitter.addWidget(self.center_splitter)

        # Zone droite : Pile d'éditeurs selon le Workspace actif
        self.right_stack = QStackedWidget(self.main_splitter)
        self.right_stack.setObjectName("WorkspaceRightStack")
        self.right_stack.setMinimumWidth(40)
        self.right_stack.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)

        # Page 0 : Modeling (Outliner haut + Properties bas)
        self.modeling_right_splitter = QSplitter(Qt.Orientation.Vertical, self.right_stack)
        self.modeling_right_splitter.setHandleWidth(2)
        self.modeling_right_splitter.setMinimumWidth(40)
        self.outliner_editor = OutlinerEditor(self._job)
        self.properties_editor = PropertiesEditor(self._job)
        self.outliner_host = DetachablePanelHost("Outliner", self.outliner_editor, show_header=True)
        self.properties_host = DetachablePanelHost("Propriétés", self.properties_editor, show_header=True)
        self.modeling_right_splitter.addWidget(self.outliner_host)
        self.modeling_right_splitter.addWidget(self.properties_host)
        self.modeling_right_splitter.setStretchFactor(0, 3)
        self.modeling_right_splitter.setStretchFactor(1, 5)
        self.right_stack.addWidget(self.modeling_right_splitter)

        # Page 1 : Optimization (AnalyticsDrawer PyQtGraph)
        self.analytics_drawer = AnalyticsDrawer()
        self.analytics_host = DetachablePanelHost("Tiroir Analytique", self.analytics_drawer, show_header=False)
        self.analytics_host.setMinimumWidth(40)
        self.analytics_drawer.detachRequested.connect(self.analytics_host.toggle_detach)
        self.right_stack.addWidget(self.analytics_host)

        # Page 2 : CFD Tunnel (Bandeau inspection compact 12 %)
        self.cfd_side_panel = QFrame(self.right_stack)
        self.cfd_side_panel.setObjectName("CfdTunnelSidePanel")
        self.cfd_side_panel.setMinimumWidth(40)
        self.cfd_side_panel.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Expanding)
        self.cfd_side_panel.setStyleSheet("background-color: #303030; border-left: 1px solid #222222;")
        cfd_side_layout = QVBoxLayout(self.cfd_side_panel)
        cfd_side_layout.setContentsMargins(6, 8, 6, 8)
        cfd_side_layout.setSpacing(6)
        lbl_cfd_side = QLabel("Champs CFD", self.cfd_side_panel)
        lbl_cfd_side.setMinimumWidth(36)
        lbl_cfd_side.setStyleSheet("color: #E6E6E6; font-weight: 700; font-size: 11px;")
        cfd_side_layout.addWidget(lbl_cfd_side)
        self.combo_tunnel_scalar = QComboBox(self.cfd_side_panel)
        self.combo_tunnel_scalar.addItems(
            ["Cp", "Pressure_Coefficient", "Mach", "Velocity_Magnitude", "Pressure", "y+"]
        )
        self.combo_tunnel_scalar.setMinimumWidth(36)
        cfd_side_layout.addWidget(self.combo_tunnel_scalar)

        self.btn_load_vtu = QPushButton("Ouvrir .vtu", self.cfd_side_panel)
        self.btn_load_vtu.setObjectName("TunnelLoadVtuBtn")
        self.btn_load_vtu.setMinimumWidth(36)
        self.btn_load_vtu.clicked.connect(lambda: self._on_browse_vtu_clicked())
        cfd_side_layout.addWidget(self.btn_load_vtu)

        self.chk_slice = QCheckBox("Plan coupe", self.cfd_side_panel)
        self.chk_slice.setMinimumWidth(36)
        self.chk_slice.toggled.connect(lambda _c: self._on_tunnel_slice_changed())
        cfd_side_layout.addWidget(self.chk_slice)
        self.combo_slice_axis = QComboBox(self.cfd_side_panel)
        self.combo_slice_axis.addItems(["X", "Y", "Z"])
        self.combo_slice_axis.setMinimumWidth(36)
        self.combo_slice_axis.currentIndexChanged.connect(lambda _i: self._on_tunnel_slice_changed())
        cfd_side_layout.addWidget(self.combo_slice_axis)
        self.slider_slice_pos = QSlider(Qt.Orientation.Horizontal, self.cfd_side_panel)
        self.slider_slice_pos.setRange(0, 100)
        self.slider_slice_pos.setValue(50)
        self.slider_slice_pos.setMinimumWidth(36)
        self.slider_slice_pos.valueChanged.connect(lambda _v: self._on_tunnel_slice_changed())
        cfd_side_layout.addWidget(self.slider_slice_pos)

        self.chk_streamlines = QCheckBox("Streamlines", self.cfd_side_panel)
        self.chk_streamlines.setMinimumWidth(36)
        self.chk_streamlines.toggled.connect(self._on_tunnel_streamlines_toggled)
        cfd_side_layout.addWidget(self.chk_streamlines)

        self.chk_isosurface = QCheckBox("Iso-surface", self.cfd_side_panel)
        self.chk_isosurface.setMinimumWidth(36)
        self.chk_isosurface.toggled.connect(lambda _c: self._on_tunnel_isosurface_changed())
        cfd_side_layout.addWidget(self.chk_isosurface)
        self.spin_iso_val = QDoubleSpinBox(self.cfd_side_panel)
        self.spin_iso_val.setRange(-5.0, 5.0)
        self.spin_iso_val.setSingleStep(0.1)
        self.spin_iso_val.setValue(-0.5)
        self.spin_iso_val.setMinimumWidth(36)
        self.spin_iso_val.valueChanged.connect(lambda _v: self._on_tunnel_isosurface_changed())
        cfd_side_layout.addWidget(self.spin_iso_val)

        cfd_side_layout.addStretch(1)
        self.right_stack.addWidget(self.cfd_side_panel)

        # Page 3 : Export & Fab
        self.export_panel = ExportFabPanel(self._job)
        self.export_host = DetachablePanelHost("Export & Fabrication", self.export_panel, show_header=True)
        self.export_host.setMinimumWidth(40)
        self.right_stack.addWidget(self.export_host)

        self.main_splitter.addWidget(self.right_stack)
        root.addWidget(self.main_splitter, stretch=1)

        # -- Dope Sheet / Timeline Interactive (95 px) ------------------- #
        self.timeline_editor = TimelineEditor(self)
        root.addWidget(self.timeline_editor)

        # -- Console Solveurs Repliable --------------------------------- #
        self.solver_console_frame = QFrame(self)
        self.solver_console_frame.setObjectName("SolverConsoleFrame")
        self.solver_console_frame.setStyleSheet(
            "QFrame#SolverConsoleFrame { background-color: #1D1D1D; border-top: 1px solid #222222; }"
        )
        console_vbox = QVBoxLayout(self.solver_console_frame)
        console_vbox.setContentsMargins(8, 4, 8, 4)
        console_vbox.setSpacing(4)
        console_hdr = QHBoxLayout()
        lbl_con = QLabel("Console Solveurs (VLM / NSGA-II / Gmsh / SU2_CFD)", self.solver_console_frame)
        lbl_con.setStyleSheet("color: #CCCCCC; font-size: 11px; font-weight: 700;")
        console_hdr.addWidget(lbl_con)
        console_hdr.addStretch(1)
        self.btn_clear_console = QPushButton("Effacer", self.solver_console_frame)
        self.btn_clear_console.setFixedHeight(20)
        console_hdr.addWidget(self.btn_clear_console)
        console_vbox.addLayout(console_hdr)
        self.solver_console = QPlainTextEdit(self.solver_console_frame)
        self.solver_console.setObjectName("SolverConsoleOutput")
        self.solver_console.setReadOnly(True)
        self.solver_console.setMaximumBlockCount(1500)
        self.solver_console.setFixedHeight(130)
        self.solver_console.setStyleSheet(
            "QPlainTextEdit { background-color: #141414; color: #D4D4D4; border: 1px solid #2B2B2B;"
            " font-family: monospace; font-size: 11px; }"
        )
        self.btn_clear_console.clicked.connect(self.solver_console.clear)
        console_vbox.addWidget(self.solver_console)
        self.solver_console_frame.hide()
        root.addWidget(self.solver_console_frame)

        # -- Barre d'état compacte 22 px (Erreurs visibles) ------------- #
        self.status_bar_frame = QFrame(self)
        self.status_bar_frame.setObjectName("StudioStatusBar")
        self.status_bar_frame.setFixedHeight(22)
        self.status_bar_frame.setStyleSheet(
            "QFrame#StudioStatusBar { background-color: #202020; border-top: 1px solid #181818; }"
        )
        sb_layout = QHBoxLayout(self.status_bar_frame)
        sb_layout.setContentsMargins(10, 1, 10, 1)
        sb_layout.setSpacing(8)
        self.lbl_status_message = QLabel("Prêt", self.status_bar_frame)
        self.lbl_status_message.setObjectName("StudioStatusMessageLabel")
        self.lbl_status_message.setStyleSheet("color: #9E9E9E; font-size: 11px;")
        sb_layout.addWidget(self.lbl_status_message, stretch=1)
        root.addWidget(self.status_bar_frame)

        self._hosts_by_name = {
            "outliner": self.outliner_host,
            "properties": self.properties_host,
            "analytics": self.analytics_host,
            "export": self.export_host,
            "cfd_drawer": self.cfd_drawer_host,
        }

        self._telemetry_timer = QTimer(self)
        self._telemetry_timer.setInterval(1200)
        self._telemetry_timer.timeout.connect(self.top_bar.refresh_telemetry)
        self._telemetry_timer.start()

        self._vlm_debounce_timer = QTimer(self)
        self._vlm_debounce_timer.setSingleShot(True)
        self._vlm_debounce_timer.setInterval(300)
        self._vlm_debounce_timer.timeout.connect(lambda: self.evaluate_vlm())

        self.thread_pool = QThreadPool.globalInstance()
        self._active_workers: set[WorkerRunnable] = set()
        self._solver_state: str = "IDLE"
        self._active_run_dir: Path | None = None
        self._active_nsga2_proc: subprocess.Popen[Any] | None = None
        self._active_nsga2_log: Any = None
        self._optimization_profile: str | None = None
        self._last_pareto_candidates: list[dict[str, Any]] = []
        self._last_hist_csv_sig: tuple[int, int, int] | None = None
        self._poll_timer = QTimer(self)
        self._poll_timer.setInterval(250)
        self._poll_timer.timeout.connect(self._poll_nsga2_progress)

        self._verified_su2: Probe | None = None
        self.cfd_drawer.setup_dialog.inventoryChanged.connect(self._solver_inventory)
        self.cfd_drawer.setup_dialog.declined.connect(self._use_internal)
        self._wire_cross_editors()
        if self._auto_persist_state:
            self.restore_workspace_state()
        else:
            self.set_workspace("Modeling")
        translate_widget_tree(self)
        if self.top_bar.preset_selector.count() > 0 and self.top_bar.preset_selector.itemText(0) == "Préréglages":
            self.top_bar.preset_selector.setItemText(0, tr("Préréglages"))
        if self._auto_eval_vlm_on_start:
            QTimer.singleShot(150, lambda: self.evaluate_vlm())

    def check_solvers(self) -> None:
        """Start the application-level probe without blocking the Qt event loop."""
        self._use_internal()
        self.cfd_drawer.solver_indicator.setText(tr("Vérification CFD…"))
        self.cfd_drawer.setup_dialog.refresh(prompt=True)

    def _use_internal(self) -> None:
        self._solver_inventory({})

    def _solver_inventory(self, inventory: dict[str, Probe]) -> None:
        if self._resources_closed:
            return
        su2 = inventory.get("SU2", Probe("SU2"))
        foam = inventory.get("OpenFOAM", Probe("OpenFOAM"))
        self._verified_su2 = su2
        text = su2.version if su2.ready else "VLM + BEMT"
        if foam.ready:
            text += f" • OpenFOAM ({foam.backend})"
        drawer = self.cfd_drawer
        drawer.solver_indicator.setText(text)
        drawer.solver_indicator.setToolTip(
            tr("Les audits Top N nécessitent SU2. OpenFOAM est disponible pour les cas compatibles.")
            if foam.ready
            else text
        )
        self.properties_editor.combo_cfd_solver.setCurrentText("su2" if su2.ready else "fallback")
        drawer.btn_audit_current.setText(tr("Auditer Géométrie Courante" if su2.ready else "Évaluer en VLM"))
        drawer.btn_launch_batch.setEnabled(su2.ready)
        drawer.btn_launch_batch.setToolTip(tr("Audit RANS" if su2.ready else "Installez SU2 pour auditer le front."))

    @property
    def active_workspace(self) -> str:
        """Return currently active workspace name."""
        return self._active_workspace

    @property
    def job_config(self) -> JobConfig:
        """Return active JobConfig across all studio editors."""
        return self._job

    @property
    def state_path(self) -> Path:
        """Return target JSON path for workspace state persistence."""
        return self._state_path

    @property
    def used_state_fallback(self) -> bool:
        """Return True when last workspace state restore fell back to factory defaults."""
        return self._used_state_fallback

    @property
    def custom_shortcuts(self) -> dict[str, str]:
        """Return configured studio keyboard shortcuts."""
        return dict(self._custom_shortcuts)

    def set_custom_shortcut(self, action: str, key_sequence: str) -> None:
        """Assign a custom keyboard shortcut for a studio action."""
        act = str(action).strip()
        seq = str(key_sequence).strip()
        if act and seq:
            self._custom_shortcuts[act] = seq

    def reset_custom_shortcuts(self) -> None:
        """Restore default studio keyboard shortcuts."""
        self._custom_shortcuts = dict(DEFAULT_SHORTCUTS)

    @property
    def recent_projects(self) -> list[str]:
        """Return recently explored project file paths (most recent first)."""
        return list(self._recent_projects)

    def add_recent_project(self, project_path: Path | str) -> list[str]:
        """Record a project file path at the front of the deduplicated MRU history."""
        cleaned = str(project_path).strip()
        if not cleaned:
            return list(self._recent_projects)
        self._recent_projects = [p for p in self._recent_projects if p != cleaned]
        self._recent_projects.insert(0, cleaned)
        self._recent_projects = self._recent_projects[:MAX_RECENT_PROJECTS]
        return list(self._recent_projects)

    def clear_recent_projects(self) -> None:
        """Clear the recently opened projects list."""
        self._recent_projects.clear()

    def _wire_cross_editors(self) -> None:
        self.properties_editor.bind_outliner(self.outliner_editor)
        self.properties_editor.jobChanged.connect(self._on_job_edited)
        self.outliner_editor.visibilityChanged.connect(self._on_outliner_visibility_changed)
        self.outliner_editor.wireframeToggled.connect(self._on_outliner_wireframe_toggled)

        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading):
            self.top_bar.shadingSelected.connect(set_shading)

        shading_sig = getattr(self.viewport_studio, "shadingModeChanged", None)
        if shading_sig is not None and hasattr(shading_sig, "connect"):
            shading_sig.connect(self.top_bar.set_active_shading)

        probe_sig = getattr(self.viewport_studio, "probePointSelected", None)
        if probe_sig is not None and hasattr(probe_sig, "connect"):
            probe_sig.connect(self._on_viewport_probe_selected)

        tool_sig = getattr(self.viewport_studio, "toolChanged", None)
        if tool_sig is not None and hasattr(tool_sig, "connect"):
            tool_sig.connect(self._on_viewport_tool_changed)

        self.combo_tunnel_scalar.currentTextChanged.connect(self._on_tunnel_scalar_changed)

        self.analytics_drawer.candidateHovered.connect(self._on_pareto_candidate_activated)
        self.analytics_drawer.candidateSelected.connect(self._on_pareto_candidate_activated)

        self.timeline_editor.geometryMorphRequested.connect(self._on_timeline_geometry_morph)
        self.timeline_editor.cfdParticlePayloadRequested.connect(self._on_timeline_cfd_particles)

        self.top_bar.profiles.selected.connect(self._select_profile)
        self.analytics_drawer.profiles.selected.connect(self._select_profile)
        self.top_bar.preset_selector.textActivated.connect(self._apply_civil_preset)
        editor = self.properties_editor.import_advanced_editor
        self.top_bar.importDatasheetRequested.connect(self.open_import_datasheet)
        editor.datasheetApplied.connect(self._apply_imported_datasheet)
        editor.rollbackRequested.connect(self._rollback_imported_datasheet)
        overlay = getattr(self.viewport_studio, "set_import_ghost", None)
        if callable(overlay):
            editor.ghostPreviewToggled.connect(overlay)
        self.top_bar.openProjectRequested.connect(lambda: self.load_project())
        self.top_bar.saveProjectRequested.connect(lambda: self.save_project())
        self.top_bar.toggleLogsRequested.connect(self.toggle_solver_console)
        self.top_bar.runSolverToggled.connect(self._on_topbar_run_solver_clicked)
        self.properties_editor.evaluateVlmRequested.connect(lambda: self.evaluate_vlm())
        self.properties_editor.runOptimizationRequested.connect(lambda: self.start_nsga2_optimization())
        self.properties_editor.runCfdAuditRequested.connect(lambda: self.launch_cfd_audit(mode="current"))
        self.analytics_drawer.evaluateVlmRequested.connect(lambda: self.evaluate_vlm())
        self.analytics_drawer.runOptimizationRequested.connect(lambda: self.start_nsga2_optimization())
        self.analytics_drawer.stopOptimizationRequested.connect(self.stop_nsga2_optimization)
        self.cfd_drawer.btn_launch_batch.clicked.connect(lambda: self._on_launch_cfd_batch_clicked())
        self.cfd_drawer.auditCurrentRequested.connect(lambda: self.launch_cfd_audit(mode="current"))
        self.cfd_drawer.loadLatestParetoRequested.connect(lambda: self.load_latest_pareto_run())
        self.cfd_drawer.rerankParetoRequested.connect(self.apply_cfd_reranking)
        self.cfd_drawer.candidateRowSelected.connect(self._on_cfd_table_row_selected)
        self.export_panel.exportError.connect(lambda msg: self._report_error("Export", msg))
        self._cfdStatusEvent.connect(self.cfd_drawer.set_candidate_status, Qt.ConnectionType.QueuedConnection)

        for host in self._hosts_by_name.values():
            host.detachedChanged.connect(lambda _detached: self._apply_splitter_ratios(self._active_workspace))

    def toggle_solver_console(self, visible: bool | None = None) -> bool:
        """Show or hide the bottom real-time solver console."""
        target = (not self.solver_console_frame.isVisible()) if visible is None else bool(visible)
        self.solver_console_frame.setVisible(target)
        if self.top_bar.btn_toggle_logs.isChecked() != target:
            self.top_bar.btn_toggle_logs.blockSignals(True)
            self.top_bar.btn_toggle_logs.setChecked(target)
            self.top_bar.btn_toggle_logs.blockSignals(False)
        return target

    def append_log(self, line: str) -> None:
        """Append one timestamped or solver line to the Studio log console."""
        txt = str(line).rstrip("\r\n")
        if txt:
            self.solver_console.appendPlainText(txt)

    def _set_status_message(self, message: str, *, is_error: bool = False) -> None:
        self.lbl_status_message.setText(tr(message))
        color = "#E05252" if is_error else "#9E9E9E"
        weight = "700" if is_error else "400"
        self.lbl_status_message.setStyleSheet(f"color: {color}; font-size: 11px; font-weight: {weight};")

    def _report_error(self, source: str, message: str, traceback_text: str = "") -> None:
        """Ensure errors never stay silent: log to console, update status bar, emit solverError."""
        summary = f"[{source}] {message}".strip()
        self.append_log(f"[ERREUR] {summary}")
        if traceback_text:
            self.append_log(traceback_text)
        self._set_status_message(summary, is_error=True)
        self.solverError.emit(summary)

    def _on_viewport_probe_selected(self, payload: Mapping[str, Any]) -> None:
        self.last_probe_point = dict(payload)
        self.probePointReceived.emit(dict(payload))

    def _on_viewport_tool_changed(self, tool_key: str) -> None:
        """Keep CFD Tunnel side-panel slice and streamline toggles synchronized with T-Panel."""
        self.chk_slice.blockSignals(True)
        self.chk_streamlines.blockSignals(True)
        try:
            self.chk_slice.setChecked(tool_key == "slice")
            self.chk_streamlines.setChecked(tool_key == "streamlines")
        finally:
            self.chk_slice.blockSignals(False)
            self.chk_streamlines.blockSignals(False)

    def _on_tunnel_scalar_changed(self, scalar_name: str) -> None:
        set_scalar = getattr(self.viewport_studio, "set_cfd_scalar_field", None)
        if callable(set_scalar):
            set_scalar(scalar_name)
        combo = getattr(self.viewport_studio, "combo_scalar_field", None)
        if combo is not None and hasattr(combo, "findText"):
            idx = combo.findText(scalar_name)
            if idx >= 0:
                combo.blockSignals(True)
                combo.setCurrentIndex(idx)
                combo.blockSignals(False)
        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading) and self._active_workspace == "CFD Tunnel":
            set_shading("CFD Physics")

    def _on_browse_vtu_clicked(self) -> None:
        picked, _ = QFileDialog.getOpenFileName(
            self,
            tr("Charger un résultat CFD (.vtu / .vtk)"),
            "runs",
            tr("Fichiers VTU/VTK (*.vtu *.vtk);;Tous les fichiers (*)"),
        )
        if picked:
            self._load_vtu_into_viewport(picked)

    def _on_tunnel_slice_changed(self) -> None:
        fn = getattr(self.viewport_studio, "apply_slice", None)
        if callable(fn):
            try:
                fn(
                    self.combo_slice_axis.currentText() or "X",
                    float(self.slider_slice_pos.value()) / 100.0,
                    visible=bool(self.chk_slice.isChecked()),
                )
            except (RuntimeError, ValueError, KeyError, AttributeError) as exc:
                self._report_error("Slice", str(exc))

    def _on_tunnel_streamlines_toggled(self, checked: bool) -> None:
        fn = getattr(self.viewport_studio, "trigger_streamlines", None)
        if callable(fn):
            try:
                fn(n_seeds=24, visible=bool(checked))
            except (RuntimeError, ValueError, KeyError, AttributeError) as exc:
                self._report_error("Streamlines", str(exc))

    def _on_tunnel_isosurface_changed(self) -> None:
        fn = getattr(self.viewport_studio, "apply_isosurface", None)
        if callable(fn):
            try:
                fn(
                    self.combo_tunnel_scalar.currentText() or "Cp",
                    float(self.spin_iso_val.value()),
                    visible=bool(self.chk_isosurface.isChecked()),
                )
            except (RuntimeError, ValueError, KeyError, AttributeError) as exc:
                self._report_error("Isosurface", str(exc))

    def _select_profile(self, name: str) -> None:
        for bar in (self.top_bar.profiles, self.analytics_drawer.profiles):
            bar.buttons[name].setChecked(True)
        self._optimization_profile = name
        self._set_status_message(f"Priorité de la prochaine optimisation NSGA-II · {name}")

    def _apply_civil_preset(self, name: str) -> None:
        """Load a fresh civil preset into all Studio editors."""
        if name in CIVIL_PRESETS:
            job = CIVIL_PRESETS[name]()
            self._clear_import_snapshot()
            self._last_pareto_candidates.clear()
            self.properties_editor.set_job_config(job)
            self._on_job_edited(job)
            self.top_bar.lbl_project_title.setText(f"droneopt  |  {name}")

    def _on_job_edited(self, updated_job: JobConfig) -> None:
        self._job = updated_job
        self._vlm_request_seq += 1
        self._last_vlm_payload = None
        self._active_design_vector = None
        set_job = getattr(self.viewport_studio, "set_job_config", None)
        if callable(set_job):
            set_job(updated_job, reset_camera=False)
        else:
            loader = getattr(self.viewport_studio, "load_candidate_geometry", None)
            if callable(loader):
                loader({"x": [float(v) for v in updated_job.start()], "name": updated_job.name})
        self.outliner_editor.populate_from_job(updated_job)
        self.export_panel.set_job_config(updated_job)
        self.properties_editor.import_advanced_editor.set_active_job(updated_job)
        self._vlm_debounce_timer.start()

    def _on_outliner_visibility_changed(self, item_key: str, visible: bool) -> None:
        vis_fn = getattr(self.viewport_studio, "set_actor_visibility", None)
        if callable(vis_fn):
            vis_fn(item_key, bool(visible))
            return
        actor_map = {
            "wing_surfaces": getattr(self.viewport_studio, "main_surface_actor", None),
            "internal_structure": getattr(self.viewport_studio, "internal_spars_actor", None),
            "cg_markers": getattr(self.viewport_studio, "cg_actor", None),
            "winglets": getattr(self.viewport_studio, "winglets_actor", None),
            "fins": getattr(self.viewport_studio, "fins_actor", None),
            "tail_cone": getattr(self.viewport_studio, "tail_cone_actor", None),
            "prop_hub": getattr(self.viewport_studio, "prop_hub_actor", None),
            "prop_blades": getattr(self.viewport_studio, "prop_blades_actor", None)
            or getattr(self.viewport_studio, "propeller_actor", None),
            "jet_nacelle": getattr(self.viewport_studio, "jet_nacelle_actor", None),
        }
        actor = actor_map.get(item_key)
        if actor is not None and hasattr(actor, "SetVisibility"):
            actor.SetVisibility(bool(visible))
            plotter = getattr(self.viewport_studio, "plotter", None)
            if plotter is not None and hasattr(plotter, "render"):
                plotter.render()

    def _on_outliner_wireframe_toggled(self, item_key: str, wireframe: bool) -> None:
        wf_fn = getattr(self.viewport_studio, "set_actor_wireframe", None)
        if callable(wf_fn):
            wf_fn(item_key, bool(wireframe))
            return
        main_actor = getattr(self.viewport_studio, "main_surface_actor", None)
        if item_key == "wing_surfaces" and main_actor is not None:
            prop = main_actor.GetProperty()
            if wireframe:
                prop.SetRepresentationToWireframe()
            else:
                prop.SetRepresentationToSurface()
            plotter = getattr(self.viewport_studio, "plotter", None)
            if plotter is not None and hasattr(plotter, "render"):
                plotter.render()

    def _dispatch_candidate_to_viewport(self, candidate: Mapping[str, Any]) -> dict[str, Any]:
        payload = dict(candidate)
        raw_x = payload.get("x", payload.get("vector"))
        dna_vec = (
            [float(v) for v in raw_x] if isinstance(raw_x, Sequence) and not isinstance(raw_x, (str, bytes)) else []
        )

        loader = getattr(self.viewport_studio, "load_candidate_geometry", None)
        if callable(loader):
            loader(payload)
        else:
            updater = getattr(self.viewport_studio, "update_from_vector", None)
            if callable(updater) and dna_vec:
                updater(dna_vec, self._job, metrics=payload)
            else:
                hud_updater = getattr(self.viewport_studio, "update_hud_metrics", None)
                if callable(hud_updater):
                    hud_updater(payload)
        return payload

    def _on_pareto_candidate_activated(self, candidate: Mapping[str, Any]) -> None:
        payload = self._dispatch_candidate_to_viewport(candidate)
        raw_x = payload.get("x", payload.get("vector"))
        if isinstance(raw_x, Sequence) and not isinstance(raw_x, (str, bytes)):
            self._active_design_vector = [float(v) for v in raw_x]
        self.pareto3dUpdated.emit(payload)

    def _on_timeline_geometry_morph(self, payload: Mapping[str, Any]) -> None:
        dispatched = self._dispatch_candidate_to_viewport(payload)
        self.timelineMorphUpdated.emit(dispatched)

    def _on_timeline_cfd_particles(self, payload: Mapping[str, Any]) -> None:
        TimelineEditor.dispatch_cfd_particle_step(self.viewport_studio, payload)

    def _set_viewport_panel_visible(self, panel_attr: str, toggle_method: str, visible: bool) -> None:
        """Safely synchronize a viewport T/N panel visibility via duck-typing."""
        panel = getattr(self.viewport_studio, panel_attr, None)
        toggle_fn = getattr(self.viewport_studio, toggle_method, None)

        if panel is not None and hasattr(panel, "isHidden") and hasattr(panel, "setVisible"):
            current_vis = not bool(panel.isHidden())
            if current_vis != visible:
                if callable(toggle_fn):
                    toggle_fn()
                if (not bool(panel.isHidden())) != visible:
                    panel.setVisible(visible)
            return

        state_attr = f"{panel_attr}_visible"
        if hasattr(self.viewport_studio, state_attr):
            current_vis = bool(getattr(self.viewport_studio, state_attr))
            if current_vis != visible and callable(toggle_fn):
                toggle_fn()

    def _apply_splitter_ratios(self, workspace_name: str) -> tuple[int, int]:
        r_left, _r_right = WORKSPACE_RATIOS[workspace_name]
        # Avoid QStackedWidget inactive-page minimumSizeHint clamping narrow panes (e.g. 88% / 12%)
        for idx in range(self.right_stack.count()):
            page = self.right_stack.widget(idx)
            if page is None:
                continue
            if idx == self.right_stack.currentIndex():
                page.setSizePolicy(QSizePolicy.Policy.Preferred, QSizePolicy.Policy.Expanding)
            else:
                page.setSizePolicy(QSizePolicy.Policy.Ignored, QSizePolicy.Policy.Ignored)

        total_w = sum(self.main_splitter.sizes())
        if total_w <= 100:
            total_w = max(1000, self.width())
        left_px = max(200, round(total_w * r_left))
        right_px = max(40, total_w - left_px)
        self.main_splitter.setSizes([left_px, right_px])
        return (left_px, right_px)

    def set_workspace(self, workspace_name: str) -> tuple[int, int]:
        """Switch active workspace layout and apply exact Studio splitter proportions."""
        norm = _WORKSPACE_ALIASES.get(str(workspace_name).strip().lower(), workspace_name)
        if norm not in WORKSPACE_RATIOS:
            raise ValueError(f"Workspace inconnu : {workspace_name!r} (attendu {WORKSPACES})")
        self._active_workspace = norm
        self.top_bar.set_active_workspace(norm)

        page_idx = WORKSPACES.index(norm)
        self.right_stack.setCurrentIndex(page_idx)

        in_cfd = norm == "CFD Tunnel"
        self.cfd_drawer_host.setVisible(in_cfd)
        self.timeline_editor.set_mode(MODE_CFD_PARTICLES if in_cfd else MODE_EVOLUTION)
        if in_cfd:
            self._set_viewport_panel_visible("t_panel", "toggle_t_panel", True)
            self._set_viewport_panel_visible("n_panel", "toggle_n_panel", False)
            total_h = max(600, sum(self.center_splitter.sizes()) or self.height())
            self.center_splitter.setSizes([round(0.78 * total_h), round(0.22 * total_h)])
        else:
            self._set_viewport_panel_visible("n_panel", "toggle_n_panel", False)

        sizes = self._apply_splitter_ratios(norm)
        self.workspaceChanged.emit(norm)
        return sizes

    def _resolve_host(self, target: str | QWidget) -> DetachablePanelHost:
        if isinstance(target, str):
            key = target.strip().lower()
            if key in self._hosts_by_name:
                return self._hosts_by_name[key]
            for host in self._hosts_by_name.values():
                if key in host._title.lower():
                    return host
            raise KeyError(f"Éditeur introuvable : {target!r}")
        for host in self._hosts_by_name.values():
            if target is host or target is host.editor:
                return host
        raise KeyError(f"Hôte détachable introuvable pour {target!r}")

    def detach_editor(self, target: str | QWidget) -> QWidget:
        """Detach the specified editor into a standalone multi-monitor window."""
        host = self._resolve_host(target)
        return host.detach()

    def reattach_editor(self, target: str | QWidget) -> QWidget:
        """Reinsert a floating editor cleanly back into its workspace slot."""
        host = self._resolve_host(target)
        widget = host.reattach()
        self._apply_splitter_ratios(self._active_workspace)
        return widget

    def _read_viewport_panel_state(
        self,
        panel_attr: str,
        width_attr: str,
        default_vis: bool,
        default_width: int,
    ) -> tuple[bool, int]:
        """Safely read T/N panel visibility and width from viewport_studio via duck-typing."""
        panel = getattr(self.viewport_studio, panel_attr, None)
        stored_w = int(getattr(self, width_attr, default_width))
        if panel is not None and hasattr(panel, "isHidden"):
            visible = not bool(panel.isHidden())
            width = stored_w
            if hasattr(panel, "minimumWidth") and hasattr(panel, "maximumWidth"):
                min_w = int(panel.minimumWidth())
                max_w = int(panel.maximumWidth())
                if 0 < min_w == max_w < 10000:
                    width = max_w
                elif visible and self.isVisible() and hasattr(panel, "width") and int(panel.width()) > 0:
                    width = int(panel.width())
            elif visible and self.isVisible() and hasattr(panel, "width") and int(panel.width()) > 0:
                width = int(panel.width())
            return (visible, width)

        state_attr = f"{panel_attr}_visible"
        visible = bool(getattr(self.viewport_studio, state_attr, default_vis))
        return (visible, stored_w)

    def _apply_viewport_panel_width(self, panel_attr: str, width_attr: str, width: int) -> None:
        """Apply persisted T/N panel width safely via duck-typing."""
        setattr(self, width_attr, int(width))
        panel = getattr(self.viewport_studio, panel_attr, None)
        if panel is not None and hasattr(panel, "setFixedWidth"):
            panel.setFixedWidth(int(width))
            reposition = getattr(self.viewport_studio, "_reposition_overlays", None)
            if callable(reposition):
                reposition()

    def _read_splitter_sizes(self, name: str, splitter: QSplitter | None) -> list[int]:
        """Read positive QSplitter pane sizes, falling back to last known valid sizes."""
        if splitter is not None:
            sizes = [int(s) for s in splitter.sizes()]
            if len(sizes) >= 2 and sum(sizes) > 0 and all(s > 0 for s in sizes):
                self._last_splitter_sizes[name] = sizes
                return sizes
        return list(self._last_splitter_sizes.get(name, [100, 100]))

    def capture_workspace_state(self) -> WorkspaceState:
        """Capture current QSplitter ratios, T/N panel geometry, shading, shortcuts, and MRU."""
        splitters = {
            "main_splitter": self._read_splitter_sizes("main_splitter", self.main_splitter),
            "center_splitter": self._read_splitter_sizes("center_splitter", self.center_splitter),
            "modeling_right_splitter": self._read_splitter_sizes(
                "modeling_right_splitter", self.modeling_right_splitter
            ),
            "analytics_plots_splitter": self._read_splitter_sizes(
                "analytics_plots_splitter",
                getattr(self.analytics_drawer, "plots_splitter", None),
            ),
        }
        t_vis, t_width = self._read_viewport_panel_state("t_panel", "_t_panel_width", True, 42)
        n_vis, n_width = self._read_viewport_panel_state("n_panel", "_n_panel_width", False, 220)

        shading_mode = str(getattr(self.viewport_studio, "shading_mode", "Solid Clay"))
        if shading_mode not in ("Wireframe", "Solid Clay", "X-Ray", "CFD Physics"):
            shading_mode = "Solid Clay"

        cfd_field = str(
            getattr(self.viewport_studio, "active_cfd_field", "") or self.combo_tunnel_scalar.currentText() or "Cp"
        )

        win_w = max(900, int(self.width()))
        win_h = max(560, int(self.height()))
        return WorkspaceState(
            active_workspace=self._active_workspace,
            dark_mode=self._dark_mode,
            window_size=(win_w, win_h),
            splitters=splitters,
            t_panel_visible=t_vis,
            t_panel_width=t_width,
            n_panel_visible=n_vis,
            n_panel_width=n_width,
            shading_mode=shading_mode,
            cfd_scalar_field=cfd_field,
            custom_shortcuts=dict(self._custom_shortcuts),
            recent_projects=list(self._recent_projects),
            language=get_language(),
        )

    def apply_workspace_state(self, state: WorkspaceState) -> None:
        """Restore a validated ``WorkspaceState`` cleanly across all editors and splitters."""
        self._custom_shortcuts = dict(state.custom_shortcuts)
        self._recent_projects = list(state.recent_projects)
        self._last_splitter_sizes = {k: list(v) for k, v in state.splitters.items()}
        if state.language:
            set_language(state.language)

        if bool(state.dark_mode) != self._dark_mode:
            self._dark_mode = bool(state.dark_mode)
            apply_studio_theme(self, dark_mode=self._dark_mode)

        self.resize(int(state.window_size[0]), int(state.window_size[1]))
        self.set_workspace(state.active_workspace)

        self._apply_viewport_panel_width("t_panel", "_t_panel_width", state.t_panel_width)
        self._apply_viewport_panel_width("n_panel", "_n_panel_width", state.n_panel_width)
        self._set_viewport_panel_visible("t_panel", "toggle_t_panel", state.t_panel_visible)
        self._set_viewport_panel_visible("n_panel", "toggle_n_panel", state.n_panel_visible)

        set_shading = getattr(self.viewport_studio, "set_shading_mode", None)
        if callable(set_shading):
            try:
                set_shading(state.shading_mode)
            except (RuntimeError, ValueError, KeyError, AttributeError):
                pass
        self.top_bar.set_active_shading(state.shading_mode)

        set_cfd_field = getattr(self.viewport_studio, "set_cfd_scalar_field", None)
        if callable(set_cfd_field) and state.cfd_scalar_field:
            try:
                set_cfd_field(state.cfd_scalar_field)
            except (RuntimeError, ValueError, KeyError, AttributeError):
                pass

        splitter_map: dict[str, QSplitter | None] = {
            "main_splitter": self.main_splitter,
            "center_splitter": self.center_splitter,
            "modeling_right_splitter": self.modeling_right_splitter,
            "analytics_plots_splitter": getattr(self.analytics_drawer, "plots_splitter", None),
        }
        for sp_name, sp_widget in splitter_map.items():
            sizes = state.splitters.get(sp_name)
            if (
                sp_widget is not None
                and isinstance(sizes, list)
                and len(sizes) == sp_widget.count()
                and all(s > 0 for s in sizes)
            ):
                sp_widget.setSizes([int(s) for s in sizes])

    def save_workspace_state(self, path: Path | str | None = None) -> Path:
        """Persist current workspace layout, T/N geometry, shading, shortcuts, and MRU to JSON."""
        target = Path(path) if path is not None else self._state_path
        state = self.capture_workspace_state()
        return persist_workspace_state(state, target)

    def restore_workspace_state(
        self,
        path: Path | str | None = None,
    ) -> tuple[WorkspaceState, bool]:
        """Restore workspace state from JSON, falling back cleanly to factory defaults if invalid."""
        target = Path(path) if path is not None else self._state_path
        state, used_fallback = load_workspace_state(target)
        self._used_state_fallback = used_fallback
        self.apply_workspace_state(state)
        return (state, used_fallback)

    def _set_solver_state(
        self,
        state: str,
        *,
        progress: int | None = None,
        message: str | None = None,
    ) -> None:
        norm = str(state).strip().upper()
        self._solver_state = norm
        self.top_bar.set_solver_running(norm == "RUNNING")
        self.analytics_drawer.set_solver_state(norm, progress=progress, message=message)
        self.solverStateChanged.emit(norm)

    def _on_topbar_run_solver_clicked(self) -> None:
        if self._solver_state == "RUNNING":
            self.stop_nsga2_optimization()
        else:
            self.start_nsga2_optimization()

    def save_project(self, filepath: Path | str | None = None) -> Path | None:
        """Persist current JobConfig to a JSON project file and register as recent."""
        if filepath is None:
            picked, _ = QFileDialog.getSaveFileName(
                self,
                "Sauvegarder projet DroneOpt",
                f"{self._job.name or 'projet'}.json",
                "Projets DroneOpt (*.json);;Tous les fichiers (*)",
            )
            if not picked:
                return None
            target = Path(picked)
        else:
            target = Path(filepath)
        try:
            target.parent.mkdir(parents=True, exist_ok=True)
            self._job.to_json(str(target))
            self.add_recent_project(target)
            self.top_bar.lbl_project_title.setText(f"droneopt  |  {self._job.name or target.stem}")
            self._set_status_message(f"Projet sauvegardé : {target}")
            self.append_log(f"[Projet] Sauvegardé -> {target}")
            self.projectSaved.emit(str(target))
            return target
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._report_error("Projet", f"Échec sauvegarde {target}: {exc}")
            return None

    def load_project(self, filepath: Path | str | None = None) -> JobConfig | None:
        """Load a JSON or YAML project and synchronize all Studio editors."""
        if filepath is None:
            picked, _ = QFileDialog.getOpenFileName(
                self,
                "Charger un projet DroneOpt",
                ".",
                "Projets et fiches (*.json *.yaml *.yml *.csv *.tsv *.dat *.txt *.pdf);;Tous les fichiers (*)",
            )
            if not picked:
                return None
            target = Path(picked)
        else:
            target = Path(filepath)
        try:
            filename = target.name if target.suffix else "project.json"
            spec = import_datasheet(target.read_bytes(), filename)
            if spec.draft or spec.kind != "aircraft" or spec.project is None:
                self.open_import_datasheet(target)
                return None
            loaded = JobConfig.from_dict(spec.project)
            self._clear_import_snapshot()
            self._last_pareto_candidates.clear()
            self._job = loaded
            self._active_design_vector = None
            self.properties_editor.set_job_config(loaded)
            self._on_job_edited(loaded)
            self.add_recent_project(target)
            self.top_bar.lbl_project_title.setText(f"droneopt  |  {loaded.name or target.stem}")
            self._set_status_message(f"Projet chargé : {target}")
            self.append_log(f"[Projet] Chargé <- {target}")
            self.projectLoaded.emit(str(target))
            return loaded
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._report_error("Projet", f"Échec chargement {target}: {exc}")
            return None

    def open_import_datasheet(self, path: Path | None = None) -> None:
        """Open an external datasheet in the advanced properties page."""
        if path is None:
            filename, _ = QFileDialog.getOpenFileName(self, "Importer fiche technique…", "", FILE_FILTER)
            if not filename:
                return
            path = Path(filename)
        self.set_workspace("Modeling")
        self.properties_editor.set_active_tab("import_advanced")
        self.properties_editor.import_advanced_editor.load_file(path)

    def dragEnterEvent(self, event: QDragEnterEvent) -> None:
        """Accept supported local files even outside the import page."""
        accept_sheet_drag(event)

    def dropEvent(self, event: QDropEvent) -> None:
        """Route dropped files to the same review path as the Topbar."""
        if (path := accept_sheet_drag(event)) is not None:
            self.open_import_datasheet(path)

    def _clear_import_snapshot(self) -> None:
        """Invalidate rollback when replacing the active project."""
        self._import_snapshot = None
        self.properties_editor.import_advanced_editor.rollback_button.setEnabled(False)

    def _apply_imported_datasheet(self, payload: dict[str, Any]) -> None:
        """Swap validated state across the Studio or restore the original state on failure."""
        editor = self.properties_editor.import_advanced_editor
        previous = self._job.to_dict(), self._active_design_vector
        try:
            candidate = JobConfig.from_dict(payload)
            editor.ghost_checkbox.setChecked(False)
            self.properties_editor.set_job_config(candidate)
            self._on_job_edited(candidate)
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._restore_import_snapshot(*previous)
            self._report_error("Import", str(exc))
            return
        self._import_snapshot = previous
        self._last_pareto_candidates.clear()
        editor.rollback_button.setEnabled(True)
        self._set_status_message("Fiche appliquée · annulation disponible")

    def _restore_import_snapshot(self, payload: dict[str, Any], vector: list[float] | None) -> None:
        """Restore the prior configuration and selected design before the next VLM run."""
        job = JobConfig.from_dict(payload)
        self.properties_editor.set_job_config(job)
        self._on_job_edited(job)
        self._active_design_vector = vector
        loader = getattr(self.viewport_studio, "load_candidate_geometry", None)
        if vector is not None and callable(loader):
            loader({"x": vector, "name": job.name})

    def _rollback_imported_datasheet(self) -> None:
        """Restore the snapshot from the most recent successful injection."""
        if self._import_snapshot is not None:
            self.properties_editor.import_advanced_editor.ghost_checkbox.setChecked(False)
            self._restore_import_snapshot(*self._import_snapshot)
            self._clear_import_snapshot()
            self._set_status_message("Import annulé")

    def evaluate_vlm(self, *, synchronous: bool = False) -> dict[str, Any] | WorkerRunnable:
        """Evaluate VLM flight point, structural CG/SM, and 2D/3D polars off the UI thread."""
        self._vlm_request_seq += 1
        req_seq = self._vlm_request_seq
        job_copy = JobConfig.from_dict(self._job.to_dict())
        x_vec = list(self._active_design_vector) if self._active_design_vector else None
        alpha_ref = float(getattr(job_copy.mission, "alpha_deg", 3.0))

        self._set_status_message("Calcul VLM + polaires en cours...")
        if synchronous:
            try:
                res = evaluate_design_with_polar(job_copy, x=x_vec, alpha_ref_deg=alpha_ref)
                return self._apply_vlm_payload(req_seq, res)
            except (ValueError, RuntimeError, OSError, ArithmeticError, ImportError) as exc:
                self._on_vlm_worker_error(req_seq, str(exc), "")
                return {"valid": False, "error": str(exc)}

        def _vlm_task() -> dict[str, Any]:
            return evaluate_design_with_polar(job_copy, x=x_vec, alpha_ref_deg=alpha_ref)

        worker = WorkerRunnable(_vlm_task)
        self._active_workers.add(worker)
        worker.signals.sig_result.connect(
            lambda res, s=req_seq: self._on_vlm_worker_result(s, res),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.signals.sig_error.connect(
            lambda msg, tb, s=req_seq: self._on_vlm_worker_error(s, msg, tb),
            Qt.ConnectionType.QueuedConnection,
        )
        worker.signals.sig_finished.connect(
            self._on_worker_finished,
            Qt.ConnectionType.QueuedConnection,
        )
        self.thread_pool.start(worker)
        return worker

    def _apply_vlm_payload(self, req_seq: int, payload: Mapping[str, Any]) -> dict[str, Any]:
        if self._resources_closed or req_seq != self._vlm_request_seq:
            return dict(payload)
        data = dict(payload)
        self._last_vlm_payload = data

        vlm_panels = data.get("vlm_panels") if isinstance(data.get("vlm_panels"), Mapping) else None
        update_vlm = getattr(self.viewport_studio, "update_vlm_solution", None)
        if callable(update_vlm):
            update_vlm(data, vlm_panels=vlm_panels)
        else:
            hud_updater = getattr(self.viewport_studio, "update_hud_metrics", None)
            if callable(hud_updater):
                hud_updater(data)

        self.properties_editor.update_vlm_readouts(data)
        self.analytics_drawer.update_vlm_polar(data)
        self.export_panel.set_telemetry_context(metrics=data)

        if bool(data.get("valid", False)):
            cl = float(data.get("CL_cruise", 0.0) or 0.0)
            cd = float(data.get("CD", 0.0) or 0.0)
            ld = float(data.get("finesse", 0.0) or 0.0)
            sm = float(data.get("static_margin_pct", 0.0) or 0.0)
            msg = f"VLM OK | CL={cl:.3f} | CD={cd:.4f} | L/D={ld:.2f} | SM={sm:.1f}%"
            self.append_log(f"[VLM] {msg}")
            self._set_status_message(msg, is_error=False)
            if data.get("polar_error"):
                self.append_log(f"[VLM Polaire avertissement] {data['polar_error']}")
        else:
            err_txt = str(data.get("error", "géométrie invalide"))
            msg = f"VLM invalide : {err_txt}"
            self._report_error("VLM", err_txt)

        if self._solver_state != "RUNNING":
            self.analytics_drawer.set_solver_state("IDLE", message=msg)
        self.vlmEvaluated.emit(data)
        return data

    def _on_vlm_worker_result(self, req_seq: int, result: object) -> None:
        if self._resources_closed:
            return
        if isinstance(result, Mapping):
            self._apply_vlm_payload(req_seq, result)
        elif req_seq == self._vlm_request_seq:
            self._report_error("VLM", "Réponse VLM invalide")

    def _on_vlm_worker_error(self, req_seq: int, message: str, tb: str) -> None:
        if self._resources_closed or req_seq != self._vlm_request_seq:
            return
        self._report_error("VLM", message, tb)
        if self._solver_state != "RUNNING":
            self.analytics_drawer.set_solver_state("ERROR", message=f"Erreur VLM : {message[:36]}")
        payload = {"valid": False, "error": message}
        self.properties_editor.update_vlm_readouts(payload)
        self.vlmEvaluated.emit(payload)

    def _history_df_to_candidates(self, df: pd.DataFrame) -> list[dict[str, Any]]:
        if df.empty:
            return []
        var_keys = keys_for(self._job.param_mode)
        records: list[dict[str, Any]] = []
        for idx, (_, row) in enumerate(df.iterrows()):
            rec: dict[str, Any] = {
                k: (None if pd.isna(v) else (v.item() if hasattr(v, "item") else v)) for k, v in row.items()
            }
            if all(k in rec and rec[k] is not None for k in var_keys):
                rec["x"] = [float(rec[k]) for k in var_keys]
            rec.setdefault("id", f"#{idx + 1:03d}")
            rec.setdefault("status", "VLM OK")
            records.append(rec)
        return records

    def _sync_analytics_from_history(self, hist_df: pd.DataFrame) -> None:
        if hist_df.empty or "gen" not in hist_df.columns:
            return
        conv_rows: list[dict[str, Any]] = []
        for gen_val, grp in hist_df.groupby("gen", sort=True):
            if "valid" in grp.columns:
                valid_mask = grp["valid"].fillna(False).astype(bool)
                valid_grp = grp[valid_mask]
            else:
                valid_grp = grp
            if valid_grp.empty or "finesse" not in valid_grp.columns:
                mean_ld = 0.0
                best_ld = 0.0
            else:
                f_series = pd.to_numeric(valid_grp["finesse"], errors="coerce").dropna()
                mean_ld = float(f_series.mean()) if not f_series.empty else 0.0
                best_ld = float(f_series.max()) if not f_series.empty else 0.0
            conv_rows.append({"gen": int(gen_val), "mean_fitness": mean_ld, "best_ld": best_ld})
        if conv_rows:
            self.analytics_drawer.update_convergence(conv_rows)

    def _close_nsga2_log(self) -> None:
        if self._active_nsga2_log is not None:
            try:
                self._active_nsga2_log.close()
            except OSError:
                pass
            self._active_nsga2_log = None

    def start_nsga2_optimization(
        self,
        *,
        output_dir: Path | str | None = None,
        launch_worker: bool = True,
    ) -> subprocess.Popen[Any] | None:
        """Switch to Optimization workspace and launch NSGA-II in a background subprocess."""
        if self._solver_state == "RUNNING":
            return None
        self.set_workspace("Optimization")
        run_dir = (
            Path(output_dir) if output_dir is not None else Path("runs") / f"studio-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        run_dir.mkdir(parents=True, exist_ok=True)
        stop_file = run_dir / "STOP"
        if stop_file.exists():
            stop_file.unlink()
        job_json = run_dir / "job.json"
        run_job = JobConfig.from_dict(self._job.to_dict())
        if self._optimization_profile:
            run_job.algo.profile = self._optimization_profile
            self.append_log(f"[NSGA-II] Priorité · {run_job.algo.profile}")
        run_job.to_json(str(job_json))

        self._active_run_dir = run_dir
        self._nsga2_log_offset = 0
        self._last_hist_csv_sig = None
        self.append_log(f"[NSGA-II] Démarrage run -> {run_dir}")
        self._set_status_message(f"NSGA-II lancé ({run_dir.name})")
        self._set_solver_state("RUNNING", progress=0, message="NSGA-II en cours...")

        if not launch_worker:
            return None

        log_path = run_dir / "log.txt"
        log_file = log_path.open("w", encoding="utf-8")
        try:
            project_root = runtime_root()
            proc = subprocess.Popen(
                [sys.executable, "-m", "droneopt.run", str(job_json.resolve()), str(run_dir.resolve())],
                cwd=str(project_root),
                stdout=log_file,
                stderr=subprocess.STDOUT,
            )
        except (OSError, subprocess.SubprocessError) as exc:
            log_file.close()
            self._set_solver_state("ERROR", message=f"Erreur lancement : {str(exc)[:36]}")
            return None

        self._active_nsga2_proc = proc
        self._active_nsga2_log = log_file
        self._poll_timer.start()
        return proc

    def _on_worker_finished(self) -> None:
        sender = self.sender()
        for w in list(self._active_workers):
            if w.signals is sender:
                self._active_workers.discard(w)

    def _poll_nsga2_progress(self) -> None:
        if self._active_run_dir is None:
            return
        run_dir = self._active_run_dir
        prog = read_progress(run_dir)
        if prog is not None:
            pm = parse_progress_metrics(prog)
            pct = round(float(pm["fraction"]) * 100.0)
            self.analytics_drawer.set_solver_state(
                "RUNNING",
                progress=pct,
                message=f"Gén {pm['gen']}/{pm['n_gen']} | Valides: {pm['n_valid']}",
            )
            hist_csv = run_dir / "history.csv"
            try:
                st = hist_csv.stat()
            except OSError:
                st = None
            if st is not None and st.st_size > 0:
                sig = (st.st_ino, st.st_mtime_ns, st.st_size)
                if sig != self._last_hist_csv_sig:
                    try:
                        hist_df = read_history_csv(
                            hist_csv,
                            usecols=lambda col: col in {"gen", "valid", "finesse"},
                        )
                        self._sync_analytics_from_history(hist_df)
                        self._last_hist_csv_sig = sig
                    except (OSError, ValueError, KeyError, TypeError, RuntimeError):
                        pass

        log_file = run_dir / "log.txt"
        if log_file.is_file():
            try:
                with open(log_file, encoding="utf-8", errors="replace") as lf:
                    lf.seek(self._nsga2_log_offset)
                    chunk = lf.read()
                    self._nsga2_log_offset = lf.tell()
                for ln in chunk.splitlines():
                    if ln.strip():
                        self.append_log(f"[NSGA-II] {ln}")
            except OSError:
                pass

        if self._active_nsga2_proc is not None:
            rc = self._active_nsga2_proc.poll()
            if rc is not None:
                self._active_nsga2_proc = None
                self._close_nsga2_log()
                err_msg = ""
                if rc != 0:
                    tail = read_run_log_tail(run_dir, max_chars=200)
                    err_msg = tail.splitlines()[-1] if tail.strip() else f"code {rc}"
                self._on_nsga2_finished(rc == 0, run_dir, err_msg)

    def _on_nsga2_finished(self, ok: bool, run_dir: Path, err: str = "") -> None:
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        self._last_hist_csv_sig = None
        if not ok:
            self._set_solver_state("ERROR", message=f"Erreur : {err[:48]}")
            self._report_error("NSGA-II", err or "Échec du processus d'optimisation")
            return

        hist_csv = run_dir / "history.csv"
        if hist_csv.is_file():
            try:
                hist_df = read_history_csv(hist_csv)
                analysis = load_run_analysis(run_dir, hist_df)
                self._sync_analytics_from_history(hist_df)

                front_df = analysis["front"]
                if front_df.empty and not hist_df.empty:
                    valid_df = hist_df[hist_df["valid"]] if "valid" in hist_df.columns else hist_df
                    if "gmax" in valid_df.columns:
                        front_df = valid_df.sort_values("gmax").head(30)
                    else:
                        front_df = valid_df.head(30)

                candidates = self._history_df_to_candidates(front_df)
                self._last_pareto_candidates = candidates
                self.analytics_drawer.update_pareto_front(candidates)
                self.cfd_drawer.populate_rows(candidates[:10])
                self.timeline_editor.load_history_csv(hist_csv)
            except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
                self._set_solver_state("ERROR", message=f"Erreur analyse : {str(exc)[:40]}")
                self._report_error("NSGA-II", f"Erreur analyse post-run : {exc}")
                return

        job_json = run_dir / "job.json"
        if job_json.is_file():
            self.add_recent_project(job_json)

        was_stopped = (run_dir / "STOP").exists()
        if was_stopped:
            self._set_solver_state("STOPPED", message="Optimisation arrêtée")
        else:
            n_pareto = len(self._last_pareto_candidates)
            self._set_solver_state("CONVERGED", progress=100, message=f"Convergé ({n_pareto} Pareto)")

    def stop_nsga2_optimization(self) -> None:
        """Request clean termination of the running NSGA-II worker via STOP sentinel."""
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        if self._active_run_dir is not None and self._active_run_dir.exists():
            try:
                (self._active_run_dir / "STOP").write_text("stop", encoding="utf-8")
            except OSError:
                pass
        self._set_solver_state("STOPPED", message="Arrêt demandé")

    def load_latest_pareto_run(self, runs_root: Path | str = Path("runs")) -> list[dict[str, Any]]:
        """Reload the most recent completed NSGA-II Pareto front from runs_root."""
        root = Path(runs_root)
        completed = list_completed_runs(root)
        if not completed:
            self._set_status_message("Aucun run NSGA-II sauvegardé trouvé dans runs/", is_error=True)
            self.append_log(f"[Pareto] Aucun run complet trouvé dans {root}")
            return []
        run_dir = completed[0]
        try:
            hist_df = read_history_csv(run_dir / "history.csv")
            analysis = load_run_analysis(run_dir, hist_df)
            self._sync_analytics_from_history(hist_df)
            front_df = analysis["front"]
            if front_df.empty and not hist_df.empty:
                valid_df = hist_df[hist_df["valid"]] if "valid" in hist_df.columns else hist_df
                front_df = valid_df.sort_values("gmax").head(30) if "gmax" in valid_df.columns else valid_df.head(30)
            candidates = self._history_df_to_candidates(front_df)
            self._last_pareto_candidates = candidates
            self.analytics_drawer.update_pareto_front(candidates)
            self.cfd_drawer.populate_rows([{**c, "status": "En attente"} for c in candidates[:10]])
            msg = f"Front Pareto chargé : {len(candidates)} candidats ({run_dir.name})"
            self._set_status_message(msg)
            self.append_log(f"[Pareto] {msg}")
            return candidates
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._report_error("Pareto", f"Échec chargement {run_dir.name}: {exc}")
            return []

    def _on_launch_cfd_batch_clicked(self) -> None:
        if not self._last_pareto_candidates and not is_headless_qt() and "PYTEST_CURRENT_TEST" not in os.environ:
            box = QMessageBox(self)
            box.setWindowTitle("Aucun front de Pareto en mémoire")
            box.setText(
                "Aucun front de Pareto n'est actuellement chargé en mémoire.\n"
                "Souhaitez-vous auditer la géométrie courante du viewport ou charger le dernier Pareto sauvegardé ?"
            )
            btn_current = box.addButton("Auditer géométrie courante", QMessageBox.ButtonRole.AcceptRole)
            btn_latest = box.addButton("Charger dernier Pareto", QMessageBox.ButtonRole.ActionRole)
            box.addButton("Annuler", QMessageBox.ButtonRole.RejectRole)
            box.exec()
            clicked = box.clickedButton()
            if clicked is btn_current:
                self.launch_cfd_audit(mode="current")
            elif clicked is btn_latest:
                loaded = self.load_latest_pareto_run()
                if loaded:
                    self.launch_cfd_audit(mode="pareto")
            return
        self.launch_cfd_audit(mode="auto")

    def _use_rans(self, opts: CfdOptions, launch_worker: bool) -> bool:
        if self._verified_su2 is None:
            return True
        if self._verified_su2.ready and opts.preferred_solver != "fallback":
            opts.solver_executable = self._verified_su2.executable
            return True
        self._set_status_message("Mode interne VLM + BEMT — sans calcul RANS")
        if launch_worker:
            self.evaluate_vlm()
        return False

    def launch_cfd_audit(
        self,
        *,
        mode: str = "auto",
        output_dir: Path | str | None = None,
        cfd_options: CfdOptions | None = None,
        launch_worker: bool = True,
    ) -> WorkerRunnable | None:
        """Switch to CFD Tunnel workspace and run Gmsh + SU2_CFD (or fallback) asynchronously."""
        if self._solver_state == "RUNNING":
            return None
        self.set_workspace("CFD Tunnel")

        top_n = max(1, int(self.cfd_drawer.spin_top_n.value()))
        opts = cfd_options if cfd_options is not None else self.properties_editor.get_cfd_options()
        if cfd_options is None and not self._use_rans(opts, launch_worker):
            return None
        use_pareto = mode == "pareto" or (mode == "auto" and bool(self._last_pareto_candidates))
        if use_pareto and not self._last_pareto_candidates:
            loaded = self.load_latest_pareto_run()
            if not loaded:
                self._report_error("CFD", "Aucun front de Pareto disponible pour l'audit Top N.")
                return None

        if use_pareto:
            source = [{**dict(c), "status": "En attente"} for c in self._last_pareto_candidates[:top_n]]
        else:
            start_vec = (
                list(self._active_design_vector)
                if self._active_design_vector
                else [float(v) for v in self._job.start()]
            )
            var_keys = keys_for(self._job.param_mode)
            cand: dict[str, Any] = dict(zip(var_keys, start_vec))
            cand["x"] = start_vec
            cand["id"] = "design_actuel"
            cand["status"] = "En attente"
            if self._last_vlm_payload and self._last_vlm_payload.get("valid"):
                cand["CL_cruise"] = self._last_vlm_payload.get("CL_cruise")
                cand["CD"] = self._last_vlm_payload.get("CD")
            source = [cand]
            self.append_log("[CFD] Audit sur la géométrie courante du viewport (aucun Pareto sélectionné).")

        self.cfd_drawer.btn_rerank_cfd.setEnabled(False)
        self.cfd_drawer.populate_rows(source)
        if self._job.jet.integrated_edf:
            self.append_log("[CFD] Deux EDF intégrées · écoulement externe sans flux moteur. Propulsion calculée séparément.")
        self._set_status_message(f"Audit CFD lancé ({len(source)} candidat(s), solveur={opts.preferred_solver})...")
        self._set_solver_state("RUNNING", progress=5, message="Audit CFD (Gmsh + SU2)...")
        if not launch_worker:
            return None

        out_dir = (
            Path(output_dir)
            if output_dir is not None
            else Path("runs") / f"studio-cfd-{time.strftime('%Y%m%d-%H%M%S')}"
        )
        job_copy = JobConfig.from_dict(self._job.to_dict())
        vlm_metrics = (
            dict(self._last_vlm_payload) if self._last_vlm_payload and self._last_vlm_payload.get("valid") else None
        )
        x_single = list(source[0].get("x", job_copy.start())) if not use_pareto else None

        def _cfd_task(
            progress_callback: Callable[[float, str], None] | None = None,
            log_callback: Callable[[str], None] | None = None,
        ) -> dict[str, Any]:
            """Run the selected CFD workflow off the Qt main thread."""
            if use_pareto:
                payload = run_pareto_cfd_batch(
                    job_copy,
                    source,
                    output_dir=out_dir,
                    top_n=len(source),
                    cfd_options=opts,
                    progress_callback=progress_callback,
                    status_callback=lambda idx, did, st: self._cfdStatusEvent.emit(idx, did, st),
                    log_callback=log_callback,
                )
            else:
                payload = run_single_design_cfd(
                    job_copy,
                    x=x_single,
                    design_id=str(source[0].get("id") or "design_actuel"),
                    metrics=vlm_metrics,
                    output_dir=out_dir,
                    cfd_options=opts,
                    status_callback=lambda st: self._cfdStatusEvent.emit(
                        0, str(source[0].get("id") or "design_actuel"), st
                    ),
                    log_callback=log_callback,
                )
            return {"source": source, "payload": payload, "used_pareto": use_pareto}

        worker = WorkerRunnable(_cfd_task)
        self._active_workers.add(worker)
        worker.signals.sig_progress.connect(self._on_cfd_worker_progress, Qt.ConnectionType.QueuedConnection)
        worker.signals.sig_log.connect(self.append_log, Qt.ConnectionType.QueuedConnection)
        worker.signals.sig_result.connect(self._on_cfd_worker_result, Qt.ConnectionType.QueuedConnection)
        worker.signals.sig_error.connect(self._on_cfd_worker_error, Qt.ConnectionType.QueuedConnection)
        worker.signals.sig_finished.connect(self._on_worker_finished, Qt.ConnectionType.QueuedConnection)
        self.thread_pool.start(worker)
        return worker

    def _on_cfd_worker_progress(self, fraction: float, case_name: str) -> None:
        """Update the Studio solver progress after each CFD case."""
        if not self._resources_closed and self._solver_state == "RUNNING":
            self.analytics_drawer.set_solver_state(
                "RUNNING",
                progress=5 + round(fraction * 90),
                message=f"Audit CFD · {case_name}",
            )

    def _on_cfd_worker_result(self, result: object) -> None:
        if self._resources_closed:
            return
        if isinstance(result, Mapping):
            source = list(result.get("source", []))
            payload = result.get("payload")
            self._on_cfd_audit_finished(True, source, payload)
        else:
            self._on_cfd_audit_finished(False, [], None, "Réponse CFD invalide")

    def _on_cfd_worker_error(self, message: str, tb: str) -> None:
        if self._resources_closed:
            return
        self._report_error("CFD Worker", message, tb)
        self._on_cfd_audit_finished(False, [], None, message)

    def _load_vtu_into_viewport(self, vtu_path: Path | str) -> dict[str, Any] | None:
        loader = getattr(self.viewport_studio, "load_cfd_results", None)
        if not callable(loader):
            return None
        try:
            info = loader(str(vtu_path))
            self.append_log(f"[CFD VTK] Chargé -> {vtu_path}")
            if self.chk_slice.isChecked():
                self._on_tunnel_slice_changed()
            if self.chk_streamlines.isChecked():
                self._on_tunnel_streamlines_toggled(True)
            if self.chk_isosurface.isChecked():
                self._on_tunnel_isosurface_changed()
            return info if isinstance(info, dict) else {}
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._report_error("VTK", f"Impossible de charger {vtu_path}: {exc}")
            return None

    def _on_cfd_table_row_selected(self, row_idx: int) -> None:
        if 0 <= row_idx < len(self._last_cfd_rows):
            raw_x = self._last_cfd_rows[row_idx].get("x")
            if isinstance(raw_x, Sequence) and not isinstance(raw_x, (str, bytes)) and len(raw_x) > 0:
                vec = [float(v) for v in raw_x]
                self._active_design_vector = vec
                if hasattr(self.viewport_studio, "_current_vector"):
                    import numpy as np

                    self.viewport_studio._current_vector = np.asarray(vec, dtype=float)
        if 0 <= row_idx < len(self._last_cfd_vtu_paths):
            vtu = self._last_cfd_vtu_paths[row_idx]
            if vtu is not None and vtu.is_file():
                self._load_vtu_into_viewport(vtu)

    def _on_cfd_audit_finished(
        self,
        ok: bool,
        source: list[dict[str, Any]],
        payload: Any,
        err: str = "",
    ) -> None:
        if not ok or not isinstance(payload, Mapping):
            msg = err or "Échec exécution CFD"
            self._set_solver_state("ERROR", message=f"Erreur CFD : {msg[:42]}")
            self._report_error("CFD", msg)
            return

        results: list[BatchCfdCandidateResult] = list(payload.get("results", []))
        self._last_cfd_results = results
        by_id = {str(getattr(r, "design_id", "")): r for r in results}
        merged_rows: list[dict[str, Any]] = []
        vtu_paths: list[Path | None] = []
        best_vtu: Path | None = None
        first_case_dir: Path | None = None

        for idx, rec in enumerate(source):
            cid = str(rec.get("id") or f"#{idx + 1:03d}")
            row = dict(rec)
            res = by_id.get(cid) or (results[idx] if idx < len(results) else None)
            row_vtu: Path | None = None
            if res is not None:
                row["cl_vlm"] = float(res.cl_vlm) if math.isfinite(float(res.cl_vlm)) else row.get("CL_cruise")
                row["cd_vlm"] = float(res.cd_vlm) if math.isfinite(float(res.cd_vlm)) else row.get("CD")
                row["ld_vlm"] = float(res.ld_vlm) if math.isfinite(float(res.ld_vlm)) else row.get("finesse")
                row["cl_cfd"] = (
                    float(res.cl_cfd) if res.cl_cfd is not None and math.isfinite(float(res.cl_cfd)) else None
                )
                row["cd_cfd"] = (
                    float(res.cd_cfd) if res.cd_cfd is not None and math.isfinite(float(res.cd_cfd)) else None
                )
                row["ld_cfd"] = (
                    float(res.ld_cfd) if res.ld_cfd is not None and math.isfinite(float(res.ld_cfd)) else None
                )
                row["delta_ld_pct"] = res.delta_ld_pct
                row["error_message"] = res.error_message
                if res.status in {"SUCCESS", "SKIPPED"} and not res.cauchy_converged:
                    row["status"] = tr("Non convergé")
                elif res.status == "SUCCESS":
                    row["status"] = tr("Convergé")
                elif res.status == "SKIPPED":
                    row["status"] = tr("Convergé (Cache)")
                else:
                    row["status"] = tr("Erreur")

                if res.folder_path:
                    cpath = Path(res.folder_path)
                    if first_case_dir is None and cpath.is_dir():
                        first_case_dir = cpath
                    picked = select_cfd_result_file(cpath) if cpath.is_dir() else None
                    if picked is not None and picked.get("path"):
                        row_vtu = Path(picked["path"])
                        if best_vtu is None and res.status in {"SUCCESS", "SKIPPED"}:
                            best_vtu = row_vtu
            vtu_paths.append(row_vtu)
            merged_rows.append(row)

        if best_vtu is None:
            best_vtu = next((p for p in vtu_paths if p is not None), None)

        self._last_cfd_rows = merged_rows
        self._last_cfd_vtu_paths = vtu_paths
        self.cfd_drawer.populate_rows(merged_rows)
        has_valid_cfd = any(r.status in {"SUCCESS", "SKIPPED"} and
            (r.cauchy_converged or not self._job.cfd_criteria.require_cauchy_convergence) for r in results)
        self.cfd_drawer.btn_rerank_cfd.setEnabled(bool(self._last_pareto_candidates) and has_valid_cfd)
        self.export_panel.set_telemetry_context(cfd_rows=merged_rows, cfd_case_dir=first_case_dir)

        if best_vtu is not None and best_vtu.is_file():
            self._load_vtu_into_viewport(best_vtu)

        n_ok = int(payload.get("n_success", 0)) + int(payload.get("n_skipped", 0))
        n_fail = int(payload.get("n_failed", 0))
        if n_fail > 0:
            for failed_res in results:
                if failed_res.status != "FAILED":
                    continue
                detail = str(failed_res.error_message or "Solveur CFD en échec")
                if failed_res.folder_path:
                    solver_log = Path(failed_res.folder_path) / "solver.log"
                    if solver_log.is_file() and "log:" not in detail:
                        log_diag = extract_su2_error_summary("", log_path=solver_log)
                        if log_diag:
                            detail = f"{detail} | {log_diag}"
                self.append_log(f"[CFD:{failed_res.design_id}] {detail}")
        if n_ok == 0 and n_fail > 0:
            first_err = next((r.error_message for r in results if r.error_message), "Solveur CFD en échec")
            self.toggle_solver_console(True)
            self._set_solver_state("ERROR", progress=0, message=f"Erreur CFD ({n_fail} échec(s))")
            self._report_error("CFD", str(first_err))
        else:
            pending = sum(r.status in {"SUCCESS", "SKIPPED"} and not r.cauchy_converged for r in results)
            msg = f"Audit CFD terminé ({n_ok - pending} convergé(s), {pending} non convergé(s), {n_fail} échec(s))"
            self._set_status_message(msg, is_error=(n_fail > 0))
            self._set_solver_state("IDLE" if pending or n_fail else "CONVERGED", progress=100, message=msg)

        self.cfdAuditFinished.emit(dict(payload))

    def apply_cfd_reranking(self) -> list[dict[str, Any]]:
        """Re-rank in-memory Pareto candidates using RANS CFD calibration and guardrails."""
        if not self._last_pareto_candidates or not self._last_cfd_results:
            self._set_status_message("Reclassement impossible : Pareto ou résultats CFD manquants.", is_error=True)
            return []
        try:
            ranked_objs, stats = rank_pareto_with_cfd(
                self._last_pareto_candidates,
                self._last_cfd_results,
                criteria=self._job.cfd_criteria,
            )
            by_id = {str(c.get("id") or f"#{i + 1:03d}"): dict(c) for i, c in enumerate(self._last_pareto_candidates)}
            reranked_dicts: list[dict[str, Any]] = []
            for rank_idx, rc in enumerate(ranked_objs, start=1):
                base = dict(by_id.get(rc.candidate_id, {}))
                base["id"] = rc.candidate_id
                base["cfd_rank"] = int(rc.final_rank or rank_idx)
                base["aero_fidelity_score"] = rc.fidelity_score
                base["is_rejected"] = rc.is_rejected
                base["rejection_reason"] = rc.rejection_reason
                base["cl_cfd_calibrated"] = rc.cl_final
                base["cd_cfd_calibrated"] = rc.cd_final
                base["ld_cfd_calibrated"] = rc.ld_final
                if rc.sm_cfd is not None:
                    base["sm_cfd"] = rc.sm_cfd
                reranked_dicts.append(base)
            self._last_pareto_candidates = reranked_dicts
            self.analytics_drawer.update_pareto_front(reranked_dicts)
            if reranked_dicts:
                self._on_pareto_candidate_activated(reranked_dicts[0])
            msg = (
                f"Pareto reclassé selon CFD : {len(reranked_dicts)} candidats "
                f"(ΔCD={stats.get('avg_delta_cd', 0.0):+.4f})"
            )
            self.append_log(f"[Pareto-CFD] {msg}")
            self._set_status_message(msg)
            self.paretoReranked.emit(reranked_dicts)
            return reranked_dicts
        except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
            self._report_error("Reclassement CFD", str(exc))
            return []

    def close_resources(self) -> None:
        """Persist workspace state, stop timers, reattach floating windows, and release VTK plotter."""
        if self._resources_closed:
            return
        self._vlm_request_seq += 1
        if self._vlm_debounce_timer.isActive():
            self._vlm_debounce_timer.stop()
        if self._poll_timer.isActive():
            self._poll_timer.stop()
        if self._active_run_dir is not None and self._solver_state == "RUNNING":
            try:
                (self._active_run_dir / "STOP").write_text("stop", encoding="utf-8")
            except OSError:
                pass
        if self._active_nsga2_proc is not None and self._active_nsga2_proc.poll() is None:
            proc = self._active_nsga2_proc

            def _reap() -> None:
                try:
                    proc.wait(timeout=2)
                except subprocess.TimeoutExpired:
                    proc.terminate()
                    try:
                        proc.wait(timeout=1.5)
                    except subprocess.TimeoutExpired:
                        proc.kill()
                        proc.wait()

            self.thread_pool.start(_reap)
            self._active_nsga2_proc = None
        self._close_nsga2_log()
        if self._auto_persist_state:
            try:
                self.save_workspace_state()
            except OSError:
                pass
        self._resources_closed = True
        if self.cfd_drawer.setup_dialog.worker is not None:
            self.cfd_drawer.setup_dialog.worker.stop.set()
        self.timeline_editor.stop()
        if self._telemetry_timer.isActive():
            self._telemetry_timer.stop()
        for worker in tuple(self._active_workers):
            worker.cancel()
        self._active_workers.clear()
        self.export_panel.cancel_exports()
        for host in self._hosts_by_name.values():
            if host.is_detached:
                host.reattach()
        close_fn = getattr(self.viewport_studio, "close_resources", None)
        if callable(close_fn):
            close_fn()

    def closeEvent(self, event: QCloseEvent) -> None:
        """Release studio resources cleanly on window close."""
        self.close_resources()
        super().closeEvent(event)


WorkspaceOrchestrator = StudioWorkspaceManager
