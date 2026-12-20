"""Persistance JSON atomique et repli d'usine de l'espace de travail DroneOpt Studio."""

from __future__ import annotations

import json
import os
import sys
import tempfile
import time
from collections.abc import Mapping, Sequence
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Any

SCHEMA_VERSION: int = 2
MAX_RECENT_PROJECTS: int = 12

VALID_WORKSPACES: tuple[str, ...] = (
    "Modeling",
    "Optimization",
    "CFD Tunnel",
    "Export & Fab",
)
VALID_SHADING_MODES: tuple[str, ...] = (
    "Wireframe",
    "Solid Clay",
    "X-Ray",
    "CFD Physics",
)
VALID_LANGUAGES: tuple[str, ...] = ("fr", "en")

_LANGUAGE_ALIASES: dict[str, str] = {
    "fr": "fr",
    "fra": "fr",
    "french": "fr",
    "français": "fr",
    "francais": "fr",
    "en": "en",
    "eng": "en",
    "english": "en",
    "anglais": "en",
}

DEFAULT_SHORTCUTS: dict[str, str] = {
    "toggle_t_panel": "T",
    "toggle_n_panel": "N",
    "pie_menu": "Z",
    "play_pause": "Space",
    "view_front": "1",
    "view_right": "3",
    "view_top": "7",
    "toggle_ortho": "5",
    "frame_selection": ".",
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

_SHADING_ALIASES: dict[str, str] = {
    "wireframe": "Wireframe",
    "solid": "Solid Clay",
    "solid clay": "Solid Clay",
    "clay": "Solid Clay",
    "xray": "X-Ray",
    "x-ray": "X-Ray",
    "cfd": "CFD Physics",
    "cfd physics": "CFD Physics",
}


def _default_splitters() -> dict[str, list[int]]:
    return {
        "main_splitter": [980, 420],
        "center_splitter": [620, 140],
        "modeling_right_splitter": [260, 440],
        "analytics_plots_splitter": [280, 420],
    }


def _sanitize_int(value: Any, default: int, *, min_val: int, max_val: int) -> int:
    if isinstance(value, bool):
        return default
    try:
        parsed = round(float(value))
    except (TypeError, ValueError, OverflowError):
        return default
    return max(min_val, min(max_val, parsed))


def _sanitize_splitters(raw: Any, defaults: dict[str, list[int]]) -> dict[str, list[int]]:
    if not isinstance(raw, Mapping):
        return {k: list(v) for k, v in defaults.items()}
    sanitized: dict[str, list[int]] = {k: list(v) for k, v in defaults.items()}
    for key, val in raw.items():
        if not isinstance(key, str) or not isinstance(val, Sequence) or isinstance(val, (str, bytes)):
            continue
        cleaned: list[int] = []
        valid = True
        for entry in val:
            if isinstance(entry, bool):
                valid = False
                break
            try:
                num = round(float(entry))
            except (TypeError, ValueError, OverflowError):
                valid = False
                break
            if num < 1:
                valid = False
                break
            cleaned.append(num)
        if valid and len(cleaned) >= 2:
            sanitized[key] = cleaned
    return sanitized


def _sanitize_shortcuts(raw: Any) -> dict[str, str]:
    shortcuts = dict(DEFAULT_SHORTCUTS)
    if not isinstance(raw, Mapping):
        return shortcuts
    for action, seq in raw.items():
        if isinstance(action, str) and isinstance(seq, str):
            act = action.strip()
            key_seq = seq.strip()
            if act and key_seq:
                shortcuts[act] = key_seq
    return shortcuts


def _sanitize_recent_projects(raw: Any) -> list[str]:
    if not isinstance(raw, Sequence) or isinstance(raw, (str, bytes)):
        return []
    seen: set[str] = set()
    recent: list[str] = []
    for item in raw:
        if not isinstance(item, str):
            continue
        cleaned = item.strip()
        if cleaned and cleaned not in seen:
            seen.add(cleaned)
            recent.append(cleaned)
        if len(recent) >= MAX_RECENT_PROJECTS:
            break
    return recent


@dataclass
class WorkspaceState:
    """Serializable configuration of the DroneOpt Studio workspace."""

    schema_version: int = SCHEMA_VERSION
    active_workspace: str = "Modeling"
    dark_mode: bool = True
    window_size: tuple[int, int] = (1400, 860)
    splitters: dict[str, list[int]] = field(default_factory=_default_splitters)
    t_panel_visible: bool = True
    t_panel_width: int = 42
    n_panel_visible: bool = False
    n_panel_width: int = 220
    shading_mode: str = "Solid Clay"
    cfd_scalar_field: str = "Cp"
    custom_shortcuts: dict[str, str] = field(default_factory=lambda: dict(DEFAULT_SHORTCUTS))
    recent_projects: list[str] = field(default_factory=list)
    language: str = "fr"

    @classmethod
    def factory_defaults(cls) -> WorkspaceState:
        """Return clean factory default workspace configuration."""
        return cls()

    def to_dict(self) -> dict[str, Any]:
        """Serialize workspace state into a JSON-compatible dictionary."""
        data = asdict(self)
        data["window_size"] = [int(self.window_size[0]), int(self.window_size[1])]
        return data

    @classmethod
    def from_dict(cls, raw: Any) -> tuple[WorkspaceState, bool]:
        """Deserialize and validate raw state mapping; returns (state, used_fallback)."""
        if not isinstance(raw, Mapping):
            return (cls.factory_defaults(), True)

        sv = raw.get("schema_version")
        if type(sv) is int and sv == 1:
            raw = dict(raw)
            raw.setdefault("active_workspace", raw.get("workspace", "Modeling"))
            raw.setdefault("splitters", raw.get("splitter_sizes", {}))
            raw["schema_version"] = sv = SCHEMA_VERSION
        if isinstance(sv, bool) or not isinstance(sv, int) or sv != SCHEMA_VERSION:
            return (cls.factory_defaults(), True)

        defaults = cls.factory_defaults()
        ws_raw = raw.get("active_workspace", defaults.active_workspace)
        ws_norm = _WORKSPACE_ALIASES.get(str(ws_raw).strip().lower(), str(ws_raw).strip())
        active_workspace = ws_norm if ws_norm in VALID_WORKSPACES else defaults.active_workspace

        dark_raw = raw.get("dark_mode", defaults.dark_mode)
        dark_mode = bool(dark_raw) if isinstance(dark_raw, bool) else defaults.dark_mode

        win_raw = raw.get("window_size")
        if isinstance(win_raw, Sequence) and not isinstance(win_raw, (str, bytes)) and len(win_raw) == 2:
            w = _sanitize_int(win_raw[0], defaults.window_size[0], min_val=900, max_val=7680)
            h = _sanitize_int(win_raw[1], defaults.window_size[1], min_val=560, max_val=4320)
            window_size = (w, h)
        else:
            window_size = defaults.window_size

        splitters = _sanitize_splitters(raw.get("splitters"), defaults.splitters)

        t_vis_raw = raw.get("t_panel_visible", defaults.t_panel_visible)
        t_panel_visible = bool(t_vis_raw) if isinstance(t_vis_raw, bool) else defaults.t_panel_visible
        t_panel_width = _sanitize_int(
            raw.get("t_panel_width", defaults.t_panel_width),
            defaults.t_panel_width,
            min_val=28,
            max_val=120,
        )

        n_vis_raw = raw.get("n_panel_visible", defaults.n_panel_visible)
        n_panel_visible = bool(n_vis_raw) if isinstance(n_vis_raw, bool) else defaults.n_panel_visible
        n_panel_width = _sanitize_int(
            raw.get("n_panel_width", defaults.n_panel_width),
            defaults.n_panel_width,
            min_val=140,
            max_val=420,
        )

        sh_raw = raw.get("shading_mode", defaults.shading_mode)
        sh_norm = _SHADING_ALIASES.get(str(sh_raw).strip().lower(), str(sh_raw).strip())
        shading_mode = sh_norm if sh_norm in VALID_SHADING_MODES else defaults.shading_mode

        cfd_raw = raw.get("cfd_scalar_field", defaults.cfd_scalar_field)
        cfd_scalar_field = (
            str(cfd_raw).strip() if isinstance(cfd_raw, str) and str(cfd_raw).strip() else defaults.cfd_scalar_field
        )

        custom_shortcuts = _sanitize_shortcuts(raw.get("custom_shortcuts"))
        recent_projects = _sanitize_recent_projects(raw.get("recent_projects"))

        lang_raw = raw.get("language", defaults.language)
        lang_norm = _LANGUAGE_ALIASES.get(str(lang_raw).strip().lower(), "")
        language = lang_norm if lang_norm in VALID_LANGUAGES else defaults.language

        state = cls(
            schema_version=SCHEMA_VERSION,
            active_workspace=active_workspace,
            dark_mode=dark_mode,
            window_size=window_size,
            splitters=splitters,
            t_panel_visible=t_panel_visible,
            t_panel_width=t_panel_width,
            n_panel_visible=n_panel_visible,
            n_panel_width=n_panel_width,
            shading_mode=shading_mode,
            cfd_scalar_field=cfd_scalar_field,
            custom_shortcuts=custom_shortcuts,
            recent_projects=recent_projects,
            language=language,
        )
        return (state, False)


def default_workspace_state_path(
    *,
    platform_name: str | None = None,
    env: Mapping[str, str] | None = None,
) -> Path:
    """Resolve the cross-platform user config path for workspace_state.json using pathlib.Path."""
    env_map = os.environ if env is None else env
    override = str(env_map.get("DRONEOPT_WORKSPACE_STATE", "")).strip()
    if override:
        return Path(override).expanduser()

    plat = (platform_name or sys.platform).lower()
    if plat == "darwin":
        base_dir = Path.home() / "Library" / "Application Support" / "droneopt"
    elif plat.startswith("win"):
        appdata = str(env_map.get("APPDATA", "")).strip()
        if appdata:
            base_dir = Path(appdata) / "droneopt"
        else:
            base_dir = Path.home() / "AppData" / "Roaming" / "droneopt"
    else:
        xdg = str(env_map.get("XDG_CONFIG_HOME", "")).strip()
        if xdg:
            base_dir = Path(xdg).expanduser() / "droneopt"
        else:
            base_dir = Path.home() / ".config" / "droneopt"
    return base_dir / "workspace_state.json"


def save_workspace_state(
    state: WorkspaceState,
    path: Path | str | None = None,
) -> Path:
    """Atomically write ``WorkspaceState`` to UTF-8 JSON with Windows-safe replace retries."""
    target = Path(path) if path is not None else default_workspace_state_path()
    target.parent.mkdir(parents=True, exist_ok=True)
    payload = json.dumps(state.to_dict(), indent=2, ensure_ascii=False, allow_nan=False)
    with tempfile.TemporaryDirectory(dir=target.parent) as folder:
        tmp_path = Path(folder) / target.name
        tmp_path.write_text(payload + "\n", encoding="utf-8")
        last_exc: PermissionError | None = None
        for attempt in range(5):
            try:
                tmp_path.replace(target)
                return target
            except PermissionError as exc:
                last_exc = exc
                time.sleep(0.02 * (attempt + 1))
        if last_exc is not None:
            raise last_exc
        tmp_path.replace(target)
    return target


def load_workspace_state(path: Path | str | None = None) -> tuple[WorkspaceState, bool]:
    """Load ``WorkspaceState`` from disk, falling back cleanly to factory defaults on error."""
    target = Path(path) if path is not None else default_workspace_state_path()
    if not target.exists():
        return (WorkspaceState.factory_defaults(), False)
    if not target.is_file():
        return (WorkspaceState.factory_defaults(), True)

    try:
        if target.stat().st_size > 1024**2:
            return (WorkspaceState.factory_defaults(), True)
        raw_text = target.read_text(encoding="utf-8")
        parsed = json.loads(raw_text)
        return WorkspaceState.from_dict(parsed)
    except (OSError, RecursionError, UnicodeDecodeError, json.JSONDecodeError, TypeError, ValueError):
        return (WorkspaceState.factory_defaults(), True)
