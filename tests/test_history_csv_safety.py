"""Regression tests for atomic history.csv writes, DtypeWarning suppression, and Studio polling."""
from __future__ import annotations

import json
import os
import sys
import threading
import warnings
from pathlib import Path
from typing import Any

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

import pandas as pd
import pytest

import droneopt.desktop.workspaces as workspaces_mod
from droneopt.config import JobConfig
from droneopt.desktop.workspaces import StudioWorkspaceManager
from droneopt.optimizer import _write_csv
from droneopt.service import read_history_csv


def test_write_csv_replaces_atomically_without_truncating_inode(tmp_path: Path) -> None:
    """_write_csv swaps a fresh inode via rename and leaves no temp files behind."""
    target = tmp_path / "history.csv"
    df1 = pd.DataFrame({"gen": [0, 0], "valid": [True, True], "finesse": [12.0, 13.5]})
    df2 = pd.DataFrame(
        {
            "gen": [0, 0, 1, 1],
            "valid": [True, True, True, False],
            "finesse": [12.0, 13.5, 14.2, 0.0],
        }
    )

    _write_csv(target, df1)
    assert target.is_file()
    ino1 = target.stat().st_ino

    _write_csv(target, df2)
    ino2 = target.stat().st_ino

    loaded = read_history_csv(target)
    pd.testing.assert_frame_equal(loaded, df2)
    assert list(tmp_path.glob(".*.tmp")) == []
    if os.name == "posix":
        assert ino2 != ino1


def test_read_history_csv_avoids_dtype_warning_on_mixed_columns(tmp_path: Path) -> None:
    """read_history_csv handles mixed valid/invalid rows across chunks without DtypeWarning."""
    csv_path = tmp_path / "history.csv"
    n_rows = 12_000
    rows: dict[str, list[Any]] = {
        "gen": [i // 100 for i in range(n_rows)],
        "finesse": [15.0 + (i % 10) * 0.1 for i in range(n_rows)],
        "valid": [True] * n_rows,
        "battery_position_feasible": [i % 2 == 0 for i in range(n_rows)],
        "error": [""] * n_rows,
    }
    # Add extra numeric filler columns so the CSV exceeds pandas' C-parser chunk buffer.
    for k in range(25):
        rows[f"metric_{k}"] = [float(k) * 0.125] * n_rows

    # Place an invalid row with empty battery_position_feasible and a non-empty error string
    # near the end so chunked inference under default low_memory=True diverges.
    rows["valid"][-5] = False
    rows["finesse"][-5] = 0.0
    rows["battery_position_feasible"][-5] = ""
    rows["error"][-5] = "ValueError: Traînée induite VLM invalide : CDi=-0.27"

    pd.DataFrame(rows).to_csv(csv_path, index=False)

    with warnings.catch_warnings(record=True) as caught_full:
        warnings.simplefilter("always")
        df_full = read_history_csv(csv_path)

    with warnings.catch_warnings(record=True) as caught_poll:
        warnings.simplefilter("always")
        df_poll = read_history_csv(
            csv_path,
            usecols=lambda col: col in {"gen", "valid", "finesse"},
        )

    assert not any(issubclass(w.category, pd.errors.DtypeWarning) for w in caught_full)
    assert not any(issubclass(w.category, pd.errors.DtypeWarning) for w in caught_poll)
    assert len(df_full) == n_rows
    assert set(df_poll.columns) == {"gen", "valid", "finesse"}
    assert len(df_poll) == n_rows


def test_concurrent_write_csv_and_read_history_csv_no_truncation(tmp_path: Path) -> None:
    """Concurrent atomic _write_csv and read_history_csv never observe truncated/empty files."""
    csv_path = tmp_path / "history.csv"
    df_a = pd.DataFrame(
        {
            "gen": [i // 100 for i in range(2_000)],
            "valid": [True] * 2_000,
            "finesse": [16.0] * 2_000,
            "battery_position_feasible": [True] * 2_000,
            "error": [""] * 2_000,
        }
    )
    df_b = pd.DataFrame(
        {
            "gen": [i // 100 for i in range(2_100)],
            "valid": [True] * 2_099 + [False],
            "finesse": [17.0] * 2_099 + [0.0],
            "battery_position_feasible": [True] * 2_099 + [""],
            "error": [""] * 2_099 + ["ValueError: invalid"],
        }
    )
    _write_csv(csv_path, df_a)

    stop_event = threading.Event()
    writer_errors: list[BaseException] = []
    read_lengths: list[int] = []

    def _writer() -> None:
        try:
            for step in range(25):
                _write_csv(csv_path, df_b if step % 2 else df_a)
        except BaseException as exc:  # pragma: no cover - asserted empty
            writer_errors.append(exc)
        finally:
            stop_event.set()

    thread = threading.Thread(target=_writer, daemon=True)
    thread.start()

    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        while not stop_event.is_set() or len(read_lengths) < 25:
            df_read = read_history_csv(
                csv_path,
                usecols=lambda col: col in {"gen", "valid", "finesse"},
            )
            read_lengths.append(len(df_read))

    thread.join(timeout=10.0)
    assert not thread.is_alive()
    assert writer_errors == []
    assert not any(issubclass(w.category, pd.errors.DtypeWarning) for w in caught)
    assert len(read_lengths) >= 25
    assert set(read_lengths).issubset({2_000, 2_100})


def test_poll_nsga2_progress_deduplicates_unchanged_history_csv(
    qtbot,
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """_poll_nsga2_progress skips re-reading unchanged history.csv and filters polled columns."""
    (tmp_path / "progress.json").write_text(
        json.dumps(
            {
                "status": "running",
                "gen": 2,
                "n_gen": 10,
                "evals": 20,
                "n_valid": 19,
                "n_feasible": 12,
            }
        ),
        encoding="utf-8",
    )
    hist_csv = tmp_path / "history.csv"
    df_gen01 = pd.DataFrame(
        {
            "gen": [0, 0, 1, 1],
            "valid": [True, True, True, False],
            "finesse": [12.0, 14.0, 16.0, 0.0],
            "battery_position_feasible": [True, False, True, ""],
            "error": ["", "", "", "ValueError: CDi < 0"],
        }
    )
    _write_csv(hist_csv, df_gen01)

    studio = StudioWorkspaceManager(
        job=JobConfig(name="poll_dedup_test"),
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    qtbot.addWidget(studio)
    studio._active_run_dir = tmp_path

    calls: list[dict[str, Any]] = []
    real_read_history_csv = workspaces_mod.read_history_csv

    def spy_read_history_csv(path: Path | str, *, usecols: Any = None) -> pd.DataFrame:
        calls.append({"path": Path(path), "usecols": usecols})
        return real_read_history_csv(path, usecols=usecols)

    monkeypatch.setattr(workspaces_mod, "read_history_csv", spy_read_history_csv)

    try:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            studio._poll_nsga2_progress()
            studio._poll_nsga2_progress()

        assert len(calls) == 1
        assert callable(calls[0]["usecols"])
        assert calls[0]["usecols"]("gen") is True
        assert calls[0]["usecols"]("valid") is True
        assert calls[0]["usecols"]("finesse") is True
        assert calls[0]["usecols"]("error") is False
        assert studio.analytics_drawer._gens == [0, 1]
        assert studio.analytics_drawer._best_ld == pytest.approx([14.0, 16.0])

        df_gen012 = pd.concat(
            [
                df_gen01,
                pd.DataFrame(
                    {
                        "gen": [2],
                        "valid": [True],
                        "finesse": [18.5],
                        "battery_position_feasible": [True],
                        "error": [""],
                    }
                ),
            ],
            ignore_index=True,
        )
        _write_csv(hist_csv, df_gen012)

        with warnings.catch_warnings(record=True) as caught_2:
            warnings.simplefilter("always")
            studio._poll_nsga2_progress()

        assert len(calls) == 2
        assert studio.analytics_drawer._gens == [0, 1, 2]
        assert studio.analytics_drawer._best_ld == pytest.approx([14.0, 16.0, 18.5])
        assert not any(issubclass(w.category, pd.errors.DtypeWarning) for w in caught + caught_2)
    finally:
        studio.close()
