"""Build and smoke-test the native single executable."""

import csv
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from droneopt.presets import integrated_twin_edf

root = Path(__file__).resolve().parents[1]
name = {"darwin": "DroneOPT", "win32": "droneopt.exe"}.get(sys.platform, "droneopt")
subprocess.run([sys.executable, "-m", "PyInstaller", "--noconfirm", "packaging/droneopt.spec"], cwd=root, check=True)
subprocess.run(
    [root / "dist" / name, "--smoke-test"], env=dict(os.environ, QT_QPA_PLATFORM="offscreen"), check=True, timeout=180
)

# Exercise dynamic optimizer imports in the frozen worker, separately from Qt.

with tempfile.TemporaryDirectory() as directory:
    work = Path(directory)
    job = integrated_twin_edf()
    job.algo.n_workers = 1
    job.algo.pop_size = 4
    job.algo.n_gen = 2
    job.algo.profile = "Docile"
    job.to_json(str(work / "job.json"))
    subprocess.run(
        [root / "dist" / name, "-m", "droneopt.run", work / "job.json", work / "run"],
        cwd=work,
        check=True,
        timeout=180,
    )
    with (work / "run/history.csv").open(encoding="utf-8-sig") as stream:
        results = list(csv.DictReader(stream))
    if len(results) != 8 or not any(row["valid"] == "True" for row in results):
        raise RuntimeError("Frozen NSGA-II worker produced no valid design")
    print("Frozen NSGA-II worker evaluated eight candidates with the Docile priority.")
