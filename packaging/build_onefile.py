"""Build and independently verify the native DroneOPT executable."""

import argparse
import csv
import hashlib
import os
import subprocess
import sys
import tempfile
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
NAME = {"darwin": "DroneOPT", "win32": "droneopt.exe"}.get(sys.platform, "droneopt")


def checksum(binary: Path) -> str:
    """Return a GNU-compatible SHA-256 manifest line."""
    with binary.open("rb") as stream:
        return f"{hashlib.file_digest(stream, 'sha256').hexdigest()}  {binary.name}\n"


def verify(binary: Path) -> None:
    """Exercise the standalone CLI and NSGA-II worker outside the source tree."""
    from droneopt import __version__
    from droneopt.presets import integrated_twin_edf

    with tempfile.TemporaryDirectory(prefix="verify-droneopt-") as directory:
        work = Path(directory)
        # Keep Windows system directories and Xvfb credentials, without
        # inheriting editable installs, solver paths or the user's settings.
        keep = {
            "SYSTEMROOT",
            "WINDIR",
            "COMSPEC",
            "DISPLAY",
            "XAUTHORITY",
            "LANG",
            "LC_ALL",
            "VTK_DEFAULT_OPENGL_WINDOW",
            "LP_NUM_THREADS",
        }
        env = {k: v for k, v in os.environ.items() if k.upper() in keep}
        env.update(
            PATH=os.defpath,
            HOME=directory,
            USERPROFILE=directory,
            APPDATA=directory,
            LOCALAPPDATA=directory,
            TEMP=directory,
            TMP=directory,
            QT_QPA_PLATFORM="offscreen",
            PYVISTA_OFF_SCREEN="true",
            PYTHONNOUSERSITE="1",
            DRONEOPT_WORKSPACE_STATE=str(work / "workspace.json"),
        )

        failures: list[str] = []

        def run(*args: str) -> str:
            """Capture CLI output and propagate the executable's exit status."""
            start = time.perf_counter_ns()
            env["DRONEOPT_LAUNCH_NS"] = str(start)
            result = subprocess.run(
                [binary, *args], cwd=work, env=env, capture_output=True, timeout=240, encoding="utf-8", errors="replace"
            )
            print(result.stdout, flush=True)
            print(result.stderr, file=sys.stderr, flush=True)
            print(f"{args[0]} wall {(time.perf_counter_ns() - start) / 1e9:.3f} s", flush=True)
            if result.returncode:
                failures.append(f"{args[0]} (code {result.returncode})")
            return result.stdout.strip()

        if "SELF-TEST OK" not in run("--self-test"):
            failures.append("Autotest non validé")
        if run("--version") != __version__:
            failures.append("Version incorrecte")
        job = integrated_twin_edf()
        job.algo.n_workers = 1
        job.algo.pop_size = 4
        job.algo.n_gen = 2
        job.algo.profile = "Docile"
        job.to_json(str(work / "job.json"))
        run("-m", "droneopt.run", "job.json", "run")
        with (work / "run/history.csv").open(encoding="utf-8-sig") as stream:
            rows = list(csv.DictReader(stream))
        if len(rows) != 8 or not any(row["valid"] == "True" for row in rows):
            error = next((row["error"] for row in rows if row.get("error")), "aucun candidat valide")
            raise RuntimeError(f"Échec du processus NSGA-II autonome ({len(rows)} lignes) {error}")
        print("NSGA-II OK · 8 candidats")
        if failures:
            raise RuntimeError(", ".join(failures))


def main() -> None:
    """Compile in a clean private work directory and emit the binary and digest."""
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--verify", action="store_true", help="Tester le binaire sans les sources")
    args = parser.parse_args()
    build = ROOT / "build"
    build.mkdir(exist_ok=True)
    dist = ROOT / "dist"
    with tempfile.TemporaryDirectory(prefix="onefile-", dir=build) as temp:
        stage = build / "candidate"
        subprocess.run(
            [
                sys.executable,
                "-m",
                "PyInstaller",
                "--noconfirm",
                "--workpath",
                temp,
                "--distpath",
                str(stage),
                str(ROOT / "packaging/droneopt.spec"),
            ],
            cwd=ROOT,
            check=True,
        )
        binary = stage / NAME
        manifest = checksum(binary)
        (stage / "SHA256SUMS.txt").write_text(manifest, encoding="utf-8", newline="\n")
        print(f"{binary.stat().st_size} bytes\n{manifest}", end="", flush=True)
        if args.verify:
            verify(binary)
        dist.mkdir(exist_ok=True)
        binary.replace(dist / NAME)
        (stage / "SHA256SUMS.txt").replace(dist / "SHA256SUMS.txt")


if __name__ == "__main__":
    main()
