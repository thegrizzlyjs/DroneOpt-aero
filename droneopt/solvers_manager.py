"""Install verified portable CFD distributions under the current user account."""

import hashlib
import os
import platform
import re
import shutil
import stat
import subprocess
import sys
import tempfile
import time
import urllib.request
import zipfile
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from pathlib import Path
from queue import Empty, Queue
from threading import Thread
from urllib.parse import urlsplit

from .cancellation import checkpoint
from .errors import SolverNotFoundError

SOLVERS = {"SU2": "SU2_CFD", "OpenFOAM": "simpleFoam"}
LEGACY_ROOT = Path.home() / ".droneopt" / "solvers"
ROOT = (
    Path(os.environ.get("LOCALAPPDATA") or Path.home() / "AppData/Local")
    if os.name == "nt"
    else Path.home() / ".local/share"
) / "droneopt/solvers"
LIMIT = 2 * 1024**3


def installed_dirs() -> list[Path]:
    """Only discover published installations, never a partial download."""
    return [
        p.parent
        for base in (ROOT, LEGACY_ROOT)
        for key, name in SOLVERS.items()
        for p in (base / key).rglob(name + (".exe" if os.name == "nt" else ""))
        if p.is_file()
    ]


def environment_dirs() -> list[Path]:
    """Collect configured binary directories without changing the environment."""
    paths = []
    for key in ("SU2_RUN", "SU2_HOME", "FOAM_APPBIN", "WM_PROJECT_DIR", "FOAM_RUN"):
        value = os.environ.get(key)
        if value:
            folder = Path(value).expanduser()
            if folder.is_absolute():
                paths.extend([folder, folder / "bin"])
                if key == "WM_PROJECT_DIR":
                    paths.extend(sorted(folder.glob("platforms/*/bin")))
    return paths


@dataclass(frozen=True)
class Probe:
    """One validated native or container runtime, or a failed discovery."""

    solver: str
    executable: str = ""
    version: str = ""
    backend: str = ""
    error: str = ""
    distribution: str = ""

    @property
    def ready(self) -> bool:
        """Only successful probes may activate CFD controls."""
        return bool(self.executable and not self.error)


def _command(args: list[str], timeout: float = 4) -> str:
    checkpoint()
    try:
        with tempfile.TemporaryDirectory() as work:
            result = subprocess.run(
                args,
                cwd=work,
                timeout=timeout,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT,
                check=False,
            )
        if result.returncode:
            return ""
        raw = result.stdout
        return raw.decode("utf-16-le" if b"\0" in raw else "utf-8", errors="replace")
    except (OSError, subprocess.TimeoutExpired):
        return ""


def _parse(solver: str, exe: str, output: str, backend: str) -> Probe:
    if solver == "SU2":
        match = re.search(r'\bSU2(?:_CFD)?\s+(?:version\s*)?v?(\d+\.\d+(?:\.\d+)?)(?:\s+"[^"\r\n]+")?', output, re.I)
        if not match:
            return Probe(solver, exe, error="Version SU2 non reconnue")
        if tuple(map(int, match[1].split("."))) < (8, 6):
            return Probe(solver, exe, match[0], backend, "Mise à jour recommandée (8.6.0)")
        return Probe(solver, exe, match[0], backend)
    if "simpleFoam" not in output:
        return Probe(solver, exe, error="Échec de simpleFoam -help")
    version = re.search(r"(?:OpenFOAM[- :]+|Version\s*:\s*)v?[0-9][.0-9]*", output, re.I)
    return Probe(solver, exe, version[0] if version else "Version non indiquée", backend)


def probe_native(solver: str, path: Path) -> Probe:
    """Validate help output and version without starting a calculation."""
    exe = str(path.absolute())
    return _parse(solver, exe, _command([exe, "--help" if solver == "SU2" else "-help"]), "natif")


def _packages(solver: str) -> list[Path]:
    key = "su2" if solver == "SU2" else "openfoam"
    if sys.platform == "darwin":
        brew = shutil.which("brew") or next(
            (p for p in ("/opt/homebrew/bin/brew", "/usr/local/bin/brew") if Path(p).is_file()), None
        )
        prefix = _command([brew, "--prefix", key]).strip() if brew else ""
        return [Path(prefix) / "bin"] if prefix.startswith("/") else []
    if sys.platform == "win32":
        winget = shutil.which("winget")
        if winget and _command([winget, "list", "--name", key, "--disable-interactivity", "--no-upgrade"]):
            base = ROOT.parents[1] / "Microsoft/WinGet"
            return [base / "Links", *(base / "Packages").glob(key + "*/**/bin")]
        return []
    for manager, listing in (("apt", ["dpkg-query", "-L"]), ("dnf", ["rpm", "-ql"]), ("pacman", ["pacman", "-Qlq"])):
        if shutil.which(manager) and shutil.which(listing[0]):
            return [
                Path(line).parent
                for line in _command([*listing, key]).splitlines()
                if line.startswith("/") and line.endswith("/" + SOLVERS[solver])
            ]
    return []


def _docker_probe(docker: str) -> Probe:
    command = [docker, "run", "--rm", "--pull=never", "--network=none", FOAM_IMAGE, "bash", "-lc", "simpleFoam -help"]
    return _parse("OpenFOAM", docker, _command(command, 15), "Docker")


def discover(solver: str) -> Probe:
    """Prefer explicit locations, PATH, private installations, then system packages."""
    name = SOLVERS[solver] + (".exe" if os.name == "nt" else "")
    paths = [Path(d) for d in os.get_exec_path() if d and Path(d).is_absolute()]
    seen: set[Path] = set()
    failed = Probe(solver, error="Non détecté")
    for source in (
        environment_dirs,
        lambda: paths,
        installed_dirs,
        system_dirs,
        default_standard_binary_dirs,
        lambda: _packages(solver),
    ):
        for directory in source():
            checkpoint()
            candidate = directory / name
            if candidate.is_file() and candidate.resolve() not in seen:
                seen.add(candidate.resolve())
                result = probe_native(solver, candidate)
                if result.ready:
                    return result
                if not failed.executable:
                    failed = result
    if solver == "OpenFOAM":
        return _container_or_wsl(failed)
    return failed


def _container_or_wsl(failed: Probe) -> Probe:
    solver = failed.solver
    wsl = shutil.which("wsl.exe") if sys.platform == "win32" else None
    if wsl:
        for line in _command([wsl, "--list", "--verbose"]).splitlines():
            match = re.match(r"^\s*\*?\s*(Ubuntu[.\w-]*)\s+.+\s+2\s*$", line, re.I)
            if match:
                output = _command([wsl, "-d", match[1], "-e", "bash", "-lc", "simpleFoam -help"], 10)
                result = _parse(solver, wsl, output, "WSL")
                if result.ready:
                    return Probe(solver, wsl, result.version, "WSL", distribution=match[1])
    docker = shutil.which("docker")
    if docker and _command([docker, "image", "inspect", "--format", "{{.Id}}", FOAM_IMAGE]):
        result = _docker_probe(docker)
        if result.ready:
            return result
    return failed


def register(result: Probe) -> None:
    """Expose a verified native solver to this session and its child processes."""
    if result.solver == "OpenFOAM":
        os.environ.pop("DRONEOPT_FOAM_BACKEND", None)
        os.environ.pop("DRONEOPT_WSL_DISTRO", None)
        if result.ready:
            os.environ["DRONEOPT_FOAM_BACKEND"] = result.backend
            if result.distribution:
                os.environ["DRONEOPT_WSL_DISTRO"] = result.distribution
    if result.ready and result.backend == "natif":
        folder = str(Path(result.executable).parent)
        os.environ["SU2_RUN" if result.solver == "SU2" else "FOAM_APPBIN"] = folder
        os.environ["PATH"] = os.pathsep.join([folder, *(p for p in os.get_exec_path() if p != folder)])


def _extract(archive: Path, target: Path, executable: str) -> Path:
    total = 0
    with zipfile.ZipFile(archive) as source:
        if len(source.infolist()) > 50000:
            raise ValueError("Trop de fichiers")
        for entry in source.infolist():
            checkpoint()
            parts = entry.filename.rstrip("/").split("/")
            total += entry.file_size
            if (
                total > 4 * LIMIT
                or stat.S_ISLNK(entry.external_attr >> 16)
                or any(p in {"", ".", ".."} or "\\" in p or ":" in p or p.endswith((" ", ".")) for p in parts)
            ):
                raise ValueError("Archive non sûre ou trop volumineuse")
            path = target.joinpath(*parts)
            if entry.is_dir():
                path.mkdir(parents=True, exist_ok=True)
                continue
            path.parent.mkdir(parents=True, exist_ok=True)
            with source.open(entry) as src, path.open("xb") as dest:
                while block := src.read(1024**2):
                    checkpoint()
                    dest.write(block)
            if entry.external_attr >> 16 & 0o111 or path.name in {*SOLVERS.values(), "blockMesh", "snappyHexMesh"}:
                path.chmod(0o755)
    name = executable + (".exe" if os.name == "nt" else "")
    matches = [p for p in target.rglob(name) if p.is_file() and p.stat().st_size]
    if len(matches) != 1:
        raise ValueError(f"Un seul exécutable {name} attendu")
    return matches[0].relative_to(target)


def _download(url: str, archive: Path, digest: str, progress: Callable[[int], None]) -> None:
    checksum = hashlib.sha256()
    with urllib.request.urlopen(url, timeout=12) as response, archive.open("wb") as stream:
        if urlsplit(response.geturl()).scheme != "https":
            raise ValueError("Redirection non sécurisée")
        length = int(response.headers.get("Content-Length", 0))
        while chunk := response.read(1024**2):
            checkpoint()
            if stream.tell() + len(chunk) > LIMIT:
                raise ValueError("Archive supérieure à 2 Gio")
            checksum.update(chunk)
            stream.write(chunk)
            progress(min(95, stream.tell() * 95 // length) if length > 0 else -1)
    checkpoint()
    if checksum.hexdigest() != digest.lower():
        raise ValueError("SHA-256 incorrect")


def install(solver: str, url: str, digest: str, progress: Callable[[int], None], *, validate: bool = False) -> Path:
    """Verify a trusted SHA-256 pin before staging a ZIP. Progress is in percent."""
    executable = SOLVERS[solver]
    if urlsplit(url).scheme != "https" or not re.fullmatch("[a-fA-F0-9]{64}", digest):
        raise ValueError("URL HTTPS et SHA-256 de référence requis")
    ROOT.mkdir(parents=True, exist_ok=True)
    final = ROOT / solver
    if final.exists():
        final = final / digest[:16]
        if final.exists():
            raise FileExistsError(f"Installation déjà présente dans {final}")
    if validate and shutil.disk_usage(ROOT).free < 125_000_000:
        raise OSError("Espace disque insuffisant (125 Mo requis)")
    with tempfile.TemporaryDirectory(dir=ROOT) as folder:
        checkpoint()
        archive = Path(folder) / "download.zip"
        _download(url, archive, digest, progress)
        progress(96)
        stage = Path(folder) / "stage"
        relative = _extract(archive, stage, executable)
        if validate:
            result = probe_native(solver, stage / relative)
            if not result.ready:
                raise SolverNotFoundError(result.error)
        checkpoint()
        stage.rename(final)
        progress(100)
        return final / relative


# Upstream release assets, pinned independently of downloaded content.
SU2_ARCHIVES = {
    "linux": (
        "https://github.com/su2code/SU2/releases/download/v8.6.0/SU2_v8.6.0_linux64-omp.zip",
        "b306dcb7e76caec54e376542916aae14a32abd6c2f6fa8b871ec10ffe80b41ac",
    ),
    "darwin": (
        "https://github.com/su2code/SU2/releases/download/v8.6.0/SU2_v8.6.0_macos64.zip",
        "8f3c0abb25de7d11107920935a258475746500808f22949b6c234d1f27833e8a",
    ),
    "win32": (
        "https://github.com/su2code/SU2/releases/download/v8.6.0/SU2_v8.6.0_win64-omp.zip",
        "4bc28b656def415b4d22c8274af2473dd719aa5ebfa6bc1c95c08b1bac26508c",
    ),
}
FOAM_IMAGE = "opencfd/openfoam-default@sha256:33fb575aa9980d2bc42fd58c75ae698c489293ba30c991380fe3f899c622f319"


def default_source(solver: str) -> tuple[str, str]:
    """Return a platform-specific archive or a multi-architecture OCI image and its SHA-256."""
    if solver == "OpenFOAM":
        return FOAM_IMAGE.split("@")[0], FOAM_IMAGE.split(":")[-1]
    architecture = platform.machine().lower()
    if architecture not in ("amd64", "x86_64") and not (
        sys.platform == "darwin" and architecture in ("arm64", "aarch64")
    ):
        return "", ""
    return SU2_ARCHIVES.get(sys.platform, ("", ""))


def _pull(docker: str, log: Callable[[str], None]) -> None:
    lines: Queue[str | None] = Queue()
    with subprocess.Popen(
        [docker, "pull", FOAM_IMAGE],
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace",
    ) as proc:

        def _read() -> None:
            assert proc.stdout is not None
            try:
                for line in proc.stdout:
                    lines.put(line.strip())
            finally:
                lines.put(None)

        reader = Thread(target=_read, daemon=True)
        reader.start()
        deadline = time.monotonic() + 1800
        try:
            while True:
                checkpoint()
                if time.monotonic() > deadline:
                    raise TimeoutError("Délai Docker dépassé")
                try:
                    line = lines.get(timeout=0.15)
                except Empty:
                    continue
                if line is None:
                    break
                log(line)
            if proc.wait(timeout=5):
                raise RuntimeError("Échec du téléchargement Docker")
        finally:
            if proc.poll() is None:
                proc.kill()
            reader.join(timeout=2)


def provision(
    solver: str, url: str, digest: str, progress: Callable[[int], None], *, log: Callable[[str], None] | None = None
) -> str:
    """Pull a digest-pinned OpenFOAM image or stage a private native ZIP."""
    checkpoint()
    if solver not in SOLVERS or not url or (url, digest) != default_source(solver):
        raise ValueError("Source non approuvée pour cette plateforme")
    if solver == "OpenFOAM":
        docker = shutil.which("docker")
        if not docker:
            raise SolverNotFoundError("Docker absent. Démarrez Docker ou continuez avec VLM/BEMT.")
        progress(-1)
        if log is None:
            subprocess.run([docker, "pull", FOAM_IMAGE], timeout=1800, check=True, capture_output=True)
        else:
            _pull(docker, log)
        progress(100)
        return FOAM_IMAGE
    return str(install(solver, url, digest, progress, validate=True))


def setup(solver: str, progress: Callable[[int], None], log: Callable[[str], None]) -> Probe:
    """Provision a pinned distribution and recheck the published executable."""
    source, digest = default_source(solver)
    log("Source vérifiée dans le catalogue local — " + source)

    def _progress(value: int) -> None:
        if value == 96:
            log("SHA-256 conforme. Extraction dans un répertoire temporaire.")
        progress(min(value, 98))

    path = provision(solver, source, digest, _progress, log=log)
    checkpoint()
    log("Vérification de la commande d’aide…")
    result = (
        _docker_probe(shutil.which("docker") or "docker") if solver == "OpenFOAM" else probe_native(solver, Path(path))
    )
    if not result.ready:
        raise SolverNotFoundError(result.error)
    checkpoint()
    progress(100)
    return result


def system_dirs() -> list[Path]:
    """Discover OpenFOAM package layouts and Windows App Paths registrations."""
    paths = [Path(os.environ[key]) for key in ("FOAM_APPBIN", "FOAM_USER_APPBIN") if os.environ.get(key)]
    if sys.platform == "win32":
        import winreg

        for hive in (winreg.HKEY_CURRENT_USER, winreg.HKEY_LOCAL_MACHINE):
            for name in SOLVERS.values():
                try:
                    key = rf"SOFTWARE\Microsoft\Windows\CurrentVersion\App Paths\{name}.exe"
                    paths.append(Path(winreg.QueryValue(hive, key).strip('"')).parent)
                except OSError:
                    continue
    else:
        for root in (Path("/opt"), Path("/usr/lib/openfoam")):
            paths.extend(root.glob("openfoam*/platforms/*/bin"))
    return paths


def default_standard_binary_dirs(
    platform_name: str | None = None,
    *,
    env: Mapping[str, str] | None = None,
) -> list[Path]:
    """Return ordered standard installation directories for Gmsh, SU2, and MPI across OSes."""
    env_map = os.environ if env is None else env
    plat = (platform_name or sys.platform).lower()
    candidates: list[Path] = []

    for var_name in ("SU2_RUN", "GMSH_BIN_DIR", "MSMPI_BIN"):
        raw = env_map.get(var_name, "").strip()
        if raw:
            candidates.append(Path(raw))
    for var_name in ("SU2_HOME", "MPI_HOME"):
        raw = env_map.get(var_name, "").strip()
        if raw:
            candidates.append(Path(raw) / "bin")

    if plat == "darwin":
        candidates.extend(
            [
                Path("/opt/homebrew/bin"),
                Path("/usr/local/bin"),
                Path("/opt/local/bin"),
                Path("/opt/su2/bin"),
                Path("/Applications/Gmsh.app/Contents/MacOS"),
                Path.home() / "Applications" / "Gmsh.app" / "Contents" / "MacOS",
            ]
        )
    elif plat.startswith("win"):
        prog_files = Path(env_map.get("ProgramFiles", "C:/Program Files"))
        prog_files_x86 = Path(env_map.get("ProgramFiles(x86)", "C:/Program Files (x86)"))
        local_app_data = Path(env_map.get("LOCALAPPDATA", str(Path.home() / "AppData" / "Local")))
        candidates.extend(
            [
                prog_files / "SU2" / "bin",
                prog_files / "SU2",
                prog_files / "Gmsh",
                prog_files_x86 / "Gmsh",
                prog_files / "Microsoft MPI" / "Bin",
                prog_files / "MPICH2" / "bin",
                prog_files / "Intel" / "oneAPI" / "mpi" / "latest" / "bin",
                local_app_data / "Programs" / "SU2" / "bin",
                local_app_data / "Programs" / "Gmsh",
            ]
        )
    else:
        candidates.extend(
            [
                Path("/usr/local/bin"),
                Path("/usr/bin"),
                Path("/opt/su2/bin"),
                Path("/opt/gmsh/bin"),
                Path("/snap/bin"),
                Path.home() / ".local" / "bin",
            ]
        )

    deduped: list[Path] = []
    seen: set[str] = set()
    for entry in candidates:
        key = str(entry)
        if key not in seen:
            seen.add(key)
            deduped.append(entry)
    return deduped


def quick_inventory(timeout_s: float = 0.6) -> dict[str, Probe]:
    """Probe local executables within a shared time budget, without provisioning."""
    deadline = time.monotonic() + timeout_s
    dirs = environment_dirs() + [Path(d) for d in os.get_exec_path() if Path(d).is_absolute()]
    dirs.extend(installed_dirs())
    results = {}
    for solver, name in SOLVERS.items():
        results[solver] = Probe(solver, error="Absent ou non vérifié")
        for directory in dirs:
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            exe = directory / (name + (".exe" if os.name == "nt" else ""))
            if exe.is_file():
                flag = "--help" if solver == "SU2" else "-help"
                probe = _parse(solver, str(exe), _command([str(exe), flag], min(remaining, timeout_s / 2)), "natif")
                if probe.ready:
                    results[solver] = probe
                    break
    return results
