"""Lance DroneOpt dans une fenêtre native macOS sans navigateur."""
from __future__ import annotations

import socket
import subprocess
import sys
import time
import urllib.request
from pathlib import Path


def free_port() -> int:
    """Reserve and return an ephemeral loopback TCP port.

    Returns:
        An available port number on 127.0.0.1.
    """
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return int(sock.getsockname()[1])


def wait_for_server(url: str, timeout: float = 30.0) -> None:
    """Wait until the Streamlit health endpoint responds successfully.

    Args:
        url: Base local server URL.
        timeout: Maximum wait time in seconds.

    Raises:
        RuntimeError: If the server does not become healthy before timeout.
    """
    assert timeout > 0
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        try:
            with urllib.request.urlopen(url + "/_stcore/health", timeout=1) as response:
                if response.status == 200:
                    return
        except Exception:
            time.sleep(0.1)
    raise RuntimeError("Le serveur DroneOpt n'a pas démarré à temps.")


def main() -> int:
    """Launch the Streamlit server and the native macOS desktop window.

    Returns:
        Process exit status.
    """
    try:
        import webview
    except ImportError:
        print(
            "PyWebView n'est pas installé. Installez les dépendances avec : "
            "pip install -r requirements.txt",
            file=sys.stderr,
        )
        return 1

    root = Path(__file__).resolve().parent
    port = free_port()
    url = f"http://127.0.0.1:{port}"
    server = subprocess.Popen(
        [
            sys.executable,
            "-m",
            "streamlit",
            "run",
            str(root / "app.py"),
            "--server.headless=true",
            "--server.address=127.0.0.1",
            f"--server.port={port}",
            "--browser.gatherUsageStats=false",
        ],
        cwd=root,
    )

    try:
        wait_for_server(url)
        window = webview.create_window(
            title="DroneOpt",
            url=url,
            width=1480,
            height=920,
            min_size=(1100, 700),
            text_select=True,
        )
        gui = "cocoa" if sys.platform == "darwin" else None
        webview.start(gui=gui)
        return 0
    except Exception as exc:
        print(f"Erreur du lanceur desktop : {exc}", file=sys.stderr)
        return 1
    finally:
        if server.poll() is None:
            server.terminate()
            try:
                server.wait(timeout=5)
            except subprocess.TimeoutExpired:
                server.kill()


if __name__ == "__main__":
    raise SystemExit(main())
