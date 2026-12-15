"""Native entry point with multiprocessing support."""

import time


def main(argv: list[str] | None = None) -> int:
    """Dispatch application and worker arguments using the shared CLI."""
    started = time.perf_counter()
    import multiprocessing

    multiprocessing.freeze_support()
    from droneopt.cli import main as launch

    return launch(argv, started=started)


if __name__ == "__main__":
    raise SystemExit(main())
