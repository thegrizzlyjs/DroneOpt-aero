"""Run the Studio or native diagnostics with python -m droneopt."""

import time

if __name__ == "__main__":
    started = time.perf_counter()
    from .cli import main

    raise SystemExit(main(started=started))
