Contributing to DroneOPT

Contributions focus on civil aeronautics, educational tools, reproducibility, and CAD. Describe the use case, limitations, and baseline measurements in the change request. Respect rights for third-party data, illustrations, and software. Contributions to the original code follow AGPL-3.0-or-later.

Reproducible Environment

Install uv, then run these commands from the repository root.

uv sync --locked
uv run ruff check .
uv run mypy --strict droneopt/ packaging/build_onefile.py
export QT_QPA_PLATFORM=offscreen
uv run pytest -W error --tb=short -v tests/
uv run python -m droneopt --self-test
uv run python packaging/build_onefile.py --verify


On PowerShell, use $env:QT_QPA_PLATFORM = "offscreen". On Linux without a display server, install the GL and Qt libraries listed in the distribution workflow and prefix graphical tests with xvfb-run -a.

Review Rules

⚬ Provide non-regression tests, the seed, and comparison parameters. For any model change, distinguish numerical convergence from experimental validation.
⚬ Use SI units in new calculations. Flag conversions from legacy interfaces in degrees, rpm, Wh, or minutes. The calculation frame has X pointing backward, Y pointing right, and Z pointing up.
⚬ Document the inputs, outputs, units, and exceptions of modified functions. Isolate intermediate files in temporary directories. Keep long-running operations off the main Qt thread.
⚬ Do not version secrets, personal paths, IDE profiles, local results, or binaries. Leave telemetry and installation choices to the user.
⚬ Before tagging, check the three artifacts from the manual trigger, native library licenses, and their corresponding sources. Review history privacy separately before any visibility change.
