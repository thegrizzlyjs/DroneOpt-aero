"""Launch Studio or its frozen optimization subprocess."""

import multiprocessing
import runpy
import sys


def main(argv: list[str] | None = None) -> int:
    """Start the interactive Studio after subprocess routing."""
    from droneopt.desktop.launcher import main as launch

    return launch(argv)


if __name__ == "__main__":
    multiprocessing.freeze_support()
    if sys.argv[1:2] == ["-m"] and sys.argv[2:3] in (
        ["droneopt.run"],
        ["droneopt.cfd_runner"],
        ["droneopt.geometry_3d"],
    ):
        module = sys.argv[2]
        del sys.argv[1:3]
        runpy.run_module(module, run_name="__main__")
    elif sys.argv[1:] == ["--smoke-test"]:
        from droneopt.desktop.smoke import check_runtime

        check_runtime()
    else:
        raise SystemExit(main())
