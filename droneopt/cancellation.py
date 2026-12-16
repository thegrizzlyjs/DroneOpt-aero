"""Cooperative cancellation scoped to one calculation, independent of Qt."""

from collections.abc import Iterator
from concurrent.futures import CancelledError
from contextlib import contextmanager
from contextvars import ContextVar
from subprocess import Popen
from threading import Event, Thread

_stop: ContextVar[Event | None] = ContextVar("droneopt_stop", default=None)


@contextmanager
def cancellation_scope(event: Event) -> Iterator[None]:
    """Bind the caller's stop flag until the calculation leaves this worker."""
    token = _stop.set(event)
    try:
        checkpoint()
        yield
    finally:
        _stop.reset(token)


def checkpoint() -> None:
    """Stop at a safe boundary between native calculations."""
    flag = _stop.get()
    if flag is not None and flag.is_set():
        raise CancelledError("Calcul interrompu")


def stop_flag() -> Event | None:
    """Return the active task's flag for asynchronous native process monitoring."""
    return _stop.get()


def reap_detached(process: Popen[bytes]) -> None:
    """Keep a detached process alive until wait() collects its exit status."""
    Thread(target=process.wait, name=f"wait-{process.pid}", daemon=True).start()
