"""Moteur d'exécution asynchrone non-bloquant sur QThreadPool pour DroneOpt Desktop."""

from __future__ import annotations

import inspect
import traceback
from collections.abc import Callable
from concurrent.futures import CancelledError
from subprocess import SubprocessError
from threading import Event
from typing import Any

from PySide6.QtCore import QObject, QRunnable, Signal, Slot

from droneopt.cancellation import cancellation_scope


class WorkerSignals(QObject):
    """Qt signal carrier emitted from background QThreadPool worker runnables."""

    sig_progress = Signal(float, str)
    sig_log = Signal(str)
    sig_result = Signal(object)
    sig_error = Signal(str, str)
    sig_finished = Signal()


class WorkerRunnable(QRunnable):
    """Generic QRunnable executing a callable off the UI thread with progress/log signals."""

    def __init__(self, fn: Callable[..., Any], *args: Any, **kwargs: Any) -> None:
        """Initialize the runnable with the target callable and its arguments."""
        super().__init__()
        self.setAutoDelete(False)
        self.cancel_event = Event()
        self.fn = fn
        self.args = args
        self.kwargs = dict(kwargs)
        self.signals = WorkerSignals()

    def _build_call_kwargs(self) -> dict[str, Any]:
        """Inject signals/progress_callback/log_callback when explicitly accepted by fn."""
        call_kwargs = dict(self.kwargs)
        try:
            sig = inspect.signature(self.fn)
        except (TypeError, ValueError):
            return call_kwargs

        params = sig.parameters
        positional_names = [
            name
            for name, p in params.items()
            if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
        ]
        already_positional = set(positional_names[: len(self.args)])

        def _should_inject(param_name: str) -> bool:
            """Check whether the parameter is declared and still unbound."""
            return param_name in params and param_name not in call_kwargs and param_name not in already_positional

        if _should_inject("cancel_event"):
            call_kwargs["cancel_event"] = self.cancel_event
        if _should_inject("signals"):
            call_kwargs["signals"] = self.signals
        if _should_inject("progress_callback"):
            call_kwargs["progress_callback"] = self.signals.sig_progress.emit
        if _should_inject("log_callback"):
            call_kwargs["log_callback"] = lambda line: self.signals.sig_log.emit(str(line))

        return call_kwargs

    def cancel(self) -> None:
        """Request cancellation without waiting on the UI thread."""
        self.cancel_event.set()

    @Slot()
    def run(self) -> None:
        """Execute the worker callable in a pool thread and emit result or error signals."""
        try:
            call_kwargs = self._build_call_kwargs()
            with cancellation_scope(self.cancel_event):
                result = self.fn(*self.args, **call_kwargs)
        except CancelledError:
            return
        except (ValueError, RuntimeError, ArithmeticError, OSError, ImportError, SubprocessError) as exc:
            if not self.cancel_event.is_set():
                self.signals.sig_error.emit(str(exc), traceback.format_exc())
        else:
            if not self.cancel_event.is_set():
                self.signals.sig_result.emit(result)
        finally:
            self.signals.sig_finished.emit()
