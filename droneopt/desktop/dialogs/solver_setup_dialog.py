"""Non-blocking discovery and optional installation of verified CFD solvers."""

from concurrent.futures import CancelledError
from http.client import HTTPException
from subprocess import SubprocessError
from threading import Event
from zipfile import BadZipFile

from PySide6.QtCore import QObject, QRunnable, QThreadPool, Signal, Slot
from PySide6.QtWidgets import (
    QComboBox,
    QDialog,
    QFormLayout,
    QLabel,
    QLineEdit,
    QPlainTextEdit,
    QProgressBar,
    QPushButton,
    QWidget,
)

from droneopt.cancellation import cancellation_scope, checkpoint
from droneopt.desktop.i18n import translate_widget_tree
from droneopt.solvers_manager import SOLVERS, Probe, default_source, discover, register, setup


class _Signals(QObject):
    progress = Signal(int)
    log = Signal(str)
    found = Signal(object)
    finished = Signal(str)


class _Task(QRunnable):
    def __init__(self, solver: str | None) -> None:
        super().__init__()
        self.signals = _Signals()
        self.solver = solver
        self.stop = Event()

    def run(self) -> None:
        """Run probes and downloads off the event thread."""
        error = ""
        try:
            with cancellation_scope(self.stop):
                if self.solver:
                    self.signals.found.emit(setup(self.solver, self.signals.progress.emit, self.signals.log.emit))
                else:
                    for key in SOLVERS:
                        checkpoint()
                        self.signals.log.emit(f"Recherche de {key}…")
                        self.signals.found.emit(discover(key))
        except CancelledError:
            error = "Opération annulée"
        except (OSError, ValueError, BadZipFile, SubprocessError, RuntimeError, HTTPException) as exc:
            error = str(exc)
        finally:
            self.signals.finished.emit(error)


class SolverSetupDialog(QDialog):
    """Offer verified installations without blocking use of internal calculations."""

    inventoryChanged = Signal(object)
    declined = Signal()

    def __init__(self, parent: QWidget) -> None:
        super().__init__(parent)
        self.setWindowTitle("Solveurs CFD facultatifs")
        self.setMinimumWidth(530)
        form = QFormLayout(self)
        self.inventory: dict[str, Probe] = {}
        self.rows: dict[str, QLabel] = {}
        for key in SOLVERS:
            row = QLabel("Non vérifié")
            row.setWordWrap(True)
            self.rows[key] = row
            form.addRow(key, row)
        self.solver = QComboBox()
        self.solver.addItems(list(SOLVERS))
        self.url = QLineEdit()
        self.digest = QLineEdit()
        for readonly in (self.url, self.digest):
            readonly.setReadOnly(True)
        self.space = QLabel()
        self.space.setWordWrap(True)
        self.status = QLabel("Les calculs internes VLM/BEMT restent disponibles.")
        self.status.setWordWrap(True)
        self.bar = QProgressBar()
        self.console = QPlainTextEdit()
        self.console.setReadOnly(True)
        self.console.setMaximumBlockCount(300)
        self.console.setMaximumHeight(135)
        self.start = QPushButton("Installer le solveur sélectionné")
        self.scan = QPushButton("Vérifier à nouveau")
        self.use = QPushButton("Utiliser les solveurs vérifiés")
        self.use.setEnabled(False)
        self.use.clicked.connect(self.accept)
        close = QPushButton("Annuler et continuer avec VLM/BEMT")
        for label, field in (("Choix", self.solver), ("Source", self.url), ("SHA-256", self.digest)):
            form.addRow(label, field)
        for widget in (self.space, self.status, self.bar, self.console, self.scan, self.start, self.use, close):
            form.addRow(widget)
        close.clicked.connect(self.reject)
        self.start.clicked.connect(self._start)
        self.scan.clicked.connect(self.refresh)
        self.worker: _Task | None = None
        self._prompt = False
        self.solver.currentTextChanged.connect(self._defaults)
        self._defaults(self.solver.currentText())
        translate_widget_tree(self)

    def _defaults(self, solver: str) -> None:
        source, digest = default_source(solver)
        self.url.setText(source)
        self.digest.setText(digest)
        self.space.setText(
            "OpenFOAM • Docker requis. Téléchargement de 386 à 478 Mo selon l’architecture. Prévoir de la place pour les couches décompressées."
            if solver == "OpenFOAM"
            else "SU2 8.6.0 recommandé • 59 à 88 Mo installés, prévoir 125 Mo libres. Sur Mac Apple Silicon, le ZIP Intel nécessite Rosetta."
        )
        self.start.setEnabled(
            bool(source) and self.worker is None and not self.inventory.get(solver, Probe(solver)).ready
        )
        if not source:
            self.space.setText(
                "Aucune archive vérifiée pour cette architecture. Utilisez une installation native puis relancez la détection."
            )

    @Slot()
    def refresh(self, *, prompt: bool = False) -> None:
        """Refresh both inventory rows, optionally prompting if SU2 is unavailable."""
        if self.worker is None:
            self._prompt = prompt
            self._launch(None)

    def _start(self) -> None:
        if self.worker is None:
            self._launch(self.solver.currentText())

    def _launch(self, solver: str | None) -> None:
        for widget in (self.solver, self.start, self.scan):
            widget.setEnabled(False)
        self.status.setText("Vérification en cours…" if not solver else "Installation en cours…")
        self._update(-1)
        self.use.setEnabled(False)
        self.worker = _Task(solver)
        signals = self.worker.signals
        signals.progress.connect(self._update)
        signals.log.connect(self.console.appendPlainText)
        signals.found.connect(self._found)
        signals.finished.connect(self._done)
        QThreadPool.globalInstance().start(self.worker)

    @Slot(object)
    def _found(self, result: Probe) -> None:
        if self.worker is None or self.worker.stop.is_set():
            return
        self.inventory[result.solver] = result
        register(result)
        description = " • ".join(filter(None, [result.version, result.backend, result.error]))
        self.rows[result.solver].setText(description)
        self.rows[result.solver].setToolTip(result.executable)
        self.console.appendPlainText(f"{result.solver} — {description} {result.executable}")
        self.inventoryChanged.emit(dict(self.inventory))

    @Slot(str)
    def _done(self, error: str) -> None:
        cancelled = self.worker is None or self.worker.stop.is_set()
        self.worker = None
        self._update(0 if error or cancelled else 100)
        self.solver.setEnabled(True)
        self.scan.setEnabled(True)
        self.use.setEnabled(any(item.ready for item in self.inventory.values()))
        self._defaults(self.solver.currentText())
        su2 = self.inventory.get("SU2", Probe("SU2"))
        msg = error or ("Audit SU2 disponible" if su2.ready else "Audit SU2 indisponible")
        self.status.setText(msg + " — VLM/BEMT disponible.")
        self.console.appendPlainText(self.status.text())
        if self._prompt and not cancelled and not su2.ready:
            self.open()
        self._prompt = False

    def accept(self) -> None:
        """Restore the verified backend after an explicit selection."""
        self.inventoryChanged.emit(dict(self.inventory))
        super().accept()

    def reject(self) -> None:
        """Discard late worker signals and switch immediately to internal evaluation."""
        if self.worker:
            self.worker.stop.set()
        self._prompt = False
        self.declined.emit()
        super().reject()

    @Slot(int)
    def _update(self, value: int) -> None:
        self.bar.setMaximum(0 if value < 0 else 100)
        self.bar.setValue(max(0, value))
