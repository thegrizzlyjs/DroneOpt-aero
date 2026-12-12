"""Profile and solver installation regression tests."""

import hashlib
import io
import os
import zipfile

import pytest

from droneopt import solvers_manager as manager
from droneopt.presets import endurance_twin_boom, fast_reflex, fpv_blended_pusher, integrated_twin_edf, stable_glider
from droneopt.selection import PROFILE_WEIGHTS, select_profile


def test_decisions():
    base = {
        "CL_cruise": 0.5,
        "CD_cruise": 0.03,
        "CLmax_wing": 1,
        "v_cruise": 14,
        "eta_prop": 0.5,
        "cnb": 0.1,
        "static_margin_pct": 4,
    }
    rows = [base, dict(base, cnb=0.2, static_margin_pct=8), dict(base, v_cruise=25), dict(base, eta_prop=0.9)]
    assert select_profile(rows, "Docile") == 1
    assert select_profile(rows, "Autonomie") == 3
    assert select_profile(rows, "Vitesse") == 2
    assert select_profile([dict(base, is_rejected=True), base], "Équilibré") == 1
    assert select_profile([dict(base, g_cg=0.1)], "Docile") is None
    assert select_profile([dict(base, delta_e=-16, delta_e_max=15)], "Vitesse") is None
    assert select_profile([base, dict(base, cd_cfd_calibrated=0.02)], "Équilibré") == 1
    assert select_profile([], "Docile") is None
    for name in PROFILE_WEIGHTS:
        assert select_profile([base, base], name) == 0


def test_selectors(qtbot):
    from PySide6.QtWidgets import QWidget

    from droneopt.desktop.widgets.profile_selector_bar import ProfileSelectorBar

    parent = QWidget()
    qtbot.addWidget(parent)
    bar = ProfileSelectorBar(parent)
    for name, button in bar.buttons.items():
        with qtbot.waitSignal(bar.selected) as signal:
            button.click()
        assert signal.args == [name]
        assert bar.group.checkedButton() == button


@pytest.mark.parametrize("case", ["ok", "traversal", "bad_hash", "link"])
def test_install(tmp_path, monkeypatch, case):
    monkeypatch.setattr(manager, "ROOT", tmp_path / "solvers")
    url = "https://example.invalid/solver.zip"
    data = io.BytesIO()
    with zipfile.ZipFile(data, "w") as archive:
        archive.writestr("bin/SU2_CFD" + (".exe" if os.name == "nt" else ""), b"mock")
        if case == "traversal":
            archive.writestr("../../../escape", "bad")
        if case == "link":
            link = zipfile.ZipInfo("link")
            link.external_attr = 0o120777 << 16
            archive.writestr(link, "../escape")
    digest = hashlib.sha256(data.getvalue()).hexdigest()
    data.seek(0)
    data.headers = {}
    data.geturl = lambda: url
    monkeypatch.setattr(manager.urllib.request, "urlopen", lambda *args, **kwargs: data)
    progress = []
    if case == "ok":
        result = manager.install("SU2", url, digest, progress.append)
        assert result.parent in manager.installed_dirs()
        assert progress[-1] == 100
    else:
        with pytest.raises(ValueError):
            manager.install("SU2", url, "0" * 64 if case == "bad_hash" else digest, progress.append)
        assert not list(manager.ROOT.iterdir())
        assert not (tmp_path / "escape").exists()


@pytest.mark.parametrize(
    "factory", [integrated_twin_edf, fpv_blended_pusher, stable_glider, endurance_twin_boom, fast_reflex]
)
def test_feasible_start(factory):
    from droneopt.evaluate import evaluate_design

    job = factory()
    result = evaluate_design(job.start(), job)
    assert result["valid"] and result["feasible"], result["g"]
    assert result["CD_cruise"] > 0 and result["v_cruise"] == job.mission.v_cruise
    assert 0 < result["eta_prop"] <= 1


def test_pinned_sources(monkeypatch):
    url, digest = manager.default_source("OpenFOAM")
    calls = []
    monkeypatch.setattr(manager.shutil, "which", lambda name: "/bin/docker")
    monkeypatch.setattr(manager.subprocess, "run", lambda command, **kwargs: calls.append(command))
    assert manager.provision("OpenFOAM", url, digest, lambda p: None) == manager.FOAM_IMAGE
    assert calls == [["/bin/docker", "pull", f"{url}@sha256:{digest}"]]
    for url, digest in manager.SU2_ARCHIVES.values():
        assert url.startswith("https://github.com/su2code/SU2/")
        assert len(bytes.fromhex(digest)) == 32


def test_setup_offline(qtbot, monkeypatch):
    from PySide6.QtWidgets import QWidget

    from droneopt.desktop.dialogs.solver_setup_dialog import SolverSetupDialog

    parent = QWidget()
    qtbot.addWidget(parent)
    dialog = SolverSetupDialog(parent)
    monkeypatch.setattr(manager.shutil, "which", lambda name: None)
    dialog.solver.setCurrentText("OpenFOAM")
    dialog.start.click()
    qtbot.waitUntil(dialog.start.isEnabled)
    assert "VLM/BEMT" in dialog.status.text()


def test_integrated_pair():
    from droneopt.config import JobConfig, decode, planform
    from droneopt.geometry_3d import build_jet_preview_mesh
    from droneopt.presets import CIVIL_PRESETS

    assert "FPV Blended Pusher" not in CIVIL_PRESETS
    job = JobConfig.from_dict(integrated_twin_edf().to_dict())
    assert CIVIL_PRESETS[job.name] is integrated_twin_edf
    assert job.active_propulsion_mode == "jet" and not job.propeller.enabled
    jet = job.jet
    components = jet.components(planform(decode(job.start(), job.param_mode, job.mission)))
    assert [c.y_m for c in components] == [-0.09, 0.09]
    assert sum(c.mass_kg for c in components) == pytest.approx(jet.dry_mass_kg)
    mesh = build_jet_preview_mesh(jet)
    assert mesh.n_open_edges == 0
    assert min(abs(mesh.points[:, 1])) > 0.05
    assert mesh.bounds[2] == pytest.approx(-mesh.bounds[3])
    assert len(mesh.split_bodies()) == 2


def test_priorities_guide_parent_selection(tmp_path):
    import pandas as pd

    from droneopt.config import keys_for
    from droneopt.optimizer import run_job

    job = integrated_twin_edf()
    for key in keys_for(job.param_mode):
        lo, hi, start, _ = job.bounds_for(key)
        job.bounds[key] = [lo, hi, start, True] if key != "reflex" else [1.6, 2.0, 1.8, False]
    job.algo.n_workers = 1
    job.algo.pop_size = 6
    job.algo.n_gen = 3
    runs = []
    for profile in ("Docile", "Vitesse"):
        job.algo.profile = profile
        run_job(job, tmp_path / profile)
        runs.append(pd.read_csv(tmp_path / profile / "history.csv")["reflex"].tolist())
    assert runs[0][:6] == runs[1][:6]
    assert runs[0][6:] != runs[1][6:]


def test_edf_pair_calculation_and_editor(qtbot):
    import numpy as np

    from droneopt.config import JobConfig, decode, planform
    from droneopt.desktop.editors import PropertiesEditor
    from droneopt.evaluate import evaluate_design
    from droneopt.geometry import build_airplane
    from droneopt.structure import compute_mass_and_cg

    job = integrated_twin_edf()
    editor = PropertiesEditor(job)
    qtbot.addWidget(editor)
    assert editor.chk_integrated_edf.isChecked()
    editor.sliders["edf_spacing"].set_value(0.19, emit=True)
    job = JobConfig.from_dict(editor.job_config.to_dict())
    assert job.jet.pair_spacing_m == job.mission.edf_spacing_m == 0.19
    assert np.allclose(job.start(), integrated_twin_edf().start())
    x = job.start()
    _, pf, _ = build_airplane(x, job.mission, winglets=job.winglets)
    balance = compute_mass_and_cg(pf, job)
    result = evaluate_design(x, job)
    assert result["valid"], result["error"]
    assert balance.total_mass == pytest.approx(result["mass_kg"])
    assert balance.y_cg == pytest.approx(0)
    assert balance.jet_mass == pytest.approx(job.jet.dry_mass_kg)
    assert job.jet.lateral_centers[1] in pf.y
    editor.chk_integrated_edf.click()
    single = editor.job_config
    assert single.jet.enabled and not single.jet.integrated_edf
    assert single.mission.edf_spacing_m == 0
    assert planform(decode(single.start(), single.param_mode, single.mission)).S < pf.S
    job.jet.x_offset_m = -0.15
    rejected = evaluate_design(x, job)
    assert not rejected["feasible"] and "masquée" in rejected["error"]


def test_edf_pair_inertia():
    from dataclasses import replace

    from droneopt.config import decode, planform
    from droneopt.structure import compute_mass_and_cg

    job = integrated_twin_edf()
    pf = planform(decode(job.start(), job.param_mode, job.mission))
    pair = compute_mass_and_cg(pf, job.mission, jet=job.jet)
    central = compute_mass_and_cg(pf, job.mission, jet=replace(job.jet, pair_spacing_m=0.0))
    moment = job.jet.dry_mass_kg * (job.jet.pair_spacing_m / 2) ** 2
    assert pair.total_mass == pytest.approx(central.total_mass)
    assert pair.i_xx - central.i_xx == pytest.approx(moment)
    assert pair.i_zz - central.i_zz == pytest.approx(moment)
