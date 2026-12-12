"""End-to-end integration tests bridging Studio UI, Physics/3D, Service, and SU2 CFD."""

from __future__ import annotations

import os
import shutil
import sys
import zipfile
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")
sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
from PySide6.QtWidgets import QApplication

from droneopt.cfd_runner import CfdOptions, validate_su2_cfg_markers
from droneopt.config import (
    FinConfig,
    JetConfig,
    JobConfig,
    PropellerConfig,
    PropulsionConfig,
    TailConfig,
    WingletConfig,
    decode,
    planform,
)
from droneopt.desktop.workspaces import StudioWorkspaceManager
from droneopt.evaluate import evaluate_design
from droneopt.geometry_3d import inspect_su2_mesh
from droneopt.service import (
    build_certification_report_markdown,
    export_standalone_cfd_package,
    run_single_design_cfd,
)
from droneopt.structure import compute_mass_and_cg

_HAS_REAL_SU2 = shutil.which("SU2_CFD") is not None or Path("/usr/local/bin/SU2_CFD").is_file()


def _build_e2e_job(prop_mode: str) -> JobConfig:
    """Build a complete Twin-Fin + Tail + Propeller or Jet JobConfig."""
    is_jet = prop_mode == "jet"
    prop = PropellerConfig(enabled=not is_jet, num_blades=2, diameter_m=0.254, hub_diameter_m=0.035)
    jet = JetConfig(
        enabled=is_jet,
        subtype="micro_turbine",
        thrust_static_n=18.0,
        exhaust_diameter_m=0.055,
        inlet_diameter_m=0.065,
        nacelle_length_m=0.18,
        z_offset_m=0.042,
    )
    return JobConfig(
        name=f"e2e_twin_tail_{prop_mode}",
        winglets=WingletConfig(enabled=True),
        fins=FinConfig(
            enabled=True,
            layout="twin",
            span_fraction=0.45,
            y_offset_m=0.24,
            height_m=0.13,
            root_chord_m=0.14,
            tip_chord_m=0.075,
            sweep_deg=22.0,
            cant_deg=12.0,
            airfoil_name="NACA0009",
        ),
        tail=TailConfig(
            enabled=True,
            style="cone",
            length_m=0.30,
            root_diameter_m=0.068,
            tip_diameter_m=0.034,
            z_offset_m=0.005,
        ),
        propeller=prop,
        jet=jet,
        propulsion=PropulsionConfig(
            mode="jet" if is_jet else "propeller",
            propeller=prop,
            jet=jet,
        ),
    )


@pytest.mark.parametrize("prop_mode", ["propeller", "jet"])
def test_e2e_ui_physics_service_and_cfd_pipeline(
    qapp: QApplication,
    tmp_path: Path,
    prop_mode: str,
) -> None:
    """Verify end-to-end Studio UI -> VLM/Structure -> Service -> SU2 .su2/.cfg & solver pipeline."""
    assert qapp is not None
    job = _build_e2e_job(prop_mode)
    x_vec = job.start()
    pf = planform(decode(x_vec, job.param_mode))

    # 1. Physics & Mass/CG/SM evaluation
    ev = evaluate_design(x_vec, job)
    assert ev["valid"] is True, ev.get("error")
    assert np.isfinite(ev["CL_cruise"]) and ev["CL_cruise"] > 0.0
    assert np.isfinite(ev["CD"]) and ev["CD"] > 0.0
    assert np.isfinite(ev["cnb"]) and ev["cnb"] > 0.0
    assert np.isfinite(ev["tail_volume_v"]) and ev["tail_volume_v"] > 0.0
    assert ev["tail_mass_kg"] > 0.0
    assert ev["fin_mass_kg"] > 0.0

    mb = compute_mass_and_cg(
        pf,
        job.fins,
        job.mission,
        tail=job.tail,
        propeller=job.propeller if prop_mode == "propeller" else None,
        jet=job.jet if prop_mode == "jet" else None,
    )
    assert mb.tail_mass > 0.0
    if prop_mode == "jet":
        assert mb.jet_mass > 0.0
        assert mb.propeller_mass == 0.0
    else:
        assert mb.propeller_mass > 0.0
        assert mb.jet_mass == 0.0

    # 2. Studio UI + Properties + Outliner + Viewport 3D wiring
    ws = StudioWorkspaceManager(
        job=job,
        dark_mode=True,
        auto_persist_state=False,
        auto_eval_vlm_on_start=False,
    )
    try:
        qapp.processEvents()
        assert ws.job_config.fins.layout == "twin"
        assert ws.job_config.tail.enabled is True
        assert ws.job_config.active_propulsion_mode == prop_mode
        assert ws.viewport_studio.fins_actor is not None
        assert ws.viewport_studio.tail_cone_actor is not None
        if prop_mode == "jet":
            assert ws.viewport_studio.jet_nacelle_actor is not None
            assert ws.viewport_studio.propeller_actor is None
        else:
            assert ws.viewport_studio.propeller_actor is not None
            assert ws.viewport_studio.jet_nacelle_actor is None
    finally:
        ws.close()
        qapp.processEvents()

    # 3. Certification report & standalone CFD package through service layer
    report_md = build_certification_report_markdown(job, x=x_vec, metrics=ev)
    assert "Queue arrière" in report_md
    if prop_mode == "jet":
        assert "réacteur / EDF" in report_md
    else:
        assert "Hélice propulsive arrière" in report_md

    pkg_zip = export_standalone_cfd_package(
        job,
        tmp_path / f"cfd_pkg_{prop_mode}.zip",
        x=x_vec,
        include_volume_mesh=False,
    )
    assert pkg_zip.exists()
    with zipfile.ZipFile(pkg_zip, "r") as zf:
        names = set(zf.namelist())
        assert {"job.json", "config.cfg"}.issubset(names)
        cfg_txt = zf.read("config.cfg").decode("utf-8")
        assert "SOLVER= RANS" in cfg_txt
        assert "LOW_MACH_PREC= YES" not in cfg_txt
        if prop_mode == "propeller":
            assert "MARKER_ACTDISK=" in cfg_txt
        else:
            assert "MARKER_INLET=" in cfg_txt
            assert "MARKER_OUTLET=" in cfg_txt

    # 4. Full service CFD execution (real SU2_CFD when installed, else calibrated fallback)
    out_dir = tmp_path / f"cfd_run_{prop_mode}"
    opts = CfdOptions(
        max_iterations=10,
        conv_startiter=2,
        cauchy_elems=3,
        cauchy_eps=1e-4,
        farfield_radius=4.0,
        wall_mesh_size=0.06,
        farfield_mesh_size=2.0,
        n_procs=1,
        timeout_sec=120.0,
        preferred_solver="su2" if _HAS_REAL_SU2 else "fallback",
        output_paraview=False,
    )
    cfd_out = run_single_design_cfd(
        job,
        x=x_vec,
        output_dir=out_dir,
        design_id=f"e2e_{prop_mode}",
        cfd_options=opts,
        metrics=ev,
    )
    res = cfd_out["result"]
    assert res.status == "SUCCESS", res.error_message
    assert res.cl_cfd is not None and np.isfinite(res.cl_cfd)
    assert res.cd_cfd is not None and np.isfinite(res.cd_cfd)

    case_dir = out_dir / "design_cfd_01"
    su2_mesh = case_dir / "geometry" / "volume_mesh.su2"
    su2_cfg = case_dir / "0" / "su2_config.cfg"
    su2_info = inspect_su2_mesh(su2_mesh, check_orientation=True)
    assert su2_info["nelem"] > 0
    assert su2_info["n_negative_volume_tets"] == 0
    assert su2_info["n_misoriented_boundary_faces"] == 0
    validate_su2_cfg_markers(su2_cfg, su2_info)
