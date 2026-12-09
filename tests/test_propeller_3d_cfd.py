"""Unit and Gmsh/SU2 integration tests for Bloc 7 Step 2: 3D rear propeller and actuator disk."""
from __future__ import annotations

import math
import shutil
import sys
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv

from droneopt.cfd_runner import (
    CFDConfig,
    CfdOptions,
    build_su2_mesh,
    compute_actuator_disk_pressure_jump,
    compute_rans_boundary_conditions,
    prepare_cfd_case,
    run_su2_simulation,
)
from droneopt.config import FinConfig, Mission, PropellerConfig, decode, default_vector, planform
from droneopt.geometry_3d import (
    build_airplane_3d,
    build_propeller_3d_assembly,
    create_actuator_disk_geometry,
    generate_su2_mesh_with_fins,
    inspect_su2_mesh,
    validate_mesh,
)


def _parse_su2_mesh(
    su2_path: Path,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], dict[str, list[tuple[int, int, int]]]]:
    """Parse points, linear tetrahedra, and marker triangle lists from an ASCII SU2 file."""
    lines = su2_path.read_text(encoding="utf-8", errors="replace").splitlines()
    n_lines = len(lines)
    idx = 0
    pts: list[list[float]] = []
    tets: list[tuple[int, int, int, int]] = []
    markers: dict[str, list[tuple[int, int, int]]] = {}

    while idx < n_lines:
        line = lines[idx].strip()
        if not line or line.startswith("%"):
            idx += 1
            continue
        if line.startswith("NELEM="):
            nelem = int(line.split("=", 1)[1].strip().split()[0])
            for k in range(nelem):
                parts = lines[idx + 1 + k].split()
                if len(parts) >= 5 and int(parts[0]) == 10:
                    tets.append((int(parts[1]), int(parts[2]), int(parts[3]), int(parts[4])))
            idx += 1 + nelem
            continue
        if line.startswith("NPOIN="):
            npoin = int(line.split("=", 1)[1].strip().split()[0])
            for k in range(npoin):
                parts = lines[idx + 1 + k].split()
                if len(parts) >= 3:
                    pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            idx += 1 + npoin
            continue
        if line.startswith("MARKER_TAG="):
            tag = line.split("=", 1)[1].strip()
            ne_mark = int(lines[idx + 1].split("=", 1)[1].strip().split()[0])
            faces: list[tuple[int, int, int]] = []
            for k in range(ne_mark):
                parts = lines[idx + 2 + k].split()
                if len(parts) >= 4 and int(parts[0]) == 5:
                    faces.append((int(parts[1]), int(parts[2]), int(parts[3])))
            markers[tag] = faces
            idx += 2 + ne_mark
            continue
        idx += 1

    return np.asarray(pts, dtype=float), tets, markers


def test_propeller_stl_generation(tmp_path: Path):
    """Build and export a watertight 3-blade propeller STL with 2*R_max matching diameter_m within ±0.5 mm."""
    prop_cfg = PropellerConfig(
        enabled=True,
        diameter_m=0.254,
        pitch_m=0.1524,
        num_blades=3,
        hub_diameter_m=0.035,
        spinner_length_m=0.045,
        x_clearance_m=0.03,
        z_offset_m=0.015,
    )
    x_te_root = 0.36
    stl_path = tmp_path / "propeller_3blade.stl"

    mesh = build_propeller_3d_assembly(
        prop_cfg,
        x_te_root=x_te_root,
        output_stl_path=stl_path,
    )

    assert stl_path.exists() and stl_path.stat().st_size > 84
    assert mesh.is_all_triangles is True
    assert mesh.is_manifold is True
    assert mesh.n_open_edges == 0

    rep = validate_mesh(mesh)
    assert rep["n_isolated_points"] == 0
    assert rep["n_connected_components"] == 1
    assert rep["volume"] > 0.0

    raw_reloaded = pv.read(str(stl_path))
    assert isinstance(raw_reloaded, pv.PolyData)
    reloaded = raw_reloaded.clean(tolerance=1e-7, absolute=True)
    assert reloaded is not None
    assert reloaded.is_manifold is True
    assert reloaded.n_open_edges == 0

    # Radial span accuracy: 2 * R_max == diameter_m ± 0.5 mm
    radii = np.hypot(reloaded.points[:, 1], reloaded.points[:, 2] - prop_cfg.z_offset_m)
    r_max = float(np.max(radii))
    assert abs(2.0 * r_max - prop_cfg.diameter_m) <= 5e-4

    # Check 3 blades spaced by 120 deg near tip (r > 0.85 * R)
    tip_pts = reloaded.points[radii > 0.85 * (0.5 * prop_cfg.diameter_m)]
    angles_deg = (np.degrees(np.arctan2(tip_pts[:, 2] - prop_cfg.z_offset_m, tip_pts[:, 1])) + 360.0) % 360.0
    for blade_idx in range(3):
        center_deg = blade_idx * 120.0
        ang_diff = np.abs(((angles_deg - center_deg + 180.0) % 360.0) - 180.0)
        assert int(np.sum(ang_diff < 15.0)) > 10

    # Verify spinner length extends axially forward/aft around x_prop
    x_prop = x_te_root + prop_cfg.x_clearance_m
    assert float(reloaded.bounds[1]) - x_prop >= prop_cfg.spinner_length_m * 0.8

    # Off-main-thread execution through isolated Gmsh subprocess works cleanly
    prop_2blade = PropellerConfig(enabled=True, num_blades=2, diameter_m=0.22, hub_diameter_m=0.03)
    with ThreadPoolExecutor(max_workers=1) as pool:
        m_thread = pool.submit(build_propeller_3d_assembly, prop_2blade, x_te_root).result()
    assert m_thread.is_manifold and m_thread.n_open_edges == 0
    r_max_2 = float(np.max(np.hypot(m_thread.points[:, 1], m_thread.points[:, 2])))
    assert abs(2.0 * r_max_2 - 0.22) <= 5e-4


def test_actuator_disk_markers_in_su2_mesh(tmp_path: Path):
    """SU2 mesh and su2_config.cfg include actdisk_inlet/actdisk_outlet and MARKER_ACTDISK when enabled."""
    import gmsh

    design = decode(default_vector("smooth"), "smooth")
    pf = planform(design)
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    prop_cfg = PropellerConfig(
        enabled=True,
        diameter_m=0.254,
        hub_diameter_m=0.035,
        x_clearance_m=0.03,
        z_offset_m=0.0,
    )

    # 1) Direct OCC helper check
    gmsh.initialize(interruptible=False)
    gmsh.option.setNumber("General.Terminal", 0)
    gmsh.model.add("test_actdisk_direct")
    try:
        inlet_tag, outlet_tag = create_actuator_disk_geometry(prop_cfg, x_te_root)
        assert inlet_tag > 0 and outlet_tag > 0 and inlet_tag != outlet_tag
        com_in = gmsh.model.occ.getCenterOfMass(2, inlet_tag)
        com_out = gmsh.model.occ.getCenterOfMass(2, outlet_tag)
        x_prop = x_te_root + prop_cfg.x_clearance_m
        assert com_in[0] == pytest.approx(x_prop - 0.0025, abs=1e-4)
        assert com_out[0] == pytest.approx(x_prop + 0.0025, abs=1e-4)
    finally:
        gmsh.finalize()

    # 2) Full prepare_cfd_case with SU2 volume mesh and config generation
    cfd_cfg = CFDConfig(design_id="prop_actdisk_case", v_inf_ms=16.0, alpha_deg=3.0)
    cd_vlm = 0.025
    case_dir = prepare_cfd_case(
        design,
        cfd_cfg,
        cases_root=tmp_path,
        propeller=prop_cfg,
        cd_vlm=cd_vlm,
        generate_su2_mesh=True,
    )

    su2_path = case_dir / "geometry" / "volume_mesh.su2"
    assert su2_path.exists()
    info = inspect_su2_mesh(su2_path, check_orientation=True)
    assert "WALL" in info["markers"] and info["markers"]["WALL"] > 0
    assert "FARFIELD" in info["markers"] and info["markers"]["FARFIELD"] > 0
    assert "actdisk_inlet" in info["markers"] and info["markers"]["actdisk_inlet"] > 0
    assert "actdisk_outlet" in info["markers"] and info["markers"]["actdisk_outlet"] > 0

    cfg_txt = (case_dir / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "MARKER_ACTDISK=" in cfg_txt
    assert "actdisk_inlet" in cfg_txt
    assert "actdisk_outlet" in cfg_txt
    assert "ACTDISK_TYPE=" in cfg_txt
    assert "ACTDISK_DOUBLE_SURFACE= YES" in cfg_txt
    assert "MARKER_EULER= ( actdisk_rim )" in cfg_txt

    bc = compute_rans_boundary_conditions(cfd_cfg, ref_chord_m=float(pf.mac))
    expected_dp = compute_actuator_disk_pressure_jump(prop_cfg, bc, float(pf.S), cd_vlm)
    q_inf = 0.5 * bc.rho_inf_kg_m3 * bc.u_inf_ms**2
    a_disk = math.pi * ((0.5 * prop_cfg.diameter_m) ** 2 - (0.5 * prop_cfg.hub_diameter_m) ** 2)
    assert expected_dp == pytest.approx((q_inf * float(pf.S) * cd_vlm) / a_disk, rel=1e-12)
    assert f"{expected_dp:.6f}" in cfg_txt

    # 3) Disabled propeller non-regression: no actuator disk markers in mesh or SU2 config
    case_off = prepare_cfd_case(
        design,
        CFDConfig(design_id="prop_disabled_case"),
        cases_root=tmp_path,
        propeller=PropellerConfig(enabled=False),
        generate_su2_mesh=True,
    )
    info_off = inspect_su2_mesh(case_off / "geometry" / "volume_mesh.su2", check_orientation=True)
    assert "actdisk_inlet" not in info_off["markers"]
    assert "actdisk_outlet" not in info_off["markers"]
    cfg_off = (case_off / "0" / "su2_config.cfg").read_text(encoding="utf-8")
    assert "MARKER_ACTDISK=" not in cfg_off


def test_mesh_validity_with_propeller(tmp_path: Path):
    """Tetrahedral mesh with actuator disk has neg_tets == 0, bad_faces == 0, and valid SU2 startup."""
    design = decode(default_vector("smooth"), "smooth")
    mission = Mission()
    prop_cfg = PropellerConfig(enabled=True, diameter_m=0.254, x_clearance_m=0.03)

    # Case A: Wing + rear propeller actuator disk via build_su2_mesh
    airplane = build_airplane_3d(design, mission=mission, propeller=prop_cfg)
    su2_wing_prop = tmp_path / "wing_prop.su2"
    build_su2_mesh(
        airplane,
        su2_wing_prop,
        stl_path=tmp_path / "wing_prop.stl",
        farfield_radius=10.0,
        wall_mesh_size=0.035,
        farfield_mesh_size=5.0,
    )
    info_a = inspect_su2_mesh(su2_wing_prop, check_orientation=True)
    assert info_a["neg_tets"] == 0
    assert info_a["zero_tets"] == 0
    assert info_a["bad_faces"] == 0
    assert info_a["wall_bad_faces"] == 0
    assert info_a["markers"]["actdisk_inlet"] > 0
    assert info_a["markers"]["actdisk_outlet"] > 0

    # Verify tetrahedra directly adjacent to actuator disk faces have strictly positive volumes
    pts, tets, marker_faces = _parse_su2_mesh(su2_wing_prop)
    disk_verts = {
        v
        for tag in ("actdisk_inlet", "actdisk_outlet")
        for face in marker_faces[tag]
        for v in face
    }
    adj_tets = [t for t in tets if any(v in disk_verts for v in t)]
    assert len(adj_tets) > 0
    adj_arr = np.asarray(adj_tets, dtype=np.int64)
    p0, p1, p2, p3 = pts[adj_arr[:, 0]], pts[adj_arr[:, 1]], pts[adj_arr[:, 2]], pts[adj_arr[:, 3]]
    adj_vols = np.einsum("ij,ij->i", np.cross(p1 - p0, p2 - p0), p3 - p0) / 6.0
    assert float(np.min(adj_vols)) > 0.0

    # Case B: Wing + central fin + rear propeller actuator disk via generate_su2_mesh_with_fins
    fin_cfg = FinConfig(enabled=True, layout="central", x_offset_fraction=0.45, height_m=0.14, root_chord_m=0.11)
    su2_fin_prop = tmp_path / "wing_fin_prop.su2"
    summary_b = generate_su2_mesh_with_fins(
        tmp_path / "wing_fin_prop.stl",
        su2_fin_prop,
        mesh_size_farfield=5.0,
        mesh_size_wall=0.035,
        wing_geom=design,
        fin_config=fin_cfg,
        propeller=prop_cfg,
        mission=mission,
    )
    assert summary_b["neg_tets"] == 0
    assert summary_b["zero_tets"] == 0
    assert summary_b["bad_faces"] == 0
    assert summary_b["markers"]["actdisk_inlet"] > 0
    assert summary_b["markers"]["actdisk_outlet"] > 0

    # Case C: If SU2_CFD is installed locally, run 2 real iterations to verify end-to-end compatibility
    if shutil.which("SU2_CFD"):
        cfd_cfg = CFDConfig(design_id="su2_prop_smoke", max_iterations=10)
        object.__setattr__(cfd_cfg, "max_iterations", 2)
        case_dir = prepare_cfd_case(
            design,
            cfd_cfg,
            cases_root=tmp_path,
            propeller=prop_cfg,
            cd_vlm=0.025,
            generate_su2_mesh=True,
        )
        run_res = run_su2_simulation(
            case_dir,
            case_dir / "0" / "su2_config.cfg",
            cfd_options=CfdOptions(max_iterations=2, preferred_solver="su2", n_procs=1),
            timeout_sec=45.0,
        )
        assert run_res["returncode"] == 0
        log_txt = Path(run_res["log_path"]).read_text(encoding="utf-8", errors="replace")
        assert "Actuator disk surfaces: actdisk_inlet, actdisk_outlet" in log_txt
