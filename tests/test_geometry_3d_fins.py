"""Unit and 3D CSG/Gmsh integration tests for Bloc 6 Step 5: fins STL & SU2 volume meshing."""

from __future__ import annotations

import sys
from pathlib import Path
from typing import Literal

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv

from droneopt.config import FinConfig, Mission, WingDesign, WingletConfig, decode, default_vector
from droneopt.geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS,
    build_airplane_3d_with_fins,
    build_single_fin_mesh,
    build_wing_mesh,
    generate_su2_mesh_with_fins,
    inspect_su2_mesh,
    validate_mesh,
)


def _parse_su2_mesh_geometry(
    su2_path: Path,
) -> tuple[np.ndarray, list[tuple[int, int, int, int]], dict[str, list[tuple[int, int, int]]]]:
    """Parse points, linear tetrahedra, and surface triangle markers from an ASCII SU2 file."""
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


@pytest.mark.parametrize(
    ("label", "fin_cfg", "winglets", "dihedral_deg"),
    [
        (
            "central",
            FinConfig(
                enabled=True,
                layout="central",
                span_fraction=0.0,
                x_offset_fraction=0.50,
                height_m=0.15,
                root_chord_m=0.12,
                taper_ratio=0.60,
                sweep_deg=25.0,
            ),
            None,
            0.0,
        ),
        (
            "twin_vertical",
            FinConfig(
                enabled=True,
                layout="twin",
                span_fraction=0.55,
                x_offset_fraction=0.50,
                height_m=0.14,
                root_chord_m=0.11,
                taper_ratio=0.60,
                sweep_deg=20.0,
            ),
            None,
            0.0,
        ),
        (
            "twin_canted_with_winglets",
            FinConfig(
                enabled=True,
                layout="twin",
                span_fraction=0.60,
                x_offset_fraction=0.50,
                height_m=0.13,
                root_chord_m=0.10,
                taper_ratio=0.65,
                sweep_deg=22.0,
                cant_deg=18.0,
                toe_in_deg=3.0,
            ),
            WingletConfig(enabled=True, height_m=0.08, cant_angle_deg=80.0),
            2.0,
        ),
    ],
)
def test_stl_export_and_watertightness_central_and_twin(
    tmp_path: Path,
    label: str,
    fin_cfg: FinConfig,
    winglets: WingletConfig | None,
    dihedral_deg: float,
):
    """Exported STL with OCC-fused central or twin fins is manifold, closed, and single-component."""
    design = decode(default_vector("smooth"), "smooth")
    mission = Mission()
    wing_only = build_wing_mesh(
        design,
        mission=mission,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
        minimum_airfoil_TE_thickness=DEFAULT_MIN_TE_THICKNESS,
    )

    stl_path = tmp_path / f"aircraft_{label}.stl"
    mesh = build_airplane_3d_with_fins(
        design,
        fin_cfg,
        stl_path,
        mission=mission,
        winglets=winglets,
        dihedral_deg=dihedral_deg,
        minimum_te_thickness=DEFAULT_MIN_TE_THICKNESS,
    )

    assert stl_path.exists() and stl_path.stat().st_size > 84
    assert mesh.is_all_triangles
    assert mesh.is_manifold is True
    assert mesh.n_open_edges == 0

    rep = validate_mesh(mesh)
    assert rep["n_isolated_points"] == 0
    assert rep["n_connected_components"] == 1
    assert rep["volume"] > validate_mesh(wing_only)["volume"]

    # Reload exported STL from disk and re-verify watertightness
    raw_reloaded = pv.read(str(stl_path))
    assert isinstance(raw_reloaded, pv.PolyData)
    reloaded = raw_reloaded.clean(tolerance=1e-7, absolute=True)
    assert reloaded is not None
    assert reloaded.is_manifold is True
    assert reloaded.n_open_edges == 0
    assert validate_mesh(reloaded)["n_connected_components"] == 1

    # Also verify standalone single-fin watertight builder
    single_fin = build_single_fin_mesh(fin_cfg, 0.0, design, mission=mission)
    assert single_fin.is_manifold is True
    assert single_fin.n_open_edges == 0


@pytest.mark.parametrize("layout", ["central", "twin"])
def test_gmsh_su2_volume_mesh_with_fins_and_outward_wall_normals(tmp_path: Path, layout: Literal["central", "twin"]):
    """Gmsh OCC generates valid .su2 meshes with neg_tets=0, zero_tets=0, bad_faces=0 and outward WALL normals."""
    design = decode(default_vector("smooth"), "smooth")
    mission = Mission()
    fin_cfg = FinConfig(
        enabled=True,
        layout=layout,
        span_fraction=0.50 if layout == "twin" else 0.0,
        x_offset_fraction=0.50,
        height_m=0.14,
        root_chord_m=0.11,
        taper_ratio=0.60,
        sweep_deg=25.0,
        cant_deg=0.0,
    )
    wing_mesh = build_wing_mesh(design, mission=mission)
    z_max_wing = float(wing_mesh.bounds[5])

    stl_path = tmp_path / f"wing_{layout}.stl"
    su2_path = tmp_path / f"mesh_{layout}.su2"

    summary = generate_su2_mesh_with_fins(
        stl_path,
        su2_path,
        mesh_size_farfield=6.0,
        mesh_size_wall=0.032,
        wing_geom=design,
        fin_config=fin_cfg,
        mission=mission,
        farfield_radius=10.0,
    )
    assert summary["status"] == "SUCCESS"
    assert summary["neg_tets"] == 0
    assert summary["zero_tets"] == 0
    assert summary["bad_faces"] == 0
    assert summary["wall_bad_faces"] == 0
    assert su2_path.exists() and stl_path.exists()

    info = inspect_su2_mesh(su2_path)
    assert info["ndime"] == 3
    assert info["nelem"] > 0
    assert info["npoin"] > 0
    assert info["markers"]["WALL"] > 0
    assert info["markers"]["FARFIELD"] > 0
    assert info["neg_tets"] == 0
    assert info["zero_tets"] == 0
    assert info["bad_faces"] == 0
    assert info["wall_bad_faces"] == 0

    # Verify explicitly on fin WALL triangles (well above the main wing extrados) that normals point
    # outward from the solid fin into the fluid domain (positive dot product with opposite tet vertex).
    pts, tets, marker_faces = _parse_su2_mesh_geometry(su2_path)
    wall_faces = marker_faces["WALL"]
    wall_verts = {v for face in wall_faces for v in face}
    face_to_opp: dict[tuple[int, int, int], int] = {}
    for v0, v1, v2, v3 in tets:
        if ((v0 in wall_verts) + (v1 in wall_verts) + (v2 in wall_verts) + (v3 in wall_verts)) >= 3:
            for tri, opp in (((v0, v1, v2), v3), ((v0, v1, v3), v2), ((v0, v2, v3), v1), ((v1, v2, v3), v0)):
                s0, s1, s2 = sorted(tri)
                face_to_opp[(s0, s1, s2)] = opp

    fin_faces_checked = 0
    for a, b, c in wall_faces:
        tri_pts = pts[[a, b, c]]
        z_center = float(np.mean(tri_pts[:, 2]))
        if z_center > z_max_wing + 0.015:
            fin_faces_checked += 1
            s0, s1, s2 = sorted((a, b, c))
            opp = face_to_opp[(s0, s1, s2)]
            normal_vec = np.cross(pts[b] - pts[a], pts[c] - pts[a])
            to_fluid_vec = pts[opp] - pts[a]
            assert float(np.dot(normal_vec, to_fluid_vec)) > 0.0

    assert fin_faces_checked > 20

    # For central layout, also verify STL-only 4-argument workflow succeeds cleanly
    if layout == "central":
        su2_from_stl = tmp_path / "mesh_from_stl_only.su2"
        stl_only_res = generate_su2_mesh_with_fins(stl_path, su2_from_stl, 6.0, 0.032)
        assert stl_only_res["neg_tets"] == 0
        assert stl_only_res["zero_tets"] == 0
        assert stl_only_res["bad_faces"] == 0


@pytest.mark.parametrize("fin_height_m", [0.12, 0.19])
def test_bounding_box_z_span_matches_wing_thickness_plus_fin_height(
    tmp_path: Path,
    fin_height_m: float,
):
    """Total Z_max - Z_min of STL and SU2 WALL equals wing thickness plus fin height_m."""
    # Untwisted rectangular wing so theoretical wing thickness equals chord * thickness_ratio accurately
    straight_wing = WingDesign(
        span=1.40,
        chords=np.array([0.30, 0.30, 0.30, 0.30, 0.30]),
        sweeps=np.array([0.0, 0.0, 0.0, 0.0]),
        twists=np.zeros(5),
        camber=0.0,
        reflex=0.0,
    )
    mission = Mission(thickness_ratio=0.1008)
    wing_mesh = build_wing_mesh(straight_wing, mission=mission)
    wing_z_span = float(wing_mesh.bounds[5] - wing_mesh.bounds[4])
    expected_wing_thickness = 0.30 * mission.thickness_ratio
    assert wing_z_span == pytest.approx(expected_wing_thickness, abs=5e-4)

    fin_cfg = FinConfig(
        enabled=True,
        layout="central",
        x_offset_fraction=0.45,
        height_m=fin_height_m,
        root_chord_m=0.12,
        taper_ratio=0.60,
        sweep_deg=20.0,
        cant_deg=0.0,
    )

    stl_path = tmp_path / f"bbox_{fin_height_m:.2f}.stl"
    su2_path = tmp_path / f"bbox_{fin_height_m:.2f}.su2"
    fused_stl = build_airplane_3d_with_fins(straight_wing, fin_cfg, stl_path, mission=mission)
    stl_z_span = float(fused_stl.bounds[5] - fused_stl.bounds[4])
    expected_total_z_span = wing_z_span + fin_height_m
    assert stl_z_span == pytest.approx(expected_total_z_span, abs=5e-4)
    # Interpenetration root box must never poke beneath wing intrados Z_min
    assert fused_stl.bounds[4] == pytest.approx(wing_mesh.bounds[4], abs=2e-4)

    summary = generate_su2_mesh_with_fins(
        stl_path,
        su2_path,
        mesh_size_farfield=6.0,
        mesh_size_wall=0.032,
        wing_geom=straight_wing,
        fin_config=fin_cfg,
        mission=mission,
    )
    _wall_xmin, _wall_xmax, wall_ymin, wall_ymax, wall_zmin, wall_zmax = summary["wall_bounds"]
    su2_z_span = float(wall_zmax - wall_zmin)
    assert su2_z_span == pytest.approx(expected_total_z_span, abs=5e-4)
    assert float(wall_ymax - wall_ymin) == pytest.approx(straight_wing.span, abs=2e-3)
    assert wall_zmin == pytest.approx(wing_mesh.bounds[4], abs=2e-4)


def test_fins_disabled_3d_strict_non_regression(tmp_path: Path):
    """FinConfig(enabled=False) leaves 3D meshes and STL exports identical to the pre-Bloc-6 path."""
    design = decode(default_vector("smooth"), "smooth")
    mission = Mission()
    ref_mesh = build_wing_mesh(design, mission=mission)
    disabled_fin = FinConfig(enabled=False)

    mesh_via_builder = build_wing_mesh(design, mission=mission, fins=disabled_fin)
    stl_disabled = tmp_path / "disabled_fins.stl"
    mesh_via_fin_api = build_airplane_3d_with_fins(design, disabled_fin, stl_disabled, mission=mission)

    assert stl_disabled.exists()
    for candidate in (mesh_via_builder, mesh_via_fin_api):
        assert candidate.n_points == ref_mesh.n_points
        assert candidate.n_cells == ref_mesh.n_cells
        assert np.allclose(candidate.bounds, ref_mesh.bounds, atol=1e-12)
        assert candidate.area == pytest.approx(ref_mesh.area, abs=1e-12)
        assert candidate.volume == pytest.approx(ref_mesh.volume, abs=1e-12)


def test_repeated_and_concurrent_occ_fin_sessions_are_crash_free():
    """Repeated sequential and concurrent 3D OCC fin builds run without Gmsh finalize/init crashes."""
    from concurrent.futures import ThreadPoolExecutor

    design = decode(default_vector("smooth"), "smooth")
    mission = Mission()
    winglets = WingletConfig(enabled=True)

    def _build_for_height(h: float) -> tuple[bool, int]:
        fins = FinConfig(
            enabled=True,
            layout="twin",
            span_fraction=0.15,
            height_m=h,
            root_chord_m=0.12,
        )
        mesh = build_airplane_3d_with_fins(design, fins, mission=mission, winglets=winglets)
        return (bool(mesh.is_manifold and mesh.n_open_edges == 0), int(mesh.n_cells))

    # Distinct heights bypass cache cleanly so Gmsh OCC actually executes repeatedly
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(_build_for_height, [0.12, 0.14, 0.16, 0.18]))

    assert all(ok and cells > 0 for ok, cells in outcomes)


@pytest.mark.parametrize(
    ("span_fraction", "offset", "cant", "toe", "dihedral"),
    [(0.47, 0.86, 16, 3, 0), (0.95, 1.1, 20, -5, 4), (0.32, -0.3, -8, 4, -2)],
)
def test_twin_roots_inside_actual_wing(span_fraction, offset, cant, toe, dihedral):
    """Check both root rings against the independent closed AeroSandbox wing mesh."""
    from droneopt.config import planform
    from droneopt.geometry import build_airplane
    from droneopt.geometry_3d import build_fast_aircraft_preview_mesh, build_fins_preview_mesh
    from droneopt.presets import integrated_twin_edf

    job = integrated_twin_edf()
    fins = FinConfig(
        enabled=True,
        layout="twin",
        span_fraction=span_fraction,
        x_offset_fraction=offset,
        root_chord_m=0.16,
        cant_deg=cant,
        toe_in_deg=toe,
    )
    vec = job.start()
    design = decode(vec, job.param_mode, job.mission)
    pf = planform(design)
    x, y = fins.twin_mount(pf)
    if span_fraction > 0.9:
        assert y < span_fraction * pf.span / 2
    airplane, _, _ = build_airplane(vec, job.mission, fins=fins)
    assert airplane.wings[-1].xsecs[0].xyz_le[:2] == pytest.approx((x, y))
    props = fins.mass_properties(pf, job.mission.areal_structural_density)
    assert props["y_root_abs_m"] == pytest.approx(y)
    wing = build_fast_aircraft_preview_mesh(design, mission=job.mission, dihedral_deg=dihedral)
    pair = build_fins_preview_mesh(design, fins, job.mission.thickness_ratio, dihedral, None)
    assert pair.n_open_edges == 0
    right, left = pair.points.reshape(2, 7, -1, 3)
    np.testing.assert_allclose(left, right * [1, -1, 1], atol=1e-8)
    for root in (right[0], left[0]):
        distance = pv.PolyData(root).compute_implicit_distance(wing)["implicit_distance"]
        assert np.all(distance < 0)
    assert fins.x_offset_fraction == offset and fins.span_fraction == span_fraction


def test_twin_mount_rejects_impossible_geometry():
    from droneopt.evaluate import evaluate_design
    from droneopt.presets import integrated_twin_edf

    job = integrated_twin_edf()
    job.fins = FinConfig(enabled=True, layout="twin", span_fraction=0.7, root_chord_m=1.2)
    result = evaluate_design(job.start(), job)
    assert not result["valid"] and "dérives" in result["error"]
