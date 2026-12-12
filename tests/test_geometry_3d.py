"""Unit and integration tests for 3D wing reconstruction and watertight STL export."""

from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import aerosandbox as asb
import numpy as np
import pytest
import pyvista as pv

from droneopt.config import (
    JobConfig,
    Mission,
    WingDesign,
    WingletConfig,
    decode,
    default_vector,
    planform,
)
from droneopt.geometry import airfoil_coordinates
from droneopt.geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS,
    _check_and_orient_su2_mesh,
    airplane_to_polydata,
    build_airplane_3d,
    build_wing_mesh,
    enforce_minimum_te_thickness,
    export_stl,
    generate_volume_mesh,
    inspect_su2_mesh,
    validate_mesh,
)


def _measure_slice_chords(mesh: pv.PolyData, half_span: float, n_stations: int = 161) -> tuple[np.ndarray, np.ndarray]:
    """Slice a PolyData wing along spanwise stations inside (-b/2, b/2) and measure chord lengths."""
    ys = np.linspace(-0.999 * half_span, 0.999 * half_span, n_stations)
    chords = []
    for y_val in ys:
        slc = mesh.slice(normal="y", origin=(0.0, float(y_val), 0.0))
        assert slc.n_points > 0, f"Empty spanwise slice at y={y_val}"
        xmin, xmax, _, _, _, _ = slc.bounds
        chords.append(float(xmax - xmin))
    return ys, np.asarray(chords, dtype=float)


def test_build_airplane_3d_accepts_multiple_input_types_and_validates():
    """build_airplane_3d handles WingDesign, vectors, JobConfig, dicts and rejects invalid inputs."""
    x_smooth = default_vector("smooth")
    d_smooth = decode(x_smooth, "smooth")
    job = JobConfig(winglets=WingletConfig(enabled=True))

    ap_from_design = build_airplane_3d(d_smooth)
    ap_from_vec = build_airplane_3d(x_smooth, param_mode="smooth")
    ap_from_legacy = build_airplane_3d(default_vector("legacy"), param_mode="legacy")
    ap_from_job = build_airplane_3d(job)
    ap_from_dict = build_airplane_3d(
        {
            "span": 1.6,
            "chords": [0.36, 0.30, 0.24, 0.17, 0.10],
            "sweeps": [24.0, 24.0, 24.0, 24.0],
            "twists": [0.0, -0.5, -1.5, -2.5, -3.5],
            "camber": 0.015,
            "reflex": 0.010,
            "dihedral_deg": 3.0,
            "winglets": {"enabled": True, "height_m": 0.09},
        }
    )

    assert isinstance(ap_from_design, asb.Airplane)
    assert len(ap_from_design.wings) == 1
    assert len(ap_from_vec.wings) == 1
    assert len(ap_from_legacy.wings) == 1
    assert len(ap_from_job.wings) == 1
    assert len(ap_from_dict.wings) == 1
    assert len(ap_from_job.wings[0].xsecs) == 11
    assert len(ap_from_dict.wings[0].xsecs) == 11

    # Verify dihedral raises wing tips (wingtip-to-winglet junction stations) in +Z symmetrically
    tip_left_z = ap_from_dict.wings[0].xsecs[1].xyz_le[2]
    tip_right_z = ap_from_dict.wings[0].xsecs[-2].xyz_le[2]
    expected_z = 0.8 * np.tan(np.radians(3.0))
    assert np.isclose(tip_left_z, expected_z)
    assert np.isclose(tip_right_z, expected_z)

    # Verify continuous wing + winglets mesh is an exact mirror across y=0
    pts_full, _ = ap_from_dict.wings[0].mesh_body()
    pts_mirrored = pts_full * np.array([1.0, -1.0, 1.0])
    order_a = np.lexsort((pts_full[:, 2], pts_full[:, 1], pts_full[:, 0]))
    order_b = np.lexsort((pts_mirrored[:, 2], pts_mirrored[:, 1], pts_mirrored[:, 0]))
    assert np.allclose(pts_full[order_a], pts_mirrored[order_b], atol=1e-12)

    with pytest.raises(ValueError):
        build_airplane_3d("invalid")
    with pytest.raises(ValueError):
        build_airplane_3d(d_smooth, dihedral_deg=60.0)
    with pytest.raises(ValueError):
        build_airplane_3d(d_smooth, minimum_airfoil_TE_thickness=-0.001)
    with pytest.raises(ValueError):
        build_airplane_3d(d_smooth, n_airfoil_points=2)


def test_enforce_minimum_te_thickness_thickens_sharp_airfoil():
    """Sharp trailing edges are thickened to at least minimum_airfoil_TE_thickness."""
    coords = airfoil_coordinates(0.015, 0.010, 0.1008)
    raw_af = asb.Airfoil(name="sharp", coordinates=coords)
    assert raw_af.TE_thickness() < 1e-6

    thick_af = enforce_minimum_te_thickness(raw_af, DEFAULT_MIN_TE_THICKNESS)
    assert thick_af.TE_thickness() >= DEFAULT_MIN_TE_THICKNESS - 1e-9

    # Already-thick airfoil should remain unchanged
    same_af = enforce_minimum_te_thickness(thick_af, 0.001)
    assert np.allclose(same_af.coordinates, thick_af.coordinates)

    with pytest.raises(ValueError):
        enforce_minimum_te_thickness(raw_af, -0.01)


@pytest.mark.parametrize("with_winglets", [False, True])
def test_polydata_mesh_is_clean_triangulated_and_manifold(with_winglets: bool):
    """Cleaned PyVista PolyData has no isolated points, all triangles, valid normals, and is watertight."""
    x_vec = default_vector("smooth")
    winglets = (
        WingletConfig(enabled=True, height_m=0.08, cant_angle_deg=80.0, toe_in_deg=6.0) if with_winglets else None
    )
    dihedral = 2.5 if with_winglets else 0.0

    airplane = build_airplane_3d(
        x_vec,
        mission=Mission(),
        winglets=winglets,
        dihedral_deg=dihedral,
        minimum_airfoil_TE_thickness=0.002,
    )
    mesh = airplane_to_polydata(airplane)
    report = validate_mesh(mesh)

    assert report["n_points"] > 0
    assert report["n_cells"] > 0
    assert report["n_isolated_points"] == 0
    assert report["is_all_triangles"] is True
    assert report["is_manifold"] is True
    assert report["n_open_edges"] == 0
    assert report["min_cell_area"] > 0.0
    assert report["surface_area"] > 0.0
    assert np.isfinite(report["volume"]) and report["volume"] > 0.0

    assert "Normals" in mesh.cell_data
    assert "Normals" in mesh.point_data
    cell_norms = np.asarray(mesh.cell_data["Normals"], dtype=float)
    point_norms = np.asarray(mesh.point_data["Normals"], dtype=float)
    assert np.all(np.isfinite(cell_norms))
    assert np.all(np.isfinite(point_norms))
    assert np.allclose(np.linalg.norm(cell_norms, axis=1), 1.0, atol=1e-5)
    assert np.allclose(np.linalg.norm(point_norms, axis=1), 1.0, atol=1e-5)


def test_geometric_dimensions_match_design_within_half_percent():
    """PyVista bounding box span and mean chord match the input design within 0.5%."""
    # 1) Rectangular untwisted, unswept wing: direct bounding box check for both span and chord
    rect_design = WingDesign(
        span=1.80,
        chords=np.array([0.30, 0.30, 0.30, 0.30, 0.30]),
        sweeps=np.array([0.0, 0.0, 0.0, 0.0]),
        twists=np.array([0.0, 0.0, 0.0, 0.0, 0.0]),
        camber=0.015,
        reflex=0.010,
    )
    rect_mesh = build_wing_mesh(rect_design)
    xmin, xmax, ymin, ymax, _, _ = rect_mesh.bounds
    measured_span = float(ymax - ymin)
    measured_chord = float(xmax - xmin)
    assert abs(measured_span - rect_design.span) / rect_design.span <= 0.005
    assert abs(measured_chord - 0.30) / 0.30 <= 0.005

    # 2) Swept, tapered, twisted default flying wing: span via bounding box, mean chord via slices
    default_design = decode(default_vector("smooth"), "smooth")
    pf = planform(default_design)
    mesh = build_wing_mesh(default_design, mission=Mission())
    _, _, ymin, ymax, _, _ = mesh.bounds
    wing_span_measured = float(ymax - ymin)
    assert abs(wing_span_measured - pf.span) / pf.span <= 0.005

    ys, slice_chords = _measure_slice_chords(mesh, pf.span / 2.0)
    trapz_fn = getattr(np, "trapezoid", None) or np.trapz
    measured_area = float(trapz_fn(slice_chords, ys))
    measured_mean_chord = measured_area / float(ys[-1] - ys[0])
    expected_mean_chord = float(pf.S / pf.span)
    assert abs(measured_mean_chord - expected_mean_chord) / expected_mean_chord <= 0.005

    measured_mac = float(trapz_fn(slice_chords**2, ys) / measured_area)
    assert abs(measured_mac - pf.mac) / pf.mac <= 0.005


@pytest.mark.parametrize("with_winglets", [False, True])
def test_export_stl_writes_and_reloads_watertight_mesh(tmp_path: Path, with_winglets: bool):
    """export_stl writes a valid binary STL that reloads cleanly in PyVista."""
    design = decode(default_vector("smooth"), "smooth")
    winglets = WingletConfig(enabled=True) if with_winglets else None
    out_stl = tmp_path / "nested" / ("wing_wl.stl" if with_winglets else "wing.stl")

    ref_mesh = build_wing_mesh(design, mission=Mission(), winglets=winglets, minimum_airfoil_TE_thickness=0.002)
    written_path = export_stl(
        design,
        out_stl,
        minimum_TE_thickness=0.002,
        mission=Mission(),
        winglets=winglets,
    )

    assert written_path == out_stl
    assert out_stl.exists()
    assert out_stl.stat().st_size > 84

    reloaded = pv.read(str(out_stl))
    assert isinstance(reloaded, pv.PolyData)
    assert reloaded.n_cells == ref_mesh.n_cells
    assert reloaded.is_all_triangles
    assert np.allclose(reloaded.bounds, ref_mesh.bounds, rtol=1e-5, atol=1e-5)

    reloaded_clean = reloaded.clean(tolerance=1e-7, absolute=True)
    assert reloaded_clean is not None
    rep = validate_mesh(reloaded_clean)
    assert rep["is_manifold"] is True
    assert rep["n_open_edges"] == 0
    assert rep["n_isolated_points"] == 0
    assert rep["n_connected_components"] == 1
    assert rep["volume"] > 0.0


@pytest.mark.parametrize(
    ("cant_deg", "toe_in_deg", "dihedral_deg", "min_te"),
    [
        (80.0, 0.0, 0.0, 0.002),
        (80.0, 10.0, 0.0, 0.002),
        (75.0, 10.0, 3.0, 0.005),
        (90.0, 8.0, 2.5, 0.001),
    ],
)
def test_canted_winglet_mesh_is_continuous_watertight_and_aligned(
    cant_deg: float,
    toe_in_deg: float,
    dihedral_deg: float,
    min_te: float,
):
    """Canted and toe-in winglets join seamlessly at the wingtips into one manifold watertight shell."""
    design = decode(default_vector("smooth"), "smooth")
    pf = planform(design)
    winglets = WingletConfig(
        enabled=True,
        height_m=0.08,
        cant_angle_deg=cant_deg,
        taper_ratio=0.75,
        toe_in_deg=toe_in_deg,
    )

    airplane = build_airplane_3d(
        design,
        mission=Mission(),
        winglets=winglets,
        dihedral_deg=dihedral_deg,
        minimum_airfoil_TE_thickness=min_te,
    )
    assert len(airplane.wings) == 1
    wing = airplane.wings[0]
    half_span = float(pf.span) / 2.0
    tip_chord = float(pf.c[-1])

    # Wingtip stations serve directly as winglet roots with matching chord and LE position
    assert np.isclose(wing.xsecs[1].chord, tip_chord)
    assert np.isclose(wing.xsecs[-2].chord, tip_chord)
    assert np.isclose(wing.xsecs[1].xyz_le[1], -half_span)
    assert np.isclose(wing.xsecs[-2].xyz_le[1], half_span)
    assert np.isclose(wing.xsecs[-1].xyz_le[2] - wing.xsecs[-2].xyz_le[2], winglets.height_m)

    cleaned_mesh = airplane_to_polydata(airplane)
    report = validate_mesh(cleaned_mesh)
    assert cleaned_mesh.is_all_triangles
    assert cleaned_mesh.is_manifold
    assert report["n_open_edges"] == 0
    assert report["n_isolated_points"] == 0
    assert report["n_connected_components"] == 1
    assert report["min_cell_area"] > 0.0
    assert report["volume"] > 0.0

    # Normals exist, are unit-length, and finite
    for store in (cleaned_mesh.cell_data, cleaned_mesh.point_data):
        norms = np.asarray(store["Normals"], dtype=float)
        assert np.all(np.isfinite(norms))
        assert np.allclose(np.linalg.norm(norms, axis=1), 1.0, atol=1e-5)

    # Exact mirror symmetry across y = 0 (no asymmetric left/right winglet offset)
    pts = np.asarray(cleaned_mesh.points, dtype=float)
    pts_mirrored = pts * np.array([1.0, -1.0, 1.0])
    order_a = np.lexsort((pts[:, 2], pts[:, 1], pts[:, 0]))
    order_b = np.lexsort((pts_mirrored[:, 2], pts_mirrored[:, 1], pts_mirrored[:, 0]))
    assert np.allclose(pts[order_a], pts_mirrored[order_b], atol=1e-10)

    # Junction continuity: just inboard and at the wingtip-to-winglet transition (no lateral TE step)
    inboard_slice = cleaned_mesh.slice(normal="y", origin=(0.0, half_span - 0.004, 0.0))
    near_tip_slice = cleaned_mesh.slice(normal="y", origin=(0.0, half_span - 0.001, 0.0))
    assert inboard_slice.n_points > 0 and near_tip_slice.n_points > 0
    # Mitred junction is smooth: no step larger than a few mm per mm of span near the wingtip
    assert np.isclose(inboard_slice.bounds[0], near_tip_slice.bounds[0], atol=0.015)
    assert np.isclose(inboard_slice.bounds[1], near_tip_slice.bounds[1], atol=0.015)

    # Winglet slice just above the junction keeps the wingtip leading edge (no X/Y detachment)
    wl_slice = cleaned_mesh.slice(normal="z", origin=(0.0, 0.0, wing.xsecs[-2].xyz_le[2] + 0.5 * winglets.height_m))
    assert wl_slice.n_points > 0
    assert np.isclose(wl_slice.bounds[0], wing.xsecs[-2].xyz_le[0], atol=0.002)


def test_excessive_te_thickness_is_rejected_without_crushing_mesh():
    """Requesting a trailing-edge thickness >= 80% of airfoil max thickness raises ValueError."""
    design = decode(default_vector("smooth"), "smooth")
    with pytest.raises(ValueError, match="80 %"):
        build_airplane_3d(
            design,
            mission=Mission(),
            winglets=WingletConfig(enabled=True),
            minimum_airfoil_TE_thickness=0.09,
        )


def test_generate_volume_mesh_creates_valid_su2_with_wall_and_farfield_markers(tmp_path: Path):
    """generate_volume_mesh converts a watertight STL into a .su2 volume mesh with WALL and FARFIELD markers."""
    design = decode(default_vector("smooth"), "smooth")
    stl_path = tmp_path / "geometry" / "wing_light.stl"
    su2_path = tmp_path / "geometry" / "volume_mesh.su2"

    export_stl(
        design,
        stl_path,
        minimum_TE_thickness=0.004,
        mission=Mission(),
        winglets=WingletConfig(enabled=True),
        n_airfoil_points=30,
    )

    out = generate_volume_mesh(
        stl_path,
        su2_path,
        farfield_radius=10.0,
        wall_mesh_size=0.025,
        farfield_mesh_size=6.0,
    )
    assert out == su2_path
    assert su2_path.exists()
    assert su2_path.stat().st_size > 0

    raw_text = su2_path.read_text(encoding="utf-8", errors="replace")
    assert "NDIME= 3" in raw_text
    assert "MARKER_TAG= WALL" in raw_text
    assert "MARKER_TAG= FARFIELD" in raw_text

    info = inspect_su2_mesh(su2_path, check_orientation=True)
    assert info["ndime"] == 3
    assert info["nelem"] > 0
    assert info["npoin"] > 0
    assert info["markers"]["WALL"] > 0
    assert 0 < info["markers"]["FARFIELD"] < 3000
    assert info["n_negative_volume_tets"] == 0
    assert info["n_zero_volume_tets"] == 0
    assert info["min_tet_volume"] > 0.0
    assert info["n_misoriented_boundary_faces"] == 0

    with pytest.raises(FileNotFoundError):
        generate_volume_mesh(tmp_path / "missing.stl", su2_path)
    with pytest.raises(ValueError):
        generate_volume_mesh(stl_path, su2_path, farfield_radius=0.8)


def test_su2_orientation_fixer_reorients_inverted_tets_and_faces(tmp_path: Path):
    """_check_and_orient_su2_mesh detects and repairs inverted tetrahedra and outward boundary triangles."""
    su2_file = tmp_path / "inverted.su2"
    su2_file.write_text(
        "\n".join(
            [
                "NDIME= 3",
                "NELEM= 1",
                "10 0 2 1 3 0",
                "NPOIN= 4",
                "0.0 0.0 0.0 0",
                "1.0 0.0 0.0 1",
                "0.0 1.0 0.0 2",
                "0.0 0.0 1.0 3",
                "NMARK= 1",
                "MARKER_TAG= WALL",
                "MARKER_ELEMS= 1",
                "5 0 2 1",
            ]
        )
        + "\n",
        encoding="utf-8",
    )

    before = inspect_su2_mesh(su2_file, check_orientation=True)
    assert before["n_negative_volume_tets"] == 1
    assert before["min_tet_volume"] < 0.0
    assert before["n_misoriented_boundary_faces"] == 1

    fixed = _check_and_orient_su2_mesh(su2_file, fix_in_place=True)
    assert fixed["n_reoriented_tets"] == 1
    assert fixed["n_reoriented_faces"] == 1
    assert fixed["n_negative_volume_tets"] == 0
    assert fixed["n_misoriented_boundary_faces"] == 0

    after = inspect_su2_mesh(su2_file, check_orientation=True)
    assert after["n_negative_volume_tets"] == 0
    assert after["n_zero_volume_tets"] == 0
    assert after["min_tet_volume"] > 0.0
    assert after["n_misoriented_boundary_faces"] == 0


def test_build_wing_mesh_accepts_reloaded_dataclass_instances():
    """build_wing_mesh accepts stale reloaded WingletConfig and Mission dataclass copies from session_state."""
    from dataclasses import make_dataclass

    StaleWingletConfig = make_dataclass(
        "WingletConfig",
        [
            ("enabled", bool, True),
            ("height_m", float, 0.08),
            ("cant_angle_deg", float, 80.0),
            ("taper_ratio", float, 0.75),
            ("toe_in_deg", float, 6.0),
            ("surface_density_kg_m2", float, 0.12),
            ("root_reinforcement_mass_kg", float, 0.015),
            ("cnb_min", float, 0.001),
            ("source_is_provisional", bool, True),
        ],
    )
    StaleWingletConfig.__module__ = "droneopt.config"

    StaleMission = make_dataclass(
        "Mission",
        [("thickness_ratio", float, Mission().thickness_ratio)],
    )
    StaleMission.__module__ = "droneopt.config"

    stale_wl = StaleWingletConfig()
    stale_mission = StaleMission()
    assert not isinstance(stale_wl, WingletConfig)
    assert not isinstance(stale_mission, Mission)

    mesh = build_wing_mesh(
        default_vector("smooth"),
        mission=stale_mission,
        winglets=stale_wl,
    )
    rep = validate_mesh(mesh)
    assert rep["is_manifold"] is True
    assert rep["n_open_edges"] == 0
    assert rep["n_connected_components"] == 1
