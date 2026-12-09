"""Unit and integration tests for 3D CFD post-processing, VTU ingestion, and VLM vs CFD comparison."""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

from typing import Any

import numpy as np
import pytest
import pyvista as pv
from streamlit.testing.v1 import AppTest

from droneopt.config import JobConfig, WingletConfig, default_vector
from droneopt.geometry_3d import (
    Viewer3DOptions,
    build_3d_plotter,
    build_native_cfd_plotter,
    build_wing_mesh,
    ingest_cfd_vtk,
    integrate_surface_forces,
    launch_native_cfd_viewer,
    recommend_render_strategy,
    select_cfd_result_file,
)
from droneopt.service import (
    DEFAULT_SAMPLE_VTU_REL,
    build_viewer_3d_options,
    build_vlm_vs_cfd_comparison,
    list_available_cfd_results,
    prepare_3d_viewer_context,
)


def test_sample_cfd_result_vtu_exists_and_ingests_cleanly():
    """Bundled data/sample_cfd_result.vtu exists, is lightweight, and contains Cp, p, U, friction, and streamlines."""
    sample_path = Path(__file__).parents[1] / DEFAULT_SAMPLE_VTU_REL
    assert sample_path.exists()
    assert 10_000 < sample_path.stat().st_size < 1_000_000

    ds = ingest_cfd_vtk(sample_path)
    assert ds.surface_mesh.n_cells > 0
    assert ds.streamlines_mesh is not None
    assert ds.streamlines_mesh.n_cells > 0

    for scalar in ("Cp", "p", "U_mag", "tau_w_mag"):
        assert scalar in ds.surface_mesh.point_data
        arr = np.asarray(ds.surface_mesh.point_data[scalar], dtype=float)
        assert np.all(np.isfinite(arr))

    for vec in ("U", "wall_friction"):
        assert vec in ds.surface_mesh.point_data
        arr = np.asarray(ds.surface_mesh.point_data[vec], dtype=float)
        assert arr.ndim == 2 and arr.shape[1] == 3
        assert np.all(np.isfinite(arr))
        assert np.max(np.linalg.norm(arr, axis=1)) > 0.0

    # Streamlines span across wings and winglets
    _, _, ymin, ymax, _, zmax = ds.streamlines_mesh.bounds
    assert (ymax - ymin) > 1.2
    assert zmax > 0.05

    assert ds.global_metrics["CL"] > 0.0
    assert ds.global_metrics["CD"] > 0.0
    assert ds.global_metrics["finesse"] > 0.0


def test_ingest_cfd_vtk_handles_aliases_volumetric_grid_and_force_integration(tmp_path: Path):
    """ingest_cfd_vtk reads raw VTK/VTU aliases, generates streamlines on 3D grids, and integrates forces."""
    # 1) Volumetric grid (.vtu) with OpenFOAM-like alias names ('Pressure', 'Velocity')
    grid = pv.ImageData(
        dimensions=(10, 10, 10),
        spacing=(0.25, 0.25, 0.25),
        origin=(-0.5, -1.0, -0.5),
    ).cast_to_unstructured_grid()
    pts = grid.points
    p_inf = 100000.0
    rho_inf = 1.2
    u_inf = 20.0
    q_inf = 0.5 * rho_inf * u_inf**2
    grid.point_data["Pressure"] = p_inf - 0.4 * q_inf * np.exp(-(pts[:, 0] ** 2 + pts[:, 2] ** 2))
    grid.point_data["Velocity"] = np.column_stack(
        [np.full(len(pts), u_inf), np.zeros(len(pts)), np.full(len(pts), 1.0)]
    )
    vol_vtu = tmp_path / "vol_solution.vtu"
    grid.save(str(vol_vtu))

    wing_mesh = build_wing_mesh(default_vector("smooth"))
    ds_vol = ingest_cfd_vtk(
        vol_vtu,
        p_inf_pa=p_inf,
        rho_inf_kg_m3=rho_inf,
        u_inf_ms=u_inf,
        alpha_deg=3.0,
        wing_mesh=wing_mesh,
        n_streamlines=10,
    )
    assert ds_vol.volume_mesh is not None
    assert "Cp" in ds_vol.surface_mesh.point_data
    assert "p" in ds_vol.surface_mesh.point_data
    assert ds_vol.streamlines_mesh is not None and ds_vol.streamlines_mesh.n_cells > 0
    assert np.isfinite(ds_vol.global_metrics["CL"])

    # 2) Surface .vtk with wallShearStress alias and force integration sanity
    surf = wing_mesh.copy(deep=True)
    norms = np.asarray(surf.point_data["Normals"], dtype=float)
    surf.point_data["Cp"] = -0.5 * norms[:, 2]
    surf.point_data["wallShearStress"] = np.tile([0.4, 0.0, 0.0], (surf.n_points, 1))
    surf_vtk = tmp_path / "skin.vtk"
    surf.save(str(surf_vtk))

    ds_surf = ingest_cfd_vtk(surf_vtk, rho_inf_kg_m3=1.225, u_inf_ms=16.0, alpha_deg=2.0)
    assert "wall_friction" in ds_surf.surface_mesh.point_data
    assert ds_surf.global_metrics["CL"] > 0.0
    assert ds_surf.global_metrics["CD"] > 0.0

    forces = integrate_surface_forces(ds_surf.surface_mesh, rho_inf_kg_m3=1.225, u_inf_ms=16.0, alpha_deg=2.0)
    assert forces["CL"] == pytest.approx(ds_surf.global_metrics["CL"])

    with pytest.raises(FileNotFoundError):
        ingest_cfd_vtk(tmp_path / "missing.vtu")


def test_build_3d_plotter_renders_cp_streamlines_and_friction_vectors():
    """build_3d_plotter renders Cp skin colormap, 3D streamlines, and wall-friction glyphs."""
    sample_path = Path(__file__).parents[1] / DEFAULT_SAMPLE_VTU_REL
    ds = ingest_cfd_vtk(sample_path)

    plotter = build_3d_plotter(
        ds.surface_mesh,
        options=Viewer3DOptions(
            show_cp=True,
            scalar_field="Cp",
            show_streamlines=True,
            show_friction_vectors=True,
            show_axes=True,
            show_cg=True,
            show_np=True,
        ),
        cg_xyz=(0.18, 0.0, 0.0),
        np_xyz=(0.21, 0.0, 0.0),
        cfd_data=ds,
    )
    try:
        actors = plotter.actors
        assert "wing_mesh" in actors
        assert actors["wing_mesh"].mapper.scalar_visibility is True
        assert "cfd_streamlines" in actors
        assert "friction_glyphs" in actors
        assert "cg_marker" in actors
        assert "np_marker" in actors
    finally:
        plotter.close()


def test_vlm_vs_cfd_comparison_and_viewer_context():
    """build_vlm_vs_cfd_comparison generates CL, CD, L/D, Cm rows and prepare_3d_viewer_context attaches them."""
    job = JobConfig(winglets=WingletConfig(enabled=True))
    sample_path = Path(__file__).parents[1] / DEFAULT_SAMPLE_VTU_REL

    opts = build_viewer_3d_options(
        show_cp=True,
        scalar_field="Cp",
        show_streamlines=True,
        show_friction_vectors=True,
    )
    ctx = prepare_3d_viewer_context(
        job,
        options=opts,
        vtu_source=sample_path,
        include_cfd_comparison=True,
    )
    try:
        df = ctx["comparison_df"]
        assert list(df["Grandeur"]) == [
            "Portance (CL)",
            "Traînée (CD)",
            "Finesse (L/D)",
            "Moment de tangage (Cm)",
        ]
        assert list(df.columns) == ["Grandeur", "VLM", "CFD (RANS)", "Écart absolu", "Écart relatif (%)"]
        assert df["VLM"].notna().all()
        assert df["CFD (RANS)"].notna().all()
        assert "cfd_streamlines" in ctx["plotter"].actors
    finally:
        ctx["plotter"].close()

    comp = build_vlm_vs_cfd_comparison(
        job,
        cfd_metrics={"CL": 0.25, "CD": 0.025, "Cm": -0.01, "alpha_deg": 3.0, "v_inf_ms": 16.0},
    )
    assert comp["cfd_metrics"]["finesse"] == pytest.approx(10.0)


def test_app_cfd_postprocessing_toggles_and_comparison_table():
    """Streamlit app enables Cp colormap, streamlines, friction vectors, and shows VLM vs CFD table."""
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception

    # VLM vs CFD comparison dataframe is rendered
    matching_dfs = [
        df.value
        for df in app.dataframe
        if "Grandeur" in df.value.columns and "CFD (RANS)" in df.value.columns
    ]
    assert len(matching_dfs) == 1
    assert list(matching_dfs[0]["Grandeur"]) == [
        "Portance (CL)",
        "Traînée (CD)",
        "Finesse (L/D)",
        "Moment de tangage (Cm)",
    ]

    # Toggle advanced CFD overlays in sidebar without error
    app.toggle(key="viewer3d.show_cp").set_value(True).run()
    assert not app.exception
    app.selectbox(key="viewer3d.scalar_field").set_value("Mach").run()
    assert not app.exception
    app.selectbox(key="viewer3d.cmap").set_value("jet").run()
    assert not app.exception
    app.toggle(key="viewer3d.show_grid").set_value(False).run()
    assert not app.exception
    app.toggle(key="viewer3d.show_streamlines").set_value(True).run()
    assert not app.exception
    app.toggle(key="viewer3d.show_friction").set_value(True).run()
    assert not app.exception
    assert app.get_by_key("viewer3d.open_native_btn") is not None


def test_select_cfd_result_file_prioritizes_volume_over_surface_fallback(tmp_path: Path):
    """select_cfd_result_file prioritizes flow.vtu and falls back to surface_flow.vtu or flow_solution.vtu."""
    results_dir = tmp_path / "case_a" / "results"
    results_dir.mkdir(parents=True)
    assert select_cfd_result_file(results_dir) is None

    surf_vtu = results_dir / "surface_flow.vtu"
    surf_vtu.write_text("<VTKFile/>", encoding="utf-8")
    picked_surf = select_cfd_result_file(results_dir)
    assert picked_surf is not None
    assert picked_surf["path"] == surf_vtu
    assert picked_surf["kind"] == "surface"

    # Empty flow.vtu must still fall back to surface_flow.vtu
    flow_vtu = results_dir / "flow.vtu"
    flow_vtu.write_bytes(b"")
    picked_empty = select_cfd_result_file(results_dir)
    assert picked_empty is not None
    assert picked_empty["path"] == surf_vtu

    # Non-empty flow.vtu takes top priority and links companion surface_flow.vtu
    flow_vtu.write_text("<VTKFile>volume</VTKFile>", encoding="utf-8")
    picked_vol = select_cfd_result_file(tmp_path / "case_a")
    assert picked_vol is not None
    assert picked_vol["path"] == flow_vtu
    assert picked_vol["kind"] == "volume"
    assert picked_vol["companion_surface_path"] == surf_vtu

    # Hybrid flow_solution.vtu fallback in a separate case directory
    hybrid_dir = tmp_path / "case_b" / "results"
    hybrid_dir.mkdir(parents=True)
    hybrid_vtu = hybrid_dir / "flow_solution.vtu"
    hybrid_vtu.write_text("<VTKFile>hybrid</VTKFile>", encoding="utf-8")
    picked_hyb = select_cfd_result_file(hybrid_dir)
    assert picked_hyb is not None
    assert picked_hyb["path"] == hybrid_vtu
    assert picked_hyb["kind"] == "hybrid"


def test_ingest_su2_volume_and_companion_surface_extracts_mach_p_cp_velocity(tmp_path: Path):
    """ingest_cfd_vtk resolves flow.vtu + surface_flow.vtu and extracts p, Mach, U, and Cp."""
    res_dir = tmp_path / "design_x" / "results"
    res_dir.mkdir(parents=True)

    vol = pv.ImageData(
        dimensions=(12, 12, 10),
        spacing=(0.25, 0.25, 0.20),
        origin=(-0.5, -1.2, -0.8),
    ).cast_to_unstructured_grid()
    pts = vol.points
    vol.point_data["Pressure"] = 100129.0 - 45.0 * np.exp(-(pts[:, 0] ** 2))
    vol.point_data["Pressure_Coefficient"] = -0.35 * np.exp(-(pts[:, 0] ** 2))
    vol.point_data["Mach"] = np.full(len(pts), 0.048, dtype=float)
    vol.point_data["Velocity"] = np.column_stack(
        [np.full(len(pts), 16.0), np.zeros(len(pts)), np.full(len(pts), 0.8)]
    )
    vol.save(str(res_dir / "flow.vtu"))

    surf = build_wing_mesh(default_vector("smooth"))
    norms = np.asarray(surf.point_data["Normals"], dtype=float)
    surf.point_data["Pressure_Coefficient"] = -0.5 * norms[:, 2]
    surf.point_data["Pressure"] = 100129.0 + surf.point_data["Pressure_Coefficient"] * 155.0
    surf.point_data["Mach"] = np.full(surf.n_points, 0.052, dtype=float)
    surf.point_data["Velocity"] = np.tile([16.0, 0.0, 0.4], (surf.n_points, 1))
    surf.point_data["Skin_Friction_Coefficient"] = np.tile([0.004, 0.0, 0.0], (surf.n_points, 1))
    surf.cast_to_unstructured_grid().save(str(res_dir / "surface_flow.vtu"))

    # Create metadata so list_available_cfd_results discovers the case
    (tmp_path / "design_x" / "case_metadata.json").write_text("{}", encoding="utf-8")
    discovered = list_available_cfd_results(tmp_path)
    assert len(discovered) == 1
    assert discovered[0]["path"] == res_dir / "flow.vtu"
    assert discovered[0]["kind"] == "volume"

    ds = ingest_cfd_vtk(res_dir)
    assert ds.source_kind == "volume"
    assert ds.volume_n_cells == vol.n_cells
    assert ds.surface_n_cells == surf.n_cells
    for scalar in ("Cp", "p", "Mach", "U_mag"):
        assert scalar in ds.available_scalars
        assert scalar in ds.surface_mesh.point_data
    assert "U" in ds.available_vectors
    assert ds.streamlines_mesh is not None and ds.streamlines_mesh.n_cells > 0


def test_recommend_render_strategy_and_native_cfd_plotter_and_launcher(tmp_path: Path):
    """Hybrid strategy switches to native on dense meshes, and native plotter/launcher configure cleanly."""
    strat_web = recommend_render_strategy(1602)
    assert strat_web["mode"] == "web"
    assert strat_web["use_native_recommended"] is False

    strat_native = recommend_render_strategy(42445)
    assert strat_native["mode"] == "native_recommended"
    assert strat_native["use_native_recommended"] is True

    # Build a lightweight volume + surface pair to validate native plotter and detached launcher
    res_dir = tmp_path / "results"
    res_dir.mkdir()
    vol = pv.ImageData(
        dimensions=(10, 10, 8),
        spacing=(0.25, 0.25, 0.20),
        origin=(-0.5, -1.0, -0.5),
    ).cast_to_unstructured_grid()
    vol.point_data["Pressure_Coefficient"] = np.linspace(-0.8, 0.4, vol.n_points)
    vol.point_data["Mach"] = np.full(vol.n_points, 0.05)
    vol.point_data["Velocity"] = np.tile([16.0, 0.0, 0.5], (vol.n_points, 1))
    vol_path = res_dir / "flow.vtu"
    vol.save(str(vol_path))

    surf = build_wing_mesh(default_vector("smooth"))
    surf.point_data["Pressure_Coefficient"] = -0.4 * np.asarray(surf.point_data["Normals"])[:, 2]
    surf.point_data["Mach"] = np.full(surf.n_points, 0.05)
    surf.cast_to_unstructured_grid().save(str(res_dir / "surface_flow.vtu"))

    plotter = build_native_cfd_plotter(
        res_dir,
        scalar_field="Cp",
        cmap="jet",
        show_streamlines=True,
        show_volume_slice=True,
        show_axes=True,
        show_grid=True,
        off_screen=True,
    )
    try:
        assert "wing_mesh" in plotter.actors
        assert "volume_slice_y0" in plotter.actors
        assert "cfd_streamlines" in plotter.actors
        assert "Cp" in plotter.scalar_bars
        assert any("CubeAxesActor" in name for name in plotter.actors)
    finally:
        plotter.close()

    captured: dict[str, Any] = {}

    def fake_popen(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs

        class _Proc:
            pid = 4242

        return _Proc()

    launch = launch_native_cfd_viewer(
        res_dir,
        scalar_field="Mach",
        cmap="jet",
        popen_fn=fake_popen,
    )
    assert launch["pid"] == 4242
    assert launch["vtu_path"] == str(vol_path)
    assert "--view-vtu" in launch["command"]
    assert "Mach" in launch["command"]
    assert "jet" in launch["command"]
    assert captured["kwargs"]["env"]["PYVISTA_OFF_SCREEN"] == "false"
