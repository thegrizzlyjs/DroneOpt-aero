"""Unit and Streamlit UI integration tests for the 3D viewer and stpyvista integration."""
from __future__ import annotations

import ctypes.util
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv
from streamlit.testing.v1 import AppTest

from droneopt.config import JobConfig, WingletConfig, default_vector
from droneopt.geometry_3d import (
    Viewer3DOptions,
    build_3d_plotter,
    configure_headless_vtk,
    export_stl_bytes,
    validate_mesh,
)
from droneopt.service import build_viewer_3d_options, prepare_3d_viewer_context


def test_configure_headless_vtk_sets_env_and_linux_backend(monkeypatch: pytest.MonkeyPatch):
    """configure_headless_vtk sets VTK_SILENT_OUTPUT=1 and selects EGL/OSMesa on headless Linux."""
    monkeypatch.delenv("VTK_SILENT_OUTPUT", raising=False)
    monkeypatch.delenv("PYVISTA_OFF_SCREEN", raising=False)
    monkeypatch.delenv("DISPLAY", raising=False)
    monkeypatch.delenv("WAYLAND_DISPLAY", raising=False)
    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW", raising=False)
    monkeypatch.setattr(sys, "platform", "linux")
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "/usr/lib/libEGL.so" if name == "EGL" else None)

    info_egl = configure_headless_vtk(force_off_screen=True)
    assert info_egl["vtk_silent_output"] == "1"
    assert os.environ["VTK_SILENT_OUTPUT"] == "1"
    assert info_egl["headless"] is True
    assert info_egl["off_screen"] is True
    assert info_egl["opengl_window"] == "vtkEGLRenderWindow"

    monkeypatch.delenv("VTK_DEFAULT_OPENGL_WINDOW", raising=False)
    monkeypatch.setattr(ctypes.util, "find_library", lambda name: "/usr/lib/libOSMesa.so" if name == "OSMesa" else None)
    info_osmesa = configure_headless_vtk(force_off_screen=True)
    assert info_osmesa["opengl_window"] == "vtkOSOpenGLRenderWindow"


def test_build_3d_plotter_toggles_wireframe_axes_and_markers():
    """build_3d_plotter applies surface/wireframe style, axes, CG sphere, and NP marker."""
    x_vec = default_vector("smooth")
    cg_xyz = (0.18, 0.0, 0.0)
    np_xyz = (0.21, 0.0, 0.0)

    plotter_surface = build_3d_plotter(
        x_vec,
        options=Viewer3DOptions(wireframe=False, show_axes=True, show_cg=True, show_np=True),
        cg_xyz=cg_xyz,
        np_xyz=np_xyz,
    )
    try:
        actors = plotter_surface.actors
        assert "wing_mesh" in actors
        assert actors["wing_mesh"].prop.representation.name == "SURFACE"
        assert {"axis_x", "axis_y", "axis_z"}.issubset(actors.keys())
        assert "cg_marker" in actors
        assert "np_marker" in actors
        assert np.allclose(actors["cg_marker"].center, cg_xyz, atol=1e-5)
        assert np.allclose(actors["np_marker"].center, np_xyz, atol=1e-5)
    finally:
        plotter_surface.close()

    plotter_wire = build_3d_plotter(
        x_vec,
        options=Viewer3DOptions(wireframe=True, show_axes=False, show_cg=False, show_np=False),
        cg_xyz=cg_xyz,
        np_xyz=np_xyz,
    )
    try:
        actors_w = plotter_wire.actors
        assert "wing_mesh" in actors_w
        assert actors_w["wing_mesh"].prop.representation.name == "WIREFRAME"
        assert not ({"axis_x", "axis_y", "axis_z"} & set(actors_w.keys()))
        assert "cg_marker" not in actors_w
        assert "np_marker" not in actors_w
    finally:
        plotter_wire.close()


def test_export_stl_bytes_produces_valid_reloadable_stl(tmp_path: Path):
    """export_stl_bytes returns a non-empty binary STL buffer that reloads as a manifold mesh."""
    x_vec = default_vector("smooth")
    stl_bytes = export_stl_bytes(
        x_vec,
        minimum_TE_thickness=0.002,
        winglets=WingletConfig(enabled=True),
    )
    assert isinstance(stl_bytes, bytes)
    assert len(stl_bytes) > 84

    tmp_stl = tmp_path / "from_bytes.stl"
    tmp_stl.write_bytes(stl_bytes)
    raw_reloaded = pv.read(str(tmp_stl))
    assert isinstance(raw_reloaded, pv.PolyData)
    reloaded = raw_reloaded.clean(tolerance=1e-7, absolute=True)
    assert reloaded is not None
    report = validate_mesh(reloaded)
    assert report["is_all_triangles"] is True
    assert report["is_manifold"] is True
    assert report["n_open_edges"] == 0
    assert report["volume"] > 0.0


def test_prepare_3d_viewer_context_supports_start_vlm_and_chosen():
    """prepare_3d_viewer_context resolves start estimate, VLM start_eval, and chosen design."""
    job = JobConfig()
    opts = build_viewer_3d_options(wireframe=False, show_axes=True, show_cg=True, show_np=True)

    ctx_est = prepare_3d_viewer_context(job, options=opts)
    try:
        assert ctx_est["source_used"] == "start"
        assert ctx_est["markers_source"] == "estimate"
        assert ctx_est["mesh_report"]["is_manifold"] is True
        assert len(ctx_est["stl_bytes"]) > 84
    finally:
        ctx_est["plotter"].close()

    ctx_vlm = prepare_3d_viewer_context(
        job,
        start_eval={"valid": True, "x_cg_m": 0.165, "x_np_m": 0.195},
        options=opts,
    )
    try:
        assert ctx_vlm["markers_source"] == "vlm"
        assert np.isclose(ctx_vlm["x_cg_m"], 0.165)
        assert np.isclose(ctx_vlm["x_np_m"], 0.195)
    finally:
        ctx_vlm["plotter"].close()

    chosen = {
        "run": "demo-run",
        "x": [float(v) for v in job.start()],
        "job": job.to_dict(),
        "best": {"x_cg_m": 0.172, "x_np_m": 0.205},
    }
    ctx_chosen = prepare_3d_viewer_context(job, chosen=chosen, source="chosen", options=opts)
    try:
        assert ctx_chosen["source_used"] == "chosen"
        assert ctx_chosen["markers_source"] == "vlm"
        assert ctx_chosen["file_name"] == "aile_retenue.stl"
        assert np.isclose(ctx_chosen["x_cg_m"], 0.172)
        assert np.isclose(ctx_chosen["x_np_m"], 0.205)
    finally:
        ctx_chosen["plotter"].close()

    with pytest.raises(ValueError):
        prepare_3d_viewer_context(job, source="invalid")


def test_app_3d_viewer_tab_sidebar_toggles_and_stl_download():
    """Streamlit app renders the 3D CAD tab, sidebar toggles, stpyvista viewer, and STL download."""
    app_path = Path(__file__).parents[1] / "app.py"
    app = AppTest.from_file(str(app_path), default_timeout=30).run()
    assert not app.exception

    assert any("Modèle 3D & CAO" in tab.label for tab in app.tabs)
    assert app.get_by_key("viewer3d.download_stl") is not None

    for key in (
        "viewer3d.wireframe",
        "viewer3d.show_axes",
        "viewer3d.show_cg",
        "viewer3d.show_np",
    ):
        assert app.get_by_key(key) is not None

    # Toggle wireframe on and markers off; ensure clean rerun with no exception
    app.toggle(key="viewer3d.wireframe").set_value(True).run()
    assert not app.exception
    app.toggle(key="viewer3d.show_axes").set_value(False).run()
    assert not app.exception
    app.toggle(key="viewer3d.show_cg").set_value(False).run()
    assert not app.exception
    app.toggle(key="viewer3d.show_np").set_value(False).run()
    assert not app.exception
