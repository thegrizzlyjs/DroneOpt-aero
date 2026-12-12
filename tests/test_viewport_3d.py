"""Tests unitaires Qt6/PyVista du moteur de post-traitement 3D (AerodynamicViewport3D)."""

from __future__ import annotations

import os
import sys
from pathlib import Path

os.environ.setdefault("QT_QPA_PLATFORM", "offscreen")

sys.path.insert(0, str(Path(__file__).parents[1]))

import numpy as np
import pytest
import pyvista as pv
from PySide6.QtCore import QSize, Qt
from PySide6.QtGui import QResizeEvent
from PySide6.QtWidgets import QApplication

from droneopt.config import PropellerConfig
from droneopt.desktop.main_window import DroneOptMainWindow
from droneopt.desktop.viewport_3d import (
    ALLOWED_COLORMAPS,
    AerodynamicControlPanel,
    AerodynamicViewport3D,
    compute_scalar_clim,
)


def _build_synthetic_flow_grid() -> pv.UnstructuredGrid:
    """Build a 3D CFD calibration grid with Cp, Pressure, Mach, Velocity, TKE, Y_Plus, and vortex Q > 1000."""
    grid = pv.ImageData(
        dimensions=(21, 25, 13),
        spacing=(0.06, 0.065, 0.05),
        origin=(-0.2, -0.78, -0.3),
    ).cast_to_unstructured_grid()
    pts = np.asarray(grid.points, dtype=float)
    x, y, z = pts[:, 0], pts[:, 1], pts[:, 2]

    # Rankine-like wingtip/wake vortex centered along (y=0.0, z=0.0) for strong Q-criterion and low Cp core
    r_c2 = 0.06**2
    r2 = y**2 + z**2 + r_c2
    gamma_eff = 1.6  # peak swirl ~ 13 m/s -> Q > 5000 s^-2 in core
    u_inf = 18.0
    vx = (
        u_inf
        + 4.0 * np.exp(-((x - 0.35) ** 2) / 0.12 - (y**2 + z**2) / 0.08)
        - 8.0 * np.exp(-((x + 0.1) ** 2 + y**2 + z**2) / 0.04)
    )
    vy = -gamma_eff * z / r2
    vz = gamma_eff * y / r2
    vel = np.column_stack([vx, vy, vz])
    v_mag = np.linalg.norm(vel, axis=1)

    cp = 1.0 - (v_mag / u_inf) ** 2
    p_inf = 101325.0
    q_inf = 0.5 * 1.225 * u_inf**2
    pressure = p_inf + cp * q_inf
    mach = v_mag / 340.3
    tke = 0.05 * (v_mag - u_inf) ** 2 + 0.02
    y_plus = 0.8 + 30.0 * np.exp(-(z**2) / 0.02)

    grid.point_data["Velocity"] = vel
    grid.point_data["Pressure_Coefficient"] = cp
    grid.point_data["Pressure"] = pressure
    grid.point_data["Mach"] = mach
    grid.point_data["TKE"] = tke
    grid.point_data["Y_Plus"] = y_plus
    return grid


@pytest.fixture()
def sample_vtu_file(tmp_path: Path) -> Path:
    """Create a temporary 3D calibration VTU file representing SU2 flow.vtu output."""
    vtu_path = tmp_path / "flow.vtu"
    grid = _build_synthetic_flow_grid()
    grid.save(str(vtu_path))
    return vtu_path


def test_viewport_initialization(qtbot) -> None:
    """Instancie AerodynamicViewport3D offscreen et valide la réactivité de plotter.interactor."""
    viewport = AerodynamicViewport3D()
    qtbot.addWidget(viewport)
    viewport.resize(720, 480)
    viewport.show()
    qtbot.waitExposed(viewport)

    assert viewport.plotter is not None
    assert viewport.plotter.interactor is not None
    assert viewport.plotter.interactor.isVisible()

    # Dispatch Qt resize and mouse click events directly to plotter.interactor
    before_count = viewport.plotter.interactor.event_count
    QApplication.sendEvent(
        viewport.plotter.interactor,
        QResizeEvent(QSize(640, 420), QSize(720, 480)),
    )
    qtbot.mouseClick(viewport.plotter.interactor, Qt.MouseButton.LeftButton)
    QApplication.processEvents()

    assert viewport.plotter.interactor.event_count > before_count
    assert viewport.plotter.interactor.last_mouse_pos is not None

    # Validate camera projection modes and 5 aerodynamic presets
    viewport.set_projection_mode("orthographic")
    assert viewport.plotter.camera.parallel_projection is True
    viewport.set_projection_mode("perspective")
    assert viewport.plotter.camera.parallel_projection is False

    for preset in ("isometric", "profile", "top", "front", "rear_propeller"):
        viewport.set_camera_preset(preset)


def test_vtu_loading_and_scalar_switch(qtbot, sample_vtu_file: Path) -> None:
    """Charge un VTU de calibration, vérifie l'absence d'erreurs et valide Cp -> Mach."""
    viewport = AerodynamicViewport3D()
    qtbot.addWidget(viewport)
    viewport.show()

    meta = viewport.load_flow_results(sample_vtu_file)
    assert meta["kind"] == "volume"
    assert meta["n_cells"] > 0
    assert viewport.mesh_volume is not None
    assert viewport.mesh_surface is not None
    assert viewport.active_scalar == "Pressure_Coefficient"
    assert viewport.mesh_surface.active_scalars_name == "Pressure_Coefficient"

    # Vérifier le calcul robuste par centiles 2% - 98% vs bornes manuelles
    cp_vals = np.asarray(viewport.mesh_surface.point_data["Pressure_Coefficient"], dtype=float)
    auto_clim = compute_scalar_clim(cp_vals, auto_percentile=True)
    assert auto_clim[0] > float(np.min(cp_vals)) - 1e-6
    assert auto_clim[1] < float(np.max(cp_vals)) + 1e-6

    # Bascule dynamique vers Mach et palettes supportées
    for cmap in ALLOWED_COLORMAPS:
        clim_mach = viewport.set_scalar_field("Mach", cmap=cmap, auto_percentile=True)
        assert viewport.active_scalar == "Mach"
        assert viewport.active_cmap == cmap
        assert viewport.mesh_surface.active_scalars_name == "Mach"
        assert clim_mach[1] > clim_mach[0]

    # Bascule bornes manuelles
    manual = viewport.set_scalar_field("|V|", cmap="viridis", auto_percentile=False, clim=(10.0, 30.0))
    assert manual == pytest.approx((10.0, 30.0))
    assert viewport.active_scalar == "|V|"


def test_slice_filter_generation(qtbot, sample_vtu_file: Path) -> None:
    """Applique une coupe orthogonale longitudinale (X = 0.4 m) et vérifie n_cells > 0."""
    viewport = AerodynamicViewport3D()
    qtbot.addWidget(viewport)
    viewport.load_flow_results(sample_vtu_file)

    slice_x = viewport.update_orthogonal_slice(
        "X",
        0.4,
        "Pressure_Coefficient",
        show_vectors=True,
    )
    assert slice_x is not None
    assert slice_x.n_cells > 0
    assert viewport.current_slice_actor is not None
    assert viewport.current_slice_glyphs_actor is not None
    # Le plan est exactement situé en X = 0.4 m
    assert np.allclose(slice_x.points[:, 0], 0.4, atol=1e-5)

    slice_y = viewport.update_orthogonal_slice("Y", 0.0, "Mach")
    assert slice_y is not None and slice_y.n_cells > 0

    slice_z = viewport.update_orthogonal_slice("Z", 0.0, "Pressure")
    assert slice_z is not None and slice_z.n_cells > 0


def test_streamline_generation(qtbot, sample_vtu_file: Path) -> None:
    """Valide la génération RK45 des tubes de courant sans NaN dans les vecteurs intégrés."""
    viewport = AerodynamicViewport3D()
    qtbot.addWidget(viewport)
    viewport.load_flow_results(sample_vtu_file)

    tubes = viewport.generate_streamlines(
        seed_point=(0.0, 0.0, 0.0),
        radius=0.18,
        n_points=30,
        tube_radius=0.002,
        source_mode="sphere",
    )
    assert tubes is not None
    assert tubes.n_cells > 0
    assert viewport.current_streamlines_raw is not None
    assert viewport.current_streamlines_actor is not None

    raw_pts = np.asarray(viewport.current_streamlines_raw.points, dtype=float)
    raw_vel = np.asarray(viewport.current_streamlines_raw.point_data["Velocity"], dtype=float)
    assert not np.isnan(raw_pts).any()
    assert not np.isnan(raw_vel).any()
    assert np.max(np.linalg.norm(raw_vel, axis=1)) > 0.0

    tube_pts = np.asarray(tubes.points, dtype=float)
    tube_vel = np.asarray(tubes.point_data["Velocity"], dtype=float)
    assert not np.isnan(tube_pts).any()
    assert not np.isnan(tube_vel).any()

    # Injection depuis une ligne amont
    tubes_line = viewport.generate_streamlines(
        seed_point=(-0.1, -0.4, 0.0),
        line_end=(-0.1, 0.4, 0.0),
        n_points=25,
        source_mode="line",
    )
    assert tubes_line is not None and tubes_line.n_cells > 0


def test_particles_isosurface_probe_propeller_and_hd_screenshot(
    qtbot,
    sample_vtu_file: Path,
    tmp_path: Path,
) -> None:
    """Valide particules 60 FPS, iso-surfaces Cp/Q, vtkPointPicker OSD, fusion hélice et PNG HD 2x."""
    viewport = AerodynamicViewport3D()
    qtbot.addWidget(viewport)
    viewport.resize(640, 480)
    viewport.show()

    # Dossier multi-fichiers contenant flow.vtu + surface_flow.vtu + hélice synthétique
    case_dir = sample_vtu_file.parent
    surf_path = case_dir / "surface_flow.vtu"
    surf_grid = pv.Sphere(center=(0.35, 0.0, 0.0), radius=0.16).cast_to_unstructured_grid()
    n_pts = surf_grid.n_points
    surf_grid.point_data["Pressure_Coefficient"] = np.linspace(-1.2, 0.6, n_pts)
    surf_grid.point_data["Mach"] = np.full(n_pts, 0.055)
    surf_grid.point_data["Velocity"] = np.tile([18.5, 0.2, 0.1], (n_pts, 1))
    surf_grid.save(str(surf_path))

    prop_dummy = pv.Cylinder(center=(0.65, 0.0, 0.0), direction=(1.0, 0.0, 0.0), radius=0.12, height=0.03).triangulate()
    info = viewport.load_flow_results(
        case_dir,
        propeller_cfg=PropellerConfig(enabled=False),
        propeller_mesh=prop_dummy,
    )
    assert Path(info["path"]) == sample_vtu_file
    assert Path(info["companion_surface_path"]) == surf_path
    assert viewport.propeller_mesh is not None
    assert viewport.current_propeller_actor is not None

    # Animation de particules 60 FPS le long des streamlines
    viewport.generate_streamlines(seed_point=(0.0, 0.0, 0.0), radius=0.18, n_points=24)
    viewport.start_particle_animation(fps=60, speed=1.5)
    assert viewport.particle_timer.isActive()
    cloud = viewport.step_particles(0.1)
    assert cloud is not None and cloud.n_points > 0
    assert viewport.current_particles_actor is not None
    viewport.stop_particle_animation()
    assert not viewport.particle_timer.isActive()

    # Iso-surfaces Cp et Critère Q + opacité solide
    iso_cp = viewport.update_isosurface("Pressure_Coefficient", iso_value=-1.0, surface_opacity=0.25)
    assert iso_cp is not None and iso_cp.n_cells > 0
    assert viewport.surface_opacity == pytest.approx(0.25)

    q_arr = viewport.compute_q_criterion()
    assert q_arr is not None and float(np.max(q_arr)) > 1000.0
    iso_q = viewport.update_isosurface("Q_Criterion", iso_value=1000.0, surface_opacity=0.15)
    assert iso_q is not None and iso_q.n_cells > 0

    # Sonde ponctuelle (vtkPointPicker + probe_point + OSD)
    viewport.enable_point_probe(True)
    probe_res = viewport.probe_point((0.35, 0.0, 0.0))
    assert probe_res is not None
    assert np.isfinite(probe_res["Cp"])
    assert np.isfinite(probe_res["Mach"])
    assert "Cp=" in viewport.osd_label.text()
    assert "Mach=" in viewport.osd_label.text()

    # Test vtkPointPicker au centre de l'écran via clic Qt
    viewport.set_camera_preset("isometric")
    qtbot.mouseClick(viewport.plotter.interactor, Qt.MouseButton.LeftButton)
    picked = viewport.pick_display_point(
        viewport.plotter.interactor.width() // 2,
        viewport.plotter.interactor.height() // 2,
        qt_coords=True,
    )
    assert picked is not None

    # Capture d'écran HD transparente 1x et 2x
    out_png = tmp_path / "capture_2x.png"
    img_1x = viewport.capture_screenshot(scale=1, transparent_background=True)
    img_2x = viewport.capture_screenshot(out_png, scale=2, transparent_background=True)
    assert img_1x.ndim == 3 and img_1x.shape[2] == 4
    assert img_2x.shape[0] == 2 * img_1x.shape[0]
    assert img_2x.shape[1] == 2 * img_1x.shape[1]
    assert img_2x.shape[2] == 4
    assert out_png.exists() and out_png.stat().st_size > 0

    # Liaison panneau de contrôle <-> viewport + intégration MainWindow
    panel = AerodynamicControlPanel(viewport)
    qtbot.addWidget(panel)
    panel.combo_scalar.setCurrentText("Mach")
    assert viewport.active_scalar == "Mach"

    window = DroneOptMainWindow()
    qtbot.addWidget(window)
    assert window.postproc_3d_tab.control_panel._viewport is window.viewport_3d
