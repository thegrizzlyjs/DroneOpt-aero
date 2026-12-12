"""Géométrie : profil paramétrique, objet AeroSandbox, maillage STL de l'aile."""

from __future__ import annotations

import struct
from typing import Any

import numpy as np

from .config import (
    AirfoilProfile,
    FinConfig,
    Mission,
    Planform,
    TailConfig,
    WingDesign,
    WingletConfig,
    decode,
    edf_thickness_scale,
    planform,
)


def airfoil_coordinates(camber: float, reflex: float, thickness: float, n: int = 60) -> np.ndarray:
    """Generate upper and lower coordinates for a cambered reflex airfoil.

    Args:
        camber: Maximum camber as a fraction of chord.
        reflex: Reflex magnitude as a fraction of chord.
        thickness: Maximum thickness as a fraction of chord.
        n: Number of chordwise cosine stations per surface.

    Returns:
        An (N, 2) array ordered from upper trailing edge to lower trailing edge.
    """
    profile = AirfoilProfile(camber=camber, reflex=reflex, thickness_ratio=thickness, n_points=n)
    beta = np.linspace(0.0, np.pi, profile.n_points)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = (
        5.0
        * profile.thickness_ratio
        * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2 + 0.2843 * x**3 - 0.1036 * x**4)
    )
    yc = 4.0 * profile.camber * x * (1.0 - x) - 6.75 * profile.reflex * x**2 * (1.0 - x)
    dyc = 4.0 * profile.camber * (1.0 - 2.0 * x) - 6.75 * profile.reflex * (2.0 * x - 3.0 * x**2)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    X = np.concatenate([xu[::-1], xl[1:]])
    Y = np.concatenate([yu[::-1], yl[1:]])
    return np.column_stack([X, Y])


def body_section(xy: np.ndarray, y: float, spacing: float) -> np.ndarray:
    """Scale paired upper/lower ordinates about the original camber line."""
    if not spacing:
        return xy
    profile = xy.copy()
    scale = edf_thickness_scale(np.array([y]), spacing)[0]
    t = np.clip(xy[:, 0], 0, 1)
    profile[:, 1] += (xy[:, 1] - xy[::-1, 1]) * (scale - 1) * (0.25 + 2.3 * t**3)
    return profile


def build_fin_wing(plan: Planform, fins: FinConfig, *, tail: TailConfig | None = None) -> Any:
    """Build an AeroSandbox vertical stabilizer wing (single/central or symmetric twin fins)."""
    import aerosandbox as asb

    fin_airfoil = asb.Airfoil(name=fins.airfoil_name.lower())
    half_span = float(plan["span"]) / 2.0
    dx_sweep = float(fins.height_m) * float(np.tan(np.radians(fins.sweep_deg)))
    tip_chord = float(fins.resolved_tip_chord_m)

    if fins.is_single:
        if tail is not None and tail.enabled and tail.mount_fins_on_tail:
            x_te_center = float(plan["x_le"][0]) + float(plan["c"][0])
            x_root_le = x_te_center + float(tail.length_m) - float(fins.root_chord_m)
            z_base = float(tail.z_offset_m) + 0.5 * float(tail.tip_diameter_m)
        else:
            x_wing_le = float(np.interp(0.0, plan["y"], plan["x_le"]))
            c_wing_local = float(np.interp(0.0, plan["y"], plan["c"]))
            x_root_le = x_wing_le + float(fins.x_offset_fraction) * c_wing_local
            z_base = 0.0
        return asb.Wing(
            name="FinCentral",
            symmetric=False,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[x_root_le, 0.0, z_base],
                    chord=float(fins.root_chord_m),
                    twist=0.0,
                    airfoil=fin_airfoil,
                ),
                asb.WingXSec(
                    xyz_le=[x_root_le + dx_sweep, 0.0, z_base + float(fins.height_m)],
                    chord=tip_chord,
                    twist=0.0,
                    airfoil=fin_airfoil,
                ),
            ],
        )

    y_wing = float(fins.resolve_y_offset_m(half_span))
    x_wing_le = float(np.interp(y_wing, plan["y"], plan["x_le"]))
    c_wing_local = float(np.interp(y_wing, plan["y"], plan["c"]))
    x_root_le = x_wing_le + float(fins.x_offset_fraction) * c_wing_local
    cant_rad = float(np.radians(fins.cant_deg))
    dy_tip = float(fins.height_m) * float(np.sin(cant_rad))
    dz_tip = float(fins.height_m) * float(np.cos(cant_rad))
    y_root = max(y_wing, 1e-3) if (y_wing == 0.0 and abs(fins.cant_deg) < 1e-6) else y_wing
    return asb.Wing(
        name="FinTwin",
        symmetric=True,
        xsecs=[
            asb.WingXSec(
                xyz_le=[x_root_le, y_root, 0.0],
                chord=float(fins.root_chord_m),
                twist=float(fins.toe_in_deg),
                airfoil=fin_airfoil,
            ),
            asb.WingXSec(
                xyz_le=[x_root_le + dx_sweep, y_root + dy_tip, dz_tip],
                chord=tip_chord,
                twist=float(fins.toe_in_deg),
                airfoil=fin_airfoil,
            ),
        ],
    )


def build_airplane(
    x_vec: np.ndarray,
    mission: Mission,
    param_mode: str = "smooth",
    winglets: WingletConfig | None = None,
    fins: FinConfig | None = None,
    tail: TailConfig | None = None,
) -> tuple[Any, Planform, WingDesign]:
    """Build an AeroSandbox airplane model and return its planform and design.

    Args:
        x_vec: Optimization vector in the selected parameterization.
        mission: Mission configuration used for wing thickness.
        param_mode: "smooth" or "legacy" geometry encoding.
        winglets: Optional winglet geometry; omitted to preserve the original airplane.
        fins: Optional vertical fin geometry; omitted when disabled.
        tail: Optional rear tail geometry used when mounting single fins on the tail tip.

    Returns:
        A tuple of (AeroSandbox airplane, planform dictionary, decoded design).
    """
    import aerosandbox as asb

    d = decode(x_vec, param_mode, mission)
    p = planform(d)
    twists = d.twist_at(p.y)
    coords = airfoil_coordinates(d["camber"], d["reflex"], mission.thickness_ratio)
    af = asb.Airfoil(name="custom", coordinates=coords)
    xsecs = [
        asb.WingXSec(
            xyz_le=[float(p["x_le"][i]), float(p["y"][i]), 0.0],
            chord=float(p["c"][i]),
            twist=float(twists[i]),
            airfoil=asb.Airfoil(name="edf", coordinates=body_section(coords, p.y[i], d.edf_spacing_m))
            if d.edf_spacing_m
            else af,
        )
        for i in range(len(p.y))
    ]
    wing = asb.Wing(name="Aile", symmetric=True, xsecs=xsecs)
    x_ref = 0.30 * float(p["c"][0])
    wings = [wing]
    if winglets is not None and winglets.enabled:
        height = winglets.height_m
        cant = np.radians(winglets.cant_angle_deg)
        half_span = float(p["span"]) / 2.0
        tip_chord = float(p["c"][-1])
        tip_x_le = float(p["x_le"][-1])
        winglet_airfoil = asb.Airfoil(name="naca0009")
        winglet = asb.Wing(
            name="Winglets",
            symmetric=True,
            xsecs=[
                asb.WingXSec(
                    xyz_le=[tip_x_le, half_span, 0.0],
                    chord=tip_chord,
                    twist=winglets.toe_in_deg,
                    airfoil=winglet_airfoil,
                ),
                asb.WingXSec(
                    xyz_le=[
                        tip_x_le,
                        half_span + height / np.tan(cant),
                        height,
                    ],
                    chord=tip_chord * winglets.taper_ratio,
                    twist=winglets.toe_in_deg,
                    airfoil=winglet_airfoil,
                ),
            ],
        )
        wings.append(winglet)
    if fins is not None and fins.enabled:
        wings.append(build_fin_wing(p, fins, tail=tail))
    advanced = tail.afterbody if tail is not None and tail.enabled else None
    if advanced is not None and tail is not None:
        origin = np.array([p.c[0], 0.0, tail.z_offset_m])
        for root, tip in advanced.panels():
            if tip[1] < root[1]:
                root, tip = tip, root
                chords = [0.75 * advanced.panel_chord_m, advanced.panel_chord_m]
            else:
                chords = [advanced.panel_chord_m, 0.75 * advanced.panel_chord_m]
            wings.append(
                asb.Wing(
                    name="Empennage",
                    xsecs=[
                        asb.WingXSec(xyz_le=point + origin, chord=chord, airfoil=asb.Airfoil("naca0010"))
                        for point, chord in zip((root, tip), chords)
                    ],
                )
            )
    airplane = asb.Airplane(name="aile_volante", wings=wings, xyz_ref=[x_ref, 0.0, 0.0])
    if advanced is not None:
        airplane.afterbody_derivatives = advanced.barrowman_derivatives(p.c[0], x_ref, p.S, p.mac, p.span)
    return airplane, p, d


def sections_table(x_vec: np.ndarray, mission: Mission, param_mode: str = "smooth") -> list[dict[str, Any]]:
    """Return planform-section data for CAD or visualization export.

    Args:
        x_vec: Optimization vector in the selected parameterization.
        mission: Mission configuration used for wing properties.
        param_mode: "smooth" or "legacy" geometry encoding.

    Returns:
        A list of dictionaries containing station, span, leading edge, chord, and twist.
    """
    d = decode(x_vec, param_mode, mission)
    p = planform(d)
    twists = d.twist_at(p.y)
    return [
        {
            "station": i,
            "y_m": float(p["y"][i]),
            "x_le_m": float(p["x_le"][i]),
            "chord_m": float(p["c"][i]),
            "twist_deg": float(twists[i]),
        }
        for i in range(len(p.y))
    ]


# --------------------------------------------------------------------------- #
# Export STL (ASCII/binaire) : aile pleine, envergure complète, unités en mm
# --------------------------------------------------------------------------- #
def wing_triangles(
    x_vec: np.ndarray, mission: Mission, n_pts: int = 60, n_sub: int = 6, param_mode: str = "smooth"
) -> np.ndarray:
    """Generate a closed triangular mesh for the full symmetric wing.

    Args:
        x_vec: Optimization vector in the selected parameterization.
        mission: Mission configuration used for wing thickness.
        n_pts: Number of airfoil-coordinate stations.
        n_sub: Number of spanwise subdivisions per geometric segment.
        param_mode: "smooth" or "legacy" geometry encoding.

    Returns:
        A (T, 3, 3) triangle array in meters.
    """
    assert n_pts >= 3
    assert n_sub >= 1
    d = decode(x_vec, param_mode, mission)
    p = planform(d)
    twists = d.twist_at(p.y)
    coords = airfoil_coordinates(d["camber"], d["reflex"], mission.thickness_ratio, n_pts)
    full_section = coords
    if np.allclose(coords[0], coords[-1], atol=1e-9):  # bord de fuite vif : point dupliqué -> maillage dégénéré
        coords = coords[:-1]

    # Sous-division spanwise pour un rendu lisse (interpolation linéaire de la géométrie)
    y_half = np.r_[np.linspace(p.y[:-1], p.y[1:], n_sub, endpoint=False).T.ravel(), p.y[-1]]
    c = np.interp(y_half, p["y"], p["c"])
    xle = np.interp(y_half, p["y"], p["x_le"])
    tw = np.interp(y_half, p["y"], twists)
    y_all = np.concatenate([-y_half[:0:-1], y_half])
    c_all = np.concatenate([c[:0:-1], c])
    xle_all = np.concatenate([xle[:0:-1], xle])
    tw_all = np.concatenate([tw[:0:-1], tw])

    rings_list = []
    for yk, ck, xk, tk in zip(y_all, c_all, xle_all, tw_all):
        local = body_section(full_section, yk, d.edf_spacing_m)[: len(coords)]
        px, pz = local[:, 0] * ck, local[:, 1] * ck
        th = np.radians(tk)  # positif = cabré : le bord de fuite descend
        xr = px * np.cos(th) + pz * np.sin(th)
        zr = pz * np.cos(th) - px * np.sin(th)
        rings_list.append(np.column_stack([xk + xr, np.full_like(xr, yk), zr]))
    rings = np.array(rings_list)  # (K, N, 3)
    K, N, _ = rings.shape

    tris = []
    for k in range(K - 1):
        a, b = rings[k], rings[k + 1]
        for j in range(N):
            j2 = (j + 1) % N
            tris.append([a[j], a[j2], b[j2]])
            tris.append([a[j], b[j2], b[j]])
    for ring, flip in ((rings[0], False), (rings[-1], True)):
        ctr = ring.mean(axis=0)
        for j in range(N):
            j2 = (j + 1) % N
            tris.append([ctr, ring[j2], ring[j]] if flip else [ctr, ring[j], ring[j2]])
    return np.array(tris)


def planform_outline(
    x_vec: np.ndarray, param_mode: str = "smooth", mission: Mission | None = None
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Build mirrored spanwise, leading-edge, and trailing-edge coordinates for a planform."""
    p = planform(decode(x_vec, param_mode, mission))
    y = np.concatenate([-p.y[::-1], p.y[1:]])
    le = np.concatenate([p.x_le[::-1], p.x_le[1:]])
    te = le + np.concatenate([p.c[::-1], p.c[1:]])
    return y, le, te


def export_wing_stl(path: str, x_vec: np.ndarray, mission: Mission, param_mode: str = "smooth") -> None:
    """Generate and write a binary STL mesh for the given design vector."""
    tris = wing_triangles(x_vec, mission, param_mode=param_mode)
    write_stl(path, tris)


def write_stl(path: str, tris: np.ndarray, scale: float = 1000.0) -> None:
    """Write a binary STL mesh.

    Args:
        path: Destination STL path.
        tris: Triangle array with shape (T, 3, 3).
        scale: Coordinate scale factor; 1000 converts meters to millimeters.
    """
    assert tris.ndim == 3 and tris.shape[1:] == (3, 3)
    assert scale > 0
    t = tris * scale
    n = np.cross(t[:, 1] - t[:, 0], t[:, 2] - t[:, 0])
    norm = np.linalg.norm(n, axis=1, keepdims=True)
    n = np.divide(n, norm, out=np.zeros_like(n), where=norm > 0)
    with open(path, "wb") as f:
        f.write(b"droneopt flying wing".ljust(80, b" "))
        f.write(struct.pack("<I", len(t)))
        rec = np.zeros(len(t), dtype=[("n", "<f4", 3), ("v", "<f4", (3, 3)), ("a", "<u2")])
        rec["n"], rec["v"] = n, t
        f.write(rec.tobytes())
