"""Géométrie : profil paramétrique, objet AeroSandbox, maillage STL de l'aile."""
from __future__ import annotations

import struct

import numpy as np

from .config import decode, planform, ETA


def airfoil_coordinates(camber: float, reflex: float, thickness: float, n: int = 60) -> np.ndarray:
    """Profil à épaisseur NACA 4 chiffres, ligne de cambrure parabolique + terme de réflexe.

    Retourne (N, 2) : bord de fuite extrados -> bord d'attaque -> bord de fuite intrados.
    camber, reflex, thickness : fractions de la corde.
    """
    beta = np.linspace(0.0, np.pi, n)
    x = 0.5 * (1.0 - np.cos(beta))
    yt = 5.0 * thickness * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                            + 0.2843 * x**3 - 0.1036 * x**4)
    yc = 4.0 * camber * x * (1.0 - x) - 6.75 * reflex * x**2 * (1.0 - x)
    dyc = 4.0 * camber * (1.0 - 2.0 * x) - 6.75 * reflex * (2.0 * x - 3.0 * x**2)
    th = np.arctan(dyc)
    xu, yu = x - yt * np.sin(th), yc + yt * np.cos(th)
    xl, yl = x + yt * np.sin(th), yc - yt * np.cos(th)
    X = np.concatenate([xu[::-1], xl[1:]])
    Y = np.concatenate([yu[::-1], yl[1:]])
    return np.column_stack([X, Y])


def build_airplane(x_vec, mission):
    """Construit l'avion AeroSandbox (import tardif : le reste du module marche sans)."""
    import aerosandbox as asb

    d = decode(x_vec)
    p = planform(d)
    coords = airfoil_coordinates(d["camber"], d["reflex"], mission.thickness_ratio)
    af = asb.Airfoil(name="custom", coordinates=coords)
    xsecs = [
        asb.WingXSec(xyz_le=[float(p["x_le"][i]), float(p["y"][i]), 0.0],
                     chord=float(p["c"][i]), twist=float(d["twists"][i]), airfoil=af)
        for i in range(len(ETA))
    ]
    wing = asb.Wing(name="Aile", symmetric=True, xsecs=xsecs)
    x_ref = 0.30 * float(p["c"][0])
    return asb.Airplane(name="aile_volante", wings=[wing], xyz_ref=[x_ref, 0.0, 0.0]), p, d


def sections_table(x_vec, mission) -> list[dict]:
    """Sections pour import CAO : y, x_le, corde, vrillage."""
    d = decode(x_vec)
    p = planform(d)
    return [dict(station=i, y_m=float(p["y"][i]), x_le_m=float(p["x_le"][i]),
                 chord_m=float(p["c"][i]), twist_deg=float(d["twists"][i]))
            for i in range(len(ETA))]


# --------------------------------------------------------------------------- #
# Export STL (ASCII/binaire) : aile pleine, envergure complète, unités en mm
# --------------------------------------------------------------------------- #
def wing_triangles(x_vec, mission, n_pts: int = 60, n_sub: int = 6) -> np.ndarray:
    """Retourne un tableau (T, 3, 3) de triangles (mètres)."""
    d = decode(x_vec)
    p = planform(d)
    coords = airfoil_coordinates(d["camber"], d["reflex"], mission.thickness_ratio, n_pts)
    if np.allclose(coords[0], coords[-1], atol=1e-9):   # bord de fuite vif : point dupliqué -> maillage dégénéré
        coords = coords[:-1]

    # Sous-division spanwise pour un rendu lisse (interpolation linéaire de la géométrie)
    y_half = np.linspace(0.0, p["span"] / 2.0, n_sub * (len(ETA) - 1) + 1)
    c = np.interp(y_half, p["y"], p["c"])
    xle = np.interp(y_half, p["y"], p["x_le"])
    tw = np.interp(y_half, p["y"], d["twists"])
    y_all = np.concatenate([-y_half[:0:-1], y_half])
    c_all = np.concatenate([c[:0:-1], c])
    xle_all = np.concatenate([xle[:0:-1], xle])
    tw_all = np.concatenate([tw[:0:-1], tw])

    rings = []
    for yk, ck, xk, tk in zip(y_all, c_all, xle_all, tw_all):
        px, pz = coords[:, 0] * ck, coords[:, 1] * ck
        th = np.radians(tk)   # positif = cabré : le bord de fuite descend
        xr = px * np.cos(th) + pz * np.sin(th)
        zr = pz * np.cos(th) - px * np.sin(th)
        rings.append(np.column_stack([xk + xr, np.full_like(xr, yk), zr]))
    rings = np.array(rings)            # (K, N, 3)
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


def write_stl(path: str, tris: np.ndarray, scale: float = 1000.0) -> None:
    """STL binaire. scale=1000 : mètres -> millimètres."""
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
