"""Dedicated SU2 Gmsh volume meshing, bidirectional marker reconciliation, and propulsion BC helpers."""

from __future__ import annotations

import inspect
import math
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import numpy as np

from .config import (
    FinConfig,
    JetConfig,
    Mission,
    PropellerConfig,
    TailConfig,
    WingDesign,
    WingletConfig,
    planform,
)
from .errors import MeshGenerationError
from .geometry_3d import (
    DEFAULT_MIN_TE_THICKNESS,
    _check_and_orient_su2_mesh,
    _generate_3d_tetrahedral_mesh_with_fallback,
    _gmsh_session,
    _populate_fused_occ_aircraft,
    generate_su2_mesh_with_fins,
    generate_volume_mesh,
    inspect_su2_mesh,
)

_SU2_BC_MARKER_KEYS = frozenset(
    {
        "MARKER_HEATFLUX",
        "MARKER_ISOTHERMAL",
        "MARKER_FAR",
        "MARKER_EULER",
        "MARKER_SYM",
        "MARKER_WALL",
        "MARKER_ACTDISK",
        "MARKER_INLET",
        "MARKER_OUTLET",
        "MARKER_SUPERSONIC_INLET",
        "MARKER_SUPERSONIC_OUTLET",
        "MARKER_ENGINE_INFLOW",
        "MARKER_ENGINE_EXHAUST",
    }
)
_SU2_OUTPUT_MARKER_KEYS = frozenset({"MARKER_PLOTTING", "MARKER_MONITORING"})
_CP_AIR_J_KG_K = 1004.5


def _is_numeric_token(token: str) -> bool:
    """Return True if a SU2 configuration token parses cleanly as a finite float."""
    try:
        return math.isfinite(float(token))
    except ValueError:
        return False


def parse_su2_cfg_markers(cfg_path: Path | str) -> tuple[set[str], set[str]]:
    """Parse SU2 .cfg marker directives into (boundary_condition_markers, output_markers).

    Args:
        cfg_path: Path to the SU2 ``.cfg`` file.

    Returns:
        Tuple ``(bc_markers, output_markers)`` containing boundary markers assigned to physical
        boundary conditions and markers listed in plotting/monitoring directives.
    """
    path = Path(cfg_path)
    if not path.is_file():
        return set(), set()

    bc_markers: set[str] = set()
    output_markers: set[str] = set()
    all_keys = _SU2_BC_MARKER_KEYS | _SU2_OUTPUT_MARKER_KEYS

    for raw_line in path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.split("%", 1)[0].strip()
        if "=" not in line:
            continue
        key, rhs = (part.strip() for part in line.split("=", 1))
        key_up = key.upper()
        if key_up not in all_keys:
            continue

        inner = rhs.strip()
        if inner.startswith("(") and inner.endswith(")"):
            inner = inner[1:-1]
        tokens = [tok.strip() for tok in inner.split(",") if tok.strip()]
        if not tokens:
            continue

        target_set = bc_markers if key_up in _SU2_BC_MARKER_KEYS else output_markers
        if key_up == "MARKER_ACTDISK":
            for i in range(0, len(tokens), 8):
                for name_tok in tokens[i : i + 2]:
                    if name_tok.upper() != "NONE" and not _is_numeric_token(name_tok):
                        target_set.add(name_tok)
        elif key_up == "MARKER_INLET":
            for i in range(0, len(tokens), 6):
                name_tok = tokens[i]
                if name_tok.upper() != "NONE" and not _is_numeric_token(name_tok):
                    target_set.add(name_tok)
        elif key_up == "MARKER_OUTLET":
            for i in range(0, len(tokens), 2):
                name_tok = tokens[i]
                if name_tok.upper() != "NONE" and not _is_numeric_token(name_tok):
                    target_set.add(name_tok)
        else:
            for tok in tokens:
                if tok.upper() != "NONE" and not _is_numeric_token(tok):
                    target_set.add(tok)

    return bc_markers, output_markers


def extract_su2_cfg_markers(cfg_path: Path | str) -> set[str]:
    """Return all boundary and output marker names declared inside a SU2 ``.cfg`` file."""
    bc_markers, output_markers = parse_su2_cfg_markers(cfg_path)
    return bc_markers | output_markers


def validate_su2_cfg_markers(cfg_path: Path | str, su2_info: Mapping[str, Any]) -> None:
    """Validate strict bidirectional concordance between ``.cfg`` and ``.su2`` markers.

    Ensures:
    1. Every marker referenced in ``.cfg`` exists and is non-empty in ``.su2``.
    2. Every non-empty boundary marker in ``.su2`` is assigned a physical BC in ``.cfg``
       (preventing SU2 fatal startup errors on unassigned orphan mesh markers).
    """
    bc_markers, output_markers = parse_su2_cfg_markers(cfg_path)
    declared = bc_markers | output_markers
    if not declared:
        return

    raw_markers = su2_info.get("markers") or {}
    mesh_markers = {str(k): int(v) for k, v in raw_markers.items()}

    missing = sorted(m for m in declared if m not in mesh_markers or mesh_markers.get(m, 0) <= 0)
    if missing:
        raise MeshGenerationError(
            "Incohérence marqueurs SU2 (.cfg vs .su2) — marqueur(s) manquant(s) ou vide(s) : "
            f"{', '.join(missing)} (marqueurs présents dans le maillage : {mesh_markers})."
        )

    nonempty_mesh_markers = {m for m, count in mesh_markers.items() if count > 0}
    unassigned = sorted(m for m in nonempty_mesh_markers if m not in bc_markers)
    if unassigned:
        raise MeshGenerationError(
            "Incohérence marqueurs SU2 (.su2 vs .cfg) — marqueur(s) du maillage non assigné(s) "
            f"à une condition aux limites dans .cfg : {', '.join(unassigned)} "
            f"(assignés : {sorted(bc_markers)})."
        )


def compute_jet_boundary_conditions(
    jet: JetConfig,
    *,
    u_inf_ms: float,
    rho_inf_kg_m3: float,
    p_inf_pa: float,
    t_inf_k: float,
    s_ref_m2: float,
    cd_vlm: float | None = None,
    throttle_to_drag: bool = True,
) -> dict[str, float]:
    """Compute physically consistent SU2 inlet/exhaust conditions for a JetConfig thruster.

    Args:
        jet: Jet propulsion configuration.
        u_inf_ms: Freestream speed (m/s).
        rho_inf_kg_m3: Freestream air density (kg/m^3).
        p_inf_pa: Freestream static pressure (Pa).
        t_inf_k: Freestream static temperature (K).
        s_ref_m2: Wing reference area (m^2).
        cd_vlm: Optional cruise drag coefficient used to trim cruise throttle.
        throttle_to_drag: When True, trims cruise jet thrust to required aerodynamic drag
            clamped by available thrust; when False, uses full available thrust.

    Returns:
        Dictionary containing ``thrust_n``, ``v_exhaust_ms``, ``mass_flow_kg_s``,
        ``pt_exhaust_pa``, ``tt_exhaust_k``, ``p_inlet_pa``, and unit direction ``dir_x, dir_y, dir_z``.
    """
    v_inf = max(0.5, float(u_inf_ms))
    rho = max(0.05, float(rho_inf_kg_m3))
    p_inf = max(1000.0, float(p_inf_pa))
    t_inf = max(150.0, float(t_inf_k))

    t_avail = float(jet.available_thrust_n(v_inf, rho))
    v_eff_max = max(v_inf + 1.0, float(jet.effective_exhaust_velocity_ms(rho)))
    tilt_rad = math.radians(float(jet.thrust_tilt_deg))
    cos_tilt = max(0.25, math.cos(tilt_rad))

    if throttle_to_drag and cd_vlm is not None and math.isfinite(float(cd_vlm)) and float(cd_vlm) > 0.0:
        d_aero = 0.5 * rho * (v_inf**2) * max(1e-4, float(s_ref_m2)) * float(cd_vlm)
        t_req = d_aero / cos_tilt
        thrust_n = min(t_avail, max(0.10 * t_avail, t_req))
    else:
        thrust_n = t_avail

    a_ex = max(1e-6, float(jet.exhaust_area_m2()))
    a_in = max(1e-6, float(jet.inlet_area_m2()))

    # 1D momentum jet equation: T = rho * A_ex * V_e * (V_e - V_inf)
    disc = v_inf**2 + (4.0 * max(0.0, thrust_n)) / (rho * a_ex)
    v_e = 0.5 * (v_inf + math.sqrt(max(0.0, disc)))
    v_e = min(v_eff_max, max(v_inf + 0.5, v_e))

    mass_flow = rho * a_ex * v_e
    v_in = mass_flow / (rho * a_in)

    pt_exhaust = p_inf + 0.5 * rho * (v_e**2)
    tt_exhaust = t_inf + (v_e**2) / (2.0 * _CP_AIR_J_KG_K)
    dp_suction = 0.5 * rho * max(0.0, v_in**2 - v_inf**2)
    p_inlet = max(0.80 * p_inf, p_inf - dp_suction)

    return {
        "thrust_n": float(thrust_n),
        "v_exhaust_ms": float(v_e),
        "mass_flow_kg_s": float(mass_flow),
        "pt_exhaust_pa": float(pt_exhaust),
        "tt_exhaust_k": float(tt_exhaust),
        "p_inlet_pa": float(p_inlet),
        "dir_x": float(math.cos(tilt_rad)),
        "dir_y": 0.0,
        "dir_z": float(math.sin(tilt_rad)),
    }


def reclassify_jet_cavity_walls_su2(
    su2_path: Path | str,
    *,
    jet_inlet_marker: str = "jet_inlet",
    jet_outlet_marker: str = "jet_outlet",
    wall_marker: str = "WALL",
    axial_cos_threshold: float = 0.85,
    thrust_tilt_deg: float = 0.0,
) -> dict[str, int]:
    """Move curved side-wall triangles out of jet port markers back into ``WALL``.

    In recessed cavity meshes from ``geometry_3d.py``, bounding-box port filters can sweep
    conical cup walls alongside the flat port face. Reclassifying faces whose normal is not
    aligned with the thrust axis prevents radial blowing/suction singularities in SU2.

    Returns:
        Mapping ``{marker: moved_triangle_count}`` for modified jet markers.
    """
    path = Path(su2_path)
    lines = path.read_text(encoding="utf-8", errors="replace").splitlines()
    pts: list[list[float]] = []
    header: list[str] = []
    elems: list[str] = []
    markers: dict[str, list[str]] = {}
    npoin_line = ""

    i = 0
    n_lines = len(lines)
    while i < n_lines:
        stripped = lines[i].strip()
        if stripped.startswith("NDIME="):
            header.append(lines[i])
            i += 1
        elif stripped.startswith("NELEM="):
            ne = int(stripped.split("=", 1)[1].split()[0])
            elems = lines[i : i + 1 + ne]
            i += 1 + ne
        elif stripped.startswith("NPOIN="):
            np_count = int(stripped.split("=", 1)[1].split()[0])
            npoin_line = lines[i]
            p_lines = lines[i + 1 : i + 1 + np_count]
            for ln in p_lines:
                parts = ln.split()
                if len(parts) >= 3:
                    pts.append([float(parts[0]), float(parts[1]), float(parts[2])])
            i += 1 + np_count
        elif stripped.startswith("NMARK="):
            i += 1
        elif stripped.startswith("MARKER_TAG="):
            tag = stripped.split("=", 1)[1].strip()
            ne_m = int(lines[i + 1].split("=", 1)[1].strip().split()[0])
            markers[tag] = lines[i + 2 : i + 2 + ne_m]
            i += 2 + ne_m
        else:
            i += 1

    if not pts or wall_marker not in markers:
        return {}

    pts_arr = np.asarray(pts, dtype=float)
    tilt_rad = math.radians(float(thrust_tilt_deg))
    axis = np.array([math.cos(tilt_rad), 0.0, math.sin(tilt_rad)], dtype=float)
    moved_counts: dict[str, int] = {}
    changed = False

    for jtag in (jet_inlet_marker, jet_outlet_marker):
        if jtag not in markers or not markers[jtag]:
            continue
        kept: list[str] = []
        moved: list[str] = []
        for raw in markers[jtag]:
            parts = raw.split()
            if len(parts) < 4:
                kept.append(raw)
                continue
            v0, v1, v2 = int(parts[1]), int(parts[2]), int(parts[3])
            normal = np.cross(pts_arr[v1] - pts_arr[v0], pts_arr[v2] - pts_arr[v0])
            norm = float(np.linalg.norm(normal))
            if norm > 0.0 and abs(float(np.dot(normal, axis))) / norm >= axial_cos_threshold:
                kept.append(raw)
            else:
                moved.append(raw)
        if moved and kept:
            markers[jtag] = kept
            markers[wall_marker].extend(moved)
            moved_counts[jtag] = len(moved)
            changed = True

    if changed:
        # Reassemble lines preserving original NPOIN formatting
        out_lines = list(header)
        out_lines.extend(elems)
        out_lines.append(npoin_line)
        # Re-read raw point lines safely
        i = 0
        while i < n_lines:
            if lines[i].strip().startswith("NPOIN="):
                np_count = int(lines[i].strip().split("=", 1)[1].split()[0])
                out_lines.extend(lines[i + 1 : i + 1 + np_count])
                break
            i += 1
        out_lines.append(f"NMARK= {len(markers)}")
        for tag, elist in markers.items():
            out_lines.append(f"MARKER_TAG= {tag}")
            out_lines.append(f"MARKER_ELEMS= {len(elist)}")
            out_lines.extend(elist)
        path.write_text("\n".join(out_lines) + "\n", encoding="utf-8")
        _check_and_orient_su2_mesh(path, fix_in_place=True)

    return moved_counts


def generate_flush_jet_su2_mesh(
    output_su2_path: Path | str,
    *,
    wing_design: WingDesign,
    thickness_ratio: float,
    jet: JetConfig,
    winglets: WingletConfig | None = None,
    fins: FinConfig | None = None,
    tail: TailConfig | None = None,
    dihedral_deg: float = 0.0,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    farfield_radius: float = 10.0,
    wall_mesh_size: float | None = None,
    farfield_mesh_size: float | None = None,
    algorithm_3d: int = 1,
    wall_marker: str = "WALL",
    farfield_marker: str = "FARFIELD",
    fluid_marker: str = "FLUID",
    jet_inlet_marker: str = "jet_inlet",
    jet_outlet_marker: str = "jet_outlet",
) -> dict[str, Any]:
    """Generate a clean flush-port OCC CFD mesh for wing+fins+tail+jet without pocket singularities."""
    import gmsh

    out_path = Path(output_su2_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    pf = planform(wing_design)
    x_te_root = float(pf.x_le[0]) + float(pf.c[0])
    ref_span = max(0.2, float(pf.span))
    domain_radius = max(2.0 * ref_span, float(farfield_radius) * float(pf.mac))
    wall_size = float(wall_mesh_size) if wall_mesh_size is not None else max(0.012, min(0.032, 0.12 * float(pf.mac)))
    far_size = float(farfield_mesh_size) if farfield_mesh_size is not None else max(1.0, 0.28 * domain_radius)

    tail_active = tail is not None and tail.enabled
    tail_ext = float(tail.length_m) if (tail_active and tail is not None) else 0.0
    tail_z = float(tail.z_offset_m) if (tail_active and tail is not None) else 0.0
    length = float(jet.nacelle_length_m)
    x_ex = x_te_root + tail_ext + float(jet.x_offset_m)
    # Prevent coplanar OCC fusion between the tail-cone rear cap and the jet exhaust disk
    if tail_active and abs(x_ex - (x_te_root + tail_ext)) < 0.004:
        x_ex = x_te_root + tail_ext + 0.006
    x_in = x_ex - length
    z_jet = tail_z + float(jet.z_offset_m)
    r_in = 0.5 * float(jet.inlet_diameter_m)
    r_ex = 0.5 * float(jet.exhaust_diameter_m)
    nac_size = max(0.006, min(wall_size, 0.45 * min(r_in, r_ex)))

    with _gmsh_session("cfd_flush_jet_su2"):
        solids, _meta = _populate_fused_occ_aircraft(
            gmsh,
            wing_design,
            float(thickness_ratio),
            winglets=winglets,
            fins=fins,
            tail=tail if tail_active else None,
            jet=None,
            dihedral_deg=float(dihedral_deg),
            minimum_te_thickness=float(minimum_te_thickness),
        )
        nac = gmsh.model.occ.addCone(x_in, 0.0, z_jet, length, 0.0, 0.0, r_in, r_ex)
        nac_dt: list[tuple[int, int]] = [(3, int(nac))]
        z_host = tail_z if (tail_active and x_ex > x_te_root) else 0.0
        if abs(z_jet - z_host) > 0.003:
            pyl_h = abs(z_jet - z_host) + 0.012
            pyl_z0 = min(z_host, z_jet) - 0.004
            pyl = gmsh.model.occ.addBox(
                x_in + 0.18 * length,
                -0.004,
                pyl_z0,
                max(0.03, 0.64 * length),
                0.008,
                pyl_h,
            )
            nac_dt.append((3, int(pyl)))
        if abs(float(jet.thrust_tilt_deg)) > 1e-9:
            gmsh.model.occ.rotate(
                nac_dt,
                0.5 * (x_in + x_ex),
                0.0,
                z_jet,
                0.0,
                1.0,
                0.0,
                math.radians(-float(jet.thrust_tilt_deg)),
            )

        if jet.pair_spacing_m:
            left, right = jet.lateral_centers
            other = gmsh.model.occ.copy(nac_dt)
            gmsh.model.occ.translate(nac_dt, 0, left, 0)
            gmsh.model.occ.translate(other, 0, right, 0)
            nac_dt.extend(other)
        fused, _ = gmsh.model.occ.fuse(solids, nac_dt)
        far_box = gmsh.model.occ.addBox(
            -0.5 * domain_radius,
            -domain_radius,
            -domain_radius,
            2.0 * domain_radius,
            2.0 * domain_radius,
            2.0 * domain_radius,
        )
        fluid_dt, _ = gmsh.model.occ.cut([(3, far_box)], fused)
        gmsh.model.occ.synchronize()

        tilt_rad = math.radians(float(jet.thrust_tilt_deg))
        axis = np.array([math.cos(tilt_rad), 0.0, math.sin(tilt_rad)], dtype=float)
        center_mid = np.array([0.5 * (x_in + x_ex), 0.0, z_jet], dtype=float)

        far_surfs: list[int] = []
        wall_surfs: list[int] = []
        jin_surfs: list[int] = []
        jout_surfs: list[int] = []
        for dim, raw_tag in gmsh.model.getBoundary(fluid_dt, oriented=False, recursive=False):
            if dim != 2:
                continue
            tag = int(raw_tag)
            bx0, by0, bz0, bx1, by1, bz1 = gmsh.model.getBoundingBox(2, tag)
            if max(abs(bx0), abs(bx1), abs(by0), abs(by1), abs(bz0), abs(bz1)) > 0.70 * domain_radius:
                far_surfs.append(tag)
                continue
            cx_f = 0.5 * (bx0 + bx1)
            cy_f = 0.5 * (by0 + by1)
            cz_f = 0.5 * (bz0 + bz1)
            rel = np.array([cx_f, cy_f, cz_f], dtype=float) - center_mid
            if jet.pair_spacing_m:
                rel[1] = abs(rel[1]) - jet.pair_spacing_m / 2
            s_ax = float(np.dot(rel, axis))
            rad = float(np.linalg.norm(rel - s_ax * axis))
            stype = str(gmsh.model.getType(2, tag))
            is_flat_cap = stype == "Plane" and max(bx1 - bx0, by1 - by0, bz1 - bz0) <= 2.4 * max(r_in, r_ex)
            axial_tol = 0.02 * length + 3.0e-3 + 2.2 * max(r_in, r_ex) * abs(math.sin(tilt_rad))
            if is_flat_cap and abs(s_ax + 0.5 * length) <= 3.0e-3 and rad <= r_in + 3.0e-3 and (bx1 - bx0) < axial_tol:
                jin_surfs.append(tag)
                continue
            if is_flat_cap and abs(s_ax - 0.5 * length) <= 3.0e-3 and rad <= r_ex + 3.0e-3 and (bx1 - bx0) < axial_tol:
                jout_surfs.append(tag)
                continue
            wall_surfs.append(tag)

        if not wall_surfs or not far_surfs or not jin_surfs or not jout_surfs:
            raise MeshGenerationError(
                "Impossible d'identifier proprement les frontières jet flush "
                f"(wall={len(wall_surfs)}, far={len(far_surfs)}, jin={len(jin_surfs)}, jout={len(jout_surfs)})."
            )

        pg_wall = gmsh.model.addPhysicalGroup(2, wall_surfs)
        gmsh.model.setPhysicalName(2, pg_wall, wall_marker)
        pg_far = gmsh.model.addPhysicalGroup(2, far_surfs)
        gmsh.model.setPhysicalName(2, pg_far, farfield_marker)
        pg_jin = gmsh.model.addPhysicalGroup(2, jin_surfs)
        gmsh.model.setPhysicalName(2, pg_jin, jet_inlet_marker)
        pg_jout = gmsh.model.addPhysicalGroup(2, jout_surfs)
        gmsh.model.setPhysicalName(2, pg_jout, jet_outlet_marker)
        pg_fluid = gmsh.model.addPhysicalGroup(3, [int(t) for _d, t in fluid_dt])
        gmsh.model.setPhysicalName(3, pg_fluid, fluid_marker)

        b_wing = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(b_wing, "VIn", wall_size)
        gmsh.model.mesh.field.setNumber(b_wing, "VOut", far_size)
        gmsh.model.mesh.field.setNumber(b_wing, "XMin", -0.1 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "XMax", x_ex + 0.35 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "YMin", -0.6 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "YMax", 0.6 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "ZMin", -0.25 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "ZMax", 0.35 * ref_span)
        gmsh.model.mesh.field.setNumber(b_wing, "Thickness", 0.45 * domain_radius)

        b_nac = gmsh.model.mesh.field.add("Box")
        gmsh.model.mesh.field.setNumber(b_nac, "VIn", nac_size)
        gmsh.model.mesh.field.setNumber(b_nac, "VOut", far_size)
        gmsh.model.mesh.field.setNumber(b_nac, "XMin", x_in - 0.04)
        gmsh.model.mesh.field.setNumber(b_nac, "XMax", x_ex + 0.16)
        gmsh.model.mesh.field.setNumber(b_nac, "YMin", -2.5 * max(r_in, r_ex))
        gmsh.model.mesh.field.setNumber(b_nac, "YMax", 2.5 * max(r_in, r_ex))
        gmsh.model.mesh.field.setNumber(b_nac, "ZMin", z_jet - 2.5 * max(r_in, r_ex))
        gmsh.model.mesh.field.setNumber(b_nac, "ZMax", z_jet + 2.5 * max(r_in, r_ex))
        gmsh.model.mesh.field.setNumber(b_nac, "Thickness", 0.35 * domain_radius)

        f_min = gmsh.model.mesh.field.add("Min")
        gmsh.model.mesh.field.setNumbers(f_min, "FieldsList", [b_wing, b_nac])
        gmsh.model.mesh.field.setAsBackgroundMesh(f_min)

        gmsh.option.setNumber("Mesh.Optimize", 1)
        _generate_3d_tetrahedral_mesh_with_fallback(
            gmsh,
            primary_algorithm_3d=int(algorithm_3d),
            primary_algorithm_2d=6,
        )
        gmsh.write(str(out_path))

    _check_and_orient_su2_mesh(out_path, fix_in_place=True)
    return inspect_su2_mesh(out_path, check_orientation=True)


def build_cfd_su2_volume_mesh(
    stl_path: Path | str,
    output_su2_path: Path | str,
    *,
    wing_design: WingDesign | None = None,
    thickness_ratio: float = 0.1008,
    mission: Mission | None = None,
    winglets: WingletConfig | None = None,
    fins: FinConfig | None = None,
    tail: TailConfig | None = None,
    propeller: PropellerConfig | None = None,
    jet: JetConfig | None = None,
    dihedral_deg: float = 0.0,
    minimum_te_thickness: float = DEFAULT_MIN_TE_THICKNESS,
    farfield_radius: float = 10.0,
    wall_mesh_size: float | None = None,
    farfield_mesh_size: float | None = None,
    algorithm_3d: int = 1,
    x_te_root: float | None = None,
    jet_inlet_marker: str | None = "jet_inlet",
    jet_outlet_marker: str | None = "jet_outlet",
) -> dict[str, Any]:
    """Generate and validate an oriented SU2 tetrahedral volume mesh across clean, fin, tail, prop, and jet modes."""
    out_su2 = Path(output_su2_path)
    out_su2.parent.mkdir(parents=True, exist_ok=True)
    stl_file = Path(stl_path)

    jet_active = jet is not None and jet.enabled
    prop_active = (propeller is not None and propeller.enabled) and not jet_active
    fins_active = fins is not None and fins.enabled
    tail_active = tail is not None and tail.enabled

    if jet is not None and jet.integrated_edf:
        # A closed blended shell has no intake boundary. Use the complete external wall.
        jet_inlet_marker = jet_outlet_marker = None
    if jet_active and wing_design is not None and jet is not None and jet_inlet_marker and jet_outlet_marker:
        return generate_flush_jet_su2_mesh(
            out_su2,
            wing_design=wing_design,
            thickness_ratio=float(thickness_ratio),
            jet=jet,
            winglets=winglets,
            fins=fins if fins_active else None,
            tail=tail if tail_active else None,
            dihedral_deg=float(dihedral_deg),
            minimum_te_thickness=float(minimum_te_thickness),
            farfield_radius=float(farfield_radius),
            wall_mesh_size=wall_mesh_size,
            farfield_mesh_size=farfield_mesh_size,
            algorithm_3d=int(algorithm_3d),
            jet_inlet_marker=jet_inlet_marker,
            jet_outlet_marker=jet_outlet_marker,
        )

    eff_prop = propeller if prop_active else None
    eff_jet = jet if jet_active else None
    eff_tail = tail if tail_active else None

    if wing_design is not None and (fins_active or tail_active or jet_active):
        fin_sig = inspect.signature(generate_su2_mesh_with_fins).parameters
        fin_kw: dict[str, Any] = {
            "mesh_size_farfield": farfield_mesh_size,
            "mesh_size_wall": wall_mesh_size,
            "wing_geom": wing_design,
            "fin_config": fins,
            "propeller": eff_prop,
            "mission": mission or Mission(thickness_ratio=float(thickness_ratio)),
            "winglets": winglets,
            "dihedral_deg": float(dihedral_deg),
            "farfield_radius": float(farfield_radius),
            "minimum_te_thickness": float(minimum_te_thickness),
            "algorithm_3d": int(algorithm_3d),
        }
        if "tail" in fin_sig and eff_tail is not None:
            fin_kw["tail"] = eff_tail
        if "jet" in fin_sig and eff_jet is not None:
            fin_kw["jet"] = eff_jet
        if "jet_inlet_marker" in fin_sig and jet_active:
            fin_kw["jet_inlet_marker"] = jet_inlet_marker
        if "jet_outlet_marker" in fin_sig and jet_active:
            fin_kw["jet_outlet_marker"] = jet_outlet_marker
        generate_su2_mesh_with_fins(stl_file, out_su2, **fin_kw)
    else:
        vol_sig = inspect.signature(generate_volume_mesh).parameters
        vol_kw: dict[str, Any] = {
            "farfield_radius": float(farfield_radius),
            "wall_mesh_size": wall_mesh_size,
            "farfield_mesh_size": farfield_mesh_size,
            "algorithm_3d": int(algorithm_3d),
            "propeller": eff_prop,
            "x_te_root": x_te_root,
        }
        if "tail" in vol_sig and eff_tail is not None:
            vol_kw["tail"] = eff_tail
        if "jet" in vol_sig and eff_jet is not None:
            vol_kw["jet"] = eff_jet
        if "jet_inlet_marker" in vol_sig and jet_active:
            vol_kw["jet_inlet_marker"] = jet_inlet_marker
        if "jet_outlet_marker" in vol_sig and jet_active:
            vol_kw["jet_outlet_marker"] = jet_outlet_marker
        generate_volume_mesh(stl_file, out_su2, **vol_kw)

    if jet_active and eff_jet is not None and jet_inlet_marker and jet_outlet_marker:
        reclassify_jet_cavity_walls_su2(
            out_su2,
            jet_inlet_marker=jet_inlet_marker,
            jet_outlet_marker=jet_outlet_marker,
            thrust_tilt_deg=float(eff_jet.thrust_tilt_deg),
        )
    return inspect_su2_mesh(out_su2, check_orientation=True)


def list_nonempty_su2_markers(su2_info_or_path: Mapping[str, Any] | Path | str) -> set[str]:
    """Return non-empty boundary marker names from an inspect_su2_mesh dict or .su2 file path."""
    info: Mapping[str, Any]
    if isinstance(su2_info_or_path, (str, Path)):
        info = inspect_su2_mesh(su2_info_or_path, check_orientation=False)
    else:
        info = su2_info_or_path
    markers = info.get("markers") or {}
    return {str(name) for name, count in markers.items() if int(count) > 0}
