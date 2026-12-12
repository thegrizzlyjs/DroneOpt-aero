"""Modèle de masse de l'aile : peau/nervures imprimées + semelles de longeron dimensionnées
en résistance et en rigidité (charge elliptique, facteur de charge ultime)."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import numpy as np

from .config import (
    FinConfig,
    JetConfig,
    JobConfig,
    Mission,
    Planform,
    PropellerConfig,
    TailConfig,
    WingDesign,
    WingletConfig,
    _MappingDataclassMixin,
    decode,
    edf_thickness_scale,
    planform,
    trapz,
)
from .config import (
    MassBreakdown as ComponentMassBreakdown,
)


def _tail_integral(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integrate from each spanwise station to the tip using cumulative trapezoids.

    Args:
        f: Spanwise distributed quantity.
        y: Monotonically increasing spanwise station coordinates.

    Returns:
        The cumulative integral from each station to the tip.
    """
    assert len(f) == len(y) and len(y) >= 2
    assert np.all(np.diff(y) > 0)
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(y)
    out = np.zeros_like(f)
    out[:-1] = np.cumsum(seg[::-1])[::-1]
    return out


def _head_integral(f: np.ndarray, y: np.ndarray) -> np.ndarray:
    """Integrate from clamped root y[0] to each spanwise station using cumulative trapezoids."""
    assert len(f) == len(y) and len(y) >= 2
    assert np.all(np.diff(y) > 0)
    seg = 0.5 * (f[1:] + f[:-1]) * np.diff(y)
    out = np.zeros_like(f)
    out[1:] = np.cumsum(seg)
    return out


def structure_mass(plan: Mapping[str, Any], mission: Mission, total_mass_kg: float) -> dict[str, Any]:
    """Estimate wing skin, spar, web, miscellaneous structural mass, and cantilever deflection.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission and structural-property configuration.
        total_mass_kg: Aircraft mass used to estimate the ultimate bending load.

    Returns:
        A dictionary containing total and component masses, root shear/moment, stress, and deflection.
    """
    assert total_mass_kg > 0
    b = plan["span"]
    h = b / 2.0
    t = mission.thickness_ratio
    y = np.linspace(0.0, h, 81)
    c = np.interp(y, plan["y"], plan["c"])
    x_le = np.interp(y, plan["y"], plan["x_le"])
    S = plan["S"]

    # Peau + nervures
    swet = 2.0 * S * (1.0 + 0.25 * t)
    local_t = t * edf_thickness_scale(y, mission.edf_spacing_m)
    if mission.edf_spacing_m:
        swet = 4.0 * trapz(c * (1.0 + 0.25 * local_t), y)
    m_skin = mission.skin_density_kg_m2 * swet

    # Charge elliptique sur une demi-aile
    W = total_mass_kg * mission.g
    L_half = 0.5 * mission.ultimate_load_factor * W * (1.0 - mission.relief_factor)
    l0 = 4.0 * L_half / (np.pi * h)
    lift = l0 * np.sqrt(np.clip(1.0 - (y / h) ** 2, 0.0, None))
    shear = _tail_integral(lift, y)
    moment = _tail_integral(shear, y)

    # Semelles : max(résistance, rigidité, section minimale)
    depth = 0.70 * local_t * c
    a_stress = moment / (mission.cap_sigma_pa * depth)
    kappa_max = 2.0 * (mission.max_tip_deflection * h) / h**2  # courbure admissible (flèche en bout)
    # Charge de service ~ charge ultime / 1.5
    a_stiff = (moment / 1.5) / (mission.cap_E_pa * kappa_max * depth**2 / 2.0)
    area = np.maximum(np.maximum(a_stress, a_stiff), np.full_like(y, mission.cap_min_area_m2))

    # Intégration Euler-Bernoulli de la courbure de service (encastrement y=0 -> bout y=h)
    ei_spar = 0.5 * mission.cap_E_pa * area * (depth**2)
    curvature_service = (moment / 1.5) / np.maximum(ei_spar, 1e-18)
    slope = _head_integral(curvature_service, y)
    deflection = _head_integral(slope, y)
    tip_deflection_m = float(deflection[-1])
    tip_deflection_ratio = float(tip_deflection_m / max(h, 1e-12))
    max_spar_stress_pa = float(np.max(moment / np.maximum(area * depth, 1e-18)))

    # 2 semelles x 2 demi-ailes
    m_caps = mission.spar_knockdown * mission.cap_density * 4.0 * trapz(area, y)
    m_web = mission.web_fraction * m_caps
    m_misc = mission.misc_fraction * (m_skin + m_caps + m_web)
    total = m_skin + m_caps + m_web + m_misc
    skin_line_mass = mission.skin_density_kg_m2 * 4.0 * (1.0 + 0.25 * local_t) * c
    caps_line_mass = mission.spar_knockdown * mission.cap_density * 4.0 * area
    web_line_mass = mission.web_fraction * caps_line_mass
    misc_line_mass = mission.misc_fraction * (skin_line_mass + caps_line_mass + web_line_mass)
    line_mass = skin_line_mass + caps_line_mass + web_line_mass + misc_line_mass
    x_centroid = x_le + 0.4 * c
    cg_x = trapz(x_centroid * line_mass, y) / trapz(line_mass, y)
    ixx_cg = float(trapz(line_mass * y**2, y))
    iyy_cg = float(trapz(line_mass * (x_centroid - cg_x) ** 2, y))
    izz_cg = float(ixx_cg + iyy_cg)
    return {
        "total": total,
        "skin": m_skin,
        "caps": m_caps,
        "web": m_web,
        "misc": m_misc,
        "root_shear_N": float(shear[0]),
        "root_moment_Nm": float(moment[0]),
        "tip_deflection_m": tip_deflection_m,
        "tip_deflection_ratio": tip_deflection_ratio,
        "max_spar_stress_pa": max_spar_stress_pa,
        "cg_x_m": float(cg_x),
        "cg_y_m": 0.0,
        "cg_z_m": 0.0,
        "Ixx_cg_kg_m2": ixx_cg,
        "Iyy_cg_kg_m2": iyy_cg,
        "Izz_cg_kg_m2": izz_cg,
    }


def converge_mass(
    plan: Mapping[str, Any],
    mission: Mission,
    n_iter: int = 8,
    fixed_mass_kg: float | None = None,
    structure_mass_override_kg: float | None = None,
    structure_cg_m: tuple[float, float, float] | None = None,
) -> tuple[float, dict[str, Any]]:
    """Solve the fixed-point relation between aircraft mass and wing structural mass.

    Args:
        plan: Planform geometry dictionary.
        mission: Mission and structural-property configuration.
        n_iter: Maximum number of fixed-point iterations.

    Returns:
        The converged total mass and final structural-mass dictionary.
    """
    assert n_iter >= 1
    fixed_mass = mission.fixed_mass_kg if fixed_mass_kg is None else float(fixed_mass_kg)
    if not np.isfinite(fixed_mass) or fixed_mass <= 0:
        raise ValueError("Fixed aircraft mass must be positive and finite.")
    if structure_mass_override_kg is not None:
        if not np.isfinite(structure_mass_override_kg) or structure_mass_override_kg <= 0:
            raise ValueError("Manual structure mass must be positive and finite.")
        st = structure_mass(plan, mission, fixed_mass + structure_mass_override_kg)
        if st["total"] > 0:
            scale = float(structure_mass_override_kg) / float(st["total"])
            for inertia_key in ("Ixx_cg_kg_m2", "Iyy_cg_kg_m2", "Izz_cg_kg_m2"):
                st[inertia_key] = float(st[inertia_key]) * scale
        st["total"] = float(structure_mass_override_kg)
        if structure_cg_m is not None:
            st.update(cg_x_m=float(structure_cg_m[0]), cg_y_m=float(structure_cg_m[1]), cg_z_m=float(structure_cg_m[2]))
        return fixed_mass + float(structure_mass_override_kg), st

    m = fixed_mass + 0.3
    st = structure_mass(plan, mission, m)
    for _ in range(n_iter):
        st = structure_mass(plan, mission, m)
        m_new = fixed_mass + st["total"]
        if abs(m_new - m) < 1e-5:
            m = m_new
            break
        m = m_new
    return m, st


# --------------------------------------------------------------------------- #
# Bloc 6 — Bilan massique, centrage et inertie 3D avec dérives verticales
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AircraftMassBreakdown(_MappingDataclassMixin):
    """Consolidated aircraft mass, 3D center of gravity, and inertia tensor about CG."""

    total_mass: float
    wing_mass: float
    payload_mass: float
    fin_mass: float
    x_cg: float
    y_cg: float
    z_cg: float
    i_xx: float
    i_yy: float
    i_zz: float
    i_xz: float = 0.0
    s_fin_m2: float = 0.0
    s_wet_fins_m2: float = 0.0
    x_cg_fin_m: float = 0.0
    z_cg_fin_m: float = 0.0
    propeller_mass: float = 0.0
    motor_mass: float = 0.0
    esc_mass: float = 0.0
    x_prop_m: float = 0.0
    z_prop_m: float = 0.0
    tail_mass: float = 0.0
    jet_mass: float = 0.0
    fuel_mass: float = 0.0
    x_tail_cg_m: float = 0.0
    x_jet_m: float = 0.0
    z_jet_m: float = 0.0


BaseMassBreakdown = AircraftMassBreakdown
MassBreakdown = AircraftMassBreakdown


def _resolve_planform(wing_geom: Any) -> Planform:
    """Normalize Planform, WingDesign, design dict, or variable vector into Planform."""
    if isinstance(wing_geom, Planform):
        return wing_geom
    if isinstance(wing_geom, WingDesign):
        return planform(wing_geom)
    if isinstance(wing_geom, Mapping):
        plan_keys = {"y", "c", "x_le", "S", "mac", "x_mac_le", "span", "AR", "taper"}
        if plan_keys.issubset(wing_geom.keys()):
            return Planform(
                y=np.asarray(wing_geom["y"], dtype=float),
                c=np.asarray(wing_geom["c"], dtype=float),
                x_le=np.asarray(wing_geom["x_le"], dtype=float),
                S=float(wing_geom["S"]),
                mac=float(wing_geom["mac"]),
                x_mac_le=float(wing_geom["x_mac_le"]),
                span=float(wing_geom["span"]),
                AR=float(wing_geom["AR"]),
                taper=float(wing_geom["taper"]),
            )
        if {"span", "chords", "sweeps"}.issubset(wing_geom.keys()):
            return planform(dict(wing_geom))
    if isinstance(wing_geom, (Sequence, np.ndarray)) and not isinstance(wing_geom, (str, bytes)):
        return planform(decode(wing_geom, "smooth"))
    raise ValueError(f"Géométrie d'aile non prise en charge : {type(wing_geom).__name__}.")


def compute_base_wing_mass(
    wing_geom: Any,
    mission: Mission | None = None,
    *,
    payload_x_cg_m: float | None = None,
    payload_z_cg_m: float = 0.0,
    mass_breakdown: ComponentMassBreakdown | None = None,
    installed_load_kg: float = 0.0,
) -> AircraftMassBreakdown:
    """Compute baseline wing + payload mass, 3D CG, and inertia without vertical fins."""
    pf = _resolve_planform(wing_geom)
    mission_obj = mission or Mission()

    if mass_breakdown is not None and mass_breakdown.uses_detailed_inventory:
        mass = mass_breakdown.fixed_mass_kg()
        cg = mass_breakdown.fixed_cg()
        inertia = mass_breakdown.compute_inertia(cg_m=cg, structure_mass_kg=0.0, structure_cg_m=cg)
        totals = mass_breakdown.category_totals_kg()
        return AircraftMassBreakdown(
            total_mass=mass,
            wing_mass=0.0,
            payload_mass=totals["civil_payload"],
            fin_mass=0.0,
            x_cg=cg[0],
            y_cg=cg[1],
            z_cg=cg[2],
            i_xx=inertia.Ixx_kg_m2,
            i_yy=inertia.Iyy_kg_m2,
            i_zz=inertia.Izz_kg_m2,
            i_xz=inertia.Ixz_kg_m2,
        )

    if mass_breakdown is not None and mass_breakdown.enabled:
        payload_mass = float(mass_breakdown.fixed_mass_kg())
        px, py, pz = mass_breakdown.fixed_cg()
        struct_override = (
            float(mass_breakdown.manual_wing_structure_mass_kg) if mass_breakdown.structure_mode == "manual" else None
        )
        struct_cg = (
            (
                float(mass_breakdown.manual_wing_structure_cg_x_m),
                float(mass_breakdown.manual_wing_structure_cg_y_m),
                float(mass_breakdown.manual_wing_structure_cg_z_m),
            )
            if mass_breakdown.structure_mode == "manual"
            else None
        )
        total_mass, st = converge_mass(
            pf,
            mission_obj,
            fixed_mass_kg=payload_mass + installed_load_kg,
            structure_mass_override_kg=struct_override,
            structure_cg_m=struct_cg,
        )
        total_mass -= installed_load_kg
        wing_mass = float(st["total"])
        x_cg = float((wing_mass * float(st["cg_x_m"]) + payload_mass * px) / total_mass)
        y_cg = float((wing_mass * float(st["cg_y_m"]) + payload_mass * py) / total_mass)
        z_cg = float((wing_mass * float(st["cg_z_m"]) + payload_mass * pz) / total_mass)
        inertia = mass_breakdown.compute_inertia(
            cg_m=(x_cg, y_cg, z_cg),
            structure_mass_kg=wing_mass,
            structure_cg_m=(float(st["cg_x_m"]), float(st["cg_y_m"]), float(st["cg_z_m"])),
            structure_inertia_cg=(
                float(st["Ixx_cg_kg_m2"]),
                float(st["Iyy_cg_kg_m2"]),
                float(st["Izz_cg_kg_m2"]),
            ),
        )
        return AircraftMassBreakdown(
            total_mass=float(total_mass),
            wing_mass=wing_mass,
            payload_mass=payload_mass,
            fin_mass=0.0,
            x_cg=x_cg,
            y_cg=y_cg,
            z_cg=z_cg,
            i_xx=inertia.Ixx_kg_m2,
            i_yy=inertia.Iyy_kg_m2,
            i_zz=inertia.Izz_kg_m2,
            i_xz=inertia.Ixz_kg_m2,
        )

    payload_mass = float(mission_obj.fixed_mass_kg)
    total_mass, st = converge_mass(pf, mission_obj, fixed_mass_kg=payload_mass + installed_load_kg)
    total_mass -= installed_load_kg
    wing_mass = float(st["total"])
    x_wing = float(st["cg_x_m"])
    z_wing = float(st["cg_z_m"])
    x_payload = float(payload_x_cg_m) if payload_x_cg_m is not None else 0.30 * float(pf.c[0])
    z_payload = float(payload_z_cg_m)

    x_cg = float((wing_mass * x_wing + payload_mass * x_payload) / total_mass)
    z_cg = float((wing_mass * z_wing + payload_mass * z_payload) / total_mass)

    dx_w, dz_w = x_wing - x_cg, z_wing - z_cg
    dx_p, dz_p = x_payload - x_cg, z_payload - z_cg

    i_xx = float(st["Ixx_cg_kg_m2"] + wing_mass * (dz_w**2) + payload_mass * (dz_p**2))
    i_yy = float(st["Iyy_cg_kg_m2"] + wing_mass * (dx_w**2 + dz_w**2) + payload_mass * (dx_p**2 + dz_p**2))
    i_zz = float(st["Izz_cg_kg_m2"] + wing_mass * (dx_w**2) + payload_mass * (dx_p**2))
    i_xz = float(wing_mass * dx_w * dz_w + payload_mass * dx_p * dz_p)

    return AircraftMassBreakdown(
        total_mass=float(total_mass),
        wing_mass=wing_mass,
        payload_mass=payload_mass,
        fin_mass=0.0,
        x_cg=x_cg,
        y_cg=0.0,
        z_cg=z_cg,
        i_xx=i_xx,
        i_yy=i_yy,
        i_zz=i_zz,
        i_xz=i_xz,
    )


def _combine_with_steiner(
    base: AircraftMassBreakdown,
    additions: Sequence[tuple[float, float, float, float, tuple[float, float, float]]],
    **updates: float,
) -> AircraftMassBreakdown:
    """Combine base airframe inertia with additional mass elements using parallel-axis transfer."""
    m_base = float(base.total_mass)
    m_extra = sum(float(item[0]) for item in additions)
    m_total = float(m_base + m_extra)
    if m_total <= 0.0:
        raise ValueError("La masse totale de l'aéronef doit être strictement positive.")

    x_cg = float((m_base * base.x_cg + sum(float(m) * float(x) for m, x, _, _, _ in additions)) / m_total)
    y_cg = float((m_base * base.y_cg + sum(float(m) * float(y) for m, _, y, _, _ in additions)) / m_total)
    z_cg = float((m_base * base.z_cg + sum(float(m) * float(z) for m, _, _, z, _ in additions)) / m_total)

    dx_b = base.x_cg - x_cg
    dy_b = base.y_cg - y_cg
    dz_b = base.z_cg - z_cg
    i_xx = float(base.i_xx + m_base * (dy_b**2 + dz_b**2))
    i_yy = float(base.i_yy + m_base * (dx_b**2 + dz_b**2))
    i_zz = float(base.i_zz + m_base * (dx_b**2 + dy_b**2))
    i_xz = float(base.i_xz + m_base * dx_b * dz_b)

    for m_k, x_k, y_k, z_k, (ixx_loc, iyy_loc, izz_loc) in additions:
        m_val = float(m_k)
        dx_k = float(x_k) - x_cg
        dy_k = float(y_k) - y_cg
        dz_k = float(z_k) - z_cg
        i_xx += float(ixx_loc) + m_val * (dy_k**2 + dz_k**2)
        i_yy += float(iyy_loc) + m_val * (dx_k**2 + dz_k**2)
        i_zz += float(izz_loc) + m_val * (dx_k**2 + dy_k**2)
        i_xz += m_val * dx_k * dz_k

    payload = {
        "total_mass": m_total,
        "wing_mass": base.wing_mass,
        "payload_mass": base.payload_mass,
        "fin_mass": base.fin_mass,
        "x_cg": x_cg,
        "y_cg": y_cg,
        "z_cg": z_cg,
        "i_xx": float(i_xx),
        "i_yy": float(i_yy),
        "i_zz": float(i_zz),
        "i_xz": float(i_xz),
        "s_fin_m2": base.s_fin_m2,
        "s_wet_fins_m2": base.s_wet_fins_m2,
        "x_cg_fin_m": base.x_cg_fin_m,
        "z_cg_fin_m": base.z_cg_fin_m,
        "propeller_mass": base.propeller_mass,
        "motor_mass": base.motor_mass,
        "esc_mass": base.esc_mass,
        "x_prop_m": base.x_prop_m,
        "z_prop_m": base.z_prop_m,
        "tail_mass": base.tail_mass,
        "jet_mass": base.jet_mass,
        "fuel_mass": base.fuel_mass,
        "x_tail_cg_m": base.x_tail_cg_m,
        "x_jet_m": base.x_jet_m,
        "z_jet_m": base.z_jet_m,
    }
    payload.update(updates)
    return AircraftMassBreakdown(**payload)


def compute_mass_breakdown(
    wing_geom: Any,
    fin_config: FinConfig | None = None,
    mission: Mission | None = None,
    *,
    propeller: PropellerConfig | None = None,
    propeller_config: PropellerConfig | None = None,
    tail: TailConfig | None = None,
    tail_config: TailConfig | None = None,
    jet: JetConfig | None = None,
    jet_config: JetConfig | None = None,
    payload_x_cg_m: float | None = None,
    payload_z_cg_m: float = 0.0,
    z_wing_surface_m: float = 0.0,
    mass_breakdown: ComponentMassBreakdown | None = None,
    winglets: WingletConfig | None = None,
) -> AircraftMassBreakdown:
    """Compute aircraft mass, 3D CG, and parallel-axis inertia with optional fins, tail, propeller, and jet."""
    pf = _resolve_planform(wing_geom)
    mission_obj = mission or Mission()
    jet_cfg = jet if jet is not None else jet_config
    coupled = jet_cfg is not None and jet_cfg.enabled and mission_obj.edf_spacing_m > 0
    tips = (
        winglets.components(pf.c[-1], pf.x_le[-1], half_span_m=pf.span / 2)
        if winglets is not None and winglets.enabled
        else []
    )
    load = sum(part.mass_kg for part in tips)
    if coupled and jet_cfg is not None:
        load += jet_cfg.dry_mass_kg
        if tail is not None and tail.enabled:
            load += float(tail.mass_properties(pf)["mass_kg"])
        if fin_config is not None and fin_config.enabled:
            load += float(
                fin_config.mass_properties(pf, mission_obj.areal_structural_density, tail=tail)["mass_total_kg"]
            )
    base = compute_base_wing_mass(
        pf,
        mission_obj,
        installed_load_kg=load,
        payload_x_cg_m=payload_x_cg_m,
        payload_z_cg_m=payload_z_cg_m,
        mass_breakdown=mass_breakdown,
    )
    if mass_breakdown is not None and mass_breakdown.uses_detailed_inventory:
        return base

    prop_cfg = propeller if propeller is not None else propeller_config
    tail_cfg = tail if tail is not None else tail_config
    jet_cfg = jet if jet is not None else jet_config
    fins_active = fin_config is not None and fin_config.enabled
    tail_active = tail_cfg is not None and tail_cfg.enabled
    prop_active = prop_cfg is not None and prop_cfg.enabled
    jet_active = jet_cfg is not None and jet_cfg.enabled

    if not (fins_active or tail_active or prop_active or jet_active or tips):
        return base

    additions: list[tuple[float, float, float, float, tuple[float, float, float]]] = []
    for part in tips:
        additions.append((part.mass_kg, part.x_m, part.y_m, part.z_m, (0.0, 0.0, 0.0)))
    updates: dict[str, float] = {}

    if fins_active:
        assert fin_config is not None
        fin_props = fin_config.mass_properties(
            pf,
            mission_obj.areal_structural_density,
            z_wing_surface_m=z_wing_surface_m,
            tail=tail_cfg,
        )
        mass_one = float(fin_props["mass_single_kg"])
        x_cg_fin = float(fin_props["x_cg_fin_m"])
        z_cg_fin = float(fin_props["z_cg_fin_m"])
        for y_k in fin_props["y_positions_m"]:
            additions.append((mass_one, x_cg_fin, float(y_k), z_cg_fin, (0.0, 0.0, 0.0)))
        updates.update(
            fin_mass=float(fin_props["mass_total_kg"]),
            s_fin_m2=float(fin_props["s_fin_m2"]),
            s_wet_fins_m2=float(fin_props["s_wet_fins_m2"]),
            x_cg_fin_m=x_cg_fin,
            z_cg_fin_m=z_cg_fin,
        )

    if tail_active:
        assert tail_cfg is not None
        tail_props = tail_cfg.mass_properties(pf)
        m_tail = float(tail_props["mass_kg"])
        x_tail = float(tail_props["x_cg_m"])
        z_tail = float(tail_props["z_cg_m"])
        additions.append(
            (
                m_tail,
                x_tail,
                0.0,
                z_tail,
                (
                    float(tail_props["Ixx_cg_kg_m2"]),
                    float(tail_props["Iyy_cg_kg_m2"]),
                    float(tail_props["Izz_cg_kg_m2"]),
                ),
            )
        )
        updates.update(tail_mass=m_tail, x_tail_cg_m=x_tail)

    if prop_active:
        assert prop_cfg is not None
        prop_props = prop_cfg.mass_properties(pf, tail=tail_cfg)
        m_prop = float(prop_props["propeller_mass"])
        m_motor = float(prop_props["motor_mass"])
        m_esc = float(prop_props["esc_mass"])
        x_prop = float(prop_props["x_prop_m"])
        x_motor = float(prop_props["x_motor_m"])
        x_esc = float(prop_props["x_esc_m"])
        z_prop = float(prop_props["z_offset_m"])
        for m_k, x_k in ((m_prop, x_prop), (m_motor, x_motor), (m_esc, x_esc)):
            additions.append((m_k, x_k, 0.0, z_prop, (0.0, 0.0, 0.0)))
        updates.update(
            propeller_mass=m_prop,
            motor_mass=m_motor,
            esc_mass=m_esc,
            x_prop_m=x_prop,
            z_prop_m=z_prop,
        )

    if jet_active:
        assert jet_cfg is not None
        jet_props = jet_cfg.mass_properties(pf, tail=tail_cfg)
        m_dry = float(jet_props["dry_mass_kg"])
        m_fuel = float(jet_props["fuel_mass_kg"])
        x_jet = float(jet_props["x_jet_m"])
        z_jet = float(jet_props["z_jet_m"])
        if m_dry > 0.0:
            centers = jet_cfg.lateral_centers
            for y_jet in centers:
                additions.append((m_dry / len(centers), x_jet, y_jet, z_jet, (0.0, 0.0, 0.0)))
        if m_fuel > 0.0:
            x_fuel = float(pf.x_le[0]) + 0.45 * float(pf.c[0])
            additions.append((m_fuel, x_fuel, 0.0, 0.0, (0.0, 0.0, 0.0)))
        updates.update(
            jet_mass=m_dry,
            fuel_mass=m_fuel,
            x_jet_m=x_jet,
            z_jet_m=z_jet,
        )

    return _combine_with_steiner(base, additions, **updates)


def compute_mass_and_cg(
    wing_geom: Any,
    *args: Any,
    mission: Mission | None = None,
    propeller: PropellerConfig | None = None,
    propeller_config: PropellerConfig | None = None,
    fin_config: FinConfig | None = None,
    tail: TailConfig | None = None,
    tail_config: TailConfig | None = None,
    jet: JetConfig | None = None,
    jet_config: JetConfig | None = None,
    payload_x_cg_m: float | None = None,
    payload_z_cg_m: float = 0.0,
    z_wing_surface_m: float = 0.0,
    mass_breakdown: ComponentMassBreakdown | None = None,
    winglets: WingletConfig | None = None,
) -> AircraftMassBreakdown:
    """Flexible entry point to compute total mass, 3D CG, and inertia with optional fins, tail, prop, and jet."""
    for arg in args:
        if arg is None:
            continue
        if isinstance(arg, JobConfig):
            if mission is None:
                mission = arg.mission
            if fin_config is None:
                fin_config = arg.fins
            if tail is None and tail_config is None:
                tail = arg.tail
            if winglets is None:
                winglets = arg.winglets
            prop_mode = arg.active_propulsion_mode
            if propeller is None and propeller_config is None and prop_mode == "propeller":
                propeller = arg.propeller
            if jet is None and jet_config is None and prop_mode == "jet":
                jet = arg.jet
            if mass_breakdown is None:
                mass_breakdown = arg.mass_breakdown
        elif isinstance(arg, Mission):
            if mission is not None:
                raise TypeError("Argument Mission spécifié en double dans compute_mass_and_cg.")
            mission = arg
        elif isinstance(arg, PropellerConfig):
            if propeller is not None or propeller_config is not None:
                raise TypeError("Argument PropellerConfig spécifié en double dans compute_mass_and_cg.")
            propeller = arg
        elif isinstance(arg, TailConfig):
            if tail is not None or tail_config is not None:
                raise TypeError("Argument TailConfig spécifié en double dans compute_mass_and_cg.")
            tail = arg
        elif isinstance(arg, JetConfig):
            if jet is not None or jet_config is not None:
                raise TypeError("Argument JetConfig spécifié en double dans compute_mass_and_cg.")
            jet = arg
        elif isinstance(arg, FinConfig):
            if fin_config is not None:
                raise TypeError("Argument FinConfig spécifié en double dans compute_mass_and_cg.")
            fin_config = arg
        elif isinstance(arg, ComponentMassBreakdown):
            if mass_breakdown is not None:
                raise TypeError("Argument MassBreakdown spécifié en double dans compute_mass_and_cg.")
            mass_breakdown = arg
        else:
            raise TypeError(f"Argument positionnel non pris en charge dans compute_mass_and_cg : {type(arg).__name__}")

    return compute_mass_breakdown(
        wing_geom,
        fin_config=fin_config,
        winglets=winglets,
        mission=mission,
        propeller=propeller,
        propeller_config=propeller_config,
        tail=tail,
        tail_config=tail_config,
        jet=jet,
        jet_config=jet_config,
        payload_x_cg_m=payload_x_cg_m,
        payload_z_cg_m=payload_z_cg_m,
        z_wing_surface_m=z_wing_surface_m,
        mass_breakdown=mass_breakdown,
    )
