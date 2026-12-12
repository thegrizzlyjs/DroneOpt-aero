"""Section geometry and low-speed engineering estimates for aircraft afterbodies."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal, cast, get_args

import numpy as np
from scipy.special import beta

TailArchitecture = Literal["none", "blended_pusher", "flush_embedded", "single_boom", "twin_boom"]
AfterbodyLaw = Literal["quintic_c2_controlled", "quintic_c2_sym", "quartic_c2_root", "cosine_c1", "myring_c1"]
EmpennageType = Literal["none", "conventional", "t_tail", "v_tail", "inverted_v_tail", "h_tail"]


def evaluate_afterbody_radius_law(
    u: np.ndarray,
    r0: float,
    r1: float,
    length_m: float,
    law: AfterbodyLaw = "quintic_c2_controlled",
    exit_deg: float = 8.0,
) -> np.ndarray:
    """Return radius at normalized axial stations, with the specified terminal slope."""
    u = np.asarray(u, dtype=float)
    if law not in get_args(AfterbodyLaw) or not np.all((u >= 0) & (u <= 1)):
        raise ValueError("Invalid profile law or axial stations")
    if min(r0, r1, length_m) <= 0 or not np.isfinite([r0, r1, length_m, exit_deg]).all():
        raise ValueError("Radii and length must be finite and positive")
    dr = r0 - r1
    if dr == 0:
        return np.full_like(u, r0)
    slope = np.tan(np.radians(exit_deg)) * length_m / dr
    if law == "cosine_c1":
        shape = (1 - np.cos(np.pi * u)) / 2
    elif law == "myring_c1":
        shape = (3 - slope) * u**2 + (slope - 2) * u**3
    elif law == "quartic_c2_root":
        shape = (4 - slope) * u**3 + (slope - 3) * u**4
    else:
        if law == "quintic_c2_sym":
            slope = 0
        shape = u**3 * (10 - 4 * slope + u * (7 * slope - 15 + u * (6 - 3 * slope)))
    return r0 - dr * shape


def v_tail_projection(area: float, dihedral_deg: float) -> tuple[float, float]:
    """Project total V-tail panel area into effective pitch and yaw areas."""
    horizontal = area * np.cos(np.radians(dihedral_deg)) ** 2
    return float(horizontal), float(area - horizontal)


@dataclass
class AfterbodyTailConfig:
    """Define the afterbody outer mold line and optional boom-mounted tail."""

    enabled: bool = False
    architecture: TailArchitecture = "blended_pusher"
    profile_law: AfterbodyLaw = "quintic_c2_controlled"
    length_m: float = 0.30
    root_width_m: float = 0.12
    root_height_m: float = 0.10
    base_width_m: float = 0.035
    base_height_m: float = 0.035
    exit_boattail_deg: float = 8.0
    upsweep_deg: float = 0.0
    root_superellipse_n: float = 2.0
    exit_superellipse_n: float = 2.0
    notch_depth_m: float = 0.0
    forebody_length_m: float = 0.68
    boom_length_m: float = 0.55
    boom_diameter_m: float = 0.028
    boom_spacing_m: float = 0.36
    empennage_type: EmpennageType = "none"
    v_tail_dihedral_deg: float = 35.0
    panel_chord_m: float = 0.12
    panel_span_m: float = 0.48
    n_longitudinal: int = 32
    n_circumferential: int = 48

    def __post_init__(self) -> None:
        """Reject invalid dimensions, topology combinations and mesh resolutions."""
        allowed = {
            "single_boom": {"conventional", "t_tail", "v_tail", "inverted_v_tail"},
            "twin_boom": {"inverted_v_tail", "h_tail"},
        }
        if self.architecture not in get_args(TailArchitecture) or self.profile_law not in get_args(AfterbodyLaw):
            raise ValueError("Unknown afterbody architecture or profile law")
        if self.empennage_type != "none" and self.empennage_type not in allowed.get(self.architecture, set()):
            raise ValueError("Incompatible empennage and boom architecture")
        dimensions = [
            self.length_m,
            self.root_width_m,
            self.root_height_m,
            self.base_width_m,
            self.base_height_m,
            self.forebody_length_m,
            self.boom_length_m,
            self.boom_diameter_m,
            self.boom_spacing_m,
            self.panel_chord_m,
            self.panel_span_m,
        ]
        if not np.all(np.isfinite(dimensions)) or min(dimensions) <= 0:
            raise ValueError("Afterbody dimensions must be finite and positive")
        if not (
            0 <= self.exit_boattail_deg < 90
            and abs(self.upsweep_deg) < 90
            and 0 <= self.v_tail_dihedral_deg < 90
            and 0 <= self.notch_depth_m < self.length_m
            and 1 <= self.root_superellipse_n <= 20
            and 1 <= self.exit_superellipse_n <= 20
        ):
            raise ValueError("Invalid afterbody shape parameters")
        for count, minimum in ((self.n_longitudinal, 4), (self.n_circumferential, 8)):
            if type(count) is not int or count < minimum:
                raise ValueError("Insufficient section resolution")
        if self.architecture == "none":
            self.enabled = False

    def axes(self, u: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Evaluate the horizontal and vertical semi-axes at each station."""

        def axis(root: float, base: float) -> np.ndarray:
            """Evaluate one profile in metres."""
            return evaluate_afterbody_radius_law(
                u, root / 2, base / 2, self.length_m, self.profile_law, self.exit_boattail_deg
            )

        return axis(self.root_width_m, self.base_width_m), axis(self.root_height_m, self.base_height_m)

    def areas(self, u: np.ndarray) -> np.ndarray:
        """Return the analytical area of each superellipse."""
        a, b = self.axes(u)
        n = self.root_superellipse_n + u * (self.exit_superellipse_n - self.root_superellipse_n)
        return cast(np.ndarray, 4 * a * b * beta(1 / n, 1 + 1 / n) / n)

    def rings(self) -> np.ndarray:
        """Sample the lateral surface in local coordinates."""
        u = np.linspace(0, 1, self.n_longitudinal)
        a, b = self.axes(u)
        theta = np.arange(self.n_circumferential) * (2 * np.pi / self.n_circumferential)
        n = self.root_superellipse_n + u * (self.exit_superellipse_n - self.root_superellipse_n)
        c, s = np.cos(theta), np.sin(theta)
        y = a[:, None] * np.sign(c) * abs(c) ** (2 / n[:, None])
        x = self.length_m * u[:, None] + np.zeros_like(y)
        z = b[:, None] * np.sign(s) * abs(s) ** (2 / n[:, None]) + x * np.tan(np.radians(self.upsweep_deg))
        return np.stack((x, y, z), axis=-1)

    @property
    def boom_overlap_m(self) -> float:
        """Distance upstream of the root trailing edge covered by each fairing."""
        return min(0.18, self.forebody_length_m * 0.4)

    def forebody(self) -> np.ndarray:
        """Continue the rear shell forward with a rounded nose and a full wing saddle."""
        angle = np.linspace(0.01, np.pi / 2, max(8, self.n_longitudinal // 2))
        u = 1 - np.cos(angle)
        rings = np.repeat(self.rings()[:1], len(u), axis=0)
        rings[:, :, 0] = self.forebody_length_m * (u[:, None] - 1)
        rings[:, :, 1:] *= (np.sin(angle) * (1 + 0.65 * (1 - u) ** 2))[:, None, None]
        return rings

    def panels(self) -> list[tuple[np.ndarray, np.ndarray]]:
        """Return panel root and tip leading edges in local aircraft coordinates."""
        kind = self.empennage_type
        if kind == "none":
            return []
        x = self.boom_length_m - self.panel_chord_m * 0.70
        half = self.panel_span_m / 2
        height = half * 0.65
        spacing = self.boom_spacing_m / 2
        panels: list[tuple[tuple[float, float, float], tuple[float, float, float]]] = []
        for sign in (-1, 1):
            if kind in {"v_tail", "inverted_v_tail"}:
                gamma = np.radians(self.v_tail_dihedral_deg)
                dy = half * np.cos(gamma)
                dz = half * np.sin(gamma) * (1 if kind == "v_tail" else -1)
                if self.architecture == "twin_boom":
                    dy, dz = spacing, spacing * np.tan(gamma)
                    panels.append(((x, 0, dz), (x, sign * dy, 0)))
                else:
                    panels.append(((x, 0, 0), (x, sign * dy, dz)))
            else:
                z = height if kind == "t_tail" else 0.82 * height if kind == "h_tail" else 0
                panels.append(((x, 0, z), (x, sign * max(half, spacing if kind == "h_tail" else 0), z)))
                if kind == "h_tail":
                    panels.append(((x, sign * spacing, 0), (x, sign * spacing, height)))
        if kind in {"conventional", "t_tail"}:
            panels.append(((x, 0, 0), (x, 0, height)))
        return [(np.asarray(root), np.asarray(tip)) for root, tip in panels]

    def components(self) -> list[np.ndarray]:
        """Build station rings for the central body, booms and tail panels."""
        parts = [self.rings()]
        twin = self.architecture == "twin_boom"
        if twin:
            parts[0] = np.concatenate((self.forebody()[:-1], parts[0]))
        theta = np.arange(self.n_circumferential) * 2 * np.pi / self.n_circumferential
        centers = {"single_boom": [0.0], "twin_boom": [-self.boom_spacing_m / 2, self.boom_spacing_m / 2]}
        for y in centers.get(self.architecture, []):
            ring = np.column_stack(
                (
                    np.zeros_like(theta),
                    y + self.boom_diameter_m / 2 * np.cos(theta),
                    self.boom_diameter_m / 2 * np.sin(theta),
                )
            )
            if twin:
                # Round the forward fairings into the wing and taper the two tubes aft.
                stations = [
                    *(-self.boom_overlap_m * np.array([1, 17 / 18, 14 / 18, 0.5])),
                    0,
                    0.2 * self.boom_length_m,
                    self.boom_length_m,
                ]
                loft = np.repeat(ring[None], len(stations), axis=0)
                loft[:, :, 0] = np.asarray(stations)[:, None]
                scale = np.array([0.05, 0.76, 1.22, 1.34, 1.12, 1, 0.77])
                loft[:, :, 1] = y + (loft[:, :, 1] - y) * scale[:, None]
                loft[:, :, 2] *= scale[:, None]
                parts.append(loft)
            else:
                parts.append(np.stack((ring, ring + np.array([self.boom_length_m, 0, 0]))))
        for root, tip in self.panels():
            axis = tip - root
            normal = np.cross([1.0, 0, 0], axis) / np.linalg.norm(axis)
            shape = np.outer((1 - np.cos(theta)) / 2, [1.0, 0, 0]) + np.outer(0.05 * np.sin(theta), normal)
            if twin:
                # A symmetric section with maximum thickness ahead of mid-chord.
                shape += np.outer(0.018 * np.sin(theta) * np.cos(theta), normal)
            panel = np.stack((root + self.panel_chord_m * shape, tip + 0.75 * self.panel_chord_m * shape))
            if self.empennage_type == "h_tail" and axis[1] > 0:
                # Share the centre section instead of capping both halves at y=0.
                parts[3] = np.concatenate((parts[3][1:2, (-np.arange(len(theta))) % len(theta)], panel))
            else:
                parts.append(panel)
        return parts

    def warnings(self) -> list[str]:
        """Report maximum taper and upsweep threshold crossings."""
        u = np.linspace(0, 1, 1001)
        slope = max(-np.gradient(axis, self.length_m * u).min() for axis in self.axes(u))
        angle = np.degrees(np.arctan(slope))
        alerts = ["separation_critical"] if angle > 15 else ["boattail"] if angle > 12 else []
        if self.upsweep_deg > 8:
            alerts.append("upsweep")
        return alerts

    def barrowman_derivatives(
        self, x_root: float, x_ref: float, area: float, chord: float, span: float
    ) -> tuple[float, float, float]:
        """Integrate slender-body normal force and moments from changes in cross-section."""
        u = np.linspace(0, 1, self.n_longitudinal)
        increments = 2 * np.diff(self.areas(u)) / area
        arms = x_root - x_ref + 0.5 * (u[1:] + u[:-1]) * self.length_m
        if self.architecture == "twin_boom":
            nose = self.forebody()
            radii = np.ptp(nose[:, :, 1], axis=1) / self.root_width_m
            sections = self.areas(np.array([0.0]))[0] * radii**2
            increments = np.r_[2 * np.diff(sections) / area, increments]
            stations = nose[:, 0, 0]
            arms = np.r_[x_root - x_ref + (stations[1:] + stations[:-1]) / 2, arms]
        moment = float(np.dot(arms, increments))
        return float(increments.sum()), -moment / chord, moment / span

    def effective_tail_areas(self) -> tuple[float, float]:
        """Sum effective horizontal and vertical areas of the trapezoidal panels."""
        horizontal = vertical = 0.0
        for root, tip in self.panels():
            _, dy, dz = tip - root
            area = np.hypot(dy, dz) * 0.875 * self.panel_chord_m
            sh, sv = v_tail_projection(area, np.degrees(np.arctan2(abs(dz), abs(dy))))
            horizontal += sh
            vertical += sv
        return horizontal, vertical

    def upsweep_cd0(self, reference_area: float) -> float:
        """Compute the Raymer upsweep drag increment on wing reference area."""
        return float(
            3.83
            * abs(np.radians(self.upsweep_deg)) ** 2.5
            * np.max(self.areas(np.linspace(0, 1, self.n_longitudinal)))
            / reference_area
        )

    def shell_properties(self, density: float, thickness: float) -> dict[str, float]:
        """Integrate thin-shell mass, area, volume and centroid over surface facets."""
        pieces = [self._surface_properties(rings, density, thickness) for rings in self.components()]
        mass = sum(part["mass_kg"] for part in pieces)
        x = sum(part["mass_kg"] * part["x_cg_m"] for part in pieces) / mass
        z = sum(part["mass_kg"] * part["z_cg_m"] for part in pieces) / mass
        result = {key: sum(part[key] for part in pieces) for key in pieces[0]}
        for part in pieces:
            dx, dy, dz = part["x_cg_m"] - x, part["y_cg_m"], part["z_cg_m"] - z
            result["Ixx_cg_kg_m2"] += part["mass_kg"] * (dy * dy + dz * dz)
            result["Iyy_cg_kg_m2"] += part["mass_kg"] * (dx * dx + dz * dz)
            result["Izz_cg_kg_m2"] += part["mass_kg"] * (dx * dx + dy * dy)
        result.update(x_cg_m=x, y_cg_m=0.0, z_cg_m=z)
        return result

    @staticmethod
    def _surface_properties(rings: np.ndarray, density: float, thickness: float) -> dict[str, float]:
        """Integrate a single loft in the common aircraft coordinate frame."""
        nxt = np.roll(rings, -1, axis=1)
        a = np.concatenate((rings[:-1], nxt[:-1]))
        b = np.concatenate((nxt[:-1], nxt[1:]))
        c = np.concatenate((rings[1:], rings[1:]))
        areas = np.linalg.norm(np.cross(b - a, c - a), axis=-1) / 2
        centers = (a + b + c) / 3
        area = areas.sum()
        cg = np.sum(areas[..., None] * centers, axis=(0, 1)) / area
        # Quadratic area moments integrated exactly on each planar triangle.
        mean_squared = (centers - cg) ** 2 + ((a - centers) ** 2 + (b - centers) ** 2 + (c - centers) ** 2) / 12
        moments = (
            density
            * thickness
            * np.sum(areas[..., None] * (np.sum(mean_squared, axis=-1)[..., None] - mean_squared), axis=(0, 1))
        )
        volume = np.sum(a * np.cross(b, c)) / 6
        for ring, sign in ((rings[0], -1), (rings[-1], 1)):
            volume += sign * np.sum(ring.mean(axis=0) * np.cross(ring, np.roll(ring, -1, axis=0))) / 6
        return {
            "mass_kg": float(area * density * thickness),
            "wetted_area_m2": float(area),
            "volume_m3": float(abs(volume)),
            "x_cg_m": float(cg[0]),
            "y_cg_m": float(cg[1]),
            "z_cg_m": float(cg[2]),
            "Ixx_cg_kg_m2": float(moments[0]),
            "Iyy_cg_kg_m2": float(moments[1]),
            "Izz_cg_kg_m2": float(moments[2]),
        }
