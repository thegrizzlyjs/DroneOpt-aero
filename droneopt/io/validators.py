"""SI datasheet schema and cross-field physical diagnostics."""

from __future__ import annotations

import math
from typing import Annotated, Any, Literal

from pydantic import (
    AliasChoices,
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    JsonValue,
    ValidationInfo,
    field_validator,
    model_validator,
)

from .airfoil_parser import AirfoilCoordinates
from .unit_converter import normalized_number


def si(unit: str) -> BeforeValidator:
    """Build a Pydantic validator for a single physical dimension."""

    def convert(raw: Any) -> float:
        """Normalize input to the declared unit."""
        return normalized_number(raw, unit)

    return BeforeValidator(convert)


PositiveLength = Annotated[float, Field(gt=0), si("m")]
Length = Annotated[float, Field(ge=0), si("m")]
Mass = Annotated[float, Field(ge=0), si("kg")]
Force = Annotated[float, Field(ge=0), si("N")]
Current = Annotated[float, Field(ge=0), si("A")]
Power = Annotated[float, Field(ge=0), si("W")]
Angle = Annotated[float, si("degree")]
Speed = Annotated[float, Field(ge=0), si("m/s")]
Fidelity = Literal["manufacturer_spec", "wind_tunnel", "analytical_vortex", "bench_community"]


class DatasheetFields(BaseModel):
    """Preserve additional JSON keys for round trips with newer producers."""

    model_config = ConfigDict(extra="allow", allow_inf_nan=False)
    __pydantic_extra__: dict[str, JsonValue] = Field(init=False)


class MotorSpec(DatasheetFields):
    """Normalized motor dimensions, loads and electrical requirements."""

    static_thrust_n: Force | None = Field(
        default=None, validation_alias=AliasChoices("static_thrust_n", "thrust_static_n")
    )
    dry_mass_kg: Mass | None = None
    outer_diameter_m: PositiveLength | None = None
    length_m: PositiveLength | None = None
    thermal_clearance_m: Length = 0.0
    integration_mode: Literal["podded", "semi_embedded", "fully_embedded"] = "podded"
    peak_current_a: Current | None = None
    power_w: Power | None = None
    tsfc_kg_per_n_h: Annotated[float, Field(ge=0), si("kg/(N*hour)")] | None = None
    fuel_flow_kg_s: Annotated[float, Field(ge=0)] | None = None

    @field_validator("fuel_flow_kg_s", mode="before")
    @classmethod
    def normalize_fuel_flow(cls, raw: Any, info: ValidationInfo) -> float | None:
        """Apply the specified fuel density for volumetric measurements."""
        if raw is None:
            return None
        density = float((info.context or {}).get("fuel_density_kg_l", 0.80))
        if not math.isfinite(density) or density <= 0:
            raise ValueError("La masse volumique du carburant doit être positive.")
        return normalized_number(raw, "kg/s", fuel_density_kg_l=density)


class Box(BaseModel):
    """Axis-aligned bounding box from an external mounting envelope."""

    minimum_m: tuple[Annotated[float, si("m")], Annotated[float, si("m")], Annotated[float, si("m")]]
    maximum_m: tuple[Annotated[float, si("m")], Annotated[float, si("m")], Annotated[float, si("m")]]

    @model_validator(mode="after")
    def validate_extents(self) -> Box:
        """Reject reversed or empty obstacle boxes."""
        if any(low >= high for low, high in zip(self.minimum_m, self.maximum_m, strict=True)):
            raise ValueError("Enveloppe 3D vide ou inversée.")
        return self


class AircraftSpec(DatasheetFields):
    """Optional geometry, mass and power limits for cross-validation."""

    mtow_kg: Annotated[float, Field(gt=0), si("kg")] | None = None
    component_masses_kg: list[Mass] = Field(default_factory=list)
    local_thickness_m: PositiveLength | None = None
    local_chord_m: PositiveLength | None = None
    trailing_edge_clearance_m: Length | None = None
    tail_max_angle_deg: Angle | None = None
    esc_current_a: Current | None = None
    battery_capacity_ah: Annotated[float, Field(gt=0), si("ampere*hour")] | None = None
    battery_discharge_c: Annotated[float, Field(gt=0)] | None = None
    motor_envelope: Box | None = None
    motor_bay: Box | None = None
    blade_envelope: Box | None = None
    obstacle_envelopes: list[Box] = Field(default_factory=list)


class BladeStation(BaseModel):
    """Radial station defined by radius and chord ratios and blade angle."""

    radius_ratio: float = Field(ge=0, le=1, allow_inf_nan=False)
    chord_ratio: float = Field(gt=0, allow_inf_nan=False)
    beta_deg: Angle


class PerformancePoint(DatasheetFields):
    """One wind-tunnel, analytical or bench point in SI engineering units."""

    rpm: Annotated[float, Field(ge=0), si("rpm")] | None = None
    advance_ratio: float | None = None
    ct: float | None = None
    cp: float | None = None
    efficiency: float | None = None
    speed_ms: Speed | None = None
    thrust_n: Annotated[float, si("N")] | None = None
    power_w: Annotated[float, si("W")] | None = None
    torque_nm: Annotated[float, si("N*m")] | None = None
    throttle: Annotated[float, Field(ge=0, le=1), si("dimensionless")] | None = None
    voltage_v: Annotated[float, Field(ge=0), si("V")] | None = None
    current_a: Current | None = None
    thrust_per_power_n_w: Annotated[float, Field(ge=0), si("N/W")] | None = None


class NormalizedDatasheetSpec(DatasheetFields):
    """Versioned normalized datasheet, including structured tables and legacy payloads."""

    schema_version: Literal["2.0"] = "2.0"
    kind: Literal["aircraft", "motor", "propeller", "airfoil", "pareto", "cfd", "hardware"] = "aircraft"
    name: str = ""
    fidelity: Fidelity = "manufacturer_spec"
    draft: bool = False
    motor: MotorSpec | None = None
    aircraft: AircraftSpec | None = None
    performance: list[PerformancePoint] = Field(default_factory=list)
    blade: list[BladeStation] = Field(default_factory=list)
    airfoil: AirfoilCoordinates | None = None
    project: dict[str, JsonValue] | None = None
    records: list[dict[str, JsonValue]] = Field(default_factory=list)
    unmapped: dict[str, JsonValue] = Field(default_factory=dict)

    def interpolate_polar(self, rpm: float, advance_ratio: float) -> tuple[float, float, float]:
        """Interpolate CT, CP and efficiency within a single measured RPM series."""
        from bisect import bisect_left

        points = {
            p.advance_ratio: (p.ct, p.cp, p.efficiency)
            for p in self.performance
            if p.rpm == rpm
            and p.advance_ratio is not None
            and p.ct is not None
            and p.cp is not None
            and p.efficiency is not None
        }
        stations = sorted(points)
        if not stations or not stations[0] <= advance_ratio <= stations[-1]:
            raise ValueError("Point hors de la polaire au régime demandé.")
        if advance_ratio in points:
            return points[advance_ratio]
        upper = bisect_left(stations, advance_ratio)
        low, high = stations[upper - 1], stations[upper]
        weight = (advance_ratio - low) / (high - low)
        a0, a1, a2 = points[low]
        b0, b1, b2 = points[high]
        return a0 + weight * (b0 - a0), a1 + weight * (b1 - a1), a2 + weight * (b2 - a2)


class Diagnostic(BaseModel):
    """Stable machine-readable code and French explanation."""

    severity: Literal["ERROR", "WARNING"]
    code: str
    message: str


def physical_diagnostics(spec: NormalizedDatasheetSpec) -> list[Diagnostic]:
    """Cross-check supplied measurements without inventing missing quantities."""
    aircraft, motor = spec.aircraft, spec.motor
    result: list[Diagnostic] = []
    if spec.draft:
        result.append(Diagnostic(severity="WARNING", code="review_draft", message="Vérifier le mapping du brouillon."))
    if spec.fidelity == "analytical_vortex":
        result.append(
            Diagnostic(
                severity="WARNING",
                code="apc_post_stall",
                message="Le calcul APC peut surestimer les performances à faible vitesse après décrochage.",
            )
        )
    if spec.fidelity == "bench_community":
        result.append(
            Diagnostic(
                severity="WARNING",
                code="static_bench",
                message="Un banc statique ignore la chute de tension LiPo et le déchargement en vol.",
            )
        )
    if spec.fidelity == "bench_community" and any(
        (p.thrust_n is not None and p.thrust_n < 0) or (p.power_w is not None and p.power_w < 0)
        for p in spec.performance
    ):
        result.append(
            Diagnostic(severity="ERROR", code="bench_sign", message="Poussée ou puissance statique négative.")
        )
    if aircraft is None:
        return result

    def add(code: str, message: str, severity: Literal["ERROR", "WARNING"] = "ERROR") -> None:
        """Append one named physical diagnostic."""
        result.append(Diagnostic(severity=severity, code=code, message=message))

    if aircraft.mtow_kg is not None and math.fsum(aircraft.component_masses_kg) >= aircraft.mtow_kg:
        add("mass_budget", "La masse des composants doit être inférieure à la MTOW.")
    if motor is not None:
        if (
            motor.integration_mode != "podded"
            and motor.outer_diameter_m is not None
            and aircraft.local_thickness_m is not None
            and motor.outer_diameter_m + 2 * motor.thermal_clearance_m > aircraft.local_thickness_m
        ):
            add("engine_fit", "Le moteur et son isolation dépassent l’épaisseur locale.")
        envelope, bay = aircraft.motor_envelope, aircraft.motor_bay
        if motor.integration_mode != "podded" and envelope is not None and bay is not None:
            clearance = motor.thermal_clearance_m
            if any(
                low - clearance < bay_low or high + clearance > bay_high
                for low, high, bay_low, bay_high in zip(
                    envelope.minimum_m, envelope.maximum_m, bay.minimum_m, bay.maximum_m, strict=True
                )
            ):
                add("engine_envelope", "L’enveloppe moteur avec isolation dépasse la baie 3D.")
        peak = motor.peak_current_a
        if peak is not None:
            if aircraft.esc_current_a is not None and aircraft.esc_current_a < 1.25 * peak:
                add("esc_current", "Le courant nominal de l’ESC doit atteindre 125 % du courant de pointe.")
            if (
                aircraft.battery_capacity_ah is not None
                and aircraft.battery_discharge_c is not None
                and aircraft.battery_capacity_ah * aircraft.battery_discharge_c < peak
            ):
                add("battery_current", "Le courant de décharge de la batterie est insuffisant.")
    if (
        aircraft.local_chord_m is not None
        and aircraft.trailing_edge_clearance_m is not None
        and aircraft.trailing_edge_clearance_m < 0.15 * aircraft.local_chord_m
    ):
        add("prop_clearance", "La garde au bord de fuite est inférieure à 15 % de la corde locale.")
    angle = aircraft.tail_max_angle_deg
    if angle is not None and angle > 12:
        add(
            "boattail",
            "Rétreint supérieur au seuil de 15°." if angle > 15 else "Rétreint supérieur à 12°.",
            "ERROR" if angle > 15 else "WARNING",
        )
    if aircraft.blade_envelope is not None:
        blade = aircraft.blade_envelope
        for obstacle in aircraft.obstacle_envelopes:
            if all(
                bl <= ah and bh >= al
                for al, ah, bl, bh in zip(blade.minimum_m, blade.maximum_m, obstacle.minimum_m, obstacle.maximum_m)
            ):
                add("blade_collision", "L’enveloppe balayée par les pales intersecte un obstacle.")
                break
    return result
