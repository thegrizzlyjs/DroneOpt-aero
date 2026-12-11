"""Dimension-checked conversions at the import boundary."""

from __future__ import annotations

import math
import re
from collections.abc import Mapping
from typing import Any

import pint

UNITS: pint.UnitRegistry = pint.UnitRegistry()
UNIT_ALIASES = {
    "gf": "gram_force",
    "kgf": "kilogram_force",
    "g/w": "gram_force/watt",
    "in-lbf": "inch*force_pound",
    "daN": "decanewton",
    "Hp": "horsepower",
    "kt": "knot",
    "rpm": "revolutions_per_minute",
}


def normalized_number(raw: Any, unit: str, *, fuel_density_kg_l: float | None = None) -> float:
    """Parse a bare SI number, a quantity string or a value/unit mapping."""
    if isinstance(raw, bool):
        raise ValueError("Une quantité ne peut pas être un booléen.")
    if isinstance(raw, (int, float)):
        value = float(raw)
    else:
        if isinstance(raw, Mapping):
            raw = f"{raw.get('value')} {raw.get('unit', unit)}"
        if not isinstance(raw, str):
            raise ValueError(f"Quantité attendue en {unit}.")
        match = re.fullmatch(r"\s*([+-]?(?:\d+(?:[.,]\d*)?|[.,]\d+)(?:[eE][+-]?\d+)?)\s*(.*?)\s*", raw)
        if match is None:
            raise ValueError(f"Quantité non reconnue : {raw!r}.")
        magnitude, source = match.groups()
        source = UNIT_ALIASES.get(source, source or unit).replace("·", "*")
        try:
            quantity = UNITS.Quantity(float(magnitude.replace(",", ".")), source)
            if fuel_density_kg_l is not None and quantity.check("[length] ** 3 / [time]"):
                quantity *= UNITS.Quantity(fuel_density_kg_l, "kg/liter")
            value = float(quantity.to(unit).magnitude)
        except (pint.PintError, TypeError, ValueError) as exc:
            raise ValueError(f"Unité {source!r} incompatible avec {unit!r}.") from exc
    if not math.isfinite(value):
        raise ValueError("La quantité doit être finie.")
    return value
