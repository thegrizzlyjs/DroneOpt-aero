"""Read Selig and Lednicer two-dimensional profile coordinates."""

from __future__ import annotations

import math

from pydantic import BaseModel

Point = tuple[float, float]


class AirfoilCoordinates(BaseModel):
    """Chord-normalized loop ordered from the upper trailing edge."""

    layout: str
    coordinates: list[Point]


def _pair(line: str) -> Point | None:
    """Read an unambiguous two-column coordinate row."""
    fields = line.split()
    if len(fields) != 2:
        return None
    try:
        x, y = map(float, fields)
    except ValueError:
        return None
    if not (math.isfinite(x) and math.isfinite(y)):
        raise ValueError("Coordonnée de profil non finie.")
    return x, y


def parse_airfoil(text: str) -> AirfoilCoordinates:
    """Recognize the two file layouts and return a normalized open polygon."""
    rows = [p for line in text.splitlines() if (p := _pair(line.partition("#")[0])) is not None]
    if len(rows) < 4:
        raise ValueError("Profil incomplet.")
    first, second = rows[0]
    if first >= 2 and second >= 2 and first.is_integer() and second.is_integer() and first + second == len(rows) - 1:
        count = int(first)
        upper, lower = rows[1 : count + 1], rows[count + 1 :]
        upper, lower = sorted((upper, lower), key=lambda side: sum(y for _, y in side) / len(side), reverse=True)
        rows = sorted(upper, reverse=True) + sorted(lower)
        layout = "lednicer"
    else:
        leading = min(range(len(rows)), key=lambda i: rows[i][0])
        if leading in {0, len(rows) - 1}:
            raise ValueError("Le profil Selig doit parcourir les deux faces.")
        before = rows[:leading]
        after = rows[leading + 1 :]
        if sum(y for _, y in before) / len(before) < sum(y for _, y in after) / len(after):
            rows.reverse()
        layout = "selig"

    x_min = min(x for x, _ in rows)
    chord = max(x for x, _ in rows) - x_min
    if chord <= 0:
        raise ValueError("La corde du profil doit être positive.")
    y_origin = next(y for x, y in rows if x == x_min)
    points = list(dict.fromkeys(((x - x_min) / chord, (y - y_origin) / chord) for x, y in rows))
    if len(points) < 3 or math.isclose(
        sum(x0 * y1 - x1 * y0 for (x0, y0), (x1, y1) in zip(points, [*points[1:], points[0]])), 0.0, abs_tol=1e-12
    ):
        raise ValueError("Le profil doit délimiter une surface.")
    return AirfoilCoordinates(layout=layout, coordinates=points)
