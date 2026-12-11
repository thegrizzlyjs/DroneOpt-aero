"""Decode external technical records without modifying the active project."""

from __future__ import annotations

import csv
import io
import json
import re
from pathlib import Path
from typing import Any

import yaml  # type: ignore[import-untyped]
from pydantic import ValidationError

from .airfoil_parser import parse_airfoil
from .validators import Diagnostic, NormalizedDatasheetSpec, physical_diagnostics


class DatasheetValidationError(ValueError):
    """Reject physical errors while giving callers access to all diagnostics."""

    def __init__(self, diagnostics: list[Diagnostic]) -> None:
        """Attach diagnostics and construct a readable error."""
        self.diagnostics = diagnostics
        super().__init__(" | ".join(f"{d.severity} {d.code}: {d.message}" for d in diagnostics))


def _normalize_record(data: Any) -> dict[str, Any]:
    """Wrap unversioned DroneOpt data while preserving its original fields."""
    if not isinstance(data, dict):
        raise ValueError("La fiche doit contenir un objet.")
    if data.get("schema_version") == 1 and (
        "baie_batterie" in data or "battery_bay" in data or data.get("detailed") is True
    ):
        return {"kind": "hardware", "project": data}
    if data.get("schema_version", "2.0") != "2.0":
        raise ValueError("Version de fiche non prise en charge.")
    structured_fields = {"kind", "aircraft", "motor", "records", "performance", "blade", "airfoil", "project"}
    if not structured_fields.intersection(data) and (
        "schema_version" not in data or {"mission", "bounds", "param_mode"}.intersection(data)
    ):
        return {"name": data.get("name", ""), "project": data}
    return data


def _table_headers(row: list[str]) -> list[str]:
    """Normalize whitespace and case without dropping parenthesized units."""
    return [" ".join(value.strip().lower().split()) for value in row]


_BENCH_COLUMNS = {
    "throttle (%)": ("throttle", "%"),
    "voltage (v)": ("voltage_v", "V"),
    "current (a)": ("current_a", "A"),
    "power (w)": ("power_w", "W"),
    "thrust (g)": ("thrust_n", "gf"),
    "thrust (gf)": ("thrust_n", "gf"),
    "thrust (n)": ("thrust_n", "N"),
    "rpm": ("rpm", "rpm"),
    "eff. (g/w)": ("thrust_per_power_n_w", "g/w"),
    "efficiency (g/w)": ("thrust_per_power_n_w", "g/w"),
}


def _structured_csv(headers: list[str], rows: list[list[str]]) -> dict[str, Any]:
    """Read a single-row structured CSV with dotted paths for nested fields."""
    if len(rows) != 1 or len(headers) != len(rows[0]):
        raise ValueError("Une fiche structurée CSV comporte une seule ligne de valeurs.")
    result: dict[str, Any] = {}
    for header, cell in zip(headers, rows[0], strict=True):
        if not cell.strip():
            continue
        keys = header.split(".")
        target = result
        for key in keys[:-1]:
            child = target.setdefault(key, {})
            if not isinstance(child, dict):
                raise ValueError(f"Colonnes CSV incompatibles : {header}.")
            target = child
        try:
            target[keys[-1]] = json.loads(cell)
        except json.JSONDecodeError:
            target[keys[-1]] = cell
    return result


def _parse_csv(text: str, name: str) -> dict[str, Any]:
    """Read localized bench CSV or a single-row structured datasheet."""
    try:
        dialect = csv.Sniffer().sniff(text, delimiters=",;\t")
        delimiter = dialect.delimiter
    except csv.Error:
        first_line = next((line for line in text.splitlines() if line.strip()), "")
        delimiter = max((",", ";", "\t"), key=first_line.count)
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    header = next((row for row in reader if any(cell.strip() for cell in row)), [])
    headers = _table_headers(header)
    if len(headers) < 2 or len(set(headers)) != len(headers):
        raise ValueError("En-tête CSV incomplet ou dupliqué.")
    rows = [row for row in reader if any(cell.strip() for cell in row)]
    columns = [_BENCH_COLUMNS.get(h) for h in headers]
    if not any(item and item[0] == "thrust_n" for item in columns):
        return _normalize_record(_structured_csv([value.strip() for value in header], rows))
    if not rows or any(len(row) != len(headers) for row in rows):
        raise ValueError("Table de banc vide ou nombre de colonnes variable.")
    result = []
    for row in rows:
        point: dict[str, Any] = {}
        for header_key, column, cell in zip(headers, columns, row, strict=True):
            if not cell.strip():
                continue
            if column is None:
                point[header_key] = cell
            else:
                key, unit = column
                point[key] = {"value": cell, "unit": unit}
        result.append(point)
    return {"kind": "motor", "name": name, "fidelity": "bench_community", "performance": result}


def _parse_apc(text: str, name: str) -> dict[str, Any]:
    """Read bundled PER3 speed sweeps and their imperial columns."""
    perf = []
    rpm = None
    for line in text.splitlines():
        match = re.search(r"PROP\s+RPM\s*=\s*(\d+(?:\.\d+)?)", line, re.I)
        if match:
            rpm = float(match[1])
            continue
        values = line.split()
        if rpm is None or not values:
            continue
        try:
            numeric = list(map(float, values[:8]))
        except ValueError:
            continue
        if len(numeric) != 8:
            raise ValueError(f"Ligne APC incomplète à {rpm:g} tr/min.")
        speed, advance, efficiency, ct, cp, power, torque, thrust = numeric
        perf.append(
            {
                "rpm": rpm,
                "speed_ms": f"{speed} mph",
                "advance_ratio": advance,
                "efficiency": efficiency,
                "ct": ct,
                "cp": cp,
                "power_w": f"{power} hp",
                "torque_nm": f"{torque} in-lbf",
                "thrust_n": f"{thrust} lbf",
            }
        )
    if not perf:
        raise ValueError("Aucune ligne de performance APC reconnue.")
    return {"kind": "propeller", "name": name, "fidelity": "analytical_vortex", "performance": perf}


def _parse_uiuc(text: str, name: str) -> dict[str, Any] | None:
    """Identify UIUC blade geometry or a wind-tunnel polar."""
    lines = [line.partition("#")[0].strip() for line in text.splitlines()]
    result: dict[str, Any] = {"kind": "propeller", "name": name, "fidelity": "wind_tunnel"}
    for index, line in enumerate(lines):
        fields = [part.lower().strip(",").removesuffix("(deg)") for part in line.split()]
        if {"r/r", "c/r", "beta"} <= set(fields):
            keys = {"r/r": "radius_ratio", "c/r": "chord_ratio", "beta": "beta_deg"}
            result["blade"] = _numeric_table(lines[index + 1 :], fields, keys)
            return result
        if {"ct", "cp"} <= set(fields) and {"j", "rpm"}.intersection(fields):
            keys = {"j": "advance_ratio", "ct": "ct", "cp": "cp", "eta": "efficiency", "rpm": "rpm"}
            performance = _numeric_table(lines[index + 1 :], fields, keys)
            rpm_match = re.search(r"(?:_|\b)(\d{3,5})(?:rpm)?$", name, re.I)
            for point in performance:
                point.setdefault("advance_ratio", 0.0)
                if "rpm" not in point and rpm_match:
                    point["rpm"] = float(rpm_match[1])
                point.setdefault(
                    "efficiency", point["advance_ratio"] * point["ct"] / point["cp"] if point["cp"] else 0.0
                )
            result["performance"] = performance
            return result
    return None


def _numeric_table(lines: list[str], fields: list[str], keys: dict[str, str]) -> list[dict[str, float]]:
    """Parse only the mapped numeric columns from a whitespace table."""
    mapped = [(index, keys[field]) for index, field in enumerate(fields) if field in keys]
    rows = []
    for line in lines:
        if not line:
            continue
        raw = line.split()
        try:
            row = {key: float(raw[index]) for index, key in mapped}
        except (ValueError, IndexError) as exc:
            raise ValueError(f"Ligne de table UIUC invalide : {line!r}.") from exc
        rows.append(row)
    if not rows:
        raise ValueError("Table UIUC vide.")
    return rows


_PDF_FIELDS = {
    r"(?:maximum\s+|static\s+)?thrust|poussée(?:\s+statique)?": ("static_thrust_n", r"N|kgf|lbf|daN|gf"),
    r"(?:outer\s+)?diameter|diamètre": ("outer_diameter_m", r"mm|cm|in|m"),
    r"(?:dry\s+)?(?:weight|mass)|masse(?:\s+sèche)?": ("dry_mass_kg", r"kg|g|oz|lb"),
    r"length|longueur": ("length_m", r"mm|cm|in|m"),
    r"fuel\s+(?:flow|consumption)|débit(?:\s+carburant)?": ("fuel_flow_kg_s", r"(?:ml|mL|oz|g|kg)\s*/\s*(?:min|s)"),
}


def _parse_pdf(raw: bytes, name: str) -> dict[str, Any]:
    """Extract conservative key/value and text-table candidates as a review draft."""
    try:
        from pypdf import PdfReader
    except ImportError as exc:
        raise ValueError("Installez droneopt[pdf] pour importer une fiche PDF.") from exc
    text = "\n".join(page.extract_text() or "" for page in PdfReader(io.BytesIO(raw)).pages)
    motor = {}
    for label, (field, units) in _PDF_FIELDS.items():
        pattern = rf"(?:^|\n)\s*(?:{label})\s*[:=]?\s*(\d+(?:[.,]\d+)?)\s*({units})\b"
        header_pattern = rf"(?:^|\n)\s*(?:{label})\s*[\[(]({units})[\])]\s*[:=]?\s*(\d+(?:[.,]\d+)?)"
        candidates = re.findall(pattern, text, re.I)
        candidates.extend((value, unit) for unit, value in re.findall(header_pattern, text, re.I))
        matches = list(dict.fromkeys(candidates))
        if len(matches) == 1:
            value, unit = matches[0]
            unit = "".join(unit.split()).lower()
            units_by_case = {"n": "N", "dan": "daN", "ml/min": "ml/min"}
            motor[field] = f"{value} {units_by_case.get(unit, unit)}"
    return {"kind": "motor", "name": name, "draft": True, "motor": motor or None, "unmapped": {"pdf_text": text}}


def read_datasheet_fields(raw: bytes, filename: str) -> dict[str, Any]:
    """Decode a source while retaining its pre-conversion quantities for mapping."""
    file = Path(filename)
    suffix = file.suffix.lower()
    if suffix == ".pdf":
        data = _parse_pdf(raw, file.stem)
    else:
        text = raw.decode("utf-8-sig")
        if suffix in {".json", ".yaml", ".yml"}:
            decoded = json.loads(text) if suffix == ".json" else yaml.safe_load(text)
            data = _normalize_record(decoded)
        elif suffix in {".csv", ".tsv"}:
            data = _parse_csv(text, file.stem)
        elif suffix in {".dat", ".txt"}:
            if re.search(r"PROP\s+RPM\s*=", text, re.I):
                data = _parse_apc(text, file.stem)
            else:
                uiuc = _parse_uiuc(text, file.stem)
                data = (
                    uiuc
                    if uiuc is not None
                    else {
                        "kind": "airfoil",
                        "name": file.stem,
                        "fidelity": "manufacturer_spec",
                        "airfoil": parse_airfoil(text),
                    }
                )
        else:
            raise ValueError(f"Format de fiche non pris en charge : {suffix!r}.")
    return data


def import_datasheet(
    raw: bytes,
    filename: str,
    *,
    fuel_density_kg_l: float = 0.80,
    strict: bool = True,
) -> NormalizedDatasheetSpec:
    """Parse by format, convert known fields to SI and optionally reject physical errors."""
    return normalize_datasheet_fields(
        read_datasheet_fields(raw, filename), fuel_density_kg_l=fuel_density_kg_l, strict=strict
    )


def normalize_datasheet_fields(
    data: dict[str, Any],
    *,
    fuel_density_kg_l: float = 0.80,
    strict: bool = True,
) -> NormalizedDatasheetSpec:
    """Convert decoded source fields without a second file read."""
    try:
        spec = NormalizedDatasheetSpec.model_validate(data, context={"fuel_density_kg_l": fuel_density_kg_l})
    except ValidationError as exc:
        issues = [
            Diagnostic(severity="ERROR", code="schema." + ".".join(map(str, item["loc"])), message=item["msg"])
            for item in exc.errors()
        ]
        raise DatasheetValidationError(issues) from exc
    diagnostics = physical_diagnostics(spec)
    if strict and not spec.draft and any(d.severity == "ERROR" for d in diagnostics):
        raise DatasheetValidationError(diagnostics)
    return spec
