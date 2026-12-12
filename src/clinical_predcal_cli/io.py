"""Delimited / JSON input handling and validation."""

from __future__ import annotations

import csv
import io
import json
import sys
from dataclasses import dataclass
from typing import Any, Iterable


class DataError(ValueError):
    """Invalid or unusable input data."""


@dataclass
class Table:
    """A small in-memory table: column name -> list of raw values."""

    columns: dict[str, list[Any]]
    source: str

    @property
    def n_rows(self) -> int:
        return len(next(iter(self.columns.values()))) if self.columns else 0

    @property
    def names(self) -> list[str]:
        return list(self.columns)

    def resolve(self, name: str) -> str:
        """Resolve a column name case-insensitively and with stripped spaces."""
        if name in self.columns:
            return name
        wanted = name.strip().lower()
        for candidate in self.columns:
            if candidate.strip().lower() == wanted:
                return candidate
        raise DataError(
            f"column {name!r} not found; available columns: "
            + ", ".join(self.columns)
        )

    def numeric(self, name: str) -> list[float]:
        column = self.resolve(name)
        out: list[float] = []
        for index, value in enumerate(self.columns[column], start=2):
            if value is None or value == "":
                raise DataError(f"{column}: missing value at record {index}")
            try:
                number = float(value)
            except (TypeError, ValueError):
                raise DataError(
                    f"{column}: non-numeric value {value!r} at record {index}"
                ) from None
            if not _is_finite(number):
                raise DataError(f"{column}: non-finite value at record {index}")
            out.append(number)
        return out

    def binary(self, name: str) -> list[float]:
        column = self.resolve(name)
        values = self.numeric(column)
        bad = [i for i, v in enumerate(values, start=2) if v not in (0.0, 1.0)]
        if bad:
            raise DataError(
                f"{column}: outcome must be coded 0/1; first invalid record is {bad[0]}"
            )
        return values


def _is_finite(value: float) -> bool:
    return value == value and value not in (float("inf"), float("-inf"))


def _coerce(text: str) -> Any:
    stripped = text.strip()
    if stripped == "":
        return None
    try:
        return float(stripped)
    except ValueError:
        return stripped


def _read_text(path: str) -> str:
    if path == "-":
        return sys.stdin.read()
    try:
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            return handle.read()
    except OSError as exc:
        raise DataError(f"cannot read {path}: {exc}") from exc


def load_table(path: str) -> Table:
    """Load a CSV or JSON table.

    Accepted JSON shapes::

        {"p": [...], "y": [...], "m1": [...]}
        [{"p": 0.2, "y": 0}, ...]
        {"data": [{"p": 0.2, "y": 0}, ...]}
    """
    text = _read_text(path)
    stripped = text.lstrip()
    if not stripped:
        raise DataError(f"{path}: file is empty")

    if path.lower().endswith(".json") or stripped[0] in "[{":
        try:
            payload = json.loads(text)
        except json.JSONDecodeError as exc:
            raise DataError(f"{path}: invalid JSON ({exc.msg} at line {exc.lineno})") from exc
        return _table_from_json(payload, path)

    return _table_from_csv(text, path)


def _table_from_csv(text: str, path: str) -> Table:
    reader = csv.reader(io.StringIO(text))
    try:
        header = next(reader)
    except StopIteration:
        raise DataError(f"{path}: no header row") from None
    header = [h.strip() for h in header]
    if not header or any(not h for h in header):
        raise DataError(f"{path}: header contains an empty column name")
    if len(set(header)) != len(header):
        raise DataError(f"{path}: duplicate column names in header")

    columns: dict[str, list[Any]] = {name: [] for name in header}
    width = len(header)
    for line_number, row in enumerate(reader, start=2):
        if not row or all(cell.strip() == "" for cell in row):
            continue
        if len(row) != width:
            raise DataError(
                f"{path}: record {line_number} has {len(row)} fields, expected {width}"
            )
        for name, cell in zip(header, row):
            columns[name].append(_coerce(cell))
    if not columns[header[0]]:
        raise DataError(f"{path}: no data rows")
    return Table(columns, path)


def _table_from_json(payload: Any, path: str) -> Table:
    records: Iterable[dict[str, Any]]
    if isinstance(payload, dict) and "data" in payload:
        payload = payload["data"]
    if isinstance(payload, list):
        records = payload
    elif isinstance(payload, dict) and all(isinstance(v, list) for v in payload.values()):
        names = [str(k) for k in payload]
        lengths = {len(v) for v in payload.values()}
        if len(lengths) != 1:
            raise DataError(f"{path}: JSON columns have unequal lengths")
        columns = {str(k): list(v) for k, v in payload.items()}
        return Table(columns, path)
    else:
        raise DataError(
            f"{path}: expected a list of records or an object of column arrays"
        )

    rows = list(records)
    if not rows:
        raise DataError(f"{path}: no records")
    if not all(isinstance(row, dict) for row in rows):
        raise DataError(f"{path}: every record must be a JSON object")
    names: list[str] = []
    for row in rows:
        for key in row:
            if key not in names:
                names.append(str(key))
    columns = {name: [] for name in names}
    for row in rows:
        for name in names:
            value = row.get(name)
            if isinstance(value, bool):
                value = float(value)
            columns[name].append(value if value is not None else None)
    return Table(columns, path)


def write_text(path: str | None, content: str) -> None:
    """Write to a file, or to stdout when ``path`` is ``None`` or ``-``."""
    if path in (None, "-"):
        sys.stdout.write(content)
        if not content.endswith("\n"):
            sys.stdout.write("\n")
        return
    try:
        with open(path, "w", encoding="utf-8", newline="\n") as handle:
            handle.write(content)
    except OSError as exc:
        raise DataError(f"cannot write {path}: {exc}") from exc
