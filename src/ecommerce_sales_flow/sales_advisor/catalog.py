"""Adaptive product catalog: load a CSV/JSON file with an arbitrary column
set and classify each column so the sales advisor can filter on whatever
attributes a given store's data actually has, with no hardcoded schema.
"""

from __future__ import annotations

import csv
import json
import re
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field, PrivateAttr

ColumnType = Literal["numeric", "categorical", "text"]

# Matches column families like "notes_top/0", "notes_top/1", ... so the
# manifest can show the first few fully and collapse the (usually sparser,
# less useful) rest into one summary line instead of repeating the pattern
# for every index.
_INDEXED_COLUMN_RE = re.compile(r"^(.*)/(\d+)$")

# A column is "categorical" (safe for equals/in filtering) when it repeats
# enough that distinct values are a real, browsable set rather than free text.
# Small catalogs (a handful of rows) make the distinct-count check alone
# unreliable — even a free-text description column has "few" distinct values
# when there are only a dozen rows — so short average value length is also
# required, to keep long sentence-like fields classified as text.
_CATEGORICAL_MAX_DISTINCT = 25
_CATEGORICAL_MAX_DISTINCT_RATIO = 0.5
_CATEGORICAL_MAX_AVG_LENGTH = 30


class ColumnInfo(BaseModel):
    name: str
    type: ColumnType
    values: list[str] = Field(
        default_factory=list,
        description=(
            "For categorical columns: the distinct values. "
            "For numeric columns: [min, max] as strings. Empty for text columns."
        ),
    )


class Catalog(BaseModel):
    id_column: str = "id"
    products: list[dict[str, Any]]
    columns: list[ColumnInfo]

    # Per-conversation label registry: short, model-friendly aliases (P1,
    # P2, ...) for the real catalog ids. Assigned lazily the first time a
    # product is returned by a query, and stable for the rest of the
    # conversation (same Catalog instance lives for the whole Flow run) so
    # the same product always gets the same label across turns/rounds.
    # Keeping this on Catalog rather than the tool means both the tool
    # (restrict_to_ids) and the Flow (rendering the shortlist back into the
    # prompt) share one source of truth.
    _label_by_id: dict[str, str] = PrivateAttr(default_factory=dict)
    _id_by_label: dict[str, str] = PrivateAttr(default_factory=dict)
    _next_label: int = PrivateAttr(default=1)

    def by_ids(self, ids: list[str]) -> list[dict[str, Any]]:
        wanted = [str(i) for i in ids]
        by_id = {str(p[self.id_column]): p for p in self.products}
        return [by_id[i] for i in wanted if i in by_id]

    def label_for_id(self, product_id: Any) -> str:
        """Return this product's short label, assigning one if it's new."""
        product_id = str(product_id)
        label = self._label_by_id.get(product_id)
        if label is None:
            label = f"P{self._next_label}"
            self._next_label += 1
            self._label_by_id[product_id] = label
            self._id_by_label[label] = product_id
        return label

    def id_for_label(self, label: str) -> str | None:
        return self._id_by_label.get(str(label))

    def ids_for_labels(self, labels: list[str]) -> list[str]:
        """Resolve known labels to real ids, silently dropping unknown ones."""
        return [self._id_by_label[str(l)] for l in labels if str(l) in self._id_by_label]

    @property
    def known_labels(self) -> set[str]:
        return set(self._id_by_label)

    def manifest_text(self, *, max_values_shown: int = 8, max_indices_per_family: int = 3) -> str:
        """Describe the catalog's columns for the agent's system prompt.

        Column families that share a "name/0", "name/1", ... pattern (common
        in wide-format data like multiple accord/note slots per row) are
        shown in full only for their first `max_indices_per_family` indices;
        the rest collapse into one summary line. Those later indices tend to
        be sparse and repeat the same kind of values as the earlier ones, so
        spelling each one out just buries the columns that actually matter
        every turn under a wall of near-duplicate text.
        """
        lines = []
        skipped_by_family: dict[str, list[str]] = {}
        for col in self.columns:
            match = _INDEXED_COLUMN_RE.match(col.name)
            if match and int(match.group(2)) >= max_indices_per_family:
                skipped_by_family.setdefault(match.group(1), []).append(col.name)
                continue
            lines.append(_manifest_line(col, max_values_shown))

        for family in sorted(skipped_by_family):
            members = skipped_by_family[family]
            lines.append(
                f"- {family}/{max_indices_per_family}.. ({len(members)} more columns, same "
                f"kind as {family}/0 above, generally sparser — filter on these only if the "
                "lower-numbered ones don't cover what you need)"
            )
        return "\n".join(lines)

    def column_type(self, name: str) -> ColumnType | None:
        for col in self.columns:
            if col.name == name:
                return col.type
        return None

    def query(
        self,
        conditions: list[dict[str, Any]] | None = None,
        restrict_to_ids: list[str] | None = None,
        sort_by: str | None = None,
        descending: bool = True,
        limit: int = 8,
    ) -> list[dict[str, Any]]:
        pool = self.products
        if restrict_to_ids is not None:
            wanted = {str(i) for i in restrict_to_ids}
            pool = [p for p in pool if str(p[self.id_column]) in wanted]

        for condition in conditions or []:
            pool = [p for p in pool if _matches(p, condition)]

        if sort_by is not None and self.column_type(sort_by) is not None:
            if self.column_type(sort_by) == "numeric":
                pool = sorted(
                    pool, key=lambda p: _as_float(p.get(sort_by)) or 0.0, reverse=descending
                )
            else:
                pool = sorted(
                    pool, key=lambda p: str(p.get(sort_by, "")).lower(), reverse=descending
                )

        return pool[: max(limit, 0)]


def _manifest_line(col: ColumnInfo, max_values_shown: int) -> str:
    if col.type == "numeric" and col.values:
        return f"- {col.name} (numeric, range {col.values[0]}–{col.values[1]})"
    if col.type == "categorical":
        shown = col.values[:max_values_shown]
        remaining = len(col.values) - len(shown)
        values_text = ", ".join(shown)
        if remaining > 0:
            values_text += f", and {remaining} more"
        return f"- {col.name} (categorical: {values_text})"
    return f"- {col.name} (free text)"


def _as_float(value: Any) -> float | None:
    if value is None:
        return None
    try:
        return float(value)
    except (TypeError, ValueError):
        return None


def _matches(product: dict[str, Any], condition: dict[str, Any]) -> bool:
    column = condition.get("column")
    operator = condition.get("operator")
    target = condition.get("value")
    if column not in product:
        return False
    actual = product.get(column)

    if operator == "equals":
        return str(actual).strip().lower() == str(target).strip().lower()
    if operator == "contains":
        return str(target).strip().lower() in str(actual).strip().lower()
    if operator == "in":
        options = target if isinstance(target, list) else [target]
        wanted = {str(o).strip().lower() for o in options}
        return str(actual).strip().lower() in wanted
    if operator in ("gte", "lte"):
        actual_f = _as_float(actual)
        target_f = _as_float(target)
        if actual_f is None or target_f is None:
            return False
        return actual_f >= target_f if operator == "gte" else actual_f <= target_f
    return False


def _classify_column(name: str, values: list[Any]) -> ColumnInfo:
    non_empty = [v for v in values if v is not None and str(v).strip() != ""]
    if not non_empty:
        return ColumnInfo(name=name, type="text")

    if all(_as_float(v) is not None for v in non_empty):
        floats = [_as_float(v) for v in non_empty]
        return ColumnInfo(
            name=name,
            type="numeric",
            values=[f"{min(floats):g}", f"{max(floats):g}"],
        )

    str_values = [str(v).strip() for v in non_empty]
    avg_length = sum(len(v) for v in str_values) / len(str_values)
    distinct = sorted({v for v in str_values}, key=str.lower)
    ratio = len(distinct) / len(str_values)

    looks_categorical = avg_length <= _CATEGORICAL_MAX_AVG_LENGTH and (
        len(distinct) <= _CATEGORICAL_MAX_DISTINCT or ratio <= _CATEGORICAL_MAX_DISTINCT_RATIO
    )
    if looks_categorical:
        return ColumnInfo(name=name, type="categorical", values=distinct)

    return ColumnInfo(name=name, type="text")


def load_catalog(path: str | Path, id_column: str = "id") -> Catalog:
    """Load a product catalog from CSV or JSON, detected by file extension.

    Every column present in the file becomes queryable; there is no fixed
    schema beyond needing an ``id_column`` (synthesized as p1, p2, ... if the
    file doesn't have one).
    """
    file_path = Path(path)
    if file_path.suffix.lower() == ".json":
        raw = json.loads(file_path.read_text(encoding="utf-8"))
        if isinstance(raw, dict):
            raw = raw.get("products", [])
        rows = [dict(row) for row in raw]
    elif file_path.suffix.lower() == ".csv":
        with file_path.open(newline="", encoding="utf-8") as f:
            rows = [dict(row) for row in csv.DictReader(f)]
    else:
        raise ValueError(f"Unsupported catalog format: {file_path.suffix} (use .csv or .json)")

    if not rows:
        raise ValueError(f"Catalog file {file_path} contains no products")

    if id_column not in rows[0]:
        for i, row in enumerate(rows, start=1):
            row[id_column] = f"p{i}"
    else:
        for row in rows:
            row[id_column] = str(row[id_column])

    column_names = [c for c in rows[0].keys() if c != id_column]
    columns = [_classify_column(name, [row.get(name) for row in rows]) for name in column_names]

    return Catalog(id_column=id_column, products=rows, columns=columns)
