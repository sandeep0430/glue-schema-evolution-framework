"""The logical type lattice used to compare a contract field against observed data.

Contracts are written in a JSON Schema flavour, but JSON Schema alone cannot express
"int32 widened to int64" or "varchar(20) widened to varchar(64)", which is exactly the
distinction that decides safe versus breaking. So each field carries a ``logical_type``
drawn from the small closed set below plus optional precision metadata.

Widening is a partial order. ``WIDENING[a]`` is the set of types ``a`` can be promoted to
without losing information. Anything not in that set is either identical or narrowing.
"""

from __future__ import annotations

from dataclasses import dataclass

import pandas as pd

INT32 = "int32"
INT64 = "int64"
FLOAT64 = "float64"
DECIMAL = "decimal"
STRING = "string"
BOOLEAN = "boolean"
DATE = "date"
TIMESTAMP = "timestamp"

LOGICAL_TYPES = frozenset({INT32, INT64, FLOAT64, DECIMAL, STRING, BOOLEAN, DATE, TIMESTAMP})

NUMERIC_TYPES = frozenset({INT32, INT64, FLOAT64, DECIMAL})

# Promotions that never lose information. int32 -> float64 is included because a 32 bit
# integer always fits exactly in a float64 mantissa (53 bits). int64 -> float64 is NOT
# included: values above 2^53 lose precision, which is a silent corruption we refuse.
#
# Nothing promotes to STRING here even though every value can be printed. Casting a
# numeric or temporal column to text is representable but destroys the ability to
# aggregate it, so downstream SUM() starts erroring or returning nothing useful. That is
# a change worth blocking, not waving through as "safe", so it is classified as
# type_incompatible instead.
WIDENING: dict[str, frozenset[str]] = {
    INT32: frozenset({INT64, FLOAT64, DECIMAL}),
    INT64: frozenset({DECIMAL}),
    FLOAT64: frozenset({DECIMAL}),
    DECIMAL: frozenset(),
    BOOLEAN: frozenset(),
    DATE: frozenset({TIMESTAMP}),
    TIMESTAMP: frozenset(),
    STRING: frozenset(),
}

# Mapping from logical type to the DuckDB / ANSI SQL type used for landing and for the
# sqlglot source dialect when emitting Snowflake DDL.
SQL_TYPE: dict[str, str] = {
    INT32: "INTEGER",
    INT64: "BIGINT",
    FLOAT64: "DOUBLE",
    DECIMAL: "DECIMAL(18,4)",
    STRING: "VARCHAR",
    BOOLEAN: "BOOLEAN",
    DATE: "DATE",
    TIMESTAMP: "TIMESTAMP",
}


@dataclass(frozen=True)
class TypeSpec:
    """A logical type plus the optional bounds that make widening decidable."""

    logical_type: str
    max_length: int | None = None  # strings only
    precision: int | None = None  # decimals only
    scale: int | None = None  # decimals only

    def __post_init__(self) -> None:
        if self.logical_type not in LOGICAL_TYPES:
            raise ValueError(
                f"unknown logical_type {self.logical_type!r}; "
                f"expected one of {sorted(LOGICAL_TYPES)}"
            )

    def sql_type(self) -> str:
        if self.logical_type == STRING and self.max_length:
            return f"VARCHAR({self.max_length})"
        if self.logical_type == DECIMAL and self.precision:
            return f"DECIMAL({self.precision},{self.scale or 0})"
        return SQL_TYPE[self.logical_type]

    def to_dict(self) -> dict[str, object]:
        out: dict[str, object] = {"logical_type": self.logical_type}
        if self.max_length is not None:
            out["max_length"] = self.max_length
        if self.precision is not None:
            out["precision"] = self.precision
        if self.scale is not None:
            out["scale"] = self.scale
        return out


def is_widening(old: TypeSpec, new: TypeSpec) -> bool:
    """True when ``new`` can hold every value ``old`` could, and is not identical."""
    if old.logical_type == new.logical_type:
        if old.logical_type == STRING:
            if old.max_length is None:
                return False  # already unbounded
            return new.max_length is None or new.max_length > old.max_length
        if old.logical_type == DECIMAL:
            old_p, old_s = old.precision or 38, old.scale or 0
            new_p, new_s = new.precision or 38, new.scale or 0
            grew = (new_p, new_s) != (old_p, old_s)
            # Integral digits must not shrink either.
            keeps_integral = (new_p - new_s) >= (old_p - old_s)
            return grew and new_p >= old_p and new_s >= old_s and keeps_integral
        return False
    return new.logical_type in WIDENING[old.logical_type]


def is_narrowing(old: TypeSpec, new: TypeSpec) -> bool:
    """True when the change is representable but can drop information."""
    if old.logical_type == new.logical_type:
        if old.logical_type == STRING:
            return (
                old.max_length is None
                and new.max_length is not None
                or (
                    old.max_length is not None
                    and new.max_length is not None
                    and new.max_length < old.max_length
                )
            )
        if old.logical_type == DECIMAL:
            old_p, old_s = old.precision or 38, old.scale or 0
            new_p, new_s = new.precision or 38, new.scale or 0
            return new_p < old_p or new_s < old_s
        return False
    return old.logical_type in WIDENING[new.logical_type]


# Fraction of non null values that may fail to fit the dominant type before the column
# is reclassified. Real extracts always carry a few junk cells; without this tolerance a
# single "n/a" in a million row amount column reads as "this column became free text",
# which would quarantine the entire batch instead of the eight bad rows.
DEFAULT_TOLERANCE = 0.01


def infer_type(series: pd.Series, tolerance: float = DEFAULT_TOLERANCE) -> TypeSpec:
    """Infer a TypeSpec from an observed pandas Series.

    Inference is majority based, not unanimous. A column counts as numeric when at least
    ``1 - tolerance`` of its non null values parse as numbers; the stragglers become row
    level ``type_cast`` rejects in ``validate.py`` rather than a whole column verdict.

    Integers report as int32 only when the tolerated range fits in signed 32 bits,
    otherwise int64. That is the mechanism behind the widening batch in the demo feed.
    """
    non_null = series.dropna()
    if len(non_null) == 0:
        return TypeSpec(STRING)
    threshold = 1.0 - tolerance

    if pd.api.types.is_bool_dtype(series.dtype):
        return TypeSpec(BOOLEAN)
    if pd.api.types.is_datetime64_any_dtype(series.dtype):
        return TypeSpec(TIMESTAMP)

    if pd.api.types.is_integer_dtype(series.dtype):
        return _int_spec(non_null, tolerance)
    if pd.api.types.is_float_dtype(series.dtype):
        return _numeric_spec(non_null, tolerance, threshold)

    text = non_null.astype("string")
    lowered = text.str.lower()
    if lowered.isin(["true", "false"]).mean() >= threshold:
        return TypeSpec(BOOLEAN)

    numeric = pd.to_numeric(text, errors="coerce")
    if numeric.notna().mean() >= threshold:
        return _numeric_spec(numeric.dropna(), tolerance, threshold)

    parsed = pd.to_datetime(text, errors="coerce", format="ISO8601")
    if parsed.notna().mean() >= threshold:
        if (text.str.len() == 10).mean() >= threshold:
            return TypeSpec(DATE)
        return TypeSpec(TIMESTAMP)

    # Quantile rather than max, for the same reason: one 400 character error message
    # pasted into a status column should not redefine the column as VARCHAR(400).
    lengths = text.str.len()
    return TypeSpec(STRING, max_length=max(1, int(lengths.quantile(threshold))))


def _numeric_spec(values: pd.Series, tolerance: float, threshold: float) -> TypeSpec:
    whole = (values == values.round()).mean() >= threshold
    if whole and values.abs().max() < 2**53:
        return _int_spec(values.round().astype("int64"), tolerance)
    return TypeSpec(FLOAT64)


def _int_spec(values: pd.Series, tolerance: float) -> TypeSpec:
    lo = int(values.quantile(tolerance / 2))
    hi = int(values.quantile(1 - tolerance / 2))
    if -(2**31) <= lo and hi <= 2**31 - 1:
        return TypeSpec(INT32)
    return TypeSpec(INT64)
