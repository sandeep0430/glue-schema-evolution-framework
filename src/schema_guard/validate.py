"""Row level rule evaluation: split a batch into rows that land and rows that quarantine.

The classifier works on the shape of the batch. This module works on its contents, which
is a different failure surface: a batch can match the contract perfectly and still contain
a null in a NOT NULL column, a duplicated primary key, or an amount with more decimal
places than the declared scale.

Every rule is vectorised. Rules are evaluated over the whole frame with boolean masks
rather than per row, because the benchmark runs at one million rows and a Python loop
there costs minutes instead of seconds.

Each failing row carries the rule id that rejected it, which is what makes the quarantine
queue triageable: "not_null:customer_id" is actionable, "row failed validation" is not.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from .contracts import Contract
from .types import (
    BOOLEAN,
    DATE,
    DECIMAL,
    FLOAT64,
    INT32,
    INT64,
    STRING,
    TIMESTAMP,
)

RULE_NOT_NULL = "not_null"
RULE_TYPE_CAST = "type_cast"
RULE_MAX_LENGTH = "max_length"
RULE_NUMERIC_SCALE = "numeric_scale"
RULE_PRIMARY_KEY_NULL = "primary_key_null"
RULE_PRIMARY_KEY_DUPLICATE = "primary_key_duplicate"
RULE_MISSING_COLUMN = "missing_column"

INT_LIMITS = {INT32: (-(2**31), 2**31 - 1), INT64: (-(2**63), 2**63 - 1)}


@dataclass
class ValidationResult:
    """Clean rows ready to land, plus the rows that failed and why."""

    clean: pd.DataFrame
    rejected: pd.DataFrame  # original columns plus _rule and _rule_detail
    rule_counts: dict[str, int]
    # Positional boolean over the input rows: True where the row passed every rule.
    # Replay needs this to map results back to quarantine ids, which the reset indexes
    # on ``clean`` and ``rejected`` cannot do.
    ok_mask: np.ndarray

    @property
    def clean_rows(self) -> int:
        return len(self.clean)

    @property
    def rejected_rows(self) -> int:
        return len(self.rejected)


def validate_batch(contract: Contract, batch: pd.DataFrame) -> ValidationResult:
    """Apply every contract rule to ``batch`` and split it into clean and rejected."""
    frame = batch.reset_index(drop=True)
    n = len(frame)
    # reason[i] holds the first rule that rejected row i. First wins so a row appears once
    # in the quarantine queue with the most fundamental reason, not five times.
    reason = np.full(n, "", dtype=object)
    detail = np.full(n, "", dtype=object)
    casted: dict[str, pd.Series] = {}

    def reject(mask: np.ndarray, rule: str, note: str) -> None:
        fresh = mask & (reason == "")
        reason[fresh] = rule
        detail[fresh] = note

    for field in contract.fields:
        name = field.name
        if name not in frame.columns:
            if not field.nullable:
                reject(
                    np.ones(n, dtype=bool),
                    f"{RULE_MISSING_COLUMN}:{name}",
                    f"required column {name} absent from batch",
                )
            continue

        column = frame[name]
        null_mask = column.isna().to_numpy()

        if not field.nullable:
            reject(null_mask, f"{RULE_NOT_NULL}:{name}", f"{name} is declared not null")

        values, bad_cast, note = _cast(column, field.type.logical_type)
        casted[name] = values
        if bad_cast.any():
            reject(bad_cast, f"{RULE_TYPE_CAST}:{name}", note)

        if field.type.logical_type == STRING and field.type.max_length:
            too_long = (
                values.astype("string").str.len().fillna(0) > field.type.max_length
            ).to_numpy()
            reject(
                too_long,
                f"{RULE_MAX_LENGTH}:{name}",
                f"value longer than declared VARCHAR({field.type.max_length})",
            )

        if field.type.logical_type == DECIMAL and field.type.scale is not None:
            scale = field.type.scale
            numeric = pd.to_numeric(values, errors="coerce")
            scaled = numeric * (10**scale)
            over = ((scaled - scaled.round()).abs() > 1e-6).fillna(False).to_numpy()
            reject(
                over,
                f"{RULE_NUMERIC_SCALE}:{name}",
                f"more decimal places than the declared scale of {scale}",
            )
            if field.type.precision is not None:
                limit = 10 ** (field.type.precision - scale)
                over_precision = (numeric.abs() >= limit).fillna(False).to_numpy()
                reject(
                    over_precision,
                    f"{RULE_NUMERIC_SCALE}:{name}",
                    f"magnitude exceeds DECIMAL({field.type.precision},{scale})",
                )

    if contract.primary_key:
        present = [k for k in contract.primary_key if k in frame.columns]
        if present:
            key_frame = frame[present]
            reject(
                key_frame.isna().any(axis=1).to_numpy(),
                f"{RULE_PRIMARY_KEY_NULL}:{'+'.join(present)}",
                "primary key column is null",
            )
            dupes = key_frame.duplicated(keep="first").to_numpy()
            reject(
                dupes,
                f"{RULE_PRIMARY_KEY_DUPLICATE}:{'+'.join(present)}",
                "primary key already seen earlier in this batch",
            )

    ok = reason == ""
    clean = frame.loc[ok].copy()
    integer_columns = {f.name for f in contract.fields if f.type.logical_type in (INT32, INT64)}
    for name, values in casted.items():
        column_values = values.loc[ok].to_numpy()
        clean[name] = column_values
        if name in integer_columns:
            # to_numeric produces float64 so that unparseable values can become NaN and
            # be counted. Once the failures are removed, restore the declared integer
            # type or the landing table stores 42.0 where the contract promised 42.
            clean[name] = clean[name].astype("Int64")

    rejected = frame.loc[~ok].copy()
    rejected["_rule"] = reason[~ok]
    rejected["_rule_detail"] = detail[~ok]

    counts: dict[str, int] = {}
    for rule in reason[~ok]:
        counts[rule] = counts.get(rule, 0) + 1

    return ValidationResult(
        clean=clean.reset_index(drop=True),
        rejected=rejected.reset_index(drop=True),
        rule_counts=dict(sorted(counts.items())),
        ok_mask=ok,
    )


def _cast(column: pd.Series, logical_type: str) -> tuple[pd.Series, np.ndarray, str]:
    """Cast a column to its contract type. Returns (values, failure mask, note)."""
    was_null = column.isna().to_numpy()

    if logical_type in (INT32, INT64):
        numeric = pd.to_numeric(column, errors="coerce")
        bad = numeric.isna().to_numpy() & ~was_null
        whole = numeric.notna() & (numeric != numeric.round())
        lo, hi = INT_LIMITS[logical_type]
        out_of_range = numeric.notna() & ((numeric < lo) | (numeric > hi))
        bad = bad | whole.to_numpy() | out_of_range.to_numpy()
        return numeric, bad, f"value is not a whole number representable as {logical_type}"

    if logical_type in (FLOAT64, DECIMAL):
        numeric = pd.to_numeric(column, errors="coerce")
        bad = numeric.isna().to_numpy() & ~was_null
        return numeric, bad, "value is not numeric"

    if logical_type == BOOLEAN:
        text = column.astype("string").str.lower()
        mapped = text.map({"true": True, "false": False, "1": True, "0": False})
        bad = mapped.isna().to_numpy() & ~was_null
        return mapped.astype("boolean"), bad, "value is not a recognised boolean"

    if logical_type in (DATE, TIMESTAMP):
        parsed = pd.to_datetime(column, errors="coerce", format="mixed")
        bad = parsed.isna().to_numpy() & ~was_null
        return parsed, bad, "value is not a parseable date or timestamp"

    return column.astype("string"), np.zeros(len(column), dtype=bool), ""
