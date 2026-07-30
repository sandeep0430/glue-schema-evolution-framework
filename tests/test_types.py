"""The logical type lattice and the tolerant type inference built on it."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from schema_guard.types import (
    BOOLEAN,
    DATE,
    DECIMAL,
    FLOAT64,
    INT32,
    INT64,
    STRING,
    TIMESTAMP,
    TypeSpec,
    infer_type,
    is_narrowing,
    is_widening,
)


def test_int32_widens_to_int64_but_not_the_other_way():
    assert is_widening(TypeSpec(INT32), TypeSpec(INT64))
    assert not is_widening(TypeSpec(INT64), TypeSpec(INT32))
    assert is_narrowing(TypeSpec(INT64), TypeSpec(INT32))


def test_int64_does_not_widen_to_float64():
    """Values above 2^53 lose precision in a float64, so this promotion is refused."""
    assert not is_widening(TypeSpec(INT64), TypeSpec(FLOAT64))


def test_nothing_widens_to_string():
    """Casting a number to text is representable but breaks downstream aggregation."""
    for logical in (INT32, INT64, FLOAT64, DECIMAL, BOOLEAN, DATE, TIMESTAMP):
        assert not is_widening(TypeSpec(logical), TypeSpec(STRING))


def test_varchar_length_increase_is_widening():
    assert is_widening(TypeSpec(STRING, max_length=20), TypeSpec(STRING, max_length=64))
    assert is_narrowing(TypeSpec(STRING, max_length=64), TypeSpec(STRING, max_length=20))
    assert is_widening(TypeSpec(STRING, max_length=20), TypeSpec(STRING, max_length=None))


def test_decimal_scale_growth_is_widening_but_losing_integral_digits_is_not():
    assert is_widening(
        TypeSpec(DECIMAL, precision=10, scale=2), TypeSpec(DECIMAL, precision=12, scale=4)
    )
    # Same precision, more scale: two integral digits are lost, so this is not widening.
    assert not is_widening(
        TypeSpec(DECIMAL, precision=10, scale=2), TypeSpec(DECIMAL, precision=10, scale=4)
    )


def test_date_widens_to_timestamp():
    assert is_widening(TypeSpec(DATE), TypeSpec(TIMESTAMP))
    assert is_narrowing(TypeSpec(TIMESTAMP), TypeSpec(DATE))


def test_unknown_logical_type_is_rejected():
    with pytest.raises(ValueError, match="unknown logical_type"):
        TypeSpec("int128")


def test_sql_type_carries_bounds():
    assert TypeSpec(STRING, max_length=32).sql_type() == "VARCHAR(32)"
    assert TypeSpec(DECIMAL, precision=12, scale=2).sql_type() == "DECIMAL(12,2)"
    assert TypeSpec(STRING).sql_type() == "VARCHAR"


@pytest.mark.parametrize(
    ("values", "expected"),
    [
        (["1", "2", "3"], INT32),
        (["3000000000", "1"], INT64),
        (["1.5", "2.25"], FLOAT64),
        (["true", "FALSE"], BOOLEAN),
        (["2024-01-01", "2024-06-30"], DATE),
        (["2024-01-01T10:00:00", "2024-06-30T11:30:00"], TIMESTAMP),
        (["alpha", "beta"], STRING),
    ],
)
def test_infer_type_reads_the_dominant_type(values, expected):
    assert infer_type(pd.Series(values, dtype="string")).logical_type == expected


def test_infer_type_tolerates_a_small_fraction_of_junk():
    """A handful of bad cells must not redefine a numeric column as free text."""
    values = [str(i) for i in range(1000)] + ["n/a", "unknown"]
    assert infer_type(pd.Series(values, dtype="string")).logical_type == INT32


def test_infer_type_gives_up_when_junk_dominates():
    values = [str(i) for i in range(50)] + ["n/a"] * 50
    assert infer_type(pd.Series(values, dtype="string")).logical_type == STRING


def test_infer_type_of_an_all_null_column_is_string():
    assert infer_type(pd.Series([None, None], dtype="string")).logical_type == STRING


def test_infer_type_ignores_one_outlier_string_length():
    values = ["USD"] * 1000 + ["a" * 400]
    spec = infer_type(pd.Series(values, dtype="string"))
    assert spec.logical_type == STRING
    assert spec.max_length == 3


def test_infer_type_handles_native_numpy_dtypes():
    assert infer_type(pd.Series(np.arange(10, dtype="int64"))).logical_type == INT32
    assert infer_type(pd.Series([True, False])).logical_type == BOOLEAN
    assert (
        infer_type(pd.Series(pd.to_datetime(["2024-01-01", "2024-02-01"]))).logical_type
        == TIMESTAMP
    )
