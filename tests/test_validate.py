"""Row level rules: what lands, what is rejected, and with which rule id."""

from __future__ import annotations

import pandas as pd
import pytest

from schema_guard.contracts import Contract, FieldContract
from schema_guard.types import BOOLEAN, DATE, DECIMAL, INT32, STRING, TypeSpec
from schema_guard.validate import validate_batch

from conftest import make_batch


def test_a_clean_batch_produces_no_rejects(contract):
    result = validate_batch(contract, make_batch(rows=200))
    assert result.rejected_rows == 0
    assert result.clean_rows == 200
    assert result.rule_counts == {}


def test_integer_columns_land_as_integers_not_floats(contract):
    clean = validate_batch(contract, make_batch(rows=50)).clean
    assert str(clean["order_id"].dtype) == "Int64"


def test_a_null_in_a_not_null_column_is_rejected(contract):
    batch = make_batch(rows=10)
    batch.loc[3, "currency"] = None
    result = validate_batch(contract, batch)
    assert result.rule_counts == {"not_null:currency": 1}
    assert result.rejected.loc[0, "_rule"] == "not_null:currency"


def test_an_unparseable_number_is_rejected_with_the_column_named(contract):
    batch = make_batch(rows=10)
    batch.loc[2, "amount_usd"] = "not_a_number"
    result = validate_batch(contract, batch)
    assert result.rule_counts == {"type_cast:amount_usd": 1}


def test_a_value_longer_than_the_declared_varchar_is_rejected(contract):
    batch = make_batch(rows=10)
    batch.loc[1, "currency"] = "DOLLARS"
    assert validate_batch(contract, batch).rule_counts == {"max_length:currency": 1}


def test_more_decimal_places_than_the_declared_scale_is_rejected(contract):
    batch = make_batch(rows=10)
    batch.loc[4, "amount_usd"] = "12.3456"
    assert validate_batch(contract, batch).rule_counts == {"numeric_scale:amount_usd": 1}


def test_a_magnitude_beyond_the_declared_precision_is_rejected(contract):
    batch = make_batch(rows=10)
    batch.loc[5, "amount_usd"] = "12345678901.00"
    assert validate_batch(contract, batch).rule_counts == {"numeric_scale:amount_usd": 1}


def test_a_duplicated_primary_key_keeps_the_first_row_only(contract):
    batch = make_batch(rows=10)
    batch.loc[7, "order_id"] = batch.loc[0, "order_id"]
    result = validate_batch(contract, batch)
    assert result.rule_counts == {"primary_key_duplicate:order_id": 1}
    assert result.clean_rows == 9


def test_a_null_primary_key_is_rejected(contract):
    batch = make_batch(rows=10)
    batch.loc[6, "order_id"] = None
    counts = validate_batch(contract, batch).rule_counts
    assert counts["not_null:order_id"] == 1


def test_a_missing_required_column_rejects_the_whole_batch(contract):
    batch = make_batch(rows=10).drop(columns=["currency"])
    result = validate_batch(contract, batch)
    assert result.rule_counts == {"missing_column:currency": 10}
    assert result.clean_rows == 0


def test_a_missing_optional_column_is_tolerated(contract):
    result = validate_batch(contract, make_batch(rows=10, drop_channel=True))
    assert result.rejected_rows == 0


def test_a_row_is_reported_once_with_its_first_rule(contract):
    """A row that trips three rules must appear once, not three times."""
    batch = make_batch(rows=10)
    batch.loc[2, "currency"] = None
    batch.loc[2, "amount_usd"] = "nope"
    batch.loc[2, "order_id"] = None
    result = validate_batch(contract, batch)
    assert result.rejected_rows == 1
    assert sum(result.rule_counts.values()) == 1


def test_ok_mask_lines_up_with_the_input_rows(contract):
    batch = make_batch(rows=6)
    batch.loc[4, "currency"] = None
    result = validate_batch(contract, batch)
    assert list(result.ok_mask) == [True, True, True, True, False, True]


@pytest.mark.parametrize(
    ("value", "rejected"),
    [("true", False), ("FALSE", False), ("1", False), ("maybe", True), (None, False)],
)
def test_boolean_parsing(value, rejected):
    contract = Contract(
        dataset="bool_ds",
        version=1,
        fields=(FieldContract("flag", TypeSpec(BOOLEAN)),),
    )
    batch = pd.DataFrame({"flag": [value]}, dtype="string")
    assert bool(validate_batch(contract, batch).rejected_rows) is rejected


def test_date_parsing_rejects_only_the_unparseable_row():
    contract = Contract(
        dataset="date_ds",
        version=1,
        fields=(FieldContract("d", TypeSpec(DATE)),),
    )
    batch = pd.DataFrame({"d": ["2024-01-01", "not-a-date", None]}, dtype="string")
    result = validate_batch(contract, batch)
    assert result.rule_counts == {"type_cast:d": 1}
    assert result.clean_rows == 2


def test_an_integer_outside_int32_is_rejected_when_the_contract_says_int32():
    contract = Contract(
        dataset="range_ds",
        version=1,
        fields=(FieldContract("n", TypeSpec(INT32)),),
    )
    batch = pd.DataFrame({"n": ["1", "3000000000"]}, dtype="string")
    assert validate_batch(contract, batch).rule_counts == {"type_cast:n": 1}


def test_a_fractional_value_in_an_integer_column_is_rejected():
    contract = Contract(dataset="frac_ds", version=1, fields=(FieldContract("n", TypeSpec(INT32)),))
    batch = pd.DataFrame({"n": ["1", "1.5"]}, dtype="string")
    assert validate_batch(contract, batch).rule_counts == {"type_cast:n": 1}


def test_an_empty_batch_validates_to_nothing(contract):
    empty = make_batch(rows=0)
    result = validate_batch(contract, empty)
    assert result.clean_rows == 0
    assert result.rejected_rows == 0


def test_unbounded_string_columns_have_no_length_rule():
    contract = Contract(
        dataset="free_ds", version=1, fields=(FieldContract("t", TypeSpec(STRING)),)
    )
    batch = pd.DataFrame({"t": ["x" * 5000]}, dtype="string")
    assert validate_batch(contract, batch).rejected_rows == 0


def test_decimal_without_a_declared_scale_skips_the_scale_rule():
    contract = Contract(
        dataset="loose_dec_ds", version=1, fields=(FieldContract("a", TypeSpec(DECIMAL)),)
    )
    batch = pd.DataFrame({"a": ["1.23456789"]}, dtype="string")
    assert validate_batch(contract, batch).rejected_rows == 0
