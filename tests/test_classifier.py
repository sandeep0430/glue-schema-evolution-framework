"""Change classification and the compatibility policy decision table."""

from __future__ import annotations

import pandas as pd
import pytest

from schema_guard.classifier import (
    ADDITIVE_SAFE,
    BLOCK,
    EVOLVE,
    FIELD_DROPPED,
    NARROWING_BREAKING,
    SEMANTIC_DRIFT,
    TYPE_INCOMPATIBLE,
    WIDENING_SAFE,
    classify_batch,
    classify_contracts,
    compare_observed,
    evolve_contract,
)
from schema_guard.contracts import BACKWARD, FORWARD, FULL, NONE, Contract, FieldContract
from schema_guard.types import DECIMAL, INT32, INT64, STRING, TIMESTAMP, TypeSpec

from conftest import make_batch


def _by_column(result, column):
    matches = [c for c in result.changes if c.column == column]
    assert matches, f"no change reported for {column}, got {[c.column for c in result.changes]}"
    return matches[0]


# --------------------------------------------------------------------- batch path


def test_a_matching_batch_reports_no_changes(contract, settings):
    result = classify_batch(contract, make_batch(), settings)
    assert result.changes == ()
    assert result.is_breaking is False


def test_a_new_column_is_additive_safe_and_evolves(contract, settings):
    result = classify_batch(contract, make_batch(extra_column=True), settings)
    change = _by_column(result, "loyalty_tier")
    assert change.kind == ADDITIVE_SAFE
    assert change.action == EVOLVE
    assert result.is_breaking is False


def test_outgrowing_int32_is_widening_safe_under_backward(contract, settings):
    result = classify_batch(contract, make_batch(big_account_ids=True), settings)
    change = _by_column(result, "account_id")
    assert change.kind == WIDENING_SAFE
    assert change.previous_type == "INTEGER"
    assert change.observed_type == "BIGINT"
    assert change.action == EVOLVE


def test_widening_is_blocked_under_full(contract, settings):
    strict = Contract(
        dataset=contract.dataset,
        version=1,
        fields=contract.fields,
        primary_key=contract.primary_key,
        default_compatibility=FULL,
    )
    result = classify_batch(strict, make_batch(big_account_ids=True), settings)
    assert _by_column(result, "account_id").action == BLOCK
    assert result.is_breaking is True


def test_dropping_a_column_a_report_depends_on_is_blocked(contract, settings):
    result = classify_batch(contract, make_batch(drop_channel=True), settings)
    change = _by_column(result, "channel")
    assert change.kind == FIELD_DROPPED
    assert change.action == BLOCK
    assert "channel_mix" in change.reason
    assert change.detail["downstream_reports"] == ["channel_mix"]


def test_dropping_a_column_with_no_declared_consumers_evolves_under_backward(settings):
    contract = Contract(
        dataset="plain_ds",
        version=1,
        fields=(
            FieldContract("id", TypeSpec(INT32), nullable=False),
            FieldContract("note", TypeSpec(STRING, max_length=32)),
        ),
        primary_key=("id",),
        default_compatibility=BACKWARD,
    )
    batch = pd.DataFrame({"id": ["1", "2"]}, dtype="string")
    change = _by_column(classify_batch(contract, batch, settings), "note")
    assert change.kind == FIELD_DROPPED
    assert change.action == EVOLVE


def test_dropping_a_required_column_is_blocked_under_forward(settings):
    contract = Contract(
        dataset="forward_ds",
        version=1,
        fields=(
            FieldContract("id", TypeSpec(INT32), nullable=False),
            FieldContract("note", TypeSpec(STRING, max_length=32), nullable=False),
        ),
        primary_key=("id",),
        default_compatibility=FORWARD,
    )
    batch = pd.DataFrame({"id": ["1", "2"]}, dtype="string")
    assert _by_column(classify_batch(contract, batch, settings), "note").action == BLOCK


def test_a_numeric_column_arriving_as_text_is_type_incompatible(contract, settings):
    batch = make_batch()
    batch["amount_usd"] = "not_a_number"
    change = _by_column(classify_batch(contract, batch, settings), "amount_usd")
    assert change.kind == TYPE_INCOMPATIBLE
    assert change.action == BLOCK


def test_compatibility_none_records_the_change_without_blocking(settings):
    contract = Contract(
        dataset="loose_ds",
        version=1,
        fields=(
            FieldContract("id", TypeSpec(INT32), nullable=False),
            FieldContract("amount", TypeSpec(DECIMAL, precision=10, scale=2)),
        ),
        primary_key=("id",),
        default_compatibility=NONE,
    )
    batch = pd.DataFrame({"id": ["1", "2"], "amount": ["x", "y"]}, dtype="string")
    change = _by_column(classify_batch(contract, batch, settings), "amount")
    assert change.kind == TYPE_INCOMPATIBLE
    assert change.action == "accept"
    assert classify_batch(contract, batch, settings).is_breaking is False


def test_a_currency_switch_is_caught_as_semantic_drift(contract, settings):
    reference = make_batch(rows=1000, seed=1)
    current = make_batch(rows=1000, seed=2, amount_multiplier=100.0, start=1000)
    result = classify_batch(contract, current, settings, reference=reference)
    change = _by_column(result, "amount_usd")
    assert change.kind == SEMANTIC_DRIFT
    assert change.action == BLOCK
    assert change.drift.psi > 1.0
    assert change.detail["unit"] == "USD"


def test_a_steady_batch_does_not_drift(contract, settings):
    reference = make_batch(rows=1000, seed=3)
    current = make_batch(rows=1000, seed=4, start=1000)
    result = classify_batch(contract, current, settings, reference=reference)
    assert result.changes == ()


def test_a_monotonic_primary_key_is_never_reported_as_drift(contract, settings):
    """Surrogate keys always move. Testing them would fire on every batch."""
    reference = make_batch(rows=1000, seed=5, start=0)
    current = make_batch(rows=1000, seed=6, start=10_000_000)
    result = classify_batch(contract, current, settings, reference=reference)
    assert [c.column for c in result.changes] == []


def test_the_first_batch_has_nothing_to_drift_against(contract, settings):
    result = classify_batch(contract, make_batch(amount_multiplier=100.0), settings, None)
    assert not any(c.kind == SEMANTIC_DRIFT for c in result.changes)


def test_changes_are_ordered_worst_first(contract, settings):
    batch = make_batch(drop_channel=True, extra_column=True)
    result = classify_batch(contract, batch, settings)
    assert result.changes[0].action == BLOCK


def test_counts_cover_every_kind(contract, settings):
    counts = classify_batch(contract, make_batch(extra_column=True), settings).counts()
    assert counts[ADDITIVE_SAFE] == 1
    assert counts[SEMANTIC_DRIFT] == 0
    assert set(counts) == {
        ADDITIVE_SAFE,
        WIDENING_SAFE,
        NARROWING_BREAKING,
        TYPE_INCOMPATIBLE,
        FIELD_DROPPED,
        SEMANTIC_DRIFT,
    }


# ------------------------------------------------------------ observed comparison


@pytest.mark.parametrize(
    ("declared", "observed", "expected"),
    [
        (TypeSpec(INT64), TypeSpec(INT32), None),  # a quiet batch, not a narrowing
        (TypeSpec(INT32), TypeSpec(INT64), WIDENING_SAFE),
        (TypeSpec(DECIMAL, precision=12, scale=2), TypeSpec(INT32), None),
        (TypeSpec(STRING, max_length=8), TypeSpec(INT32), None),
        (TypeSpec(STRING, max_length=8), TypeSpec(STRING, max_length=32), WIDENING_SAFE),
        (TypeSpec(STRING, max_length=32), TypeSpec(STRING, max_length=8), None),
        (TypeSpec(TIMESTAMP), TypeSpec(STRING, max_length=40), TYPE_INCOMPATIBLE),
    ],
)
def test_compare_observed_asks_whether_the_declared_type_still_fits(declared, observed, expected):
    assert compare_observed(declared, observed) == expected


# ------------------------------------------------------------------ contract path


def test_shrinking_a_varchar_in_an_amendment_is_narrowing(contract):
    amended = contract.with_fields(
        tuple(
            FieldContract("currency", TypeSpec(STRING, max_length=2), nullable=False)
            if f.name == "currency"
            else f
            for f in contract.fields
        ),
        note="shrink currency",
    )
    result = classify_contracts(contract, amended)
    change = _by_column(result, "currency")
    assert change.kind == NARROWING_BREAKING
    assert change.action == BLOCK


def test_narrowing_is_tolerated_under_forward():
    old = Contract(
        dataset="fwd_ds",
        version=1,
        fields=(FieldContract("n", TypeSpec(INT64)),),
        default_compatibility=FORWARD,
    )
    new = old.with_fields((FieldContract("n", TypeSpec(INT32)),), note="shrink")
    assert _by_column(classify_contracts(old, new), "n").action == EVOLVE


def test_adding_a_field_in_an_amendment_is_additive(contract):
    amended = contract.with_fields(
        contract.fields + (FieldContract("region", TypeSpec(STRING, max_length=4)),),
        note="add region",
    )
    assert _by_column(classify_contracts(contract, amended), "region").kind == ADDITIVE_SAFE


# ---------------------------------------------------------------------- evolution


def test_evolve_applies_additions_and_promotions(contract, settings):
    batch = make_batch(big_account_ids=True, extra_column=True)
    result = classify_batch(contract, batch, settings)
    evolved = evolve_contract(contract, result)
    assert evolved.version == 2
    assert evolved.field("account_id").type.logical_type == INT64
    assert evolved.field("loyalty_tier") is not None
    assert evolved.field("loyalty_tier").nullable is True


def test_evolve_preserves_annotations_on_a_promoted_field(contract, settings):
    batch = make_batch(big_account_ids=True)
    evolved = evolve_contract(contract, classify_batch(contract, batch, settings))
    assert evolved.field("account_id").drift_check is False
    assert evolved.field("account_id").nullable is False


def test_evolve_is_a_no_op_when_nothing_evolves(contract, settings):
    result = classify_batch(contract, make_batch(), settings)
    assert evolve_contract(contract, result) is contract
