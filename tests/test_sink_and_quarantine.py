"""The DuckDB landing zone and the quarantine store, including idempotency."""

from __future__ import annotations

import pandas as pd
import pytest

from schema_guard.contracts import Contract, FieldContract
from schema_guard.quarantine import (
    SCOPE_BATCH,
    SCOPE_ROW,
    STATUS_OPEN,
    STATUS_REPLAYED,
    QuarantineStore,
    payload_frame,
    quarantine_id,
    row_hash,
)
from schema_guard.sink import duckdb_type_to_spec
from schema_guard.types import DECIMAL, INT32, INT64, STRING, TIMESTAMP, TypeSpec
from schema_guard.validate import validate_batch

from conftest import make_batch


def _landed(contract: Contract, rows: int = 20, **kwargs) -> pd.DataFrame:
    frame = validate_batch(contract, make_batch(rows=rows, **kwargs)).clean
    frame["_batch_id"] = "b001"
    frame["_contract_version"] = contract.version
    frame["_ingested_at"] = pd.Timestamp("2025-03-01")
    frame["_job_name"] = "test"
    return frame


# ------------------------------------------------------------------- landing zone


def test_merge_is_idempotent(zone, contract):
    frame = _landed(contract)
    assert zone.merge(contract, frame) == 20
    assert zone.merge(contract, frame) == 20
    assert zone.row_count(contract.dataset) == 20


def test_merge_updates_rather_than_duplicating_on_the_primary_key(zone, contract):
    frame = _landed(contract, rows=5)
    zone.merge(contract, frame)
    changed = frame.copy()
    changed["currency"] = "EUR"
    zone.merge(contract, changed)
    assert zone.row_count(contract.dataset) == 5
    assert set(zone.sample(contract.dataset, 10)["currency"]) == {"EUR"}


def test_evolve_table_adds_a_new_column(zone, contract):
    zone.ensure_table(contract)
    evolved = contract.with_fields(
        contract.fields + (FieldContract("loyalty_tier", TypeSpec(STRING, max_length=8)),),
        note="add",
    )
    changed = zone.evolve_table(evolved)
    assert changed["added"] == ["loyalty_tier"]
    assert "loyalty_tier" in zone.columns(contract.dataset)


def test_evolve_table_promotes_a_widened_column(zone, contract):
    """The regression behind the fix commit: the contract widened, the table did not."""
    zone.ensure_table(contract)
    assert zone.column_types(contract.dataset)["account_id"] == "INTEGER"
    widened = contract.with_fields(
        tuple(
            FieldContract("account_id", TypeSpec(INT64), nullable=False)
            if f.name == "account_id"
            else f
            for f in contract.fields
        ),
        note="widen",
    )
    changed = zone.evolve_table(widened)
    assert changed["promoted"] == ["account_id:INTEGER->BIGINT"]
    assert zone.column_types(contract.dataset)["account_id"] == "BIGINT"

    frame = _landed(widened, rows=10, big_account_ids=True)
    assert zone.merge(widened, frame) == 10


def test_evolve_table_never_narrows(zone, contract):
    zone.ensure_table(contract)
    narrowed = contract.with_fields(
        tuple(
            FieldContract("order_id", TypeSpec(INT32), nullable=False)
            if f.name == "order_id"
            else f
            for f in contract.fields
        ),
        note="narrow",
    )
    assert zone.evolve_table(narrowed) == {"added": [], "promoted": []}
    assert zone.column_types(contract.dataset)["order_id"] == "BIGINT"


def test_merging_an_empty_frame_writes_nothing(zone, contract):
    assert zone.merge(contract, pd.DataFrame()) == 0


def test_row_count_of_an_absent_table_is_zero(zone):
    assert zone.row_count("never_created") == 0


def test_sample_of_an_absent_table_is_empty(zone):
    assert zone.sample("never_created").empty


@pytest.mark.parametrize(
    ("data_type", "expected"),
    [
        ("INTEGER", INT32),
        ("BIGINT", INT64),
        ("VARCHAR", STRING),
        ("TIMESTAMP", TIMESTAMP),
        ("DECIMAL(12,2)", DECIMAL),
    ],
)
def test_duckdb_types_map_back_into_the_lattice(data_type, expected):
    assert duckdb_type_to_spec(data_type).logical_type == expected


def test_an_unmapped_duckdb_type_is_reported_as_unknown():
    assert duckdb_type_to_spec("STRUCT(a INT)") is None


# --------------------------------------------------------------------- quarantine


def _rejected(contract: Contract) -> pd.DataFrame:
    batch = make_batch(rows=10)
    batch.loc[1, "currency"] = None
    batch.loc[3, "amount_usd"] = "nope"
    return validate_batch(contract, batch).rejected


def test_quarantine_ids_are_deterministic():
    payload = '{"a": 1}'
    first = quarantine_id("ds", "not_null:a", row_hash(payload))
    second = quarantine_id("ds", "not_null:a", row_hash(payload))
    assert first == second
    assert first != quarantine_id("ds", "type_cast:a", row_hash(payload))


def test_the_same_bad_row_arriving_twice_does_not_grow_the_queue(zone, contract):
    store = QuarantineStore(zone)
    rejected = _rejected(contract)
    first = store.add_rows(contract.dataset, "b001", 1, rejected)
    second = store.add_rows(contract.dataset, "b002", 1, rejected)
    assert first.written == 2
    assert second.written == 0
    assert second.already_present == 2
    assert store.count(contract.dataset) == 2


def test_quarantine_rows_carry_the_rule_and_the_payload(zone, contract):
    store = QuarantineStore(zone)
    store.add_rows(contract.dataset, "b001", 1, _rejected(contract))
    listed = store.list(contract.dataset)
    assert set(listed["rule"]) == {"not_null:currency", "type_cast:amount_usd"}
    assert all(payload.startswith("{") for payload in listed["raw_payload"])


def test_a_batch_scoped_hold_records_one_rule_for_every_row(zone, contract):
    store = QuarantineStore(zone)
    held = make_batch(rows=25, drop_channel=True)
    summary = store.add_rows(
        contract.dataset,
        "b007",
        3,
        held,
        scope=SCOPE_BATCH,
        rule_override="field_dropped:channel",
        detail_override="channel_mix depends on this column",
    )
    assert summary.written == 25
    listed = store.list(contract.dataset, limit=50)
    assert set(listed["scope"]) == {SCOPE_BATCH}
    assert set(listed["rule"]) == {"field_dropped:channel"}


def test_marking_replayed_moves_rows_out_of_the_open_queue(zone, contract):
    store = QuarantineStore(zone)
    store.add_rows(contract.dataset, "b001", 1, _rejected(contract))
    ids = store.list(contract.dataset)["quarantine_id"].tolist()
    store.mark_replayed(ids, "replay-1")
    assert store.count(contract.dataset, STATUS_OPEN) == 0
    assert store.count(contract.dataset, STATUS_REPLAYED) == 2


def test_rescope_moves_a_batch_hold_to_row_scope(zone, contract):
    store = QuarantineStore(zone)
    store.add_rows(
        contract.dataset,
        "b007",
        1,
        make_batch(rows=5),
        scope=SCOPE_BATCH,
        rule_override="field_dropped:channel",
    )
    ids = store.list(contract.dataset)["quarantine_id"].tolist()
    assert store.rescope(ids, SCOPE_ROW) == 5
    assert set(store.list(contract.dataset)["scope"]) == {SCOPE_ROW}


def test_payload_frame_rebuilds_the_original_columns(zone, contract):
    store = QuarantineStore(zone)
    store.add_rows(contract.dataset, "b001", 1, _rejected(contract))
    records = store.open_records(contract.dataset)
    rebuilt = payload_frame(records)
    assert set(rebuilt.columns) == set(make_batch(rows=1).columns)


def test_adding_no_rows_is_a_no_op(zone, contract):
    store = QuarantineStore(zone)
    summary = store.add_rows(contract.dataset, "b001", 1, pd.DataFrame())
    assert summary.written == 0
    assert store.open_records(contract.dataset).empty


def test_rule_breakdown_groups_by_rule_and_scope(zone, contract):
    store = QuarantineStore(zone)
    store.add_rows(contract.dataset, "b001", 1, _rejected(contract))
    breakdown = store.rule_breakdown(contract.dataset)
    assert set(breakdown.columns) == {"dataset", "rule", "scope", "status", "rows"}
    assert breakdown["rows"].sum() == 2


def test_row_hash_is_stable_under_key_order():
    assert row_hash('{"a": 1, "b": 2}') != row_hash('{"b": 2, "a": 1}')
    store_payloads = pd.DataFrame({"b": [2], "a": [1]})
    from schema_guard.quarantine import _json_rows

    assert _json_rows(store_payloads) == ['{"a": 1, "b": 2}']
