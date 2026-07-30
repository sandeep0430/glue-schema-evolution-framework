"""End to end: register, ingest the evolving story, quarantine, amend, replay."""

from __future__ import annotations

import json

import pytest
import yaml

from schema_guard.contracts import ContractError, ContractRegistry, FieldContract
from schema_guard.pipeline import (
    STATUS_BLOCKED,
    STATUS_LANDED,
    contract_from_batch,
    ingest_batch,
    last_accepted_batch,
    load_spec,
    reference_frame,
    register_dataset,
    replay_quarantine,
)
from schema_guard.quarantine import STATUS_OPEN, QuarantineStore
from schema_guard.types import INT64, STRING, TypeSpec

from conftest import make_batch

SPEC = {
    "dataset": "orders_raw",
    "description": "test feed",
    "primary_key": ["order_id"],
    "default_compatibility": "BACKWARD",
    "fields": {
        "order_id": {"logical_type": "int64", "nullable": False, "drift_check": False},
        "account_id": {"logical_type": "int32", "nullable": False, "drift_check": False},
        "amount_usd": {
            "logical_type": "decimal",
            "precision": 12,
            "scale": 2,
            "nullable": False,
            "unit": "USD",
            "downstream_reports": ["revenue_daily"],
        },
        "currency": {"logical_type": "string", "max_length": 3, "nullable": False},
        "channel": {
            "logical_type": "string",
            "max_length": 16,
            "downstream_reports": ["channel_mix"],
        },
        "booked_at": {"logical_type": "timestamp", "drift_check": False},
        "is_refund": {"logical_type": "boolean"},
    },
}


@pytest.fixture
def spec_path(tmp_path):
    path = tmp_path / "orders_raw.yaml"
    path.write_text(yaml.safe_dump(SPEC))
    return path


@pytest.fixture
def registered(settings, spec_path):
    return register_dataset(settings, spec_path, make_batch(rows=400))


# ----------------------------------------------------------------------- register


def test_registration_applies_spec_annotations_over_inference(settings, spec_path):
    contract = register_dataset(settings, spec_path, make_batch(rows=400))
    assert contract.version == 1
    assert contract.primary_key == ("order_id",)
    assert contract.field("amount_usd").type.sql_type() == "DECIMAL(12,2)"
    assert contract.field("amount_usd").downstream_reports == ("revenue_daily",)
    assert contract.field("currency").nullable is False


def test_columns_not_named_in_the_spec_get_inferred_types(settings, spec_path):
    contract = register_dataset(settings, spec_path, make_batch(rows=400, extra_column=True))
    assert contract.field("loyalty_tier").type.logical_type == STRING


def test_registering_twice_without_overwrite_is_refused(settings, spec_path, registered):
    with pytest.raises(ContractError, match="already has contract versions"):
        register_dataset(settings, spec_path, make_batch(rows=100))


def test_a_spec_field_with_no_type_and_no_data_is_an_error(settings, tmp_path):
    spec = dict(SPEC)
    spec["fields"] = dict(SPEC["fields"], mystery={"nullable": False})
    with pytest.raises(ContractError, match="cannot be determined"):
        contract_from_batch(make_batch(rows=10), spec)


def test_a_spec_without_a_dataset_key_is_rejected(tmp_path):
    path = tmp_path / "bad.yaml"
    path.write_text(json.dumps({"fields": {}}))
    with pytest.raises(ContractError, match="must be a mapping"):
        load_spec(path)


# ------------------------------------------------------------------------- ingest


def test_a_clean_batch_lands_every_row(settings, zone, registered):
    result = ingest_batch(settings, zone, "orders_raw", make_batch(rows=300), "orders_raw-b001")
    assert result.status == STATUS_LANDED
    assert result.rows_landed == 300
    assert result.rows_quarantined == 0
    assert zone.row_count("orders_raw") == 300
    assert result.check_overhead_pct > 0


def test_bad_rows_are_quarantined_while_the_rest_land(settings, zone, registered):
    batch = make_batch(rows=100)
    batch.loc[5, "currency"] = None
    batch.loc[9, "amount_usd"] = "nope"
    result = ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001")
    assert result.rows_landed == 98
    assert result.rows_quarantined == 2
    assert set(result.rule_counts) == {"not_null:currency", "type_cast:amount_usd"}
    assert QuarantineStore(zone).count("orders_raw", STATUS_OPEN) == 2


def test_an_added_column_evolves_the_contract_and_the_table(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=300), "orders_raw-b001")
    result = ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=300, seed=2, start=300, extra_column=True),
        "orders_raw-b002",
    )
    assert result.contract_version_out == 2
    assert "loyalty_tier" in zone.columns("orders_raw")
    assert ContractRegistry(settings.contract_dir).versions("orders_raw") == [1, 2]


def test_a_widened_key_space_evolves_and_still_lands(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=300), "orders_raw-b001")
    result = ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=300, seed=3, start=300, big_account_ids=True),
        "orders_raw-b002",
    )
    assert result.status == STATUS_LANDED
    assert result.rows_landed == 300
    assert zone.column_types("orders_raw")["account_id"] == "BIGINT"


def test_dropping_a_reported_column_blocks_the_whole_batch(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=300), "orders_raw-b001")
    result = ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=300, seed=4, start=300, drop_channel=True),
        "orders_raw-b002",
    )
    assert result.status == STATUS_BLOCKED
    assert result.rows_landed == 0
    assert result.rows_quarantined == 300
    assert zone.row_count("orders_raw") == 300  # the earlier batch is untouched
    assert ContractRegistry(settings.contract_dir).versions("orders_raw") == [1]


def test_a_currency_unit_switch_blocks_the_batch(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=600), "orders_raw-b001")
    result = ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=600, seed=5, start=600, amount_multiplier=100.0),
        "orders_raw-b002",
    )
    assert result.status == STATUS_BLOCKED
    assert [c.kind for c in result.classification.breaking] == ["semantic_drift"]


def test_the_drift_reference_is_the_last_accepted_batch(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=400), "orders_raw-b001")
    assert last_accepted_batch(zone, "orders_raw") == "orders_raw-b001"
    ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=400, seed=6, start=400, amount_multiplier=100.0),
        "orders_raw-b002",
    )
    # The blocked batch must not become the reference for the next one.
    assert last_accepted_batch(zone, "orders_raw") == "orders_raw-b001"
    assert len(reference_frame(zone, "orders_raw")) == 400


def test_ingesting_the_same_batch_twice_lands_the_same_rows(settings, zone, registered):
    batch = make_batch(rows=250)
    ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001")
    ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001")
    assert zone.row_count("orders_raw") == 250


def test_skip_checks_bypasses_the_gate_for_the_benchmark_baseline(settings, zone, registered):
    batch = make_batch(rows=200, drop_channel=True)
    result = ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001", skip_checks=True)
    assert result.status == STATUS_LANDED
    assert result.check_ms == 0.0
    assert result.rows_landed == 200


def test_result_serialises_for_a_scheduler(settings, zone, registered):
    result = ingest_batch(settings, zone, "orders_raw", make_batch(rows=100), "orders_raw-b001")
    payload = result.to_dict()
    json.dumps(payload)
    assert payload["rows_landed"] == 100
    assert "check_overhead_pct" in payload
    assert payload["classification"]["dataset"] == "orders_raw"


# ------------------------------------------------------------------------- replay


def _block_then_replay(settings, zone):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=400), "orders_raw-b001")
    ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=400, seed=8, start=400, drop_channel=True),
        "orders_raw-b002",
    )


def test_replay_will_not_release_a_batch_hold_without_an_amendment(settings, zone, registered):
    _block_then_replay(settings, zone)
    result = replay_quarantine(settings, zone, "orders_raw")
    assert result.landed == 0
    assert result.held_pending_amendment == 400
    assert "orders_raw-b002" in result.still_blocked


def test_replay_releases_the_hold_once_the_contract_is_amended(settings, zone, registered):
    _block_then_replay(settings, zone)
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load("orders_raw")
    amended = contract.with_fields(
        tuple(
            FieldContract("channel", TypeSpec(STRING, max_length=16)) if f.name == "channel" else f
            for f in contract.fields
        ),
        note="channel_mix retired",
    )
    registry.save(amended)

    result = replay_quarantine(settings, zone, "orders_raw")
    assert result.held_pending_amendment == 0
    assert result.landed == 400
    assert zone.row_count("orders_raw") == 800


def test_replay_is_idempotent(settings, zone, registered):
    _block_then_replay(settings, zone)
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load("orders_raw")
    registry.save(
        contract.with_fields(
            tuple(
                FieldContract("channel", TypeSpec(STRING, max_length=16))
                if f.name == "channel"
                else f
                for f in contract.fields
            ),
            note="channel_mix retired",
        )
    )
    first = replay_quarantine(settings, zone, "orders_raw")
    second = replay_quarantine(settings, zone, "orders_raw")
    assert first.landed == 400
    assert second.landed == 0
    assert zone.row_count("orders_raw") == 800


def test_amending_one_column_does_not_release_a_hold_on_another(settings, zone, registered):
    """The bug this guards against released a currency drift hold on an unrelated edit."""
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=600), "orders_raw-b001")
    ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=600, seed=9, start=600, amount_multiplier=100.0),
        "orders_raw-b002",
    )
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load("orders_raw")
    registry.save(
        contract.with_fields(
            tuple(
                FieldContract("channel", TypeSpec(STRING, max_length=16))
                if f.name == "channel"
                else f
                for f in contract.fields
            ),
            note="unrelated edit",
        )
    )
    result = replay_quarantine(settings, zone, "orders_raw")
    assert result.held_pending_amendment == 600
    assert result.landed == 0


def test_replay_on_an_empty_queue_does_nothing(settings, zone, registered):
    result = replay_quarantine(settings, zone, "orders_raw")
    assert result.candidates == 0
    assert result.landed == 0


def test_replay_leaves_genuinely_bad_rows_in_the_queue(settings, zone, registered):
    batch = make_batch(rows=100)
    batch.loc[5, "currency"] = None
    ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001")
    result = replay_quarantine(settings, zone, "orders_raw")
    assert result.landed == 0
    assert result.still_failing == 1
    assert QuarantineStore(zone).count("orders_raw", STATUS_OPEN) == 1


def test_int64_primary_keys_survive_the_json_round_trip(settings, zone, registered):
    """Replay reconstructs rows from JSON, so a large key must not come back as a float."""
    batch = make_batch(rows=100, start=9_007_199_254_740_990)
    batch.loc[5, "currency"] = None
    ingest_batch(settings, zone, "orders_raw", batch, "orders_raw-b001")
    records = QuarantineStore(zone).open_records("orders_raw")
    payload = json.loads(records["raw_payload"].iloc[0])
    assert isinstance(payload["order_id"], str)
    assert int(payload["order_id"]) >= 9_007_199_254_740_990


def test_registry_history_records_every_evolution(settings, zone, registered):
    ingest_batch(settings, zone, "orders_raw", make_batch(rows=300), "orders_raw-b001")
    ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=300, seed=11, start=300, extra_column=True),
        "orders_raw-b002",
    )
    history = ContractRegistry(settings.contract_dir).history("orders_raw")
    assert [c.version for c in history] == [1, 2]
    assert history[1].evolved_from == 1
    assert history[1].evolution_note == "+loyalty_tier"
    assert history[1].field("order_id").type.logical_type == INT64


def test_re_registering_with_overwrite_discards_the_evolved_history(
    settings, zone, spec_path, registered
):
    """Running the demo twice must not stack v1 on top of last run's v12."""
    ingest_batch(
        settings,
        zone,
        "orders_raw",
        make_batch(rows=200, extra_column=True),
        "orders_raw-b001",
    )
    registry = ContractRegistry(settings.contract_dir)
    assert registry.versions("orders_raw") == [1, 2]

    register_dataset(settings, spec_path, make_batch(rows=200), overwrite=True)
    assert registry.versions("orders_raw") == [1]
    assert registry.load("orders_raw").field("loyalty_tier") is None


def test_reset_on_an_unregistered_dataset_removes_nothing(settings):
    assert ContractRegistry(settings.contract_dir).reset("never_seen") == 0
