"""The file backed contract registry and the contract document itself."""

from __future__ import annotations

import json

import pytest

from schema_guard.contracts import (
    BACKWARD,
    Contract,
    ContractError,
    ContractRegistry,
    FieldContract,
)
from schema_guard.types import INT32, INT64, STRING, TypeSpec


def test_round_trip_through_json_preserves_every_annotation(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    path = registry.save(contract)
    reloaded = registry.load("orders_raw")
    assert reloaded.to_dict() == contract.to_dict()
    assert reloaded.field("amount_usd").downstream_reports == ("revenue_daily",)
    assert reloaded.field("order_id").drift_check is False
    assert json.loads(path.read_text())["version"] == 1


def test_versions_are_immutable(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    registry.save(contract)
    with pytest.raises(ContractError, match="versions are immutable"):
        registry.save(contract)


def test_overwrite_is_explicit(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    registry.save(contract)
    registry.save(contract, overwrite=True)
    assert registry.versions("orders_raw") == [1]


def test_history_returns_every_version(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    registry.save(contract)
    registry.save(contract.with_fields(contract.fields[:-1], note="drop is_refund"))
    assert [c.version for c in registry.history("orders_raw")] == [1, 2]
    assert registry.load("orders_raw").version == 2
    assert registry.load("orders_raw", 1).version == 1


def test_loading_an_unregistered_dataset_is_an_error(tmp_path):
    with pytest.raises(ContractError, match="no contract registered"):
        ContractRegistry(tmp_path).load("nothing_here")


def test_loading_a_missing_version_is_an_error(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    registry.save(contract)
    with pytest.raises(ContractError, match="has no version 9"):
        registry.load("orders_raw", 9)


def test_corrupt_contract_file_is_reported_with_its_path(contract: Contract, tmp_path):
    registry = ContractRegistry(tmp_path)
    path = registry.save(contract)
    path.write_text("{not json")
    with pytest.raises(ContractError, match="not valid JSON"):
        registry.load("orders_raw")


def test_duplicate_field_names_are_rejected():
    with pytest.raises(ContractError, match="duplicate field names"):
        Contract(
            dataset="dupe_ds",
            version=1,
            fields=(
                FieldContract("a", TypeSpec(INT32)),
                FieldContract("a", TypeSpec(INT64)),
            ),
        )


def test_primary_key_must_reference_real_fields():
    with pytest.raises(ContractError, match="primary_key references unknown fields"):
        Contract(
            dataset="pk_ds",
            version=1,
            fields=(FieldContract("a", TypeSpec(INT32)),),
            primary_key=("b",),
        )


def test_invalid_dataset_name_is_rejected():
    with pytest.raises(ContractError, match="lower snake case"):
        Contract(dataset="Orders Raw", version=1, fields=())


def test_unknown_compatibility_mode_is_rejected():
    with pytest.raises(ContractError, match="not in"):
        FieldContract("a", TypeSpec(INT32), compatibility="SIDEWAYS")


def test_policy_falls_back_to_the_dataset_default(contract: Contract):
    assert contract.policy_for("currency") == BACKWARD
    assert contract.policy_for("column_that_does_not_exist") == BACKWARD


def test_field_level_policy_overrides_the_default():
    contract = Contract(
        dataset="mixed_ds",
        version=1,
        fields=(
            FieldContract("a", TypeSpec(STRING)),
            FieldContract("b", TypeSpec(STRING), compatibility="NONE"),
        ),
        default_compatibility="FULL",
    )
    assert contract.policy_for("a") == "FULL"
    assert contract.policy_for("b") == "NONE"


def test_with_fields_bumps_the_version_and_records_lineage(contract: Contract):
    evolved = contract.with_fields(contract.fields, note="no change")
    assert evolved.version == contract.version + 1
    assert evolved.evolved_from == contract.version
    assert evolved.evolution_note == "no change"
    assert contract.version == 1  # the original is untouched


def test_from_dict_rejects_a_document_missing_required_keys():
    with pytest.raises(ContractError, match="missing required key"):
        Contract.from_dict({"dataset": "x_ds", "version": 1})
