"""The Glue shaped transform layer: signature, purity and behaviour."""

from __future__ import annotations

import pandas as pd

from schema_guard.transforms import (
    AUDIT_COLUMNS,
    DEFAULT_TRANSFORMS,
    DynamicFrameLike,
    TransformContext,
    add_audit_columns,
    apply_transforms,
    drop_unreferenced_columns,
    normalize_column_names,
    trim_strings,
)


def _ctx() -> TransformContext:
    return TransformContext(
        job_name="test_job",
        batch_id="ds-b001",
        dataset="orders_raw",
        contract_version=3,
        args={"run_id": "abc123"},
    )


def test_dynamic_frame_like_mirrors_the_glue_surface():
    frame = pd.DataFrame({"a": [1, 2, 3]})
    dyf = DynamicFrameLike.fromDF(frame, "orders_raw")
    assert dyf.name == "orders_raw"
    assert dyf.count() == 3
    assert dyf.columns() == ["a"]
    assert dyf.toDF() is frame
    assert "a" in dyf.schema()


def test_column_names_are_normalised_to_lower_snake_case():
    frame = pd.DataFrame({"Customer ID": [1], "orderTotal": [2], "Ship-To Code": [3]})
    out = normalize_column_names(DynamicFrameLike.fromDF(frame, "x"), _ctx())
    assert out.columns() == ["customer_id", "order_total", "ship_to_code"]


def test_normalisation_is_skipped_when_nothing_changes():
    dyf = DynamicFrameLike.fromDF(pd.DataFrame({"customer_id": [1]}), "x")
    assert normalize_column_names(dyf, _ctx()) is dyf


def test_transforms_do_not_mutate_their_input():
    """A Glue job that mutates in place cannot be tested outside Glue."""
    frame = pd.DataFrame({"Customer ID": ["  a  "], "n": [1]})
    original = frame.copy(deep=True)
    dyf = DynamicFrameLike.fromDF(frame, "x")
    apply_transforms(dyf, _ctx(), DEFAULT_TRANSFORMS)
    pd.testing.assert_frame_equal(frame, original)


def test_whitespace_is_stripped_and_empty_strings_become_null():
    frame = pd.DataFrame({"code": ["  ab ", "", "cd"]})
    out = trim_strings(DynamicFrameLike.fromDF(frame, "x"), _ctx()).toDF()
    assert out["code"].tolist()[0] == "ab"
    assert pd.isna(out["code"].tolist()[1])


def test_trim_is_skipped_when_there_are_no_text_columns():
    dyf = DynamicFrameLike.fromDF(pd.DataFrame({"n": [1, 2]}), "x")
    assert trim_strings(dyf, _ctx()) is dyf


def test_reserved_underscore_columns_from_a_source_are_dropped():
    frame = pd.DataFrame({"a": [1], "_batch_id": ["spoofed"]})
    out = drop_unreferenced_columns(DynamicFrameLike.fromDF(frame, "x"), _ctx())
    assert out.columns() == ["a"]


def test_audit_columns_carry_batch_lineage():
    out = add_audit_columns(DynamicFrameLike.fromDF(pd.DataFrame({"a": [1]}), "x"), _ctx())
    frame = out.toDF()
    for column in AUDIT_COLUMNS:
        assert column in frame.columns
    assert frame["_batch_id"].iloc[0] == "ds-b001"
    assert frame["_contract_version"].iloc[0] == 3
    assert frame["_job_name"].iloc[0] == "test_job"


def test_transform_names_record_the_chain_that_produced_the_frame():
    frame = pd.DataFrame({"Customer ID": ["  a  "]})
    out = apply_transforms(DynamicFrameLike.fromDF(frame, "orders"), _ctx())
    assert out.name.startswith("orders.")


def test_context_arg_lookup_has_a_default():
    ctx = _ctx()
    assert ctx.arg("run_id") == "abc123"
    assert ctx.arg("missing", "fallback") == "fallback"
