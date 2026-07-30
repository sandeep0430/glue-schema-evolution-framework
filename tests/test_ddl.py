"""DDL emission and the Snowflake transpile, asserted as valid parseable SQL.

Nothing here contacts Snowflake. sqlglot parses and renders; the assertion is that the
generated text is something a Snowflake parser accepts and that the types survive the
journey.
"""

from __future__ import annotations

import sqlglot
from sqlglot import exp

from schema_guard.contracts import Contract, FieldContract
from schema_guard.ddl import (
    TARGET_DIALECT,
    build_add_column,
    build_alter_type,
    build_create_table,
    build_quarantine_table,
    contract_ddl_script,
    is_valid,
    landing_table_name,
    to_target,
)
from schema_guard.types import INT64, STRING, TypeSpec


def _statements(script: str) -> list[str]:
    out = []
    for chunk in script.split(";"):
        body = "\n".join(
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ).strip()
        if body:
            out.append(body)
    return out


def test_snowflake_ddl_reparses_as_valid_snowflake(contract: Contract):
    script = contract_ddl_script(contract, "LANDING", TARGET_DIALECT)
    statements = _statements(script)
    assert len(statements) == 3
    for statement in statements:
        assert is_valid(statement, TARGET_DIALECT), statement


def test_snowflake_ddl_round_trips_without_losing_the_column_set(contract: Contract):
    sql = build_create_table(contract, "LANDING", TARGET_DIALECT)
    parsed = sqlglot.parse_one(sql, read=TARGET_DIALECT)
    columns = [c.name for c in parsed.find_all(exp.ColumnDef)]
    for field in contract.fields:
        assert field.name in columns
    assert "_batch_id" in columns
    assert "_contract_version" in columns


def test_varchar_length_survives_the_transpile(contract: Contract):
    sql = build_create_table(contract, "LANDING", TARGET_DIALECT)
    assert "VARCHAR(3)" in sql  # currency
    assert "VARCHAR(16)" in sql  # channel


def test_decimal_precision_and_scale_survive_the_transpile(contract: Contract):
    assert "DECIMAL(12, 2)" in build_create_table(contract, "LANDING", TARGET_DIALECT)


def test_duckdb_render_is_executable_by_duckdb(contract: Contract, zone):
    zone.connection.execute(build_create_table(contract, zone.schema))
    assert zone.table_exists(contract.dataset)


def test_not_null_is_carried_into_the_target(contract: Contract):
    sql = build_create_table(contract, "LANDING", TARGET_DIALECT)
    assert "NOT NULL" in sql


def test_primary_key_is_declared(contract: Contract):
    sql = build_create_table(contract, "LANDING", TARGET_DIALECT)
    assert 'PRIMARY KEY ("order_id")' in sql


def test_add_column_and_alter_type_render_in_both_dialects(contract: Contract):
    for dialect in ("duckdb", TARGET_DIALECT):
        add = build_add_column(contract, "LANDING", "channel", dialect)
        alter = build_alter_type(contract, "LANDING", "account_id", dialect)
        assert is_valid(add, dialect)
        assert is_valid(alter, dialect)


def test_referencing_a_column_that_is_not_in_the_contract_raises(contract: Contract):
    try:
        build_add_column(contract, "LANDING", "nope", TARGET_DIALECT)
    except ValueError as exc:
        assert "not in contract" in str(exc)
    else:  # pragma: no cover
        raise AssertionError("expected a ValueError")


def test_quarantine_table_is_valid_in_the_target_dialect():
    assert is_valid(build_quarantine_table("LANDING", TARGET_DIALECT), TARGET_DIALECT)


def test_is_valid_rejects_nonsense():
    assert is_valid("CREATE TABLE (((", TARGET_DIALECT) is False


def test_to_target_transpiles_a_single_statement():
    sql = to_target('CREATE TABLE t ("a" VARCHAR(9))')
    assert "VARCHAR(9)" in sql


def test_landing_table_name_is_schema_qualified(contract: Contract):
    assert landing_table_name(contract, "LANDING") == "LANDING.orders_raw"


def test_azure_sql_is_also_reachable_as_a_dialect_target():
    """sqlglot gives a second target for free; assert it parses rather than claiming more."""
    contract = Contract(
        dataset="tiny_ds",
        version=1,
        fields=(
            FieldContract("id", TypeSpec(INT64), nullable=False),
            FieldContract("name", TypeSpec(STRING, max_length=40)),
        ),
        primary_key=("id",),
    )
    sql = build_create_table(contract, "LANDING", "tsql")
    assert is_valid(sql, "tsql")
