"""DuckDB landing zone modelling a Snowflake landing schema.

DuckDB is the runtime here because the whole point is that a reviewer can clone the repo
and run it with no account. The schema, the table shapes and the merge semantics are the
ones a Snowflake landing zone would use, and the equivalent Snowflake DDL is emitted from
the same contract by ``ddl.py``.

Two properties this module guarantees:

* Landing is idempotent. A batch that lands twice produces the same table, because rows
  are merged on the contract primary key rather than appended. Replay depends on this.
* Evolution never destroys. ``evolve_table`` issues ADD COLUMN for new fields and
  ALTER COLUMN for a widened type, and never DROP COLUMN. A field removed from a contract
  keeps its physical column, so a report reading history under an older contract version
  still resolves.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .contracts import Contract
from .ddl import (
    build_add_column,
    build_alter_type,
    build_create_table,
    build_quarantine_table,
)
from .logging_setup import get_logger
from .transforms import AUDIT_COLUMNS
from .types import (
    BOOLEAN,
    DATE,
    DECIMAL,
    FLOAT64,
    INT32,
    INT64,
    STRING,
    TIMESTAMP,
    TypeSpec,
    is_widening,
)

log = get_logger("sink")

# DuckDB reports column types through information_schema as plain strings. Mapping them
# back into the logical lattice is what lets evolve_table decide whether a contract type
# is a widening of what is physically there.
_DUCKDB_TO_LOGICAL = {
    "TINYINT": INT32,
    "SMALLINT": INT32,
    "INTEGER": INT32,
    "BIGINT": INT64,
    "HUGEINT": INT64,
    "FLOAT": FLOAT64,
    "DOUBLE": FLOAT64,
    "VARCHAR": STRING,
    "BOOLEAN": BOOLEAN,
    "DATE": DATE,
    "TIMESTAMP": TIMESTAMP,
}


def duckdb_type_to_spec(data_type: str) -> TypeSpec | None:
    """Parse a DuckDB information_schema data_type into a TypeSpec, or None if unknown."""
    upper = data_type.strip().upper()
    if upper.startswith("DECIMAL"):
        inner = upper[upper.find("(") + 1 : upper.find(")")]
        precision, _, scale = inner.partition(",")
        return TypeSpec(DECIMAL, precision=int(precision), scale=int(scale or 0))
    logical = _DUCKDB_TO_LOGICAL.get(upper)
    return None if logical is None else TypeSpec(logical)


class LandingZone:
    """Owns the DuckDB connection and every write into the landing schema."""

    def __init__(self, database: Path | str, schema: str = "LANDING") -> None:
        self.database = str(database)
        self.schema = schema
        if self.database != ":memory:":
            Path(self.database).parent.mkdir(parents=True, exist_ok=True)
        self.connection = duckdb.connect(self.database)
        self.connection.execute(f"CREATE SCHEMA IF NOT EXISTS {self.schema}")
        self.connection.execute(build_quarantine_table(self.schema))

    def close(self) -> None:
        self.connection.close()

    def __enter__(self) -> LandingZone:
        return self

    def __exit__(self, *exc: object) -> None:
        self.close()

    # ------------------------------------------------------------------ tables

    def table_exists(self, name: str) -> bool:
        rows = self.connection.execute(
            "SELECT 1 FROM information_schema.tables WHERE table_schema = ? AND table_name = ?",
            [self.schema, name],
        ).fetchall()
        return bool(rows)

    def columns(self, name: str) -> list[str]:
        rows = self.connection.execute(
            "SELECT column_name FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
            [self.schema, name],
        ).fetchall()
        return [r[0] for r in rows]

    def column_types(self, name: str) -> dict[str, str]:
        rows = self.connection.execute(
            "SELECT column_name, data_type FROM information_schema.columns "
            "WHERE table_schema = ? AND table_name = ? ORDER BY ordinal_position",
            [self.schema, name],
        ).fetchall()
        return {r[0]: r[1] for r in rows}

    def ensure_table(self, contract: Contract) -> None:
        """Create the landing table if absent, otherwise bring it up to the contract."""
        if not self.table_exists(contract.dataset):
            self.connection.execute(build_create_table(contract, self.schema))
            log.info(
                "created landing table",
                extra={"context": {"table": f"{self.schema}.{contract.dataset}"}},
            )
            return
        self.evolve_table(contract)

    def evolve_table(self, contract: Contract) -> dict[str, list[str]]:
        """Bring the physical table up to the contract: add columns, promote types.

        Both halves are needed. Adding the new columns alone was the first version of
        this method and it was wrong: when the classifier promoted account_id from
        INTEGER to BIGINT, the contract on disk said BIGINT while DuckDB still said
        INTEGER, and the next insert failed with an out of range conversion. A "widening
        is safe" guarantee that stops at the registry is not a guarantee.

        Promotion is gated on ``is_widening``, so this can never quietly narrow a column
        and truncate landed history. A narrowing must go through a contract amendment
        that a person approved.
        """
        physical = self.column_types(contract.dataset)
        added: list[str] = []
        promoted: list[str] = []
        for f in contract.fields:
            if f.name not in physical:
                self.connection.execute(build_add_column(contract, self.schema, f.name))
                added.append(f.name)
                continue
            current = duckdb_type_to_spec(physical[f.name])
            if current is not None and is_widening(current, f.type):
                self.connection.execute(build_alter_type(contract, self.schema, f.name))
                promoted.append(f"{f.name}:{current.sql_type()}->{f.type.sql_type()}")
        if added or promoted:
            log.info(
                "evolved landing table",
                extra={
                    "context": {
                        "table": contract.dataset,
                        "added_columns": added,
                        "promoted_columns": promoted,
                    }
                },
            )
        return {"added": added, "promoted": promoted}

    # ------------------------------------------------------------------ writes

    def merge(self, contract: Contract, frame: pd.DataFrame) -> int:
        """Delete then insert on the primary key. Returns the number of rows written.

        DuckDB has no MERGE, and a plain append would double count on replay, so this is
        the delete-then-insert form of an upsert wrapped in one transaction.
        """
        if frame.empty:
            return 0
        self.ensure_table(contract)
        table = f"{self.schema}.{contract.dataset}"
        target_columns = self.columns(contract.dataset)
        payload = frame.copy()
        for column in target_columns:
            if column not in payload.columns:
                payload[column] = None
        payload = payload[target_columns]

        self.connection.register("_incoming", payload)
        try:
            self.connection.execute("BEGIN TRANSACTION")
            if contract.primary_key:
                keys = " AND ".join(
                    f'{table}."{k}" = _incoming."{k}"' for k in contract.primary_key
                )
                self.connection.execute(
                    f"DELETE FROM {table} WHERE EXISTS (SELECT 1 FROM _incoming WHERE {keys})"
                )
            self.connection.execute(f"INSERT INTO {table} SELECT * FROM _incoming")
            self.connection.execute("COMMIT")
        except Exception:
            self.connection.execute("ROLLBACK")
            raise
        finally:
            self.connection.unregister("_incoming")
        return len(payload)

    def row_count(self, dataset: str) -> int:
        if not self.table_exists(dataset):
            return 0
        return int(
            self.connection.execute(f"SELECT COUNT(*) FROM {self.schema}.{dataset}").fetchone()[0]
        )

    def query(self, sql: str, params: list | None = None) -> pd.DataFrame:
        return self.connection.execute(sql, params or []).df()

    def sample(self, dataset: str, limit: int = 5) -> pd.DataFrame:
        if not self.table_exists(dataset):
            return pd.DataFrame()
        return self.query(f"SELECT * FROM {self.schema}.{dataset} LIMIT {int(limit)}")

    def audit_columns(self) -> tuple[str, ...]:
        return AUDIT_COLUMNS
