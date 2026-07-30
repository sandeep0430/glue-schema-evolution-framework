"""DuckDB landing zone modelling a Snowflake landing schema.

DuckDB is the runtime here because the whole point is that a reviewer can clone the repo
and run it with no account. The schema, the table shapes and the merge semantics are the
ones a Snowflake landing zone would use, and the equivalent Snowflake DDL is emitted from
the same contract by ``ddl.py``.

Two properties this module guarantees:

* Landing is idempotent. A batch that lands twice produces the same table, because rows
  are merged on the contract primary key rather than appended. Replay depends on this.
* Evolution only adds. ``evolve_table`` issues ADD COLUMN, never DROP COLUMN. A field
  removed from a contract keeps its physical column, so a report reading history under an
  older contract version still resolves.
"""

from __future__ import annotations

from pathlib import Path

import duckdb
import pandas as pd

from .contracts import Contract
from .ddl import build_add_column, build_create_table, build_quarantine_table
from .logging_setup import get_logger
from .transforms import AUDIT_COLUMNS

log = get_logger("sink")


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

    def ensure_table(self, contract: Contract) -> None:
        """Create the landing table if absent, otherwise add any new contract columns."""
        if not self.table_exists(contract.dataset):
            self.connection.execute(build_create_table(contract, self.schema))
            log.info(
                "created landing table",
                extra={"context": {"table": f"{self.schema}.{contract.dataset}"}},
            )
            return
        self.evolve_table(contract)

    def evolve_table(self, contract: Contract) -> list[str]:
        """Add columns present in the contract but not yet in the table. Returns names."""
        existing = set(self.columns(contract.dataset))
        added: list[str] = []
        for f in contract.fields:
            if f.name in existing:
                continue
            self.connection.execute(build_add_column(contract, self.schema, f.name))
            added.append(f.name)
        if added:
            log.info(
                "evolved landing table",
                extra={"context": {"table": contract.dataset, "added_columns": added}},
            )
        return added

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
