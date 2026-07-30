"""The quarantine lane: rejected rows, the rule that rejected them, and idempotent replay.

Design constraints, in the order they mattered:

1. A quarantined row must be self describing. It carries the failing rule id, a human
   readable detail, the raw payload as JSON, the batch it came from and the contract
   version in force at the time. That is enough for someone who was not on the call to
   work out what happened.
2. Replay must be idempotent. The row id is ``sha256(dataset|rule|row_hash)`` where
   ``row_hash`` is a hash of the raw payload. Re-running the same failing batch writes no
   new quarantine rows, and replaying twice lands no duplicate rows because the sink
   merges on the primary key.
3. Two scopes exist. ``row`` scope is one bad record. ``batch`` scope is a whole batch
   held because a column level change was classified as breaking, which is how a dropped
   column or a currency switch is held back without pretending each individual row is at
   fault.
"""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from datetime import UTC, datetime

import pandas as pd

from .logging_setup import get_logger
from .sink import LandingZone

STATUS_OPEN = "open"
STATUS_REPLAYED = "replayed"
SCOPE_ROW = "row"
SCOPE_BATCH = "batch"

log = get_logger("quarantine")


@dataclass(frozen=True)
class QuarantineSummary:
    dataset: str
    batch_id: str
    written: int
    already_present: int

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "batch_id": self.batch_id,
            "written": self.written,
            "already_present": self.already_present,
        }


def row_hash(payload: str) -> str:
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


def quarantine_id(dataset: str, rule: str, payload_hash: str) -> str:
    """Deterministic id. Same dataset, same rule, same bytes means the same row.

    The batch id is deliberately excluded. Upstream re-sending an identical bad record in
    tomorrow's batch is the same defect, and a queue that grows a new entry every day for
    it is a queue nobody reads.
    """
    return hashlib.sha256(f"{dataset}|{rule}|{payload_hash}".encode()).hexdigest()


class QuarantineStore:
    """Reads and writes the quarantine table inside the DuckDB landing zone."""

    def __init__(self, zone: LandingZone) -> None:
        self.zone = zone
        self.table = f"{zone.schema}.quarantine"

    # ------------------------------------------------------------------- write

    def add_rows(
        self,
        dataset: str,
        batch_id: str,
        contract_version: int,
        rejected: pd.DataFrame,
        scope: str = SCOPE_ROW,
        rule_override: str | None = None,
        detail_override: str | None = None,
    ) -> QuarantineSummary:
        """Persist rejected rows. Returns how many were new versus already known."""
        if rejected.empty:
            return QuarantineSummary(dataset, batch_id, 0, 0)

        payload_columns = [c for c in rejected.columns if c not in ("_rule", "_rule_detail")]
        payloads = _json_rows(rejected[payload_columns])
        hashes = [row_hash(p) for p in payloads]

        if rule_override is not None:
            rules = [rule_override] * len(rejected)
            details = [detail_override or ""] * len(rejected)
        else:
            rules = rejected["_rule"].astype(str).tolist()
            details = rejected["_rule_detail"].astype(str).tolist()

        ids = [quarantine_id(dataset, r, h) for r, h in zip(rules, hashes, strict=True)]
        now = datetime.now(UTC).replace(tzinfo=None)

        staging = pd.DataFrame(
            {
                "quarantine_id": ids,
                "dataset": dataset,
                "batch_id": batch_id,
                "contract_version": contract_version,
                "rule": rules,
                "rule_detail": [d[:512] for d in details],
                "scope": scope,
                "row_hash": hashes,
                "raw_payload": payloads,
                "quarantined_at": now,
                "status": STATUS_OPEN,
                "resolved_at": None,
                "replay_batch_id": None,
            }
        )
        staging = staging.drop_duplicates(subset=["quarantine_id"], keep="first")

        before = self.count(dataset)
        self.zone.connection.register("_quarantine_staging", staging)
        try:
            self.zone.connection.execute(
                f"INSERT INTO {self.table} SELECT * FROM _quarantine_staging s "
                f"WHERE NOT EXISTS (SELECT 1 FROM {self.table} q "
                "WHERE q.quarantine_id = s.quarantine_id)"
            )
        finally:
            self.zone.connection.unregister("_quarantine_staging")
        written = self.count(dataset) - before

        log.warning(
            "rows quarantined",
            extra={
                "context": {
                    "dataset": dataset,
                    "batch_id": batch_id,
                    "scope": scope,
                    "candidates": len(staging),
                    "written": written,
                }
            },
        )
        return QuarantineSummary(dataset, batch_id, written, len(staging) - written)

    # -------------------------------------------------------------------- read

    def count(self, dataset: str | None = None, status: str | None = None) -> int:
        sql = f"SELECT COUNT(*) FROM {self.table} WHERE 1 = 1"
        params: list[object] = []
        if dataset:
            sql += " AND dataset = ?"
            params.append(dataset)
        if status:
            sql += " AND status = ?"
            params.append(status)
        return int(self.zone.connection.execute(sql, params).fetchone()[0])

    def list(
        self,
        dataset: str | None = None,
        status: str | None = STATUS_OPEN,
        batch_id: str | None = None,
        limit: int = 100,
    ) -> pd.DataFrame:
        sql = (
            "SELECT quarantine_id, dataset, batch_id, contract_version, rule, rule_detail, "
            f"scope, status, quarantined_at, raw_payload FROM {self.table} WHERE 1 = 1"
        )
        params: list[object] = []
        if dataset:
            sql += " AND dataset = ?"
            params.append(dataset)
        if status:
            sql += " AND status = ?"
            params.append(status)
        if batch_id:
            sql += " AND batch_id = ?"
            params.append(batch_id)
        sql += f" ORDER BY quarantined_at DESC, rule LIMIT {int(limit)}"
        return self.zone.query(sql, params)

    def rule_breakdown(self, dataset: str | None = None) -> pd.DataFrame:
        sql = f"SELECT dataset, rule, scope, status, COUNT(*) AS rows FROM {self.table} WHERE 1 = 1"
        params: list[object] = []
        if dataset:
            sql += " AND dataset = ?"
            params.append(dataset)
        sql += " GROUP BY 1, 2, 3, 4 ORDER BY rows DESC"
        return self.zone.query(sql, params)

    def open_records(self, dataset: str, batch_id: str | None = None) -> pd.DataFrame:
        """Open quarantine rows with their metadata and their raw payload, unparsed.

        The payload is deliberately left as JSON text. Parsing every open row into one
        dataframe unions the column sets across batches, which silently invents an all
        null column for a batch that genuinely did not send it. That turned a dropped
        column into a widened one during replay. Callers parse per batch instead, via
        ``payload_frame``.
        """
        sql = (
            "SELECT quarantine_id, scope, contract_version, batch_id, rule, raw_payload "
            f"FROM {self.table} WHERE dataset = ? AND status = ?"
        )
        params: list[object] = [dataset, STATUS_OPEN]
        if batch_id:
            sql += " AND batch_id = ?"
            params.append(batch_id)
        return self.zone.query(sql, params)

    def rescope(self, ids: list[str], scope: str) -> int:
        """Change the scope of quarantine rows.

        Used once a batch scoped hold has been adjudicated: the remaining rows are
        ordinary row level failures from then on, and re-classifying that leftover as if
        it were the whole batch would read a biased sample.
        """
        if not ids:
            return 0
        self.zone.connection.execute(
            f"UPDATE {self.table} SET scope = ? WHERE quarantine_id IN (SELECT UNNEST(?))",
            [scope, ids],
        )
        return len(ids)

    def mark_replayed(self, ids: list[str], replay_batch_id: str) -> int:
        if not ids:
            return 0
        now = datetime.now(UTC).replace(tzinfo=None)
        self.zone.connection.execute(
            f"UPDATE {self.table} SET status = ?, resolved_at = ?, replay_batch_id = ? "
            "WHERE quarantine_id IN (SELECT UNNEST(?)) AND status = ?",
            [STATUS_REPLAYED, now, replay_batch_id, ids, STATUS_OPEN],
        )
        return len(ids)


def payload_frame(records: pd.DataFrame) -> pd.DataFrame:
    """Rebuild a dataframe from the raw payloads of one homogeneous group of rows."""
    return pd.DataFrame.from_records([json.loads(p) for p in records["raw_payload"]])


def _json_rows(frame: pd.DataFrame) -> list[str]:
    """Serialise each row to a compact JSON object with stable key order.

    Stability matters: the row hash is taken over this string, and an unstable key order
    would make the same record hash differently on a replay and defeat idempotency.
    """
    columns = sorted(frame.columns)
    ordered = frame[columns]
    records = ordered.to_dict(orient="records")
    return [json.dumps(_clean(r), sort_keys=True, default=str) for r in records]


def _clean(record: dict) -> dict:
    out = {}
    for key, value in record.items():
        if value is None or (isinstance(value, float) and pd.isna(value)):
            out[key] = None
        elif value is pd.NA or value is pd.NaT:
            out[key] = None
        else:
            out[key] = value
    return out
