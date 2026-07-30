"""Orchestration: register a contract, ingest a batch, replay quarantine.

The order of operations in ``ingest_batch`` is the design, so it is written out here
rather than left implicit in the code:

1. Transform. Column names normalised, whitespace stripped, reserved names removed. This
   happens before anything is judged, so "Customer ID" and "customer_id" are not reported
   as a dropped column plus a new one.
2. Classify. Compare the transformed batch against the registered contract, including the
   drift test against the last accepted batch. This is a schema level verdict.
3. Gate. If any classified change is BLOCK, the whole batch goes to quarantine with
   ``scope='batch'`` and the contract is left alone. Nothing lands. If not, evolve the
   contract to the next version when there is anything to evolve.
4. Validate. Row rules against the (possibly evolved) contract. Failures go to quarantine
   with ``scope='row'``, the rest continue.
5. Land. Merge the clean rows into DuckDB on the primary key.

Steps 2 and 4 are the cost of safety. Both are timed separately from the rest so the
benchmark can report contract checking as a percentage of total ingest time rather than
asserting it is cheap.
"""

from __future__ import annotations

import time
from dataclasses import asdict, dataclass, field
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .classifier import ClassificationResult, classify_batch, evolve_contract
from .config import Settings
from .contracts import NONE, Contract, ContractError, ContractRegistry, FieldContract
from .logging_setup import get_logger, run_id
from .quarantine import SCOPE_BATCH, SCOPE_ROW, QuarantineStore, payload_frame
from .sink import LandingZone
from .transforms import (
    DEFAULT_TRANSFORMS,
    LANDING_TRANSFORMS,
    DynamicFrameLike,
    TransformContext,
    apply_transforms,
)
from .types import STRING, TypeSpec, infer_type
from .validate import RULE_PRIMARY_KEY_DUPLICATE, validate_batch

log = get_logger("pipeline")

JOB_NAME = "schema_guard_ingest"

INGEST_LOG_DDL = """
CREATE TABLE IF NOT EXISTS {schema}.ingest_log (
  run_id VARCHAR NOT NULL,
  dataset VARCHAR NOT NULL,
  batch_id VARCHAR NOT NULL,
  contract_version_in INTEGER NOT NULL,
  contract_version_out INTEGER NOT NULL,
  rows_in BIGINT NOT NULL,
  rows_landed BIGINT NOT NULL,
  rows_quarantined BIGINT NOT NULL,
  breaking BOOLEAN NOT NULL,
  status VARCHAR NOT NULL,
  total_ms DOUBLE NOT NULL,
  check_ms DOUBLE NOT NULL,
  ingested_at TIMESTAMP NOT NULL
)
"""

STATUS_LANDED = "landed"
STATUS_BLOCKED = "blocked"


@dataclass
class IngestResult:
    """Everything one ingest produced, in a shape the CLI and the report both consume."""

    dataset: str
    batch_id: str
    rows_in: int
    rows_landed: int
    rows_quarantined: int
    contract_version_in: int
    contract_version_out: int
    status: str
    classification: ClassificationResult
    rule_counts: dict[str, int] = field(default_factory=dict)
    total_ms: float = 0.0
    classify_ms: float = 0.0
    validate_ms: float = 0.0
    transform_ms: float = 0.0
    land_ms: float = 0.0

    @property
    def check_ms(self) -> float:
        return self.classify_ms + self.validate_ms

    @property
    def check_overhead_pct(self) -> float:
        return 0.0 if self.total_ms == 0 else 100.0 * self.check_ms / self.total_ms

    @property
    def rows_per_second(self) -> float:
        return 0.0 if self.total_ms == 0 else self.rows_in / (self.total_ms / 1000.0)

    def to_dict(self) -> dict[str, object]:
        payload = {k: v for k, v in asdict(self).items() if k != "classification"}
        payload["classification"] = self.classification.to_dict()
        payload["check_ms"] = round(self.check_ms, 3)
        payload["check_overhead_pct"] = round(self.check_overhead_pct, 2)
        payload["rows_per_second"] = round(self.rows_per_second, 1)
        return payload


# --------------------------------------------------------------------------- register


def load_spec(spec_path: Path) -> dict:
    raw = yaml.safe_load(Path(spec_path).read_text())
    if not isinstance(raw, dict) or "dataset" not in raw:
        raise ContractError(f"spec {spec_path} must be a mapping with a 'dataset' key")
    return raw


def contract_from_batch(batch: pd.DataFrame, spec: dict) -> Contract:
    """Build contract v1 by inferring types from a batch and applying spec annotations.

    Inference alone cannot produce a usable contract: a sample tells you that a column
    holds three character strings, not that it is a currency code that must never be
    null. The spec supplies intent, the batch supplies types for anything the spec did
    not pin down.
    """
    annotations: dict[str, dict] = spec.get("fields", {}) or {}
    declared = list(annotations)
    observed = [c for c in batch.columns if not c.startswith("_")]
    ordered = declared + [c for c in observed if c not in declared]

    fields: list[FieldContract] = []
    for name in ordered:
        note = annotations.get(name, {}) or {}
        if "logical_type" in note:
            spec_type = TypeSpec(
                logical_type=note["logical_type"],
                max_length=note.get("max_length"),
                precision=note.get("precision"),
                scale=note.get("scale"),
            )
        elif name in batch.columns:
            spec_type = infer_type(batch[name])
        else:
            raise ContractError(
                f"field {name!r} is declared in the spec without a logical_type and is "
                "absent from the batch, so its type cannot be determined"
            )
        fields.append(
            FieldContract(
                name=name,
                type=spec_type,
                nullable=bool(note.get("nullable", True)),
                compatibility=note.get("compatibility"),
                description=str(note.get("description", "")).strip(),
                downstream_reports=tuple(note.get("downstream_reports", ())),
                unit=str(note.get("unit", "")),
                drift_check=bool(note.get("drift_check", True)),
            )
        )

    return Contract(
        dataset=spec["dataset"],
        version=1,
        fields=tuple(fields),
        primary_key=tuple(spec.get("primary_key", ())),
        default_compatibility=spec.get("default_compatibility", "BACKWARD"),
        description=str(spec.get("description", "")).strip(),
    )


def register_dataset(
    settings: Settings, spec_path: Path, batch: pd.DataFrame, overwrite: bool = False
) -> Contract:
    registry = ContractRegistry(settings.contract_dir)
    spec = load_spec(spec_path)
    contract = contract_from_batch(batch, spec)
    if registry.exists(contract.dataset):
        if not overwrite:
            raise ContractError(
                f"dataset {contract.dataset!r} already has contract versions "
                f"{registry.versions(contract.dataset)}. Pass --overwrite to start it "
                "again from v1."
            )
        removed = registry.reset(contract.dataset)
        log.warning(
            "discarded existing contract history before re-registering",
            extra={"context": {"dataset": contract.dataset, "versions_removed": removed}},
        )
    registry.save(contract, overwrite=True)
    log.info(
        "registered contract",
        extra={"context": {"dataset": contract.dataset, "version": contract.version}},
    )
    return contract


# ----------------------------------------------------------------------------- ingest


def ensure_ingest_log(zone: LandingZone) -> None:
    zone.connection.execute(INGEST_LOG_DDL.format(schema=zone.schema))


def last_accepted_batch(zone: LandingZone, dataset: str) -> str | None:
    ensure_ingest_log(zone)
    row = zone.connection.execute(
        f"SELECT batch_id FROM {zone.schema}.ingest_log "
        "WHERE dataset = ? AND status = ? ORDER BY ingested_at DESC LIMIT 1",
        [dataset, STATUS_LANDED],
    ).fetchone()
    return None if row is None else row[0]


def reference_frame(zone: LandingZone, dataset: str, limit: int = 50_000) -> pd.DataFrame | None:
    """Rows landed by the most recent accepted batch, used as the drift reference."""
    batch = last_accepted_batch(zone, dataset)
    if batch is None or not zone.table_exists(dataset):
        return None
    frame = zone.query(
        f'SELECT * FROM {zone.schema}.{dataset} WHERE "_batch_id" = ? LIMIT {int(limit)}',
        [batch],
    )
    return None if frame.empty else frame


def ingest_batch(
    settings: Settings,
    zone: LandingZone,
    dataset: str,
    batch: pd.DataFrame,
    batch_id: str,
    skip_checks: bool = False,
) -> IngestResult:
    """Run one batch end to end. See the module docstring for the order of operations.

    ``skip_checks`` exists only for the benchmark. It runs transform and land without the
    classifier or the row rules, which is the "no safety" baseline the overhead percentage
    is measured against. It is never reachable from the CLI. The baseline also lands into
    an all text table with no primary key, because a pipeline with no contract has
    neither. Both paths load into a freshly created table, so the guarded path's extra
    delete-then-insert runs against an empty table and costs almost nothing; the
    difference between the two timings is the checking.
    """
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load(dataset)
    store = QuarantineStore(zone)
    ensure_ingest_log(zone)

    started = time.perf_counter()

    ctx = TransformContext(
        job_name=JOB_NAME,
        batch_id=batch_id,
        dataset=dataset,
        contract_version=contract.version,
        args={"run_id": run_id()},
    )
    t0 = time.perf_counter()
    frame = apply_transforms(DynamicFrameLike.fromDF(batch, dataset), ctx, DEFAULT_TRANSFORMS)
    transform_ms = (time.perf_counter() - t0) * 1000

    classification = ClassificationResult(dataset, contract.version, ())
    classify_ms = 0.0
    validate_ms = 0.0
    rows_quarantined = 0
    rule_counts: dict[str, int] = {}

    if skip_checks:
        clean = frame.toDF()
        contract_out = _untyped_contract(contract, clean)
    else:
        t0 = time.perf_counter()
        reference = reference_frame(zone, dataset)
        classification = classify_batch(contract, frame.toDF(), settings, reference=reference)
        classify_ms = (time.perf_counter() - t0) * 1000

        if classification.is_breaking:
            held = frame.toDF()
            reasons = "; ".join(f"{c.kind}:{c.column}" for c in classification.breaking)
            summary = store.add_rows(
                dataset=dataset,
                batch_id=batch_id,
                contract_version=contract.version,
                rejected=held,
                scope=SCOPE_BATCH,
                rule_override=reasons[:128],
                detail_override=classification.breaking[0].reason,
            )
            total_ms = (time.perf_counter() - started) * 1000
            result = IngestResult(
                dataset=dataset,
                batch_id=batch_id,
                rows_in=len(held),
                rows_landed=0,
                rows_quarantined=len(held),
                contract_version_in=contract.version,
                contract_version_out=contract.version,
                status=STATUS_BLOCKED,
                classification=classification,
                rule_counts={reasons[:128]: len(held)},
                total_ms=total_ms,
                classify_ms=classify_ms,
                transform_ms=transform_ms,
            )
            _write_log(zone, result)
            log.error(
                "batch blocked by breaking schema change",
                extra={
                    "context": {
                        "dataset": dataset,
                        "batch_id": batch_id,
                        "changes": [c.kind for c in classification.breaking],
                        "quarantined_new": summary.written,
                    }
                },
            )
            return result

        contract_out = evolve_contract(contract, classification)
        if contract_out is not contract:
            registry.save(contract_out)
            zone.ensure_table(contract_out)
            log.info(
                "contract evolved",
                extra={
                    "context": {
                        "dataset": dataset,
                        "from_version": contract.version,
                        "to_version": contract_out.version,
                        "note": contract_out.evolution_note,
                    }
                },
            )

        t0 = time.perf_counter()
        validation = validate_batch(contract_out, frame.toDF())
        validate_ms = (time.perf_counter() - t0) * 1000
        rule_counts = validation.rule_counts
        rows_quarantined = validation.rejected_rows
        if rows_quarantined:
            store.add_rows(
                dataset=dataset,
                batch_id=batch_id,
                contract_version=contract_out.version,
                rejected=validation.rejected,
                scope=SCOPE_ROW,
            )
        clean = validation.clean

    ctx.contract_version = contract_out.version
    landed_frame = apply_transforms(
        DynamicFrameLike.fromDF(clean, dataset), ctx, LANDING_TRANSFORMS
    ).toDF()

    t0 = time.perf_counter()
    zone.ensure_table(contract_out)
    rows_landed = zone.merge(contract_out, landed_frame)
    land_ms = (time.perf_counter() - t0) * 1000

    total_ms = (time.perf_counter() - started) * 1000
    result = IngestResult(
        dataset=dataset,
        batch_id=batch_id,
        rows_in=len(batch),
        rows_landed=rows_landed,
        rows_quarantined=rows_quarantined,
        contract_version_in=contract.version,
        contract_version_out=contract_out.version,
        status=STATUS_LANDED,
        classification=classification,
        rule_counts=rule_counts,
        total_ms=total_ms,
        classify_ms=classify_ms,
        validate_ms=validate_ms,
        transform_ms=transform_ms,
        land_ms=land_ms,
    )
    _write_log(zone, result)
    log.info(
        "batch landed",
        extra={
            "context": {
                "dataset": dataset,
                "batch_id": batch_id,
                "rows_landed": rows_landed,
                "rows_quarantined": rows_quarantined,
                "contract_version": contract_out.version,
                "check_overhead_pct": round(result.check_overhead_pct, 2),
            }
        },
    )
    return result


def _untyped_contract(contract: Contract, frame: pd.DataFrame) -> Contract:
    """The same dataset with every column typed as text.

    This is what schema on read actually looks like at the storage layer: no declared
    types and no declared key, so nothing can fail a cast or a uniqueness check, and
    every downstream consumer does the casting itself and discovers the problem later.
    Landing the demo batch this way is not a hypothetical: with the row rules switched
    off, the duplicated transaction ids and the "not_a_number" amounts go straight in.
    """
    columns = [c for c in frame.columns if not c.startswith("_")]
    return Contract(
        dataset=contract.dataset,
        version=contract.version,
        fields=tuple(FieldContract(name=c, type=TypeSpec(STRING)) for c in columns),
        primary_key=(),
        default_compatibility=NONE,
        description="benchmark baseline: untyped landing",
    )


def _write_log(zone: LandingZone, result: IngestResult) -> None:
    zone.connection.execute(
        f"INSERT INTO {zone.schema}.ingest_log VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
        [
            run_id(),
            result.dataset,
            result.batch_id,
            result.contract_version_in,
            result.contract_version_out,
            result.rows_in,
            result.rows_landed,
            result.rows_quarantined,
            result.classification.is_breaking,
            result.status,
            result.total_ms,
            result.check_ms,
            datetime.now(UTC).replace(tzinfo=None),
        ],
    )


# ----------------------------------------------------------------------------- replay


@dataclass
class ReplayResult:
    dataset: str
    replay_batch_id: str
    candidates: int
    landed: int
    still_failing: int
    held_pending_amendment: int = 0
    still_blocked: dict[str, str] = field(default_factory=dict)
    rule_counts: dict[str, int] = field(default_factory=dict)

    def to_dict(self) -> dict[str, object]:
        return asdict(self)


def replay_quarantine(
    settings: Settings,
    zone: LandingZone,
    dataset: str,
    batch_id: str | None = None,
) -> ReplayResult:
    """Re-drive open quarantine rows against the current contract and land what passes.

    Row scoped holds are simply re-validated: the row rules run again against whatever
    the contract says now.

    Batch scoped holds are different. Those rows were held because a *schema* change was
    classified as breaking, so releasing them on row rules alone would let replay walk
    straight around the gate. Each held batch is reconstructed from its own raw payloads
    and re-classified against the current contract. It is released only if the change
    that held it is no longer breaking, which in practice means somebody amended the
    contract for that specific column. An amendment to an unrelated column releases
    nothing. Once released, the leftover rows are re-scoped to ``row``, because
    re-classifying the failures that remain would be reading a biased sample of a batch.

    Idempotent twice over: rows that land are marked ``replayed`` so a second run finds
    nothing, and the sink merges on the primary key so a duplicate replay could not add
    a duplicate row anyway.
    """
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load(dataset)
    store = QuarantineStore(zone)
    ensure_ingest_log(zone)

    records = store.open_records(dataset, batch_id)
    replay_batch_id = f"replay-{dataset}-{datetime.now(UTC).strftime('%Y%m%dT%H%M%S')}"
    if records.empty:
        return ReplayResult(dataset, replay_batch_id, 0, 0, 0)

    reference = reference_frame(zone, dataset)
    ctx = TransformContext(
        job_name=JOB_NAME,
        batch_id=replay_batch_id,
        dataset=dataset,
        contract_version=contract.version,
        args={"run_id": run_id(), "replay": "true"},
    )

    candidates = 0
    landed = 0
    still_failing = 0
    held_back = 0
    still_blocked: dict[str, str] = {}
    rule_counts: dict[str, int] = {}

    for (origin_batch, scope), group in records.groupby(["batch_id", "scope"], sort=True):
        payload = payload_frame(group)
        ids = group["quarantine_id"].tolist()

        if scope == SCOPE_BATCH:
            verdict = classify_batch(contract, payload, settings, reference=reference)
            if verdict.is_breaking:
                held_back += len(group)
                still_blocked[str(origin_batch)] = ", ".join(
                    f"{c.kind}:{c.column}" for c in verdict.breaking
                )
                continue
            store.rescope(ids, SCOPE_ROW)

        candidates += len(payload)
        validation = validate_batch(contract, payload)
        ok_mask = validation.ok_mask.copy()

        # A row rejected for a duplicate primary key must not become acceptable simply
        # because the row that beat it has since left the queue. Without this check the
        # loser of yesterday's duplicate wins today's replay and overwrites a landed
        # row, so replay would not converge.
        already_landed = _landed_keys(zone, contract, validation.clean)
        if already_landed.any():
            clean_positions = [i for i, ok in enumerate(ok_mask) if ok]
            for offset, is_landed in enumerate(already_landed):
                if is_landed:
                    ok_mask[clean_positions[offset]] = False
            clean = validation.clean.loc[~already_landed].reset_index(drop=True)
            key_rule = f"{RULE_PRIMARY_KEY_DUPLICATE}:{'+'.join(contract.primary_key)}"
            rule_counts[key_rule] = rule_counts.get(key_rule, 0) + int(already_landed.sum())
        else:
            clean = validation.clean

        still_failing += len(payload) - int(ok_mask.sum())
        for rule, count in validation.rule_counts.items():
            rule_counts[rule] = rule_counts.get(rule, 0) + count

        if not clean.empty:
            landed_frame = apply_transforms(
                DynamicFrameLike.fromDF(clean, dataset), ctx, LANDING_TRANSFORMS
            ).toDF()
            zone.ensure_table(contract)
            landed += zone.merge(contract, landed_frame)

        passing = [qid for qid, ok in zip(ids, ok_mask, strict=True) if ok]
        store.mark_replayed(passing, replay_batch_id)

    log.info(
        "replay complete",
        extra={
            "context": {
                "dataset": dataset,
                "replay_batch_id": replay_batch_id,
                "candidates": candidates,
                "landed": landed,
                "still_failing": still_failing,
                "held_pending_amendment": held_back,
                "still_blocked": still_blocked,
            }
        },
    )
    return ReplayResult(
        dataset=dataset,
        replay_batch_id=replay_batch_id,
        candidates=candidates,
        landed=landed,
        still_failing=still_failing,
        held_pending_amendment=held_back,
        still_blocked=still_blocked,
        rule_counts=dict(sorted(rule_counts.items())),
    )


def _landed_keys(zone: LandingZone, contract: Contract, clean: pd.DataFrame) -> np.ndarray:
    """Boolean over ``clean``: True where the primary key is already in the landing table."""
    if clean.empty or not contract.primary_key:
        return np.zeros(len(clean), dtype=bool)
    if not zone.table_exists(contract.dataset):
        return np.zeros(len(clean), dtype=bool)
    keys = list(contract.primary_key)
    if any(k not in clean.columns for k in keys):
        return np.zeros(len(clean), dtype=bool)
    probe = clean[keys].copy()
    zone.connection.register("_replay_keys", probe)
    try:
        join = " AND ".join(f'p."{k}" = t."{k}"' for k in keys)
        projection = ", ".join('p."' + k + '"' for k in keys)
        existing = zone.connection.execute(
            f"SELECT DISTINCT {projection} "
            f"FROM _replay_keys p JOIN {zone.schema}.{contract.dataset} t ON {join}"
        ).df()
    finally:
        zone.connection.unregister("_replay_keys")
    if existing.empty:
        return np.zeros(len(clean), dtype=bool)
    merged = probe.merge(existing.assign(_hit=True), on=keys, how="left")
    return merged["_hit"].fillna(False).to_numpy(dtype=bool)
