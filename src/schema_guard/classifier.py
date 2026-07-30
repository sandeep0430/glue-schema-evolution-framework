"""Classify every difference between a registered contract and an incoming batch.

The classifier is the core of the project. Given the previous contract and a dataframe it
returns one ``SchemaChange`` per difference, each carrying a machine readable ``kind``, the
``action`` the compatibility policy dictates, and a human sentence explaining why.

Six kinds, matching the vocabulary an on call analyst actually needs:

``additive_safe``       a column appeared that the contract does not know about
``widening_safe``       the type grew without losing information (int32 to int64, and so on)
``narrowing_breaking``  the type shrank, so some historic values no longer fit
``type_incompatible``   the type changed to something with no lossless promotion
``field_dropped``       a contract column is missing from the batch
``semantic_drift``      name and type are unchanged but the distribution moved

Policy evaluation follows Confluent compatibility semantics (see contracts.py) with one
documented extension: a field that names ``downstream_reports`` can never be dropped
silently, because a nulled out column in a live dashboard is worse than a failed load.

New columns are always added to the evolved contract as nullable. That deliberately turns
a would be required addition into an optional one, which is the only way rows already
landed under the previous contract stay readable.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

import pandas as pd

from .contracts import BACKWARD, FORWARD, NONE, Contract, FieldContract
from .drift import DriftResult, categorical_drift, numeric_drift
from .types import NUMERIC_TYPES, STRING, TypeSpec, infer_type, is_narrowing, is_widening

if TYPE_CHECKING:  # pragma: no cover
    from .config import Settings

ADDITIVE_SAFE = "additive_safe"
WIDENING_SAFE = "widening_safe"
NARROWING_BREAKING = "narrowing_breaking"
TYPE_INCOMPATIBLE = "type_incompatible"
FIELD_DROPPED = "field_dropped"
SEMANTIC_DRIFT = "semantic_drift"

CHANGE_KINDS = (
    ADDITIVE_SAFE,
    WIDENING_SAFE,
    NARROWING_BREAKING,
    TYPE_INCOMPATIBLE,
    FIELD_DROPPED,
    SEMANTIC_DRIFT,
)

# Actions the policy can produce.
EVOLVE = "evolve"  # accept the batch and write a new contract version
ACCEPT = "accept"  # accept the batch, record the change, leave the contract alone
BLOCK = "block"  # quarantine the batch, leave the contract alone

SEVERITY = {EVOLVE: 1, ACCEPT: 0, BLOCK: 2}


@dataclass(frozen=True)
class SchemaChange:
    """One classified difference between the contract and the batch."""

    kind: str
    column: str
    action: str
    reason: str
    policy: str
    previous_type: str | None = None
    observed_type: str | None = None
    drift: DriftResult | None = None
    detail: dict[str, object] = field(default_factory=dict)

    @property
    def breaking(self) -> bool:
        return self.action == BLOCK

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "column": self.column,
            "action": self.action,
            "policy": self.policy,
            "reason": self.reason,
            "previous_type": self.previous_type,
            "observed_type": self.observed_type,
            "drift": None if self.drift is None else self.drift.to_dict(),
            "detail": self.detail,
        }


@dataclass(frozen=True)
class ClassificationResult:
    """Everything the pipeline needs to decide what to do with a batch."""

    dataset: str
    contract_version: int
    changes: tuple[SchemaChange, ...]

    @property
    def breaking(self) -> tuple[SchemaChange, ...]:
        return tuple(c for c in self.changes if c.action == BLOCK)

    @property
    def evolving(self) -> tuple[SchemaChange, ...]:
        return tuple(c for c in self.changes if c.action == EVOLVE)

    @property
    def is_breaking(self) -> bool:
        return bool(self.breaking)

    def counts(self) -> dict[str, int]:
        out = dict.fromkeys(CHANGE_KINDS, 0)
        for c in self.changes:
            out[c.kind] += 1
        return out

    def to_dict(self) -> dict[str, object]:
        return {
            "dataset": self.dataset,
            "contract_version": self.contract_version,
            "is_breaking": self.is_breaking,
            "counts": self.counts(),
            "changes": [c.to_dict() for c in self.changes],
        }


def _decide(kind: str, policy: str, field_contract: FieldContract | None) -> tuple[str, str]:
    """Map (change kind, compatibility policy) to an action and its justification."""
    if kind == ADDITIVE_SAFE:
        return EVOLVE, (
            "a new column is added to the contract as nullable, which is compatible in "
            f"both directions under {policy}"
        )

    if kind == WIDENING_SAFE:
        if policy in (BACKWARD, NONE):
            return EVOLVE, (
                f"{policy} allows type promotion: every previously stored value still fits"
            )
        return BLOCK, (
            f"{policy} forbids widening because a consumer compiled against the previous "
            "narrower type cannot read the new values"
        )

    if kind == NARROWING_BREAKING:
        if policy in (FORWARD, NONE):
            return EVOLVE, (
                f"{policy} tolerates narrowing: producers on the previous contract keep "
                "working and the new bound is the stricter one"
            )
        return BLOCK, (
            f"{policy} forbids narrowing: values already landed under the previous "
            "contract do not fit the new type"
        )

    if kind == TYPE_INCOMPATIBLE:
        if policy == NONE:
            return ACCEPT, "compatibility NONE, change recorded but not enforced"
        return BLOCK, (
            f"{policy} has no lossless promotion between these types, so the batch cannot "
            "be landed without corrupting the column"
        )

    if kind == FIELD_DROPPED:
        reports = field_contract.downstream_reports if field_contract else ()
        nullable = field_contract.nullable if field_contract else True
        if reports and policy != NONE:
            return BLOCK, (
                "field declares downstream consumers "
                f"{list(reports)}, so dropping it would silently null a column those "
                f"reports read; blocked even though {policy} would otherwise allow the "
                "deletion"
            )
        if policy in (BACKWARD, NONE):
            return EVOLVE, (
                f"{policy} allows deleting a field; the physical landing column is kept "
                "and filled with null so history stays queryable"
            )
        if nullable:
            return EVOLVE, f"{policy} allows deleting an optional field"
        return BLOCK, (
            f"{policy} forbids deleting a required field: producers and consumers on the "
            "previous contract still expect it"
        )

    if kind == SEMANTIC_DRIFT:
        if policy == NONE:
            return ACCEPT, "compatibility NONE, drift recorded but not enforced"
        return BLOCK, (
            "the column type is unchanged, so no type check would catch this; the "
            "distribution moved far enough that the values probably no longer mean what "
            "the contract says they mean"
        )

    raise ValueError(f"unhandled change kind {kind!r}")  # pragma: no cover


def classify_batch(
    contract: Contract,
    batch: pd.DataFrame,
    settings: Settings,
    reference: pd.DataFrame | None = None,
) -> ClassificationResult:
    """Compare ``batch`` against ``contract`` and classify every difference.

    ``reference`` is the previous accepted batch for this dataset. Without it the drift
    tests are skipped, which is the correct behaviour for the very first batch: there is
    nothing to be suspicious relative to.
    """
    changes: list[SchemaChange] = []
    batch_columns = [c for c in batch.columns if not c.startswith("_")]

    for column in batch_columns:
        policy = contract.policy_for(column)
        observed = infer_type(batch[column])
        existing = contract.field(column)

        if existing is None:
            action, reason = _decide(ADDITIVE_SAFE, policy, None)
            changes.append(
                SchemaChange(
                    kind=ADDITIVE_SAFE,
                    column=column,
                    action=action,
                    reason=reason,
                    policy=policy,
                    previous_type=None,
                    observed_type=observed.sql_type(),
                    detail={"null_fraction": round(float(batch[column].isna().mean()), 6)},
                )
            )
            continue

        kind = compare_observed(existing.type, observed)
        if kind is not None:
            action, reason = _decide(kind, policy, existing)
            changes.append(
                SchemaChange(
                    kind=kind,
                    column=column,
                    action=action,
                    reason=reason,
                    policy=policy,
                    previous_type=existing.type.sql_type(),
                    observed_type=observed.sql_type(),
                )
            )

        # Drift is evaluated independently of the type comparison. A batch can both
        # widen a column and shift its distribution, and hiding the second behind the
        # first is how the interesting half of an incident gets lost.
        if reference is not None and column in reference.columns:
            drift = _drift_for(existing, reference[column], batch[column], settings, contract)
            if drift is not None and drift.drifted:
                action, reason = _decide(SEMANTIC_DRIFT, policy, existing)
                changes.append(
                    SchemaChange(
                        kind=SEMANTIC_DRIFT,
                        column=column,
                        action=action,
                        # Statistic first: it is the part an on call analyst acts on,
                        # and it is what survives a truncated terminal column.
                        reason=f"{drift.reason}. {reason}",
                        policy=policy,
                        previous_type=existing.type.sql_type(),
                        observed_type=observed.sql_type(),
                        drift=drift,
                        detail={"unit": existing.unit} if existing.unit else {},
                    )
                )

    for name in contract.field_names:
        if name in batch_columns:
            continue
        existing = contract.field(name)
        policy = contract.policy_for(name)
        action, reason = _decide(FIELD_DROPPED, policy, existing)
        changes.append(
            SchemaChange(
                kind=FIELD_DROPPED,
                column=name,
                action=action,
                reason=reason,
                policy=policy,
                previous_type=existing.type.sql_type() if existing else None,
                observed_type=None,
                detail={
                    "downstream_reports": list(existing.downstream_reports) if existing else [],
                    "was_nullable": existing.nullable if existing else True,
                },
            )
        )

    # Sort worst first so a report or a terminal table leads with what blocks the batch.
    changes.sort(key=lambda c: (-SEVERITY[c.action], c.kind, c.column))
    return ClassificationResult(
        dataset=contract.dataset, contract_version=contract.version, changes=tuple(changes)
    )


def compare_observed(declared: TypeSpec, observed: TypeSpec) -> str | None:
    """Compare a declared contract type against the type inferred from a batch.

    The question here is not "are these the same type" but "can the declared type still
    hold what arrived". A batch whose integers all happen to fit in int32 while the
    contract says int64 is not a narrowing: it is a quiet Tuesday. Narrowing is only ever
    introduced by someone editing a contract, which is why it is detected in
    ``classify_contracts`` and not here.
    """
    if declared == observed:
        return None
    if declared.logical_type == STRING:
        if observed.logical_type != STRING:
            return None  # anything can be stored in a text column
        return WIDENING_SAFE if is_widening(declared, observed) else None
    if observed.logical_type == STRING:
        # A numeric or temporal column that started arriving as free text. Downstream
        # aggregation breaks, so this is never waved through.
        return TYPE_INCOMPATIBLE
    if is_widening(observed, declared):
        return None  # observed values fit inside the declared type
    if is_widening(declared, observed):
        return WIDENING_SAFE
    return TYPE_INCOMPATIBLE


def compare_declared(old: TypeSpec, new: TypeSpec) -> str | None:
    """Compare two declared contract types. Used when a contract is amended."""
    if old == new:
        return None
    if is_widening(old, new):
        return WIDENING_SAFE
    if is_narrowing(old, new):
        return NARROWING_BREAKING
    return TYPE_INCOMPATIBLE


def classify_contracts(old: Contract, new: Contract) -> ClassificationResult:
    """Classify a proposed contract amendment against the registered version.

    This is the path a narrowing actually arrives on: a person edits a contract and
    shrinks VARCHAR(64) to VARCHAR(20), or demotes BIGINT to INTEGER. The batch path
    cannot see a narrowing because a batch only ever tells you what fits.
    """
    changes: list[SchemaChange] = []
    for f in new.fields:
        policy = old.policy_for(f.name)
        previous = old.field(f.name)
        if previous is None:
            action, reason = _decide(ADDITIVE_SAFE, policy, None)
            changes.append(
                SchemaChange(
                    kind=ADDITIVE_SAFE,
                    column=f.name,
                    action=action,
                    reason=reason,
                    policy=policy,
                    observed_type=f.type.sql_type(),
                )
            )
            continue
        kind = compare_declared(previous.type, f.type)
        if kind is not None:
            action, reason = _decide(kind, policy, previous)
            changes.append(
                SchemaChange(
                    kind=kind,
                    column=f.name,
                    action=action,
                    reason=reason,
                    policy=policy,
                    previous_type=previous.type.sql_type(),
                    observed_type=f.type.sql_type(),
                )
            )
    for f in old.fields:
        if new.field(f.name) is not None:
            continue
        policy = old.policy_for(f.name)
        action, reason = _decide(FIELD_DROPPED, policy, f)
        changes.append(
            SchemaChange(
                kind=FIELD_DROPPED,
                column=f.name,
                action=action,
                reason=reason,
                policy=policy,
                previous_type=f.type.sql_type(),
                detail={"downstream_reports": list(f.downstream_reports)},
            )
        )
    changes.sort(key=lambda c: (-SEVERITY[c.action], c.kind, c.column))
    return ClassificationResult(
        dataset=old.dataset, contract_version=old.version, changes=tuple(changes)
    )


def _drift_for(
    field_contract: FieldContract,
    reference: pd.Series,
    current: pd.Series,
    settings: Settings,
    contract: Contract,
) -> DriftResult | None:
    if not field_contract.drift_check or field_contract.name in contract.primary_key:
        # Surrogate keys and sequence columns move monotonically by design. Testing them
        # for distribution shift flags every single batch, which trains people to ignore
        # the alert.
        return None
    if field_contract.type.logical_type in NUMERIC_TYPES:
        return numeric_drift(
            field_contract.name,
            reference,
            current,
            psi_threshold=settings.psi_threshold,
            ks_pvalue=settings.ks_pvalue,
            min_rows=settings.drift_min_rows,
            bins=settings.psi_bins,
        )
    if field_contract.type.logical_type == STRING:
        # Only low cardinality strings behave like categories. Free text produces a PSI
        # near zero for every category and just burns cycles.
        if current.nunique(dropna=True) > 50:
            return None
        return categorical_drift(
            field_contract.name,
            reference,
            current,
            psi_threshold=settings.psi_threshold,
            min_rows=settings.drift_min_rows,
        )
    return None


def evolve_contract(contract: Contract, result: ClassificationResult) -> Contract:
    """Apply every EVOLVE action to produce the next contract version.

    Returns the same contract object when nothing evolves, so callers can compare by
    identity to decide whether a new version needs writing.
    """
    evolving = result.evolving
    if not evolving:
        return contract

    fields: list[FieldContract] = list(contract.fields)
    by_name = {f.name: i for i, f in enumerate(fields)}
    notes: list[str] = []

    for change in evolving:
        if change.kind == ADDITIVE_SAFE:
            fields.append(
                FieldContract(
                    name=change.column,
                    type=_spec_from_sql(str(change.observed_type)),
                    nullable=True,
                    description=f"auto added from batch under {change.policy}",
                )
            )
            notes.append(f"+{change.column}")
        elif change.kind in (WIDENING_SAFE, NARROWING_BREAKING):
            idx = by_name[change.column]
            old = fields[idx]
            fields[idx] = FieldContract(
                name=old.name,
                type=_spec_from_sql(str(change.observed_type)),
                nullable=old.nullable,
                compatibility=old.compatibility,
                description=old.description,
                downstream_reports=old.downstream_reports,
                unit=old.unit,
                drift_check=old.drift_check,
            )
            notes.append(f"{change.column}:{change.previous_type}->{change.observed_type}")
        elif change.kind == FIELD_DROPPED:
            idx = by_name[change.column]
            fields[idx] = None  # type: ignore[call-overload]
            notes.append(f"-{change.column}")

    kept = tuple(f for f in fields if f is not None)
    return contract.with_fields(kept, note=", ".join(notes))


def _spec_from_sql(sql_type: str) -> TypeSpec:
    """Reverse of TypeSpec.sql_type for the subset the classifier can emit."""
    from .types import (
        BOOLEAN,
        DATE,
        DECIMAL,
        FLOAT64,
        INT32,
        INT64,
        TIMESTAMP,
    )

    upper = sql_type.upper()
    if upper.startswith("VARCHAR("):
        return TypeSpec(STRING, max_length=int(upper[8:-1]))
    if upper.startswith("DECIMAL("):
        precision, scale = upper[8:-1].split(",")
        return TypeSpec(DECIMAL, precision=int(precision), scale=int(scale))
    mapping = {
        "INTEGER": TypeSpec(INT32),
        "BIGINT": TypeSpec(INT64),
        "DOUBLE": TypeSpec(FLOAT64),
        "VARCHAR": TypeSpec(STRING),
        "BOOLEAN": TypeSpec(BOOLEAN),
        "DATE": TypeSpec(DATE),
        "TIMESTAMP": TypeSpec(TIMESTAMP),
    }
    if upper not in mapping:
        raise ValueError(f"cannot map SQL type {sql_type!r} back to a logical type")
    return mapping[upper]
