"""Transform layer shaped like an AWS Glue PySpark job, executed locally on pandas.

Read the README section "How this maps onto AWS Glue" before judging this file. The short
version, stated plainly so nothing here is oversold:

* The local runtime is pandas. There is no Spark, no Glue, and no AWS call anywhere.
* What is real is the *shape*. Every transform has the signature Glue jobs use,
  ``transform(dynamic_frame_like, ctx) -> dynamic_frame_like``, takes its frame through a
  ``DynamicFrameLike`` wrapper with the same ``toDF`` / ``fromDF`` / ``count`` surface, and
  is a pure function of its inputs.
* Porting therefore means swapping the four pandas expressions inside each function for
  their Spark equivalents and replacing ``DynamicFrameLike`` with ``awsglue.DynamicFrame``.
  The orchestration, the contract checks and the tests do not move.

The purity matters more than the wrapper. A Glue job that mutates its input frame in place
is untestable outside Glue; these functions are testable with a three row dataframe.
"""

from __future__ import annotations

import re
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime

import pandas as pd

_NON_WORD = re.compile(r"[^0-9a-zA-Z_]+")


@dataclass
class TransformContext:
    """The Glue ``GlueContext`` plus job arguments, reduced to what transforms need."""

    job_name: str
    batch_id: str
    dataset: str
    contract_version: int
    args: dict[str, str] = field(default_factory=dict)
    ingested_at: str = field(default_factory=lambda: datetime.now(UTC).isoformat())

    def arg(self, name: str, default: str = "") -> str:
        return self.args.get(name, default)


class DynamicFrameLike:
    """A named, immutable-by-convention wrapper over a pandas DataFrame.

    The method names mirror ``awsglue.dynamicframe.DynamicFrame`` so a reader who knows
    Glue can follow the transforms without a translation step. ``toDF`` returns a pandas
    DataFrame here and would return a Spark DataFrame on Glue.
    """

    __slots__ = ("_frame", "name")

    def __init__(self, frame: pd.DataFrame, name: str) -> None:
        self._frame = frame
        self.name = name

    @classmethod
    def fromDF(cls, frame: pd.DataFrame, name: str) -> DynamicFrameLike:  # noqa: N802
        return cls(frame, name)

    def toDF(self) -> pd.DataFrame:  # noqa: N802
        return self._frame

    def count(self) -> int:
        return len(self._frame)

    def columns(self) -> list[str]:
        return list(self._frame.columns)

    def schema(self) -> dict[str, str]:
        return {c: str(t) for c, t in self._frame.dtypes.items()}

    def with_frame(self, frame: pd.DataFrame, suffix: str) -> DynamicFrameLike:
        return DynamicFrameLike(frame, f"{self.name}.{suffix}")

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return f"DynamicFrameLike(name={self.name!r}, rows={len(self._frame)})"


Transform = Callable[[DynamicFrameLike, TransformContext], DynamicFrameLike]


def normalize_column_names(
    dynamic_frame_like: DynamicFrameLike, ctx: TransformContext
) -> DynamicFrameLike:
    """Lower snake case every column name.

    Source systems send ``Customer ID``, ``customer-id`` and ``CustomerId`` for the same
    field across releases. Normalising first means the classifier sees a genuine schema
    change instead of three spellings of the same column.
    """
    frame = dynamic_frame_like.toDF()
    mapping = {c: _snake(c) for c in frame.columns}
    if all(k == v for k, v in mapping.items()):
        return dynamic_frame_like
    return dynamic_frame_like.with_frame(frame.rename(columns=mapping), "normalized")


def trim_strings(dynamic_frame_like: DynamicFrameLike, ctx: TransformContext) -> DynamicFrameLike:
    """Strip surrounding whitespace and turn empty strings into nulls.

    A CSV export that writes ``""`` for a missing value otherwise slips past a NOT NULL
    check, which is exactly the kind of "loaded fine, dashboard is wrong" outcome the
    quarantine lane exists to stop.
    """
    frame = dynamic_frame_like.toDF()
    text_columns = [c for c in frame.columns if _is_text(frame[c])]
    if not text_columns:
        return dynamic_frame_like
    out = frame.copy()
    for column in text_columns:
        stripped = out[column].astype("string").str.strip()
        out[column] = stripped.mask(stripped == "", other=pd.NA)
    return dynamic_frame_like.with_frame(out, "trimmed")


def drop_unreferenced_columns(
    dynamic_frame_like: DynamicFrameLike, ctx: TransformContext
) -> DynamicFrameLike:
    """Drop columns whose name starts with an underscore.

    Underscore prefixed names are reserved for this framework's own audit columns. If a
    source feed ships one it would collide on landing, so it is removed before the
    classifier ever sees it.
    """
    frame = dynamic_frame_like.toDF()
    reserved = [c for c in frame.columns if c.startswith("_")]
    if not reserved:
        return dynamic_frame_like
    return dynamic_frame_like.with_frame(frame.drop(columns=reserved), "reserved_dropped")


def add_audit_columns(
    dynamic_frame_like: DynamicFrameLike, ctx: TransformContext
) -> DynamicFrameLike:
    """Attach batch lineage so any landed row can be traced back to its source batch."""
    frame = dynamic_frame_like.toDF().copy()
    frame["_batch_id"] = ctx.batch_id
    frame["_contract_version"] = ctx.contract_version
    frame["_ingested_at"] = ctx.ingested_at
    frame["_job_name"] = ctx.job_name
    return dynamic_frame_like.with_frame(frame, "audited")


DEFAULT_TRANSFORMS: tuple[Transform, ...] = (
    normalize_column_names,
    trim_strings,
    drop_unreferenced_columns,
)

LANDING_TRANSFORMS: tuple[Transform, ...] = (add_audit_columns,)

AUDIT_COLUMNS = ("_batch_id", "_contract_version", "_ingested_at", "_job_name")


def apply_transforms(
    dynamic_frame_like: DynamicFrameLike,
    ctx: TransformContext,
    steps: Sequence[Transform] = DEFAULT_TRANSFORMS,
) -> DynamicFrameLike:
    """Run transforms left to right. Equivalent to chaining Glue transforms in a job."""
    current = dynamic_frame_like
    for step in steps:
        current = step(current, ctx)
    return current


def _is_text(series: pd.Series) -> bool:
    """True for object and for pandas string dtypes.

    Checking only ``dtype == object`` was wrong and quietly so: batches are read with
    ``dtype="string"``, and pandas 3 defaults plain text columns to a string dtype too,
    so the object test matched nothing and this transform did nothing at all.
    """
    return series.dtype == object or isinstance(series.dtype, pd.StringDtype)


def _snake(name: str) -> str:
    spaced = re.sub(r"(?<=[a-z0-9])(?=[A-Z])", "_", str(name).strip())
    cleaned = _NON_WORD.sub("_", spaced).strip("_").lower()
    return re.sub(r"_+", "_", cleaned) or "unnamed"
