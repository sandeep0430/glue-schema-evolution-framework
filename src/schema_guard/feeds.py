"""Deterministic generator for five source feeds whose schemas evolve across batches.

The feeds exist so the demo tells a story rather than showing a single happy path. Every
value is generated from a seeded numpy Generator, so two runs on two machines produce
byte identical CSVs and the benchmark numbers are comparable.

The story lives in ``billing_transactions``:

===== ====================================================================
Batch What changes
===== ====================================================================
1, 2  baseline, plus a small fraction of genuinely dirty rows every batch
3     ``settlement_channel`` appears (additive safe, contract auto evolves)
4     baseline
5     ``account_id`` outgrows int32 (widening safe, contract auto evolves)
6     baseline
7     ``payment_method`` disappears, and a report depends on it (breaking)
8     baseline
9     ``amount_usd`` switches from dollars to cents (semantic drift, breaking)
10    baseline again, which is what makes the drift alarm on batch 9 useful
===== ====================================================================

The other four feeds are steady. They exist because a framework that only ever sees the
one broken dataset proves nothing about false positives: a run over all five feeds shows
the drift detector staying quiet on 45 of the 50 batches.

Every batch also contains a small number of deliberately dirty rows (null in a NOT NULL
column, an unparseable integer, a duplicated primary key, an over long code). Those land
in the quarantine lane row by row while the rest of the batch loads.
"""

from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

BATCHES = 10
DEFAULT_ROWS = 2000
DIRTY_FRACTION = 0.004  # about 8 rows in a 2000 row batch

PAYMENT_METHODS = ("card", "ach", "wire", "wallet", "check")
SETTLEMENT_CHANNELS = ("fast", "standard", "batch")
CURRENCIES = ("USD",)
INDUSTRIES = ("retail", "healthcare", "logistics", "finance", "media")
REGIONS = ("amer", "emea", "apac")
EVENT_TYPES = ("page_view", "click", "scroll", "form_submit", "download")
PAGE_PATHS = ("/", "/pricing", "/docs", "/signup", "/blog", "/contact")
WAREHOUSES = ("WH-EAST", "WH-WEST", "WH-CENT")
PRIORITIES = ("p1", "p2", "p3", "p4")
TICKET_STATUS = ("open", "pending", "resolved", "closed")

DATASETS = (
    "billing_transactions",
    "crm_accounts",
    "web_events",
    "inventory_snapshots",
    "support_tickets",
)


@dataclass(frozen=True)
class BatchPlan:
    """What a generated batch is meant to demonstrate. Written into the manifest."""

    dataset: str
    batch: int
    rows: int
    note: str
    expected: str


def batch_id(dataset: str, batch: int) -> str:
    return f"{dataset}-b{batch:03d}"


def generate_all(
    out_dir: Path, rows: int = DEFAULT_ROWS, batches: int = BATCHES, seed: int = 20250131
) -> list[BatchPlan]:
    """Write every batch of every feed as CSV under ``out_dir/<dataset>/``."""
    out_dir = Path(out_dir)
    plans: list[BatchPlan] = []
    builders = {
        "billing_transactions": _billing_batch,
        "crm_accounts": _crm_batch,
        "web_events": _web_events_batch,
        "inventory_snapshots": _inventory_batch,
        "support_tickets": _tickets_batch,
    }
    for dataset, builder in builders.items():
        dataset_dir = out_dir / dataset
        dataset_dir.mkdir(parents=True, exist_ok=True)
        for batch in range(1, batches + 1):
            # zlib.crc32 rather than hash(): Python randomises str hashing per process,
            # so hash() here would produce different CSVs on every run.
            offset = zlib.crc32(dataset.encode()) % 9973
            rng = np.random.default_rng(seed + batch * 101 + offset)
            frame, note, expected = builder(rng, rows, batch)
            frame = _inject_dirty_rows(rng, frame, dataset)
            path = dataset_dir / f"batch_{batch:03d}.csv"
            frame.to_csv(path, index=False)
            plans.append(BatchPlan(dataset, batch, len(frame), note, expected))
    manifest = out_dir / "manifest.json"
    manifest.write_text(
        json.dumps(
            {
                "rows_per_batch": rows,
                "batches": batches,
                "seed": seed,
                "plans": [p.__dict__ for p in plans],
            },
            indent=2,
        )
        + "\n"
    )
    return plans


def load_batch(seed_dir: Path, dataset: str, batch: int) -> pd.DataFrame:
    """Read one batch as raw text, exactly as an untyped CSV export would arrive."""
    path = Path(seed_dir) / dataset / f"batch_{batch:03d}.csv"
    if not path.exists():
        raise FileNotFoundError(f"no batch {batch} for {dataset} at {path}. Run `make seed` first.")
    return pd.read_csv(path, dtype="string", keep_default_na=True)


def available_batches(seed_dir: Path, dataset: str) -> list[int]:
    directory = Path(seed_dir) / dataset
    if not directory.exists():
        return []
    return sorted(int(p.stem.split("_")[1]) for p in directory.glob("batch_*.csv"))


# ------------------------------------------------------------------- feed builders


def _billing_batch(
    rng: np.random.Generator, rows: int, batch: int
) -> tuple[pd.DataFrame, str, str]:
    start = 100_000_000 + (batch - 1) * rows
    transaction_id = np.arange(start, start + rows, dtype="int64")

    # Batch 5 onward the upstream account key space moves past the signed 32 bit limit.
    if batch >= 5:
        account_id = rng.integers(2_200_000_000, 2_300_000_000, size=rows, dtype="int64")
    else:
        account_id = rng.integers(10_000, 900_000, size=rows, dtype="int64")

    amount = np.round(rng.gamma(shape=2.2, scale=48.0, size=rows) + 1.0, 2)
    if batch == 9:
        # The upstream billing service switched its amount field from dollars to cents.
        # Same column, same INT-ish type, values 100 times larger.
        amount = np.round(amount * 100, 2)

    booked = pd.to_datetime("2025-01-01") + pd.to_timedelta(
        (batch - 1) * 24 + rng.uniform(0, 24, size=rows), unit="h"
    )

    data = {
        "transaction_id": transaction_id,
        "account_id": account_id,
        "amount_usd": amount,
        "currency": rng.choice(CURRENCIES, size=rows),
        "booked_at": booked.strftime("%Y-%m-%dT%H:%M:%S"),
        "is_refund": rng.random(rows) < 0.06,
    }
    if batch != 7:
        data["payment_method"] = rng.choice(
            PAYMENT_METHODS, size=rows, p=[0.52, 0.21, 0.11, 0.11, 0.05]
        )
    if batch >= 3:
        data["settlement_channel"] = rng.choice(SETTLEMENT_CHANNELS, size=rows, p=[0.3, 0.6, 0.1])

    frame = pd.DataFrame(data)
    note, expected = {
        3: ("settlement_channel added upstream", "additive_safe, contract evolves to v2"),
        5: ("account_id key space passes 2^31", "widening_safe, contract evolves"),
        7: ("payment_method removed upstream", "field_dropped, batch quarantined"),
        9: ("amount_usd switched from dollars to cents", "semantic_drift, batch quarantined"),
    }.get(batch, ("steady state", "row level rejects only"))
    return frame, note, expected


def _crm_batch(rng: np.random.Generator, rows: int, batch: int) -> tuple[pd.DataFrame, str, str]:
    rows = max(rows // 2, 400)
    start = 10_000 + (batch - 1) * rows
    frame = pd.DataFrame(
        {
            "account_id": np.arange(start, start + rows, dtype="int64"),
            "account_name": [f"Account {i:07d}" for i in range(start, start + rows)],
            "industry": rng.choice(INDUSTRIES, size=rows),
            "region": rng.choice(REGIONS, size=rows, p=[0.5, 0.3, 0.2]),
            "employee_count": rng.integers(1, 20_000, size=rows),
            "created_on": (
                pd.to_datetime("2019-01-01")
                + pd.to_timedelta(rng.integers(0, 2200, size=rows), unit="D")
            ).strftime("%Y-%m-%d"),
            "is_active": rng.random(rows) < 0.88,
        }
    )
    return frame, "steady state", "row level rejects only"


def _web_events_batch(
    rng: np.random.Generator, rows: int, batch: int
) -> tuple[pd.DataFrame, str, str]:
    rows = rows * 2
    start = 500_000_000 + (batch - 1) * rows
    frame = pd.DataFrame(
        {
            "event_id": np.arange(start, start + rows, dtype="int64"),
            "session_id": rng.integers(1, 250_000, size=rows),
            "event_type": rng.choice(EVENT_TYPES, size=rows, p=[0.46, 0.28, 0.14, 0.08, 0.04]),
            "page_path": rng.choice(PAGE_PATHS, size=rows),
            "event_ts": (
                pd.to_datetime("2025-01-01")
                + pd.to_timedelta((batch - 1) * 24 + rng.uniform(0, 24, size=rows), unit="h")
            ).strftime("%Y-%m-%dT%H:%M:%S"),
            "duration_ms": np.round(rng.lognormal(mean=6.4, sigma=0.8, size=rows)).astype("int64"),
        }
    )
    return frame, "steady state", "row level rejects only"


def _inventory_batch(
    rng: np.random.Generator, rows: int, batch: int
) -> tuple[pd.DataFrame, str, str]:
    start = 700_000 + (batch - 1) * rows
    frame = pd.DataFrame(
        {
            "snapshot_id": np.arange(start, start + rows, dtype="int64"),
            "sku": [f"SKU-{rng.integers(1000, 9999)}-{i % 97:02d}" for i in range(rows)],
            "warehouse_code": rng.choice(WAREHOUSES, size=rows),
            "on_hand_qty": rng.integers(0, 5000, size=rows),
            "unit_cost": np.round(rng.uniform(0.5, 480.0, size=rows), 2),
            "captured_on": (pd.to_datetime("2025-01-01") + pd.Timedelta(days=batch - 1)).strftime(
                "%Y-%m-%d"
            ),
        }
    )
    return frame, "steady state", "row level rejects only"


def _tickets_batch(
    rng: np.random.Generator, rows: int, batch: int
) -> tuple[pd.DataFrame, str, str]:
    rows = max(rows // 4, 300)
    start = 90_000 + (batch - 1) * rows
    frame = pd.DataFrame(
        {
            "ticket_id": np.arange(start, start + rows, dtype="int64"),
            "account_id": rng.integers(10_000, 900_000, size=rows),
            "priority": rng.choice(PRIORITIES, size=rows, p=[0.08, 0.22, 0.45, 0.25]),
            "status": rng.choice(TICKET_STATUS, size=rows, p=[0.25, 0.15, 0.4, 0.2]),
            "opened_at": (
                pd.to_datetime("2025-01-01")
                + pd.to_timedelta((batch - 1) * 24 + rng.uniform(0, 24, size=rows), unit="h")
            ).strftime("%Y-%m-%dT%H:%M:%S"),
            "resolution_minutes": np.round(rng.lognormal(mean=5.0, sigma=1.1, size=rows)).astype(
                "int64"
            ),
        }
    )
    return frame, "steady state", "row level rejects only"


# ------------------------------------------------------------------- dirty rows


_REQUIRED_COLUMN = {
    "billing_transactions": "currency",
    "crm_accounts": "region",
    "web_events": "event_type",
    "inventory_snapshots": "warehouse_code",
    "support_tickets": "priority",
}

_KEY_COLUMN = {
    "billing_transactions": "transaction_id",
    "crm_accounts": "account_id",
    "web_events": "event_id",
    "inventory_snapshots": "snapshot_id",
    "support_tickets": "ticket_id",
}

_NUMERIC_COLUMN = {
    "billing_transactions": "amount_usd",
    "crm_accounts": "employee_count",
    "web_events": "duration_ms",
    "inventory_snapshots": "on_hand_qty",
    "support_tickets": "resolution_minutes",
}


def _inject_dirty_rows(rng: np.random.Generator, frame: pd.DataFrame, dataset: str) -> pd.DataFrame:
    """Corrupt a small, fixed fraction of rows the way real source systems do.

    Four defects, chosen because each trips a different rule: a null in a NOT NULL column,
    a non numeric string in a numeric column, a duplicated primary key, and a code value
    longer than the declared VARCHAR.
    """
    out = frame.copy()
    n = len(out)
    count = max(2, int(n * DIRTY_FRACTION))
    positions = rng.choice(n, size=min(count * 4, n), replace=False)
    quarter = max(1, len(positions) // 4)

    required = _REQUIRED_COLUMN[dataset]
    numeric = _NUMERIC_COLUMN[dataset]
    key = _KEY_COLUMN[dataset]

    out[required] = out[required].astype("object")
    out.loc[positions[:quarter], required] = None

    out[numeric] = out[numeric].astype("object")
    out.loc[positions[quarter : 2 * quarter], numeric] = "not_a_number"

    out.loc[positions[2 * quarter : 3 * quarter], key] = out[key].iloc[0]

    out[required] = out[required].astype("object")
    out.loc[positions[3 * quarter :], required] = "value_far_longer_than_the_declared_width"
    return out
