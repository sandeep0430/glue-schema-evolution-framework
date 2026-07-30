"""Shared fixtures. Every test runs against a temp directory and an in memory DuckDB."""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from schema_guard.config import Settings
from schema_guard.contracts import BACKWARD, Contract, ContractRegistry, FieldContract
from schema_guard.logging_setup import configure_logging
from schema_guard.sink import LandingZone
from schema_guard.types import BOOLEAN, DECIMAL, INT32, INT64, STRING, TIMESTAMP, TypeSpec

configure_logging("CRITICAL", "plain")


@pytest.fixture
def settings(tmp_path: Path) -> Settings:
    s = Settings(
        contract_dir=tmp_path / "contracts",
        seed_dir=tmp_path / "seeds",
        duckdb_path=tmp_path / "wh" / "test.duckdb",
        landing_schema="LANDING",
        artifact_dir=tmp_path / "artifacts",
        psi_threshold=0.25,
        ks_pvalue=0.01,
        drift_min_rows=200,
        psi_bins=10,
        log_level="CRITICAL",
        log_format="plain",
    )
    s.ensure_dirs()
    return s


@pytest.fixture
def zone(settings: Settings):
    with LandingZone(settings.duckdb_path, settings.landing_schema) as z:
        yield z


@pytest.fixture
def contract() -> Contract:
    return Contract(
        dataset="orders_raw",
        version=1,
        fields=(
            FieldContract("order_id", TypeSpec(INT64), nullable=False, drift_check=False),
            FieldContract("account_id", TypeSpec(INT32), nullable=False, drift_check=False),
            FieldContract(
                "amount_usd",
                TypeSpec(DECIMAL, precision=12, scale=2),
                nullable=False,
                unit="USD",
                downstream_reports=("revenue_daily",),
            ),
            FieldContract("currency", TypeSpec(STRING, max_length=3), nullable=False),
            FieldContract(
                "channel",
                TypeSpec(STRING, max_length=16),
                downstream_reports=("channel_mix",),
            ),
            FieldContract("booked_at", TypeSpec(TIMESTAMP), drift_check=False),
            FieldContract("is_refund", TypeSpec(BOOLEAN)),
        ),
        primary_key=("order_id",),
        default_compatibility=BACKWARD,
        description="test fixture",
    )


@pytest.fixture
def registry(settings: Settings, contract: Contract) -> ContractRegistry:
    reg = ContractRegistry(settings.contract_dir)
    reg.save(contract)
    return reg


def make_batch(
    rows: int = 500,
    seed: int = 7,
    amount_multiplier: float = 1.0,
    drop_channel: bool = False,
    big_account_ids: bool = False,
    extra_column: bool = False,
    start: int = 0,
) -> pd.DataFrame:
    """Build a clean batch matching the ``contract`` fixture, with optional mutations."""
    rng = np.random.default_rng(seed)
    account = (
        rng.integers(2_200_000_000, 2_300_000_000, size=rows)
        if big_account_ids
        else rng.integers(1000, 90_000, size=rows)
    )
    data = {
        "order_id": np.arange(start, start + rows),
        "account_id": account,
        "amount_usd": np.round(rng.gamma(2.0, 40.0, size=rows) * amount_multiplier + 1, 2),
        "currency": ["USD"] * rows,
        "booked_at": ["2025-03-01T09:00:00"] * rows,
        "is_refund": ["false"] * rows,
    }
    if not drop_channel:
        data["channel"] = rng.choice(["web", "retail", "partner"], size=rows)
    if extra_column:
        data["loyalty_tier"] = rng.choice(["gold", "silver"], size=rows)
    return pd.DataFrame(data).astype("string")
