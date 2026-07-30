"""Runtime configuration for schema_guard.

Everything the package needs to find on disk or tune at runtime is resolved here from
environment variables. No module below this one reads ``os.environ`` directly, so a test
can build a ``Settings`` instance pointing at a temp directory and the whole pipeline
follows it.
"""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

ENV_PREFIX = "SCHEMA_GUARD_"


def _env(name: str, default: str) -> str:
    return os.environ.get(ENV_PREFIX + name, default)


def _env_float(name: str, default: float) -> float:
    raw = _env(name, str(default))
    try:
        return float(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"{ENV_PREFIX}{name} must be a float, got {raw!r}") from exc


def _env_int(name: str, default: int) -> int:
    raw = _env(name, str(default))
    try:
        return int(raw)
    except ValueError as exc:  # pragma: no cover - defensive
        raise ValueError(f"{ENV_PREFIX}{name} must be an int, got {raw!r}") from exc


@dataclass(frozen=True)
class Settings:
    """Immutable snapshot of the environment the pipeline runs against."""

    contract_dir: Path = field(default_factory=lambda: Path(_env("CONTRACT_DIR", "contracts")))
    seed_dir: Path = field(default_factory=lambda: Path(_env("SEED_DIR", "seeds")))
    duckdb_path: Path = field(
        default_factory=lambda: Path(_env("DUCKDB_PATH", "warehouse/schema_guard.duckdb"))
    )
    landing_schema: str = field(default_factory=lambda: _env("LANDING_SCHEMA", "LANDING"))
    artifact_dir: Path = field(default_factory=lambda: Path(_env("ARTIFACT_DIR", "artifacts")))

    psi_threshold: float = field(default_factory=lambda: _env_float("PSI_THRESHOLD", 0.25))
    ks_pvalue: float = field(default_factory=lambda: _env_float("KS_PVALUE", 0.01))
    drift_min_rows: int = field(default_factory=lambda: _env_int("DRIFT_MIN_ROWS", 200))
    psi_bins: int = field(default_factory=lambda: _env_int("PSI_BINS", 10))

    log_level: str = field(default_factory=lambda: _env("LOG_LEVEL", "INFO"))
    log_format: str = field(default_factory=lambda: _env("LOG_FORMAT", "json"))

    def ensure_dirs(self) -> None:
        """Create every directory the pipeline writes to. Safe to call repeatedly."""
        for path in (self.contract_dir, self.seed_dir, self.artifact_dir):
            path.mkdir(parents=True, exist_ok=True)
        if str(self.duckdb_path) != ":memory:":
            self.duckdb_path.parent.mkdir(parents=True, exist_ok=True)

    def describe(self) -> dict[str, str]:
        """Config values safe to print or log. No credentials exist in this project."""
        return {
            "contract_dir": str(self.contract_dir),
            "seed_dir": str(self.seed_dir),
            "duckdb_path": str(self.duckdb_path),
            "landing_schema": self.landing_schema,
            "artifact_dir": str(self.artifact_dir),
            "psi_threshold": str(self.psi_threshold),
            "ks_pvalue": str(self.ks_pvalue),
            "drift_min_rows": str(self.drift_min_rows),
            "psi_bins": str(self.psi_bins),
        }


def load_settings() -> Settings:
    """Build a Settings from the current process environment."""
    return Settings()
