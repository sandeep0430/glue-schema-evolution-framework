"""Measure ingest throughput and the cost of contract checking, at three batch sizes.

The interesting number here is not rows per second. It is the honest answer to "what does
the safety cost". Two ingest paths are timed over identical data:

* guarded: transform, classify against the contract (including the drift test), evolve if
  the policy allows it, apply the row rules, land the survivors.
* baseline: transform and land into an all text table with no declared key, with no
  classifier and no row rules. This is what a schema on read pipeline does, and it is not
  a strawman: run the demo batch through it and the duplicated transaction ids and the
  "not_a_number" amounts land without complaint.

The overhead is reported two ways, because they answer different questions:

* attributed: time spent inside classify_batch plus validate_batch as a share of the
  guarded run. This is what a profiler would tell you.
* wall clock: (guarded - baseline) / baseline. This is what an SLA owner feels.

Everything runs locally against DuckDB. No cloud account is used or required.
"""

from __future__ import annotations

import argparse
import json
import platform
import shutil
import statistics
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

import duckdb
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from schema_guard import __version__  # noqa: E402
from schema_guard.config import Settings  # noqa: E402
from schema_guard.feeds import generate_all  # noqa: E402
from schema_guard.logging_setup import configure_logging  # noqa: E402
from schema_guard.pipeline import ingest_batch, register_dataset  # noqa: E402
from schema_guard.sink import LandingZone  # noqa: E402

DATASET = "billing_transactions"
SCALES = (10_000, 100_000, 1_000_000)
REPEATS = 5


def container_specs() -> dict[str, object]:
    return {
        "python": platform.python_version(),
        "platform": platform.platform(),
        "processor": platform.processor() or "unknown",
        "logical_cpus": _cpu_count(),
        "total_memory_gb": _total_memory_gb(),
        "duckdb": duckdb.__version__,
        "pandas": pd.__version__,
        "numpy": np.__version__,
        "schema_guard": __version__,
    }


def _cpu_count() -> int:
    import os

    return os.cpu_count() or 0


def _total_memory_gb() -> float:
    try:
        text = Path("/proc/meminfo").read_text()
        kb = int(next(line for line in text.splitlines() if line.startswith("MemTotal")).split()[1])
        return round(kb / 1024 / 1024, 1)
    except Exception:  # pragma: no cover - non Linux fallback
        return 0.0


def percentile(values: list[float], q: float) -> float:
    return float(np.percentile(values, q)) if values else 0.0


def _one_run(root: Path, seed_dir: Path, batch: pd.DataFrame, rows: int, tag: str, guarded: bool):
    """One isolated ingest into a fresh contract registry and a fresh DuckDB file."""
    workdir = root / f"run_{rows}_{tag}_{'guarded' if guarded else 'baseline'}"
    settings = Settings(
        contract_dir=workdir / "contracts",
        seed_dir=seed_dir,
        duckdb_path=workdir / "wh" / "bench.duckdb",
        artifact_dir=workdir / "artifacts",
    )
    settings.ensure_dirs()
    spec = Path(__file__).resolve().parents[1] / "seeds" / "specs" / f"{DATASET}.yaml"
    register_dataset(settings, spec, batch)
    try:
        with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
            return ingest_batch(
                settings,
                zone,
                DATASET,
                batch.copy(),
                f"{DATASET}-bench-{rows}-{tag}",
                skip_checks=not guarded,
            )
    finally:
        shutil.rmtree(workdir, ignore_errors=True)


def run_scale(root: Path, rows: int, repeats: int) -> dict[str, object]:
    """Ingest one batch of ``rows`` rows ``repeats`` times, guarded and unguarded."""
    seed_dir = root / f"seeds_{rows}"
    generate_all(seed_dir, rows=rows, batches=1)
    batch = pd.read_csv(seed_dir / DATASET / "batch_001.csv", dtype="string")

    # One discarded pass per path. Without it the first recorded run absorbs DuckDB
    # extension loading and pandas import side effects, which on a two CPU container is
    # worth more than the difference being measured.
    _one_run(root, seed_dir, batch, rows, "warmup", True)
    _one_run(root, seed_dir, batch, rows, "warmup", False)

    guarded_total: list[float] = []
    guarded_check: list[float] = []
    guarded_classify: list[float] = []
    guarded_validate: list[float] = []
    guarded_transform: list[float] = []
    guarded_land: list[float] = []
    baseline_total: list[float] = []
    landed = quarantined = 0

    for repeat in range(repeats):
        # Alternate which path runs first so neither systematically pays for the other's
        # cache warming.
        order = (True, False) if repeat % 2 == 0 else (False, True)
        for guarded in order:
            result = _one_run(root, seed_dir, batch, rows, str(repeat), guarded)
            if guarded:
                guarded_total.append(result.total_ms)
                guarded_check.append(result.check_ms)
                guarded_classify.append(result.classify_ms)
                guarded_validate.append(result.validate_ms)
                guarded_transform.append(result.transform_ms)
                guarded_land.append(result.land_ms)
                landed = result.rows_landed
                quarantined = result.rows_quarantined
            else:
                baseline_total.append(result.total_ms)

    guarded_median = statistics.median(guarded_total)
    baseline_median = statistics.median(baseline_total)
    check_median = statistics.median(guarded_check)

    return {
        "rows": rows,
        "repeats": repeats,
        "rows_landed": landed,
        "rows_quarantined": quarantined,
        "guarded_ms_p50": round(guarded_median, 2),
        "guarded_ms_p95": round(percentile(guarded_total, 95), 2),
        "guarded_ms_p99": round(percentile(guarded_total, 99), 2),
        "guarded_ms_min": round(min(guarded_total), 2),
        "guarded_ms_max": round(max(guarded_total), 2),
        "baseline_ms_p50": round(baseline_median, 2),
        "baseline_ms_p95": round(percentile(baseline_total, 95), 2),
        "check_ms_p50": round(check_median, 2),
        "classify_ms_p50": round(statistics.median(guarded_classify), 2),
        "validate_ms_p50": round(statistics.median(guarded_validate), 2),
        "transform_ms_p50": round(statistics.median(guarded_transform), 2),
        "land_ms_p50": round(statistics.median(guarded_land), 2),
        "guarded_rows_per_sec": round(rows / (guarded_median / 1000.0)),
        "baseline_rows_per_sec": round(rows / (baseline_median / 1000.0)),
        "check_overhead_attributed_pct": round(100.0 * check_median / guarded_median, 1),
        "check_overhead_wall_clock_pct": round(
            100.0 * (guarded_median - baseline_median) / baseline_median, 1
        ),
    }


def main() -> int:
    parser = argparse.ArgumentParser(description="schema_guard ingest benchmark")
    parser.add_argument("--scales", type=int, nargs="+", default=list(SCALES))
    parser.add_argument("--repeats", type=int, default=REPEATS)
    parser.add_argument(
        "--out", default=str(Path(__file__).resolve().parent / "results" / "results.json")
    )
    args = parser.parse_args()

    configure_logging("ERROR", "plain")
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    workroot = out_path.parent / "_work"
    shutil.rmtree(workroot, ignore_errors=True)
    workroot.mkdir(parents=True, exist_ok=True)

    started = time.time()
    scales = []
    for rows in args.scales:
        print(f"running {rows:,} rows x {args.repeats} repeats ...", flush=True)
        scale = run_scale(workroot, rows, args.repeats)
        print(
            f"  guarded p50 {scale['guarded_ms_p50']:,.0f} ms "
            f"({scale['guarded_rows_per_sec']:,} rows/sec), "
            f"checks {scale['check_overhead_attributed_pct']}% attributed, "
            f"{scale['check_overhead_wall_clock_pct']}% wall clock",
            flush=True,
        )
        scales.append(scale)

    payload = {
        "generated_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "duration_s": round(time.time() - started, 1),
        "dataset": DATASET,
        "conditions": {
            "engine": "duckdb, single process, local file database",
            "batch_source": "CSV read with pandas, dtype=string, no type inference on read",
            "guarded_path": (
                "transform, classify against the contract, evolve, row rules, "
                "merge on the declared primary key into typed columns"
            ),
            "baseline_path": (
                "transform, append into an all text table with no declared key: no "
                "classifier, no row rules, nothing that can reject a value"
            ),
            "repeats_per_scale": args.repeats,
            "warmup": "one discarded pass per path per scale",
            "reported_statistic": "median of repeats for p50, numpy percentile for p95 and p99",
        },
        "specs": container_specs(),
        "scales": scales,
    }
    out_path.write_text(json.dumps(payload, indent=2) + "\n")
    shutil.rmtree(workroot, ignore_errors=True)

    write_summary(out_path.parent / "README.md", payload)
    print(f"\nwrote {out_path} and {out_path.parent / 'README.md'}")
    return 0


def write_summary(path: Path, payload: dict) -> None:
    specs = payload["specs"]
    lines = [
        "# Benchmark results",
        "",
        f"Generated {payload['generated_at']} in {payload['duration_s']} s of wall clock.",
        "Raw numbers live in `results.json` in this directory; this file is derived from it.",
        "",
        "## Conditions",
        "",
        f"- Engine: {payload['conditions']['engine']}",
        f"- Dataset: `{payload['dataset']}`, generated by `schema_guard.feeds`",
        f"- Batch source: {payload['conditions']['batch_source']}",
        f"- Guarded path: {payload['conditions']['guarded_path']}",
        f"- Baseline path: {payload['conditions']['baseline_path']}",
        f"- Repeats per scale: {payload['conditions']['repeats_per_scale']} "
        f"({payload['conditions']['warmup']})",
        f"- Container: {specs['logical_cpus']} logical CPUs, "
        f"{specs['total_memory_gb']} GB RAM, {specs['platform']}",
        f"- Versions: python {specs['python']}, duckdb {specs['duckdb']}, "
        f"pandas {specs['pandas']}, numpy {specs['numpy']}",
        "",
        "## Throughput and latency",
        "",
        "| Rows | Guarded p50 (ms) | p95 (ms) | p99 (ms) | Guarded rows/sec | "
        "Baseline p50 (ms) | Baseline rows/sec |",
        "| ---: | ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scale in payload["scales"]:
        lines.append(
            f"| {scale['rows']:,} | {scale['guarded_ms_p50']:,.0f} | "
            f"{scale['guarded_ms_p95']:,.0f} | {scale['guarded_ms_p99']:,.0f} | "
            f"{scale['guarded_rows_per_sec']:,} | {scale['baseline_ms_p50']:,.0f} | "
            f"{scale['baseline_rows_per_sec']:,} |"
        )
    lines += [
        "",
        "## What the safety costs",
        "",
        "| Rows | Contract checks (ms) | of which classify | of which row rules | "
        "Attributed overhead | Wall clock overhead vs baseline |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scale in payload["scales"]:
        lines.append(
            f"| {scale['rows']:,} | {scale['check_ms_p50']:,.0f} | "
            f"{scale['classify_ms_p50']:,.0f} | {scale['validate_ms_p50']:,.0f} | "
            f"{scale['check_overhead_attributed_pct']}% | "
            f"{scale['check_overhead_wall_clock_pct']}% |"
        )
    lines += [
        "",
        "Attributed overhead is the share of the guarded run spent inside `classify_batch`",
        "plus `validate_batch`. Wall clock overhead is the guarded run measured against the",
        "same batch ingested with both switched off.",
        "",
        "## Stage breakdown of the guarded run",
        "",
        "| Rows | Transform (ms) | Contract checks (ms) | Land (ms) | Rows landed | "
        "Rows quarantined |",
        "| ---: | ---: | ---: | ---: | ---: | ---: |",
    ]
    for scale in payload["scales"]:
        lines.append(
            f"| {scale['rows']:,} | {scale['transform_ms_p50']:,.0f} | "
            f"{scale['check_ms_p50']:,.0f} | {scale['land_ms_p50']:,.0f} | "
            f"{scale['rows_landed']:,} | {scale['rows_quarantined']:,} |"
        )
    lines.append("")
    path.write_text("\n".join(lines) + "\n")


if __name__ == "__main__":
    raise SystemExit(main())
