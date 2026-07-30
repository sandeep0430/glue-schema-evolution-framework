"""Render the benchmark results into a PNG for the README.

Reads ``benchmark/results/results.json`` and draws throughput against batch size, with
the contract checking overhead on a second axis as its own series. Nothing is recomputed
here: every value comes from the committed results file.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402
from matplotlib.ticker import FuncFormatter  # noqa: E402

ACCENT = "#1a56db"
BASELINE = "#8a94a6"
OVERHEAD = "#b42318"


def _thousands(value: float, _pos: int) -> str:
    return f"{value:,.0f}"


def render(results_path: Path, out_path: Path) -> Path:
    payload = json.loads(results_path.read_text())
    scales = payload["scales"]
    rows = [s["rows"] for s in scales]
    guarded = [s["guarded_rows_per_sec"] for s in scales]
    baseline = [s["baseline_rows_per_sec"] for s in scales]
    attributed = [s["check_overhead_attributed_pct"] for s in scales]
    wall_clock = [s["check_overhead_wall_clock_pct"] for s in scales]
    specs = payload["specs"]

    # Two stacked panels rather than a twin axis. Overlaying a percentage on a rows per
    # second axis makes the two series look like they cross, which means nothing.
    fig, (top, bottom) = plt.subplots(
        2, 1, figsize=(10, 7.2), dpi=140, sharex=True, gridspec_kw={"height_ratios": [3, 2]}
    )
    fig.patch.set_facecolor("white")

    top.plot(
        rows,
        guarded,
        marker="o",
        color=ACCENT,
        linewidth=2.4,
        label="Guarded ingest (contract checks on)",
    )
    top.plot(
        rows,
        baseline,
        marker="s",
        color=BASELINE,
        linewidth=2.0,
        linestyle="--",
        label="Baseline ingest (schema on read, no checks)",
    )
    for x, y in zip(rows, guarded, strict=True):
        top.annotate(
            f"{y:,}",
            (x, y),
            textcoords="offset points",
            xytext=(0, -18),
            ha="center",
            fontsize=9,
            color=ACCENT,
        )
    for x, y in zip(rows, baseline, strict=True):
        top.annotate(
            f"{y:,}",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            color="#6b7480",
        )
    top.set_ylabel("Throughput (rows per second)")
    top.yaxis.set_major_formatter(FuncFormatter(_thousands))
    top.set_ylim(0, max(baseline) * 1.28)
    top.legend(loc="upper left", frameon=False, fontsize=9)
    _style(top)

    bottom.plot(
        rows,
        attributed,
        marker="^",
        color=OVERHEAD,
        linewidth=2.2,
        label="Attributed: time inside classify plus validate",
    )
    bottom.plot(
        rows,
        wall_clock,
        marker="v",
        color=OVERHEAD,
        linewidth=1.8,
        linestyle=":",
        label="Wall clock: guarded run measured against baseline",
    )
    for x, y in zip(rows, attributed, strict=True):
        bottom.annotate(
            f"{y:.0f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, -18),
            ha="center",
            fontsize=9,
            color=OVERHEAD,
        )
    for x, y in zip(rows, wall_clock, strict=True):
        bottom.annotate(
            f"{y:.0f}%",
            (x, y),
            textcoords="offset points",
            xytext=(0, 10),
            ha="center",
            fontsize=9,
            color=OVERHEAD,
        )
    bottom.set_ylabel("Contract checking\noverhead (percent)")
    bottom.set_xlabel("Batch size (rows per ingest)")
    bottom.set_ylim(0, max(wall_clock) * 1.35)
    bottom.legend(loc="lower right", frameon=False, fontsize=9)
    _style(bottom)

    bottom.set_xscale("log")
    bottom.set_xticks(rows)
    bottom.set_xticklabels([f"{r:,}" for r in rows])

    fig.suptitle(
        "schema_guard ingest throughput and what the contract checking costs",
        fontsize=13.5,
        fontweight="bold",
        x=0.012,
        ha="left",
        y=0.985,
    )
    fig.text(
        0.012,
        0.945,
        f"DuckDB {specs['duckdb']} on {specs['logical_cpus']} logical CPUs, "
        f"{specs['total_memory_gb']} GB RAM. Median of "
        f"{payload['conditions']['repeats_per_scale']} repeats per scale after one "
        "discarded warmup pass.",
        ha="left",
        fontsize=9,
        color="#5b6470",
    )

    fig.tight_layout(rect=(0, 0, 1, 0.93))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_path, facecolor="white")
    plt.close(fig)
    return out_path


def _style(axes) -> None:
    axes.set_facecolor("white")
    axes.grid(True, which="major", axis="y", color="#e4e7eb", linewidth=0.9)
    axes.set_axisbelow(True)
    for spine in ("top", "right"):
        axes.spines[spine].set_visible(False)


def main() -> int:
    root = Path(__file__).resolve().parents[1]
    parser = argparse.ArgumentParser(description="plot schema_guard benchmark results")
    parser.add_argument("--results", default=str(root / "benchmark" / "results" / "results.json"))
    parser.add_argument(
        "--out", default=str(root / "docs" / "screenshots" / "benchmark_throughput.png")
    )
    args = parser.parse_args()
    path = render(Path(args.results), Path(args.out))
    print(f"wrote {path} ({path.stat().st_size:,} bytes)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
