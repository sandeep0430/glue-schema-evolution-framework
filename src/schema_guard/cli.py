"""Command line interface.

Subcommands map one to one onto the operational tasks: seed the demo feeds, register a
contract, ingest a batch, inspect what a batch would do before running it, look at the
quarantine queue, amend a contract, replay what quarantine is holding, and emit DDL.

Everything writes human readable tables to stdout by default and JSON with ``--json``,
because the first is for a person on a call and the second is for a scheduler.
"""

from __future__ import annotations

import argparse
import json
import sys
from dataclasses import replace
from pathlib import Path

import pandas as pd
from rich.console import Console
from rich.table import Table

from . import __version__
from .classifier import BLOCK, classify_batch, classify_contracts
from .config import Settings, load_settings
from .contracts import COMPATIBILITY_MODES, Contract, ContractError, ContractRegistry
from .ddl import TARGET_DIALECT, contract_ddl_script, is_valid
from .feeds import DATASETS, available_batches, batch_id, generate_all, load_batch
from .logging_setup import configure_logging, run_id
from .pipeline import (
    ingest_batch,
    reference_frame,
    register_dataset,
    replay_quarantine,
)
from .quarantine import STATUS_OPEN, QuarantineStore
from .report import render_report, write_report
from .sink import LandingZone
from .types import TypeSpec

console = Console()

EXIT_OK = 0
EXIT_BLOCKED = 2
EXIT_ERROR = 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(
        prog="schema-guard",
        description=(
            "Contract driven ingestion: classify upstream schema changes, evolve what is "
            "safe, quarantine what is not."
        ),
    )
    parser.add_argument("--version", action="version", version=f"schema-guard {__version__}")
    parser.add_argument("--json", action="store_true", help="emit machine readable JSON")
    parser.add_argument(
        "--log-level", default=None, help="override SCHEMA_GUARD_LOG_LEVEL for this run"
    )

    # The same two flags are attached to every subcommand so both orderings work.
    # argparse otherwise rejects `schema-guard ingest --json`, which is the order every
    # person actually types. SUPPRESS keeps the child from resetting the parent value.
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--json", action="store_true", default=argparse.SUPPRESS)
    common.add_argument("--log-level", default=argparse.SUPPRESS)

    sub = parser.add_subparsers(dest="command", required=True)

    seed = sub.add_parser("seed", parents=[common], help="generate the five demo source feeds")
    seed.add_argument("--rows", type=int, default=2000, help="rows per batch")
    seed.add_argument("--batches", type=int, default=10, help="batches per dataset")

    register = sub.add_parser(
        "register", parents=[common], help="register contract v1 from a spec and a batch"
    )
    register.add_argument("--dataset", required=True)
    register.add_argument("--spec", default=None, help="defaults to seeds/specs/<dataset>.yaml")
    register.add_argument("--batch", type=int, default=1, help="batch used to infer types")
    register.add_argument(
        "--overwrite",
        action="store_true",
        help="discard every existing contract version for this dataset and start at v1",
    )

    ingest = sub.add_parser(
        "ingest", parents=[common], help="ingest one batch, a range, or every batch"
    )
    ingest.add_argument("--dataset", required=True)
    ingest.add_argument("--batch", type=int, default=None)
    ingest.add_argument("--from-batch", type=int, default=None)
    ingest.add_argument("--to-batch", type=int, default=None)
    ingest.add_argument("--all", action="store_true", help="ingest every available batch")

    inspect = sub.add_parser(
        "inspect",
        parents=[common],
        help="classify a batch against the contract without landing anything",
    )
    inspect.add_argument("--dataset", required=True)
    inspect.add_argument("--batch", type=int, required=True)

    quarantine = sub.add_parser("quarantine", parents=[common], help="inspect the quarantine lane")
    qsub = quarantine.add_subparsers(dest="quarantine_command", required=True)
    qlist = qsub.add_parser("list", parents=[common], help="list quarantined rows")
    qlist.add_argument("--dataset", default=None)
    qlist.add_argument("--status", default=STATUS_OPEN, choices=["open", "replayed", "all"])
    qlist.add_argument("--batch-id", default=None)
    qlist.add_argument("--limit", type=int, default=20)
    qsummary = qsub.add_parser("summary", parents=[common], help="row counts grouped by rule")
    qsummary.add_argument("--dataset", default=None)

    amend = sub.add_parser(
        "amend", parents=[common], help="write a new contract version with an edited field"
    )
    amend.add_argument("--dataset", required=True)
    amend.add_argument("--field", required=True)
    amend.add_argument("--compatibility", default=None, choices=sorted(COMPATIBILITY_MODES))
    amend.add_argument("--logical-type", default=None)
    amend.add_argument("--max-length", type=int, default=None)
    amend.add_argument(
        "--clear-downstream-reports",
        action="store_true",
        help="remove the downstream consumer guard so the field may be dropped",
    )
    amend.add_argument("--nullable", default=None, choices=["true", "false"])
    amend.add_argument("--note", default="", help="why this amendment was made")
    amend.add_argument(
        "--force", action="store_true", help="apply even if the amendment is breaking"
    )

    replay = sub.add_parser(
        "replay", parents=[common], help="re-drive open quarantine rows through validation"
    )
    replay.add_argument("--dataset", required=True)
    replay.add_argument("--batch-id", default=None)

    ddl = sub.add_parser("ddl", parents=[common], help="emit DDL for the current contract")
    ddl.add_argument("--dataset", required=True)
    ddl.add_argument("--dialect", default=TARGET_DIALECT)
    ddl.add_argument("--version", type=int, default=None)
    ddl.add_argument("--out", default=None, help="defaults to <artifact_dir>/<dataset>.sql")

    report = sub.add_parser(
        "report", parents=[common], help="ingest a batch and write the HTML inspection report"
    )
    report.add_argument("--dataset", required=True)
    report.add_argument("--batch", type=int, required=True)
    report.add_argument("--out", default=None)

    status = sub.add_parser(
        "status", parents=[common], help="contract versions and landed row counts"
    )
    status.add_argument("--dataset", default=None)

    return parser


def main(argv: list[str] | None = None) -> int:
    parser = build_parser()
    args = parser.parse_args(argv)
    settings = load_settings()
    configure_logging(args.log_level or settings.log_level, settings.log_format)
    settings.ensure_dirs()

    try:
        return _dispatch(args, settings)
    except (ContractError, FileNotFoundError, ValueError) as exc:
        if args.json:
            print(json.dumps({"error": str(exc), "run_id": run_id()}))
        else:
            console.print(f"[bold red]error[/bold red] {exc}")
        return EXIT_ERROR


def _dispatch(args: argparse.Namespace, settings: Settings) -> int:
    command = args.command
    if command == "seed":
        return _cmd_seed(args, settings)
    if command == "register":
        return _cmd_register(args, settings)
    if command == "ingest":
        return _cmd_ingest(args, settings)
    if command == "inspect":
        return _cmd_inspect(args, settings)
    if command == "quarantine":
        return _cmd_quarantine(args, settings)
    if command == "amend":
        return _cmd_amend(args, settings)
    if command == "replay":
        return _cmd_replay(args, settings)
    if command == "ddl":
        return _cmd_ddl(args, settings)
    if command == "report":
        return _cmd_report(args, settings)
    if command == "status":
        return _cmd_status(args, settings)
    raise ValueError(f"unknown command {command!r}")  # pragma: no cover


# ------------------------------------------------------------------------- commands


def _cmd_seed(args: argparse.Namespace, settings: Settings) -> int:
    out = settings.seed_dir / "batches"
    plans = generate_all(out, rows=args.rows, batches=args.batches)
    if args.json:
        print(json.dumps({"batches_written": len(plans), "path": str(out)}))
        return EXIT_OK
    table = Table(title=f"generated {len(plans)} batches into {out}")
    table.add_column("dataset")
    table.add_column("batch", justify="right")
    table.add_column("rows", justify="right")
    table.add_column("what changes")
    for plan in plans:
        if plan.note == "steady state" and plan.dataset != DATASETS[0]:
            continue
        table.add_row(plan.dataset, str(plan.batch), f"{plan.rows:,}", plan.note)
    console.print(table)
    return EXIT_OK


def _cmd_register(args: argparse.Namespace, settings: Settings) -> int:
    spec = Path(args.spec) if args.spec else settings.seed_dir / "specs" / f"{args.dataset}.yaml"
    batch = load_batch(settings.seed_dir / "batches", args.dataset, args.batch)
    contract = register_dataset(settings, spec, batch, overwrite=args.overwrite)
    if args.json:
        print(json.dumps(contract.to_dict()))
        return EXIT_OK
    console.print(
        f"[bold green]registered[/bold green] {contract.dataset} v{contract.version} "
        f"({len(contract.fields)} fields, default policy {contract.default_compatibility})"
    )
    console.print(_contract_table(contract))
    return EXIT_OK


def _cmd_ingest(args: argparse.Namespace, settings: Settings) -> int:
    batches = _resolve_batches(args, settings)
    results = []
    exit_code = EXIT_OK
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        for number in batches:
            frame = load_batch(settings.seed_dir / "batches", args.dataset, number)
            result = ingest_batch(
                settings, zone, args.dataset, frame, batch_id(args.dataset, number)
            )
            results.append(result)
            if result.status == "blocked":
                exit_code = EXIT_BLOCKED
    if args.json:
        print(json.dumps([r.to_dict() for r in results]))
        return exit_code
    console.print(_ingest_table(results))
    for result in results:
        if result.status == "blocked":
            console.print(
                f"\n[bold red]batch {result.batch_id} did not land.[/bold red] "
                f"{result.rows_in:,} rows are in quarantine."
            )
            console.print(_change_table(result.classification.changes))
    return exit_code


def _cmd_inspect(args: argparse.Namespace, settings: Settings) -> int:
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load(args.dataset)
    frame = load_batch(settings.seed_dir / "batches", args.dataset, args.batch)
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        reference = reference_frame(zone, args.dataset)
        result = classify_batch(contract, frame, settings, reference=reference)
    if args.json:
        print(json.dumps(result.to_dict()))
    else:
        console.print(
            f"[bold]{args.dataset}[/bold] batch {args.batch} vs contract v{contract.version}: "
            f"{len(result.changes)} change(s), "
            + ("[bold red]breaking[/bold red]" if result.is_breaking else "[green]clean[/green]")
        )
        console.print(_change_table(result.changes))
    return EXIT_BLOCKED if result.is_breaking else EXIT_OK


def _cmd_quarantine(args: argparse.Namespace, settings: Settings) -> int:
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        store = QuarantineStore(zone)
        if args.quarantine_command == "summary":
            frame = store.rule_breakdown(args.dataset)
            if args.json:
                print(frame.to_json(orient="records", date_format="iso"))
                return EXIT_OK
            console.print(_frame_table(frame, "quarantine by rule"))
            return EXIT_OK

        status = None if args.status == "all" else args.status
        frame = store.list(
            dataset=args.dataset, status=status, batch_id=args.batch_id, limit=args.limit
        )
        if args.json:
            print(frame.to_json(orient="records", date_format="iso"))
            return EXIT_OK
        if frame.empty:
            console.print("quarantine is empty for this filter")
            return EXIT_OK
        display = frame[["dataset", "batch_id", "rule", "scope", "status", "raw_payload"]].copy()
        display["raw_payload"] = display["raw_payload"].str.slice(0, 68) + "..."
        console.print(_frame_table(display, f"quarantine ({len(frame)} shown)"))
        console.print(
            "\nreplay after amending the contract: "
            f"[bold]schema-guard replay --dataset {args.dataset or '<dataset>'}[/bold]"
        )
    return EXIT_OK


def _cmd_amend(args: argparse.Namespace, settings: Settings) -> int:
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load(args.dataset)
    target = contract.field(args.field)
    if target is None:
        raise ContractError(
            f"{args.dataset} v{contract.version} has no field {args.field!r}; "
            f"fields are {list(contract.field_names)}"
        )

    updates: dict[str, object] = {}
    if args.compatibility:
        updates["compatibility"] = args.compatibility
    if args.clear_downstream_reports:
        updates["downstream_reports"] = ()
    if args.nullable is not None:
        updates["nullable"] = args.nullable == "true"
    if args.logical_type or args.max_length is not None:
        updates["type"] = TypeSpec(
            logical_type=args.logical_type or target.type.logical_type,
            max_length=args.max_length if args.max_length is not None else target.type.max_length,
            precision=target.type.precision,
            scale=target.type.scale,
        )
    if not updates:
        raise ContractError("amend needs at least one change; see --help")

    amended_field = replace(target, **updates)
    fields = tuple(amended_field if f.name == args.field else f for f in contract.fields)
    proposed = contract.with_fields(fields, note=args.note or f"amend {args.field}")
    verdict = classify_contracts(contract, proposed)

    if verdict.is_breaking and not args.force:
        if args.json:
            print(json.dumps({"applied": False, "verdict": verdict.to_dict()}))
        else:
            console.print("[bold red]amendment refused[/bold red] under the current policy")
            console.print(_change_table(verdict.changes))
            console.print("re-run with --force if this is intended and reviewed")
        return EXIT_BLOCKED

    registry.save(proposed)
    if args.json:
        print(json.dumps({"applied": True, "contract": proposed.to_dict()}))
    else:
        console.print(
            f"[bold green]amended[/bold green] {proposed.dataset} "
            f"v{contract.version} -> v{proposed.version}: {proposed.evolution_note}"
        )
    return EXIT_OK


def _cmd_replay(args: argparse.Namespace, settings: Settings) -> int:
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        result = replay_quarantine(settings, zone, args.dataset, args.batch_id)
    if args.json:
        print(json.dumps(result.to_dict()))
        return EXIT_OK
    console.print(
        f"[bold]replay {result.replay_batch_id}[/bold]: {result.candidates:,} candidate rows, "
        f"[green]{result.landed:,} landed[/green], "
        f"[yellow]{result.still_failing:,} still failing[/yellow], "
        f"[red]{result.held_pending_amendment:,} held pending a contract amendment[/red]"
    )
    for origin, reason in result.still_blocked.items():
        console.print(f"  [red]{origin}[/red] still blocked by {reason}")
    if result.rule_counts:
        table = Table(title="rows still failing, by rule")
        table.add_column("rule")
        table.add_column("rows", justify="right")
        for rule, count in result.rule_counts.items():
            table.add_row(rule, f"{count:,}")
        console.print(table)
    return EXIT_OK


def _cmd_ddl(args: argparse.Namespace, settings: Settings) -> int:
    registry = ContractRegistry(settings.contract_dir)
    contract = registry.load(args.dataset, args.version)
    script = contract_ddl_script(contract, settings.landing_schema, args.dialect)
    default_out = settings.artifact_dir / f"{args.dataset}.{args.dialect}.sql"
    out = Path(args.out) if args.out else default_out
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(script)
    statements = _sql_statements(script)
    valid = all(is_valid(s, args.dialect) for s in statements)
    if args.json:
        print(json.dumps({"path": str(out), "statements": len(statements), "valid": valid}))
        return EXIT_OK
    console.print(f"[bold green]wrote[/bold green] {out} ({len(statements)} statements)")
    console.print(f"re-parsed as {args.dialect}: {'valid' if valid else 'INVALID'}")
    console.print(script)
    return EXIT_OK if valid else EXIT_ERROR


def _cmd_report(args: argparse.Namespace, settings: Settings) -> int:
    registry = ContractRegistry(settings.contract_dir)
    frame = load_batch(settings.seed_dir / "batches", args.dataset, args.batch)
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        result = ingest_batch(
            settings, zone, args.dataset, frame, batch_id(args.dataset, args.batch)
        )
        contract = registry.load(args.dataset)
        store = QuarantineStore(zone)
        breakdown = store.rule_breakdown(args.dataset)
        history = zone.query(
            f"SELECT batch_id, status, rows_in, rows_landed, rows_quarantined, "
            f"contract_version_in, contract_version_out, total_ms, check_ms "
            f"FROM {zone.schema}.ingest_log WHERE dataset = ? ORDER BY ingested_at",
            [args.dataset],
        )
        html_text = render_report(
            result=result,
            contract=contract,
            quarantine_breakdown=breakdown,
            history=history,
            psi_threshold=settings.psi_threshold,
            ks_pvalue=settings.ks_pvalue,
            contract_dir=str(settings.contract_dir),
        )
    out = Path(args.out) if args.out else settings.artifact_dir / f"report_{result.batch_id}.html"
    write_report(out, html_text)
    if args.json:
        print(json.dumps({"path": str(out), "status": result.status}))
        return EXIT_OK
    console.print(f"[bold green]wrote[/bold green] {out}")
    return EXIT_OK


def _cmd_status(args: argparse.Namespace, settings: Settings) -> int:
    registry = ContractRegistry(settings.contract_dir)
    datasets = [args.dataset] if args.dataset else registry.datasets()
    rows = []
    with LandingZone(settings.duckdb_path, settings.landing_schema) as zone:
        store = QuarantineStore(zone)
        for dataset in datasets:
            contract = registry.load(dataset)
            rows.append(
                {
                    "dataset": dataset,
                    "contract_versions": len(registry.versions(dataset)),
                    "current_version": contract.version,
                    "fields": len(contract.fields),
                    "landed_rows": zone.row_count(dataset),
                    "quarantine_open": store.count(dataset, STATUS_OPEN),
                }
            )
    frame = pd.DataFrame(rows)
    if args.json:
        print(frame.to_json(orient="records", date_format="iso"))
        return EXIT_OK
    console.print(_frame_table(frame, "schema_guard status"))
    return EXIT_OK


# --------------------------------------------------------------------------- helpers


def _resolve_batches(args: argparse.Namespace, settings: Settings) -> list[int]:
    available = available_batches(settings.seed_dir / "batches", args.dataset)
    if not available:
        raise FileNotFoundError(
            f"no batches found for {args.dataset} under {settings.seed_dir / 'batches'}. "
            "Run `schema-guard seed` first."
        )
    if args.all:
        return available
    if args.from_batch is not None or args.to_batch is not None:
        lo = args.from_batch or available[0]
        hi = args.to_batch or available[-1]
        return [b for b in available if lo <= b <= hi]
    if args.batch is not None:
        if args.batch not in available:
            raise FileNotFoundError(f"batch {args.batch} not available; have {available}")
        return [args.batch]
    return [available[0]]


def _contract_table(contract: Contract) -> Table:
    table = Table(title=f"{contract.dataset} v{contract.version}")
    table.add_column("field")
    table.add_column("type")
    table.add_column("null")
    table.add_column("policy")
    table.add_column("downstream reports")
    for f in contract.fields:
        table.add_row(
            f.name,
            f.type.sql_type(),
            "yes" if f.nullable else "no",
            f.compatibility or contract.default_compatibility,
            ", ".join(f.downstream_reports) or "-",
        )
    return table


def _change_table(changes) -> Table:
    table = Table(title="classified changes")
    table.add_column("kind")
    table.add_column("column")
    table.add_column("contract")
    table.add_column("observed")
    table.add_column("action")
    table.add_column("why", overflow="fold", max_width=54)
    for change in changes:
        colour = "red" if change.action == BLOCK else "green"
        # The full sentence lives in the JSON and the HTML report. A terminal table that
        # wraps a 300 character justification over 20 lines is unreadable on a call.
        table.add_row(
            change.kind,
            change.column,
            change.previous_type or "-",
            change.observed_type or "-",
            f"[{colour}]{change.action}[/{colour}]",
            _shorten(change.reason, 150),
        )
    return table


def _ingest_table(results) -> Table:
    table = Table(title="ingest results")
    table.add_column("batch")
    table.add_column("status")
    table.add_column("rows in", justify="right")
    table.add_column("landed", justify="right")
    table.add_column("quarantined", justify="right")
    table.add_column("contract")
    table.add_column("rows/sec", justify="right")
    table.add_column("check %", justify="right")
    for r in results:
        colour = "red" if r.status == "blocked" else "green"
        version = f"v{r.contract_version_in}"
        if r.contract_version_out != r.contract_version_in:
            version += f" -> v{r.contract_version_out}"
        table.add_row(
            r.batch_id,
            f"[{colour}]{r.status}[/{colour}]",
            f"{r.rows_in:,}",
            f"{r.rows_landed:,}",
            f"{r.rows_quarantined:,}",
            version,
            f"{r.rows_per_second:,.0f}",
            f"{r.check_overhead_pct:.1f}",
        )
    return table


def _sql_statements(script: str) -> list[str]:
    """Split a generated script into statements, dropping the comment header."""
    out = []
    for chunk in script.split(";"):
        body = "\n".join(
            line for line in chunk.splitlines() if not line.strip().startswith("--")
        ).strip()
        if body:
            out.append(body)
    return out


def _shorten(text: str, limit: int) -> str:
    return text if len(text) <= limit else text[: limit - 3].rstrip() + "..."


def _frame_table(frame: pd.DataFrame, title: str) -> Table:
    table = Table(title=title)
    for column in frame.columns:
        table.add_column(str(column))
    for row in frame.itertuples(index=False):
        table.add_row(*[str(v) for v in row])
    return table


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
