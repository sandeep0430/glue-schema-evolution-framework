"""CLI smoke tests over the real demo feeds, plus the HTML report render."""

from __future__ import annotations

import json

import pytest

from schema_guard.cli import EXIT_BLOCKED, EXIT_ERROR, EXIT_OK, build_parser, main
from schema_guard.feeds import DATASETS, available_batches, generate_all


@pytest.fixture
def demo_env(tmp_path, monkeypatch):
    """A throwaway working directory with a small generated feed and no real env."""
    monkeypatch.setenv("SCHEMA_GUARD_CONTRACT_DIR", str(tmp_path / "contracts"))
    monkeypatch.setenv("SCHEMA_GUARD_SEED_DIR", str(tmp_path / "seeds"))
    monkeypatch.setenv("SCHEMA_GUARD_DUCKDB_PATH", str(tmp_path / "wh" / "test.duckdb"))
    monkeypatch.setenv("SCHEMA_GUARD_ARTIFACT_DIR", str(tmp_path / "artifacts"))
    monkeypatch.setenv("SCHEMA_GUARD_LOG_LEVEL", "CRITICAL")
    monkeypatch.setenv("SCHEMA_GUARD_LOG_FORMAT", "plain")
    monkeypatch.setenv("SCHEMA_GUARD_DRIFT_MIN_ROWS", "200")
    generate_all(tmp_path / "seeds" / "batches", rows=800, batches=10)
    return tmp_path


@pytest.fixture
def specs(demo_env, monkeypatch):
    """Point the CLI at the repository's committed spec files."""
    from pathlib import Path

    import schema_guard

    repo_root = Path(schema_guard.__file__).resolve().parents[2]
    target = demo_env / "seeds" / "specs"
    target.mkdir(parents=True, exist_ok=True)
    for spec in (repo_root / "seeds" / "specs").glob("*.yaml"):
        (target / spec.name).write_text(spec.read_text())
    return target


def test_parser_exposes_every_documented_subcommand():
    parser = build_parser()
    actions = [a for a in parser._actions if a.dest == "command"]
    assert actions
    assert {
        "register",
        "ingest",
        "inspect",
        "quarantine",
        "replay",
        "ddl",
    } <= set(actions[0].choices)


def test_flags_work_after_the_subcommand_too(specs):
    assert main(["register", "--dataset", "billing_transactions", "--json"]) == EXIT_OK


def test_seed_generates_every_feed(demo_env):
    assert main(["seed", "--rows", "300", "--batches", "3", "--json"]) == EXIT_OK
    for dataset in DATASETS:
        assert {1, 2, 3} <= set(available_batches(demo_env / "seeds" / "batches", dataset))


def test_register_then_ingest_a_clean_batch(specs, capsys):
    assert main(["--json", "register", "--dataset", "billing_transactions"]) == EXIT_OK
    capsys.readouterr()
    assert (
        main(["--json", "ingest", "--dataset", "billing_transactions", "--batch", "1"]) == EXIT_OK
    )
    payload = json.loads(capsys.readouterr().out)
    assert payload[0]["status"] == "landed"
    assert payload[0]["rows_landed"] > 0


def test_ingest_of_a_breaking_batch_exits_non_zero(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(
        [
            "--json",
            "ingest",
            "--dataset",
            "billing_transactions",
            "--from-batch",
            "1",
            "--to-batch",
            "7",
        ]
    )
    assert code == EXIT_BLOCKED
    payload = json.loads(capsys.readouterr().out)
    blocked = [r for r in payload if r["status"] == "blocked"]
    assert len(blocked) == 1
    assert blocked[0]["batch_id"] == "billing_transactions-b007"
    kinds = [c["kind"] for c in blocked[0]["classification"]["changes"]]
    assert "field_dropped" in kinds


def test_inspect_does_not_land_anything(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(["--json", "inspect", "--dataset", "billing_transactions", "--batch", "3"])
    assert code == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["counts"]["additive_safe"] == 1
    assert payload["is_breaking"] is False


def test_quarantine_list_and_summary(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    main(["ingest", "--dataset", "billing_transactions", "--batch", "1"])
    capsys.readouterr()
    assert main(["--json", "quarantine", "list", "--dataset", "billing_transactions"]) == EXIT_OK
    rows = json.loads(capsys.readouterr().out)
    assert rows
    assert all("rule" in r for r in rows)
    assert main(["--json", "quarantine", "summary", "--dataset", "billing_transactions"]) == EXIT_OK


def test_amend_is_refused_when_it_would_be_breaking(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(
        [
            "--json",
            "amend",
            "--dataset",
            "billing_transactions",
            "--field",
            "currency",
            "--max-length",
            "2",
        ]
    )
    assert code == EXIT_BLOCKED
    payload = json.loads(capsys.readouterr().out)
    assert payload["applied"] is False
    assert payload["verdict"]["changes"][0]["kind"] == "narrowing_breaking"


def test_amend_applies_with_force(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(
        [
            "--json",
            "amend",
            "--dataset",
            "billing_transactions",
            "--field",
            "currency",
            "--max-length",
            "2",
            "--force",
        ]
    )
    assert code == EXIT_OK
    assert json.loads(capsys.readouterr().out)["applied"] is True


def test_amend_needs_at_least_one_change(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    assert (
        main(["--json", "amend", "--dataset", "billing_transactions", "--field", "currency"])
        == EXIT_ERROR
    )
    assert "at least one change" in capsys.readouterr().out


def test_amend_of_an_unknown_field_is_an_error(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(
        [
            "--json",
            "amend",
            "--dataset",
            "billing_transactions",
            "--field",
            "no_such_field",
            "--compatibility",
            "NONE",
        ]
    )
    assert code == EXIT_ERROR
    assert "has no field" in capsys.readouterr().out


def test_the_full_block_amend_replay_story(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    main(["ingest", "--dataset", "billing_transactions", "--all"])
    capsys.readouterr()

    main(["--json", "replay", "--dataset", "billing_transactions"])
    before = json.loads(capsys.readouterr().out)
    assert before["held_pending_amendment"] > 0
    assert before["landed"] == 0

    main(
        [
            "--json",
            "amend",
            "--dataset",
            "billing_transactions",
            "--field",
            "payment_method",
            "--clear-downstream-reports",
        ]
    )
    capsys.readouterr()

    main(["--json", "replay", "--dataset", "billing_transactions"])
    after = json.loads(capsys.readouterr().out)
    assert after["landed"] > 0
    # The currency drift hold is untouched by an amendment to a different column.
    assert "billing_transactions-b009" in after["still_blocked"]


def test_ddl_writes_a_valid_snowflake_artifact(specs, capsys, demo_env):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    assert main(["--json", "ddl", "--dataset", "billing_transactions"]) == EXIT_OK
    payload = json.loads(capsys.readouterr().out)
    assert payload["valid"] is True
    assert payload["statements"] == 3
    written = (demo_env / "artifacts" / "billing_transactions.snowflake.sql").read_text()
    assert "CREATE TABLE IF NOT EXISTS LANDING.billing_transactions" in written


def test_report_renders_a_self_contained_html_file(specs, capsys, demo_env):
    main(["--json", "register", "--dataset", "billing_transactions"])
    main(["ingest", "--dataset", "billing_transactions", "--from-batch", "1", "--to-batch", "8"])
    capsys.readouterr()
    code = main(["--json", "report", "--dataset", "billing_transactions", "--batch", "9"])
    assert code == EXIT_OK
    path = demo_env / "artifacts" / "report_billing_transactions-b009.html"
    html = path.read_text()
    assert "<!doctype html>" in html
    assert "semantic_drift" in html
    assert "amount_usd" in html
    assert "http://" not in html  # nothing is fetched at render time
    assert "blocked" in html


def test_status_reports_versions_and_counts(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    main(["ingest", "--dataset", "billing_transactions", "--batch", "1"])
    capsys.readouterr()
    assert main(["--json", "status"]) == EXIT_OK
    rows = json.loads(capsys.readouterr().out)
    assert rows[0]["dataset"] == "billing_transactions"
    assert rows[0]["landed_rows"] > 0


def test_a_missing_batch_is_a_clear_error(specs, capsys):
    main(["--json", "register", "--dataset", "billing_transactions"])
    capsys.readouterr()
    code = main(["--json", "ingest", "--dataset", "billing_transactions", "--batch", "99"])
    assert code == EXIT_ERROR
    assert "not available" in json.loads(capsys.readouterr().out)["error"]


def test_ingesting_an_unregistered_dataset_is_a_clear_error(specs, capsys):
    code = main(["--json", "ingest", "--dataset", "crm_accounts", "--batch", "1"])
    assert code == EXIT_ERROR
    assert "no contract registered" in json.loads(capsys.readouterr().out)["error"]
