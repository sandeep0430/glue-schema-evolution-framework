"""Structured logging and the environment driven configuration."""

from __future__ import annotations

import json
import logging

import pytest

from schema_guard.config import Settings, load_settings
from schema_guard.logging_setup import (
    JsonFormatter,
    configure_logging,
    get_logger,
    run_id,
)


def test_json_logs_are_one_object_per_line_with_a_run_id(capsys):
    configure_logging("INFO", "json")
    get_logger("test").info("batch landed", extra={"context": {"rows": 42}})
    line = capsys.readouterr().err.strip()
    payload = json.loads(line)
    assert payload["message"] == "batch landed"
    assert payload["rows"] == 42
    assert payload["run_id"] == run_id()
    assert payload["logger"] == "schema_guard.test"
    assert payload["level"] == "INFO"


def test_logs_go_to_stderr_so_stdout_stays_pipeable(capsys):
    configure_logging("INFO", "json")
    get_logger("test").info("hello")
    captured = capsys.readouterr()
    assert captured.out == ""
    assert "hello" in captured.err


def test_exceptions_are_folded_into_the_json_object(capsys):
    configure_logging("ERROR", "json")
    try:
        raise ValueError("boom")
    except ValueError:
        get_logger("test").exception("failed")
    payload = json.loads(capsys.readouterr().err.strip())
    assert "ValueError: boom" in payload["exception"]


def test_plain_format_is_available_for_interactive_use(capsys):
    configure_logging("INFO", "plain")
    get_logger("test").info("readable")
    assert "readable" in capsys.readouterr().err


def test_configure_logging_is_idempotent():
    first = configure_logging("INFO", "json")
    second = configure_logging("INFO", "json")
    assert first is second
    assert len(second.handlers) == 1


def test_formatter_serialises_values_that_json_cannot_handle_natively():
    record = logging.LogRecord(
        "schema_guard.test", logging.INFO, __file__, 1, "msg", (), None
    )
    record.context = {"path": object()}
    assert json.loads(JsonFormatter().format(record))["path"].startswith("<object")


def test_settings_read_every_documented_environment_variable(monkeypatch, tmp_path):
    monkeypatch.setenv("SCHEMA_GUARD_CONTRACT_DIR", str(tmp_path / "c"))
    monkeypatch.setenv("SCHEMA_GUARD_PSI_THRESHOLD", "0.4")
    monkeypatch.setenv("SCHEMA_GUARD_PSI_BINS", "20")
    monkeypatch.setenv("SCHEMA_GUARD_LANDING_SCHEMA", "RAW")
    settings = load_settings()
    assert settings.contract_dir == tmp_path / "c"
    assert settings.psi_threshold == 0.4
    assert settings.psi_bins == 20
    assert settings.landing_schema == "RAW"


def test_a_non_numeric_threshold_fails_loudly(monkeypatch):
    monkeypatch.setenv("SCHEMA_GUARD_PSI_THRESHOLD", "quite_high")
    with pytest.raises(ValueError, match="must be a float"):
        load_settings()


def test_a_non_integer_bin_count_fails_loudly(monkeypatch):
    monkeypatch.setenv("SCHEMA_GUARD_PSI_BINS", "ten")
    with pytest.raises(ValueError, match="must be an int"):
        load_settings()


def test_ensure_dirs_creates_everything_the_pipeline_writes_to(tmp_path):
    settings = Settings(
        contract_dir=tmp_path / "c",
        seed_dir=tmp_path / "s",
        duckdb_path=tmp_path / "wh" / "x.duckdb",
        artifact_dir=tmp_path / "a",
    )
    settings.ensure_dirs()
    assert settings.contract_dir.is_dir()
    assert settings.seed_dir.is_dir()
    assert settings.artifact_dir.is_dir()
    assert settings.duckdb_path.parent.is_dir()


def test_in_memory_duckdb_needs_no_directory(tmp_path):
    settings = Settings(
        contract_dir=tmp_path / "c",
        seed_dir=tmp_path / "s",
        duckdb_path=":memory:",
        artifact_dir=tmp_path / "a",
    )
    settings.ensure_dirs()  # must not try to mkdir a parent for ":memory:"


def test_describe_exposes_no_credentials(tmp_path):
    described = Settings(contract_dir=tmp_path).describe()
    assert "contract_dir" in described
    assert not any("password" in k or "secret" in k or "token" in k for k in described)
