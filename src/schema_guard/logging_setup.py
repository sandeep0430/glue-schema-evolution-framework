"""Structured JSON logging with a per process run id.

An ingest run touches several modules (classifier, quarantine, sink). Correlating those
lines after the fact needs a shared id, so every record carries ``run_id`` and any extra
fields passed through ``extra={"context": {...}}``.
"""

from __future__ import annotations

import json
import logging
import os
import sys
import uuid
from datetime import UTC, datetime

_RUN_ID = os.environ.get("SCHEMA_GUARD_RUN_ID") or uuid.uuid4().hex[:12]

_RESERVED = frozenset(logging.LogRecord("", 0, "", 0, "", (), None).__dict__) | {
    "asctime",
    "message",
    "taskName",
}


def run_id() -> str:
    """Return the id shared by every log line emitted in this process."""
    return _RUN_ID


class JsonFormatter(logging.Formatter):
    """Render one JSON object per line, with exception text folded into the object."""

    def format(self, record: logging.LogRecord) -> str:
        payload: dict[str, object] = {
            "ts": datetime.fromtimestamp(record.created, tz=UTC).isoformat(timespec="milliseconds"),
            "level": record.levelname,
            "logger": record.name,
            "run_id": _RUN_ID,
            "message": record.getMessage(),
        }
        context = getattr(record, "context", None)
        if isinstance(context, dict):
            payload.update(context)
        for key, value in record.__dict__.items():
            if key not in _RESERVED and key != "context":
                payload[key] = value
        if record.exc_info:
            payload["exception"] = self.formatException(record.exc_info)
        return json.dumps(payload, default=str)


class PlainFormatter(logging.Formatter):
    """Human readable fallback for interactive debugging."""

    def __init__(self) -> None:
        super().__init__(fmt="%(asctime)s %(levelname)-7s %(name)s :: %(message)s")


def configure_logging(level: str = "INFO", fmt: str = "json") -> logging.Logger:
    """Install a single stderr handler on the ``schema_guard`` logger tree.

    stderr is deliberate: the CLI writes tables and reports to stdout, so logs must not
    interleave with data a caller may be piping.
    """
    logger = logging.getLogger("schema_guard")
    logger.setLevel(getattr(logging, level.upper(), logging.INFO))
    logger.handlers.clear()
    handler = logging.StreamHandler(stream=sys.stderr)
    handler.setFormatter(JsonFormatter() if fmt == "json" else PlainFormatter())
    logger.addHandler(handler)
    logger.propagate = False
    return logger


def get_logger(name: str) -> logging.Logger:
    """Child logger under the configured ``schema_guard`` root."""
    return logging.getLogger(f"schema_guard.{name}")
