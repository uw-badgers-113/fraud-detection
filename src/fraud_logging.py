"""Small helpers for structured (JSON) logging.

Each log line's message is a JSON object with an "event" name plus fields,
so logs can be searched and loaded into a table. Logs go to stderr; the
business report printed by analyze_fraud.py stays on stdout.
"""
from __future__ import annotations

import json
import logging
import os
import sys


def _to_json_safe(value):
    # numpy / pandas scalars expose .item() to get a plain Python value
    if hasattr(value, "item"):
        return value.item()
    return str(value)


def log_event(logger: logging.Logger, level: int, event: str, **fields) -> None:
    logger.log(level, json.dumps({"event": event, **fields}, default=_to_json_safe))


def configure_logging(level: str | None = None) -> None:
    """Send logs to stderr. Level comes from FRAUD_LOG_LEVEL (default INFO)."""
    level = level or os.environ.get("FRAUD_LOG_LEVEL", "INFO")
    logging.basicConfig(
        level=level.upper(),
        stream=sys.stderr,
        format="%(asctime)s %(levelname)s %(name)s %(message)s",
    )
