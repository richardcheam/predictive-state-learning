"""Append-only JSONL attempt ledger with credential/secret sanitization."""

from datetime import datetime
import json
from pathlib import Path
import re

REQUIRED_FIELDS = (
    "utc",
    "run_id",
    "attempt_id",
    "parent_attempt",
    "protocol_sha256",
    "input_sha256",
    "route",
    "quoted_max_usd",
    "cumulative_usd",
    "deadline_utc",
    "config_sha256",
    "operation_id",
    "disposition",
    "evidence_uri",
    "cleanup_verified",
    "skipped_options",
)

FORBIDDEN_KEY_SUBSTRINGS = (
    "secret",
    "token",
    "password",
    "credential",
    "private_key",
    "cookie",
    "authorization",
)

SECRET_VALUE_PATTERNS = (
    re.compile(r"GOCSPX-[A-Za-z0-9_-]+"),
    re.compile(r"ya29\.[A-Za-z0-9._-]+"),
    re.compile(r"AIza[0-9A-Za-z_-]{20,}"),
)


def _check_iso_utc(value: object, field: str) -> None:
    if not isinstance(value, str) or not (value.endswith("Z") or value.endswith("+00:00")):
        raise ValueError(f"Expected UTC ISO-8601 timestamp for {field}")
    datetime.fromisoformat(value.replace("Z", "+00:00"))


def _scan_secrets(obj: object) -> None:
    if isinstance(obj, dict):
        for key, value in obj.items():
            lowered = str(key).lower()
            if any(bad in lowered for bad in FORBIDDEN_KEY_SUBSTRINGS):
                raise ValueError(f"Forbidden credential key in ledger event: {key!r}")
            _scan_secrets(value)
    elif isinstance(obj, list):
        for item in obj:
            _scan_secrets(item)
    elif isinstance(obj, str):
        for pat in SECRET_VALUE_PATTERNS:
            if pat.search(obj):
                raise ValueError("Forbidden credential/token value in ledger event")


def validate_event(event: dict) -> dict:
    if not isinstance(event, dict):
        raise ValueError("Ledger event must be a dict")
    missing = [field for field in REQUIRED_FIELDS if field not in event]
    if missing:
        raise ValueError(f"Missing required ledger fields: {missing}")
    _check_iso_utc(event["utc"], "utc")
    _check_iso_utc(event["deadline_utc"], "deadline_utc")
    for cost_field in ("quoted_max_usd", "cumulative_usd"):
        val = event[cost_field]
        if isinstance(val, bool) or not isinstance(val, (int, float)) or val < 0:
            raise ValueError(f"Invalid non-negative cost for {cost_field}")
    if not isinstance(event["cleanup_verified"], bool):
        raise ValueError("cleanup_verified must be a bool")
    if not isinstance(event["skipped_options"], list):
        raise ValueError("skipped_options must be a list")
    _scan_secrets(event)
    return event


def append_event(path: Path, event: dict) -> dict:
    validated = validate_event(event)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as stream:
        stream.write(json.dumps(validated, sort_keys=True) + "\n")
    return validated


def read_events(path: Path) -> list[dict]:
    if not path.exists():
        return []
    events = []
    for line in path.read_text(encoding="utf-8").splitlines():
        if line.strip():
            events.append(validate_event(json.loads(line)))
    return events
