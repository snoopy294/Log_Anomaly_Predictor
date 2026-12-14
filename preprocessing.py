"""Shared event schema, validation and tokenization.

This module is the single definition of what a detector event is. Training
(new.py), the dataset adapters, the serving runtime (detector_bundle.py) and
the Flask API (backend.py) all import from here, so serving no longer depends
on the training entry point. It deliberately imports neither TensorFlow nor
the training pipeline.
"""

from __future__ import annotations

import math
import numbers
from datetime import datetime, timezone

import numpy as np
import pandas as pd

def epoch_ns(values) -> np.ndarray:
    """UTC instants as int64 nanoseconds since the epoch, whatever the stored unit.

    pandas 3 keeps parsed datetimes at the resolution it inferred (often
    microseconds), so ``astype("int64")`` returns a unit that depends on how
    the column was built. Every integer time in the pipeline goes through here
    and is decoded with an explicit ``unit="ns"``.
    """
    stamps = pd.to_datetime(pd.Series(values) if not isinstance(values, pd.Series) else values, utc=True)
    if stamps.isna().any():
        raise ValueError("cannot convert missing timestamps to epoch nanoseconds")
    return stamps.dt.as_unit("ns").to_numpy("datetime64[ns]").view(np.int64)


# Versioned event schema. Bump the version whenever a field's meaning changes;
# a bundle records the schema it was trained on and the server refuses a bundle
# whose schema it does not implement.
EVENT_SCHEMA_VERSION = "clean-v1"

EVENT_SCHEMA = {
    "version": EVENT_SCHEMA_VERSION,
    "fields": {
        "entity_id": {
            "required": True, "type": "string",
            "meaning": "The host whose behaviour is modelled. For the CICIDS adapters this is the "
                       "flow's Destination IP (the service being contacted).",
        },
        "event_type": {
            "required": True, "type": "string",
            "meaning": "Protocol plus destination-port class, e.g. TCP_WELL_KNOWN, UDP_EPHEMERAL, "
                       "P0_WELL_KNOWN (non-TCP/UDP).",
        },
        "dst_id": {
            "required": False, "type": "string", "default": "",
            "meaning": "The peer on the other side of the flow. For the CICIDS adapters this is "
                       "the flow's Source IP.",
        },
        "bytes": {
            "required": False, "type": "number >= 0", "default": 0,
            "meaning": "Total bytes in the flow (forward + backward).",
        },
        "timestamp": {
            "required": False, "type": "ISO-8601 string",
            "meaning": "Event time; interpreted as UTC when no offset is given. Defaults to the "
                       "server's receive time.",
        },
    },
}

# Event schema of bundles written before bundles recorded one. Those bundles
# were trained on cicids_to_clean.py output, which is exactly clean-v1.
LEGACY_BUNDLE_EVENT_SCHEMA = EVENT_SCHEMA_VERSION
SUPPORTED_EVENT_SCHEMAS = {EVENT_SCHEMA_VERSION}

MAX_ID_LENGTH = 256
SCHEMA_FIELDS = ("entity_id", "event_type", "dst_id", "bytes", "timestamp")


class EventValidationError(ValueError):
    """The event does not satisfy the schema. Carries the offending field."""

    def __init__(self, field: str, message: str):
        super().__init__(f"{field}: {message}")
        self.field = field


def _identifier(raw: dict, field: str, *, required: bool) -> str:
    if field not in raw:
        if required:
            raise EventValidationError(field, "is required")
        return ""
    value = raw[field]
    if isinstance(value, bool) or not isinstance(value, (str, numbers.Integral, np.integer)):
        raise EventValidationError(field, f"must be a string, got {type(value).__name__}")
    # Values are validated, never rewritten: training tokenizes the raw
    # string, so serving must too or the same event would get another token.
    text = str(value)
    if required and not text.strip():
        raise EventValidationError(field, "must not be empty")
    if len(text) > MAX_ID_LENGTH:
        raise EventValidationError(field, f"must be at most {MAX_ID_LENGTH} characters")
    return text


def _byte_count(raw: dict) -> float:
    if "bytes" not in raw:
        return 0.0
    value = raw["bytes"]
    if isinstance(value, bool) or not isinstance(value, (numbers.Real, np.number)):
        raise EventValidationError("bytes", f"must be a number, got {type(value).__name__}")
    number = float(value)
    if not math.isfinite(number):
        raise EventValidationError("bytes", "must be finite")
    if number < 0:
        raise EventValidationError("bytes", "must be >= 0")
    return number


def _timestamp(raw: dict, now: pd.Timestamp | None) -> pd.Timestamp:
    value = raw.get("timestamp")
    if value is None or (isinstance(value, str) and not value.strip()):
        return now if now is not None else pd.Timestamp(datetime.now(timezone.utc))
    if isinstance(value, pd.Timestamp):
        parsed = value
    elif isinstance(value, (str, datetime)):
        try:
            parsed = pd.Timestamp(value)
        except (ValueError, TypeError) as exc:
            raise EventValidationError("timestamp", "must be an ISO-8601 time") from exc
    else:
        raise EventValidationError("timestamp", f"must be an ISO-8601 string, got {type(value).__name__}")
    if pd.isna(parsed):
        raise EventValidationError("timestamp", "must be an ISO-8601 time")
    return parsed.tz_localize("UTC") if parsed.tzinfo is None else parsed.tz_convert("UTC")


def normalize_event(raw, *, keep_extra: bool = True, now: pd.Timestamp | None = None) -> dict:
    """Validate a whole event against the schema and return a normalized copy.

    Raises EventValidationError before anything else happens, so callers can
    validate first and only then touch state. With keep_extra=False only the
    schema fields are kept (the API uses this so clients cannot store
    arbitrary payloads in server memory); offline scoring keeps Label etc.
    """
    if not isinstance(raw, dict):
        raise EventValidationError("event", "must be a JSON object")
    event = dict(raw) if keep_extra else {}
    event["entity_id"] = _identifier(raw, "entity_id", required=True)
    event["event_type"] = _identifier(raw, "event_type", required=True)
    event["dst_id"] = _identifier(raw, "dst_id", required=False)
    event["bytes"] = _byte_count(raw)
    event["timestamp"] = _timestamp(raw, now)
    return event


# -----------------------------
# Tokenization (fitted pieces come from the bundle)
# -----------------------------
def bucket_dst(dst: str, keep_set: set) -> str:
    s = "" if dst is None else str(dst)
    return f"DST={s}" if s in keep_set else "DST=OTHER"


def bucket_bytes(b: float, edges: np.ndarray) -> str:
    x = np.log1p(max(0.0, float(b)))
    idx = int(np.searchsorted(edges, x, side="right") - 1)
    idx = max(0, min(idx, len(edges) - 2))
    return f"BYTES_Q{idx}"


def token_string(event: dict, destinations: set, edges: np.ndarray) -> str:
    return f"{event['event_type']}|{bucket_dst(event['dst_id'], destinations)}|{bucket_bytes(event['bytes'], edges)}"


def event_types_from_vocabulary(vocabulary) -> list[str]:
    """The event_type values a bundle actually knows (anything else maps to UNK)."""
    return sorted({str(token).split("|", 1)[0] for token in vocabulary})
