"""Dataset adapters and label-blind temporal split contracts."""

from __future__ import annotations

import hashlib
from pathlib import Path

import numpy as np
import pandas as pd


BENIGN_LABELS = {"", "0", "benign", "normal", "none", "nan"}
UNSW_REQUIRED = {"Stime", "dstip", "srcip", "proto", "dsport", "sbytes", "dbytes"}
UNSW_EVENT_TYPE_SCHEMES = ("proto_port", "cicids")


def normalize_label(value: object, numeric_label: object | None = None) -> str:
    """Return a stable BENIGN label while retaining named attack families."""
    numeric = pd.to_numeric(pd.Series([numeric_label]), errors="coerce").iloc[0]
    if pd.notna(numeric) and int(numeric) == 0:
        return "BENIGN"
    text = "" if value is None else str(value).strip()
    if text.lower() in BENIGN_LABELS:
        return "BENIGN"
    return text or ("ATTACK" if pd.notna(numeric) and int(numeric) else "BENIGN")


def normalize_labels(values, numeric_labels) -> list[str]:
    """Vectorized ``[normalize_label(v, n) for v, n in zip(values, numeric_labels)]``.

    Converts the numeric column once instead of building a one-element Series
    per row. ``int(x) == 0`` is ``trunc(x) == 0`` for finite x; an infinite
    numeric label raises OverflowError exactly as ``int(inf)`` does. The
    scalar function's final ``"ATTACK"`` branch needs empty text, which the
    benign check already maps to BENIGN, so it never applies.
    """
    numeric = pd.to_numeric(pd.Series(list(numeric_labels), dtype=object), errors="coerce")
    number = numeric.to_numpy(dtype=float, na_value=np.nan)
    if np.isinf(number).any():
        raise OverflowError("cannot convert float infinity to integer")
    text = np.asarray(["" if v is None else str(v).strip() for v in values], dtype=object)
    if len(text) != len(number):
        raise ValueError("values and numeric_labels must have the same length")
    benign = pd.Series(text, dtype=object).str.lower().isin(BENIGN_LABELS).to_numpy()
    benign = benign | (~np.isnan(number) & (np.trunc(number) == 0))
    return np.where(benign, "BENIGN", text).tolist()


def adapt_unsw_nb15(df: pd.DataFrame, *, drop_malformed: bool = True,
                    event_type_scheme: str = "proto_port") -> pd.DataFrame:
    """Adapt the time-bearing UNSW-NB15 release to the detector event schema.

    The commonly distributed pre-split training/testing files omit source and
    destination IPs. They are deliberately rejected: zero-shot/entity behavior
    needs the full release containing ``Stime``, ``srcip`` and ``dstip``.

    ``event_type_scheme="cicids"`` maps protocol/port to the CICIDS port-class
    tokens (``TCP_WELL_KNOWN`` ...) so a frozen CICIDS bundle's vocabulary
    applies; non-numeric ports (e.g. hex ``0x000b``) fall into ``_REGISTERED``
    exactly as CICIDS's own NaN-port rule does.
    """
    if event_type_scheme not in UNSW_EVENT_TYPE_SCHEMES:
        raise ValueError(f"event_type_scheme must be one of {UNSW_EVENT_TYPE_SCHEMES}, "
                         f"got {event_type_scheme!r}")
    source = df.copy()
    source.columns = [str(c).strip() for c in source.columns]
    missing = sorted(UNSW_REQUIRED - set(source.columns))
    if missing:
        raise ValueError(f"UNSW-NB15 missing required full-release columns: {missing}")

    timestamp = pd.to_datetime(pd.to_numeric(source["Stime"], errors="coerce"), unit="s", utc=True)
    sbytes = pd.to_numeric(source["sbytes"], errors="coerce")
    dbytes = pd.to_numeric(source["dbytes"], errors="coerce")
    proto = source["proto"].astype("string").str.strip().str.lower()
    dsport = source["dsport"].astype("string").str.strip()
    attack = source["attack_cat"] if "attack_cat" in source else pd.Series("", index=source.index)
    numeric = source["label"] if "label" in source else pd.Series(np.nan, index=source.index)

    if event_type_scheme == "cicids":
        from cicids_to_clean import event_type_from_proto_dport
        # Plain object strings: nullable-string NA would poison np.select's comparisons.
        event_type = event_type_from_proto_dport(proto.fillna("").astype(str),
                                                 dsport.fillna("").astype(str))
    else:
        event_type = proto + ":" + dsport

    out = pd.DataFrame({
        "timestamp": timestamp,
        "entity_id": source["dstip"].astype("string").str.strip(),
        "dst_id": source["srcip"].astype("string").str.strip(),
        "event_type": event_type,
        "bytes": sbytes + dbytes,
        "Label": normalize_labels(attack, numeric),
    })
    # The full release spells one family two ways; count it once in macro recall.
    out["Label"] = out["Label"].replace({"Backdoors": "Backdoor"})
    malformed = (out["timestamp"].isna() | out["entity_id"].isna() |
                 out["dst_id"].isna() | proto.isna() | dsport.isna() |
                 out["bytes"].isna())
    if malformed.any() and not drop_malformed:
        raise ValueError(f"UNSW-NB15 contains {int(malformed.sum())} malformed required rows")
    out = out.loc[~malformed].copy()
    out["bytes"] = out["bytes"].clip(lower=0).astype(float)
    return out.sort_values("timestamp", kind="stable").reset_index(drop=True)


def chronological_split(df: pd.DataFrame, train_frac: float, val_frac: float):
    """Globally chronological, label-blind 3-way split."""
    if not 0 < train_frac < 1 or not 0 <= val_frac < 1 or train_frac + val_frac >= 1:
        raise ValueError("fractions must satisfy 0 < train_frac and train_frac + val_frac < 1")
    ordered = df.sort_values("timestamp", kind="stable").copy()
    n = len(ordered)
    a, b = int(n * train_frac), int(n * (train_frac + val_frac))
    return ordered.iloc[:a].copy(), ordered.iloc[a:b].copy(), ordered.iloc[b:].copy()


def cicids_day_split(df: pd.DataFrame):
    """CICIDS contract: Jul 3 train, Jul 4 development/calibration, Jul 5-7 test."""
    ts = pd.to_datetime(df["timestamp"], errors="coerce", utc=True)
    day = ts.dt.strftime("%Y-%m-%d")
    train = df.loc[day == "2017-07-03"].sort_values("timestamp", kind="stable").copy()
    development = df.loc[day == "2017-07-04"].sort_values("timestamp", kind="stable").copy()
    test = df.loc[day.isin(["2017-07-05", "2017-07-06", "2017-07-07"])] \
        .sort_values("timestamp", kind="stable").copy()
    if min(map(len, (train, development, test))) == 0:
        raise ValueError("CICIDS split requires events on July 3, July 4, and July 5-7 2017")
    return train, development, test


def sha256_file(path: str | Path, chunk_size: int = 1024 * 1024) -> str:
    digest = hashlib.sha256()
    with Path(path).open("rb") as handle:
        for chunk in iter(lambda: handle.read(chunk_size), b""):
            digest.update(chunk)
    return digest.hexdigest()


def split_manifest(parts: dict[str, pd.DataFrame]) -> dict:
    result = {}
    for name, frame in parts.items():
        labels = frame.get("Label", pd.Series(dtype=str)).astype(str).value_counts().sort_index()
        ts = pd.to_datetime(frame["timestamp"], utc=True) if len(frame) else pd.Series(dtype="datetime64[ns, UTC]")
        result[name] = {
            "rows": int(len(frame)),
            "label_counts": {str(k): int(v) for k, v in labels.items()},
            "start": ts.min().isoformat() if len(ts) else None,
            "end": ts.max().isoformat() if len(ts) else None,
        }
    return result
