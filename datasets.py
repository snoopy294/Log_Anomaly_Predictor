"""Dataset adapters and label-blind temporal split contracts."""

from __future__ import annotations

import hashlib
import warnings
from pathlib import Path

import numpy as np
import pandas as pd


BENIGN_LABELS = {"", "0", "benign", "normal", "none", "nan"}
UNSW_REQUIRED = {"Stime", "dstip", "srcip", "proto", "dsport", "sbytes", "dbytes"}
UNSW_EVENT_TYPE_SCHEMES = ("proto_port", "cicids")


UNKNOWN_ATTACK = "ATTACK"   # family for a positive numeric label with no usable family name


def normalize_label(value: object, numeric_label: object | None = None) -> str:
    """Canonical label: binary truth from the numeric label when it is present,
    otherwise from the family text; named attack families are kept.

    numeric 0 -> BENIGN (even if a family is named: the conflict is reported
    by ``label_conflicts``); numeric != 0 -> the family, or ``ATTACK`` when the
    family is blank or a benign word; numeric missing -> the family text, with
    the benign words mapped to BENIGN.
    """
    numeric = pd.to_numeric(pd.Series([numeric_label]), errors="coerce").iloc[0]
    text = "" if value is None else str(value).strip()
    text_benign = text.lower() in BENIGN_LABELS
    if pd.notna(numeric):
        if int(numeric) == 0:
            return "BENIGN"
        return UNKNOWN_ATTACK if text_benign else text
    return "BENIGN" if text_benign else text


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
    text_benign = pd.Series(text, dtype=object).str.lower().isin(BENIGN_LABELS).to_numpy()
    known = ~np.isnan(number)
    numeric_benign = known & (np.trunc(number) == 0)
    numeric_attack = known & ~numeric_benign
    label = np.where(text_benign, "BENIGN", text)
    label = np.where(numeric_attack & text_benign, UNKNOWN_ATTACK, label)
    return np.where(numeric_benign, "BENIGN", label).tolist()


def label_conflicts(values, numeric_labels) -> int:
    """Rows whose numeric label and a *named* family disagree on attack membership.
    A blank family is missing information, not a contradiction."""
    number = pd.to_numeric(pd.Series(list(numeric_labels), dtype=object), errors="coerce").to_numpy(
        dtype=float, na_value=np.nan)
    text = pd.Series(["" if v is None else str(v).strip() for v in values], dtype=object)
    lowered = text.str.lower()
    text_benign = lowered.isin(BENIGN_LABELS).to_numpy()
    named = ~lowered.isin({"", "nan", "none"}).to_numpy()
    known = np.isfinite(number) & named
    numeric_attack = known & (np.trunc(np.where(known, number, 0)) != 0)
    return int((known & (numeric_attack == text_benign)).sum())


def adapt_unsw_nb15(df: pd.DataFrame, *, drop_malformed: bool = True,
                    event_type_scheme: str = "proto_port") -> pd.DataFrame:
    """Adapt the time-bearing UNSW-NB15 release to the detector event schema.

    The commonly distributed pre-split training/testing files omit source and
    destination IPs. They are deliberately rejected: zero-shot/entity behavior
    needs the full release containing ``Stime``, ``srcip`` and ``dstip``.

    ``event_type_scheme="cicids"`` maps protocol/port to the CICIDS port-class
    tokens (``TCP_WELL_KNOWN`` ...) so a frozen CICIDS bundle's vocabulary
    applies. Hex ports (``0x000b``) are parsed as numbers; missing or invalid
    ports fall into ``_REGISTERED`` exactly as CICIDS's own missing-port rule.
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
    # The full release names the binary column "Label"; older copies use "label".
    label_col = next((c for c in source.columns if c.lower() == "label"), None)
    numeric = source[label_col] if label_col else pd.Series(np.nan, index=source.index)

    if event_type_scheme == "cicids":
        from cicids_to_clean import event_type_from_proto_dport
        # Plain object strings: nullable-string NA would poison np.select's comparisons.
        event_type = event_type_from_proto_dport(proto.fillna("").astype(str),
                                                 dsport.fillna("").astype(str))
    else:
        event_type = proto + ":" + dsport

    # Legacy extracts may omit Ltime. Full-release evaluation requires it.
    end = (pd.to_datetime(pd.to_numeric(source["Ltime"], errors="coerce"), unit="s", utc=True)
           if "Ltime" in source else timestamp)
    out = pd.DataFrame({
        "flow_id": np.arange(len(source)),
        "start_time": timestamp, "end_time": end, "available_at": end,
        "resolution_s": 1, "timestamp": end,
        "entity_id": source["dstip"].astype("string").str.strip(),
        "dst_id": source["srcip"].astype("string").str.strip(),
        "event_type": event_type,
        "bytes": sbytes + dbytes,
        "Label": normalize_labels(attack, numeric),
    })
    conflicts = label_conflicts(attack, numeric)
    if conflicts:
        warnings.warn(f"UNSW-NB15: {conflicts} rows have a numeric label that contradicts attack_cat; "
                      "the numeric label decides attack membership", stacklevel=2)
    # The full release spells one family two ways; count it once in macro recall.
    out["Label"] = out["Label"].replace({"Backdoors": "Backdoor"})
    malformed = (timestamp.isna() | (end < timestamp) | out["timestamp"].isna() | out["entity_id"].isna() |
                 out["dst_id"].isna() | proto.isna() | dsport.isna() |
                 out["bytes"].isna())
    if malformed.any() and not drop_malformed:
        raise ValueError(f"UNSW-NB15 contains {int(malformed.sum())} malformed required rows")
    out = out.loc[~malformed].copy()
    out["bytes"] = out["bytes"].clip(lower=0).astype(float)
    out = out.sort_values("timestamp", kind="stable").reset_index(drop=True)
    out.attrs["label_conflicts"] = conflicts
    return out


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
