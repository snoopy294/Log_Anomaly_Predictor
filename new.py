#!/usr/bin/env python3
"""
new.py — main pipeline entry point
-----------------------------------
Transformer next-event model for security logs with:
- richer tokenization (event_type + dst_bucket + bytes_bucket)
- leak-safe bucketing/vocab fit on TRAIN only
- split modes within TRAIN dataset (time/entity/time_entity)
- evaluation + metrics_summary.json (baseline, perplexity, etc.)
- window-shape features + combo_score (mean robust |z| vs. per-entity TRAIN baseline),
  the default alert score; threshold calibrated on BENIGN val windows (--target_fpr)
- timeline plots per entity
- allowlist suppression (optional)
- alert packet export (seq_len context + target) + manifest.csv

Cross-dataset:
- --train_csv and optional --test_csv
- optional R adapter to convert CICIDS/ISCX flow CSVs into model schema:
    timestamp, entity_id, event_type, dst_id, bytes, Label
"""


import os
os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"
import json
import argparse
import numpy as np
import pandas as pd
import tensorflow as tf
from tensorflow import keras
from tensorflow.keras import layers
import subprocess
import platform
import sys
from datasets import (adapt_unsw_nb15, chronological_split, cicids_day_split,
                      sha256_file, split_manifest)
from benchmark_metrics import (calibrate_threshold, diagnostic_metrics, evaluate_policy,
                               frozen_operating_point, is_benign, per_attack_metrics,
                               select_suppression_policy,
                               latency_benchmark)
from detector_bundle import save_detector_bundle
from model import TakeLastToken  # noqa: F401  (re-exported; the layer lives in model.py)
from preprocessing import bucket_bytes, bucket_dst, epoch_ns  # noqa: F401  (shared with serving)

# -----------------------------
# Utilities
# -----------------------------
def ensure_dir(path: str):
    if path:
        os.makedirs(path, exist_ok=True)

def _strip_colnames(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    df.columns = [str(c).strip() for c in df.columns]
    return df

def _to_utc_datetime(series: pd.Series) -> pd.Series:
    # robust parse -> UTC
    return pd.to_datetime(series, errors="coerce", utc=True)

def run_r_cicids_adapter(in_csv: str, out_csv: str, rscript_bin: str, r_script: str):
    cmd = [rscript_bin, r_script, "--in_csv", in_csv, "--out_csv", out_csv]
    print("[R-ADAPTER]", " ".join(cmd))
    res = subprocess.run(cmd, capture_output=True, text=True)
    if res.returncode != 0:
        print("[R-ADAPTER][STDOUT]\n", res.stdout)
        print("[R-ADAPTER][STDERR]\n", res.stderr)
        raise RuntimeError(f"R adapter failed with exit code {res.returncode}")
    if res.stdout.strip():
        print("[R-ADAPTER][STDOUT]\n", res.stdout)
    if res.stderr.strip():
        print("[R-ADAPTER][STDERR]\n", res.stderr)

def parse_args():
    p = argparse.ArgumentParser()

    # data
    p.add_argument("--train_csv", type=str, required=True, help="Training dataset CSV (clean schema).")
    p.add_argument("--test_csv", type=str, default="", help="Optional external test CSV.")

    p.add_argument("--train_format", type=str, default="auto", choices=["auto", "clean", "cicids", "unsw"],
                   help="How to interpret train_csv (cicids is converted in-process by cicids_to_clean.py).")
    p.add_argument("--test_format", type=str, default="auto", choices=["auto", "clean", "cicids", "unsw"],
                   help="How to interpret test_csv (cicids is converted in-process by cicids_to_clean.py).")

    # sequence params
    p.add_argument("--seq_len", type=int, default=16)
    p.add_argument("--step", type=int, default=1, help="sequence step size (1=sliding, 64=chunked)")
    p.add_argument("--min_events_per_entity", type=int, default=10)

    # splitting (applies to TRAIN dataset only; external test_csv is not split)
    p.add_argument("--split_mode", type=str, default="time",
                   choices=["time", "entity", "time_entity", "cicids_days"])
    p.add_argument("--train_frac", type=float, default=0.7)
    p.add_argument("--val_frac", type=float, default=0.15)
    p.add_argument("--seed", type=int, default=42)

    # tokenization controls
    p.add_argument("--dst_top_n", type=int, default=200)
    p.add_argument("--bytes_num_buckets", type=int, default=8)
    p.add_argument("--train_only_label", type=str, default="",
                   help="If set, restrict the TRAIN partition (post-split, pre-vocab-fit) to "
                        "rows where Label equals this value, e.g. 'BENIGN' for CICIDS. "
                        "Val/test partitions are never filtered. Default '' = no filtering "
                        "(synthetic/unlabeled data behavior is unchanged).")

    # training
    p.add_argument("--epochs", type=int, default=20)
    p.add_argument("--batch_size", type=int, default=256)

    # alerting
    p.add_argument("--top_k_alerts", type=int, default=300)
    p.add_argument("--alert_z_thresh", type=float, default=3.0)
    p.add_argument("--max_alerts_per_entity", type=int, default=10)
    p.add_argument("--alert_score", type=str, default="combo_score", choices=["combo_score", "entity_nll_z"],
                   help="Score that drives alerts and the headline detection metrics.")
    p.add_argument("--target_fpr", type=float, default=0.01,
                   help="Operating threshold = score quantile giving this FPR on BENIGN val windows.")
    p.add_argument("--alert_thresh", type=float, default=None,
                   help="Fixed threshold on --alert_score (overrides val-benign calibration).")

    # allowlist suppression
    p.add_argument("--allowlist_top_dst", type=int, default=0)
    p.add_argument("--allowlist_margin", type=float, default=1.5)

    # plotting
    p.add_argument("--plot_max_entities", type=int, default=50)
    p.add_argument("--plot", action="store_true")

    # io
    p.add_argument("--history_csv", type=str, default="outputs/training_history.csv")
    p.add_argument("--best_model_path", type=str, default="models/log_transformer.keras")
    p.add_argument("--resume", action="store_true")
    p.add_argument("--append_history", action="store_true")

    # alert packet export
    p.add_argument("--export_alert_packets", action="store_true")
    p.add_argument("--alert_packets_dir", type=str, default="outputs/alert_packets")

    # output
    p.add_argument("--out_dir", type=str, default="outputs")
    p.add_argument("--bundle_dir", type=str, default="models/detector_bundle")
    p.add_argument("--model_version", type=str, default="1")
    p.add_argument("--latency_iterations", type=int, default=10000)

    # R adapter
    p.add_argument("--use_r_adapter", action="store_true",
                   help="Optional: convert CICIDS with the R port (cicids_into_clean.R) instead of cicids_to_clean.py.")
    p.add_argument("--rscript_bin", type=str, default="Rscript")
    p.add_argument("--r_adapter_script", type=str, default="cicids_into_clean.R")

    return p.parse_args()

# -----------------------------
# History + plots
# -----------------------------
def save_history_csv(history: keras.callbacks.History, path: str, append: bool = False):
    ensure_dir(os.path.dirname(path) or ".")
    new_df = pd.DataFrame(history.history).copy()
    new_df["epoch"] = np.arange(len(new_df), dtype=int)

    if append and os.path.exists(path):
        old_df = pd.read_csv(path)
        start = int(old_df["epoch"].max()) + 1 if ("epoch" in old_df.columns and len(old_df) > 0) else len(old_df)
        new_df["epoch"] = new_df["epoch"] + start
        out_df = pd.concat([old_df, new_df], ignore_index=True)
        out_df.to_csv(path, index=False)
        return out_df

    new_df.to_csv(path, index=False)
    return new_df

def plot_training_curves_from_df(hist_df: pd.DataFrame, out_dir: str):
    ensure_dir(out_dir)
    import matplotlib.pyplot as plt

    x = hist_df["epoch"] if "epoch" in hist_df.columns else np.arange(len(hist_df))

    plt.figure()
    if "loss" in hist_df.columns:
        plt.plot(x, hist_df["loss"], label="train_loss")
    if "val_loss" in hist_df.columns:
        plt.plot(x, hist_df["val_loss"], label="val_loss")
    plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Training vs Validation Loss")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_loss.png"), dpi=150)
    plt.close()

    acc_key = "acc" if "acc" in hist_df.columns else ("sparse_categorical_accuracy" if "sparse_categorical_accuracy" in hist_df.columns else None)
    val_acc_key = "val_acc" if "val_acc" in hist_df.columns else ("val_sparse_categorical_accuracy" if "val_sparse_categorical_accuracy" in hist_df.columns else None)

    plt.figure()
    if acc_key:
        plt.plot(x, hist_df[acc_key], label="train_acc")
    if val_acc_key:
        plt.plot(x, hist_df[val_acc_key], label="val_acc")
    plt.xlabel("Epoch"); plt.ylabel("Accuracy"); plt.title("Training vs Validation Accuracy")
    plt.legend(); plt.tight_layout()
    plt.savefig(os.path.join(out_dir, "training_accuracy.png"), dpi=150)
    plt.close()

def plot_nll_hist(nll: np.ndarray, out_path: str):
    ensure_dir(os.path.dirname(out_path) or ".")
    import matplotlib.pyplot as plt
    plt.figure()
    plt.hist(nll, bins=60)
    plt.xlabel("Negative Log-Likelihood (NLL)")
    plt.ylabel("Count")
    plt.title("NLL Distribution")
    plt.tight_layout()
    plt.savefig(out_path, dpi=150)
    plt.close()

def plot_entity_timelines(all_scores_df: pd.DataFrame, alerts_df: pd.DataFrame, out_dir: str, max_entities: int = 50,
                          score_col: str = "entity_nll_z"):
    ensure_dir(out_dir)
    import matplotlib.pyplot as plt

    df = all_scores_df.copy()
    df["timestamp"] = pd.to_datetime(df["timestamp"], utc=True)

    df["_key"] = (
        df["entity_id"].astype(str) + "|" +
        pd.Series(epoch_ns(df["timestamp"]), index=df.index).astype(str) + "|" +
        df["true_next_event"].astype(str)
    )
    al = alerts_df.copy()
    al["timestamp"] = pd.to_datetime(al["timestamp"], utc=True)
    al["_key"] = (
        al["entity_id"].astype(str) + "|" +
        pd.Series(epoch_ns(al["timestamp"]), index=al.index).astype(str) + "|" +
        al["true_next_event"].astype(str)
    )
    alert_keys = set(al["_key"].tolist())
    df["is_alert"] = df["_key"].isin(alert_keys)

    ents_with_alerts = df.loc[df["is_alert"], "entity_id"].astype(str).unique().tolist()
    ents_all = df["entity_id"].astype(str).unique().tolist()
    ents = (ents_with_alerts + [e for e in ents_all if e not in set(ents_with_alerts)])[:max_entities]

    for ent in ents:
        g = df[df["entity_id"].astype(str) == ent].sort_values("timestamp")
        if len(g) < 2:
            continue

        plt.figure()
        plt.plot(g["timestamp"], g[score_col], label=score_col)
        ga = g[g["is_alert"]]
        if len(ga) > 0:
            plt.scatter(ga["timestamp"], ga[score_col], label="alert_point", zorder=3)

        plt.title(f"Entity timeline: {ent}")
        plt.xlabel("Time")
        plt.ylabel(score_col)
        plt.legend()
        plt.tight_layout()
        safe_ent = str(ent).replace("/", "_").replace("\\", "_").replace(" ", "_")
        plt.savefig(os.path.join(out_dir, f"{safe_ent}.png"), dpi=150)
        plt.close()

# -----------------------------
# Alert packet export
# -----------------------------
def export_alert_packets(alerts_df: pd.DataFrame, df_all_events: pd.DataFrame, seq_len: int, out_dir: str, raw_cols=None):
    ensure_dir(out_dir)
    if raw_cols is None:
        raw_cols = ["timestamp", "entity_id", "event_type", "dst_id", "bytes", "Label", "token_str", "event_row_id"]

    df_all = df_all_events.sort_values(["entity_id", "timestamp"]).copy()
    df_all["_pos_in_entity"] = df_all.groupby("entity_id").cumcount()

    id_to_pos = dict(
        zip(
            df_all["event_row_id"].astype(np.int64),
            zip(df_all["entity_id"].astype(str), df_all["_pos_in_entity"].astype(int))
        )
    )

    manifest_rows = []
    al = alerts_df.copy()
    al["timestamp"] = pd.to_datetime(al["timestamp"], utc=True)

    for i, row in al.reset_index(drop=True).iterrows():
        ent = str(row["entity_id"])
        end_rid = int(row["end_row_id"])
        ts = pd.to_datetime(row["timestamp"], utc=True)

        if end_rid not in id_to_pos:
            continue

        ent2, pos = id_to_pos[end_rid]
        if ent2 != ent:
            ent = ent2

        g = df_all[df_all["entity_id"].astype(str) == ent].sort_values("timestamp")
        start = max(0, pos - seq_len)
        end = pos
        packet = g.iloc[start:end + 1].copy()

        packet["is_target"] = False
        packet.iloc[-1, packet.columns.get_loc("is_target")] = True

        safe_ent = ent.replace("/", "_").replace("\\", "_").replace(" ", "_")
        fname = f"alert_{i:04d}_{safe_ent}_{ts.strftime('%Y%m%dT%H%M%SZ')}.csv"
        fpath = os.path.join(out_dir, fname)

        keep = [c for c in raw_cols if c in packet.columns] + ["is_target"]
        packet[keep].to_csv(fpath, index=False)

        manifest_rows.append({
            "alert_index": i,
            "entity_id": ent,
            "timestamp": ts.isoformat(),
            "end_row_id": end_rid,
            "packet_path": fpath,
            "entity_nll_z": float(row.get("entity_nll_z", np.nan)),
            "anomaly_score_nll": float(row.get("anomaly_score_nll", np.nan)),
            "combo_score": float(row.get("combo_score", np.nan)),
            "top_feature": row.get("top_feature", ""),
            "true_next_event": row.get("true_next_event", ""),
            "reason": row.get("reason", ""),
        })

    manifest = pd.DataFrame(manifest_rows)
    manifest.to_csv(os.path.join(out_dir, "manifest.csv"), index=False)
    return manifest

# -----------------------------
# Dataset adapters
# -----------------------------
def adapt_clean_csv(df: pd.DataFrame) -> pd.DataFrame:
    df = df.copy()
    required = {"timestamp", "entity_id", "event_type"}
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError(f"clean format missing required columns: {missing}")

    if "dst_id" not in df.columns:
        df["dst_id"] = ""
    if "bytes" not in df.columns:
        df["bytes"] = 0.0
    if "Label" not in df.columns:
        df["Label"] = ""

    df["timestamp"] = _to_utc_datetime(df["timestamp"])
    df = df.dropna(subset=["timestamp", "entity_id", "event_type"]).copy()

    df["bytes"] = pd.to_numeric(df["bytes"], errors="coerce").fillna(0.0).clip(lower=0.0)
    df["entity_id"] = df["entity_id"].astype(str)
    df["event_type"] = df["event_type"].astype(str)
    df["dst_id"] = df["dst_id"].astype(str)
    df["Label"] = df["Label"].astype(str)

    return df

def detect_format_from_df(df: pd.DataFrame) -> str:
    cols = set(df.columns)
    if {"timestamp", "entity_id", "event_type"}.issubset(cols):
        return "clean"
    if {"Timestamp", "Source IP", "Destination IP", "Destination Port", "Protocol"}.issubset(cols):
        return "cicids"
    if {"Stime", "dstip", "srcip", "proto", "dsport", "sbytes", "dbytes"}.issubset(cols):
        return "unsw"
    return "unknown"

def load_and_adapt_events(csv_path: str, fmt: str = "auto") -> pd.DataFrame:
    df = pd.read_csv(csv_path)
    df = _strip_colnames(df)

    if fmt == "auto":
        fmt = detect_format_from_df(df)

    if fmt == "clean":
        df2 = adapt_clean_csv(df)
    elif fmt == "unsw":
        df2 = adapt_unsw_nb15(df)
    elif fmt == "cicids":
        # The canonical CICIDS converter (same event schema as the served bundle).
        from cicids_to_clean import convert as convert_cicids
        df2 = adapt_clean_csv(convert_cicids(df))
    else:
        raise ValueError("Could not detect/parse dataset. Use --train_format clean, cicids or unsw.")

    df2 = df2.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    df2["event_row_id"] = np.arange(len(df2), dtype=np.int64)
    return df2

def filter_entities(df: pd.DataFrame, min_events_per_entity: int) -> pd.DataFrame:
    counts = df["entity_id"].value_counts()
    keep = set(counts[counts >= min_events_per_entity].index)
    return df[df["entity_id"].isin(keep)].copy()

# -----------------------------
# Splitting (TRAIN dataset only)
# -----------------------------
def split_entity_holdout(df: pd.DataFrame, train_frac: float, val_frac: float, seed: int):
    rng = np.random.default_rng(seed)
    ents = df["entity_id"].unique()
    rng.shuffle(ents)

    n = len(ents)
    n_train = max(1, int(n * train_frac))
    n_val = max(1, int(n * val_frac))

    train_ents = set(ents[:n_train])
    val_ents = set(ents[n_train:n_train + n_val])
    test_ents = set(ents[n_train + n_val:])

    df_tr = df[df["entity_id"].isin(train_ents)].copy()
    df_va = df[df["entity_id"].isin(val_ents)].copy()
    df_te = df[df["entity_id"].isin(test_ents)].copy()
    return df_tr, df_va, df_te

def split_time_within_groups(df: pd.DataFrame, train_frac: float, val_frac: float):
    """Globally chronological and label-blind (legacy public function name)."""
    # Historical name retained for API compatibility. The split is now global,
    # chronological, and never reads Label.
    return chronological_split(df, train_frac, val_frac)

def train_early_stop_split(df_tr: pd.DataFrame, min_events_per_entity: int, train_only_label: str = "",
                           early_frac: float = 0.1):
    """TRAIN partition -> (fit rows, early-stopping rows), both from TRAIN only.

    Order matters for leakage: optional label filter, then a chronological
    cut (the last ``early_frac`` of rows by time is the early-stopping tail),
    then entity eligibility counted on the fit rows alone. Rows after the cut
    never decide which entities are fitted, and validation is never reused for
    early stopping, so calibration stays independent of training choices.
    """
    if train_only_label:
        n_before = len(df_tr)
        df_tr = filter_train_by_label(df_tr, train_only_label)
        print(f"[train-filter] Label=={train_only_label!r}: TRAIN {n_before} -> {len(df_tr)} rows")
    if len(df_tr) < 2:
        raise RuntimeError("TRAIN population is empty or too small after label filtering")
    ordered = df_tr.sort_values("timestamp", kind="stable")
    cut = int(len(ordered) * (1 - early_frac))
    fit, early = ordered.iloc[:cut].copy(), ordered.iloc[cut:].copy()
    fit = filter_entities(fit, min_events_per_entity)
    if len(fit) == 0:
        raise RuntimeError("No TRAIN data after temporal splitting/filtering. Lower --min_events_per_entity.")
    early = early[early["entity_id"].isin(set(fit["entity_id"]))].copy()
    return fit, early


def training_signature(*, vocab, bytes_edges, seq_len, dst_keep) -> dict:
    """Everything that fixes what a token id means; resuming requires an exact match."""
    import hashlib
    body = {"vocab": list(vocab), "bytes_edges": [float(x) for x in bytes_edges],
            "seq_len": int(seq_len), "destinations": sorted(map(str, dst_keep))}
    digest = hashlib.sha256(json.dumps(body, sort_keys=True).encode("utf-8")).hexdigest()
    return {"sha256": digest, "vocab_size": len(body["vocab"]) + 2, "seq_len": body["seq_len"]}


def signature_path(model_path: str) -> str:
    return model_path.replace(".keras", "_signature.json")


def check_resume_signature(model_path: str, current: dict) -> None:
    """Refuse to resume a model whose tokenization differs from this run's."""
    path = signature_path(model_path)
    if not os.path.exists(path):
        raise RuntimeError(f"--resume: {path} is missing, so {model_path} cannot be shown to share this "
                           "run's vocabulary, byte bins and sequence length; train without --resume")
    with open(path, encoding="utf-8") as fh:
        saved = json.load(fh)
    if saved.get("sha256") != current["sha256"]:
        raise RuntimeError(f"--resume: {model_path} was trained on a different tokenization "
                           f"(signature {saved.get('sha256', '?')[:12]} != {current['sha256'][:12]}); "
                           "train without --resume")


def filter_train_by_label(df_tr: pd.DataFrame, label: str) -> pd.DataFrame:
    """Restrict a TRAIN partition to rows matching `label` (e.g. "BENIGN").

    Applied only to the TRAIN split, never to val/test, so the model and
    its per-entity NLL baselines are fit exclusively on known-normal
    behavior while evaluation stays an honest mix of normal + anomalous.
    No-op (returns df_tr unchanged) when label is empty/falsy, so callers
    that never pass --train_only_label see no behavior change.
    """
    if not label:
        return df_tr
    return df_tr[df_tr["Label"].astype(str) == label].copy()

# -----------------------------
# Tokenization (fit on TRAIN only)
# -----------------------------
def fit_dst_vocab(df_train: pd.DataFrame, top_n: int):
    vc = df_train["dst_id"].astype(str).fillna("").value_counts()
    return set(vc.head(top_n).index.tolist())

def fit_bytes_bins(df_train: pd.DataFrame, num_buckets: int):
    x = df_train["bytes"].to_numpy(np.float64)
    x = np.log1p(np.clip(x, 0.0, None))
    qs = np.linspace(0, 1, num_buckets + 1)
    edges = np.quantile(x, qs)
    edges = np.unique(edges)
    if len(edges) <= 2:
        return np.array([x.min(), x.max() + 1e-6], dtype=np.float64)
    return edges.astype(np.float64)

def make_token_strings(df: pd.DataFrame, dst_keep: set, bytes_edges: np.ndarray):
    dst_bucketed = df["dst_id"].apply(lambda v: bucket_dst(v, dst_keep))
    bytes_bucketed = df["bytes"].apply(lambda v: bucket_bytes(v, bytes_edges))
    return df["event_type"].astype(str) + "|" + dst_bucketed + "|" + bytes_bucketed

def build_vocab_from_buckets(dst_keep: set, bytes_edges: np.ndarray, event_types=None):
    n_b = max(1, len(bytes_edges) - 1)
    bytes_vocab = [f"BYTES_Q{i}" for i in range(n_b)]

    dst_vocab = [f"DST={d}" for d in sorted(map(str, dst_keep))]
    dst_vocab.append("DST=OTHER")

    default_event_types = [
        "TCP_REGISTERED", "TCP_EPHEMERAL", "UDP_REGISTERED",
        "TCP_WELL_KNOWN", "P0_WELL_KNOWN", "UDP_WELL_KNOWN",
        "UDP_EPHEMERAL"
    ]
    event_types = sorted(map(str, event_types)) if event_types is not None else default_event_types

    vocab = [f"{et}|{dst}|{bq}" for et in event_types for dst in dst_vocab for bq in bytes_vocab]
    tok = {v: i + 2 for i, v in enumerate(vocab)}  # 0 PAD, 1 UNK
    itok = {i: v for v, i in tok.items()}
    return vocab, tok, itok

# -----------------------------
# Sequence building
# -----------------------------
def make_sequences_from_events(df: pd.DataFrame, tok_map: dict, seq_len: int, step: int):
    """Every seq_len-token context per entity (stride `step`) and its next event.

    Works on the entity-sorted frame as one array: a row is a target when it
    sits at least seq_len rows after its entity's first row, at an offset that
    is a multiple of `step`. Same output as building one group at a time.
    """
    df = df.sort_values(["entity_id", "timestamp"])
    # groupby() drops missing entities; drop them the same way.
    present = df["entity_id"].notna()
    if not present.all():
        df = df.loc[present]
    tok = df["token_str"].map(tok_map).fillna(1).to_numpy(np.int32)
    ent = df["entity_id"].to_numpy(object)
    pos = np.arange(len(ent))
    new_entity = np.r_[True, ent[1:] != ent[:-1]] if len(ent) else np.zeros(0, bool)
    starts = np.maximum.accumulate(np.where(new_entity, pos, 0)) if len(ent) else pos
    offsets = pos - starts - seq_len
    ends = pos[(offsets >= 0) & (offsets % step == 0)]
    if len(ends) == 0:
        return (
            np.zeros((0, seq_len), np.int32),
            np.zeros((0,), np.int32),
            np.zeros((0,), np.int64),
            np.zeros((0,), object),
            np.zeros((0,), object),
            np.zeros((0,), np.int64),
        )
    windows = np.lib.stride_tricks.sliding_window_view(tok, seq_len)
    X = windows[ends - seq_len]
    y = tok[ends]
    t = epoch_ns(df["timestamp"])[ends]  # int64 ns, decode with unit="ns"
    e = ent[ends]
    lab = df["Label"].astype(str).to_numpy(object)[ends]
    rid_end = df["event_row_id"].to_numpy(np.int64)[ends]
    return X, y, t, e, lab, rid_end

# -----------------------------
# Window features (complement NLL)
# -----------------------------
# NLL only measures surprise. Repetitive attacks (scans, brute force, floods,
# slow DoS) become highly *predictable* once underway, so they score LOW NLL.
# These features capture "abnormally regular / concentrated" windows instead.
WINDOW_FEATURES = ["tok_uniq", "tok_top_share", "dst_uniq", "dst_top_share",
                   "bytes_mean", "bytes_std", "repeat_last"]

def _uniq_and_top_share(M: np.ndarray, chunk: int = 100_000):
    """Per row of M: number of distinct values, and share of the most common value."""
    n, w = M.shape
    uniq = np.empty(n, np.float32)
    top = np.empty(n, np.float32)
    for i in range(0, n, chunk):
        m = M[i:i + chunk]
        counts = (m[:, :, None] == m[:, None, :]).sum(axis=2).astype(np.float32)
        uniq[i:i + chunk] = (1.0 / counts).sum(axis=1)
        top[i:i + chunk] = counts.max(axis=1) / w
    return uniq, top

def make_window_features(df: pd.DataFrame, tok_map: dict, seq_len: int, step: int) -> pd.DataFrame:
    """Features over each (seq_len context + target) window, row-aligned with
    make_sequences_from_events(df, tok_map, seq_len, step)."""
    df = df.sort_values(["entity_id", "timestamp"]).copy()
    tok = df["token_str"].map(tok_map).fillna(1).astype(np.int32).to_numpy()
    dst = pd.factorize(df["dst_id"].astype(str))[0].astype(np.int32)
    byt = np.log1p(np.clip(df["bytes"].to_numpy(np.float64), 0.0, None)).astype(np.float32)
    w = seq_len + 1

    # Entities are contiguous after the sort, in the same order groupby(sort=False)
    # visits them in make_sequences_from_events.
    ent = df["entity_id"].to_numpy(object)
    starts = np.flatnonzero(np.r_[True, ent[1:] != ent[:-1]]) if len(ent) else np.zeros(0, int)
    ends = np.r_[starts[1:], len(ent)]

    tok_w, dst_w, byt_w = [], [], []
    sw = np.lib.stride_tricks.sliding_window_view
    for s, e in zip(starts, ends):
        if e - s < w:
            continue
        tok_w.append(sw(tok[s:e], w)[::step])
        dst_w.append(sw(dst[s:e], w)[::step])
        byt_w.append(sw(byt[s:e], w)[::step])

    if not tok_w:
        return pd.DataFrame({c: np.zeros(0, np.float32) for c in WINDOW_FEATURES})

    tok_w, dst_w, byt_w = np.concatenate(tok_w), np.concatenate(dst_w), np.concatenate(byt_w)
    f = {}
    f["tok_uniq"], f["tok_top_share"] = _uniq_and_top_share(tok_w)
    f["dst_uniq"], f["dst_top_share"] = _uniq_and_top_share(dst_w)
    f["bytes_mean"] = byt_w.mean(axis=1)
    f["bytes_std"] = byt_w.std(axis=1)
    f["repeat_last"] = (tok_w[:, -1] == tok_w[:, -2]).astype(np.float32)
    return pd.DataFrame(f)[WINDOW_FEATURES]

def fit_window_baselines(feats_train: pd.DataFrame, entities_train: np.ndarray, min_n: int = 30):
    """Robust (median / MAD) per-entity baselines, fit on TRAIN windows only.
    Entities with fewer than min_n windows fall back to the global baseline."""
    df = feats_train.copy()
    cols = list(feats_train.columns)
    df["entity_id"] = entities_train.astype(str)

    g_med = df[cols].median()
    g_std = df[cols].std(ddof=0).fillna(0.0)
    # Discrete features (unique counts, shares) often have MAD == 0; the floor
    # keeps a single-step change from producing an infinite z-score.
    floor = np.maximum(0.25 * g_std, 1e-3)
    g_scale = np.maximum((df[cols] - g_med).abs().median() * 1.4826, floor)

    grp = df.groupby("entity_id")
    e_med = grp[cols].median()
    e_mad = (df[cols] - e_med.reindex(df["entity_id"]).to_numpy()).abs()
    e_mad["entity_id"] = df["entity_id"].to_numpy()
    e_scale = (e_mad.groupby("entity_id")[cols].median() * 1.4826).clip(lower=floor, axis=1)
    known = grp.size() >= min_n
    return {"cols": cols, "e_med": e_med[known], "e_scale": e_scale[known],
            "g_med": g_med, "g_scale": g_scale}

def robust_window_z(feats: pd.DataFrame, entities: np.ndarray, baselines: dict, clip: float = 50.0) -> pd.DataFrame:
    """Two-sided-ready robust z per feature: (x - entity median) / entity scale."""
    ents = pd.Index(entities.astype(str))
    out = {}
    for c in baselines["cols"]:
        med = baselines["e_med"][c].reindex(ents).fillna(baselines["g_med"][c]).to_numpy()
        scale = baselines["e_scale"][c].reindex(ents).fillna(baselines["g_scale"][c]).to_numpy()
        out[f"z_{c}"] = np.clip((feats[c].to_numpy(np.float64) - med) / scale, -clip, clip)
    return pd.DataFrame(out)

def combo_score(z: pd.DataFrame) -> np.ndarray:
    """Label-free combined anomaly score: mean |robust z| across features.
    Catches both 'too surprising' and 'too regular' windows."""
    return z.abs().mean(axis=1).to_numpy()

# -----------------------------
# Model
# -----------------------------

def transformer_block(x, d_model, num_heads, d_ff, dropout):
    attn = layers.MultiHeadAttention(num_heads=num_heads, key_dim=d_model, dropout=dropout)(x, x)
    x = layers.Add()([x, attn])
    x = layers.LayerNormalization()(x)
    ff = layers.Dense(d_ff, activation="relu")(x)
    ff = layers.Dropout(dropout)(ff)
    ff = layers.Dense(d_model)(ff)
    x = layers.Add()([x, ff])
    x = layers.LayerNormalization()(x)
    return x

def build_transformer_next_event_model(
    vocab_size: int,
    seq_len: int,
    d_model: int = 64,
    num_layers: int = 2,
    num_heads: int = 4,
    d_ff: int = 128,
    dropout: float = 0.3,
    lr: float = 3e-4,
    weight_decay: float = 1e-4,
    label_smoothing: float = 0.05,
):
    tokens = keras.Input(shape=(seq_len,), dtype="int32", name="tokens")
    x = layers.Embedding(vocab_size, d_model, mask_zero=True, name="tok_emb")(tokens)

    pos = tf.range(start=0, limit=seq_len, delta=1)
    pos_emb = layers.Embedding(seq_len, d_model, name="pos_emb")(pos)
    x = x + pos_emb

    for _ in range(num_layers):
        x = transformer_block(x, d_model, num_heads, d_ff, dropout)

    x = TakeLastToken(name="last_token")(x)
    x = layers.Dropout(dropout)(x)
    x = layers.Dense(128, activation="relu")(x)
    x = layers.Dropout(dropout)(x)
    out = layers.Dense(vocab_size, activation="softmax", name="next_event_softmax")(x)

    model = keras.Model(tokens, out)
    optimizer = keras.optimizers.AdamW(learning_rate=lr, weight_decay=weight_decay)
    loss_fn = keras.losses.CategoricalCrossentropy(label_smoothing=label_smoothing)

    model.compile(
        optimizer=optimizer,
        loss=loss_fn,
        metrics=[
            keras.metrics.CategoricalAccuracy(name="acc"),
            keras.metrics.TopKCategoricalAccuracy(k=5, name="top5_acc"),
        ],
    )
    return model

# -----------------------------
# Scoring + metrics
# -----------------------------
def _make_predict_fn(model: keras.Model):
    # tf.function traces once per input shape (batch_size, then again for the
    # final partial batch) and reuses the compiled graph after that — unlike
    # calling model.predict() per batch, whose Python-level setup cost is
    # paid on every single call.
    @tf.function(reduce_retracing=True)
    def _predict(xb):
        return model(xb, training=False)
    return _predict

def compute_nll_only(model: keras.Model, X: np.ndarray, y: np.ndarray, batch_size=512):
    n = len(y)
    nll = np.empty((n,), dtype=np.float32)

    # Gather p(true) on-device so only (batch,) floats cross back to the host,
    # not the full (batch, vocab_size) probability matrix.
    @tf.function(reduce_retracing=True)
    def _p_true(xb, yb):
        return tf.gather(model(xb, training=False), yb, batch_dims=1)

    # Chunk to bound memory — holding all n x vocab_size predictions in one
    # array at once OOMs on large datasets.
    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size]
        yb = y[i:i + batch_size]
        p_true = _p_true(xb, yb).numpy()
        nll[i:i + len(yb)] = -np.log(np.clip(p_true, 1e-9, 1.0))
    return nll

def compute_topk_for_alerts(model: keras.Model, X: np.ndarray, y: np.ndarray, k: int = 5, batch_size=512):
    n = len(y)
    nll = np.empty((n,), dtype=np.float32)
    top_ids = np.empty((n, k), dtype=np.int32)
    top_ps = np.empty((n, k), dtype=np.float32)

    # top_k on-device: a host-side argsort over the full vocab for every row
    # was the dominant cost of scoring (~50 min on CICIDS).
    @tf.function(reduce_retracing=True)
    def _p_true_topk(xb, yb):
        pb = model(xb, training=False)
        ps, ids = tf.math.top_k(pb, k=k)
        return tf.gather(pb, yb, batch_dims=1), ids, ps

    for i in range(0, n, batch_size):
        xb = X[i:i + batch_size]
        yb = y[i:i + batch_size]
        p_true, ids, ps = _p_true_topk(xb, yb)

        nll[i:i + len(yb)] = -np.log(np.clip(p_true.numpy(), 1e-9, 1.0))
        top_ids[i:i + len(yb)] = ids.numpy()
        top_ps[i:i + len(yb)] = ps.numpy()

    return nll, top_ids, top_ps


def fit_entity_nll_stats_train_only(entities_train: np.ndarray, nll_train: np.ndarray, min_n: int = 5):
    df = pd.DataFrame({"entity_id": entities_train.astype(str), "nll": nll_train.astype(float)})
    stats = df.groupby("entity_id")["nll"].agg(["mean", "std", "count"]).reset_index()
    stats.columns = ["entity_id", "mean_nll", "std_nll", "n_nll"]

    global_mean = float(df["nll"].mean())
    global_std = float(df["nll"].std(ddof=0))
    if not np.isfinite(global_std) or global_std <= 0:
        global_std = 1e-6

    # An entity with too few train sequences (or near-constant NLL) yields a
    # near-zero/NaN std. Flooring that to a tiny epsilon (as before) turns any
    # later deviation, however ordinary, into a z-score in the millions —
    # silently drowning out real anomalies for every other entity. Fall back
    # to the global std/mean instead: not entity-specific, but not degenerate.
    unreliable = (~np.isfinite(stats["std_nll"])) | (stats["std_nll"] <= 1e-3) | (stats["n_nll"] < min_n)
    stats.loc[unreliable, "mean_nll"] = global_mean
    stats.loc[unreliable, "std_nll"] = global_std
    stats = stats.drop(columns=["n_nll"])
    return stats, global_mean, global_std

def baseline_last_token_accuracy(X: np.ndarray, y: np.ndarray):
    if len(X) == 0:
        return float("nan")
    return float((X[:, -1] == y).mean())

def entity_nll_z_from_stats(nll: np.ndarray, entities: np.ndarray, entity_stats: pd.DataFrame,
                            global_mean: float, global_std: float) -> np.ndarray:
    """NLL z-score against TRAIN per-entity stats; unseen entities use the global stats."""
    stats = entity_stats.copy()
    stats["entity_id"] = stats["entity_id"].astype(str)
    df = pd.DataFrame({"entity_id": entities.astype(str), "nll": nll.astype(float)})
    df = df.merge(stats, on="entity_id", how="left")
    if global_std is None or (not np.isfinite(global_std)) or global_std <= 0:
        global_std = 1e-6
    mean = df["mean_nll"].fillna(global_mean)
    std = df["std_nll"].fillna(global_std).replace(0, 1e-6)
    return ((df["nll"] - mean) / std).to_numpy()

def select_alerts(scores_all: pd.DataFrame, score_col: str, thresh: float, top_k: int,
                  max_per_entity: int, allowlist_dst: set[str] | None = None,
                  allowlist_margin: float = 1.5, dedup_seconds: int = 0) -> pd.DataFrame:
    cand = scores_all.sort_values(score_col, ascending=False)
    cand = cand[cand[score_col] >= float(thresh)]

    if allowlist_dst:
        allowlist_dst = set(map(str, allowlist_dst))
        is_allow = cand["dst_parsed"].isin(allowlist_dst)
        cand = cand[~is_allow | (cand[score_col] >= float(thresh + allowlist_margin))]

    if dedup_seconds > 0 and len(cand):
        keep, last = [], {}
        chronological = cand.sort_values("timestamp", kind="stable")
        for idx, row in chronological.iterrows():
            entity, timestamp = str(row["entity_id"]), pd.to_datetime(row["timestamp"], utc=True)
            if entity not in last or (timestamp - last[entity]).total_seconds() >= dedup_seconds:
                keep.append(idx)
                last[entity] = timestamp
        cand = cand.loc[keep].sort_values(score_col, ascending=False)

    if "entity_id" in cand.columns and top_k > 0:
        cand = cand.groupby("entity_id", sort=False, as_index=False).head(int(max_per_entity))

    return cand.head(top_k).copy()

def parse_dst_from_token(token_str: str) -> str:
    parts = str(token_str).split("|")
    for p in parts:
        if p.startswith("DST="):
            return p.replace("DST=", "")
    return ""

def score_anomalies_df(nll: np.ndarray, top_ids: np.ndarray, top_ps: np.ndarray, y: np.ndarray,
                       vocab: list, entities: np.ndarray, t: np.ndarray,
                       labels: np.ndarray, end_row_id: np.ndarray,
                       top_k: int,
                       z_thresh: float = 3.0, max_alerts_per_entity: int = 10,
                       entity_stats: pd.DataFrame | None = None,
                       global_mean: float | None = None,
                       global_std: float | None = None,
                       allowlist_dst: set[str] | None = None,
                       allowlist_margin: float = 1.5):
    if entity_stats is not None:
        if global_mean is None:
            global_mean = float(np.mean(nll))
        if global_std is None or (not np.isfinite(global_std)) or global_std <= 0:
            global_std = float(np.std(nll)) if float(np.std(nll)) > 0 else 1e-6
        entity_nll_z = pd.Series(entity_nll_z_from_stats(nll, entities, entity_stats, global_mean, global_std))
    else:
        df_tmp = pd.DataFrame({"entity_id": entities.astype(str), "nll": nll.astype(float)})
        stats = df_tmp.groupby("entity_id")["nll"].agg(["mean", "std"]).reset_index()
        stats.columns = ["entity_id", "mean_nll", "std_nll"]
        df_tmp = df_tmp.merge(stats, on="entity_id", how="left")
        df_tmp["std_nll"] = df_tmp["std_nll"].fillna(1e-6).replace(0, 1e-6)
        entity_nll_z = (df_tmp["nll"] - df_tmp["mean_nll"]) / df_tmp["std_nll"]

    reasons = []
    for z in entity_nll_z:
        if z > 6:
            reasons.append("extreme deviation for entity")
        elif z > 4:
            reasons.append("unexpected event sequence")
        elif z > 3:
            reasons.append("rare but plausible behavior")
        else:
            reasons.append("normal variation")

    def tok_to_name(token_id: int) -> str:
        if token_id == 0:
            return "PAD"
        if token_id == 1:
            return "UNK"
        idx = token_id - 2
        return vocab[idx] if 0 <= idx < len(vocab) else "UNK"

    scores_all = pd.DataFrame({
        "entity_id": entities.astype(str),
        "timestamp": pd.to_datetime(t, utc=True, unit="ns"),
        "end_row_id": end_row_id.astype(np.int64),
        "Label": labels.astype(str),
        "true_next_event": [tok_to_name(i) for i in y],
        "anomaly_score_nll": nll,
        "entity_nll_z": entity_nll_z.to_numpy(),
        "reason": reasons,
    })

    k = int(top_ids.shape[1])

    scores_all[f"top{k}_predicted_events"] = [
        ", ".join(tok_to_name(j) for j in top_ids[i]) for i in range(len(y))
    ]   

    scores_all[f"top{k}_probs"] = [
        ", ".join(f"{p:.3f}" for p in top_ps[i]) for i in range(len(y))
    ]

    scores_all["dst_parsed"] = scores_all["true_next_event"].apply(parse_dst_from_token)

    alerts_df = select_alerts(scores_all, "entity_nll_z", z_thresh, top_k, max_alerts_per_entity,
                              allowlist_dst, allowlist_margin)
    return scores_all, alerts_df

def detection_metrics(scores_df, score_col, alert_z_thresh=3.0):
    """Compute detection metrics from scored DataFrame.
    Returns a dict safe to embed in metrics_summary.json.
    Positive class = any Label that benchmark_metrics.is_benign rejects (the
    one benign definition every metric in the project uses).
    """
    y_true = (~is_benign(scores_df["Label"])).astype(int)
    scores = scores_df[score_col].values

    if len(np.unique(y_true)) < 2:
        operating_point = frozen_operating_point(scores_df["Label"], scores, alert_z_thresh)
        return {
            "frozen_operating_point": operating_point,
            "note": "single-class data — detection metrics undefined (no attack labels in dataset)",
            "score_col": score_col,
            "n_positive": int(y_true.sum()),
            "n_total": int(len(y_true)),
        }

    result = {"score_col": score_col, **diagnostic_metrics(scores_df["Label"], scores)}
    result["frozen_operating_point"] = frozen_operating_point(
        scores_df["Label"], scores, alert_z_thresh)
    result.update({"n_positive": int(y_true.sum()), "n_total": int(len(y_true))})
    return result


def detection_metrics_by_label(scores_df, score_col, threshold=3.0):
    """Per-attack-type ROC-AUC breakdown: for each non-benign Label present in
    scores_df, compute ROC-AUC of that label's rows vs. all BENIGN rows using
    score_col. Lets us confirm specific attack types (DoS Hulk, PortScan,
    DDoS, ...) are actually separable from normal traffic, not just the
    aggregate detection_metrics() number which mixes all attack types together.
    """
    out = per_attack_metrics(scores_df["Label"], scores_df[score_col], threshold)
    n_benign = int(is_benign(scores_df["Label"]).sum())
    for values in out.values():
        values["n_positive"] = values["sample_count"]
        values["n_benign_compared"] = n_benign
    return out

# -----------------------------
# Main
# -----------------------------
def main():
    args = parse_args()
    np.random.seed(args.seed)
    tf.random.set_seed(args.seed)

    ensure_dir("models")
    ensure_dir(args.out_dir)
    out_dir = args.out_dir

    tf.config.optimizer.set_jit(False)

    # 1) Load + adapt TRAIN
    train_csv_to_use = args.train_csv
    train_fmt_to_use = args.train_format


    if args.use_r_adapter and train_fmt_to_use in ("cicids", "auto"):
        tmp_out = os.path.join(args.out_dir, "train_r_adapted.csv")
        run_r_cicids_adapter(train_csv_to_use, tmp_out, args.rscript_bin, args.r_adapter_script)
        train_csv_to_use = tmp_out
        train_fmt_to_use = "clean"

    df = load_and_adapt_events(train_csv_to_use, fmt=train_fmt_to_use)


    # 1b) Optional external test dataset
    df_external_test = None
    if args.test_csv:
        test_csv_to_use = args.test_csv
        test_fmt_to_use = args.test_format


        if args.use_r_adapter and test_fmt_to_use in ("cicids", "auto"):
            tmp_out = os.path.join(args.out_dir, "test_r_adapted.csv")
            run_r_cicids_adapter(test_csv_to_use, tmp_out, args.rscript_bin, args.r_adapter_script)
            test_csv_to_use = tmp_out
            test_fmt_to_use = "clean"

        df_external_test = load_and_adapt_events(test_csv_to_use, fmt=test_fmt_to_use)


    # 2) Split TRAIN events BEFORE fitting bucketing/vocab
    if args.split_mode == "cicids_days":
        df_tr, df_va, df_te_internal = cicids_day_split(df)
    elif args.split_mode == "time":
        df_tr, df_va, df_te_internal = split_time_within_groups(df, args.train_frac, args.val_frac)
    elif args.split_mode == "entity":
        df_tr, df_va, df_te_internal = split_entity_holdout(df, args.train_frac, args.val_frac, args.seed)
    else:  # time_entity
        df_tr0, df_va0, df_te0 = split_entity_holdout(df, args.train_frac, args.val_frac, args.seed)
        df_tr, _, _ = split_time_within_groups(df_tr0, 0.85, 0.0)
        df_va, _, _ = split_time_within_groups(df_va0, 0.50, 0.0)
        df_te_internal, _, _ = split_time_within_groups(df_te0, 0.50, 0.0)

    # Early stopping always uses the chronological tail of TRAIN, never validation.
    df_tr, df_early = train_early_stop_split(df_tr, args.min_events_per_entity, args.train_only_label)

    # 3) Fit tokenization pieces on TRAIN ONLY
    dst_keep = fit_dst_vocab(df_tr, top_n=args.dst_top_n)
    bytes_edges = fit_bytes_bins(df_tr, num_buckets=args.bytes_num_buckets)

    # 4) Token strings
    for d in (df_tr, df_early, df_va, df_te_internal):
        d["token_str"] = make_token_strings(d, dst_keep, bytes_edges)
    if df_external_test is not None:
        df_external_test["token_str"] = make_token_strings(df_external_test, dst_keep, bytes_edges)

    df_tr = df_tr.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    df_early = df_early.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    df_va = df_va.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
    df_te_internal = df_te_internal.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)

    # Allowlist from TRAIN only
    allowlist_dst = set()
    if args.allowlist_top_dst and args.allowlist_top_dst > 0:
        vc = df_tr["dst_id"].astype(str).fillna("").value_counts()
        allowlist_dst = set(vc.head(int(args.allowlist_top_dst)).index.tolist())

    # 5) Vocab (fixed grid)
    vocab, tok_map, _ = build_vocab_from_buckets(
        dst_keep, bytes_edges, df_tr["event_type"].astype(str).unique())
    vocab_size = len(vocab) + 2  # PAD=0, UNK=1

    # Resume safety check: the saved model must share this run's exact
    # tokenization (vocabulary, byte edges, destinations, sequence length),
    # not merely its width.
    signature = training_signature(vocab=vocab, bytes_edges=bytes_edges, seq_len=args.seq_len,
                                   dst_keep=dst_keep)
    if args.resume and os.path.exists(args.best_model_path):
        check_resume_signature(args.best_model_path, signature)
        print(f"Resuming from existing model: {args.best_model_path}")
        model = keras.models.load_model(args.best_model_path)
    else:
        print("Training a new model from scratch")
        model = build_transformer_next_event_model(vocab_size=vocab_size, seq_len=args.seq_len)

    # 6) Sequences
    Xtr, ytr, ttr, etr, ltr, rid_tr = make_sequences_from_events(df_tr, tok_map, args.seq_len, args.step)
    Xearly, yearly, _, _, _, _ = make_sequences_from_events(df_early, tok_map, args.seq_len, args.step)
    Xva, yva, tva, eva, lva, rid_va = make_sequences_from_events(df_va, tok_map, args.seq_len, args.step)
    Xte_i, yte_i, tte_i, ete_i, lte_i, rid_te_i = make_sequences_from_events(df_te_internal, tok_map, args.seq_len, args.step)

    if len(Xtr) == 0 or len(Xearly) == 0 or len(Xva) == 0:
        raise RuntimeError("Not enough sequences after TRAIN split. Try lowering --seq_len, --min_events_per_entity, or using --step 1.")

    Xte_ext = yte_ext = tte_ext = ete_ext = lte_ext = rid_te_ext = None
    if df_external_test is not None:
        Xte_ext, yte_ext, tte_ext, ete_ext, lte_ext, rid_te_ext = make_sequences_from_events(df_external_test, tok_map, args.seq_len, args.step)

    # 7) Datasets
    def to_onehot(x, y): return x, tf.one_hot(y, depth=vocab_size)

    ds_tr = (tf.data.Dataset.from_tensor_slices((Xtr, ytr))
             .shuffle(min(50000, len(Xtr)))
             .batch(args.batch_size)
             .map(to_onehot, num_parallel_calls=tf.data.AUTOTUNE)
             .prefetch(tf.data.AUTOTUNE))

    ds_va = (tf.data.Dataset.from_tensor_slices((Xearly, yearly))
             .batch(args.batch_size)
             .map(to_onehot, num_parallel_calls=tf.data.AUTOTUNE)
             .prefetch(tf.data.AUTOTUNE))

    print("Model ready. Starting fit()...")
    ensure_dir(os.path.dirname(args.best_model_path) or ".")
    with open(signature_path(args.best_model_path), "w", encoding="utf-8") as fh:
        json.dump(signature, fh, indent=2)
    callbacks = [
        keras.callbacks.EarlyStopping(monitor="val_loss", patience=4, restore_best_weights=True),
        keras.callbacks.ModelCheckpoint(args.best_model_path, monitor="val_loss", save_best_only=True),
    ]
    history = model.fit(ds_tr, validation_data=ds_va, epochs=args.epochs, callbacks=callbacks, verbose=1)
    model.save(args.best_model_path.replace(".keras", "_last.keras"))

    # 8) Save metadata
    meta = {
        "seq_len": int(args.seq_len),
        "step": int(args.step),
        "min_events_per_entity": int(args.min_events_per_entity),
        "split_mode": args.split_mode,
        "train_frac": float(args.train_frac),
        "val_frac": float(args.val_frac),
        "dst_top_n": int(args.dst_top_n),
        "train_only_label": args.train_only_label,
        "bytes_num_buckets": int(args.bytes_num_buckets),
        "bytes_edges_log1p": bytes_edges.tolist(),
        "vocab_size": int(vocab_size),
        "vocabulary": vocab,
        "token_ids": {"PAD": 0, "UNK": 1, "KNOWN_START": 2},
        "allowlist_top_dst": int(args.allowlist_top_dst),
        "allowlist_margin": float(args.allowlist_margin),
        "train_csv": args.train_csv,
        "test_csv": args.test_csv,
        "train_format": args.train_format,
        "test_format": args.test_format,
    }
    meta_path = args.best_model_path.replace(".keras", "_meta.json")
    ensure_dir(os.path.dirname(meta_path) or ".")
    with open(meta_path, "w") as f:
        json.dump(meta, f, indent=2)

    # 9) Save training history + plots
    hist_path = args.history_csv
    hist_df = save_history_csv(history, hist_path, append=args.append_history)
    if args.plot:
        plot_training_curves_from_df(hist_df, out_dir=out_dir)

    # 10) Evaluate
    best_model = keras.models.load_model(args.best_model_path)

    def eval_split(name: str, X, y):
        if X is None or len(X) == 0:
            return {"loss": float("nan"), "acc": float("nan"), "top5_acc": float("nan"),
                    "baseline_last_token_acc": float("nan"), "perplexity": float("nan"),
                    "mean_nll": float("nan"), "p95_nll": float("nan"), "n_sequences": 0}
        # One-hot the whole split at once would OOM on GPU for large vocabs
        # (e.g. [361822, 9851] ~ 14GB) — one-hot per batch via tf.data instead.
        eval_ds = tf.data.Dataset.from_tensor_slices((X, y)).batch(512).map(
            lambda xb, yb: (xb, tf.one_hot(yb, depth=vocab_size))
        )
        loss, acc, top5 = best_model.evaluate(eval_ds, verbose=0)
        nll = compute_nll_only(best_model, X, y)
        return {
            "loss": float(loss),
            "acc": float(acc),
            "top5_acc": float(top5),
            "baseline_last_token_acc": baseline_last_token_accuracy(X, y),
            "perplexity": float(np.exp(np.mean(nll))),
            "mean_nll": float(np.mean(nll)),
            "p95_nll": float(np.quantile(nll, 0.95)),
            "n_sequences": int(len(X)),
        }

    val_metrics = eval_split("val", Xva, yva)
    int_test_metrics = eval_split("internal_test", Xte_i, yte_i)
    ext_test_metrics = eval_split("external_test", Xte_ext, yte_ext) if Xte_ext is not None else None

    unk_rate_ext = None
    if Xte_ext is not None and len(Xte_ext) > 0:
        unk_rate_ext = float((Xte_ext == 1).mean())

    metrics_summary = {
        "train": {
            "n_events": int(len(df)),
            "n_entities": int(df["entity_id"].nunique()),
            "n_sequences": int(len(Xtr)),
        },
        "val": val_metrics,
        "internal_test": int_test_metrics,
        "external_test": ext_test_metrics,
        "external_test_unk_rate": unk_rate_ext,
    }
    metrics_summary["lm_metrics_note"] = "acc/top5_acc/perplexity are next-event language model metrics, NOT detection accuracy"

    nll_val = compute_nll_only(best_model, Xva, yva)
    plot_nll_hist(nll_val, out_path=os.path.join(out_dir, "nll_hist_val.png"))

    if Xte_ext is not None and len(Xte_ext) > 0:
        nll_ext = compute_nll_only(best_model, Xte_ext, yte_ext)
        plot_nll_hist(nll_ext, out_path=os.path.join(out_dir, "nll_hist_external_test.png"))
    elif len(Xte_i) > 0:
        nll_int = compute_nll_only(best_model, Xte_i, yte_i)
        plot_nll_hist(nll_int, out_path=os.path.join(out_dir, "nll_hist_internal_test.png"))


    # 11) Alerts (same logic as your version)
    nll_tr_only = compute_nll_only(best_model, Xtr, ytr)
    ent_stats_df, global_mean, global_std = fit_entity_nll_stats_train_only(etr, nll_tr_only)


    if Xte_ext is not None and len(Xte_ext) > 0:
        X_alert, y_alert, t_alert, e_alert, l_alert, rid_alert = Xte_ext, yte_ext, tte_ext, ete_ext, lte_ext, rid_te_ext
        df_events_for_packets = df_external_test
        alert_tag = "external_test"
    else:
        X_alert = np.concatenate([Xtr, Xva, Xte_i], axis=0)
        y_alert = np.concatenate([ytr, yva, yte_i], axis=0)
        t_alert = np.concatenate([ttr, tva, tte_i], axis=0)
        e_alert = np.concatenate([etr, eva, ete_i], axis=0)
        l_alert = np.concatenate([ltr, lva, lte_i], axis=0)
        rid_alert = np.concatenate([rid_tr, rid_va, rid_te_i], axis=0)
        df_events_for_packets = pd.concat([df_tr, df_va, df_te_internal], ignore_index=True)
        alert_tag = "train_val_internal_test"

    nll_alert, top_ids_alert, top_ps_alert = compute_topk_for_alerts(best_model, X_alert, y_alert, k=5)

    # 11b) Window features + combined score; robust baselines from TRAIN windows only
    feats_tr = make_window_features(df_tr, tok_map, args.seq_len, args.step)
    feats_tr["nll"] = nll_tr_only
    win_baselines = fit_window_baselines(feats_tr, etr)
    if alert_tag == "external_test":
        feats_alert = make_window_features(df_external_test, tok_map, args.seq_len, args.step)
        split_alert = np.full(len(y_alert), "external_test", dtype=object)
    else:
        feats_alert = pd.concat([feats_tr.drop(columns="nll"),
                                 make_window_features(df_va, tok_map, args.seq_len, args.step),
                                 make_window_features(df_te_internal, tok_map, args.seq_len, args.step)],
                                ignore_index=True)
        split_alert = np.repeat(np.array(["train", "val", "internal_test"], dtype=object),
                                [len(ytr), len(yva), len(yte_i)])
    assert len(feats_alert) == len(y_alert), "window features misaligned with sequences"
    feats_alert["nll"] = nll_alert
    z_alert = robust_window_z(feats_alert, e_alert, win_baselines)

    scores_all, alerts = score_anomalies_df(
        nll_alert, top_ids_alert, top_ps_alert, y_alert,
        vocab, e_alert, t_alert, l_alert, rid_alert,
        top_k=args.top_k_alerts,
        z_thresh=args.alert_z_thresh,
        max_alerts_per_entity=args.max_alerts_per_entity,
        entity_stats=ent_stats_df,
        global_mean=global_mean,
        global_std=global_std,
        allowlist_dst=allowlist_dst if len(allowlist_dst) else None,
        allowlist_margin=args.allowlist_margin,
    )

    scores_all["split"] = split_alert
    scores_all["combo_score"] = combo_score(z_alert)
    scores_all = pd.concat([scores_all, z_alert], axis=1)
    scores_all["top_feature"] = z_alert.abs().idxmax(axis=1).str.removeprefix("z_").to_numpy()
    if args.alert_score == "combo_score":
        scores_all["reason"] = scores_all["top_feature"] + " deviates from entity baseline"

    # 11c) Operating thresholds from BENIGN val windows only — test labels never
    # influence the threshold, so test precision/recall are honest.
    feats_va = make_window_features(df_va, tok_map, args.seq_len, args.step)
    feats_va["nll"] = nll_val
    val_scores = {
        "combo_score": combo_score(robust_window_z(feats_va, eva, win_baselines)),
        "entity_nll_z": entity_nll_z_from_stats(nll_val, eva, ent_stats_df, global_mean, global_std),
    }
    val_benign = is_benign(lva.astype(str))
    if not val_benign.any() and args.alert_thresh is None:
        raise RuntimeError("validation split has no benign windows to calibrate the alert threshold on; "
                           "use a split with benign validation data or pass --alert_thresh")
    thresholds = {col: (calibrate_threshold(s[val_benign], args.target_fpr) if val_benign.any() else float("nan"))
                  for col, s in val_scores.items()}
    thresh_source = (f"smallest threshold with FPR <= {args.target_fpr} on "
                     f"{int(val_benign.sum())} benign val windows (score >= threshold)")
    if args.alert_thresh is not None:
        thresholds[args.alert_score] = float(args.alert_thresh)
        thresh_source = "--alert_thresh"

    alerts = select_alerts(scores_all, args.alert_score, thresholds[args.alert_score],
                           args.top_k_alerts, args.max_alerts_per_entity,
                           allowlist_dst if len(allowlist_dst) else None, args.allowlist_margin)

    # Headline metrics on the held-out test split only (never train, whose
    # baselines were fit on themselves, nor val, which set the threshold).
    eval_split_name = "external_test" if alert_tag == "external_test" else "internal_test"
    ev = scores_all[scores_all["split"] == eval_split_name]
    det_metrics = detection_metrics(ev, score_col=args.alert_score, alert_z_thresh=thresholds[args.alert_score])
    det_metrics.update({"eval_split": eval_split_name, "threshold_source": thresh_source,
                        "target_fpr": args.target_fpr,
                        # Each split is sequenced on its own: entities restart warm-up at test start.
                        "context_policy": "fresh"})
    det_metrics["frozen_operating_point"]["calibration_population"] = {
        "split": "validation", "benign_windows": int(val_benign.sum()),
        "target_fpr": float(args.target_fpr),
        # Benign labels select the calibration rows; attack labels never touch the threshold.
        "labels_used_for_threshold": True, "attack_labels_used_for_threshold": False,
    }
    metrics_summary["detection"] = det_metrics
    metrics_summary["detection_by_label"] = detection_metrics_by_label(
        ev, score_col=args.alert_score, threshold=thresholds[args.alert_score])
    metrics_summary["detection_comparison"] = {
        col: {"overall": detection_metrics(ev, score_col=col, alert_z_thresh=thresholds[col]),
              "by_label": detection_metrics_by_label(ev, score_col=col, threshold=thresholds[col])}
        for col in ("combo_score", "entity_nll_z")
    }
    # 11d) Suppression policy: chosen on validation only, frozen, then
    # evaluated once on test. Test labels never influence the shipped policy.
    val_frame = pd.DataFrame({
        "entity_id": eva.astype(str), "timestamp": pd.to_datetime(tva, utc=True, unit="ns"),
        "Label": lva.astype(str), args.alert_score: val_scores[args.alert_score],
        "dst_parsed": [parse_dst_from_token(vocab[i - 2]) if 2 <= i < len(vocab) + 2 else "" for i in yva],
    })
    policy = select_suppression_policy(val_frame, args.alert_score, thresholds[args.alert_score],
                                       allowlist_dst, args.allowlist_margin, dedup_seconds=300)
    metrics_summary["suppression"] = {
        "policy": policy,
        "frozen_test": evaluate_policy(ev, args.alert_score, thresholds[args.alert_score], policy),
        "evaluated_before_export_cap": True,
    }
    effective_allowlist = set(policy["allowlist"])
    effective_dedup_seconds = policy["dedup_seconds"]
    alerts = select_alerts(scores_all, args.alert_score, thresholds[args.alert_score],
                           args.top_k_alerts, args.max_alerts_per_entity,
                           effective_allowlist, args.allowlist_margin,
                           dedup_seconds=effective_dedup_seconds)

    latency_source = Xte_ext if Xte_ext is not None and len(Xte_ext) else Xte_i
    if args.latency_iterations > 0 and latency_source is not None and len(latency_source):
        one = latency_source[:1]
        bench_x = np.repeat(one, args.latency_iterations, axis=0)
        metrics_summary["inference_benchmark"] = latency_benchmark(
            lambda: best_model(one, training=False),
            lambda n: [best_model(bench_x[i:i + 512], training=False)
                       for i in range(0, n, 512)],
            iterations=args.latency_iterations, warmup=min(100, args.latency_iterations), batch_size=512)
        metrics_summary["inference_benchmark"].update({
            "tensorflow": tf.__version__,
            "cuda_build": bool(tf.test.is_built_with_cuda()),
            "devices": [device.name for device in tf.config.list_physical_devices()],
        })

    save_detector_bundle(
        args.bundle_dir, args.best_model_path, vocab=vocab, destinations=dst_keep,
        bytes_edges=bytes_edges, entity_stats=ent_stats_df,
        global_nll_mean=global_mean, global_nll_std=global_std,
        window_baselines=win_baselines, seq_len=args.seq_len,
        score_definition={"variant": args.alert_score, "features": win_baselines["cols"],
                          "aggregation": "mean_absolute_robust_z",
                          "allowlist_margin": float(args.allowlist_margin),
                          "dedup_seconds": effective_dedup_seconds},
        threshold=thresholds[args.alert_score], allowlist=effective_allowlist,
        model_version=args.model_version,
        dataset={"train_csv": args.train_csv, "test_csv": args.test_csv,
                 "split_mode": args.split_mode, "seed": args.seed})
    source_paths = [args.train_csv] + ([args.test_csv] if args.test_csv else [])
    run_manifest = {
        "dataset_sources": [{"path": p, "sha256": sha256_file(p),
                             "rows": int(sum(1 for _ in open(p, "rb")) - 1)} for p in source_paths],
        "splits": split_manifest({"train": df_tr, "early_stop": df_early,
                                  "development_calibration": df_va,
                                  "frozen_test": df_external_test if df_external_test is not None else df_te_internal}),
        "configuration": vars(args), "seed": int(args.seed),
        "environment": {"python": sys.version, "platform": platform.platform(),
                        "tensorflow": tf.__version__, "cuda_build": bool(tf.test.is_built_with_cuda()),
                        "devices": [device.name for device in tf.config.list_physical_devices()]},
    }
    metrics_summary["run_manifest"] = run_manifest
    with open(os.path.join(out_dir, "run_manifest.json"), "w") as f:
        json.dump(run_manifest, f, indent=2)
    with open(os.path.join(out_dir, "metrics_summary.json"), "w") as f:
        json.dump(metrics_summary, f, indent=2)

    alerts_path = os.path.join(out_dir, f"log_alerts_{alert_tag}.csv")
    alerts.to_csv(alerts_path, index=False)

    timelines_dir = os.path.join(out_dir, f"entity_timelines_{alert_tag}")
    plot_entity_timelines(scores_all, alerts, out_dir=timelines_dir, max_entities=args.plot_max_entities,
                          score_col=args.alert_score)

    if args.export_alert_packets:
        packets_dir = args.alert_packets_dir
        if not os.path.isabs(packets_dir):
            packets_dir = os.path.join(out_dir, packets_dir)
        export_alert_packets(alerts_df=alerts, df_all_events=df_events_for_packets, seq_len=args.seq_len, out_dir=packets_dir)

    print("\nSaved:")
    print(f"  {args.best_model_path}  (best by val_loss)")
    print(f"  {meta_path}")
    print(f"  {hist_path}")
    print(f"  {os.path.join(out_dir, 'metrics_summary.json')}")
    print(f"  {alerts_path}")
    print(f"  {timelines_dir}/<entity>.png")
    if args.export_alert_packets:
        print(f"  {packets_dir}/manifest.csv")
        print(f"  {packets_dir}/alert_*.csv")
    if args.plot:
        print(f"  {os.path.join(out_dir, 'training_loss.png')}")
        print(f"  {os.path.join(out_dir, 'training_accuracy.png')}")
    print(f"  {os.path.join(out_dir, 'nll_hist_val.png')}")
    if Xte_ext is not None and len(Xte_ext) > 0:
        print(f"  {os.path.join(out_dir, 'nll_hist_external_test.png')}")
    elif len(Xte_i) > 0:
        print(f"  {os.path.join(out_dir, 'nll_hist_internal_test.png')}")

if __name__ == "__main__":
    main()
