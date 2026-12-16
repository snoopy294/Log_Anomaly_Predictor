"""Vectorized raw scores for retrospective studies. No suppression or state mutation."""
from copy import deepcopy
import json
from pathlib import Path

import numpy as np
import pandas as pd

import hashlib

from benchmark_metrics import is_benign
from detector_bundle import DetectorRuntime, _canonical_hash

# Canonical context policy for comparable evaluations (EVALUATION_PROTOCOL.md):
# replay calibration and test as one chronological stream, so an entity's
# calibration-period history carries into test, as it would in a detector that
# does not restart at midnight. Rows are identified by their source
# event_row_id; comparisons use identical eligible IDs; coverage is separate.
CARRIED_CONTEXT = "carried"
# new.py's primary benchmark builds each split separately: every entity
# restarts its 16-event warm-up at the start of test.
FRESH_CONTEXT = "fresh"


def carried_stream(development: pd.DataFrame, test: pd.DataFrame) -> pd.DataFrame:
    """Development then test as one stream. event_row_id becomes the stream
    position (the row key raw_scores returns); source_row_id keeps the
    load_and_adapt_events id, the key shared with new.py's evaluation."""
    stream = pd.concat([development, test], ignore_index=True)
    if "event_row_id" in stream:
        stream["source_row_id"] = stream["event_row_id"].astype(np.int64)
    stream["event_row_id"] = np.arange(len(stream))
    stream["is_test"] = np.arange(len(stream)) >= len(development)
    return stream


def event_id_digest(ids) -> str:
    """Order-free SHA-256 of a set of integer event IDs."""
    values = np.unique(np.asarray(ids, dtype=np.int64))
    return hashlib.sha256(values.astype("<i8").tobytes()).hexdigest()


def behavior_bundle(source, threshold, directory=None):
    data = deepcopy(source)
    names = [k for k in data["window_baselines"]["features"] if k != "nll"]
    data["window_baselines"]["features"] = names
    data["score_definition"] = dict(variant="behavior", features=names, dedup_seconds=0)
    data.update(model_file=None, model_version=source["model_version"] + "-behavior",
                threshold=float(threshold), allowlist=[], parent_hashes=data.pop("hashes", {}))
    data["hashes"] = {"payload_sha256": _canonical_hash(data)}
    if directory:
        path = Path(directory)
        path.mkdir(parents=True, exist_ok=True)
        (path / "bundle.json").write_text(json.dumps(data, indent=2), encoding="utf8")
    return data


def windows(events, runtime):
    ids, values = runtime.compute_window_features_batch(events)
    return pd.DataFrame(values, index=ids, columns=runtime.WINDOW_FEATURES)


def raw_scores(events, runtime, *, with_features=False):
    """with_features adds the raw window features and each feature's robust z as columns."""
    if not events.index.is_unique:
        raise ValueError("unique row keys required")
    layout = runtime._offline_layout(events)
    ids, values = runtime.compute_window_features_batch(events, layout=layout)
    features = pd.DataFrame(values, index=ids, columns=runtime.WINDOW_FEATURES)
    out = events.loc[ids, [k for k in ("timestamp", "entity_id", "dst_id", "Label", "event_row_id")
                           if k in events]].copy()
    entities = out.entity_id
    if not runtime.behavior:
        features["nll"] = pd.Series(runtime.compute_nll_batch(events, layout=layout))
        out["nll"] = features.nll
        default = runtime.bundle["global_nll"]
        stats = pd.DataFrame.from_dict(runtime.entity_nll, orient="index", columns=["mean", "std"])
        mean = entities.map(stats["mean"]).fillna(default["mean"])
        std = entities.map(stats["std"]).fillna(default["std"]).clip(lower=1e-6)
        out["nll_z"] = (features.nll - mean) / std
    base = runtime.bundle["window_baselines"]
    names = base["features"]
    z = np.empty((len(out), len(names)))
    for i, name in enumerate(names):
        def lookup(stat):
            table = {k: v[name] for k, v in base["entity_" + stat].items()}
            return entities.map(table).fillna(base["global_" + stat][name]).to_numpy(float)
        z[:, i] = np.minimum(50, np.abs(features[name].to_numpy() - lookup("median")) /
                             np.maximum(1e-6, lookup("scale")))
    out["score"] = z.mean(axis=1)
    out["top_contributing_feature"] = np.asarray(names)[z.argmax(axis=1)]
    out["score_without_nll"] = z[:, [k != "nll" for k in names]].mean(axis=1)
    if with_features:
        for i, name in enumerate(names):
            out["z_" + name] = z[:, i]
            out["raw_" + name] = features[name].to_numpy()
    return out.reindex(events.index.intersection(out.index, sort=False)).sort_values("timestamp", kind="stable")


def coverage(events, scores, threshold, known, *, invalid=None, dropped=None):
    """All rows in time order. Episodes split after 5 minutes of inactivity per family/host."""
    if not events.index.is_unique or not scores.index.is_unique or not scores.index.isin(events.index).all():
        raise ValueError("row keys must be unique and belong to the input")
    frame = events[["timestamp", "entity_id", "Label"]].copy()
    frame["role"] = np.where(frame.entity_id.isin(known), "known destination", "new destination")
    frame["state"] = "warming"
    for mask, status in ((invalid, "invalid"), (dropped, "dropped")):
        if mask is not None:
            frame.loc[mask, "state"] = status
    if not scores.map(np.isfinite).all() or (frame.loc[scores.index, "state"] != "warming").any():
        raise ValueError("invalid scored population")
    frame.loc[scores.index, "state"] = "scored"
    frame["hit"] = scores.reindex(events.index).ge(threshold)
    counts = frame.groupby(["Label", "role", "state"], dropna=False).size().unstack(fill_value=0)
    if counts.to_numpy().sum() != len(frame):
        raise ValueError("coverage mismatch")
    attack = ~is_benign(frame.Label)
    attacks = frame.loc[attack].copy()
    groups = ["entity_id", "Label"]
    gap = attacks.groupby(groups, dropna=False).timestamp.diff()
    attacks["episode"] = (gap.isna() | gap.gt(pd.Timedelta(minutes=5))).astype(int)
    attacks["episode"] = attacks.groupby(groups, dropna=False).episode.cumsum()
    episodes = attacks.groupby(groups + ["episode"], dropna=False).hit.any()

    def rates(mask):
        tp = int((frame.hit & attack & mask).sum())
        fp = int((frame.hit & ~attack & mask).sum())
        pos = int((attack & mask).sum())
        neg = int((~attack & mask).sum())
        return dict(attacks=pos, benign=neg, tp=tp, fp=fp, recall=tp / pos if pos else None,
                    fpr=fp / neg if neg else None, precision=tp / (tp + fp) if tp + fp else None)

    return frame, dict(rows=len(frame), counts=counts.reset_index().to_dict("records"),
                       all_rows=rates(True), eligible=rates(frame.state.eq("scored")),
                       episodes=dict(total=len(episodes), detected=int(episodes.sum()),
                                     recall=float(episodes.mean()) if len(episodes) else None))


def tie_sensitivity(events, bundle, seed=42):
    runtime = DetectorRuntime(bundle, None)
    original = raw_scores(events, runtime).score
    shuffled = events.sample(frac=1, random_state=seed).sort_values("timestamp", kind="stable")
    alternate = raw_scores(shuffled, runtime).score
    common = original.index.intersection(alternate.index)
    movement = (original.loc[common].rank(pct=True) - alternate.loc[common].rank(pct=True)).abs()
    return dict(seed=seed, common=len(common), changed_eligibility=len(original) - len(common),
                mean_absolute_rank_shift=float(movement.mean()), p95=float(movement.quantile(.95)))
