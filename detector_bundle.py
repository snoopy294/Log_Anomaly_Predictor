"""Versioned detector bundle and shared offline/online scoring runtime."""

from __future__ import annotations

import hashlib
import json
import shutil
import threading
import time
import zipfile
from collections import OrderedDict
from pathlib import Path
from typing import Any, Callable

import numpy as np
import pandas as pd

from preprocessing import (EVENT_SCHEMA_VERSION, LEGACY_BUNDLE_EVENT_SCHEMA, SUPPORTED_EVENT_SCHEMAS,
                           bucket_bytes, bucket_dst, normalize_event)


SCHEMA_VERSION = "1.0"
BUNDLE_FILE = "bundle.json"
MODEL_FILE = "model.keras"


def _canonical_hash(value: dict) -> str:
    payload = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(payload).hexdigest()


def _file_hash(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def serialize_window_baselines(baselines: dict) -> dict:
    return {
        "features": list(baselines["cols"]),
        "global_median": {k: float(v) for k, v in baselines["g_med"].items()},
        "global_scale": {k: float(v) for k, v in baselines["g_scale"].items()},
        "entity_median": {str(i): {k: float(v) for k, v in row.items()}
                          for i, row in baselines["e_med"].to_dict("index").items()},
        "entity_scale": {str(i): {k: float(v) for k, v in row.items()}
                         for i, row in baselines["e_scale"].to_dict("index").items()},
    }


def save_detector_bundle(path: str | Path, model_path: str | Path, *, vocab: list[str],
                         destinations: set[str], bytes_edges, entity_stats: pd.DataFrame,
                         global_nll_mean: float, global_nll_std: float, window_baselines: dict,
                         seq_len: int, score_definition: dict, threshold: float,
                         allowlist: set[str] | None = None, model_version: str = "1",
                         dataset: dict | None = None) -> Path:
    """Persist every fitted component needed to reproduce a score."""
    target = Path(path)
    target.mkdir(parents=True, exist_ok=True)
    model_target = target / MODEL_FILE
    source = Path(model_path)
    if source.resolve() != model_target.resolve():
        shutil.copy2(source, model_target)
    stats = entity_stats.copy()
    stats["entity_id"] = stats["entity_id"].astype(str)
    data: dict[str, Any] = {
        "schema_version": SCHEMA_VERSION,
        "model_version": str(model_version),
        "model_file": MODEL_FILE,
        "seq_len": int(seq_len),
        "vocabulary": list(vocab),
        "token_ids": {"PAD": 0, "UNK": 1, "KNOWN_START": 2},
        "destinations": sorted(map(str, destinations)),
        "bytes_edges_log1p": [float(x) for x in bytes_edges],
        "entity_nll_stats": stats.to_dict("records"),
        "global_nll": {"mean": float(global_nll_mean), "std": float(global_nll_std)},
        "window_baselines": serialize_window_baselines(window_baselines),
        "score_definition": score_definition,
        "threshold": float(threshold),
        "allowlist": sorted(map(str, allowlist or set())),
        "dataset": dataset or {},
        "event_schema": EVENT_SCHEMA_VERSION,
        "runtime": {"keras_version": saved_keras_version(model_target)},
        "hashes": {"model_sha256": _file_hash(model_target)},
    }
    data["hashes"]["payload_sha256"] = _canonical_hash({k: v for k, v in data.items() if k != "hashes"})
    (target / BUNDLE_FILE).write_text(json.dumps(data, indent=2), encoding="utf-8")
    return target


def _version_tuple(version: str) -> tuple[int, ...]:
    parts = []
    for piece in str(version).split("."):
        digits = "".join(ch for ch in piece if ch.isdigit())
        if not digits:
            break
        parts.append(int(digits))
    return tuple(parts)


def saved_keras_version(model_path: str | Path) -> str | None:
    """Keras version recorded inside a .keras archive (its metadata.json)."""
    try:
        with zipfile.ZipFile(model_path) as archive:
            return json.loads(archive.read("metadata.json")).get("keras_version")
    except (zipfile.BadZipFile, KeyError, json.JSONDecodeError, OSError):
        return None


def check_keras_compatibility(model_path: str | Path, installed: str) -> None:
    """Keras only promises to read archives written by the same or an older
    Keras: newer versions add layer-config fields (e.g. MultiHeadAttention's
    use_gate/sliding_window in 3.15) that older deserializers reject."""
    saved = saved_keras_version(model_path)
    if saved and _version_tuple(installed) < _version_tuple(saved):
        raise RuntimeError(
            f"detector model was saved with Keras {saved} but Keras {installed} is installed; "
            f"install the pinned runtime with `pip install -r requirements.txt` "
            f"(Keras >= {saved}) to load this bundle")


def bundle_event_schema(data: dict) -> str:
    return str(data.get("event_schema", LEGACY_BUNDLE_EVENT_SCHEMA))


def load_detector_bundle(path: str | Path, *, load_model: bool = True) -> tuple[dict, Any]:
    root = Path(path)
    data = json.loads((root / BUNDLE_FILE).read_text(encoding="utf-8"))
    if data.get("schema_version") != SCHEMA_VERSION:
        raise RuntimeError(f"unsupported detector bundle schema {data.get('schema_version')!r}")
    expected_payload = _canonical_hash({k: v for k, v in data.items() if k != "hashes"})
    if data.get("hashes", {}).get("payload_sha256") != expected_payload:
        raise RuntimeError("detector bundle payload hash mismatch")
    if bundle_event_schema(data) not in SUPPORTED_EVENT_SCHEMAS:
        raise RuntimeError(f"bundle expects event schema {bundle_event_schema(data)!r}; this "
                           f"server implements {sorted(SUPPORTED_EVENT_SCHEMAS)}")
    model_path = root / data["model_file"]
    if _file_hash(model_path) != data["hashes"].get("model_sha256"):
        raise RuntimeError("detector bundle model hash mismatch")
    model = None
    if load_model:
        import keras
        # Importing registers the custom layer for fresh processes that load a
        # bundle without importing the training entry point.
        from model import TakeLastToken
        check_keras_compatibility(model_path, keras.__version__)
        model = keras.models.load_model(model_path, custom_objects={"TakeLastToken": TakeLastToken})
        expected = len(data["vocabulary"]) + 2
        if int(model.output_shape[-1]) != expected:
            raise RuntimeError(f"bundle/model vocabulary mismatch: {expected} != {model.output_shape[-1]}")
        if int(model.input_shape[-1]) != int(data["seq_len"]):
            raise RuntimeError("bundle/model sequence length mismatch")
    return data, model


class _EntityState:
    """Everything the runtime remembers about one entity. Mutated only while
    `lock` is held, so read-context -> infer -> append is atomic per entity."""

    __slots__ = ("lock", "buffer", "last_alert_time", "pending", "events_seen",
                 "first_seen", "last_seen")

    def __init__(self):
        self.lock = threading.Lock()
        self.buffer: list[dict] = []
        self.last_alert_time: pd.Timestamp | None = None
        self.pending = 0          # threads holding a reference; such a state is never evicted
        self.events_seen = 0
        self.first_seen = None
        self.last_seen = None


class DetectorRuntime:
    """Canonical stateful scorer used by both offline fixtures and Flask.

    Thread safety: each entity has its own lock, held from reading its context
    until the event is appended, so concurrent events for one entity are scored
    one after another (each sees the previous one in its context) while events
    for different entities run in parallel. State lives in this object, i.e.
    in one process; see backend.py for how the server owns it.

    Memory: each entity keeps at most seq_len events. With max_entities set,
    the least recently seen idle entity is evicted once the limit is passed
    (it then restarts warm-up if it reappears). Offline scoring leaves the
    limit off so its results never depend on eviction.
    """

    def __init__(self, bundle: dict, model: Any, *,
                 ablations: dict[str, tuple[str, ...]] | None = None,
                 max_entities: int | None = None):
        if max_entities is not None and max_entities < 1:
            raise ValueError("max_entities must be >= 1")
        self.bundle, self.model = bundle, model
        self.vocab = list(bundle["vocabulary"])
        self.token_map = {token: i + 2 for i, token in enumerate(self.vocab)}
        self.destinations = set(bundle["destinations"])
        self.edges = np.asarray(bundle["bytes_edges_log1p"], dtype=float)
        self.seq_len = int(bundle["seq_len"])
        self.threshold = float(bundle["threshold"])
        self.allowlist = set(map(str, bundle.get("allowlist", [])))
        self.max_entities = max_entities
        self._entities: OrderedDict[str, _EntityState] = OrderedDict()
        self._guard = threading.Lock()
        self.evicted_entities = 0
        self.warmed_up = False
        self.last_latency_ms = None
        self.entity_nll = {str(row["entity_id"]): (float(row["mean_nll"]), float(row["std_nll"]))
                           for row in bundle["entity_nll_stats"]}
        features = list(bundle["window_baselines"]["features"])
        self.ablations: dict[str, list[str]] = {}
        for name, dropped in (ablations or {}).items():
            unknown = set(dropped) - set(features)
            if unknown:
                raise ValueError(f"ablation {name!r} drops unknown features {sorted(unknown)}")
            kept = [f for f in features if f not in set(dropped)]
            if not kept:
                raise ValueError(f"ablation {name!r} drops every feature")
            self.ablations[name] = kept

    # ---- entity state -------------------------------------------------
    def _checkout(self, entity: str) -> _EntityState:
        with self._guard:
            state = self._entities.get(entity)
            if state is None:
                state = self._entities[entity] = _EntityState()
            else:
                self._entities.move_to_end(entity)
            state.pending += 1
            self._evict_locked()
            return state

    def _checkin(self, state: _EntityState) -> None:
        with self._guard:
            state.pending -= 1

    def _evict_locked(self) -> None:
        if self.max_entities is None:
            return
        excess = len(self._entities) - self.max_entities
        if excess <= 0:
            return
        victims = []
        for entity, state in self._entities.items():   # oldest first
            if state.pending == 0:
                victims.append(entity)
                if len(victims) == excess:
                    break
        for entity in victims:
            del self._entities[entity]
        self.evicted_entities += len(victims)

    @property
    def buffers(self) -> dict[str, list[dict]]:
        """Read-only snapshot of each entity's retained events."""
        with self._guard:
            return {entity: list(state.buffer) for entity, state in self._entities.items()}

    def entity_count(self) -> int:
        with self._guard:
            return len(self._entities)

    def entity_summary(self, entity: str) -> dict | None:
        with self._guard:
            state = self._entities.get(str(entity))
        if state is None:
            return None
        with state.lock:
            return {"events_seen": state.events_seen, "first_seen": state.first_seen,
                    "last_seen": state.last_seen, "context_events": len(state.buffer)}

    def context_token_ids(self, entity: str) -> list[int] | None:
        """Token ids of the entity's current full context, or None if it is still warming up."""
        with self._guard:
            state = self._entities.get(str(entity))
        if state is None:
            return None
        with state.lock:
            if len(state.buffer) < self.seq_len:
                return None
            return [self.token_id(e) for e in state.buffer[-self.seq_len:]]

    # ---- tokens and features -----------------------------------------
    def token_string(self, event: dict) -> str:
        return (f"{str(event.get('event_type', 'UNK'))}|{bucket_dst(event.get('dst_id', ''), self.destinations)}"
                f"|{bucket_bytes(event.get('bytes', 0), self.edges)}")

    def token_id(self, event: dict) -> int:
        return self.token_map.get(self.token_string(event), 1)

    def token_name(self, token_id: int) -> str:
        if token_id == 0:
            return "PAD"
        return self.vocab[token_id - 2] if 2 <= token_id < len(self.vocab) + 2 else "UNK"

    def _window_features(self, context: list[dict], target: dict, nll: float) -> dict[str, float]:
        events = context + [target]
        tokens = np.asarray([self.token_id(e) for e in events])
        destinations = np.asarray([str(e.get("dst_id", "")) for e in events])
        byte_values = np.log1p(np.clip([float(e.get("bytes", 0) or 0) for e in events], 0, None))
        _, tc = np.unique(tokens, return_counts=True)
        _, dc = np.unique(destinations, return_counts=True)
        return {"tok_uniq": float(len(tc)), "tok_top_share": float(tc.max() / len(tokens)),
                "dst_uniq": float(len(dc)), "dst_top_share": float(dc.max() / len(tokens)),
                "bytes_mean": float(byte_values.mean()), "bytes_std": float(byte_values.std()),
                "repeat_last": float(tokens[-1] == tokens[-2]), "nll": float(nll)}

    def feature_contributions(self, entity: str, features: dict[str, float],
                              names: list[str] | None = None) -> dict[str, dict[str, float]]:
        """Per feature: value, entity baseline and |robust z|. The combo score is
        exactly the mean of the |robust z| values, so these are its contributions."""
        baseline = self.bundle["window_baselines"]
        med = baseline["entity_median"].get(entity, baseline["global_median"])
        scale = baseline["entity_scale"].get(entity, baseline["global_scale"])
        out = {}
        for name in (names if names is not None else baseline["features"]):
            z = float(abs(np.clip((features[name] - med[name]) / max(scale[name], 1e-6), -50, 50)))
            out[name] = {"value": float(features[name]), "baseline_median": float(med[name]),
                         "baseline_scale": float(scale[name]), "abs_robust_z": z}
        return out

    def _score_features(self, entity: str, features: dict[str, float],
                        names: list[str] | None = None) -> tuple[float, str]:
        contributions = {k: v["abs_robust_z"]
                         for k, v in self.feature_contributions(entity, features, names).items()}
        return float(np.mean(list(contributions.values()))), max(contributions, key=contributions.get)

    def compute_nll_batch(self, events: pd.DataFrame, batch_size: int = 512) -> dict[Any, float]:
        """Precompute nll for every event with a full causal context, via batched model calls.

        The model call is a pure function of its input window (no state carried
        across calls), so this produces identical nll values to calling
        `score_event` one at a time -- just with far fewer, much larger model
        calls. Returns a dict from `events.index` label to nll, present only for
        events that have a full seq_len context (matching score_event's guard).
        """
        seq_len = int(self.bundle["seq_len"])
        ordered = events.sort_values(["entity_id", "timestamp"], kind="stable")
        context_batches, target_batches, index_batches = [], [], []
        for _, group in ordered.groupby("entity_id", sort=False):
            n = len(group)
            if n <= seq_len:
                continue
            tokens = np.asarray([self.token_id(e) for e in group.to_dict("records")], dtype=np.int32)
            context_batches.append(np.lib.stride_tricks.sliding_window_view(tokens[:-1], seq_len))
            target_batches.append(tokens[seq_len:])
            index_batches.append(group.index.to_numpy()[seq_len:])
        if not context_batches:
            return {}
        contexts = np.concatenate(context_batches, axis=0)
        targets = np.concatenate(target_batches, axis=0)
        indices = np.concatenate(index_batches, axis=0)
        nlls = np.empty(len(targets), dtype=float)
        for start in range(0, len(contexts), batch_size):
            probs = np.asarray(self.model(contexts[start:start + batch_size], training=False))
            batch_targets = targets[start:start + batch_size]
            in_range = batch_targets < probs.shape[1]
            rows = np.arange(len(batch_targets))
            picked = np.where(in_range, probs[rows, np.clip(batch_targets, 0, probs.shape[1] - 1)], 1e-9)
            nlls[start:start + len(batch_targets)] = -np.log(np.clip(picked, 1e-9, 1))
        return {index: float(nll) for index, nll in zip(indices, nlls)}

    def score_event(self, event: dict, *, update: bool = True, precomputed_nll: float | None = None,
                    details: bool = False,
                    on_result: Callable[[dict, dict | None, int], None] | None = None) -> dict | None:
        """Score `event` against the entity's prior context, then append it.

        The whole event is validated before any state is touched; an invalid
        event raises EventValidationError and leaves the runtime unchanged.
        Scoring, the suppression cooldown, the append and `on_result` (called
        with the normalized event, the result or None while warming up, and
        the context length) all happen under the entity's lock, so they are
        atomic with respect to other events for the same entity. If inference
        raises, nothing is appended.
        """
        event = normalize_event(event)
        entity = event["entity_id"]
        seq_len = self.seq_len
        state = self._checkout(entity)
        try:
            with state.lock:
                context = state.buffer[-seq_len:]
                result = None
                if len(context) == seq_len:
                    result = self._score(entity, context, event, state, precomputed_nll, details)
                if update:
                    state.buffer.append(event)
                    del state.buffer[:-seq_len]
                    state.events_seen += 1
                    if state.first_seen is None:
                        state.first_seen = event["timestamp"]
                    state.last_seen = event["timestamp"]
                if on_result is not None:
                    on_result(event, result, len(context))
                return result
        finally:
            self._checkin(state)

    def _score(self, entity: str, context: list[dict], event: dict, state: _EntityState,
               precomputed_nll: float | None, details: bool) -> dict:
        target_id = self.token_id(event)
        context_ids = [self.token_id(e) for e in context]
        if precomputed_nll is not None:
            nll = precomputed_nll
        else:
            x = np.asarray([context_ids], dtype=np.int32)
            start = time.perf_counter()
            probs = np.asarray(self.model(x, training=False))[0]
            self.last_latency_ms = (time.perf_counter() - start) * 1000
            self.warmed_up = True
            nll = float(-np.log(np.clip(probs[target_id] if target_id < len(probs) else 1e-9, 1e-9, 1)))
        mean, std = self.entity_nll.get(entity, (self.bundle["global_nll"]["mean"], self.bundle["global_nll"]["std"]))
        nll_z = float((nll - mean) / max(std, 1e-6))
        features = self._window_features(context, event, nll)
        variant = self.bundle["score_definition"].get("variant", "combo_score")
        if variant != "entity_nll_z":
            contributions = self.feature_contributions(entity, features)
            score = float(np.mean([c["abs_robust_z"] for c in contributions.values()]))
            top_feature = max(contributions, key=lambda k: contributions[k]["abs_robust_z"])
        else:
            contributions = {"nll": {"value": nll, "baseline_median": mean,
                                     "baseline_scale": max(std, 1e-6), "abs_robust_z": abs(nll_z)}}
            score, top_feature = nll_z, "nll"
        threshold = self.threshold
        suppressed = (str(event["dst_id"]) in self.allowlist
                      and score < threshold + float(self.bundle["score_definition"].get("allowlist_margin", 0)))
        dedup_seconds = int(self.bundle["score_definition"].get("dedup_seconds", 0))
        timestamp = event["timestamp"]
        duplicate = (dedup_seconds > 0 and state.last_alert_time is not None
                     and (timestamp - state.last_alert_time).total_seconds() < dedup_seconds)
        is_anomaly = bool(score >= threshold and not suppressed and not duplicate)
        if is_anomaly:
            state.last_alert_time = timestamp
        result = {"entity_id": entity, "timestamp": timestamp, "score": score,
                  "threshold": threshold, "nll": nll, "nll_z": nll_z,
                  "top_contributing_feature": top_feature,
                  "is_anomaly": is_anomaly,
                  "suppressed": bool(suppressed or duplicate), "model_version": self.bundle["model_version"],
                  "warm_up_state": "warm", "batch_one_latency_ms": self.last_latency_ms}
        if details:
            result.update({"score_variant": variant, "feature_contributions": contributions,
                           "context_token_ids": context_ids, "target_token_id": target_id})
        for name, kept in self.ablations.items():
            result[f"score_{name}"] = self._score_features(entity, features, kept)[0]
        return result


def score_events(events: pd.DataFrame, runtime: DetectorRuntime) -> pd.DataFrame:
    """Score a frame causally with the exact serving runtime (zero-shot safe)."""
    rows = []
    ordered = events.sort_values("timestamp", kind="stable")
    for event in ordered.to_dict("records"):
        result = runtime.score_event(event)
        if result is not None:
            result["Label"] = str(event.get("Label", ""))
            result["dst_id"] = str(event.get("dst_id", ""))
            if "event_row_id" in event:
                result["event_row_id"] = event["event_row_id"]
            rows.append(result)
    return pd.DataFrame(rows)


def score_events_batched(events: pd.DataFrame, runtime: DetectorRuntime, batch_size: int = 512) -> pd.DataFrame:
    """Offline-only equivalent of score_events, batching model calls for throughput.

    Produces identical output to score_events (same nll, score, threshold,
    suppression/dedup decisions) since the model call is a pure function of its
    input window; only the model-call step is batched instead of one-at-a-time.
    Not for live/streaming serving -- it requires the full frame up front.
    """
    nll_by_index = runtime.compute_nll_batch(events, batch_size=batch_size)
    rows = []
    ordered = events.sort_values("timestamp", kind="stable")
    for index, event in zip(ordered.index, ordered.to_dict("records")):
        result = runtime.score_event(event, precomputed_nll=nll_by_index.get(index))
        if result is not None:
            result["Label"] = str(event.get("Label", ""))
            result["dst_id"] = str(event.get("dst_id", ""))
            if "event_row_id" in event:
                result["event_row_id"] = event["event_row_id"]
            rows.append(result)
    return pd.DataFrame(rows)
