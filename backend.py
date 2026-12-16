#!/usr/bin/env python3
"""
backend.py — Flask REST API serving one versioned detector bundle
------------------------------------------------------------------
Detectors are trained and calibrated by new.py and loaded here as a bundle;
this server never trains.

State ownership
    All live state (each entity's context, suppression cooldowns, alerts,
    counters, timeline) lives in this one process. Run exactly one server
    process; threads are fine (Flask's threaded server, or
    `gunicorn -w 1 --threads 8 backend:app`). Several worker processes would
    each see a disjoint subset of an entity's events and break causal scoring.
    To scale out, shard entities across independent single-process instances
    (e.g. hash entity_id at the load balancer) so each entity has one owner.
"""

import json
import math
import os
import threading

from collections import OrderedDict, deque
from datetime import datetime, timezone
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
from flask import Flask, jsonify, request, send_file
from flask_cors import CORS

from detector_bundle import DetectorRuntime, bundle_event_schema, load_detector_bundle
from model import get_important_events
from preprocessing import EVENT_SCHEMA, EventValidationError, event_types_from_vocabulary, normalize_event

DEFAULT_CORS_ORIGINS = "http://localhost:5000,http://127.0.0.1:5000"
BASE_DIR = os.path.dirname(os.path.abspath(__file__))


def cors_origins_from_env(environ=os.environ) -> List[str]:
    """Comma-separated CORS_ORIGINS, defaulting to the local dashboard only."""
    raw = environ.get("CORS_ORIGINS", DEFAULT_CORS_ORIGINS)
    return [o.strip() for o in raw.split(",") if o.strip()]


def server_settings_from_env(environ=os.environ) -> Dict:
    """Host/port/debug for app.run. Defaults: loopback only, debug off.
    Uses app-namespaced BACKEND_HOST/BACKEND_PORT so ambient HOST/PORT
    (tcsh exports HOST; other dev servers export PORT) cannot change the bind.
    Debug is enabled only by an explicit FLASK_DEBUG=1/true/yes/on."""
    return {
        "host": environ.get("BACKEND_HOST", "127.0.0.1"),
        "port": int(environ.get("BACKEND_PORT", "5000")),
        "debug": environ.get("FLASK_DEBUG", "").strip().lower() in {"1", "true", "yes", "on"},
    }


app = Flask(__name__)
app.config["MAX_CONTENT_LENGTH"] = 64 * 1024  # one event is a few hundred bytes
CORS(app, origins=cors_origins_from_env())

# Loaded detector (set by load_model_and_config)
MODEL = None
MODEL_META = None
VOCAB = None
DETECTOR_RUNTIME: Optional[DetectorRuntime] = None

CONFIG = {
    "out_dir": "outputs",
    "alert_threshold": None,
    "bundle_path": os.environ.get("DETECTOR_BUNDLE_PATH", "models/detector_bundle"),
    "max_entities": int(os.environ.get("BACKEND_MAX_ENTITIES", "50000")),
    "max_alerts": int(os.environ.get("BACKEND_MAX_ALERTS", "1000")),
    "history_hours": 7 * 24,
}


# ============================================
# SERVING STATE (alerts, counters, timeline)
# ============================================

def _iso(ts) -> Optional[str]:
    if ts is None:
        return None
    return pd.Timestamp(ts).isoformat()


def _hour_key(ts: datetime) -> int:
    return int(ts.timestamp() // 3600)


def severity(score: float, threshold: float) -> str:
    """How far past its threshold an alert is, as a ratio of the threshold.
    Only alerts (score >= threshold) get a severity."""
    ratio = score / threshold if threshold > 0 else math.inf
    return "high" if ratio >= 2.0 else "medium" if ratio >= 1.5 else "low"


class ServingState:
    """Dashboard-facing record of everything the runtime scored. Reads never
    consume anything; every counter is cumulative since the server started."""

    def __init__(self, max_alerts: int = 1000, history_hours: int = 168, latency_samples: int = 100):
        self._lock = threading.Lock()
        self.max_alerts = max_alerts
        self.history_hours = history_hours
        self.alerts: "OrderedDict[int, dict]" = OrderedDict()
        self.next_alert_id = 1
        self.events_ingested = 0
        self.events_scored = 0
        self.anomalies_flagged = 0
        self.suppressed = 0
        self.latency_ms = deque(maxlen=latency_samples)
        # hour key -> {"events", "scored", "anomalies", "nll_sum"} keyed by server receive time
        self.hours: Dict[int, Dict[str, float]] = {}

    def record(self, event: dict, result: Optional[dict], received_at: datetime) -> Optional[int]:
        with self._lock:
            self.events_ingested += 1
            key = _hour_key(received_at)
            bucket = self.hours.setdefault(key, {"events": 0, "scored": 0, "anomalies": 0, "nll_sum": 0.0})
            bucket["events"] += 1
            for old in [k for k in self.hours if k <= key - self.history_hours]:
                del self.hours[old]
            if result is None:
                return None
            self.events_scored += 1
            bucket["scored"] += 1
            if result["nll"] is not None:
                bucket["nll_sum"] += float(result["nll"])
                bucket["nll_count"] = bucket.get("nll_count", 0) + 1
            if result.get("batch_one_latency_ms") is not None:
                self.latency_ms.append(float(result["batch_one_latency_ms"]))
            if result.get("suppressed"):
                self.suppressed += 1
            if not result["is_anomaly"]:
                return None
            self.anomalies_flagged += 1
            bucket["anomalies"] += 1
            alert_id = result.get("stable_id", self.next_alert_id)
            self.next_alert_id += 1
            self.alerts[alert_id] = {
                "id": alert_id,
                "entity_id": event["entity_id"],
                "event": {"event_type": event["event_type"], "dst_id": event["dst_id"],
                          "bytes": event["bytes"], "timestamp": _iso(event["timestamp"])},
                "received_at": received_at.isoformat(),
                "score": float(result["score"]),
                "threshold": float(result["threshold"]),
                "nll": result["nll"],
                "nll_z": result["nll_z"],
                "top_contributing_feature": result["top_contributing_feature"],
                "score_variant": result.get("score_variant"),
                "feature_contributions": result.get("feature_contributions"),
                "context_token_ids": result.get("context_token_ids"),
                "target_token_id": result.get("target_token_id"),
                "model_version": result.get("model_version"),
            }
            while len(self.alerts) > self.max_alerts:
                self.alerts.popitem(last=False)
            return alert_id

    def alert(self, alert_id: int) -> Optional[dict]:
        with self._lock:
            return self.alerts.get(alert_id)

    def recent_alerts(self, limit: int) -> List[dict]:
        with self._lock:
            return list(reversed(self.alerts.values()))[:limit]

    def timeline(self, hours: int, now: datetime) -> List[dict]:
        """Complete UTC hour buckets ending with the current hour."""
        current = _hour_key(now)
        with self._lock:
            out = []
            for key in range(current - hours + 1, current + 1):
                b = self.hours.get(key, {"events": 0, "scored": 0, "anomalies": 0, "nll_sum": 0.0})
                out.append({
                    "bucket_start": datetime.fromtimestamp(key * 3600, tz=timezone.utc).isoformat(),
                    "events": int(b["events"]),
                    "scored": int(b["scored"]),
                    "anomalies": int(b["anomalies"]),
                    "mean_nll": (b["nll_sum"] / b["nll_count"]) if b.get("nll_count") else None,
                })
            return out

    def snapshot(self) -> dict:
        with self._lock:
            return {"events_ingested": self.events_ingested, "events_scored": self.events_scored,
                    "anomalies_flagged": self.anomalies_flagged, "suppressed": self.suppressed,
                    "latency_ms": list(self.latency_ms)}


SERVING = ServingState(CONFIG["max_alerts"], CONFIG["history_hours"])


def reset_serving_state() -> None:
    global SERVING
    SERVING = ServingState(CONFIG["max_alerts"], CONFIG["history_hours"])


# ============================================
# INITIALIZATION
# ============================================

def load_model_and_config():
    """Load the versioned detector bundle. Detectors are trained and calibrated
    exclusively by new.py; there is no legacy raw-.keras loading path."""
    global MODEL, MODEL_META, VOCAB, DETECTOR_RUNTIME

    bundle_path = CONFIG["bundle_path"]
    if not os.path.exists(os.path.join(bundle_path, "bundle.json")):
        print(f"! No detector bundle found at {bundle_path}. Train one with new.py first.")
        return

    try:
        meta, model = load_detector_bundle(bundle_path)
    except Exception as e:
        raise RuntimeError(f"detector bundle failed validation: {e}") from e
    MODEL_META, MODEL = meta, model
    DETECTOR_RUNTIME = DetectorRuntime(MODEL_META, MODEL, max_entities=CONFIG["max_entities"],
                                       checkpoint=os.getenv("DETECTOR_CHECKPOINT"))
    VOCAB = MODEL_META["vocabulary"]
    CONFIG["alert_threshold"] = float(MODEL_META["threshold"])
    reset_serving_state()
    print(f"+ Detector bundle {MODEL_META['model_version']} loaded from {bundle_path}")


# ============================================
# HELPERS
# ============================================

def tokenize_event(event: Dict) -> int:
    """Token id via the shared DetectorRuntime; UNK (1) if no bundle is loaded."""
    if DETECTOR_RUNTIME is None:
        return 1
    return DETECTOR_RUNTIME.token_id(event)


def token_name(token_id: int) -> str:
    if DETECTOR_RUNTIME is not None:
        return DETECTOR_RUNTIME.token_name(token_id)
    vocab = VOCAB or []
    return vocab[token_id - 2] if 2 <= token_id < len(vocab) + 2 else ("PAD" if token_id == 0 else "UNK")


def _json_body():
    body = request.get_json(silent=True)
    if not isinstance(body, dict):
        return None
    return body


def _no_detector():
    return jsonify({"error": "No detector bundle is loaded; scoring is unavailable.",
                    "status": "unavailable"}), 503


def compute_anomaly_score(entity_id: str, actual_event: Dict) -> Optional[Dict]:
    """Score one event via the shared DetectorRuntime (no dashboard recording).
    Returns None if no detector bundle is loaded — there is no legacy fallback."""
    if DETECTOR_RUNTIME is None:
        return None
    event = dict(actual_event)
    event["entity_id"] = entity_id
    return DETECTOR_RUNTIME.score_event(event, update=True)


def _public_result(result: dict) -> dict:
    out = {k: v for k, v in result.items() if k not in {"context_token_ids", "target_token_id"}}
    out["timestamp"] = _iso(result["timestamp"])
    return out


# ============================================
# API ENDPOINTS
# ============================================

@app.route('/api/health', methods=['GET'])
def health_check():
    return jsonify({
        "status": "healthy",
        "model_loaded": DETECTOR_RUNTIME is not None,
        "model_version": MODEL_META.get("model_version") if MODEL_META else None,
        "warm_up_state": ("warm" if DETECTOR_RUNTIME and DETECTOR_RUNTIME.warmed_up else "cold"),
        "batch_one_latency_ms": DETECTOR_RUNTIME.last_latency_ms if DETECTOR_RUNTIME else None,
        "timestamp": datetime.now(timezone.utc).isoformat()
    })


@app.route('/api/ready', methods=['GET'])
def readiness_check():
    """Readiness: 200 only when a detector is loaded and events can be scored.
    /api/health stays a liveness probe and answers 200 either way."""
    ready = DETECTOR_RUNTIME is not None
    return jsonify({"ready": ready,
                    "model_version": MODEL_META.get("model_version") if ready and MODEL_META else None}), \
        (200 if ready else 503)


@app.route('/api/schema', methods=['GET'])
def get_schema():
    """The event schema the loaded bundle expects, for clients and the dashboard."""
    body = {"event_schema": EVENT_SCHEMA, "model_loaded": DETECTOR_RUNTIME is not None}
    if MODEL_META is not None:
        body.update({
            "bundle_event_schema": bundle_event_schema(MODEL_META),
            "event_types": event_types_from_vocabulary(MODEL_META["vocabulary"]),
            "seq_len": int(MODEL_META["seq_len"]),
            "score_variant": MODEL_META["score_definition"].get("variant", "combo_score"),
            "threshold": float(MODEL_META["threshold"]),
        })
    return jsonify(body)


@app.route('/api/stats', methods=['GET'])
def get_stats():
    """System statistics. Read-only: polling never changes what it reports."""
    snap = SERVING.snapshot()
    now = datetime.now(timezone.utc)
    last_two = SERVING.timeline(2, now)

    def trend(current, previous):
        if previous == 0:
            return 0.0 if current == 0 else 100.0
        return round((current - previous) / previous * 100, 1)

    model_accuracy = None
    metrics_path = os.path.join(CONFIG.get("out_dir", "outputs"), "metrics_summary.json")
    if os.path.exists(metrics_path):
        try:
            with open(metrics_path) as fh:
                model_accuracy = json.load(fh).get("detection", {}).get("roc_auc")
        except (OSError, ValueError):
            pass

    latency = snap["latency_ms"]
    scored = snap["events_scored"]
    return jsonify({
        "totalEvents": snap["events_ingested"],
        "eventsScored": scored,
        "anomaliesDetected": snap["anomalies_flagged"],
        "suppressedEvents": snap["suppressed"],
        "activeEntities": DETECTOR_RUNTIME.entity_count() if DETECTOR_RUNTIME else 0,
        "modelAccuracy": model_accuracy,
        "eventsTrend": trend(last_two[1]["events"], last_two[0]["events"]),
        "anomaliesTrend": trend(last_two[1]["anomalies"], last_two[0]["anomalies"]),
        "entitiesTrend": None,
        "inferenceLatencyMs": round(sum(latency) / len(latency), 1) if latency else 0.0,
        "anomalyRate": round(snap["anomalies_flagged"] / scored * 100, 2) if scored else 0.0,
        "engineName": (MODEL_META.get("architecture", "transformer").upper() if MODEL_META else "No Model Loaded"),
        "seqLen": int(MODEL_META.get("seq_len", 0)) if MODEL_META else 0,
        "alertThreshold": CONFIG["alert_threshold"],
        "scoreVariant": MODEL_META["score_definition"].get("variant") if MODEL_META else None,
        "modelVersion": MODEL_META.get("model_version") if MODEL_META else None,
        "warmUpState": "warm" if DETECTOR_RUNTIME and DETECTOR_RUNTIME.warmed_up else "cold",
        "batchOneLatencyMs": DETECTOR_RUNTIME.last_latency_ms if DETECTOR_RUNTIME else None,
        "maxEntities": CONFIG["max_entities"],
        "modelLoaded": DETECTOR_RUNTIME is not None,
        "timestamp": now.isoformat(),
    })


@app.route('/api/events/ingest', methods=['POST'])
def ingest_event():
    """Validate, score and record one event.

    400: the event is invalid (nothing is stored). 503: no detector is loaded
    (nothing is stored). 200: `status` is "warming_up" until the entity has
    seq_len prior events, then "scored" with the full runtime result.
    """
    raw = _json_body()
    if raw is None:
        return jsonify({"error": "request body must be a JSON object"}), 400
    try:
        event = normalize_event(raw, keep_extra=False)
    except EventValidationError as exc:
        return jsonify({"error": str(exc), "field": exc.field}), 400
    runtime = DETECTOR_RUNTIME
    if runtime is None:
        return _no_detector()

    serving = SERVING
    outcome: Dict = {}

    def record(normalized, result, context_len):
        # Runs under the entity's lock, so dashboard history is serialized
        # per entity exactly like the runtime's own state.
        outcome["alert_id"] = serving.record(normalized, result, datetime.now(timezone.utc))
        outcome["context_len"] = context_len

    try:
        result = runtime.score_event(event, details=True, on_result=record)
    except EventValidationError as exc:
        return jsonify({"error": str(exc), "field": exc.field}), 400

    body = {
        "success": True,
        "status": "warming_up" if result is None else "scored",
        "entity_id": event["entity_id"],
        "context_events": outcome["context_len"],
        "required_context": runtime.seq_len,
        "anomaly_score": None if result is None else _public_result(result),
        "alert_id": outcome["alert_id"],
        "timestamp": datetime.now(timezone.utc).isoformat(),
    }
    return jsonify(body)


@app.route('/api/predict', methods=['POST'])
def predict():
    """Top-k next events for the entity's current context."""
    data = _json_body()
    if data is None or not data.get("entity_id"):
        return jsonify({"error": "entity_id is required"}), 400
    if DETECTOR_RUNTIME is None or MODEL is None:
        return _no_detector()
    top_k = data.get("top_k", 5)
    if isinstance(top_k, bool) or not isinstance(top_k, int) or not 1 <= top_k <= len(VOCAB) + 2:
        return jsonify({"error": f"top_k must be an integer in [1, {len(VOCAB) + 2}]"}), 400
    entity_id = str(data["entity_id"])
    context = DETECTOR_RUNTIME.context_token_ids(entity_id)
    if context is None:
        return jsonify({"error": "Insufficient data for prediction",
                        "message": f"Need at least {DETECTOR_RUNTIME.seq_len} events"}), 409
    probs = np.asarray(MODEL(np.asarray([context], dtype=np.int32), training=False))[0]
    top = np.argsort(probs)[-top_k:][::-1]
    return jsonify({
        "entity_id": entity_id,
        "top_predictions": [{"event": token_name(int(i)), "probability": float(probs[i])} for i in top],
        "entropy": float(-(probs * np.log(probs + 1e-10)).sum()),
    })


@app.route('/api/alerts', methods=['GET'])
def get_alerts():
    """Most recent alerts first. Reading does not remove anything."""
    limit = max(1, min(request.args.get('limit', 50, type=int) or 50, CONFIG["max_alerts"]))
    out = []
    for alert in SERVING.recent_alerts(limit):
        out.append({
            "id": alert["id"],
            "timestamp": alert["event"]["timestamp"],
            "received_at": alert["received_at"],
            "entity": alert["entity_id"],
            "eventType": alert["event"]["event_type"],
            "peer": alert["event"]["dst_id"],
            "score": alert["score"],
            "threshold": alert["threshold"],
            "severity": severity(alert["score"], alert["threshold"]),
            "topFeature": alert["top_contributing_feature"],
            "reason": (f"{alert['top_contributing_feature']} deviates most from the entity baseline; "
                       f"score {alert['score']:.3f} >= threshold {alert['threshold']:.3f}"),
        })
    return jsonify(out)


@app.route('/api/timeline', methods=['GET'])
def get_timeline():
    """Per-hour counts of ingested, scored and flagged events.

    Buckets are complete UTC hours of server receive time (client event
    timestamps may be historical replays, which would fall outside any
    "last N hours" window). `bucket_start` is ISO-8601 UTC; clients localize.
    """
    hours = max(1, min(request.args.get('hours', 24, type=int) or 24, CONFIG["history_hours"]))
    return jsonify(SERVING.timeline(hours, datetime.now(timezone.utc)))


@app.route('/api/train', methods=['POST'])
def train_model():
    """Versioned detectors are trained and calibrated exclusively by new.py,
    then loaded here as a detector bundle. This API never trains a model."""
    return jsonify({
        "success": False,
        "message": "Versioned detectors must be trained and calibrated by new.py, then loaded as one bundle."
    }), 409


def _token_rows(token_ids, importance):
    return [{"index": i, "token_id": int(t), "token_str": token_name(int(t)), "importance": float(v)}
            for i, (t, v) in enumerate(zip(token_ids, importance))]


@app.route('/api/explain', methods=['POST'])
def explain_anomaly():
    """Explain one alert (by alert_id) or the model's next-event prediction for
    an entity (by entity_id). The two are different questions and are labelled.

    alert_id: the alert's own feature contributions — the combo score is the
    mean of these |robust z| values, so they decompose that exact score — plus
    token saliency for its nll feature: |d nll(observed event) / d embedding|
    over the exact context the alert was scored with.

    entity_id: saliency of the most probable next event for the entity's
    current context. This explains a prediction, not a detector score.
    """
    data = _json_body()
    if data is None or ("alert_id" not in data and not data.get("entity_id")):
        return jsonify({"error": "alert_id or entity_id is required"}), 400
    if MODEL_META is None or (MODEL is None and "alert_id" not in data):
        return jsonify({"error": "Model not loaded"}), 503

    if "alert_id" in data:
        alert_id = data["alert_id"]
        if isinstance(alert_id, bool) or not isinstance(alert_id, int):
            return jsonify({"error": "alert_id must be an integer"}), 400
        alert = SERVING.alert(alert_id)
        if alert is None:
            return jsonify({"error": f"alert {alert_id} not found (it may have aged out)"}), 404
        contributions = sorted(
            ({"feature": name, **values} for name, values in (alert["feature_contributions"] or {}).items()),
            key=lambda row: row["abs_robust_z"], reverse=True)
        context = alert["context_token_ids"]
        saliency = (get_important_events(MODEL, np.asarray([context], dtype=np.int32),
                                         target_id=alert["target_token_id"]) if MODEL is not None else None)
        return jsonify({
            "kind": "alert",
            "alert_id": alert_id,
            "entity_id": alert["entity_id"],
            "score": alert["score"],
            "threshold": alert["threshold"],
            "score_variant": alert["score_variant"],
            "score_definition": ("mean of |robust z| over the features below"
                                 if alert["score_variant"] != "entity_nll_z"
                                 else "z-score of the observed event's nll against the entity baseline"),
            "feature_contributions": contributions,
            "observed_event": {"token_id": alert["target_token_id"],
                               "token_str": token_name(alert["target_token_id"]), **alert["event"]},
            "token_saliency": None if saliency is None else {
                "explains": "the nll feature: how much each context event moved the model's "
                            "surprise at the observed event",
                "method": "L1 norm of d nll(observed) / d token embedding",
                "tokens": _token_rows(context, saliency),
            },
            "timestamp": datetime.now(timezone.utc).isoformat(),
        })

    entity_id = str(data["entity_id"])
    context = DETECTOR_RUNTIME.context_token_ids(entity_id) if DETECTOR_RUNTIME else None
    if context is None:
        return jsonify({"error": "Insufficient data for explanation"}), 409
    saliency = get_important_events(MODEL, np.asarray([context], dtype=np.int32))
    return jsonify({
        "kind": "next_event_prediction",
        "entity_id": entity_id,
        "explains": "the model's most probable next event for this entity's current context "
                    "(not a detector score)",
        "method": "L1 norm of d p(top predicted event) / d token embedding",
        "tokens": _token_rows(context, saliency),
        "timestamp": datetime.now(timezone.utc).isoformat(),
    })


@app.route('/api/train/status', methods=['GET'])
def train_status():
    """Kept for old clients: this server never trains."""
    return jsonify({"is_training": False, "progress": "", "accuracy": None,
                    "top5_accuracy": None, "last_trained": None,
                    "error": "Training runs offline via new.py."})


@app.route('/api/model/info', methods=['GET'])
def get_model_info():
    if MODEL_META is None:
        return jsonify({"error": "Model not loaded"}), 404
    return jsonify({
        "model_loaded": DETECTOR_RUNTIME is not None,
        "model_version": MODEL_META.get("model_version"),
        "vocab_size": len(MODEL_META["vocabulary"]) + 2,
        "seq_len": MODEL_META.get("seq_len"),
        "event_schema": bundle_event_schema(MODEL_META),
        "score_definition": MODEL_META.get("score_definition"),
        "threshold": MODEL_META.get("threshold"),
        "dataset": MODEL_META.get("dataset"),
    })


@app.route('/api/entity/<entity_id>', methods=['GET'])
def get_entity_info(entity_id: str):
    summary = DETECTOR_RUNTIME.entity_summary(entity_id) if DETECTOR_RUNTIME else None
    if summary is None:
        return jsonify({"error": "Entity not found"}), 404
    stats = None
    if entity_id in DETECTOR_RUNTIME.entity_nll:
        mean, std = DETECTOR_RUNTIME.entity_nll[entity_id]
        stats = {"mean_nll": mean, "std_nll": std}
    return jsonify({
        "entity_id": entity_id,
        "total_events": summary["events_seen"],
        "context_events": summary["context_events"],
        "first_seen": _iso(summary["first_seen"]),
        "last_seen": _iso(summary["last_seen"]),
        "statistics": stats,
    })


# ============================================
# SERVE DASHBOARD
# ============================================
# Only the dashboard document is served. There is deliberately no generic
# static-file route: the dashboard loads its libraries from CDNs, so any such
# route would only widen what the server can be made to read.

@app.route('/')
def serve_dashboard():
    return send_file(os.path.join(BASE_DIR, 'frontend.html'))


# ============================================
# MAIN
# ============================================

def main():
    print("=" * 60)
    print("Starting Anomaly Detection API Server")
    print("=" * 60)

    load_model_and_config()

    settings = server_settings_from_env()
    print("\n+ Server ready!")
    print(f"+ Dashboard: http://{settings['host']}:{settings['port']}")
    print(f"+ API: http://{settings['host']}:{settings['port']}/api/health")
    print(f"+ Debug: {'ON' if settings['debug'] else 'off'}")
    print("\n" + "=" * 60)

    app.run(threaded=True, **settings)


if __name__ == '__main__':
    main()
