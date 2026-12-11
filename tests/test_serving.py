"""Regression tests for the serving path: file exposure, alert delivery,
validation-before-mutation, per-entity atomicity, explanations, timeline."""

import threading
import time
from datetime import datetime, timedelta, timezone

import numpy as np
import pytest

import backend
from detector_bundle import DetectorRuntime
from preprocessing import EventValidationError, normalize_event
from tests.fakes import fake_bundle

TOKENS = ["E0|DST=OTHER|BYTES_Q0", "E1|DST=OTHER|BYTES_Q0", "E2|DST=OTHER|BYTES_Q0"]


class CountingModel:
    """Next-token distribution; records every context it is called with."""

    def __init__(self, delay: float = 0.0):
        self.delay, self.calls, self._lock = delay, [], threading.Lock()

    def __call__(self, x, training=False):
        x = np.asarray(x)
        if self.delay:
            time.sleep(self.delay)
        with self._lock:
            self.calls.extend(row.tolist() for row in x)
        return np.tile(np.array([0.05, 0.05, 0.6, 0.2, 0.1]), (x.shape[0], 1))


def event(entity="host", kind="E0", **extra):
    return {"entity_id": entity, "event_type": kind, "dst_id": "peer", "bytes": 1, **extra}


@pytest.fixture
def served(monkeypatch):
    """A backend with a real DetectorRuntime over a fake model, threshold 0.5."""
    bundle = fake_bundle(vocabulary=TOKENS, seq_len=2)
    bundle["threshold"] = 0.5
    runtime = DetectorRuntime(bundle, CountingModel(), max_entities=100)
    monkeypatch.setattr(backend, "DETECTOR_RUNTIME", runtime)
    monkeypatch.setattr(backend, "MODEL_META", bundle)
    monkeypatch.setattr(backend, "VOCAB", TOKENS)
    backend.reset_serving_state()
    yield runtime, backend.app.test_client()
    backend.reset_serving_state()


# ---------------- 1. static-file exposure ----------------

@pytest.mark.parametrize("path", ["/assets/..%2fbackend.py", "/assets/../backend.py",
                                  "/assets/%2e%2e/%2e%2e/README.md", "/assets/backend.py",
                                  "/assets/frontend.html", "/assets/C:/Windows/win.ini",
                                  "/assets/%2fetc%2fpasswd",
                                  "/assets/..%2fLog_Anomaly_Predictor%2fREADME.md"])
def test_no_file_outside_the_dashboard_is_served(path):
    response = backend.app.test_client().get(path)
    assert response.status_code == 404
    assert b"def ingest_event" not in response.data


def test_dashboard_still_served():
    response = backend.app.test_client().get("/")
    assert response.status_code == 200 and b"SENTRY-AI" in response.data


# ---------------- 3. alerts reach the dashboard; reads are non-destructive ----------------

def test_anomaly_is_delivered_to_alerts_and_counters(served):
    _, client = served
    bodies = [client.post("/api/events/ingest", json=event(kind=k)).get_json()
              for k in ("E0", "E0", "E2")]
    assert [b["status"] for b in bodies] == ["warming_up", "warming_up", "scored"]
    scored = bodies[-1]
    assert scored["anomaly_score"]["is_anomaly"] is True
    assert scored["alert_id"] == 1

    for _ in range(3):  # repeated polling must not drain or change anything
        stats = client.get("/api/stats").get_json()
        alerts = client.get("/api/alerts").get_json()
        assert stats["anomaliesDetected"] == 1
        assert stats["eventsScored"] == 1
        assert stats["totalEvents"] == 3
        assert len(alerts) == 1
    alert = alerts[0]
    assert alert["id"] == 1 and alert["entity"] == "host" and alert["eventType"] == "E2"
    assert alert["score"] == pytest.approx(scored["anomaly_score"]["score"])
    assert alert["threshold"] == pytest.approx(0.5)
    assert alert["severity"] == backend.severity(alert["score"], 0.5)


def test_alerts_are_newest_first_and_bounded(served, monkeypatch):
    _, client = served
    backend.SERVING.max_alerts = 2
    for _ in range(6):
        client.post("/api/events/ingest", json=event(kind="E2"))
    ids = [a["id"] for a in client.get("/api/alerts").get_json()]
    assert ids == sorted(ids, reverse=True) and len(ids) == 2


def test_severity_scales_with_threshold_ratio():
    assert backend.severity(4.0, 2.0) == "high"
    assert backend.severity(3.0, 2.0) == "medium"
    assert backend.severity(2.1, 2.0) == "low"


# ---------------- 4. validation before mutation; 400 / 503 ----------------

@pytest.mark.parametrize("bad", [
    {"bytes": None}, {"bytes": "12"}, {"bytes": -1}, {"bytes": float("nan")}, {"bytes": True},
    {"event_type": None}, {"event_type": ""}, {"dst_id": None}, {"dst_id": {"a": 1}},
    {"timestamp": "not a time"}, {"timestamp": 12},
])
def test_invalid_event_is_rejected_and_never_stored(served, bad):
    runtime, client = served
    client.post("/api/events/ingest", json=event())
    before = runtime.buffers

    response = client.post("/api/events/ingest", json={**event(), **bad})

    assert response.status_code == 400
    assert runtime.buffers == before
    # The entity keeps working: the next valid events score normally.
    for _ in range(3):
        ok = client.post("/api/events/ingest", json=event())
        assert ok.status_code == 200
    assert ok.get_json()["status"] == "scored"


def test_non_object_and_missing_entity_rejected(served):
    _, client = served
    assert client.post("/api/events/ingest", json=[1, 2]).status_code == 400
    assert client.post("/api/events/ingest", data="x", content_type="text/plain").status_code == 400
    assert client.post("/api/events/ingest", json={"event_type": "E0"}).status_code == 400


def test_runtime_validates_before_touching_state():
    runtime = DetectorRuntime(fake_bundle(vocabulary=TOKENS, seq_len=2), CountingModel())
    runtime.score_event(event())
    with pytest.raises(EventValidationError):
        runtime.score_event(event(bytes=None))
    assert len(runtime.buffers["host"]) == 1


def test_no_detector_returns_503_and_stores_nothing(monkeypatch):
    monkeypatch.setattr(backend, "DETECTOR_RUNTIME", None)
    backend.reset_serving_state()
    response = backend.app.test_client().post("/api/events/ingest", json=event())
    assert response.status_code == 503
    assert backend.SERVING.snapshot()["events_ingested"] == 0


def test_invalid_event_still_400_without_detector(monkeypatch):
    monkeypatch.setattr(backend, "DETECTOR_RUNTIME", None)
    response = backend.app.test_client().post("/api/events/ingest", json=event(bytes=None))
    assert response.status_code == 400


def test_inference_failure_appends_nothing():
    class Broken:
        def __call__(self, x, training=False):
            raise RuntimeError("boom")
    runtime = DetectorRuntime(fake_bundle(vocabulary=TOKENS, seq_len=1), Broken())
    runtime.score_event(event())
    with pytest.raises(RuntimeError):
        runtime.score_event(event(kind="E1"))
    assert [e["event_type"] for e in runtime.buffers["host"]] == ["E0"]


def test_normalize_event_keeps_values_verbatim():
    # Training tokenizes raw strings, so serving must not rewrite them.
    out = normalize_event({"entity_id": " h ", "event_type": "E0", "dst_id": 7, "bytes": 3,
                           "timestamp": "2017-07-03T09:00:00"})
    assert out["entity_id"] == " h " and out["dst_id"] == "7" and out["bytes"] == 3.0
    assert out["timestamp"].tzinfo is not None and out["timestamp"].hour == 9


# ---------------- 5. concurrent ingestion is causal per entity ----------------

def test_concurrent_events_for_one_entity_see_each_other():
    model = CountingModel(delay=0.05)
    runtime = DetectorRuntime(fake_bundle(vocabulary=TOKENS, seq_len=2), model)
    runtime.score_event(event(kind="E0"))
    runtime.score_event(event(kind="E0"))
    start = threading.Barrier(2)

    def submit(kind):
        start.wait()
        runtime.score_event(event(kind=kind))

    threads = [threading.Thread(target=submit, args=(k,)) for k in ("E1", "E2")]
    for t in threads:
        t.start()
    for t in threads:
        t.join()

    first, second = model.calls
    assert first == [2, 2]                       # E0, E0
    assert second[0] == 2 and second[1] in (3, 4)  # the other thread's event is in context
    assert first != second


def test_different_entities_score_in_parallel():
    model = CountingModel(delay=0.2)
    runtime = DetectorRuntime(fake_bundle(vocabulary=TOKENS, seq_len=1), model)
    for entity in ("a", "b", "c", "d"):
        runtime.score_event(event(entity=entity))
    threads = [threading.Thread(target=runtime.score_event, args=(event(entity=e),)) for e in "abcd"]
    began = time.perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert time.perf_counter() - began < 0.6     # serial would take >= 0.8 s


def test_concurrent_ingest_through_flask_records_every_event(served):
    runtime, _ = served
    runtime.model.delay = 0.01

    def worker(i):
        client = backend.app.test_client()
        for j in range(10):
            assert client.post("/api/events/ingest", json=event(entity=f"h{i % 3}")).status_code == 200

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(6)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    snap = backend.SERVING.snapshot()
    assert snap["events_ingested"] == 60
    # each of 3 entities: 20 events, the first 2 are warm-up
    assert snap["events_scored"] == 3 * 18
    assert sum(runtime.entity_summary(f"h{i}")["events_seen"] for i in range(3)) == 60


# ---------------- memory bound ----------------

def test_least_recently_seen_entities_are_evicted():
    runtime = DetectorRuntime(fake_bundle(vocabulary=TOKENS, seq_len=2), CountingModel(), max_entities=2)
    for entity in ("a", "b", "a", "c"):
        runtime.score_event(event(entity=entity))
    assert set(runtime.buffers) == {"a", "c"}
    assert runtime.evicted_entities == 1
    assert all(len(b) <= 2 for b in runtime.buffers.values())


# ---------------- 10. explanations by alert id ----------------

def test_alert_explanation_uses_the_alerts_own_context_and_score(served, monkeypatch):
    runtime, client = served
    captured = {}

    def fake_saliency(model, X, seq_idx=0, target_id=None):
        captured.update(context=X[0].tolist(), target=target_id)
        return np.arange(X.shape[1], dtype=float)

    monkeypatch.setattr(backend, "get_important_events", fake_saliency)
    monkeypatch.setattr(backend, "MODEL", runtime.model)
    for k in ("E0", "E1", "E2"):
        body = client.post("/api/events/ingest", json=event(kind=k)).get_json()
    # Later events change the entity's live context; the alert must not.
    client.post("/api/events/ingest", json=event(kind="E0"))

    out = client.post("/api/explain", json={"alert_id": body["alert_id"]}).get_json()

    assert out["kind"] == "alert"
    assert captured == {"context": [2, 3], "target": 4}
    assert out["score"] == pytest.approx(body["anomaly_score"]["score"])
    mean_z = np.mean([row["abs_robust_z"] for row in out["feature_contributions"]])
    assert mean_z == pytest.approx(out["score"])          # contributions decompose the score
    assert [t["token_str"] for t in out["token_saliency"]["tokens"]] == TOKENS[:2]


def test_explain_unknown_alert_404_and_prediction_mode_is_labelled(served, monkeypatch):
    runtime, client = served
    monkeypatch.setattr(backend, "MODEL", runtime.model)
    monkeypatch.setattr(backend, "get_important_events", lambda m, X, seq_idx=0, target_id=None: np.ones(X.shape[1]))
    assert client.post("/api/explain", json={"alert_id": 99}).status_code == 404
    assert client.post("/api/explain", json={"entity_id": "host"}).status_code == 409
    for _ in range(2):
        client.post("/api/events/ingest", json=event())
    out = client.post("/api/explain", json={"entity_id": "host"}).get_json()
    assert out["kind"] == "next_event_prediction" and "not a detector score" in out["explains"]


# ---------------- 11. timeline ----------------

def test_timeline_buckets_are_full_utc_hours_without_date_collisions():
    state = backend.ServingState()
    now = datetime(2026, 12, 11, 14, 30, tzinfo=timezone.utc)
    ev = normalize_event(event())
    scored = {"is_anomaly": True, "nll": 2.0, "score": 3.0, "threshold": 1.0, "nll_z": 0.0,
              "top_contributing_feature": "nll", "suppressed": False}
    state.record(ev, None, now - timedelta(days=1))           # same hour, previous day
    state.record(ev, scored, now)
    state.record(ev, {**scored, "is_anomaly": False, "nll": 4.0}, now.replace(minute=59))

    buckets = state.timeline(24, now)
    assert len(buckets) == 24
    assert buckets[-1]["bucket_start"] == "2026-12-11T14:00:00+00:00"
    assert buckets[-1] == {"bucket_start": "2026-12-11T14:00:00+00:00", "events": 2,
                           "scored": 2, "anomalies": 1, "mean_nll": 3.0}
    assert buckets[0]["bucket_start"] == "2026-12-10T15:00:00+00:00"
    assert sum(b["events"] for b in buckets) == 2               # yesterday's 14:00 is outside


def test_schema_endpoint_lists_bundle_event_types(served):
    _, client = served
    body = client.get("/api/schema").get_json()
    assert body["event_types"] == ["E0", "E1", "E2"]
    assert body["seq_len"] == 2 and body["event_schema"]["version"] == "clean-v1"
