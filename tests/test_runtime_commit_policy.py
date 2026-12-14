"""D4: previews never change state, only raw crossings can be suppressed,
and late events neither regress entity time nor dodge the cooldown."""
import pandas as pd
import pytest

from detector_bundle import DetectorRuntime
from tests.fakes import COMBO_FEATURES, FakeModel, fake_bundle

T0 = pd.Timestamp("2017-07-05T09:00:00Z")


def _runtime(dedup_seconds=300, allowlist=(), margin=0.0):
    bundle = fake_bundle(seq_len=2)
    bundle["score_definition"].update(dedup_seconds=dedup_seconds, allowlist_margin=margin)
    bundle["allowlist"] = list(allowlist)
    runtime = DetectorRuntime(bundle, FakeModel())
    for i in range(2):  # warm the context
        runtime.score_event(_event(T0 - pd.Timedelta(hours=1, seconds=-i)))
    return runtime


def _event(ts, dst="peer"):
    return {"entity_id": "h", "event_type": "TCP_WELL_KNOWN", "dst_id": dst, "bytes": 1.0, "timestamp": ts}


def _score(runtime, ts, score, *, update=True, dst="peer"):
    # Mean of eight |z| with unit scale and zero median: one feature carries the score.
    features = {k: 0.0 for k in COMBO_FEATURES if k != "nll"}
    features["tok_uniq"] = 8 * score
    return runtime.score_event(_event(ts, dst), update=update, precomputed_nll=0.0,
                               precomputed_features=features)


def test_preview_does_not_consume_the_cooldown_or_context():
    runtime = _runtime()
    before = runtime.entity_summary("h")
    for _ in range(2):
        preview = _score(runtime, T0, 5.0, update=False)
        assert preview["is_anomaly"] and not preview["suppressed"]
    assert runtime.entity_summary("h") == before
    ingested = _score(runtime, T0, 5.0)
    assert ingested["is_anomaly"], "a preview must not put the entity in cooldown"
    assert _score(runtime, T0 + pd.Timedelta(seconds=10), 5.0)["suppressed"]


def test_below_threshold_event_is_never_counted_as_suppressed():
    runtime = _runtime(allowlist=["cdn"], margin=2.0)
    _score(runtime, T0, 5.0)                                   # opens a cooldown
    quiet = _score(runtime, T0 + pd.Timedelta(seconds=1), 0.5)  # in cooldown, below threshold
    assert not quiet["raw_crossing"] and not quiet["suppressed"] and not quiet["is_anomaly"]
    allowed_quiet = _score(runtime, T0 + pd.Timedelta(hours=1), 0.5, dst="cdn")
    assert not allowed_quiet["suppressed"]
    allowed_loud = _score(runtime, T0 + pd.Timedelta(hours=2), 1.5, dst="cdn")
    assert allowed_loud["raw_crossing"] and allowed_loud["suppressed"] and not allowed_loud["is_anomaly"]


@pytest.mark.parametrize("offset,expect_alert", [(-299, False), (-300, True), (-3600, True)])
def test_late_event_cooldown_is_symmetric_around_the_last_alert(offset, expect_alert):
    runtime = _runtime()
    assert _score(runtime, T0, 5.0)["is_anomaly"]
    late = _score(runtime, T0 + pd.Timedelta(seconds=offset), 5.0)
    assert late["is_anomaly"] is expect_alert
    # The cooldown anchor never moves backwards: 299 s after T0 is still a duplicate.
    assert _score(runtime, T0 + pd.Timedelta(seconds=299), 5.0)["suppressed"]


def test_late_event_does_not_regress_last_seen():
    runtime = _runtime()
    _score(runtime, T0, 0.0)
    _score(runtime, T0 - pd.Timedelta(minutes=30), 0.0)
    state = runtime._entities["h"]
    assert state.last_seen == T0
    assert state.first_seen == T0 - pd.Timedelta(hours=1)


@pytest.mark.parametrize("gap,expect_alert", [(299, False), (300, True), (301, True)])
def test_ordered_cooldown_boundary(gap, expect_alert):
    runtime = _runtime()
    _score(runtime, T0, 5.0)
    assert _score(runtime, T0 + pd.Timedelta(seconds=gap), 5.0)["is_anomaly"] is expect_alert
