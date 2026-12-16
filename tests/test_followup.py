import numpy as np
import pandas as pd
import pytest

from datasets import adapt_unsw_nb15
from detector_bundle import DetectorRuntime, load_detector_bundle, score_events
from research import raw_scores, coverage, behavior_bundle, tie_sensitivity
from tests.fakes import FakeModel, fake_bundle, entity_events


def test_end_order():
    raw = pd.DataFrame(dict(Stime=[10, 11, 12], Ltime=[14, 13, 1], srcip="s", dstip="d",
                            proto="tcp", dsport=80, sbytes=2, dbytes=1))
    events = adapt_unsw_nb15(raw)
    assert events.flow_id.tolist() == [1, 0]
    assert events.timestamp.equals(events.available_at)
    assert events.timestamp.equals(events.end_time)


def test_behavior_and_vector_parity(tmp_path):
    source = fake_bundle()
    source["schema_version"] = "1.0"
    behavior_bundle(source, 1., tmp_path)
    bundle, model = load_detector_bundle(tmp_path)
    assert model is None
    runtime = DetectorRuntime(bundle, model)
    original = DetectorRuntime(source, FakeModel(), ablations={"without_nll": ("nll",)})
    events = entity_events("x", "2017-07-04", 30, varied_peers=True)
    for e in events.to_dict("records"):
        a = original.score_event(e, details=True)
        b = runtime.score_event(e, details=True)
        if a:
            assert b["score"] == a["score_without_nll"]
            a["feature_contributions"].pop("nll")
            assert b["feature_contributions"] == a["feature_contributions"]
            assert b["nll"] is None
    for data, m in ((source, FakeModel()), (bundle, None)):
        expected = score_events(events, DetectorRuntime(data, m))
        actual = raw_scores(events, DetectorRuntime(data, m))
        np.testing.assert_allclose(expected.score, actual.score)
        assert expected.top_contributing_feature.tolist() == actual.top_contributing_feature.tolist()


def test_restart_and_chunked_replay(tmp_path):
    bundle = behavior_bundle(fake_bundle(), .1)
    bundle["score_definition"]["dedup_seconds"] = 3
    events = pd.concat([entity_events(k, "2017-07-04", 13) for k in ("a", "b")],
                       ignore_index=True).sort_values("timestamp", kind="stable")

    def replay(path, size):
        for start in range(0, len(events), size):
            runtime = DetectorRuntime(bundle, None, checkpoint=path, max_entities=1)
            for event in events.iloc[start:start+size].to_dict("records"):
                preview = runtime.score_event(event, update=False)
                r = runtime.score_event(event)
                if r:
                    assert preview["score"] == r["score"]
                    yield r["score"], r["suppressed"], r.get("stable_id")

    expected = list(replay(tmp_path / "one", 100))
    assert expected == list(replay(tmp_path / "two", 5))
    ids = [i for _, _, i in expected if i]
    assert len(set(ids)) == len(ids) > 2


def test_ledger_and_ties():
    events = entity_events("x", "2017-07-04", 12, label="attack")
    events["timestamp"] = events.timestamp.dt.floor("min")
    frame, report = coverage(events, pd.Series([2.], index=[2]), 1., set(),
                             invalid=events.index == 0, dropped=events.index == 1)
    assert frame.state.value_counts().to_dict() == dict(warming=9, invalid=1, dropped=1, scored=1)
    assert report["episodes"]["recall"] == 1
    assert report["all_rows"]["recall"] == pytest.approx(1/12)
    assert report["eligible"]["recall"] == 1
    assert tie_sensitivity(events, behavior_bundle(fake_bundle(), 1))["changed_eligibility"] > 0
