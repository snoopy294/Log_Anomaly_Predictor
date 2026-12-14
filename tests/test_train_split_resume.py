"""R1: early stopping and entity eligibility come from TRAIN fit rows only;
resume requires the exact tokenization, not just the vocabulary width."""
import json

import pandas as pd
import pytest

from new import check_resume_signature, signature_path, train_early_stop_split, training_signature


def _train(rows):
    """rows: list of (entity, second, label)."""
    return pd.DataFrame({
        "entity_id": [e for e, _, _ in rows],
        "timestamp": [pd.Timestamp("2017-07-03T09:00:00Z") + pd.Timedelta(seconds=s) for _, s, _ in rows],
        "Label": [lab for _, _, lab in rows],
    })


def test_early_stop_rows_are_the_chronological_tail_of_train():
    df = _train([("a", s, "BENIGN") for s in range(100)])
    fit, early = train_early_stop_split(df.sample(frac=1, random_state=0), 1)
    assert fit["timestamp"].max() < early["timestamp"].min()
    assert len(fit) == 90 and len(early) == 10


def test_future_only_activity_cannot_make_an_entity_eligible():
    # "late" has 9 events, all in the early-stopping tail; with the eligibility
    # count taken on the whole day it would pass min_events=5.
    rows = [("a", s, "BENIGN") for s in range(81)] + [("late", 1000 + s, "BENIGN") for s in range(9)]
    fit, early = train_early_stop_split(_train(rows), 5)
    assert set(fit["entity_id"]) == {"a"}
    assert "late" not in set(early["entity_id"])


def test_label_filter_runs_before_the_cut_and_eligibility():
    rows = [("a", s, "BENIGN" if s % 2 else "DoS") for s in range(200)]
    fit, early = train_early_stop_split(_train(rows), 1, "BENIGN")
    assert set(fit["Label"]) | set(early["Label"]) == {"BENIGN"}
    assert len(fit) + len(early) == 100


def test_empty_after_label_filter_is_an_error():
    with pytest.raises(RuntimeError, match="too small"):
        train_early_stop_split(_train([("a", 0, "DoS"), ("a", 1, "DoS")]), 1, "BENIGN")


def _sig(**overrides):
    kw = dict(vocab=["A|DST=x|BYTES_Q0", "A|DST=y|BYTES_Q0"], bytes_edges=[0.0, 1.0, 2.0],
              seq_len=16, dst_keep={"x", "y"})
    kw.update(overrides)
    return training_signature(**kw)


def test_same_width_different_vocabulary_cannot_resume(tmp_path):
    model = str(tmp_path / "m.keras")
    with open(signature_path(model), "w") as fh:
        json.dump(_sig(), fh)
    check_resume_signature(model, _sig())    # identical tokenization: allowed
    changed = [_sig(vocab=["A|DST=x|BYTES_Q0", "A|DST=z|BYTES_Q0"], dst_keep={"x", "z"}),
               _sig(bytes_edges=[0.0, 1.5, 2.0]), _sig(seq_len=8)]
    for other in changed:
        assert other["vocab_size"] == _sig()["vocab_size"] or other["seq_len"] != 16
        with pytest.raises(RuntimeError, match="different tokenization"):
            check_resume_signature(model, other)


def test_resume_without_a_signature_is_refused(tmp_path):
    with pytest.raises(RuntimeError, match="missing"):
        check_resume_signature(str(tmp_path / "old.keras"), _sig())
