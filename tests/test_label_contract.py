"""D3: one ground-truth contract across adapters and every metric."""
import warnings

import numpy as np
import pandas as pd
import pytest

from datasets import adapt_unsw_nb15, label_conflicts, normalize_label, normalize_labels


def _unsw(numeric, family, label_col="Label"):
    n = len(numeric)
    return pd.DataFrame({"Stime": range(1, n + 1), "dstip": ["a"] * n, "srcip": ["b"] * n,
                         "proto": ["tcp"] * n, "dsport": ["80"] * n, "sbytes": [1] * n,
                         "dbytes": [1] * n, "attack_cat": family, label_col: numeric})


@pytest.mark.parametrize("label_col", ["Label", "label"])
def test_unsw_numeric_label_is_read_whatever_its_case(label_col):
    out = adapt_unsw_nb15(_unsw([1, 0, 1, 1], ["", "", "Exploits", " Normal "], label_col))
    assert out["Label"].tolist() == ["ATTACK", "BENIGN", "Exploits", "ATTACK"]
    assert out.attrs["label_conflicts"] == 1   # numeric 1 but family says Normal


def test_unsw_conflict_is_reported_and_numeric_label_decides():
    with warnings.catch_warnings(record=True) as caught:
        warnings.simplefilter("always")
        out = adapt_unsw_nb15(_unsw([0, 1], ["DoS", "DoS"]))
    assert out["Label"].tolist() == ["BENIGN", "DoS"]
    assert out.attrs["label_conflicts"] == 1
    assert any("contradicts attack_cat" in str(w.message) for w in caught)


def test_unsw_without_numeric_label_uses_family_text():
    raw = _unsw([0, 0], ["", "Fuzzers"]).drop(columns="Label")
    out = adapt_unsw_nb15(raw)
    assert out["Label"].tolist() == ["BENIGN", "Fuzzers"]
    assert out.attrs["label_conflicts"] == 0


@pytest.mark.parametrize("family,numeric,expected", [
    ("", 1, "ATTACK"), ("normal", 1, "ATTACK"), ("DoS", 0, "BENIGN"), ("DoS", None, "DoS"),
    ("", None, "BENIGN"), (" Benign ", None, "BENIGN"), ("DoS", 1, "DoS"), ("DoS", "bad", "DoS"),
])
def test_normalize_label_cases(family, numeric, expected):
    assert normalize_label(family, numeric) == expected
    assert normalize_labels([family], [numeric]) == [expected]


def test_label_conflicts_counts_only_disagreements():
    assert label_conflicts(["DoS", "", "DoS", "", "x", "Normal"], [0, 1, 1, 0, None, 1]) == 2


def test_training_metrics_use_the_shared_benign_definition():
    from benchmark_metrics import frozen_operating_point
    from new import detection_metrics, detection_metrics_by_label
    labels = ["BENIGN", "benign", "Normal", "normal", "0", "", "DoS", "DoS"]
    frame = pd.DataFrame({"Label": labels, "s": np.arange(len(labels), dtype=float)})
    metrics = detection_metrics(frame, "s", alert_z_thresh=5.0)
    point = frozen_operating_point(frame["Label"], frame["s"], 5.0)
    assert metrics["n_positive"] == point["confusion"]["tp"] + point["confusion"]["fn"] == 2
    assert detection_metrics_by_label(frame, "s", threshold=5.0)["DoS"]["n_benign_compared"] == 6
