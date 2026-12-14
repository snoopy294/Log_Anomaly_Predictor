"""The vectorized paths must reproduce the per-row implementations they replaced.

Each reference below is the pre-optimization code, kept verbatim as an oracle.
"""
import numpy as np
import pandas as pd
import pytest

from benchmark_metrics import attack_family_recalls, per_attack_metrics, suppression_masks
from datasets import normalize_label, normalize_labels
from detector_bundle import DetectorRuntime, score_events, score_events_batched
from new import make_sequences_from_events
from preprocessing import normalize_event
from tests.test_detector_bundle import TokenDependentFakeModel, _bundle


# ---- labels -------------------------------------------------------------
def test_normalize_labels_matches_scalar_normalize_label():
    values = [None, "", " Normal ", "Backdoors", "Foo", np.nan, "DoS", pd.NA, "x", "y",
              "z", "0", " benign", "w", "q", "v"]
    numeric = [1, None, "bad", 1, .5, np.nan, 0, 1, -0.5, True, False, "0", "1", "2.7", pd.NA, 1e30]
    assert normalize_labels(values, numeric) == [normalize_label(v, n) for v, n in zip(values, numeric)]
    assert normalize_labels([], []) == []


def test_normalize_labels_rejects_infinite_numeric_label_like_scalar():
    with pytest.raises(OverflowError):
        normalize_label("x", float("inf"))
    with pytest.raises(OverflowError):
        normalize_labels(["x"], [float("inf")])


# ---- recall-only metrics ------------------------------------------------
def test_attack_family_recalls_equals_per_attack_metrics_recall():
    rng = np.random.default_rng(7)
    for _ in range(50):
        n = int(rng.integers(1, 300))
        labels = rng.choice(["BENIGN", "benign ", "A", "B", " C", None, "nan", "0"], n)
        scores = rng.normal(size=n)
        expected = {k: v["recall"] for k, v in per_attack_metrics(labels, scores, .3).items()}
        assert attack_family_recalls(labels, scores, .3) == expected


def test_attack_family_recalls_still_rejects_nan_scores():
    labels, scores = ["BENIGN", "A"], [0.1, np.nan]
    with pytest.raises(ValueError):
        per_attack_metrics(labels, scores, .5)
    with pytest.raises(ValueError):
        attack_family_recalls(labels, scores, .5)


# ---- suppression --------------------------------------------------------
def _suppression_reference(frame, score_col, threshold, allowlist=None, allowlist_margin=0.0,
                           dedup_seconds=300):
    raw = frame[score_col].to_numpy(float) >= threshold
    kept = raw.copy()
    if allowlist:
        dst = frame["dst_parsed"].astype(str).isin(set(map(str, allowlist))).to_numpy()
        kept &= ~dst | (frame[score_col].to_numpy(float) >= threshold + allowlist_margin)
    if dedup_seconds > 0:
        last = {}
        timestamps = pd.to_datetime(frame["timestamp"], utc=True)
        for pos in np.flatnonzero(kept):
            entity = str(frame.iloc[pos]["entity_id"])
            now = timestamps.iloc[pos]
            if entity in last and (now - last[entity]).total_seconds() < dedup_seconds:
                kept[pos] = False
            else:
                last[entity] = now
    return raw, kept


@pytest.mark.parametrize("unit", ["s", "ms", "us", "ns"])
def test_suppression_masks_matches_row_access_reference(unit):
    rng = np.random.default_rng(11)
    for trial in range(40):
        n = int(rng.integers(0, 200))
        seconds = rng.integers(0, 3000, n) + rng.choice([0, .5, .999999], n)
        ts = pd.Series(pd.to_datetime(seconds, unit="s", utc=True)).dt.as_unit(unit)
        if n:
            ts.iloc[rng.integers(0, n, max(1, n // 10))] = pd.NaT
        frame = pd.DataFrame({
            "entity_id": rng.choice(np.array(["a", "b", None, np.nan, "1", 1], dtype=object), n),
            "timestamp": ts, "score": rng.random(n), "dst_parsed": rng.choice(["x", "y"], n)})
        kwargs = {"dedup_seconds": [0, 1, 300, 299.9999][trial % 4]}
        if trial % 3 == 0:
            kwargs.update(allowlist={"x"}, allowlist_margin=.2)
        for got, want in zip(suppression_masks(frame, "score", .4, **kwargs),
                             _suppression_reference(frame, "score", .4, **kwargs)):
            np.testing.assert_array_equal(got, want)


def test_suppressed_alert_does_not_restart_cooldown():
    frame = pd.DataFrame({"entity_id": ["e"] * 3, "score": [1.0] * 3,
                          "timestamp": pd.to_datetime([0, 200, 350], unit="s", utc=True)})
    _, kept = suppression_masks(frame, "score", .5, dedup_seconds=300)
    assert kept.tolist() == [True, False, True]


# ---- sequences ----------------------------------------------------------
def _sequences_reference(df, tok_map, seq_len, step):
    df = df.sort_values(["entity_id", "timestamp"]).copy()
    df["tok_id"] = df["token_str"].map(tok_map).fillna(1).astype(np.int32)
    X_list, y_list, t_list, e_list, label_list, rid_list = [], [], [], [], [], []
    for ent, g in df.groupby("entity_id", sort=False):
        ev = g["tok_id"].to_numpy(np.int32)
        ts = g["timestamp"].dt.as_unit("ns").astype("int64").to_numpy(np.int64)  # contract: epoch ns
        lbl = g["Label"].astype(str).to_numpy(object)
        rid = g["event_row_id"].to_numpy(np.int64)
        if len(ev) < seq_len + 1:
            continue
        for i in range(0, len(ev) - (seq_len + 1) + 1, step):
            X_list.append(ev[i:i + seq_len])
            y_list.append(ev[i + seq_len])
            t_list.append(ts[i + seq_len])
            e_list.append(ent)
            label_list.append(lbl[i + seq_len] if len(lbl) > 0 else "")
            rid_list.append(rid[i + seq_len])
    if not X_list:
        return (np.zeros((0, seq_len), np.int32), np.zeros((0,), np.int32), np.zeros((0,), np.int64),
                np.zeros((0,), object), np.zeros((0,), object), np.zeros((0,), np.int64))
    return (np.stack(X_list, axis=0), np.array(y_list, dtype=np.int32), np.array(t_list, dtype=np.int64),
            np.array(e_list, dtype=object), np.array(label_list, dtype=object),
            np.array(rid_list, dtype=np.int64))


def test_make_sequences_matches_per_group_reference():
    rng = np.random.default_rng(5)
    tok_map = {"x": 2, "y": 3, "z": 4}
    for _ in range(150):
        n, seq_len, step = int(rng.integers(0, 200)), int(rng.integers(1, 8)), int(rng.integers(1, 5))
        pool = np.array(["a", "b", "c"] if rng.random() < .5 else ["a", "b", None, np.nan], dtype=object)
        df = pd.DataFrame({"entity_id": pd.Series(rng.choice(pool, n), dtype=object),
                           "timestamp": pd.to_datetime(rng.integers(0, 40, n), unit="s", utc=True),
                           "token_str": rng.choice(["x", "y", "z", "unknown"], n),
                           "Label": rng.choice(["BENIGN", "A"], n), "event_row_id": np.arange(n)})
        for got, want in zip(make_sequences_from_events(df, tok_map, seq_len, step),
                             _sequences_reference(df, tok_map, seq_len, step)):
            assert got.dtype == want.dtype and got.shape == want.shape
            assert pd.Series(list(got)).equals(pd.Series(list(want)))


# ---- offline window features -------------------------------------------
def _events(rng, n, entities=("e1", "e2", "e3")):
    return pd.DataFrame({
        "entity_id": rng.choice(list(entities), n),
        "event_type": rng.choice(["tcp:80", "tcp:443", "udp:53"], n),
        "dst_id": rng.choice(["a", "b", "c", "zzz"], n),
        "bytes": rng.choice([0.0, 5.0, 900.0, 1e7], n),
        "timestamp": pd.to_datetime(rng.integers(0, 30, n), unit="s", utc=True),
        "Label": ["BENIGN"] * n, "event_row_id": np.arange(n)})


def test_batch_window_features_and_tokens_match_per_event_replay():
    runtime = DetectorRuntime(_bundle(), None)
    rng = np.random.default_rng(9)
    for trial in range(20):
        frame = _events(rng, int(rng.integers(0, 120)))
        if trial % 3 == 0:
            frame = frame.drop(columns=["dst_id"])
        frame.index = rng.permutation(len(frame)) * 7
        buffers, expected_tokens, expected = {}, {}, {}
        for index, raw in zip(*(lambda o: (o.index, o.to_dict("records")))(
                frame.sort_values("timestamp", kind="stable"))):
            expected_tokens[index] = runtime.token_id(raw)
            event = normalize_event(raw)
            buffer = buffers.setdefault(event["entity_id"], [])
            if len(buffer) >= runtime.seq_len:
                expected[index] = list(runtime._window_features(buffer[-runtime.seq_len:], event, 0.).values())[:7]
            buffer.append(event)
        layout = runtime._offline_layout(frame)
        assert dict(zip(layout["labels"].tolist(), layout["tokens"].tolist())) == expected_tokens
        labels, values = runtime.compute_window_features_batch(frame, layout=layout, chunk_size=7)
        assert dict(zip(labels.tolist(), values.tolist())) == expected   # bit-exact


def _assert_same_scores(expected, actual):
    # Live scoring times each model call; batched scoring has no per-event latency.
    drop = ["batch_one_latency_ms"]
    pd.testing.assert_frame_equal(expected.drop(columns=drop).reset_index(drop=True),
                                  actual.drop(columns=drop).reset_index(drop=True))
    assert len(expected) > 0


def test_score_events_batched_handles_duplicate_index_labels():
    bundle = _bundle()
    model = TokenDependentFakeModel(len(bundle["vocabulary"]) + 2)
    events = _events(np.random.default_rng(4), 60)
    events.index = np.zeros(len(events), dtype=int)   # every label identical
    expected = score_events(events, DetectorRuntime(bundle, model))
    actual = score_events_batched(events, DetectorRuntime(bundle, model))
    _assert_same_scores(expected, actual)


def test_score_events_batched_ablations_match_one_at_a_time():
    bundle = _bundle()
    features = bundle["window_baselines"]["features"]
    ablations = {"no_nll": ("nll",), "first_only": tuple(features[1:])}
    model = TokenDependentFakeModel(len(bundle["vocabulary"]) + 2)
    events = _events(np.random.default_rng(8), 80)
    expected = score_events(events, DetectorRuntime(bundle, model, ablations=ablations))
    actual = score_events_batched(events, DetectorRuntime(bundle, model, ablations=ablations))
    _assert_same_scores(expected, actual)
