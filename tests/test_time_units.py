"""D1: integer times must mean nanoseconds everywhere, whatever unit pandas stored."""
import numpy as np
import pandas as pd
import pytest

from benchmark import multi_timescale_features
from new import make_sequences_from_events
from preprocessing import epoch_ns

UNITS = ("s", "ms", "us", "ns")
START = pd.Timestamp("2017-07-05T09:00:00Z")


def _stamps(unit, seconds):
    return pd.Series([START + pd.Timedelta(seconds=s) for s in seconds]).dt.as_unit(unit)


@pytest.mark.parametrize("unit", UNITS)
def test_epoch_ns_is_independent_of_stored_resolution(unit):
    got = epoch_ns(_stamps(unit, [0, 60]))
    assert got.dtype == np.int64
    assert got.tolist() == [START.value, START.value + 60_000_000_000]
    assert pd.to_datetime(got, utc=True, unit="ns")[0] == START


def test_epoch_ns_parses_strings_and_rejects_missing():
    assert epoch_ns(pd.Series(["2017-07-05T09:00:00Z"])).tolist() == [START.value]
    with pytest.raises(ValueError):
        epoch_ns(pd.Series([START, pd.NaT]))


@pytest.mark.parametrize("unit", UNITS)
def test_sequence_times_round_trip_to_calendar_time(unit):
    n = 20
    df = pd.DataFrame({
        "entity_id": ["h"] * n, "timestamp": _stamps(unit, range(0, 60 * n, 60)),
        "token_str": ["a"] * n, "Label": ["BENIGN"] * n, "event_row_id": np.arange(n),
    })
    _, _, t, _, _, _ = make_sequences_from_events(df, {"a": 2}, seq_len=16, step=1)
    decoded = pd.to_datetime(t, utc=True, unit="ns")
    assert decoded[0] == START + pd.Timedelta(minutes=16)
    assert decoded.year.unique().tolist() == [2017]


@pytest.mark.parametrize("unit", UNITS)
def test_multiscale_rate_uses_elapsed_seconds(unit):
    events = pd.DataFrame({
        "entity_id": ["h", "h"], "timestamp": _stamps(unit, [0, 60]),
        "event_type": ["TCP_WELL_KNOWN"] * 2, "dst_id": ["a", "b"], "bytes": [1.0, 2.0],
    })
    rate = multi_timescale_features(events, windows=(8,))["w8_rate"].iloc[-1]
    assert rate == pytest.approx(2 / 60)
