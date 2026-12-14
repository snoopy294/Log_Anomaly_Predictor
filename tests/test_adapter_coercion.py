"""D5: adapters parse ports strictly and never invent identifiers or byte counts."""
import numpy as np
import pandas as pd
import pytest

from cicids_to_clean import convert, event_type_from_proto_dport, parse_ports, port_diagnostics


@pytest.mark.parametrize("port,expected", [
    ("0", "TCP_WELL_KNOWN"), ("1023", "TCP_WELL_KNOWN"), ("1024", "TCP_REGISTERED"),
    ("49151", "TCP_REGISTERED"), ("49152", "TCP_EPHEMERAL"), ("65535", "TCP_EPHEMERAL"),
    ("0x0016", "TCP_WELL_KNOWN"), ("0xC000", "TCP_EPHEMERAL"),
    # invalid -> missing -> the documented missing-port class, never ephemeral
    ("-5", "TCP_REGISTERED"), ("65536", "TCP_REGISTERED"), ("70000", "TCP_REGISTERED"),
    ("abc", "TCP_REGISTERED"), ("80.5", "TCP_REGISTERED"), ("", "TCP_REGISTERED"),
])
def test_port_classes_at_every_boundary(port, expected):
    assert event_type_from_proto_dport(pd.Series(["6"]), pd.Series([port])).tolist() == [expected]


def test_integer_port_columns_parse_like_text():
    ports = pd.Series([22, 1024, 50000, None], dtype="Int64")
    assert parse_ports(ports).tolist()[:3] == [22.0, 1024.0, 50000.0]
    assert np.isnan(parse_ports(ports).iloc[3])


def test_port_diagnostics_counts_hex_missing_and_invalid():
    assert port_diagnostics(pd.Series(["0x10", "", None, "-1", "99999", "80"])) == \
        {"hex": 1, "missing": 2, "invalid": 2}


def _raw(**overrides):
    base = {"Timestamp": ["03/07/2017 09:00:00"] * 4, "Source IP": ["1.1.1.1"] * 4,
            "Destination IP": ["2.2.2.2"] * 4, "Destination Port": [80] * 4, "Protocol": [6] * 4,
            "Total Length of Fwd Packets": [10.0] * 4, "Total Length of Bwd Packets": [5.0] * 4,
            "Label": ["BENIGN"] * 4}
    base.update(overrides)
    return pd.DataFrame(base)


def test_missing_ips_and_bytes_are_dropped_and_counted_not_coerced():
    raw = _raw(**{"Source IP": ["1.1.1.1", None, "1.1.1.1", "1.1.1.1"],
                  "Destination IP": ["2.2.2.2", "2.2.2.2", np.nan, "2.2.2.2"],
                  "Total Length of Bwd Packets": [5.0, 5.0, 5.0, np.nan]})
    out = convert(raw)
    assert len(out) == 1
    assert "nan" not in set(out["entity_id"]) | set(out["dst_id"])
    assert out["bytes"].tolist() == [15.0]
    assert out.attrs["diagnostics"]["dropped_missing"] == \
        {"timestamp": 0, "entity_id": 1, "dst_id": 1, "bytes": 1}


def test_negative_bytes_are_dropped():
    out = convert(_raw(**{"Total Length of Fwd Packets": [10.0, -3.0, 10.0, 10.0]}))
    assert len(out) == 3


def test_no_byte_columns_is_an_error():
    raw = _raw().drop(columns=["Total Length of Fwd Packets", "Total Length of Bwd Packets"])
    with pytest.raises(ValueError, match="byte columns"):
        convert(raw)
