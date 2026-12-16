"""Offline checks of scripts/release_probe.py: digest enforcement and no silent replacement."""
import hashlib
import importlib.util
import io
from pathlib import Path

import pytest

spec = importlib.util.spec_from_file_location(
    "release_probe", Path(__file__).resolve().parents[1] / "scripts" / "release_probe.py")
probe = importlib.util.module_from_spec(spec)
spec.loader.exec_module(probe)

PAYLOAD = b"pretend model bytes"


@pytest.fixture
def fake(monkeypatch, tmp_path):
    (tmp_path / "models/detector_bundle").mkdir(parents=True)
    monkeypatch.setattr(probe, "ROOT", tmp_path)
    monkeypatch.setattr(probe, "SHA", hashlib.sha256(PAYLOAD).hexdigest())
    served = {"bytes": PAYLOAD}
    monkeypatch.setattr(probe.urllib.request, "urlopen",
                        lambda url, timeout: io.BytesIO(served["bytes"]))
    return tmp_path / "models/detector_bundle/model.keras", served


def test_installs_verified_model(fake):
    target, _ = fake
    probe.main()
    assert target.read_bytes() == PAYLOAD


def test_refuses_digest_mismatch(fake):
    target, served = fake
    served["bytes"] = b"tampered"
    with pytest.raises(SystemExit, match="digest mismatch"):
        probe.main()
    assert not target.exists()


def test_refuses_to_replace_a_different_local_model(fake):
    target, _ = fake
    target.write_bytes(b"locally trained model")
    with pytest.raises(SystemExit, match="Refusing to replace"):
        probe.main()
    assert target.read_bytes() == b"locally trained model"


def test_identical_local_model_is_left_alone(fake):
    target, _ = fake
    target.write_bytes(PAYLOAD)
    probe.main()
    assert target.read_bytes() == PAYLOAD
