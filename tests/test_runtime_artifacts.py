"""Real-artifact loading, threshold calibration, suppression isolation, and
the smaller correctness fixes (layer configs, temperature scaler, paths)."""

import json
import os
import re
import subprocess
import sys
import zipfile
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from benchmark_metrics import calibrate_threshold, evaluate_policy, select_suppression_policy
from detector_bundle import DetectorRuntime, check_keras_compatibility, load_detector_bundle, save_detector_bundle
from tests.fakes import COMBO_FEATURES

ROOT = Path(__file__).resolve().parents[1]
REAL_BUNDLE = ROOT / "models" / "detector_bundle"


# ---------------- 2. the bundle loads in the pinned runtime ----------------

RELEASED_MODEL_SHA256 = "47af7d1f7621d813146890061407e2978aaaf067bd3f5b3e0b7f9e33536e0a33"


def require_released_model() -> bool:
    """CI's artifact job sets REQUIRE_RELEASED_MODEL=1: there a missing model fails, never skips."""
    return os.environ.get("REQUIRE_RELEASED_MODEL") == "1"


def test_released_bundle_loads_and_scores_in_installed_runtime():
    if not (REAL_BUNDLE / "model.keras").exists():
        if require_released_model():
            pytest.fail("REQUIRE_RELEASED_MODEL=1 but models/detector_bundle/model.keras is absent; "
                        "run scripts/release_probe.py first")
        pytest.skip("released model.keras is not checked in (large binary); run scripts/release_probe.py")
    meta, model = load_detector_bundle(REAL_BUNDLE)
    if require_released_model():
        assert meta["hashes"]["model_sha256"] == RELEASED_MODEL_SHA256
    runtime = DetectorRuntime(meta, model)
    seq_len = int(meta["seq_len"])
    events = [{"entity_id": "192.168.10.50", "event_type": "TCP_WELL_KNOWN", "dst_id": "172.16.0.1",
               "bytes": 500 + i, "timestamp": f"2017-07-03T09:00:{i:02d}Z"} for i in range(seq_len + 1)]
    results = [runtime.score_event(e) for e in events]
    assert all(r is None for r in results[:-1])
    final = results[-1]
    assert np.isfinite(final["score"]) and final["threshold"] == pytest.approx(meta["threshold"])
    if meta["hashes"]["model_sha256"] == RELEASED_MODEL_SHA256:
        assert final["score"] == pytest.approx(7.70730666, abs=1e-4)
        assert final["nll"] == pytest.approx(10.80733681, abs=1e-4)


def _tiny_bundle(tmp_path):
    from new import build_transformer_next_event_model
    vocab = [f"TCP_WELL_KNOWN|DST=OTHER|BYTES_Q{i}" for i in range(3)]
    model = build_transformer_next_event_model(vocab_size=len(vocab) + 2, seq_len=4, d_model=8,
                                               num_layers=1, num_heads=2, d_ff=16, dropout=0.0)
    model_path = tmp_path / "tiny.keras"
    model.save(model_path)
    med = pd.Series({k: 0.0 for k in COMBO_FEATURES})
    baselines = {"cols": COMBO_FEATURES, "g_med": med, "g_scale": med + 1,
                 "e_med": pd.DataFrame(columns=COMBO_FEATURES), "e_scale": pd.DataFrame(columns=COMBO_FEATURES)}
    return save_detector_bundle(tmp_path / "bundle", model_path, vocab=vocab, destinations=set(),
                                bytes_edges=[0, 5, 10, 20], entity_stats=pd.DataFrame(
                                    columns=["entity_id", "mean_nll", "std_nll"]),
                                global_nll_mean=1.0, global_nll_std=1.0, window_baselines=baselines,
                                seq_len=4, score_definition={"variant": "combo_score"}, threshold=2.0)


def test_require_flag_turns_a_missing_model_into_a_failure(monkeypatch, tmp_path):
    monkeypatch.setenv("REQUIRE_RELEASED_MODEL", "1")
    monkeypatch.setattr(sys.modules[__name__], "REAL_BUNDLE", tmp_path)
    with pytest.raises(pytest.fail.Exception, match="REQUIRE_RELEASED_MODEL"):
        test_released_bundle_loads_and_scores_in_installed_runtime()


def test_saved_bundle_loads_in_a_fresh_process_without_the_training_module(tmp_path):
    bundle = _tiny_bundle(tmp_path)
    data = json.loads((bundle / "bundle.json").read_text())
    assert data["event_schema"] == "clean-v1" and data["runtime"]["keras_version"]
    script = (
        "import sys; from detector_bundle import load_detector_bundle, DetectorRuntime\n"
        f"meta, model = load_detector_bundle(r'{bundle}')\n"
        "assert 'new' not in sys.modules, 'serving imported the training entry point'\n"
        "rt = DetectorRuntime(meta, model)\n"
        "out = [rt.score_event({'entity_id': 'h', 'event_type': 'TCP_WELL_KNOWN', 'bytes': 100}) for _ in range(5)]\n"
        "assert out[-1] is not None\nprint('ok')\n")
    proc = subprocess.run([sys.executable, "-c", script], cwd=ROOT, capture_output=True, text=True,
                          env={**os.environ, "TF_CPP_MIN_LOG_LEVEL": "3"})
    assert proc.returncode == 0, proc.stderr[-2000:]
    assert proc.stdout.strip().endswith("ok")


def test_newer_keras_archive_is_refused_with_an_actionable_message(tmp_path):
    archive = tmp_path / "m.keras"
    with zipfile.ZipFile(archive, "w") as z:
        z.writestr("metadata.json", json.dumps({"keras_version": "3.15.1"}))
    with pytest.raises(RuntimeError, match=r"saved with Keras 3\.15\.1 but Keras 3\.13\.2.*requirements\.txt"):
        check_keras_compatibility(archive, "3.13.2")
    check_keras_compatibility(archive, "3.15.1")
    check_keras_compatibility(archive, "3.16.0")


def test_requirements_pin_the_runtime_the_released_archive_needs():
    reqs = (ROOT / "requirements.txt").read_text()
    pinned = re.search(r"^keras==([\d.]+)$", reqs, re.M)
    assert pinned and re.search(r"^tensorflow==[\d.]+$", reqs, re.M)
    if (REAL_BUNDLE / "model.keras").exists():
        check_keras_compatibility(REAL_BUNDLE / "model.keras", pinned.group(1))


def test_installed_keras_matches_the_pin():
    import keras
    pinned = re.search(r"^keras==([\d.]+)$", (ROOT / "requirements.txt").read_text(), re.M).group(1)
    assert keras.__version__ == pinned


# ---------------- 9. threshold calibration ----------------

def _fpr(scores, threshold):
    return float((np.asarray(scores) >= threshold).mean())


def test_identical_scores_never_exceed_the_target_fpr():
    scores = np.full(1000, 3.0)
    threshold = calibrate_threshold(scores, 0.01)
    assert _fpr(scores, threshold) == 0.0
    assert threshold == np.nextafter(3.0, np.inf)


def test_calibration_is_feasible_and_optimal_against_brute_force():
    """Exhaustive check: among every threshold that can change the FPR (each
    observed value and just above the max), the chosen one is the smallest
    that meets the target. FPR is non-increasing in t and recall is too, so
    the smallest feasible t is the best one."""
    rng = np.random.default_rng(7)
    for _ in range(500):
        n = int(rng.integers(1, 60))
        scores = rng.integers(0, 8, size=n).astype(float)      # heavy ties
        target = float(rng.choice([0.0, 0.01, 0.05, 0.1, 0.25, 0.5, 1.0]))
        chosen = calibrate_threshold(scores, target)
        candidates = sorted(set(scores)) + [np.nextafter(scores.max(), np.inf)]
        feasible = [t for t in candidates if _fpr(scores, t) <= target + 1e-12]
        assert _fpr(scores, chosen) <= target + 1e-12
        assert chosen == min(feasible)


def test_calibration_rejects_empty_and_invalid_targets():
    with pytest.raises(ValueError):
        calibrate_threshold([], 0.01)
    with pytest.raises(ValueError):
        calibrate_threshold([1.0], 1.5)


# ---------------- 6. suppression is chosen on development data ----------------

def _frame(labels, scores, dst, seconds):
    return pd.DataFrame({"entity_id": "e", "Label": labels, "score": scores, "dst_parsed": dst,
                         "timestamp": pd.Timestamp("2017-07-03", tz="UTC") + pd.to_timedelta(seconds, unit="s")})


def test_policy_is_frozen_from_development_and_test_is_reported_raw_and_deployed():
    # Dev: allowlisted benign noise above threshold; suppressing it costs no recall.
    dev = _frame(["BENIGN"] * 4 + ["DoS"], [5, 5, 5, 5, 9], ["cdn"] * 4 + ["x"], [0, 400, 800, 1200, 1600])
    policy = select_suppression_policy(dev, "score", 4.0, {"cdn"}, allowlist_margin=2.0, dedup_seconds=300)
    assert policy["enabled"] and policy["allowlist"] == ["cdn"]
    assert policy["selection_population"].startswith("development")

    # Test: an attack hides behind the allowlisted peer. The frozen policy is
    # applied anyway, and its recall loss is reported rather than hidden.
    test = _frame(["BENIGN", "DoS"], [5, 5], ["cdn", "cdn"], [0, 1000])
    report = evaluate_policy(test, "score", 4.0, policy)
    assert report["raw_threshold"]["recall"] == 1.0
    assert report["deployed_policy"]["recall"] == 0.0
    assert report["suppression"]["recall_loss"] == 1.0


def test_training_pipeline_never_selects_suppression_on_the_test_split():
    source = (ROOT / "new.py").read_text(encoding="utf-8")
    assert "select_suppression_policy(val_frame" in source
    assert "suppression_masks(\n        ev" not in source and "suppression_masks(ev" not in source


# ---------------- 12. advertised paths exist ----------------

def test_default_r_adapter_exists_and_agrees_with_python_entity_semantics():
    source = (ROOT / "new.py").read_text(encoding="utf-8")
    default = re.search(r'"--r_adapter_script", type=str, default="([^"]+)"', source).group(1)
    assert (ROOT / default).exists()
    r = (ROOT / "cicids_into_clean.R").read_text(encoding="utf-8")
    assert re.search(r"entity_id = as\.character\(df\$`Destination IP`\)", r)
    assert re.search(r"dst_id = as\.character\(df\$`Source IP`\)", r)


def test_examples_and_dashboard_only_use_live_endpoints():
    import backend
    live = {rule.rule for rule in backend.app.url_map.iter_rules()}
    for path in ("experiments/r_integration_example.R", "frontend.html"):
        text = (ROOT / path).read_text(encoding="utf-8")
        for endpoint in set(re.findall(r"/api/[a-z_/]+", text)):
            assert endpoint.rstrip("/") in live, f"{path} calls missing endpoint {endpoint}"
        assert "/api/train" not in text and "upload_csv" not in text


# ---------------- other fixes ----------------

@pytest.mark.parametrize("name,args", [("MultiHeadSelfAttention", (16, 4, 0.2)),
                                       ("FeedForward", (16, 32, 0.2)),
                                       ("TransformerBlock", (16, 4, 32, 0.2))])
def test_custom_layer_config_round_trips(name, args):
    import model as model_module
    cls = getattr(model_module, name)
    layer = cls(*args, name="probe")
    clone = cls.from_config(layer.get_config())
    assert clone.get_config() == layer.get_config()
    assert clone.name == "probe"


def test_temperature_scaler_trains_its_temperature():
    sys.path.insert(0, str(ROOT / "experiments"))
    try:
        from malware_tabnet_keras import fit_temperature
    finally:
        sys.path.pop(0)
    rng = np.random.default_rng(0)
    y = rng.integers(0, 2, 400).astype(float)
    # x | y ~ N(+-1.5, 1)  =>  true log-odds are exactly 3x. Feeding logits 4x
    # means the optimal temperature is 4/3.
    x = (2 * y - 1) * 1.5 + rng.normal(0, 1, 4000 // 10)
    temperature = fit_temperature(4 * x, y, steps=400, lr=0.05)
    assert temperature == pytest.approx(4 / 3, abs=0.2)
