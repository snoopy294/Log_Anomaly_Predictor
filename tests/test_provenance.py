"""Provenance guards (Task 1) and the canonical context policy (Task 2)."""
import copy
import importlib.util
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research import behavior_bundle, carried_stream, event_id_digest
from detector_bundle import DetectorRuntime
from tests.fakes import entity_events, fake_bundle

ROOT = Path(__file__).resolve().parents[1]


def _load(name):
    spec = importlib.util.spec_from_file_location(name, ROOT / "scripts" / f"{name}.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


ablate = _load("ablate_transformer")
stamp = _load("input_stamp")
context = _load("compare_context")


# ---------------- aggregation refuses incompatible seed files ----------------

def _run(seed, **over):
    blocks = {c: {"hours": ["h0", "h1"], "families": ["Bot", "DoS"],
                  "attacks": [[1, 2], [3, 4]], "caught": [[1, 1], [2, 2]]} for c in ablate.CONFIGS}
    run = {"seed": seed, "protocol_sha256": "p", "source_sha256": "s", "stream_rows": 10,
           "common_rows": {"calibration": 4, "test": 6},
           "evaluation_config": ablate.evaluation_config(),
           "population": {"test_event_id_sha256": "t", "calibration_event_id_sha256": "c"},
           "configs": {c: {} for c in ablate.CONFIGS}, "blocks": blocks}
    run.update(over)
    return run


def _named(runs):
    return {f"seed-{r['seed']}": r for r in runs}


def test_compatible_runs_validate():
    out = ablate.validate_runs(_named([_run(42), _run(43)]), [42, 43])
    assert out["validated"] and out["checks_not_applicable_legacy"] == []


@pytest.mark.parametrize("change, message", [
    (lambda r: r.update(protocol_sha256="other"), "protocol_sha256"),
    (lambda r: r.update(source_sha256="other"), "source_sha256"),
    (lambda r: r["evaluation_config"].update(targets=[0.5]), "evaluation_config"),
    (lambda r: r["population"].update(test_event_id_sha256="x"), "test_event_id_sha256"),
    (lambda r: r.update(common_rows={"calibration": 4, "test": 7}), "common_rows"),
    (lambda r: [b.update(hours=["h0", "h2"]) for b in r["blocks"].values()], "hour blocks"),
    (lambda r: [b.update(families=["Bot", "PortScan"]) for b in r["blocks"].values()], "attack families"),
])
def test_any_mismatch_blocks_aggregation(change, message):
    other = _run(43)
    change(other)
    with pytest.raises(ablate.IncompatibleRuns, match=message):
        ablate.validate_runs(_named([_run(42), other]), [42, 43])


def test_config_blocks_must_align_within_a_run():
    run = _run(42)
    run["blocks"]["full"]["families"] = ["DoS", "Bot"]
    with pytest.raises(ablate.IncompatibleRuns, match="misaligned"):
        ablate.validate_runs(_named([run]), [42])


def test_seed_set_must_be_complete_and_match_filenames():
    with pytest.raises(ablate.IncompatibleRuns, match="expected"):
        ablate.validate_runs(_named([_run(42)]), [42, 43])
    with pytest.raises(ablate.IncompatibleRuns, match="records seed"):
        ablate.validate_runs({"seed-42": _run(42), "seed-43": _run(42)}, [42, 43])


def test_legacy_runs_need_explicit_opt_in_and_say_what_was_not_checked():
    legacy = [{k: v for k, v in _run(s).items() if k not in ("evaluation_config", "population")}
              for s in (42, 43)]
    with pytest.raises(ablate.IncompatibleRuns, match="not recorded"):
        ablate.validate_runs(_named(legacy), [42, 43])
    out = ablate.validate_runs(_named(legacy), [42, 43], allow_legacy=True)
    assert set(out["checks_not_applicable_legacy"]) == {
        "evaluation_config", "test_event_id_sha256", "calibration_event_id_sha256"}
    # Legacy mode never excuses a half-recorded set.
    mixed = _named([_run(42), legacy[1]])
    with pytest.raises(ablate.IncompatibleRuns):
        ablate.validate_runs(mixed, [42, 43], allow_legacy=True)


def test_stale_seed_file_is_detected():
    current = {"protocol_sha256": "p", "source_sha256": "s", "evaluation_config": {"a": 1}}
    assert ablate.stale_fields(dict(current), current) == []
    assert ablate.stale_fields({**current, "source_sha256": "old"}, current) == ["source_sha256"]
    assert ablate.stale_fields({"protocol_sha256": "p", "source_sha256": "s"}, current) == ["evaluation_config"]


# ---------------- rebaseline input stamp ----------------

def test_input_stamp_lifecycle(tmp_path):
    data = tmp_path / "d.csv"
    data.write_text("a\n1\n")
    out = tmp_path / "run"
    current = stamp.compute(["d.csv"], code_files=[], root=tmp_path)
    assert stamp.check(out, current)[0]                      # new: stamped
    (out / "step.json").write_text("{}")
    assert stamp.check(out, current)[0]                      # unchanged: resume
    data.write_text("a\n2\n")
    ok, message = stamp.check(out, stamp.compute(["d.csv"], code_files=[], root=tmp_path))
    assert not ok and "d.csv" in message                     # changed: refuse


def test_input_stamp_refuses_unstamped_outputs(tmp_path):
    out = tmp_path / "legacy"
    out.mkdir()
    (out / "metrics.json").write_text("{}")
    ok, message = stamp.check(out, {"x": "1"})
    assert not ok and "unknown" in message and not (out / stamp.STAMP).exists()


def test_rebaseline_checks_its_stamp_before_any_step():
    script = (ROOT / "scripts" / "rebaseline.sh").read_text()
    assert script.index("input_stamp.py check") < script.index("new.py")
    assert "outputs/runs/rebaseline/" not in script.replace("REBASELINE_OUT:-outputs/runs/rebaseline}", "")


# ---------------- context policy ----------------

def test_event_id_digest_is_order_free_and_content_sensitive():
    assert event_id_digest([3, 1, 2]) == event_id_digest(np.array([1, 2, 3]))
    assert event_id_digest([1, 2, 3]) != event_id_digest([1, 2, 4])


def test_carried_stream_keeps_source_ids_and_marks_test():
    dev = pd.DataFrame({"event_row_id": [10, 11], "x": [0, 1]})
    test = pd.DataFrame({"event_row_id": [5, 6, 7], "x": [2, 3, 4]})
    s = carried_stream(dev, test)
    assert s.source_row_id.tolist() == [10, 11, 5, 6, 7]
    assert s.event_row_id.tolist() == [0, 1, 2, 3, 4]
    assert s.is_test.tolist() == [False, False, True, True, True]


def _days():
    dev = pd.concat([entity_events("h1", "2017-07-04", 20), entity_events("h2", "2017-07-04", 20)],
                    ignore_index=True)
    test = pd.concat([entity_events("h1", "2017-07-05", 20),            # history carries
                      entity_events("new", "2017-07-05", 20, label="PortScan")],  # first seen in test
                     ignore_index=True)
    events = pd.concat([dev, test], ignore_index=True)
    events["event_row_id"] = np.arange(len(events))
    return events.iloc[:len(dev)].copy(), events.iloc[len(dev):].copy()


def test_compare_context_on_known_populations():
    dev, test = _days()
    runtime = DetectorRuntime(behavior_bundle(fake_bundle(), 0.0), None)
    seq_len = int(fake_bundle()["seq_len"])
    out = context.compare(dev, test, runtime, seq_len)
    # Fresh: each test entity warms up again, so 20 - seq_len targets each.
    assert out["fresh"]["rows"] == 2 * (20 - seq_len)
    assert out["fresh_subset_of_carried"]
    # Carried adds exactly h1's first seq_len test rows; the new entity gains nothing.
    assert out["carried_not_fresh"]["rows"] == seq_len
    assert out["carried_not_fresh"]["all_benign"]
    assert out["carried_not_fresh"]["max_test_position"] == seq_len - 1
    assert out["unscored_under_both"]["rows"] == seq_len
    assert out["shared_rows_score_identical"]["max_abs_diff"] == 0.0


def test_consolidation_refuses_mixed_context_policies():
    consolidate = _load("consolidate_benchmarks")
    run = {"seed": 42, "context_policy": "fresh", "frozen_operating_point": {k: 0.5 for k in consolidate.KEYS},
           "macro_attack_family_recall": 0.5, "batch_one_p95_ms": None, "per_family": {}}
    runs = [dict(run), dict(run, seed=43), dict(run, seed=44, context_policy="carried")]
    with pytest.raises(ValueError, match="mixes context"):
        consolidate.aggregate_runs("x", runs)
    assert consolidate.aggregate_runs("x", runs[:2] + [dict(run, seed=44)])["context_policy"] == "fresh"
