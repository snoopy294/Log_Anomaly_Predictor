"""Exploratory comparison using the frozen review_policy.md and split-local warm-up."""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_metrics import calibrate_threshold, is_benign
from datasets import cicids_day_split, sha256_file
from detector_bundle import DetectorRuntime, load_detector_bundle
from research import behavior_bundle, coverage, raw_scores, tie_sensitivity


def budget_recall(scores, column):
    attacks = ~is_benign(scores.Label)
    selected = np.argsort(-scores[column].to_numpy(), kind="stable")[:len(scores)//100]
    return float(attacks[selected].sum() / attacks.sum())


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/cicids_clean.csv")
    parser.add_argument("--bundle", default="outputs/runs/rebaseline/bundles/seed-42")
    parser.add_argument("--out", type=Path, default=Path("outputs/runs/rebaseline/behavior"))
    args = parser.parse_args()
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    source = pd.read_csv(args.csv, parse_dates=["timestamp"])
    source.index.name = "flow_id"
    train, dev, test = cicids_day_split(source)
    if len(train) + len(dev) + len(test) != len(source):
        raise ValueError("unassigned CICIDS rows")
    del source
    bundle, model = load_detector_bundle(args.bundle)
    known = bundle["window_baselines"]["entity_median"]
    meta = dict(source_sha256=sha256_file(args.csv), parent=bundle["hashes"],
                policy_sha256=sha256_file("scripts/review_policy.md"), partitions={})
    runtime = DetectorRuntime(behavior_bundle(bundle, 0), None)
    calibration = raw_scores(dev, runtime)
    threshold = calibrate_threshold(calibration.score[is_benign(calibration.Label)], .01)
    variant = behavior_bundle(bundle, threshold, out)
    for name, events in (("training_day_replay", train), ("development", dev), ("test", test)):
        start = perf_counter()
        scores = raw_scores(events, runtime)
        elapsed = perf_counter() - start
        ledger, report = coverage(events, scores.score, threshold, known)
        ledger["available_at"] = ledger.timestamp
        ledger["start_time"] = ledger.timestamp
        ledger["end_time"] = pd.NaT
        ledger["resolution_s"] = np.where(ledger.timestamp.dt.second.eq(0), 60, 1)
        if name == "test":
            start = perf_counter()
            full = raw_scores(events, DetectorRuntime(bundle, model))
            total = perf_counter() - start
            np.testing.assert_allclose(full.score_without_nll, scores.score, atol=1e-10)
            meta["seconds"] = dict(behavior=elapsed, combo=total)
            a, b = budget_recall(full, "score"), budget_recall(scores, "score")
            meta["review"] = dict(budget=len(full)//100, combo_recall=a, behavior_recall=b,
                                  choice="combo" if a - b >= .01 else "behavior")
            _, meta["combo_test"] = coverage(events, full.score, bundle["threshold"], known)
            meta["tie_shuffle"] = tie_sensitivity(events, variant)
        ledger.to_csv(out / (name + ".csv.gz"), compression={"method": "gzip", "compresslevel": 1})
        meta["partitions"][name] = report
    meta["threshold"] = threshold
    (out / "comparison.json").write_text(json.dumps(meta, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
