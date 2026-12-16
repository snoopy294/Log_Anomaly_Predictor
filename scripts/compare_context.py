"""M4: compare the exact event IDs scored under the two context policies.

fresh   - new.py's primary benchmark: test is sequenced on its own, so every
          entity restarts its seq_len warm-up on July 5.
carried - scripts/ablate_nll.py and ablate_transformer.py: July 4 and July 5-7
          are one stream, so July 4 history carries into test.

Rows are keyed by the source event_row_id that load_and_adapt_events assigns,
which both paths share. A row eligible under both policies has the same
seq_len-event context either way, so its score cannot depend on the policy;
this script checks that on behaviour scores for every shared row and on full
(Transformer) scores for a sample of entities, so the policies differ only in
coverage.

    python scripts/compare_context.py --csv data/cicids_clean.csv \
        --bundle outputs/runs/rebaseline/bundles/seed-42 \
        --out outputs/runs/research/context_comparison
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_metrics import is_benign
from datasets import cicids_day_split, sha256_file
from detector_bundle import DetectorRuntime, load_detector_bundle
from new import load_and_adapt_events, make_sequences_from_events
from research import behavior_bundle, carried_stream, event_id_digest, raw_scores


def fresh_ids(split: pd.DataFrame, seq_len: int) -> np.ndarray:
    """Exactly the targets new.py builds for one split (tokens do not affect eligibility)."""
    frame = split.sort_values(["entity_id", "timestamp"]).reset_index(drop=True).assign(token_str="")
    return make_sequences_from_events(frame, {}, seq_len, 1)[5]


def carried_ids(development: pd.DataFrame, test: pd.DataFrame, runtime) -> pd.Series:
    """Source IDs scored on the joined stream, with stream position as the index."""
    stream = carried_stream(development, test)
    scored = raw_scores(stream, runtime)
    return stream.loc[scored.index, ["source_row_id", "is_test"]], scored


def label_counts(frame: pd.DataFrame) -> dict:
    return {str(k): int(v) for k, v in frame["Label"].astype(str).value_counts().sort_index().items()}


def compare(development, test, runtime, seq_len: int) -> dict:
    fresh = set(fresh_ids(test, seq_len).tolist())
    ids, scored = carried_ids(development, test, runtime)
    carried = set(ids.loc[ids.is_test, "source_row_id"].tolist())
    by_id = test.set_index("event_row_id")
    extra = sorted(carried - fresh)
    missing = sorted(fresh - carried)
    unscored = by_id.index.difference(sorted(carried | fresh))
    extra_frame = by_id.loc[extra]

    # Position of each extra row among its entity's test events: should be < seq_len.
    ordered = test.sort_values(["entity_id", "timestamp"], kind="stable")
    position = ordered.groupby("entity_id", sort=False).cumcount()
    position.index = ordered["event_row_id"].to_numpy()

    # Scores on shared rows: carried stream vs test sequenced alone.
    alone = raw_scores(test.reset_index(drop=True), runtime)
    alone.index = test.reset_index(drop=True).loc[alone.index, "event_row_id"].to_numpy()
    carried_scores = scored.loc[ids.is_test.to_numpy()].copy()
    carried_scores.index = ids.loc[ids.is_test, "source_row_id"].to_numpy()
    shared = alone.index.intersection(carried_scores.index)
    delta = np.abs(alone.loc[shared, "score"].to_numpy() - carried_scores.loc[shared, "score"].to_numpy())

    return {
        "seq_len": seq_len,
        "test_rows": int(len(test)),
        "fresh": {"rows": len(fresh), "labels": label_counts(by_id.loc[sorted(fresh)]),
                  "event_id_sha256": event_id_digest(sorted(fresh))},
        "carried": {"rows": len(carried), "labels": label_counts(by_id.loc[sorted(carried)]),
                    "event_id_sha256": event_id_digest(sorted(carried))},
        "fresh_subset_of_carried": not missing,
        "fresh_not_carried": len(missing),
        "carried_not_fresh": {"rows": len(extra), "labels": label_counts(extra_frame),
                              "all_benign": bool(is_benign(extra_frame["Label"]).all()),
                              "max_test_position": int(position.loc[extra].max()) if extra else None,
                              "entities": int(extra_frame["entity_id"].nunique()),
                              "by_day": {str(k): int(v) for k, v in pd.to_datetime(
                                  extra_frame["timestamp"], utc=True).dt.strftime("%Y-%m-%d")
                                  .value_counts().sort_index().items()}},
        "unscored_under_both": {"rows": int(len(unscored)), "labels": label_counts(by_id.loc[unscored])},
        "shared_rows_score_identical": {"rows": int(len(shared)), "max_abs_diff": float(delta.max())},
    }


def nll_spot_check(development, test, bundle, model, entities: int, seed: int) -> dict:
    """Full (Transformer) scores on shared rows of a sample of entities seen on both days."""
    both = sorted(set(development.entity_id) & set(test.entity_id))
    rng = np.random.default_rng(seed)
    pick = set(rng.choice(both, size=min(entities, len(both)), replace=False).tolist())
    dev, tst = development[development.entity_id.isin(pick)], test[test.entity_id.isin(pick)]
    runtime = DetectorRuntime(bundle, model)
    ids, scored = carried_ids(dev, tst, runtime)
    carried = scored.loc[ids.is_test.to_numpy(), ["score", "nll"]]
    carried.index = ids.loc[ids.is_test, "source_row_id"].to_numpy()
    alone = raw_scores(tst.reset_index(drop=True), runtime)
    alone.index = tst.reset_index(drop=True).loc[alone.index, "event_row_id"].to_numpy()
    shared = alone.index.intersection(carried.index)
    diff = (alone.loc[shared, ["score", "nll"]] - carried.loc[shared]).abs().max()
    return {"entities": len(pick), "shared_rows": int(len(shared)),
            "max_abs_diff_score": float(diff["score"]), "max_abs_diff_nll": float(diff["nll"])}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/cicids_clean.csv")
    parser.add_argument("--bundle", default="outputs/runs/rebaseline/bundles/seed-42")
    parser.add_argument("--main-metrics", default="outputs/runs/rebaseline/cicids2017/seed-42/metrics_summary.json")
    parser.add_argument("--ablation", default="outputs/runs/rebaseline/ablation/seed-42/ablation.json")
    parser.add_argument("--nll-entities", type=int, default=40)
    parser.add_argument("--out", default="outputs/runs/research/context_comparison")
    args = parser.parse_args()

    events = load_and_adapt_events(args.csv, fmt="clean")
    _train, development, test = cicids_day_split(events)
    bundle, model = load_detector_bundle(args.bundle)
    result = compare(development, test, DetectorRuntime(behavior_bundle(bundle, 0.0), None),
                     int(bundle["seq_len"]))
    result["nll_spot_check"] = nll_spot_check(development, test, bundle, model, args.nll_entities, 42)
    main_n = json.loads(Path(args.main_metrics).read_text())["detection"]["n_total"]
    abl_n = json.loads(Path(args.ablation).read_text())["test_rows"]
    result["recorded_counts"] = {"main_n_total": main_n, "ablation_test_rows": abl_n,
                                 "fresh_matches_main": main_n == result["fresh"]["rows"],
                                 "carried_matches_ablation": abl_n == result["carried"]["rows"]}
    result["source_sha256"] = sha256_file(args.csv)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "comparison.json").write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in result.items() if k not in ("fresh", "carried")}, indent=1))


if __name__ == "__main__":
    main()
