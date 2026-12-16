"""Phase C: how much do results depend on the arbitrary order of same-timestamp events?

Strategies, all scored with the same frozen bundle on July 4 + July 5-7:
  input_order   ties keep CSV order (the current default)
  shuffle_k     ties randomly permuted, k = 0..4
  canonical     ties sorted by content (event_type, dst_id, bytes): invariant to input order
  aggregated    each entity's same-timestamp flows merged into one event (bytes summed;
                event_type/dst of the largest flow; attack if any member is an attack)

Also checks the Transformer's use of position: whether `pos_emb` is a trained weight with a
nonzero gradient (E1), and how much NLL moves when a context window is randomly permuted.

    python scripts/order_robustness.py --bundle outputs/runs/rebaseline/bundles/seed-42
"""
import argparse
import importlib.util
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from scipy.stats import spearmanr

ROOT_DIR = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT_DIR))
from benchmark_metrics import is_benign
from datasets import sha256_file
from detector_bundle import DetectorRuntime, load_detector_bundle
from research import raw_scores

_spec = importlib.util.spec_from_file_location("ablate_transformer", ROOT_DIR / "scripts/ablate_transformer.py")
ablate = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(ablate)

SHUFFLES = 5
COLUMNS = {"full": "score", "without_transformer": "score_without_nll"}


def tie_statistics(stream: pd.DataFrame) -> dict:
    size = stream.groupby(["entity_id", "timestamp"]).entity_id.transform("size")
    seconds = stream["timestamp"].dt.second.eq(0) & stream["timestamp"].dt.microsecond.eq(0)
    return {"rows": int(len(stream)), "rows_sharing_entity_timestamp": float((size > 1).mean()),
            "median_tie_group_size_among_tied": float(size[size > 1].median()),
            "rows_on_whole_minute": float(seconds.mean())}


def aggregate_ties(stream: pd.DataFrame) -> pd.DataFrame:
    keys = ["entity_id", "timestamp"]
    ordered = stream.sort_values(["entity_id", "timestamp", "bytes"], ascending=[True, True, False],
                                 kind="stable").copy()
    ordered["attack"] = ~is_benign(ordered["Label"])
    groups = ordered.groupby(keys, sort=False)
    merged = groups.agg(dst_id=("dst_id", "first"), event_type=("event_type", "first"),
                        bytes=("bytes", "sum"), is_test=("is_test", "first"),
                        event_row_id=("event_row_id", "min"), members=("Label", "size"))
    attack_label = ordered.loc[ordered["attack"]].groupby(keys, sort=False)["Label"].first()
    merged["Label"] = attack_label.reindex(merged.index).fillna("BENIGN")
    merged = merged.reset_index()
    return merged.sort_values(["timestamp", "event_row_id"], kind="stable").reset_index(drop=True)


def score(stream: pd.DataFrame, runtime) -> pd.DataFrame:
    frame = stream.reset_index(drop=True)
    scored = raw_scores(frame, runtime)
    out = frame.loc[scored.index, ["timestamp", "entity_id", "Label", "event_row_id", "is_test"]].copy()
    for name, column in COLUMNS.items():
        out[name] = scored[column]
    out["nll"] = scored["nll"]
    return out.set_index("event_row_id", drop=False)


def detection(frame: pd.DataFrame) -> dict:
    test = frame.loc[frame.is_test]
    episodes = ablate.attack_episodes(test)
    result = {}
    for name in COLUMNS:
        r, _ = ablate.evaluate(frame, name, episodes)
        result[name] = {"frozen_1pct": {k: r["frozen"]["0.01"][k] for k in ("recall", "fpr", "macro_family_recall")},
                        "matched_1pct": {k: r["matched"]["0.01"][k] for k in ("recall", "macro_family_recall")},
                        "roc_auc": r["roc_auc"], "pr_auc": r["pr_auc"]}
    return result


def stability(reference: pd.DataFrame, other: pd.DataFrame) -> dict:
    common = reference.index.intersection(other.index)
    out = {"common_rows": int(len(common)),
           "eligibility_changed_rows": int(len(reference.index.symmetric_difference(other.index)))}
    for name in list(COLUMNS) + ["nll"]:
        a, b = reference.loc[common, name], other.loc[common, name]
        shift = (a.rank(pct=True) - b.rank(pct=True)).abs()
        out[name] = {"spearman": float(spearmanr(a, b).statistic),
                     "mean_percentile_shift": float(shift.mean()), "p95_percentile_shift": float(shift.quantile(.95)),
                     "rows_changed": float((~np.isclose(a, b, rtol=0, atol=1e-9)).mean())}
    return out


def positional_checks(model, stream: pd.DataFrame, runtime, seed: int = 0, sample: int = 50_000) -> dict:
    import tensorflow as tf
    weights = [w for w in model.weights if "pos_emb" in w.path]
    trainable = [w for w in model.trainable_weights if "pos_emb" in w.path]
    layout = runtime._offline_layout(stream.reset_index(drop=True))
    seq_len, tokens, targets = runtime.seq_len, layout["tokens"], layout["targets"]
    rng = np.random.default_rng(seed)
    rows = np.sort(rng.choice(targets, size=min(sample, len(targets)), replace=False))
    windows = np.lib.stride_tricks.sliding_window_view(tokens, seq_len)
    x = windows[rows - seq_len].copy()
    y = tokens[rows]

    def nll(batch):
        out = []
        for s in range(0, len(batch), 1024):
            p = np.asarray(model(batch[s:s + 1024], training=False))
            t = y[s:s + 1024]
            picked = np.where(t < p.shape[1], p[np.arange(len(t)), np.clip(t, 0, p.shape[1] - 1)], 1e-9)
            out.append(-np.log(np.clip(picked, 1e-9, 1)))
        return np.concatenate(out)

    base = nll(x)
    permuted = np.array([row[rng.permutation(seq_len)] for row in x])
    keep_last = x.copy()
    keep_last[:, :-1] = np.array([row[rng.permutation(seq_len - 1)] for row in x[:, :-1]])
    moved, moved_keep_last = nll(permuted), nll(keep_last)

    grad_norm = None
    if weights:
        with tf.GradientTape() as tape:
            tape.watch(weights)
            p = model(x[:512], training=False)
            loss = -tf.reduce_mean(tf.math.log(tf.clip_by_value(
                tf.gather(p, y[:512], axis=1, batch_dims=1), 1e-9, 1.0)))
        grads = tape.gradient(loss, weights)
        grad_norm = [None if g is None else float(tf.norm(g)) for g in grads]
    return {"pos_emb_weights": [w.path for w in weights], "pos_emb_trainable": [w.path for w in trainable],
            "pos_emb_grad_norm": grad_norm, "windows": int(len(x)),
            "mean_nll": float(base.mean()),
            "full_permutation": {"mean_abs_delta_nll": float(np.abs(moved - base).mean()),
                                 "spearman": float(spearmanr(base, moved).statistic)},
            "permute_all_but_last": {"mean_abs_delta_nll": float(np.abs(moved_keep_last - base).mean()),
                                     "spearman": float(spearmanr(base, moved_keep_last).statistic)}}


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/cicids_clean.csv")
    parser.add_argument("--bundle", default="outputs/runs/rebaseline/bundles/seed-42")
    parser.add_argument("--out", type=Path, default=Path("outputs/runs/research/order_robustness"))
    args = parser.parse_args()
    _, stream = ablate.load_stream(args.csv)
    bundle, model = load_detector_bundle(args.bundle)
    runtime = DetectorRuntime(bundle, model)
    result = {"status": "exploratory", "bundle": args.bundle,
              "protocol_sha256": sha256_file("EVALUATION_PROTOCOL.md"),
              "ties": tie_statistics(stream), "strategies": {}}

    reference = score(stream, runtime)
    result["strategies"]["input_order"] = {"detection": detection(reference)}
    for k in range(SHUFFLES):
        shuffled = stream.sample(frac=1, random_state=k).sort_values("timestamp", kind="stable")
        frame = score(shuffled, runtime)
        result["strategies"][f"shuffle_{k}"] = {"detection": detection(frame),
                                                "stability_vs_input_order": stability(reference, frame)}
        print("shuffle", k, flush=True)
    canonical = stream.sort_values(["timestamp", "event_type", "dst_id", "bytes"], kind="stable")
    frame = score(canonical, runtime)
    result["strategies"]["canonical"] = {"detection": detection(frame),
                                         "stability_vs_input_order": stability(reference, frame)}
    merged = aggregate_ties(stream)
    result["strategies"]["aggregated"] = {"detection": detection(score(merged, runtime)),
                                          "rows": int(len(merged)),
                                          "note": "fewer, merged events: denominators differ from the other strategies"}

    shuffles = [result["strategies"][f"shuffle_{k}"] for k in range(SHUFFLES)]
    summary = {}
    for name in COLUMNS:
        for metric in ("recall", "fpr", "macro_family_recall"):
            values = [s["detection"][name]["frozen_1pct"][metric] for s in shuffles]
            summary[f"{name} frozen_1pct {metric}"] = {"mean": float(np.mean(values)),
                                                        "sd": float(np.std(values, ddof=1)),
                                                        "range": float(np.ptp(values))}
    result["shuffle_summary"] = summary
    result["positional"] = positional_checks(model, stream.loc[stream.is_test], runtime)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "order_robustness.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
