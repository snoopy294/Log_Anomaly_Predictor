"""Phase F: why the frozen CICIDS bundle fails on UNSW-NB15, measured without UNSW labels.

UNSW labels are dropped on load and never read. Three populations are compared
under the same frozen bundle:
  source      CICIDS July 4 benign rows (the threshold's calibration population)
  same_site   CICIDS July 5-7, all rows, labels ignored (in-site drift for scale)
  target      UNSW-NB15 full release, all rows, labels ignored

    python scripts/diagnose_transfer.py --bundle outputs/runs/rebaseline/bundles/seed-42
"""
import argparse
import json
from pathlib import Path
import sys

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark_metrics import is_benign
from datasets import adapt_unsw_nb15, cicids_day_split, sha256_file
from detector_bundle import DetectorRuntime, load_detector_bundle
from new import load_and_adapt_events
from research import raw_scores

UNSW_FIELDS = ["Stime", "Ltime", "srcip", "dstip", "dsport", "proto", "sbytes", "dbytes",
               "attack_cat", "Label"]


def js_divergence(p: pd.Series, q: pd.Series) -> float:
    """Jensen-Shannon divergence (base 2, 0 = identical, 1 = disjoint) of two count vectors."""
    keys = p.index.union(q.index)
    p = p.reindex(keys, fill_value=0).to_numpy(float)
    q = q.reindex(keys, fill_value=0).to_numpy(float)
    p, q = p / p.sum(), q / q.sum()
    m = (p + q) / 2

    def kl(a, b):
        mask = a > 0
        return float((a[mask] * np.log2(a[mask] / b[mask])).sum())
    return 0.5 * kl(p, m) + 0.5 * kl(q, m)


def profile(events: pd.DataFrame, runtime: DetectorRuntime, bundle: dict) -> tuple[dict, pd.Series]:
    base = bundle["window_baselines"]
    names = base["features"]
    layout = runtime._offline_layout(events)
    tokens = pd.Series(layout["tokens"]).value_counts()
    scored = raw_scores(events, runtime, with_features=True)
    known_entities = set(map(str, base["entity_median"]))
    known_nll = set(map(str, runtime.entity_nll))
    destinations = set(map(str, bundle["destinations"]))
    threshold = float(bundle["threshold"])
    z = scored[["z_" + n for n in names]]
    alerts = scored["score"] >= threshold
    top = scored["top_contributing_feature"]
    out = {
        "rows": int(len(events)), "scored_rows": int(len(scored)),
        "entities": int(events["entity_id"].nunique()),
        "rows_with_entity_window_baseline": float(events["entity_id"].astype(str).isin(known_entities).mean()),
        "rows_with_entity_nll_baseline": float(events["entity_id"].astype(str).isin(known_nll).mean()),
        "rows_with_known_destination": float(events["dst_id"].astype(str).isin(destinations).mean()),
        "unk_token_rate": float((layout["tokens"] == 1).mean()),
        "distinct_tokens": int(len(tokens)),
        "top_token_share": float(tokens.iloc[0] / tokens.sum()),
        "alert_rate_at_frozen_threshold": float(alerts.mean()),
        "score_quantiles": {q: float(scored["score"].quantile(float(q))) for q in ("0.5", "0.9", "0.99")},
        "features": {n: {"raw_median": float(scored["raw_" + n].median()),
                         "raw_p90": float(scored["raw_" + n].quantile(.9)),
                         "mean_abs_z": float(z["z_" + n].abs().mean()),
                         "share_z_over_threshold": float((z["z_" + n].abs() >= threshold).mean()),
                         "top_feature_share_all": float((top == n).mean()),
                         "top_feature_share_alerts": float((top[alerts] == n).mean()) if alerts.any() else None}
                     for n in names},
    }
    return out, tokens


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--cicids", default="data/cicids_clean.csv")
    parser.add_argument("--unsw", default="data/unsw_nb15_full.csv")
    parser.add_argument("--bundle", default="outputs/runs/rebaseline/bundles/seed-42")
    parser.add_argument("--out", type=Path, default=Path("outputs/runs/research/transfer_diagnosis"))
    args = parser.parse_args()

    bundle, model = load_detector_bundle(args.bundle)
    runtime = DetectorRuntime(bundle, model)
    _, dev, test = cicids_day_split(load_and_adapt_events(args.cicids, fmt="clean"))
    source = dev.loc[is_benign(dev["Label"])].reset_index(drop=True)
    same_site = test.drop(columns=["Label"]).reset_index(drop=True)
    target = adapt_unsw_nb15(pd.read_csv(args.unsw, usecols=UNSW_FIELDS, low_memory=False),
                             event_type_scheme="cicids")
    target = target.drop(columns=[c for c in ("Label", "attack_cat") if c in target]).reset_index(drop=True)

    result = {"status": "exploratory", "uses_target_labels": False,
              "bundle": args.bundle, "bundle_hashes": bundle["hashes"],
              "inputs": {"cicids_sha256": sha256_file(args.cicids), "unsw_sha256": sha256_file(args.unsw)},
              "threshold": float(bundle["threshold"]), "populations": {}}
    tokens = {}
    for name, events in (("source", source), ("same_site", same_site), ("target", target)):
        result["populations"][name], tokens[name] = profile(events, runtime, bundle)
        print(name, "done", flush=True)
    result["token_js_divergence_vs_source"] = {n: js_divergence(tokens["source"], tokens[n])
                                               for n in ("same_site", "target")}
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "diagnosis.json").write_text(json.dumps(result, indent=2, allow_nan=False), encoding="utf-8")


if __name__ == "__main__":
    main()
