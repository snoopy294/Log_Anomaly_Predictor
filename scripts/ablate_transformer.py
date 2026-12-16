"""Phase D: exploratory multi-seed Transformer ablation under EVALUATION_PROTOCOL.md.

Scores July 4 (calibration) and July 5-7 (test) as one stream so test entities
start warm (the canonical "carried" context policy, research.carried_stream),
exactly like scripts/ablate_nll.py. Every configuration is evaluated on the same
rows: those every configuration scores.

    python scripts/ablate_transformer.py score --seeds 42 43 44 45 46
    python scripts/ablate_transformer.py cost --config full --seed 42
    python scripts/ablate_transformer.py aggregate

Provenance: every seed file records a fingerprint (protocol, source data,
evaluation configuration) and the digest of the exact event IDs it scored.
`score` refuses to reuse a seed file whose fingerprint no longer matches;
pass --root to write a clean rebuild into a new directory instead.
`aggregate` refuses runs that disagree on seeds, fingerprint, scored event
IDs, hour blocks or attack families (--allow-legacy accepts runs written
before fingerprints existed and records which checks it could not apply).

Status: exploratory. The July 5-7 labels have informed earlier decisions.
"""
import argparse
import json
from pathlib import Path
import sys
from time import perf_counter

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from benchmark import fit_isolation_forest, isolation_scores, multi_timescale_features
from benchmark_metrics import calibrate_threshold, is_benign
from datasets import cicids_day_split, sha256_file
from detector_bundle import DetectorRuntime, load_detector_bundle
from new import combo_score, fit_window_baselines, load_and_adapt_events, robust_window_z
from research import CARRIED_CONTEXT, behavior_bundle, carried_stream, event_id_digest, raw_scores

TARGETS = (0.001, 0.005, 0.01, 0.03, 0.05)
BUDGETS = (100, 500, 2000)
REFERENCE = "without_transformer"
PRIMARY = ("frozen", "0.01", "macro_family_recall")
CONFIGS = ("full", "without_nll", "without_transformer", "transformer_only",
           "multi_timescale", "isolation_forest")
EPISODE_GAP = pd.Timedelta(minutes=5)
ROOT = Path("outputs/runs/research/transformer_ablation")


def bundle_dir(seed: int) -> str:
    return f"outputs/runs/rebaseline/bundles/seed-{seed}"


def load_stream(csv: str):
    events = load_and_adapt_events(csv, fmt="clean")
    train, dev, test = cicids_day_split(events)
    stream = carried_stream(dev, test)
    train_benign = train.loc[is_benign(train["Label"])]
    return train_benign, stream


def statistical_scores(train_benign: pd.DataFrame, stream: pd.DataFrame, seed: int) -> pd.DataFrame:
    """Transformer-free baselines fit on training-period benign rows only."""
    mt_train = multi_timescale_features(train_benign)
    baselines = fit_window_baselines(mt_train, train_benign.sort_index()["entity_id"].to_numpy())
    mt = multi_timescale_features(stream)  # row i is stream row i (RangeIndex)
    z = robust_window_z(mt, stream["entity_id"].to_numpy(), baselines)
    forest = fit_isolation_forest(mt_train, seed=seed)
    return pd.DataFrame({"multi_timescale": combo_score(z),
                         "isolation_forest": isolation_scores(forest, mt)}, index=stream.index)


def score_all(stream: pd.DataFrame, train_benign: pd.DataFrame, seed: int) -> pd.DataFrame:
    bundle, model = load_detector_bundle(bundle_dir(seed))
    full = raw_scores(stream, DetectorRuntime(bundle, model))
    behavior = raw_scores(stream, DetectorRuntime(behavior_bundle(bundle, 0.0), None))
    common = full.index.intersection(behavior.index)
    # The Transformer reaches the score only through NLL, so these must match.
    np.testing.assert_allclose(behavior.loc[common, "score"], full.loc[common, "score_without_nll"],
                               rtol=0, atol=1e-9)
    statistical = statistical_scores(train_benign, stream, seed)
    keep = ["timestamp", "entity_id", "Label", "event_row_id", "is_test"]
    out = stream.loc[common, keep + (["source_row_id"] if "source_row_id" in stream else [])].copy()
    out["full"] = full.loc[common, "score"]
    out["without_nll"] = full.loc[common, "score_without_nll"]
    out["without_transformer"] = behavior.loc[common, "score"]
    out["transformer_only"] = full.loc[common, "nll_z"]
    out = out.join(statistical)
    if not np.isfinite(out[list(CONFIGS)].to_numpy()).all():
        raise ValueError("non-finite scores on the common row set")
    return out


def attack_episodes(test: pd.DataFrame) -> pd.Series:
    """One episode = one entity and label with no gap over 5 minutes. Benign rows get -1."""
    attack = ~is_benign(test["Label"])
    a = test.loc[attack, ["entity_id", "Label", "timestamp"]].sort_values("timestamp", kind="stable")
    gap = a.groupby(["entity_id", "Label"]).timestamp.diff()
    new = (gap.isna() | (gap > EPISODE_GAP)).astype(int)
    a["episode"] = new.groupby([a.entity_id, a.Label]).cumsum()
    keys = a.groupby(["entity_id", "Label", "episode"], sort=False).ngroup()
    return keys.reindex(test.index, fill_value=-1)


def at_threshold(labels: np.ndarray, attack: np.ndarray, scores: np.ndarray, threshold: float) -> dict:
    hit = scores >= threshold
    tp, fp = int((hit & attack).sum()), int((hit & ~attack).sum())
    families = sorted(set(labels[attack]))
    per_family = {f: float(hit[labels == f].mean()) for f in families}
    return {"threshold": float(threshold), "recall": tp / int(attack.sum()),
            "fpr": fp / int((~attack).sum()), "precision": tp / (tp + fp) if tp + fp else None,
            "macro_family_recall": float(np.mean(list(per_family.values()))),
            "per_family": per_family}


def evaluate(frame: pd.DataFrame, column: str, episodes: pd.Series) -> tuple[dict, dict]:
    dev, test = frame.loc[~frame.is_test], frame.loc[frame.is_test]
    dev_benign = dev[column].to_numpy(float)[is_benign(dev["Label"])]
    labels = test["Label"].astype(str).to_numpy()
    attack = ~is_benign(test["Label"])
    scores = test[column].to_numpy(float)
    result = {"frozen": {}, "matched": {}}
    for target in TARGETS:
        frozen = calibrate_threshold(dev_benign, target)
        matched = calibrate_threshold(scores[~attack], target)  # diagnostic: peeks at test benign
        result["frozen"][str(target)] = at_threshold(labels, attack, scores, frozen)
        result["matched"][str(target)] = at_threshold(labels, attack, scores, matched)
    result["roc_auc"] = float(roc_auc_score(attack, scores))
    result["pr_auc"] = float(average_precision_score(attack, scores))

    budgets = {}
    day = test["timestamp"].dt.strftime("%Y-%m-%d").to_numpy()
    for k in BUDGETS:
        chosen = []
        for d in np.unique(day):
            idx = np.flatnonzero(day == d)
            order = np.argsort(-scores[idx], kind="stable")  # ties keep stream order
            chosen.append(idx[order[:k]])
        chosen = np.concatenate(chosen)
        hits = attack[chosen]
        ep = episodes.to_numpy()[chosen][hits]
        budgets[str(k)] = {"alerts": int(len(chosen)), "precision": float(hits.mean()),
                           "attack_rows": int(hits.sum()),
                           "families": int(len(set(labels[chosen][hits]))),
                           "episodes": int(len(set(ep)))}
    result["budgets_per_day"] = budgets
    result["episodes_total"] = int(episodes.max() + 1)

    # Hour-block counts at the frozen 1% threshold, for the time-block bootstrap.
    hit = scores >= result["frozen"]["0.01"]["threshold"]
    hour = test["timestamp"].dt.floor("h").to_numpy()
    hours, hour_idx = np.unique(hour, return_inverse=True)
    families = sorted(set(labels[attack]))
    fam_idx = {f: i for i, f in enumerate(families)}
    attacks = np.zeros((len(hours), len(families)), np.int64)
    caught = np.zeros_like(attacks)
    rows = np.flatnonzero(attack)
    cols = np.array([fam_idx[f] for f in labels[rows]], dtype=np.int64)
    np.add.at(attacks, (hour_idx[rows], cols), 1)
    np.add.at(caught, (hour_idx[rows], cols), hit[rows].astype(np.int64))
    blocks = {"hours": [str(h) for h in hours], "families": families,
              "attacks": attacks.tolist(), "caught": caught.tolist(),
              "benign": np.bincount(hour_idx[~attack], minlength=len(hours)).tolist(),
              "false_positives": np.bincount(hour_idx[~attack & hit], minlength=len(hours)).tolist()}
    return result, blocks


def evaluation_config() -> dict:
    """Everything besides data, protocol and bundle that changes a seed file's numbers."""
    return {"targets": list(TARGETS), "budgets": list(BUDGETS), "configs": list(CONFIGS),
            "reference": REFERENCE, "primary": list(PRIMARY),
            "episode_gap_seconds": EPISODE_GAP.total_seconds(), "context_policy": CARRIED_CONTEXT}


def fingerprint(csv: str, protocol: str = "EVALUATION_PROTOCOL.md") -> dict:
    return {"protocol_sha256": sha256_file(protocol), "source_sha256": sha256_file(csv),
            "evaluation_config": evaluation_config()}


def stale_fields(existing: dict, current: dict) -> list[str]:
    """Fingerprint keys whose recorded value differs from (or is missing in) a seed file."""
    return [k for k, v in current.items() if existing.get(k) != v]


def population(frame: pd.DataFrame) -> dict:
    key = "source_row_id" if "source_row_id" in frame else "event_row_id"
    test, calib = frame.loc[frame.is_test, key], frame.loc[~frame.is_test, key]
    return {"key": key, "test_event_id_sha256": event_id_digest(test),
            "calibration_event_id_sha256": event_id_digest(calib)}


def cmd_score(args):
    root = Path(args.root)
    train_benign, stream = load_stream(args.csv)
    current = fingerprint(args.csv)
    meta = {"status": "exploratory", **current, "stream_rows": int(len(stream))}
    for seed in args.seeds:
        target = root / f"seed-{seed}.json"
        bundle, _ = load_detector_bundle(bundle_dir(seed), load_model=False)
        if target.exists():
            stale = stale_fields(json.loads(target.read_text(encoding="utf-8")),
                                 {**current, "bundle_hashes": bundle.get("hashes")})
            if stale:
                raise SystemExit(f"{target} was produced under a different {', '.join(stale)}; "
                                 f"refusing to reuse it. Rerun into a new directory with --root.")
            print(f"skip seed {seed} (fingerprint matches)")
            continue
        start = perf_counter()
        frame = score_all(stream, train_benign, seed)
        episodes = attack_episodes(frame.loc[frame.is_test])
        out = {**meta, "seed": seed, "bundle": bundle_dir(seed),
               "bundle_hashes": bundle.get("hashes"),
               "common_rows": {"calibration": int((~frame.is_test).sum()), "test": int(frame.is_test.sum())},
               "population": population(frame), "configs": {}, "blocks": {}}
        for column in CONFIGS:
            out["configs"][column], out["blocks"][column] = evaluate(frame, column, episodes)
        out["seconds"] = perf_counter() - start
        root.mkdir(parents=True, exist_ok=True)
        target.write_text(json.dumps(out, allow_nan=False), encoding="utf-8")
        print(f"seed {seed}: {out['seconds']:.0f}s", flush=True)


def cmd_cost(args):
    """Time and peak memory for one configuration, in its own process (Linux/WSL)."""
    import resource
    train_benign, stream = load_stream(args.csv)
    base_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    bundle, model = load_detector_bundle(bundle_dir(args.seed))
    start = perf_counter()
    if args.config == "full":
        raw_scores(stream, DetectorRuntime(bundle, model))
    elif args.config == "without_transformer":
        raw_scores(stream, DetectorRuntime(behavior_bundle(bundle, 0.0), None))
    elif args.config in ("multi_timescale", "isolation_forest"):
        mt_train = multi_timescale_features(train_benign)
        mt = multi_timescale_features(stream)
        if args.config == "multi_timescale":
            b = fit_window_baselines(mt_train, train_benign.sort_index()["entity_id"].to_numpy())
            combo_score(robust_window_z(mt, stream["entity_id"].to_numpy(), b))
        else:
            isolation_scores(fit_isolation_forest(mt_train, seed=args.seed), mt)
    else:
        raise SystemExit(f"cost is measured for full, without_transformer, multi_timescale and "
                         f"isolation_forest; without_nll and transformer_only share full's pipeline")
    seconds = perf_counter() - start
    peak_kb = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    root = Path(args.root)
    root.mkdir(parents=True, exist_ok=True)
    (root / f"cost-{args.config}.json").write_text(json.dumps({
        "config": args.config, "seed": args.seed, "rows": int(len(stream)), "seconds": seconds,
        "rows_per_second": len(stream) / seconds, "peak_rss_mb": peak_kb / 1024,
        "rss_after_data_load_mb": base_kb / 1024,
        "note": "includes fitting for the statistical baselines; full includes GPU NLL inference"}),
        encoding="utf-8")


def _finite(node):
    """NaN/inf (e.g. an SD from one seed) become null so the JSON stays standard."""
    if isinstance(node, dict):
        return {k: _finite(v) for k, v in node.items()}
    if isinstance(node, (list, tuple)):
        return [_finite(v) for v in node]
    if isinstance(node, (float, np.floating)):
        return float(node) if np.isfinite(node) else None
    return node


def _macro(attacks, caught):
    with np.errstate(invalid="ignore", divide="ignore"):
        return np.nanmean(np.where(attacks > 0, caught / attacks, np.nan), axis=-1)


class IncompatibleRuns(ValueError):
    pass


def validate_runs(named_runs: dict, expected_seeds, *, allow_legacy: bool = False) -> dict:
    """Refuse to pool seed files that do not describe the same experiment.

    named_runs maps file stem ("seed-42") to its parsed JSON. Returns the
    provenance record for the summary: which checks passed and, under
    allow_legacy, which could not be applied because the files predate them.
    """
    if not named_runs:
        raise IncompatibleRuns("no seed files to aggregate")
    problems, skipped = [], []
    seeds = [r.get("seed") for r in named_runs.values()]
    for stem, run in named_runs.items():
        if stem != f"seed-{run.get('seed')}":
            problems.append(f"{stem} records seed {run.get('seed')}")
    if len(set(seeds)) != len(seeds):
        problems.append(f"duplicate seeds {sorted(seeds)}")
    if sorted(set(seeds)) != sorted(set(expected_seeds)):
        problems.append(f"seed set {sorted(set(seeds))} != expected {sorted(set(expected_seeds))}")

    def same(label, get, *, legacy_ok=False):
        values = {stem: get(run) for stem, run in named_runs.items()}
        present = {k: v for k, v in values.items() if v is not None}
        if len(present) < len(values):
            if legacy_ok and allow_legacy and not present:
                skipped.append(label)
                return
            missing = sorted(set(values) - set(present))
            problems.append(f"{label} not recorded in {missing}")
            return
        distinct = {json.dumps(v, sort_keys=True) for v in present.values()}
        if len(distinct) > 1:
            problems.append(f"{label} differs across runs: {present}")

    same("protocol_sha256", lambda r: r.get("protocol_sha256"))
    same("source_sha256", lambda r: r.get("source_sha256"))
    same("stream_rows", lambda r: r.get("stream_rows"))
    same("common_rows", lambda r: r.get("common_rows"))
    same("evaluation_config", lambda r: r.get("evaluation_config"), legacy_ok=True)
    same("test_event_id_sha256", lambda r: (r.get("population") or {}).get("test_event_id_sha256"),
         legacy_ok=True)
    same("calibration_event_id_sha256",
         lambda r: (r.get("population") or {}).get("calibration_event_id_sha256"), legacy_ok=True)
    for run in named_runs.values():
        missing = set(CONFIGS) - set(run.get("configs", {})) | set(CONFIGS) - set(run.get("blocks", {}))
        if missing:
            problems.append(f"seed {run.get('seed')} lacks configs {sorted(missing)}")
    if not problems:
        # Bootstrap pools hour blocks and family columns by position: they must align
        # across every run and configuration.
        same("hour blocks", lambda r: [r["blocks"][c]["hours"] for c in CONFIGS])
        same("attack families", lambda r: [r["blocks"][c]["families"] for c in CONFIGS])
        for run in named_runs.values():
            for c in CONFIGS:
                if run["blocks"][c]["hours"] != run["blocks"][REFERENCE]["hours"] or \
                        run["blocks"][c]["families"] != run["blocks"][REFERENCE]["families"]:
                    problems.append(f"seed {run['seed']} {c} blocks misaligned with {REFERENCE}")
    if problems:
        raise IncompatibleRuns("; ".join(problems))
    return {"validated": True, "seeds": sorted(seeds), "checks_not_applicable_legacy": skipped}


def cmd_aggregate(args):
    root = Path(args.root)
    named = {p.stem: json.loads(p.read_text(encoding="utf-8")) for p in sorted(root.glob("seed-*.json"))}
    try:
        provenance = validate_runs(named, args.seeds, allow_legacy=args.allow_legacy)
    except IncompatibleRuns as exc:
        raise SystemExit(f"refusing to aggregate {root}: {exc}")
    runs = [named[f"seed-{s}"] for s in sorted(args.seeds)]
    seeds = [r["seed"] for r in runs]

    def metric(run, config, path):
        node = run["configs"][config]
        for key in path:
            node = node[key]
        return node

    rows = {"frozen recall @1%": ("frozen", "0.01", "recall"),
            "frozen FPR @1%": ("frozen", "0.01", "fpr"),
            "frozen macro family recall @1% (primary)": PRIMARY}
    for t in TARGETS:
        rows[f"matched recall @{t:.1%}"] = ("matched", str(t), "recall")
    for t in TARGETS:
        rows[f"frozen recall @{t:.1%}"] = ("frozen", str(t), "recall")
        rows[f"frozen observed FPR @{t:.1%}"] = ("frozen", str(t), "fpr")
    rows["matched macro family recall @1%"] = ("matched", "0.01", "macro_family_recall")
    rows["ROC-AUC"] = ("roc_auc",)
    rows["PR-AUC"] = ("pr_auc",)
    for k in BUDGETS:
        rows[f"families caught @{k}/day"] = ("budgets_per_day", str(k), "families")
        rows[f"episodes caught @{k}/day"] = ("budgets_per_day", str(k), "episodes")
        rows[f"precision @{k}/day"] = ("budgets_per_day", str(k), "precision")

    n = len(runs)
    tcrit = float(stats.t.ppf(0.975, n - 1)) if n > 1 else float("nan")
    table = {}
    for name, path in rows.items():
        ref = np.array([metric(r, REFERENCE, path) for r in runs], float)
        table[name] = {}
        for config in CONFIGS:
            values = np.array([metric(r, config, path) for r in runs], float)
            diff = values - ref
            sd = diff.std(ddof=1) if n > 1 else float("nan")
            table[name][config] = {"mean": values.mean(), "sd": values.std(ddof=1) if n > 1 else None,
                                   "paired_diff_vs_reference": {
                                       "mean": diff.mean(), "sd": sd,
                                       "t95": [diff.mean() - tcrit * sd / np.sqrt(n),
                                               diff.mean() + tcrit * sd / np.sqrt(n)]}}

    per_family = {}
    for config in CONFIGS:
        fams = runs[0]["configs"][config]["frozen"]["0.01"]["per_family"]
        per_family[config] = {f: {"mean": float(np.mean([r["configs"][config]["frozen"]["0.01"]["per_family"][f]
                                                          for r in runs])),
                                  "sd": float(np.std([r["configs"][config]["frozen"]["0.01"]["per_family"][f]
                                                      for r in runs], ddof=1)) if n > 1 else None}
                              for f in fams}

    # Hour-block bootstrap of the primary endpoint's paired difference, seeds pooled.
    rng = np.random.default_rng(20261215)
    hours = len(runs[0]["blocks"][REFERENCE]["hours"])
    draws = rng.integers(0, hours, size=(args.resamples, hours))
    boot = {}
    for config in CONFIGS:
        diffs = np.zeros(args.resamples)
        for r in runs:
            b, c = r["blocks"][config], r["blocks"][REFERENCE]
            a1, k1 = np.array(b["attacks"]), np.array(b["caught"])
            a0, k0 = np.array(c["attacks"]), np.array(c["caught"])
            diffs += _macro(a1[draws].sum(1), k1[draws].sum(1)) - _macro(a0[draws].sum(1), k0[draws].sum(1))
        diffs /= len(runs)
        boot[config] = {"mean": float(diffs.mean()), "p2.5": float(np.percentile(diffs, 2.5)),
                        "p97.5": float(np.percentile(diffs, 97.5))}

    costs = {p.stem.removeprefix("cost-"): json.loads(p.read_text()) for p in root.glob("cost-*.json")}
    provenance["protocol_matches_current"] = runs[0]["protocol_sha256"] == sha256_file("EVALUATION_PROTOCOL.md")
    summary = {"status": "exploratory", "seeds": seeds, "reference": REFERENCE,
               "context_policy": CARRIED_CONTEXT, "provenance": provenance,
               "primary_endpoint": "/".join(PRIMARY),
               "protocol_sha256": runs[0]["protocol_sha256"],
               "common_rows": runs[0]["common_rows"],
               "seed_dependent": {c: bool(np.ptp([metric(r, c, PRIMARY) for r in runs]) > 0) for c in CONFIGS},
               "metrics": table, "per_family_frozen_1pct": per_family,
               "hour_block_bootstrap_primary": {"resamples": args.resamples, "hours": hours, **{"diffs": boot}},
               "cost": costs}
    out = Path(args.out) if args.out else root / "summary.json"
    out.write_text(json.dumps(_finite(summary), indent=2, allow_nan=False), encoding="utf-8")
    print(json.dumps({k: summary[k] for k in ("seeds", "seed_dependent", "hour_block_bootstrap_primary")}, indent=1))


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/cicids_clean.csv")
    parser.add_argument("--root", default=str(ROOT),
                        help="run directory; use a new one for a clean rebuild (history is never overwritten)")
    sub = parser.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("score")
    s.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46])
    c = sub.add_parser("cost")
    c.add_argument("--config", required=True)
    c.add_argument("--seed", type=int, default=42)
    a = sub.add_parser("aggregate")
    a.add_argument("--resamples", type=int, default=2000)
    a.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44, 45, 46],
                   help="the complete seed set the summary must contain")
    a.add_argument("--allow-legacy", action="store_true",
                   help="accept seed files written before fingerprints and event-ID digests existed")
    a.add_argument("--out", help="summary path (default <root>/summary.json)")
    args = parser.parse_args()
    {"score": cmd_score, "cost": cmd_cost, "aggregate": cmd_aggregate}[args.cmd](args)


if __name__ == "__main__":
    main()
