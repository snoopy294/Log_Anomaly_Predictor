"""Phase H: serving state survives restarts and chunk boundaries on real CICIDS traffic.

Replays a slice of July 5 through the serving runtime twice and requires identical
results: once in one uninterrupted in-memory process, once through the SQLite
checkpoint store with a fresh runtime (a simulated restart) every --chunk events and
a one-entity memory cap, so every event reloads its context from disk. The 300 s
cooldown is switched on only here, to exercise the persisted cooldown state;
deployment keeps suppression off.

    python scripts/check_restart.py --bundle outputs/runs/rebaseline/bundles/seed-42
"""
import argparse
import json
from pathlib import Path
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from datasets import cicids_day_split
from detector_bundle import DetectorRuntime, load_detector_bundle
from new import load_and_adapt_events
from research import behavior_bundle

FIELDS = ("score", "is_anomaly", "raw_crossing", "suppressed", "top_contributing_feature", "nll")


def replay(bundle, model, events, *, store=None, chunk=None):
    out, runtime, start = [], None, perf_counter()
    for i, event in enumerate(events):
        if runtime is None or (chunk and i % chunk == 0):
            runtime = DetectorRuntime(bundle, model, checkpoint=store, max_entities=1 if store else None)
        r = runtime.score_event(event)
        out.append(None if r is None else {k: r.get(k) for k in FIELDS} | {"stable_id": r.get("stable_id")})
    return out, perf_counter() - start


def compare(a, b):
    mismatches = []
    for i, (x, y) in enumerate(zip(a, b)):
        if (x is None) != (y is None):
            mismatches.append(i)
        elif x is not None:
            for k in FIELDS:
                u, v = x[k], y[k]
                same = (u == v) if not isinstance(u, float) else bool(np.isclose(u, v, rtol=0, atol=1e-9))
                if not same:
                    mismatches.append(i)
                    break
    return mismatches


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--csv", default="data/cicids_clean.csv")
    parser.add_argument("--bundle", default="outputs/runs/rebaseline/bundles/seed-42")
    parser.add_argument("--entities", type=int, default=25, help="busiest July 5 destinations to replay")
    parser.add_argument("--behavior_rows", type=int, default=20000)
    parser.add_argument("--full_rows", type=int, default=2000)
    parser.add_argument("--chunk", type=int, default=250)
    parser.add_argument("--out", type=Path, default=Path("outputs/runs/research/restart_check"))
    args = parser.parse_args()

    _, _, test = cicids_day_split(load_and_adapt_events(args.csv, fmt="clean"))
    day = test.loc[test["timestamp"].dt.strftime("%Y-%m-%d") == "2017-07-05"]
    busiest = day["entity_id"].value_counts().index[:args.entities]
    stream = day.loc[day["entity_id"].isin(busiest)].sort_values("timestamp", kind="stable")
    source, model = load_detector_bundle(args.bundle)
    report = {"status": "exploratory", "bundle": args.bundle, "chunk": args.chunk,
              "entities": int(len(busiest)), "cooldown_seconds": 300, "runs": {}}
    for name, bundle, mdl, rows in (("behavior", behavior_bundle(source, source["threshold"]), None,
                                     args.behavior_rows),
                                    ("full", dict(source), model, args.full_rows)):
        bundle["score_definition"] = {**bundle["score_definition"], "dedup_seconds": 300}
        events = stream.head(rows).to_dict("records")
        memory, t_mem = replay(bundle, mdl, events)
        with tempfile.TemporaryDirectory() as tmp:
            stored, t_store = replay(bundle, mdl, events, store=str(Path(tmp) / "state.sqlite"),
                                     chunk=args.chunk)
        bad = compare(memory, stored)
        scored = [r for r in stored if r is not None]
        ids = [r["stable_id"] for r in scored if r["is_anomaly"]]
        report["runs"][name] = {
            "events": len(events), "scored": len(scored),
            "alerts": int(sum(r["is_anomaly"] for r in scored)),
            "suppressed": int(sum(r["suppressed"] for r in scored)),
            "restarts": -(-len(events) // args.chunk), "mismatches": len(bad), "first_mismatches": bad[:10],
            "stable_ids_unique": len(set(ids)) == len(ids),
            "seconds_in_memory": t_mem, "seconds_checkpointed": t_store,
            "checkpoint_overhead_ms_per_event": 1000 * (t_store - t_mem) / len(events)}
        print(name, report["runs"][name], flush=True)
    args.out.mkdir(parents=True, exist_ok=True)
    (args.out / "restart_check.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    if any(r["mismatches"] or not r["stable_ids_unique"] for r in report["runs"].values()):
        raise SystemExit("restart check FAILED")


if __name__ == "__main__":
    main()
