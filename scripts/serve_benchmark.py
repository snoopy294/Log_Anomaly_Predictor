"""Phase H: ingest-to-alert latency, throughput and peak memory of the serving API.

Drives backend.app in-process through Flask's test client (full request handling,
validation, scoring and alert bookkeeping; no network). Events are real CICIDS July 5
flows from the busiest destinations. Each worker thread owns a disjoint set of
entities and sends that set's events in time order, so per-entity causality holds
at any concurrency.

One process per configuration (memory is per process; Linux/WSL for ru_maxrss):
    python scripts/serve_benchmark.py run --bundle models/detector_bundle --concurrency 4
    python scripts/serve_benchmark.py all      # every configuration, each in a subprocess
"""
import argparse
import json
import os
from pathlib import Path
import platform
import subprocess
import sys
import threading
from time import perf_counter

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs/runs/research/serve_benchmark"
CONFIGS = [  # (name, bundle, checkpoint)
    ("full", "outputs/runs/rebaseline/bundles/seed-42", False),
    ("behavior", "outputs/runs/rebaseline/behavior", False),
    ("full+checkpoint", "outputs/runs/rebaseline/bundles/seed-42", True),
    ("behavior+checkpoint", "outputs/runs/rebaseline/behavior", True),
]
CONCURRENCY = (1, 4, 16)


def load_events(csv: str, entities: int, rows: int) -> list[dict]:
    import pandas as pd
    sys.path.insert(0, str(ROOT))
    from datasets import cicids_day_split
    from new import load_and_adapt_events
    _, _, test = cicids_day_split(load_and_adapt_events(csv, fmt="clean"))
    day = test.loc[test["timestamp"].dt.strftime("%Y-%m-%d") == "2017-07-05"]
    busiest = day["entity_id"].value_counts().index[:entities]
    picked = day.loc[day["entity_id"].isin(busiest)].sort_values("timestamp", kind="stable").head(rows)
    return [{"entity_id": str(r.entity_id), "event_type": str(r.event_type), "dst_id": str(r.dst_id),
             "bytes": float(r.bytes), "timestamp": r.timestamp.isoformat()} for r in picked.itertuples()]


def cmd_run(args):
    import resource
    events = load_events(args.csv, args.entities, args.rows)
    os.environ["DETECTOR_BUNDLE_PATH"] = args.bundle
    if args.checkpoint:
        path = OUT / f"state-{os.getpid()}.sqlite"
        path.parent.mkdir(parents=True, exist_ok=True)
        os.environ["DETECTOR_CHECKPOINT"] = str(path)
    rss_before = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss
    sys.path.insert(0, str(ROOT))
    import backend
    backend.load_model_and_config()
    client = backend.app.test_client()

    shards: dict[int, list] = {i: [] for i in range(args.concurrency)}
    owner = {}
    for e in events:
        shard = owner.setdefault(e["entity_id"], len(owner) % args.concurrency)
        shards[shard].append(e)
    latencies, statuses = [], []
    lock = threading.Lock()

    def worker(items):
        local, codes = [], []
        for e in items:
            start = perf_counter()
            r = client.post("/api/events/ingest", json=e)
            local.append((perf_counter() - start) * 1000)
            codes.append((r.status_code, (r.get_json() or {}).get("status")))
        with lock:
            latencies.extend(local)
            statuses.extend(codes)

    threads = [threading.Thread(target=worker, args=(shards[i],)) for i in range(args.concurrency)]
    start = perf_counter()
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    wall = perf_counter() - start
    lat = np.asarray(latencies)
    scored = np.asarray([s == "scored" for _, s in statuses])
    if any(code != 200 for code, _ in statuses):
        raise SystemExit(f"non-200 responses: {sorted(set(c for c, _ in statuses))}")
    gpu = []
    try:
        import tensorflow as tf
        gpu = [d.name for d in tf.config.list_physical_devices("GPU")]
    except Exception:
        pass
    result = {"name": args.name, "bundle": args.bundle, "checkpoint": bool(args.checkpoint),
              "concurrency": args.concurrency, "events": len(events), "entities": len(owner),
              "scored": int(scored.sum()), "wall_seconds": wall, "events_per_second": len(events) / wall,
              "latency_ms_all": {p: float(np.percentile(lat, int(p[1:]))) for p in ("p50", "p95", "p99")},
              "latency_ms_scored": {p: float(np.percentile(lat[scored], int(p[1:]))) for p in ("p50", "p95", "p99")},
              "peak_rss_mb": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024,
              "rss_before_app_mb": rss_before / 1024,
              "hardware": {"platform": platform.platform(), "cpus": os.cpu_count(), "gpu": gpu,
                           "python": platform.python_version()}}
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{args.name}-c{args.concurrency}.json").write_text(json.dumps(result, indent=2))
    print(json.dumps({k: result[k] for k in ("name", "concurrency", "events_per_second", "latency_ms_scored",
                                             "peak_rss_mb")}), flush=True)
    if args.checkpoint:
        for suffix in ("", "-wal", "-shm"):
            Path(str(os.environ["DETECTOR_CHECKPOINT"]) + suffix).unlink(missing_ok=True)


def cmd_all(args):
    for name, bundle, checkpoint in CONFIGS:
        for c in CONCURRENCY:
            cmd = [sys.executable, __file__, "run", "--name", name, "--bundle", bundle,
                   "--concurrency", str(c), "--rows", str(args.rows), "--entities", str(args.entities),
                   "--csv", args.csv] + (["--checkpoint"] if checkpoint else [])
            subprocess.run(cmd, check=True, cwd=ROOT)


def main():
    parser = argparse.ArgumentParser()
    sub = parser.add_subparsers(dest="cmd", required=True)
    for name in ("run", "all"):
        p = sub.add_parser(name)
        p.add_argument("--csv", default="data/cicids_clean.csv")
        p.add_argument("--rows", type=int, default=5000)
        p.add_argument("--entities", type=int, default=64)
        if name == "run":
            p.add_argument("--name", default="adhoc")
            p.add_argument("--bundle", default="models/detector_bundle")
            p.add_argument("--concurrency", type=int, default=1)
            p.add_argument("--checkpoint", action="store_true")
    args = parser.parse_args()
    {"run": cmd_run, "all": cmd_all}[args.cmd](args)


if __name__ == "__main__":
    main()
