# Remaining work plan

Follow-up to the technical review of `5ce779c8`. Commit `eb3d86ac` fixed the verified code
defects: D1–D5, R1, R5 and the code part of R4. This plan covers what remains. Nothing here
is scheduled yet.

## Status

| Finding | State | Why it remains |
|---|---|---|
| D1–D5, R1, R4 (code), R5 | Fixed in `eb3d86ac` | — |
| Published results | **Stale** | `metrics_summary.json`, `benchmark_summary.json`, the README suppression figures and multiscale candidate screening predate the timestamp fix. |
| M1 event order and availability | Open | Minute-resolution timestamps leave order ambiguous. UNSW attaches bytes at flow start. |
| M2 transfer to a new site | Open | Frozen CICIDS → UNSW: 0.56% recall, 6.36% false-positive rate. |
| M3 test set consulted in earlier decisions | Open | Needs a fresh untouched evaluation period. |
| M4 coverage and denominators | Open | Warm-up excludes 126,922 test flows, and there is no ledger accounting for every row. |
| M5 NLL feature adds cost and hurts the ablation | Open | No deployable behavior-only bundle exists. |
| R2 dependencies and release provenance | Open | Dependencies aren't locked, and CI never loads the real model. |
| R3 process-local state | Open | A restart loses state, and multiple workers would split it. |
| E1 positional embeddings not trainable | Deferred | Decide after M5 settles whether the Transformer stays. |
| Small items | Open | Unused import in `new.py`. `entity` split mode chooses hosts using full history. Dashboard not yet checked in a browser with the pinned scripts. |

## Progress (Dec 15)

- **A. Re-baseline: done except the browser check.** `make rebaseline` retrains seeds 42–44 and
  regenerates every published result, `outputs/benchmark_summary.json` and the README tables, in
  about 1 hour on a GPU. README prose updated; suppression caveat replaced with rerun figures.
  The dashboard browser check is still open.
- **B, C, D: code written and run once (exploratory, seed 42).** `research.py` and
  `scripts/evaluate_behavior.py` produce the coverage ledger, the tie-shuffle sensitivity report
  and the behavior-only comparison (`outputs/runs/rebaseline/behavior/`). Behavior-only
  matched or beat `combo_score` and was 16x faster. The pre-written budget criterion cannot
  discriminate, though (attack prevalence 29% caps top-1% recall at 3.18%), so restate the
  criterion before phase E. UNSW now replays by flow end time.
- **G, H: code written, not yet exercised in CI or under load.** `requirements.lock`,
  `scripts/release_probe.py` and the CI changes, plus `checkpoints.py` (SQLite state and
  stable alert IDs).

## Phases

### A. Re-baseline (do first)
- Rerun seed-42 training, the 3-seed benchmarks, the NLL ablation, threshold drift, the
  false-positive analysis and the suppression study on code from `eb3d86ac` or later.
- Regenerate `outputs/` and the README tables, and remove the README suppression caveat.
- Fix the unused import and check the dashboard in a browser.
- **Effort:** 1–2 days, mostly compute.
- **Done when:** every published number can be regenerated from current code with `make`.
- **Note:** the R1 split fix changes the July 3 training population, so the retrained
  bundle will differ from the released one. Record both.

### B. Coverage ledger (M4). Depends on A.
- Mark every input row as scored, warming up, invalid or dropped.
- Report each metric three ways: all rows, eligible rows and attack episodes.
- **Effort:** 8–16 h.
- **Done when:** every partition adds up per attack family and host role, and warm-up
  exclusions appear in every report.

### C. Event time (M1). Depends on B.
- Store start, end and available-at times plus the raw flow ID and timestamp resolution.
- Score UNSW by when the bytes were known.
- Add a test that shuffles events sharing a timestamp and reports how much rankings move.
- **Effort:** 12–24 h.
- **Done when:** UNSW replays in export order, and a sensitivity report for tie order exists.

### D. Behavior-only scorer (M5, settles E1). Depends on A.
- Add a bundle variant that skips the model call.
- Check its features are identical to the current path's, minus NLL.
- Compare it with the current score at the same analyst workload, and measure the runtime saved.
- **Effort:** 10–18 h.
- **Done when:** the Transformer is kept or dropped against criteria written down before
  testing. If it is kept, do E1 (trainable positional embeddings, checked for a nonzero gradient).

### E. Fresh evaluation (M3). Depends on B, C, D and new capture data.
- Freeze input hashes, the candidate list, the policy and row populations before any results.
- Evaluate once on a later, untouched period, and add a threshold-only transfer test.
- **Effort:** 24–48 h plus data collection.
- **Done when:** a timestamped manifest and one final evaluation exist, with test labels
  unseen until then.

### F. Site transfer (M2). Depends on E.
- Compare three UNSW setups: frozen, threshold-only recalibration, and full local baseline refit.
- Log how often the global fallback and the OTHER peer bucket are used.
- **Effort:** 12–24 h.
- **Done when:** the minimum local fitting a new site needs is measured.

### G. Release hygiene (R2). Can run alongside A.
- Lock and audit the full tested dependency set.
- Fetch `model.keras` from a release with a trusted digest.
- Make the real-model test required in a release CI job.
- **Effort:** 8–16 h.
- **Done when:** a fresh install passes a fixed real-model probe in CI, and dependency
  advisories have recorded decisions.

### H. Durable serving (R3). Depends on G; needed before any pilot.
- Stable alert IDs, live state partitioned by entity with checkpoints, and replay in chunks
  that carries state across chunk boundaries.
- Measure p50/p95/p99 ingest-to-alert latency and peak memory at a fixed concurrency.
- **Effort:** 20–40 h.
- **Done when:** scores are identical across a restart and across chunk boundaries, and the
  load limits are published.

## Order

1. A, with G in parallel
2. B, then C, then D
3. E and F once new data is available
4. H before any pilot deployment
