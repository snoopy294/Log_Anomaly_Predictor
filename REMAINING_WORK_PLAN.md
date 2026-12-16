# Remaining work plan

Follow-up to the technical review of `5ce779c8`. Commit `eb3d86ac` fixed the verified code
defects: D1–D5, R1, R5 and the code part of R4. `f436174e` added the follow-up tooling and
`362ec558` re-baselined every published result. This plan covers what remains.

> **Dec 16, 2026 — closed for the portfolio release.** After the external audit of
> `audit/current-progress`, the scope was cut to four final packages: provenance, evaluation
> context (M4), operational verification, and documentation. All four are done (see the progress
> log). Everything still open below is **deferred research, not a release blocker**: Phase E
> confirmatory evaluation (and with it the formal Transformer decision), E1 retraining, new
> Transformer architectures or fusion strategies, Phase F adaptation experiments, distributed
> serving, checkpoint optimization, additional datasets, and dashboard features. This file is
> kept as the record of how the work was planned. It is not a plan for further work.

Ground rules for everything below:

- Keep the chronological CICIDS split (train July 3, calibrate and select July 4, test
  July 5–7) and every existing leakage protection.
- **Every CICIDS July 5–7 result is exploratory.** Those labels have been looked at many
  times. Only Phase E, on untouched data, produces confirmatory results.
- No threshold, feature or model choice uses target test labels. That includes UNSW labels.
- The Transformer is not dropped on the strength of one favourable ablation. Phase D settles
  it with the criteria in `EVALUATION_PROTOCOL.md`, written before the confirmatory run.
- Alert suppression stays off until attack-level retention is evaluated (Phase H).
- Do not push, publish a release, or overwrite the released v1.0.0 model without asking.

## Status

| Finding | State | Notes |
|---|---|---|
| D1–D5, R1, R4 (code), R5 | Fixed in `eb3d86ac` | — |
| Published results | Re-baselined in `362ec558` | `make rebaseline` regenerates them. The bundles differ from v1.0.0 because the R1 fix changed the training rows. |
| M1 event order and availability | Code done, study open | UNSW replays by flow end. Tie shuffling moves a flow's score percentile by 13 points on average. See Phase C. |
| M2 transfer to a new site | Open | Re-baselined zero-shot result: 0.29% recall at 4.83% FPR, ROC-AUC 0.74. See Phase F. |
| M3 test set consulted in earlier decisions | Open | Needs untouched data. See Phase E. |
| M4 coverage and denominators | **Resolved Dec 16** | Ledger in `research.coverage`. Fresh vs carried context compared by exact event ID: carried adds 37,094 rows, all benign, and shared rows score identically. Carried is canonical (protocol Amendment 1). Historical tables are labelled by context. |
| M5 NLL feature adds cost and hurts the ablation | Exploratory, 5 seeds | Behavior-only is the preferred engineering candidate. The formal decision is deferred to Phase E. |
| R2 dependencies and release provenance | Verified | Clean-env lockfile install passed (Dec 15). CI's `released-artifact` job installs the lockfile, runs the digest probe, and fails if the real-model test skips. |
| R3 process-local state | Verified for one process; limits documented | Restart and chunk replay are exact on real data. SQLite checkpoint cost, one-process serving and in-process-only benchmarks are documented in the README. |
| E1 positional embeddings not trainable | Folded into Phase C | Checked as part of the positional-encoding question. |
| Small items | Done except the browser check | The dashboard is served and exercised over real HTTP (`scripts/demo_ingest.py`). Rendering in a real browser is unchecked because no browser tooling was available. |
| Experimental provenance | Done Dec 16 | `ablate_transformer.py` fingerprints and validates runs. `rebaseline.sh` refuses stale resumes (`scripts/input_stamp.py`). |

## Phases

### A. Re-baseline: done
`make rebaseline` retrains seeds 42–44 and regenerates every published number,
`outputs/benchmark_summary.json` and the README tables, in about 1 hour on a GPU. Under WSL,
activate the `tf` conda env first or TensorFlow silently uses the CPU. Remaining: the dashboard
browser check, now under Phase H.

### B. Coverage ledger (M4): done
`research.coverage` marks every row as scored, warming up, invalid or dropped, and reports
all-row, eligible-row and attack-episode metrics. Every later phase reports all three.

### P. Evaluation protocol: next, a prerequisite for D and E
The old criterion in `scripts/review_policy.md` (recall among the top 1% of flows) cannot
tell scores apart. Attacks are 29% of test rows, so no score can exceed 3.18% recall in that
budget. Replace it before any further comparison.
- Write `EVALUATION_PROTOCOL.md`. It fixes the metrics, the matched-FPR procedure, the analyst
  alert budgets, the statistics, and the Transformer retention rule.
- Metrics: recall at FPR targets of 0.1%, 0.5%, 1%, 3% and 5%. Precision at fixed alerts per
  day. PR-AUC, ROC-AUC, macro and per-family recall, scoring throughput, and peak memory.
- Each FPR target is reported two ways:
  - **frozen:** the threshold is set on July 4 benign traffic and applied unchanged. This is
    what a deployment would see.
  - **matched:** the threshold is set on the test benign rows so that every score runs at
    exactly the same FPR. This compares ranking quality only, so it is diagnostic and never
    used for selection.
- Label every result exploratory or confirmatory.
- **Done when:** the protocol is committed before Phase D's exploratory run and before Phase E.

### C. Event order robustness (M1, E1). Depends on B.
- Already done: UNSW start, end, available-at and `flow_id` fields, and the tie-shuffle report.
- Compare four ordering strategies:
  - **deterministic tie-break:** by `flow_id`, then by a hash
  - **randomized ties:** at least 5 shuffles
  - **timestamp aggregation:** treat each entity's same-second or same-minute flows as a single
    multiset event
  - **order-invariant scoring:** the behavior features only, with sequence position ignored
- For each strategy, measure score stability (rank correlation and percentile shift across
  shuffles) and detection metrics under the Phase P protocol.
- Positional encoding: does the model rely on the arbitrary order of tied events?
  - Compare NLL under tie shuffles against NLL under shuffles of untied events.
  - Train one variant without positional embeddings.
  - Check that `pos_emb` gets a nonzero gradient. This is E1.
- **Done when:** a report gives the score and metric variance attributable to tie order for
  each strategy, and a default strategy is chosen on July 4 data only.

### D. Transformer ablation (M5). Depends on P.
- Configurations, all on the same rows:
  1. **full:** `combo_score`, the 7 behavior features plus NLL
  2. **without NLL:** the full pipeline with the NLL term removed (the model still runs)
  3. **without Transformer:** the behavior-only bundle, with no model call
  4. **Transformer only:** the per-entity NLL z-score
  5. **standalone statistical baselines:** the multi-timescale robust z-score and an
     isolation forest, both fitted on July 3 benign rows
- 2 and 3 must give identical scores, because the Transformer reaches the score only through
  NLL. Check that, and report their cost difference.
- At least 5 seeds (42–46). Report mean ± SD, and seed-paired differences against "without
  Transformer" with a t interval. Add a block bootstrap over test hours, because day-to-day
  variation is larger than seed variation.
- Exploratory on July 5–7. The keep/drop decision uses Phase E data and the rule in
  `EVALUATION_PROTOCOL.md`. If the Transformer is kept, finish E1 (trainable positional
  embeddings, with a nonzero gradient).
- **Done when:** the exploratory 5-seed report exists and the confirmatory decision is
  recorded after Phase E.

### E. Fresh evaluation (M3). Depends on P, C, D and new capture data.
- Before seeing any results, freeze the input hashes, the candidate list, the protocol and the
  row populations, and write a timestamped manifest.
- Evaluate once on a later, untouched period. Include a threshold-only recalibration test.
- **Done when:** the manifest and one final evaluation exist, with test labels unseen until then.

### F. Cross-dataset generalization (M2). Depends on P. The diagnosis can start now.
- Diagnose the zero-shot failure without UNSW labels wherever possible:
  - feature compatibility, preprocessing and normalization
  - categorical and port mappings and unseen values
  - which entities fall back to global baselines, and how often the `OTHER` peer bucket is used
  - score distributions, per feature, for CICIDS benign against UNSW
- Find which features depend on the environment, for example per-entity baselines that do not
  exist on a new network.
- Run three separate experiments:
  1. **zero-shot:** the frozen bundle
  2. **benign-only recalibration:** the threshold, and optionally the baselines, refitted on
     an early UNSW window chosen by time
  3. **domain adaptation:** a local baseline refit, or fine-tuning on unlabeled early UNSW
     traffic
- UNSW labels are used only for the final scoring of a frozen configuration.
- **Done when:** the minimum local fitting a new site needs is measured, and the cause of the
  zero-shot failure is documented.

### G. Release hygiene (R2). Code done; verification open.
- Install `requirements.lock` in a clean environment and run the tests.
- Run `scripts/release_probe.py`: check the digest, check that a mismatch is refused, and
  check that it refuses to replace a different local model.
- Let the CI job run on the first push.
- Audit dependency advisories and record a decision for each.
- **Done when:** a clean install passes the fixed real-model probe, locally and in CI.

### H. Operational readiness (R3). Depends on G; needed before any pilot.
- Dashboard browser check with the pinned scripts, once a browser tool is available.
- Saved state: score identity across a restart and across chunk boundaries on real CICIDS
  replay, not only synthetic data. Also concurrent writers on one SQLite file.
- Reproducible throughput and latency benchmarks: p50, p95 and p99 ingest-to-alert latency and
  peak memory at a fixed concurrency, with the hardware recorded.
- Suppression: evaluate attack-episode retention before considering any cooldown. It stays
  off until then.
- **Done when:** scores match across restarts and chunks on real data, and the load limits are
  published.

## Order

1. P (protocol), then D (exploratory 5-seed ablation). Seeds 45 and 46 are training.
2. C (ordering) and the F diagnosis, which need no new data.
3. G and H verification, in parallel where the tools exist.
4. E, then the D decision and F's adaptation experiments, once untouched data exists.

## Progress log

- **Dec 15:** A done (`362ec558`). B, C and D code run once on seed 42 (exploratory).
  Behavior-only matched or beat `combo_score` and was 16x faster. The pre-written top-1%
  criterion turned out to be uninformative, so Phase P replaces it.
- **Dec 15, later:** P done (`EVALUATION_PROTOCOL.md`, committed before results). Exploratory
  runs of D, C, the F diagnosis, G and H, written up in `RESEARCH_FINDINGS.md`:
  - **D:** with 5 seeds, the Transformer lowers macro family recall by 4.0 points (hour-block
    95% CI −5.3 to −2.5) and costs 18× the scoring time. On its own it catches Bot traffic, so
    the next candidate is an "either detector fires" combination. Add it to the Phase E
    candidate list before Phase E data is opened.
  - **C:** 96% of rows tie on entity and minute. Shuffling tie order costs 3–6 points. E1 is
    confirmed: `pos_emb` is not a trained weight.
  - **F diagnosis:** UNSW has 0% known hosts and destinations and saturated NLL. Next, run the
    three adaptation experiments with an early benign-only window.
  - **G:** the clean install, probe and tests pass, with no advisories. CI only runs on push.
  - **H:** restart and chunk replay is exact on real data. Serving runs at about 50 events/s with
    the model and about 2,700 without. Checkpoint I/O needs measuring on local Linux storage.
    Concurrent writers are untested. The browser check is still open.
- **Dec 16 (portfolio completion, final):**
  - **Provenance:** seed-file fingerprints (protocol, source, evaluation config, bundle hashes,
    scored event-ID digests), validated aggregation with an explicit legacy mode, isolated
    `--root` rebuilds, and an input stamp that stops `rebaseline.sh` from resuming on changed
    inputs. The published five-seed summary is reproduced exactly under `--allow-legacy`.
  - **M4:** `scripts/compare_context.py` verified by event ID that carried context adds 37,094
    benign rows and never changes a shared row's score. Protocol Amendment 1 makes carried
    canonical. Summary and README tables now carry context labels, and no published number
    changed.
  - **Operations:** the CI `released-artifact` job; the real-model test fails instead of skipping
    under `REQUIRE_RELEASED_MODEL=1`; `scripts/demo_ingest.py` checked end to end over HTTP; the
    serving limits are documented. The browser rendering check is still not done.
  - **Docs:** README, RESEARCH_FINDINGS and the protocol reconciled. The open items moved to
    deferred research.
