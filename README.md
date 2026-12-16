# Log Anomaly Predictor

[![tests](https://github.com/snoopy294/Log_Anomaly_Predictor/actions/workflows/tests.yml/badge.svg)](https://github.com/snoopy294/Log_Anomaly_Predictor/actions/workflows/tests.yml)

An unsupervised network-flow detector that scores each destination host's recent behavior
against benign-trained per-host baselines, with an optional Transformer next-event model as one
of the score's inputs. Offline evaluation and the Flask API consume the
same versioned detector bundle: vocabulary, destination buckets, byte bins, model,
entity/global NLL statistics, behavioral baselines, score definition, threshold, and
suppression policy are all hashed and loaded together.

**Project status (portfolio release).** The released v1.0.0 bundle scores with the Transformer
(`combo_score`). On every comparison run so far, **behavior-only scoring (the same score without
the Transformer's NLL term) is the preferred engineering candidate**: higher macro family recall,
lower false-positive rate, and about 16× cheaper offline scoring (50× in serving). That evidence is **exploratory**. The
test days' labels had already informed earlier decisions, so the formal Transformer-retention
decision in [`EVALUATION_PROTOCOL.md`](EVALUATION_PROTOCOL.md) has **not** been made. It needs an
untouched confirmatory period (deferred, see [Future research](#future-research)). The Transformer
code, the released model and all comparisons are kept. Details are in
[`RESEARCH_FINDINGS.md`](RESEARCH_FINDINGS.md).

```mermaid
flowchart TD
  raw["Raw flows<br/>CICIDS2017"] --> clean["cicids_to_clean.py · datasets.py<br/>timestamp, entity, event type, peer, bytes"]
  clean --> train["new.py<br/>Transformer next-event model<br/>trained on benign July 3"]
  train --> base["Per-entity NLL stats +<br/>behavioral window baselines"]
  base --> score["combo_score<br/>mean robust z of 7 window features + NLL"]
  score --> cal["Threshold at 1% FPR<br/>benign July 4 only"]
  cal --> bundle[("Hashed detector bundle")]
  bundle --> offline["Offline evaluation<br/>July 5–7 test, NLL ablation"]
  bundle --> api["backend.py Flask API<br/>+ frontend.html dashboard"]
```

## Benchmark protocol

- **CICIDS2017 development:** train and early-stop on benign July 3 traffic; calibrate
  on benign July 4 traffic; use July 4 attack labels only to select among the fixed
  candidate set. After selection, freeze preprocessing, score, threshold, and
  suppression and evaluate July 5–7 once.
- Candidate selection maximizes macro attack-family recall at validation FPR ≤ 1%,
  breaking ties by precision and then p95 latency. Per-candidate latency is not
  measured, so that last tie-break is currently inactive (recorded as `null`); the
  shipped model's batch-1 latency is measured separately and reported below.
  Seeds are fixed at 42, 43, and 44.
- **UNSW-NB15 zero-shot:** apply the frozen seed-42 CICIDS bundle and its threshold to the
  full time-bearing UNSW-NB15 release (2.54M flows) with no UNSW tuning. This is a
  transfer stress test, not a selection input. A UNSW-trained model is out of scope.

Results below come from bundles retrained by `scripts/rebaseline.sh` on code from `eb3d86ac` or later
(`outputs/runs/rebaseline/`). The R1 fix changed the July 3 training population, so these bundles
differ from the released v1.0.0 bundle in `models/detector_bundle` (threshold 4.31253 here, 4.20982
there). The released bundle's earlier figures were recall 95.6%, macro family recall 64.9%, test FPR 3.97%.

Large source datasets are ignored by Git; each run manifest records source SHA-256,
row and label counts, exact temporal boundaries, configuration, seed, and environment.

### How to read the numbers

| Distinction | Meaning here |
|---|---|
| **Three-seed primary benchmark vs five-seed ablation** | The results table below is `new.py`'s benchmark, retrained on seeds 42–44. The Transformer ablation in `RESEARCH_FINDINGS.md` scores seeds 42–46 with a different script. They are different experiments, so their numbers are not interchangeable |
| **Fresh vs carried context** | The detector needs 16 earlier events per host before it scores. *Fresh* (primary benchmark, `evaluate_behavior.py`, UNSW): test is sequenced on its own, so each host warms up again on July 5 and 1,725,664 test rows are scored. *Carried* (NLL and Transformer ablations): July 4 history carries into test, so 1,762,758 are scored. The extra 37,094 rows are all benign, verified by event ID. On the shared rows, behavioral scores match exactly on all 1,725,664; Transformer (full `combo_score`) scores were checked on a 40-host sample and agree within 1.5e-7 (float32 rounding), not verified row by row. So recall is unaffected, but test FPR is about 0.07 points lower under carried. Compare numbers only within one context. Carried is the canonical policy for new comparisons (protocol Amendment 1) |
| **Frozen vs matched FPR** | *Frozen*: threshold set on July 4 benign traffic and applied unchanged. Its observed test FPR (about 3.5%) is what a deployment would see. *Matched*: threshold chosen on test benign rows so every score runs at exactly the same FPR. It is a ranking diagnostic that peeks at test labels and never selects anything |
| **Behavior-only vs Transformer scoring** | `combo_score` = mean robust z of 7 behavioral window features **plus** the Transformer's NLL. Behavior-only drops the NLL term and skips the model call. The 7 shared features score identically |
| **Exploratory vs confirmatory** | Every number in this repository is exploratory. CICIDS July 5–7 and UNSW labels have already been examined. Confirmatory means one run on a period frozen before its labels are opened, and none exists yet |
| **Offline vs in-process serving throughput** | Offline batch scoring (vectorized, one process): about 428k rows/s behavior-only, about 24k full. In-process serving (Flask test client, one event per request, includes API work): about 2,700 events/s behavior-only, about 50 full. Neither is a networked HTTP load test |

## Results

<!-- RESULTS:START -->
All headline values use thresholds frozen on held-out benign calibration traffic. Context column: *fresh* = each split sequenced on its own, so entities restart their 16-event warm-up when test begins (new.py); *carried* = calibration history carries into test.

| Dataset / experiment | Seeds | Context | Recall | Macro family recall | Precision | F1 | Test FPR | Benign alerts / 10k | Batch-1 p95 latency (ms) |
|---|---:|---|---:|---:|---:|---:|---:|---:|---:|
| CICIDS2017 (cicids_days split) | 42, 43, 44 | fresh | 93.09 ± 0.76% | 63.46 ± 0.72% | 92.34 ± 0.07% | 92.71 ± 0.37% | 3.54 ± 0.05% | 354.18 ± 5.14 | 30.02 ± 5.35 |
| UNSW-NB15 zero-shot (frozen CICIDS seed 42) | frozen | fresh | 0.29% | 0.80% | 0.86% | 0.43% | 4.83% | 482.87 | n/a |

**Per-attack-family recall: CICIDS2017 (cicids_days split)** (frozen threshold; mean ± std over runs)

| Attack family | Test samples | Recall |
|---|---:|---:|
| DoS Hulk | 230,123 | 98.99 ± 0.11% |
| PortScan | 158,804 | 99.71 ± 0.01% |
| DDoS | 128,025 | 76.00 ± 2.78% |
| DoS GoldenEye | 10,293 | 95.30 ± 0.38% |
| DoS slowloris | 5,796 | 82.15 ± 6.12% |
| DoS Slowhttptest | 5,499 | 95.93 ± 0.08% |
| Bot | 1,952 | 0.05 ± 0.00% |
| Web Attack – Brute Force | 1,507 | 89.43 ± 0.51% |
| Web Attack – XSS | 652 | 87.63 ± 0.69% |
| Infiltration | 23 | 0.00 ± 0.00% |
| Web Attack – Sql Injection | 21 | 0.00 ± 0.00% |
| Heartbleed | 11 | 36.36 ± 0.00% |

**Per-attack-family recall: UNSW-NB15 zero-shot (frozen CICIDS seed 42)** (frozen threshold; single run)

| Attack family | Test samples | Recall |
|---|---:|---:|
| Generic | 215,470 | 0.02% |
| Exploits | 44,437 | 0.77% |
| Fuzzers | 24,245 | 1.38% |
| DoS | 16,339 | 0.72% |
| Reconnaissance | 13,952 | 0.57% |
| Analysis | 2,677 | 0.15% |
| Backdoor | 2,329 | 0.13% |
| Shellcode | 1,503 | 0.00% |
| Worms | 174 | 3.45% |

**Candidate selection** (CICIDS2017 July 4 development labels only; each threshold at 1% development FPR)

| Candidate | Macro family recall | Precision | Dev FPR |
|---|---:|---:|---:|
| transformer_nll | 0.03% | 0.11% | 1.00% |
| equal_weight_combined (selected) | 73.84% | 74.08% | 1.00% |
| multi_timescale | 3.42% | 12.78% | 1.00% |
| isolation_forest | 0.12% | 0.43% | 1.00% |

**Ablation** (seed 42 bundle; each score's threshold calibrated on July 4 benign traffic, applied unchanged to July 5–7; carried context: July 4 history carries into test, so 1,762,758 test rows are scored, a superset of the benchmark's fresh-context rows. Compare these rows with each other, not with the table above)

| Score | Recall | Macro family recall | Precision | Test FPR |
|---|---:|---:|---:|---:|
| combo_score | 94.16% | 64.46% | 92.26% | 3.51% |
| combo_without_nll | 96.50% | 67.30% | 93.68% | 2.89% |
| transformer_nll_z | 3.65% | 2.35% | 67.28% | 0.79% |

**Threshold drift** (seeds 42, 43, 44 bundles; mean ± std, `combo_score`; target FPR 1.00%; each day thresholded using earlier days only)

| Threshold policy | Labels used | 07-05 FPR | 07-06 FPR | 07-07 FPR | Max daily FPR | Mean daily recall | Mean daily macro family recall |
|---|---|---:|---:|---:|---:|---:|---:|
| frozen | yes | 1.17 ± 0.09% | 8.26 ± 0.05% | 0.58 ± 0.01% | 8.26 ± 0.05% | 91.34 ± 0.47% | 61.53 ± 0.69% |
| prev_day_benign | yes | 1.17 ± 0.09% | 7.16 ± 0.63% | 0.11 ± 0.01% | 7.16 ± 0.63% | 87.35 ± 0.48% | 58.81 ± 0.61% |
| prev_day_unlabeled | no | 0.06 ± 0.00% | 0.00 ± 0.00% | 0.06 ± 0.00% | 0.06 ± 0.00% | 52.64 ± 0.79% | 34.22 ± 0.52% |

Diagnostic ROC-derived TPR values, when present in artifacts, are not frozen-threshold results.
<!-- RESULTS:END -->

The previous label-balanced split results were removed because labels influenced row
assignment. `scripts/render_results.py` is the only supported way to populate this
section, and it reads only `outputs/benchmark_summary.json`. Results should be
published even when they are lower than earlier experiments.

## Findings & limitations

- **Headline recall is dominated by volumetric attacks.** DoS, DDoS, and PortScan make up
  most attack rows on July 5–7 and are caught almost entirely. Low-and-slow families
  (Bot, Infiltration, SQL injection) are close to undetected. The macro family recall column
  weights every family equally and is the fairer single number. See the per-family table.
- **The Transformer is not doing the detecting.** Its per-entity NLL z-score alone reaches
  3.7% test recall at its frozen 1%-FPR threshold (ROC-AUC ≈ 0.71), and 0.03% macro family
  recall on the development day. Detection comes from `combo_score`, a mean of robust z-scores
  over seven behavioral window features plus NLL as an eighth. The ablation table shows what
  removing the NLL feature does.
- **The NLL feature hurts:** removing it raises macro family recall from 64.46% to 67.30%, raises recall from
  94.16% to 96.50%, and lowers test FPR from 3.51% to 2.89% (seed 42, carried context; the five-seed
  ablation in `RESEARCH_FINDINGS.md` agrees: −4.0 points of macro family recall, bootstrap 95% interval
  −5.3 to −2.5).
- **A behavior-only scorer does better, about 16x faster** (`scripts/evaluate_behavior.py`,
  seed 42, fresh context, exploratory). Dropping the model call and recalibrating on July 4 benign traffic
  (threshold 3.888) gives 96.50% recall at 2.91% test FPR, against 94.16% at 3.58% for
  `combo_score` on the same 1,725,664 rows, and catches 16 of 29 attack episodes against 14. Scoring July 5–7 takes 4.6 s
  against 75.5 s. This makes behavior-only the preferred engineering candidate. It is not a
  release decision: these July 5–7 labels were seen before. The older top-1% criterion in
  `scripts/review_policy.md` is superseded by `EVALUATION_PROTOCOL.md`, because attacks are 29% of
  test rows and no score can recall more than 3.18% of them in the top 1%.
- **Coverage.** The same script accounts for every row as scored, warming up, invalid or dropped.
  Under fresh context, 126,922 July 5–7 rows (126,905 benign) are still warming up and unscored
  (89,828 under carried context, including 4 Bot and 13 Infiltration rows), so all-row FPR (2.6%) is lower than
  eligible-row FPR (2.9%). Rows sharing a timestamp have no defined order: shuffling ties moves a
  flow's score percentile by 13 points on average (95th percentile 36), and changes which rows are
  eligible for 4,435 of them.
- **The 1% FPR target does not hold on later days, and the miss is mostly one day.**
  Thresholds are calibrated on July 4 benign traffic; across July 5–7 the observed FPR is
  about 3.5%. Split by day (threshold-drift table, mean of three seeds), July 5 and 7 land
  near target (1.2%, 0.6%) and July 6 reaches 8.3%, where precision drops to about 5%. Nightly
  recalibration does not fix it: retuning on the previous day's benign rows still gives 7.2% on
  July 6, because July 6 does not look like July 5. Label-free retuning on all of the previous
  day's traffic holds FPR under 0.1%, but attack-heavy days push the threshold up and mean daily
  recall falls from 91% to 53% (0% on July 6). Every seed shows the same pattern. The frozen
  threshold's largest per-day standard deviation is 0.09 points; the largest overall is 0.63
  points (previous-day benign retuning on July 6). A fixed false-positive budget needs either a
  calibration window longer than one day or a per-entity baseline that adapts. A
  previous-day quantile is not enough.
  - **Most of the July 6 excess appears to be mislabeled attack traffic, not benign drift.**
    `scripts/explain_false_positives.py` (seed 42) attributes 91.6% of July 6's 35,527 benign
    alerts to a single source, 192.168.10.8, the host compromised in the Infiltration attack.
    Without that source, July 6's FPR is 0.88%, under target. The alerts land on internal hosts
    (192.168.10.{5,14,15,50,9,16}) in the 3 PM hour, the Infiltration window (FPR 25.9% in that
    hour), driven by NLL and `dst_top_share`. This looks like the infected host's internal port
    scan: .8 sends most of these hosts nothing for the rest of the day (192.168.10.50 gets 19–82
    flows an hour), then 3,900–10,100 flows each in that hour. Only 36 rows in the whole dataset are
    labeled Infiltration. CICIDS2017 is known to label
    much of that phase BENIGN (Engelen et al., 2021, *Troubleshooting an Intrusion Detection
    Dataset: the CICIDS2017 Case Study*). The published metrics keep the dataset's labels as they
    are, so July 6's FPR is probably overstated and its precision understated. July 5 and 7 show
    ordinary concentration instead: 192.168.10.5 is the top destination on both days, with 55%
    and 20% of the day's benign alerts. Cold-start destinations (no per-entity baseline) account
    for under 2% of benign alerts on either day.
- **Fixed data bug: afternoon timestamps were out of order.** CICIDS2017 writes a 12-hour
  clock with no AM/PM marker. Earlier versions of `cicids_to_clean.py` and
  `cicids_into_clean.R` parsed it as-is, so afternoon flows (the capture runs from about 8 AM
  to 5 PM) landed at 01:00–07:59 and sorted before the same day's morning flows. Both
  converters now shift parsed hours 1–7 by +12h, which is covered by a test. Day membership did
  not change, so the split is the same, but within-day order did. Every result in this README
  has been rerun on the corrected data.
- **Selection order.** The development-only candidate selection was run after the 3-seed test
  results were first published. It independently chose the same score (`equal_weight_combined`
  is the bundle's `combo_score`) at the same threshold (4.31253 for the rebaselined seed 42), so the published
  test numbers are the selected candidate's. The pre-registered order (select, then test) was
  not followed, though, and the selection was run on seed 42 only.
- **The detector does not transfer to another network.** On UNSW-NB15, the frozen seed-42
  bundle catches 0.29% of attacks (0.80% macro family recall) while flagging 4.83% of benign
  flows, so precision is 0.86%. UNSW flows are now ordered by when their bytes are known
  (flow end, `Ltime`), not flow start. **Zero unknown tokens is not zero unfamiliarity:** every UNSW
  event maps to an in-vocabulary token (unknown-token rate 0%), but only because unseen peers
  collapse to `DST=OTHER`. No UNSW host has its own baseline and no UNSW peer is a known destination
  (0% of rows on both, `RESEARCH_FINDINGS.md` §3). The NLL term saturates, so scores bunch in a narrow band.
  They still rank somewhat (ROC-AUC 0.74), but a threshold calibrated on CICIDS benign traffic
  means nothing on a different network's baseline. The CICIDS results above describe a detector calibrated on its own network, and any
  new deployment needs its own benign calibration window at least.
- **Alert suppression is off.** On the July 4 development day, a 300-second per-entity cooldown
  removes 97% of alerts (14,277 → 412 for seed 42) but keeps only 0.2% recall, because most
  attacks arrive as dense bursts on one entity. It is disabled by default in all three seeds.
  That on/off decision was made on test-split labels in the released run. `new.py` now makes it
  on the validation split only (`select_suppression_policy`), freezes it into the bundle, and
  reports frozen-test metrics for both the raw threshold and the deployed policy under
  `metrics_summary.json` → `suppression.frozen_test`. The released bundle ships with suppression
  off, so its deployed policy equals the raw threshold and the published numbers describe it.
  Earlier versions of this README quoted a 99.97% reduction; that run decoded pandas 3
  microsecond timestamps as nanoseconds, so the cooldown effectively spanned days.
- **The Transformer's positional embedding was never trained.** `pos_emb` is evaluated once at
  model build time on a constant `tf.range`, so it is a fixed random offset, not a learned weight
  (confirmed by inspecting the saved model). The Transformer therefore behaves close to "last event
  plus a bag of context". Every Transformer result here describes that model. A corrected model has
  not been trained (deferred).
- **Results depend on the order of same-minute events.** CICIDS timestamps have one-minute
  resolution and 96% of rows share their host and minute with others. Shuffling tied events costs
  3.4 (behavior-only) to 6.3 (full) points of macro family recall (`RESEARCH_FINDINGS.md` §2).
- **Testbed data.** CICIDS2017 and UNSW-NB15 are generated lab traffic. These numbers are not a
  claim about production performance.

## Run the dashboard

The trained model (`model.keras`, 28 MB) is not committed. `scripts/release_probe.py` downloads
v1.0.0 from the GitHub Release, checks its pinned SHA-256, and refuses to overwrite a different local
model. The bundle checks the model's SHA-256 again at startup.

```bash
python -m pip install -r requirements.lock      # exact versions CI installs
python scripts/release_probe.py                 # verified download into models/detector_bundle/
python backend.py                               # or: make serve; open the Dashboard URL it prints
```

### Demonstration (about 10 minutes, no GPU or dataset needed)

1. Install and fetch the model as above, then run `python -m pytest tests -q`. The real-model
   test loads and scores the released bundle.
2. Start `python backend.py` and open the dashboard.
3. In a second terminal: `python scripts/demo_ingest.py --url http://127.0.0.1:5000 --pattern scan`
   (or `flood`, `bytes`). One synthetic host sends 40 varied normal events. The first 16 return
   `warming_up` and the rest are scored below the threshold. Then comes 40 events of the chosen
   attack pattern. Alerts appear in the dashboard within about ten events, and the script prints
   the first `alert_id`. Without `--url` it runs in-process and needs no server.
4. `POST /api/explain` with `{"alert_id": 1}` decomposes that alert's score into its features.
   For `scan` the top features are `tok_top_share`, `repeat_last` and `dst_uniq`.
5. Walk through the results table, the "How to read the numbers" table, and `RESEARCH_FINDINGS.md`
   §1 (Transformer ablation) for the main finding: the simpler score wins on this data.

Verified in a real browser (Playwright 1.66 driving headless Chrome, 2026-12-16) against
`python backend.py` with the released bundle, while `demo_ingest.py --url ... --pattern scan` ran:
(1) the page renders and shows "Connected" with no console or page errors and no failed requests
(the only 404 is the browser's automatic `/favicon.ico` request, since the page has no favicon);
(2) on its 5-second poll the "Events per hour" chart and the stat cards update (Events Ingested
0 → 80, Alerts Raised 31); (3) alerts appear in the alert table, which shows the latest 15;
(4) **Explain** opens the alert's dialog with 8 feature bars (`tok_top_share` largest) and the
16-event context view, and the dialog closes cleanly. This was a one-off manual check. Playwright is
not a project dependency, and the check does not run in CI.

`requirements.txt` pins TensorFlow 2.21.0 / Keras 3.15.1, the versions the released
`model.keras` was saved with. Keras reads archives from its own or older versions only, so the
loader refuses an older installed Keras with a message naming both versions instead of failing
deep inside deserialization. `tests/test_runtime_artifacts.py` loads and scores the real bundle
whenever `model.keras` is present.

**One process owns the live state.** Each entity's context, its suppression cooldown, the alert
list, counters and timeline live in the server process; per-entity locks make
score-then-append atomic under threads. Run one process (`python backend.py`, or
`gunicorn -w 1 --threads 8 wsgi:app`; `wsgi.py` loads the bundle at import, while `backend:app`
alone would serve without a detector). `/api/health` is liveness; `/api/ready` returns 503 until a
detector is loaded. Multiple worker processes would split an entity's
events between them and break causal scoring; to scale out, shard entities across independent
instances. `BACKEND_MAX_ENTITIES` (default 50 000) bounds memory by evicting the least recently
seen idle entity, which then warms up again.

**Serving limitations (measured, not fixed).**
- *One process.* All live state is in memory in one process, and there is no horizontal scaling
  or multi-worker sharing.
- *SQLite checkpointing is the bottleneck.* Saving serving state commits to SQLite on every event:
  5–7 ms per event on native Windows, about 19 ms on WSL's `/mnt/c`. Behavior-only throughput falls
  from about 2,700 to about 50–100 events/s with checkpointing on. Concurrent writers to one
  SQLite file were not tested, and batched commits were not implemented.
- *In-process measurement.* `scripts/serve_benchmark.py` drives the Flask app in the same process
  (no sockets, no real HTTP server, no network clients) for 5,000 events. Long-run memory growth,
  gunicorn under load, and networked latency are unmeasured. Restart equivalence
  (`scripts/check_restart.py`) was verified for one process only.

## Reproduce

Install dependencies and run the deterministic fixture suite:

```bash
python -m pip install -r requirements.txt
python -m pytest tests -q
```

Run the CICIDS protocol for each reference seed (large dataset and GPU required):

```bash
python new.py --train_csv data/cicids_clean.csv --train_format clean \
  --seq_len 16 --step 1 --min_events_per_entity 10 --split_mode cicids_days \
  --dst_top_n 200 --bytes_num_buckets 8 --epochs 20 \
  --train_only_label BENIGN --alert_score combo_score --target_fpr 0.01 --plot \
  --seed 42 --out_dir outputs/runs/cicids2017/seed-42 \
  --bundle_dir models/detector_bundle \
  --best_model_path models/log_transformer.keras \
  --history_csv outputs/runs/cicids2017/seed-42/training_history.csv
```

For seeds 43 and 44, use `--seed 4x`, `--out_dir outputs/runs/cicids2017/seed-4x`,
`--bundle_dir outputs/runs/bundles/seed-4x` and
`--best_model_path outputs/runs/bundles/seed-4x/log_transformer.keras`.

Select the winning score variant on the CICIDS development split (July 4) using a
frozen bundle — this is the candidate-screening step referenced above, using
development labels only:

```bash
python scripts/select_candidate.py --csv data/cicids_clean.csv \
  --bundle models/detector_bundle \
  --out outputs/runs/candidate_selection/seed-42-rerun
```

Measure what the Transformer contributes by re-scoring development and test with the frozen
bundle, with and without its NLL feature:

```bash
python scripts/ablate_nll.py --csv data/cicids_clean.csv \
  --bundle models/detector_bundle --out outputs/runs/ablation/seed-42
```

Split the frozen-threshold error by test day and compare nightly recalibration policies:

```bash
python scripts/threshold_drift.py --csv data/cicids_clean.csv \
  --bundle models/detector_bundle --out outputs/runs/threshold_drift/seed-42
```

For seeds 43 and 44, rerun it with `--bundle outputs/runs/bundles/seed-4x` and
`--out outputs/runs/threshold_drift/seed-4x`.

Break each test day's false positives down by entity, cold-start status, top feature, hour,
and source peer:

```bash
python scripts/explain_false_positives.py --csv data/cicids_clean.csv \
  --bundle models/detector_bundle --out outputs/runs/false_positives/seed-42
```

For the UNSW-NB15 zero-shot test, download `UNSW-NB15_1.csv` … `UNSW-NB15_4.csv` and
`NUSW-NB15_features.csv` from the CSV folder linked on the
[UNSW-NB15 project page](https://research.unsw.edu.au/projects/unsw-nb15-dataset) (the host blocks
scripted downloads), put them in `data/raw_unsw/`, then assemble and score:

```bash
python scripts/assemble_unsw_full.py --raw_dir data/raw_unsw --out data/unsw_nb15_full.csv
python scripts/score_zero_shot_unsw.py --csv data/unsw_nb15_full.csv \
  --bundle models/detector_bundle --out outputs/runs/unsw_nb15_zero_shot/cicids-frozen
```

Under WSL, if TensorFlow logs "Cannot dlopen some GPU libraries" and falls back to the CPU,
add the pip-installed cuSOLVER to the library path:
`export LD_LIBRARY_PATH=$CONDA_PREFIX/lib/python3.11/site-packages/nvidia/cusolver/lib`.

Every published number is regenerated by one resumable command (about 1 hour on a GPU), which
runs everything below and then rewrites `outputs/benchmark_summary.json` and the results block:

```bash
make rebaseline REBASELINE_OUT=outputs/runs/rebaseline-YYYYMMDD
# under WSL: PYTHON=$CONDA_PREFIX/bin/python make rebaseline REBASELINE_OUT=...
```

The run stamps its output directory with hashes of the data and scoring code
(`scripts/input_stamp.py`). Resuming is allowed only while they match. After any change, the run
stops instead of reusing stale outputs. The published results were produced in
`outputs/runs/rebaseline/` before stamping existed, so new runs need a new `REBASELINE_OUT`.

Research scripts (exploratory, see `RESEARCH_FINDINGS.md`; all use carried context):

```bash
python scripts/ablate_transformer.py score --seeds 42 43 44 45 46 --root outputs/runs/research/<new-dir>
python scripts/ablate_transformer.py aggregate --root outputs/runs/research/<new-dir>
python scripts/compare_context.py      # M4: fresh vs carried scored event IDs
python scripts/order_robustness.py     # tie-order sensitivity
python scripts/diagnose_transfer.py    # why UNSW zero-shot fails (no UNSW labels used)
```

`aggregate` refuses seed files that disagree on protocol, data, configuration, scored event IDs,
hour blocks or attack families. `score` refuses to reuse a seed file made under a different
fingerprint. The published five-seed summary predates these fingerprints and is reproduced with
`aggregate --allow-legacy`.

To consolidate by hand instead (paths for the released-bundle runs):

```bash
python scripts/consolidate_benchmarks.py \
  --run "CICIDS2017 (cicids_days split)=outputs/runs/cicids2017/seed-42/metrics_summary.json" \
  --run "CICIDS2017 (cicids_days split)=outputs/runs/cicids2017/seed-43/metrics_summary.json" \
  --run "CICIDS2017 (cicids_days split)=outputs/runs/cicids2017/seed-44/metrics_summary.json" \
  --run "UNSW-NB15 zero-shot (frozen CICIDS seed 42)=outputs/runs/unsw_nb15_zero_shot/cicids-frozen/metrics.json" \
  --selection outputs/runs/candidate_selection/seed-42-rerun/candidate_selection.json \
  --ablation outputs/runs/ablation/seed-42/ablation.json \
  --drift outputs/runs/threshold_drift/seed-42/threshold_drift.json \
  --drift outputs/runs/threshold_drift/seed-43/threshold_drift.json \
  --drift outputs/runs/threshold_drift/seed-44/threshold_drift.json
```

Generate the README table only after consolidating complete
run outputs:

```bash
python scripts/render_results.py --summary outputs/benchmark_summary.json
```

## Repository layout

| Path | Role |
|---|---|
| `datasets.py` | UNSW adapter, CICIDS day contract, global label-blind splits, hashes |
| `benchmark.py` | fixed candidate screening, multi-timescale features, seed aggregation, manifests |
| `benchmark_metrics.py` | frozen operating point, per-family, suppression, and latency metrics |
| `preprocessing.py` | event schema `clean-v1`, validation, tokenization shared by training and serving |
| `detector_bundle.py` | hashed bundle serialization and shared stateful scoring runtime |
| `new.py` | model training, calibration, evaluation, and bundle export |
| `backend.py` | Flask API and dashboard backed by the shared detector runtime |
| `scripts/select_candidate.py` | runs `benchmark.py`'s candidate screening against a real development split |
| `scripts/ablate_nll.py` | frozen-bundle ablation: combo score with vs. without the Transformer NLL feature |
| `scripts/threshold_drift.py` | per-day FPR of the frozen threshold vs. nightly benign and label-free recalibration |
| `scripts/explain_false_positives.py` | per-day false-positive breakdown by entity, cold start, feature, hour, and peer |
| `scripts/evaluate_behavior.py` | behavior-only vs `combo_score` on identical rows, with the coverage ledger |
| `scripts/ablate_transformer.py` | five-seed Transformer ablation with provenance-checked aggregation |
| `scripts/compare_context.py` | exact scored-event-ID comparison of fresh vs carried context |
| `scripts/rebaseline.sh`, `scripts/input_stamp.py` | one-command regeneration with a stale-output guard |
| `scripts/release_probe.py` | digest-verified download of the released model |
| `scripts/serve_benchmark.py`, `scripts/check_restart.py` | in-process serving benchmark and restart equivalence |
| `scripts/consolidate_benchmarks.py` | builds `outputs/benchmark_summary.json` from run artifacts |
| `scripts/render_results.py` | the only writer of the README results block |
| `tests/` | deterministic split, adapter, metric, scoring, and parity fixtures |

## Future research

Deliberately out of scope for this release:

- **Phase E confirmatory evaluation.** One frozen run on untouched data, which decides Transformer
  retention under `EVALUATION_PROTOCOL.md` §5.
- Retraining with a trainable positional embedding (E1), new Transformer architectures, and other
  ways of combining it with the behavioral score (for example "either detector fires").
- Cross-dataset adaptation experiments (benign recalibration, local baseline refit on UNSW).
- Distributed serving, batched or alternative checkpoint storage, additional datasets, and
  dashboard features.

### API

Events follow schema `clean-v1` (`GET /api/schema` returns it with the loaded bundle's event
types, context length and threshold): `entity_id` is the host being modelled (CICIDS:
Destination IP), `dst_id` its peer (CICIDS: Source IP), `event_type` the protocol and
destination-port class, `bytes` a number ≥ 0, `timestamp` ISO-8601 (UTC if no offset).
`cicids_to_clean.py` is the canonical CICIDS converter (`new.py --train_format cicids` runs it
in-process); `cicids_into_clean.R` is an R port producing the same events.

- `POST /api/events/ingest` validates the whole event first: invalid → 400, no bundle → 503,
  and nothing is stored in either case. Otherwise `status` is `warming_up` (with
  `context_events` / `required_context`) or `scored` with the runtime result (`score`,
  `threshold`, `nll`, `nll_z`, `top_contributing_feature`, `feature_contributions`, …) and an
  `alert_id` when it alerts.
- `GET /api/alerts` (newest first) and `GET /api/stats` are read-only; counters are cumulative.
- `GET /api/timeline` returns complete UTC hour buckets of server receive time.
- `POST /api/explain` with `alert_id` decomposes that alert's exact score into its feature
  contributions and gives token saliency for its NLL term over the alert's stored context.
  With `entity_id` it explains the model's next-event prediction instead, labelled as such.

Only `/` (the dashboard) is served as a file. A present but corrupt, incompatible or
wrong-schema bundle causes startup to fail clearly instead of silently degrading events to
`UNK`. Training is offline only (`new.py`); `/api/train` explains that and returns 409.
