# Research findings: Dec 15–16, 2026

**Everything here is exploratory** in the sense of `EVALUATION_PROTOCOL.md`. CICIDS July 5–7
and UNSW-NB15 labels have already been seen, so none of these results decides a release or the
Transformer question. They decide what to test, and how, on untouched data in Phase E.
Artifacts are under `outputs/runs/research/` (ignored by Git). Each JSON records the protocol
hash and its inputs.

**Context.** Sections 1 and 2 use *carried* context: July 4 and July 5–7 are one stream, so
1,762,758 test rows are scored. The README's three-seed results table uses *fresh* context
(1,725,664 rows). Section 6 shows the two differ only by 37,094 benign rows. Compare numbers
within one context only.

**Where this leaves the project.** Behavior-only scoring is the preferred engineering candidate
on this evidence. The protocol's formal retention decision (§5 of `EVALUATION_PROTOCOL.md`) is
**not** made. It needs the deferred Phase E confirmatory run.

## Summary

| Question | Exploratory answer | Confidence |
|---|---|---|
| Does the Transformer add detection value to `combo_score`? | No. It **lowers** macro family recall by 4.0 points (95% CI −5.3 to −2.5) and costs about 18× the scoring time. | High on this data. The confirmatory test is still needed. |
| Is the Transformer useless? | No. On its own it catches Bot traffic and episodes the combined score misses. Averaging it with seven other features is what hurts. | Medium. It is one family on one dataset. |
| Do results depend on the order of same-timestamp events? | **Yes, strongly.** 96% of rows share a minute-resolution timestamp with other rows of the same entity, and shuffling their order cuts macro family recall by 3–6 points. | High |
| Does the Transformer use event order? | Barely. Its positional embedding was never trained (E1 confirmed). Permuting everything but the last event moves NLL by only 0.16 nats. | High |
| Why does UNSW zero-shot fail? | The detector is tied to CICIDS IP addresses. On UNSW no entity has a baseline, no destination is known, and the Transformer is maximally surprised by every event. | High |
| Does saved serving state survive restarts? | Yes. Real-traffic replays with 80 restarts give identical scores, and alert IDs are unique. | High for one process. Concurrent writers are untested. |
| Do the locked dependencies install and pass on a clean machine? | Yes. All tests passed (243 at the time), the release model's digest is verified, and no known advisories affect the 61 packages. CI now repeats this in a dedicated job. | High |
| Do the primary benchmark and the ablations score the same rows? (M4) | No, but only in coverage. The ablations' carried context adds 37,094 test rows, all benign, verified by event ID. Shared rows score identically. | High |

## 1. Transformer ablation (Phase D, 5 seeds)

`scripts/ablate_transformer.py`, seeds 42–46, the same 1,762,758 test rows (carried context) for
every configuration. The seed files predate the provenance fingerprint (protocol Amendment 1). Their
summary is reproduced exactly by `aggregate --allow-legacy`, which confirms they share protocol, source
data, row counts, hour blocks and attack families.

**Setup in brief.** The detector's score is an average of eight "how unusual is this" numbers.
Seven describe recent behavior: how many distinct services and peers, byte statistics, and so
on. The eighth is the Transformer's *surprise*, its negative log-likelihood (NLL) for the
observed event given the previous 16. Each number is a robust z-score against that host's own
history: (value − median) / MAD-style scale. "Without Transformer" simply drops the eighth
number. Because the Transformer feeds the score only through NLL, "without NLL" and "without
Transformer" give identical scores (asserted in code). The only difference is that one skips
the model call.

| Score | Macro family recall, frozen 1% | Observed FPR | Recall at matched 1% FPR | Recall at matched 0.1% | PR-AUC | Rows/s | Peak memory over data |
|---|---|---|---|---|---|---|---|
| Full (`combo_score`) | 63.3 ± 0.8% | 3.59% | 88.3% | 46.8% | 0.985 | 23.7k | +1.59 GB |
| Without Transformer | **67.3%** | **2.89%** | **91.0%** | **58.1%** | **0.990** | **428k** | **+1.18 GB** |
| Transformer only (NLL z) | 1.6% | 0.92% | 2.8% | 0.0% | 0.588 | — | — |
| Multi-timescale robust z | 44.2% | 5.74% | 35.0% | 0.0% | 0.894 | 29.6k* | +1.71 GB* |
| Isolation forest | 12.0% | 5.27% | 5.6% | 0.3% | 0.585 | 26.2k* | +1.53 GB* |

\* includes fitting on July 3. Memory is peak RSS minus RSS after loading the data, one
process per configuration. "Frozen" means the threshold is set on July 4 benign traffic and
applied unchanged, which is what a deployment sees. "Matched" sets the threshold so that every
score has exactly the same false-positive rate on the test days. It compares how well each
score ranks attacks above normal traffic. It looks at test labels, so it is only a diagnostic.

**The primary endpoint, read like a paired experiment.** For each seed, take full minus
without-Transformer on exactly the same rows. That is a paired design, like measuring the same
patients before and after.
- Mean difference: **−3.97 points**. The seed t interval is −4.93 to −3.01.
- Uncertainty from *which hours* were tested, which matters more than seed variation because
  attacks come in bursts: the hour-block bootstrap gives −5.28 to −2.54. It resamples whole
  hours, not single rows. Rows within an attack burst are not independent, much like cluster
  sampling.
- Under the protocol's rule, the same result on confirmatory data would mean **Drop**.
- Every secondary metric agrees: recall at matched 1% FPR (−2.7 points), PR-AUC (−0.004), and
  per-family recall in 10 of 12 families.

**Why adding information can make a score worse.** An equal-weight average is like a composite
index: adding a noisy item dilutes the informative ones. NLL alone ranks attacks barely better
than chance (ROC-AUC 0.70), but its z-score is often large on benign traffic too. That pushes
benign rows over the threshold (FPR 3.6% vs 2.9%) and drowns the behavioral signal. DDoS recall
falls from 88% to 75% and slowloris from 93% to 81%.

**Why it is not settled.** Used on its own, the Transformer finds something different:
- Bot recall of 7.3% against 1.1% without it.
- At 2,000 alerts per day, 6.2 attack episodes against 5.0.

So the open question is *how* to use it, not whether to delete it. An "either detector fires"
combination (each score calibrated to its own tail) is the obvious candidate. It is **deferred
research**: if pursued, it must join the Phase E candidate list before Phase E data is opened, not
be tuned on July 5–7.

Seed notes: the behavior-only score is identical across seeds, because its baselines come from
deterministic training rows. All seed variation is Transformer training noise: SD 0.8 points on
the primary metric.

## 2. Event order (Phase C)

`scripts/order_robustness.py`, seed 42.

**The data.** CICIDS timestamps have one-minute resolution: 100% of rows fall on a whole
minute. **95.7% of rows share their entity and minute with other rows**, and the median tie
group is 278 flows. Any sequence model sees those flows in CSV order. CSV order is probably
CICFlowMeter's export order, roughly when each flow finished, but the data cannot prove it.

| Order of tied events | Full: macro family recall / FPR | Without Transformer: macro / FPR | Deployable? |
|---|---|---|---|
| CSV order (published) | 64.5% / 3.51% | 67.3% / 2.89% | Yes, if CSV order equals arrival order |
| Random shuffle (5×, mean ± SD) | 58.2 ± 0.3% / 2.64% | 63.9 ± 0.1% / 2.58% | Yes. Pessimistic bound |
| Sorted by content | 66.9% / 4.44% | 66.8% / 3.25% | **No.** Sorting a minute needs the whole minute (look-ahead) |
| One event per entity-minute | 21.1% / 1.49% | 33.1% / 2.32% | Only with retraining. The model and baselines were fit on unmerged flows |

- **Headline numbers are partly a property of CSV order.** Shuffling ties costs 6.3 points of
  macro family recall with the Transformer and 3.4 without it. A flow's score percentile moves
  by 12–13 points on average (95th percentile 35–38). The five shuffles agree with each other to
  within 0.3 points, so this is a systematic order effect, not noise.
- **The Transformer is more order-sensitive than the behavior features,** and its deficit grows
  under shuffling (−5.7 points instead of −2.8).
- **The positional embedding was never a model weight.** The saved model contains only
  `tok_emb`. `pos_emb` was evaluated once at build time on a constant `tf.range`, so it is a
  fixed random offset that was never trained. This confirms E1.
- **The model is close to "last event plus a bag of context."** Permuting the whole 16-event
  context moves NLL by 0.79 nats (Spearman 0.87). Permuting everything except the last event
  moves it by only 0.16 (Spearman 0.99). Nearly all of its order sensitivity comes from which
  event happens to be last.

**Decision deferred to July 4 data** (per protocol): report CSV order and the shuffle bound
side by side from now on. If the Transformer is kept, fix `pos_emb` (E1) and retrain before
judging it on order.

## 3. UNSW-NB15 transfer (Phase F diagnosis, no UNSW labels used)

`scripts/diagnose_transfer.py`. UNSW labels are dropped on load.

| | CICIDS July 4 benign | CICIDS July 5–7 | UNSW-NB15 |
|---|---|---|---|
| Entities (destination hosts) | 8,490 | 15,121 | 47 |
| Rows whose host has its own baseline | 79% | 85% | **0%** |
| Rows whose peer is a known destination | 86% | 63% | **0%** |
| Distinct tokens | 945 | 1,536 | 42 |
| Token-distribution divergence from July 4 (JS, 0–1) | — | 0.27 | **0.99** |
| Median Transformer NLL | 1.68 | 2.09 | **10.9** |
| Share of alerts where NLL is the top feature | 61% | 6% | **99.9%** |

**Plain reading.**
- The bundle stores per-host baselines and per-host NLL statistics keyed by CICIDS IP
  addresses, and tokens include the destination IP. On a new network every host falls back to
  the global baseline and every destination becomes `DST=OTHER`. The earlier "0% unknown tokens"
  was misleading: `DST=OTHER` tokens exist in the vocabulary, so nothing is formally unknown,
  but nothing is familiar either.
- The Transformer is about as surprised as it can be by every UNSW event, so the NLL term adds
  a large, nearly constant amount to every score. Scores then bunch into a narrow band (median
  3.34, 99th percentile 4.61, threshold 4.31). Attacks cannot stand out, and 4.3% of all UNSW
  traffic crosses the threshold for reasons unrelated to attacks.

**Implication for Phase F adaptation experiments (deferred research, not run), written down
beforehand.**
- Threshold-only recalibration should not be enough, because NLL is saturated, not shifted.
- The minimum viable local fitting is likely per-host behavior baselines learned from an early,
  benign-only UNSW window, used without NLL.
- The three planned experiments (zero-shot, benign recalibration, local baseline refit) should
  test exactly that. Any adaptation window must end before the evaluation window.

## 4. Operational checks (Phases G and H)

- **Clean install** (`outputs/runs/research/lockcheck.log`): a fresh conda Python 3.11
  environment and `pip install -r requirements.lock` report no broken requirements.
  `scripts/release_probe.py` downloaded v1.0.0 `model.keras` and verified SHA-256 `47af7d1f…`.
  All 243 tests pass. New offline tests show the probe rejects a tampered download and never
  overwrites a different local model.
- **Advisories:** `pip-audit` 2.9.0 found no known vulnerabilities in the 61 locked packages
  (Dec 15, 2026).
- **Restart and chunk replay** (`scripts/check_restart.py`, real July 5 traffic, 25 busiest
  hosts, a restart every 250 events, at most 1 host held in memory):

  | Bundle | Events | Restarts | Mismatches | Alert IDs unique | Checkpoint cost |
  |---|---|---|---|---|---|
  | Behavior-only | 20,000 | 80 | 0 | yes | 7.2 ms/event |
  | Full | 2,000 | 8 | 0 | yes | 5.1 ms/event |

  The 300 s cooldown was switched on for this test only, to check that its state survives
  restarts. In deployment it stays off. The SQLite write per event is the dominant serving
  cost for the behavior-only bundle.
- **Serving latency:** see section 5.

## 5. Serving benchmark

`scripts/serve_benchmark.py`: real July 5 flows (5,000 events, 35 hosts) through the Flask
ingest endpoint **in-process** (Flask test client: no sockets, no HTTP server, one event per call).
These are not the offline batch rates in §1. Offline vectorized scoring of a whole day runs at
about 428k rows/s behavior-only and 24k full, while serving one event at a time runs at about
2,700 and 50 events/s. Each thread owns its own hosts. WSL2 with 16 CPUs and an RTX 5070
Laptop GPU, Python 3.11. Latency is for scored events, ingest to response.

| Configuration | Concurrency | Events/s | p50 ms | p95 ms | p99 ms | Peak RSS |
|---|---|---|---|---|---|---|
| Full | 1 | 52 | 19.0 | 28.5 | 33.2 | 1.57 GB |
| Full | 4 | 51 | 40.4 | 108.0 | 135.3 | 1.68 GB |
| Full | 16 | 46 | 40.7 | 397.0 | 448.0 | 1.85 GB |
| Behavior-only | 1 | **2,678** | **0.36** | **0.41** | **0.50** | 1.38 GB |
| Behavior-only | 4 | 2,258 | 0.47 | 3.6 | 5.9 | 1.38 GB |
| Behavior-only | 16 | 2,183 | 0.43 | 8.7 | 15.3 | 1.38 GB |
| Full + checkpoint | 1 | 25 | 41.1 | 50.6 | 57.6 | 1.59 GB |
| Full + checkpoint | 16 | 33 | 31.7 | 140.5 | 1,367 | 1.61 GB |
| Behavior + checkpoint | 1 | 51 | 19.2 | 25.5 | 31.0 | 1.38 GB |
| Behavior + checkpoint | 16 | 104 | 12.6 | 30.3 | 242.0 | 1.38 GB |

What these numbers mean:
- **The full model tops out near 50 events/s.** Each event makes a batch-of-one GPU call of
  about 19 ms, and the calls do not overlap, so more threads only add queueing. That is p99 of
  448 ms at concurrency 16.
- **Behavior-only is about 50× faster.** It serves about 2,700 events/s under 1 ms.
- For scale, CICIDS July 5 averaged about 20 flows/s across the capture day, and attack bursts
  are far higher. The full model has little headroom for bursts on this hardware.
- **Checkpointing dominates the behavior-only path** (about 19 ms per event). The state file
  here sat on `/mnt/c`, the Windows drive seen through WSL, which is slow storage. The same
  check on native Windows measured 5–7 ms. It needs a measurement on local Linux storage and
  batched commits before any capacity is published.
- **Memory is mostly the replay data.** Peak RSS before the app loaded was already about
  1.38 GB. The model adds 0.2–0.5 GB depending on concurrency. Behavior-only adds almost nothing
  measurable.
- **Not tested:** multiple worker processes sharing one SQLite file, long-run memory growth, and
  a real HTTP server under load with network clients. (A functional check over real HTTP, without
  load, passed with `scripts/demo_ingest.py`.)
- **Limitations kept for this release:** serving is one process, and all live state is in that
  process. SQLite checkpointing commits on every event and dominates behavior-only latency. Batched
  commits, other storage and concurrent writers are deferred. All throughput numbers are
  in-process on one machine.

## 6. Evaluation context (M4, Dec 16)

`scripts/compare_context.py` (seed 42 bundle; output
`outputs/runs/research/context_comparison/comparison.json`). Rows are keyed by the source
`event_row_id` shared by both code paths.

| | Fresh (`new.py`) | Carried (ablations) |
|---|---|---|
| Test rows scored | 1,725,664 (= the benchmark's recorded `n_total`) | 1,762,758 (= the ablation's recorded `test_rows`) |
| Relationship | strict subset of carried | adds 37,094 rows |
| The 37,094 added rows | — | **all BENIGN**, all within their host's first 16 test events, 3,846 hosts; 23,281 / 7,959 / 5,854 on July 5 / 6 / 7 |
| Unscored under both | 89,828 rows: 89,811 benign, 4 Bot, 13 Infiltration | same |
| Scores of shared rows | behavior score bit-identical on all 1,725,664 | full score within 1.5e-7 (40-host sample, float32) |

**Reading.** A row's score depends only on its 17-event window, which is the same under both
policies. So the policies change which rows are scored, never how a shared row scores. Attack rows
are identical, so recall and macro family recall do not depend on the policy. FPR and precision
shift slightly: the combined score's frozen FPR is 3.58% fresh and 3.51% carried. Nothing
published is invalidated. The README's NLL-ablation comparison and this file's §1 are internally
matched (one policy each). Only cross-table comparisons mixed policies, and the README now labels
each table's context. Carried is the canonical policy for future comparable evaluations
(Amendment 1).

## Limitations

- **Untrained positional embedding (E1).** Every Transformer result here is for a model whose
  `pos_emb` is a fixed random offset. A model with a trainable positional embedding might do
  better, but retraining is deferred, so the Transformer question stays open on that count too.
- **One dataset, previously examined labels.** Every number above is exploratory, and the
  confirmatory Transformer decision needs Phase E data.
- **12 attack families, three with fewer than 25 test rows** (Infiltration, SQL injection,
  Heartbleed). Their per-family recalls are very noisy. Macro family recall weights each family
  equally, so one Heartbleed row moves it by 0.8 points.
- **The July 6 benign labels include the infiltrated host's scanning** (see README), which
  inflates FPR for every configuration equally.
- **Order study on seed 42 only.** The aggregated strategy was scored with a model trained on
  unmerged flows, so its low numbers mean "mismatched", not "worse idea".
- **The UNSW diagnosis describes failure, not a fix.** No adaptation has been run yet.
