# Evaluation protocol

Written Dec 15, 2026, before the 5-seed Transformer ablation (Phase D) and before any fresh
evaluation (Phase E). It replaces `scripts/review_policy.md`, whose top-1% recall criterion
cannot separate scores: attacks are 29% of CICIDS test rows, so no score can recall more than
3.18% of attacks within 1% of rows. Changing this protocol after a confirmatory run starts
requires a dated amendment section below, not an edit.

## 1. Result status

Every artifact carries `"status": "exploratory"` or `"status": "confirmatory"`.

- **Exploratory:** anything scored on data whose labels have already influenced a decision.
  That includes all CICIDS July 5–7 and all UNSW-NB15 results to date. Exploratory results
  generate hypotheses and catch bugs. They never decide a release or a retention question.
- **Confirmatory:** one run on a period frozen in a Phase E manifest (input hashes, rows,
  candidates, this protocol's hash) before its labels are opened.

## 2. Splits and leakage

- **Training:** benign rows from the training period (July 3 for CICIDS), with chronological
  early stopping on the tail of that period.
- **Calibration and selection:** the next period (July 4). Thresholds use benign rows only.
  Attack labels there may be used to choose among a fixed candidate list.
- **Test:** later periods, scored once with everything frozen.
- Target-site labels (UNSW or a new capture) are never used to set thresholds, features or
  baselines. Target-site adaptation may use unlabeled or benign-only traffic from a window that
  ends before the evaluation window.

## 3. Metrics

Every metric is reported for the same set of rows across all configurations: rows that every
configuration scores, which means past warm-up. The coverage ledger also reports all-row
denominators.

1. **Recall at fixed FPR** for targets 0.1%, 0.5%, 1%, 3% and 5%, each computed two ways:
   - **Frozen:** the threshold comes from `calibrate_threshold` on calibration-period benign
     scores and is applied unchanged. This reports recall, observed test FPR, precision and
     macro family recall. It is what a deployment would see.
   - **Matched:** the threshold is chosen on test benign scores so that every configuration
     runs at the same FPR. It compares how well each score ranks attacks above benign traffic.
     It peeks at test benign labels, so it is diagnostic only and never used to choose
     anything.
2. **Ranking:** ROC-AUC and PR-AUC (average precision), overall and per family.
3. **Family coverage:** macro family recall (the unweighted mean of per-family recall) and
   per-family recall at the frozen 1% threshold. Row recall is dominated by DoS, DDoS and
   PortScan floods, so macro family recall is the main detection number.
4. **Analyst budgets:** the top K scores per calendar day, for K = 100, 500 and 2,000 alerts per
   day. Report precision, attack rows caught, distinct families caught, and attack episodes
   caught. An episode is one entity and label with no gap longer than 5 minutes. On CICIDS,
   precision at these budgets is near 100% for any reasonable score because floods are
   abundant, so families and episodes caught are the informative numbers.
5. **Cost:** scoring throughput (rows/s) and peak resident memory for scoring the test period.
   Each configuration runs in its own process on recorded hardware.

## 4. Statistics

- Use at least 5 training seeds (42–46). Report the mean and the sample standard deviation
  (n − 1).
- **Paired differences:** for each seed, take the configuration's metric minus the reference
  configuration's metric on the same rows. Report the mean difference, its SD, and a 95% t
  interval with n − 1 degrees of freedom.
- **Time-block bootstrap:** seed variation shows only how much retraining changes the result.
  It ignores the larger uncertainty from which hours of traffic happened to be in the test
  period. For the primary endpoint, resample test hours with replacement (2,000 resamples,
  thresholds held fixed), pool the seeds, and report the 2.5th and 97.5th percentiles of the
  paired difference.
- One primary endpoint (section 5). Everything else is descriptive and needs no
  multiple-comparison correction, because it does not drive a decision.

## 5. Transformer retention rule

- **Reference:** behavior-only scoring ("without Transformer").
- **Candidate:** `combo_score` ("full").
- **Primary endpoint:** macro family recall at the frozen 1% FPR threshold, on the
  confirmatory period.

| Outcome | Condition (confirmatory data) | Decision |
|---|---|---|
| **Keep** | Mean paired gain ≥ 2.0 points, the lower bounds of both the seed t interval and the time-block bootstrap interval are above 0, and the full model's observed FPR at the frozen 1% threshold is no more than 0.5 points higher | Keep the Transformer in the deployed score. Do E1 (trainable positional embeddings) |
| **Drop** | Mean paired gain ≤ 0 and the upper bound of the bootstrap interval is below 2.0 points | Deploy behavior-only. Keep the Transformer code for research only |
| **Inconclusive** | Anything else | Deploy behavior-only for cost (about 16x cheaper to score), record the Transformer as unresolved, and test it again on the next untouched period |

- **Why 2 points:** the Transformer costs roughly 16x the scoring time and needs a GPU to
  train, so it must buy a gain an analyst would notice. One extra family caught out of 12 is
  8.3 points.
- **Secondary checks** are reported alongside: recall at matched 1% FPR, and PR-AUC. They do
  not override the primary rule. They are flagged if they disagree with it by more than 2
  points.

## 6. Order robustness

Each Phase C strategy reports two things. First, score stability across at least 5
tie-shuffles: Spearman correlation, and the mean and 95th-percentile change in score
percentile. Second, the section 3 metrics, with mean ± SD across shuffles. The default strategy
is chosen on calibration-period data only.

## Amendments

None.
