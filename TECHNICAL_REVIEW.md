# Log Anomaly Predictor | Technical review

**Revision** `5ce779c82a6812af851dfc17810672181679dea1` on `main`. Paths and line numbers below refer to this revision and its accompanying local artifacts. Generated run directories and datasets marked local will be absent from a fresh clone. The appendix includes the script used for the two frequency benchmarks.

## 1. What the detector actually does

One prediction concerns the next **completed flow record for a destination IP**. The system observes 16 preceding records for that destination, scores the seventeenth, and advances one record. It learns destinations’ usual mix of contacting peers, flow sizes, repetition, and model surprise. An alert means the resulting window exceeded a historical benign threshold. The same score can describe an unusual update, a change of clients, or part of a sustained attack. The system supplies no calibrated probability of compromise.

The clearest positive result is that destination-window behavior separated several high-volume families in this particular capture. The clearest negative result is that the frozen threshold found only 1,796 of 321,126 scored attack flows in a second environment. There is also a correctness defect independent of model quality: integer timestamps were interpreted in the wrong units in alert exports and elapsed-time calculations. It affects which historical comparisons can support an engineering decision.

```mermaid
flowchart TD
    A["CICIDS flow CSV or Parquet"] --> B["Python or R converter"]
    U["UNSW 4 CSV parts and feature dictionary"] --> V["Assemble full time-bearing CSV"]
    C["Clean CSV"] --> D["new.py loads and sorts by entity and time"]
    B --> D
    D --> E["July 3 benign train and later early-stop slice"]
    E --> F["Train-only peer vocabulary and byte bins"]
    F --> G["16 context tokens predict one target"]
    G --> H["Transformer and train NLL"]
    F --> I["17-event window counts, shares and byte statistics"]
    H --> J["Fit entity and global baseline parameters"]
    I --> J
    D --> K["July 4 development"]
    J --> L["Score development and set benign threshold"]
    K --> L
    L --> M["Write model plus detector bundle"]
    D --> N["July 5–7 test windows"]
    L --> O["new.py vectorized scoring, metrics, capped CSV and timelines"]
    N --> O
    M --> P["DetectorRuntime: batch replay or per-entity online state"]
    V --> Q["UNSW adapter with CICIDS event-type mapping"]
    Q --> P
    P --> R["Offline transfer, candidate selection, ablation and drift scripts"]
    S["Single normalized JSON event"] --> T["Flask ingest"]
    T --> P
    P --> W["In-memory alerts, counters, explanations; React dashboard"]
```

**Two paths matter.** The reference training CLI calculates test windows, z-scores and policy metrics with its own vectorized functions. The secondary studies use the saved bundle and replay runtime. The API uses that runtime one event at a time. The two implementations share definitions and have parity tests, but they do not automatically share split-boundary state, timestamp representation, or alert eligibility. This explains why two honest reports from the same seed can show different test FPRs. See `new.py:1040–1047,1185–1205,1225–1288`, `detector_bundle.py:433–525,529–572` and `scripts/ablate_nll.py:31–49`.

### Repository map

| Paths | Responsibility and boundary |
|---|---|
| `preprocessing.py:20–58,71–161` | Versioned clean-event fields, validation and shared token bucketing. Live API drops extra payload fields. Training CSV coercions live elsewhere. |
| `cicids_to_clean.py:44–91,94–172,175–189` and `cicids_into_clean.R:20–60,78–129` | Resolve CICIDS columns, assign destination as entity, map source to the unfortunately named `dst_id`, derive event class, combine directional bytes and parse day-first timestamps. R is an optional CSV adapter; the Python CLI also accepts Parquet. |
| `datasets.py:12–104,107–149` | Two UNSW event schemes, family normalization, chronological and fixed-day splits, source hashes and split counts. The dedicated transfer script requests the CICIDS scheme; a generic UNSW load defaults to `proto:port`. |
| `new.py:74–155,331–512,535–745,914–1367` | Training entry point, four split modes, feature fitting, Keras model, early stopping, validation thresholds, offline evaluations, bundle/model outputs and analyst exports. Its single main routine coordinates model fitting, policy selection, plotting and writing. |
| `model.py:32–42,44–250,261–336` | Serializable layers, alternate Transformer builder and gradient-based explanations. The benchmark trains the builder in `new.py` and uses `TakeLastToken` from this module. The alternate builder is not evidence about the fitted reference model. |
| `detector_bundle.py:40–155,174–328,371–572` | Serializes fitted state and hashes, validates and loads model, maintains per-entity history, calculates component contributions, applies thresholds, optional suppression, batch and online inference. |
| `benchmark_metrics.py:16–220,221–244` and `benchmark.py:26–138,148–221` | Calibration, confusion and ranking metrics, suppression, timing; experimental 8/32/128-event features, Isolation Forest, candidate screening and manifests. The multiscale windows are counts of events. |
| `scripts/assemble_unsw_full.py:22–43`, `scripts/score_zero_shot_unsw.py:21–61` | Assemble four time-bearing files. Score a fresh UNSW history with frozen CICIDS parameters. Write individual scores, metrics and hashes. |
| `scripts/select_candidate.py:26–81`, `scripts/ablate_nll.py:31–78`, `scripts/threshold_drift.py`, `scripts/explain_false_positives.py:30–109` | Compare development candidates on common row IDs; remove NLL at scoring time; test preceding-day thresholds; attribute labeled-benign crossings to entities, peers, hours and largest components. |
| `scripts/consolidate_benchmarks.py:26–140`, `scripts/render_results.py:87–137` | Aggregate run files and rewrite the marked README tables. They summarize inputs and do not independently validate their provenance. |
| `backend.py:40–78,99–229,276–397,422–618`, `frontend.html:9–32,549–569,630–749` | Flask server and same-process state; ingest, predict, get alerts/timeline/stats, explain a stored alert, inspect schema/entities. Dashboard polls the API. Offline training only. |
| `data/train_data.csv`, `data/test_upload.csv`, `scripts/generate_data.py:6–30` | Small example data. The generator produces random normal events. The two-row upload example cannot warm a reference entity and contains application-style event names; it establishes no attack performance. |
| Local `data/raw_cicids/CICIDS_Flow.parquet`, `data/cicids_clean.csv`, `data/cicids_clean_pre12h.csv`; `data/NB15/`, `data/NB15.zip`, `data/unsw_nb15_full.csv` | Raw and adapted research data plus earlier timestamp conversion. Current and pre-correction inputs must not be pooled. No packet capture or analyst dispositions were used for this review. |
| `models/detector_bundle/bundle.json:1–12,11269–11482,21124–21140,35084–35112`, `models/log_transformer_meta.json` | Deployment contract and older-style training metadata. Local `model.keras` holds model weights and matches recorded hash. Additional best/last training files are distinct from the serving contract. |
| `outputs/metrics_summary.json`, `outputs/benchmark_summary.json`, `outputs/log_alerts_train_val_internal_test.csv`, `outputs/training_history.csv` and PNGs | Seed run, consolidated benchmarks, ranked/capped example alerts, training curves and NLL histograms. An alert CSV covering multiple splits is a gallery, unsuitable for estimating precision or analyst workload. |
| Local `outputs/runs/` | Per-seed and transfer metrics, manifests, weights, ablation, drift, false-positive analysis, logs and a superseded `_pre12h/` archive. Entity-timeline directories hold generated plots. `logs/` and `tmp/` contain prior run and smoke artifacts. |
| `tests/test_*.py`, `tests/fakes.py`, `.github/workflows/tests.yml:9–18` | Unit, regression, parity, Flask concurrency, artifact and benchmark fixtures. The real-model check is conditional on the archive being present. |
| `Makefile`, `run.sh`, `run.bat`, `requirements.txt`, `README.md`, `PERFORMANCE_REVIEW.md`, `LICENSE`, `.gitignore` | Entry points/bootstrap, runtime constraints, reproducibility instructions, historical stage-level performance review, license and tracked-artifact policy. |
| `scripts/performance_review.py:35–73,209–408`; `experiments/r_integration_example.R`; `experiments/malware_tabnet_keras.py:359–521` | Optimization harness, an R client for the live API, and a separate supervised PE classifier. Its file labels and temperature-scaling experiment have no path into network-flow scoring. |
| `.git/`, `venv/`, caches, `.claude/`, `.superpowers/` | Version control, installed dependencies, runtime caches and local tool metadata. These directories are outside the detector implementation. |

### Verified run configuration

The seed-42 bundle has 16 context positions, 200 literal peers plus OTHER, eight byte buckets, seven event classes, 11,256 grid tokens, two reserved IDs, 696 entity window baselines and 1,928 stored entity NLL-statistic rows (some are fallbacks). Threshold **4.209820992090631**. Its allowlist is empty and cooldown is zero. The nominal 1% target refers to development benign **scoreable windows**. The train/early-stop/development/test manifest contains 454,698 / 50,523 / 445,641 / 1,852,586 events respectively. Local weights are 28,332,003 bytes. See `models/detector_bundle/bundle.json:11269,11471,11482,21124,35084–35112` and `outputs/runs/cicids2017/seed-42/run_manifest.json:1–103`.

## 2. Mathematics and feature engineering

For destination h, the context is its previous L=16 composite tokens. The target is the next token. Training minimizes categorical cross-entropy against a target distribution of 0.95 times the one-hot label plus 0.05/V in every class. Two attention blocks process only past input tokens, and the last hidden position predicts a softmax over V classes. Attention across this context can see all 16 positions without seeing the target. Token prediction uses a conditional joint categorical outcome, with no factorized independence assumption for port, peer and size. Grid cells exist even for combinations never observed. Softmax, label smoothing and the numerical floor serve different purposes. There is no implemented frequency-table Laplace estimator. NLL = −ln(max(p(target|context),10⁻⁹)), capped at 20.72 nats. Perplexity = exp(mean NLL). Neither perplexity nor next-token accuracy measures attack detection. The seed-42 predictor gets 34.17% test top-one accuracy versus 49.79% for repeating the last token. See `new.py:436–471,613–695,724–761,1111–1132` and `outputs/metrics_summary.json:6–25`.

The separate NLL score is signed (NLL−mean)/SD. The fit uses sample SD by entity, population SD globally, and global fallback below five windows or with near-zero SD. Baselines use in-sample model predictions, which can make future surprise look excessive. For each behavioral feature j the location is its train median, and scale is max(1.4826 MAD, 0.25 global SD, 0.001). Entities with fewer than 30 windows use global parameters. The shipped score is the mean of eight absolute standardized deviations, each clipped to 50. NLL here gets the median/MAD treatment as the eighth feature. Its signed NLL z-score is a separate candidate. These calculations agree with the formulas. The MAD constant has a Gaussian scale interpretation only for suitable continuous data. Counts, bounded shares and a repeat indicator are discrete, frequently tied, and correlated. The SD floor gives finite answers but reintroduces sensitivity to extreme training values. A binary change and a large byte shift can receive very different effective weights despite nominally equal weighting. Thirty overlapping windows can span only 46 flows. Neither the score nor its ratio to threshold is a probability, Gaussian tail area, or calibrated severity. See `new.py:535–607,1166–1191` and `detector_bundle.py:284–326,470–519`.

| Input or feature | Evidence, security signal and limitations | Cost, shift and attribution |
|---|---|---|
| Destination IP | Entity key. Concentration on a victim can be visible. Roles can reverse and DHCP/NAT can merge or split identities. Raw file contains 288,587 flows with low source port and destination port ≥49152. | State per active entity. Strong lab identity proxy; assess host holdout and role pooling. |
| Source IP | Peer in `dst_id`. Top 200 literal peers enter tokens. Raw peer unique count and largest share use even OTHER peers separately. | Vocabulary bounded, raw history 17 identifiers per active window. Renumbering changes signal. |
| Protocol and destination port | TCP/UDP × 0–1023, 1024–49151, ≥49152; other protocols share P0. A registered port can be dynamically assigned. Missing port becomes registered. A move between SSH and HTTPS is invisible if other inputs agree. | Cheap and portable enough to produce zero unknown tokens on UNSW, yet very lossy. Exact port cardinality can be managed with observed service plus OTHER. |
| Source port | Discarded. Can help resolve service role and connect request/response. | Keep raw for investigation, derive role rather than learn transient literals. |
| Bytes | Directional lengths summed, log1p compressed and bucketed using training quantiles; repeated edges collapse. Window mean and population SD of log sizes retain some within-bin signal. A backup and exfiltration can look identical. | Cheap. Capture accounting and sampling change meaning. Include directional sums and missingness. |
| Token/peer diversity and maximum share | Number of distinct values and largest fraction in 17 records, plus last token equals preceding token. Detect bursts of unusually uniform or varied behavior. Different patterns can yield the same summaries; token diversity and peer diversity partly count the same change. | Fixed short history, correlated components. Measure grouped and individual leave-one-out losses. |
| Packets, duration, flags | Present in local Parquet, omitted in clean-v1. No success/failure, user, process or payload. Equal bytes can mean one response or many small attempts. | Low incremental extraction cost from completed flows. Validate directional units, incomplete flows and missing fields across exporters. |
| Time and frequency | Time orders events and drives cooldown. The deployed score ignores elapsed time, hour, weekday, rate and idle gaps. A real-model fixture at one-second and one-hour spacing returned identical combo 3.84124. | Sequence memory O(L) per entity. Long gaps preserve stale context. The experimental multiscale features include a rate, with the unit defect below. |
| History and direction | Destination-specific train baseline and rolling destination buffer. There is no source-centric egress history or learned history for new hosts beyond the global fallback. | Role × hour increases sparsity; shrink toward site distributions. No feature-specific gain is established beyond the recorded NLL ablation. |

Raw schema evidence is `cicids_to_clean.py:65–91,115–163`, `datasets.py:49–104` and `preprocessing.py:20–58,143–161`. The clean projection drops the flow ID. Time and addresses can proxy a scheduled attack without explicit labels entering the score. The CICIDS authors describe labels based on time and network endpoints; known flow-construction and labeling defects warrant sensitivity analyses, never automatic relabeling of individual false positives. [Dataset design](https://www.unb.ca/cic/datasets/ids-2017.html) · [Independent investigation](https://intrusion-detection.distrinet-research.be/WTMC2021/)

## 3. Experimental audit and measured results

The reference split is global July 3 / July 4 / July 5–7. Train vocabulary, bins, peer list, model and robust statistics are fitted on the first train partition. Early stopping uses the July 3 tail. July 4 benign targets calibrate the score; its attack labels select candidates. This is benign-supervised population selection plus self-supervised prediction and labeled development selection. No test labels enter reference feature construction. The 90% early-stop cut shares a second between seven training and three early-stop rows; no identical six-field row crossed that boundary in the check. July 3 entity eligibility uses the whole day before that cut. The generic `time` path can reuse validation for early stopping and calibration without the benign filter. `entity` is host-disjoint and filters entities by full history; `time_entity` takes different time prefixes of disjoint host groups and does not ensure globally successive dates. `--test_csv` has no overlap guard. `--resume` compares vocabulary width only: different peers or bin edges can have the same width, and previous data can contaminate an otherwise fresh split. See `new.py:388–431,938–1035`.

The current calibrator selects the smallest feasible **observed** benign score with count(score ≥ threshold) ≤ floor(nα), or the next float above the maximum. Ties stay together. This gives an empirical budget on that sample. It provides no future FPR guarantee under dependence or shift. A value just above an excluded score may produce identical calibration predictions and different predictions in the gap. The historical candidate artifact gives FPR 0.01000173 versus a strict 0.01 target. The current implementation enforces that boundary. Historical suppression was chosen after seeing test labels, and candidate selection followed initial test publication. Current validation-only suppression fixes the code path, not the historical independence. See `benchmark_metrics.py:20–44,147–175`, `README.md:159–181`, `outputs/runs/candidate_selection/seed-42-rerun/candidate_selection.json:3–40`.

| Experiment | Recall | Macro family recall | Precision | Test FPR | Interpretation |
|---|---:|---:|---:|---:|---|
| Historical CICIDS, 3 seeds | 95.37% | 65.25% | 91.60% | 4.01% | Same network, later days; seed spread measures fit variability only. |
| Historical combined, seed 42, continuous replay | 95.60% | 64.89% | 91.63% | 3.88% | Carries development history into test. |
| Same replay, seven features without NLL | 97.83% | 67.89% | 93.99% | 2.78% | Better on all four measures. Inference still ran to produce the ablation file. A deployable inference-free variant needs a separate benchmark. |
| Same replay, signed NLL z alone | 2.73% | 0.99% | 64.73% | 0.66% | Very little attack coverage. |
| Newly measured entity × service-class frequency | 0.022% | 8.76% | 0.215% | 4.60% | Rare protocol/port classes alone miss most attacks. |
| Newly measured entity × previous-service transition | 6.05% | 3.25% | 51.92% | 2.57% | Conditioning improves flow-level recall, loses macro recall. |
| Frozen CICIDS → UNSW | 0.56% | 1.10% | 1.26% | 6.36% | 1,796 TP, 141,073 FP, 2,077,124 TN, 319,330 FN, independently recounted from saved scores. |

The two new comparators used the same 454,698 training events and cold-start eligibility of 383,868 development and 1,725,664 test targets. Their global class prior uses half a count per class (including unknown); host distributions shrink toward the global distribution with mass 20, and host transitions toward pooled transitions with mass 20. Those constants were chosen for this diagnostic without optimization. Scoring is −ln(p). Each operating point uses its own July 4 benign cutoff. AP was 0.6050 and 0.6962 respectively. The script in the appendix reproduces these exploratory numbers. The direct seed-42 training CLI reports TP 518,818, FP 46,908, TN 1,136,050, FN 23,888, FNR 4.40%, ROC-AUC 0.9940 and AP 0.9869. Its FPR of 3.97% differs from continuous replay primarily in the population scored. See `outputs/metrics_summary.json:27–62`, `outputs/benchmark_summary.json:4–40,431–455,502–555`, `scripts/ablate_nll.py:31–57`. The code’s `pr_auc` is noninterpolated average precision. [Metric definition](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.average_precision_score.html)

**Coverage and ordering.** Of 1,852,586 test records, the CLI excluded 126,905 benign and 17 attack rows during warm-up, including 13 of 36 Infiltration rows. Report 0/23 eligible and 0/36 incoming for that family. The warm continuous test has 1,762,758 eligible targets. Of 15,121 test destinations, 12,372 were absent from the actual fit. July 4 had 1,338 benign-labeled target windows with an attack in the preceding context; test had 3,553. This is realistic in mixed traffic but differs from an entirely benign calibration window. July 4–7 timestamps all fall on minute boundaries; 94–97% of those days’ events share a timestamp with another event at the same entity. Stable file order is reproducible but cannot establish within-minute causal order. In the raw Parquet, 2,298,227 timestamps have only hour/minute precision. Test contains 1,091,345 repeated canonical six-field records after the first; distinct raw flows can project identically. Date-disjoint splits preclude matching timestamped rows across benchmark days but do not prevent repeated behavior or similar adjacent windows. Twelve of 14 named attacks across these days and development occur at just one source and destination per family. These facts limit independence and attribution. A training or ranking study using packet/export order would test the effect. See `cicids_to_clean.py:94–112,150–163`, `datasets.py:107–127`, `new.py:477–512`.

**Transfer.** Local full UNSW CSV contains 2,540,047 rows; the publisher lists 2,540,044. Reconcile source release and hashes before asserting identity. All 2,540,047 peers mapped to OTHER; every destination used the global window baseline. Zero UNK measures grid coverage, not familiarity. Different device populations, protocol diversity, attack mix, exporters and prevalence all change the score distribution. The saved scores give AP 0.3193, ROC-AUC 0.7419, 0 positives among the highest 100 scores in the inspected ordering, and 142,869 crossings across 27 UTC hour bins containing scored traffic. AUC can coexist with poor top-of-queue utility. In this file numeric and family labels agreed on attack membership. Historical source and model hashes matched. Source `scripts/score_zero_shot_unsw.py:21–61`, `outputs/runs/unsw_nb15_zero_shot/cicids-frozen/metrics.json:1–32`. [UNSW release](https://research.unsw.edu.au/projects/unsw-nb15-dataset)

**False positives and base rates.** Historical day FPRs averaged 1.37%, 8.41%, 1.65%. One peer accounts for 91.8% of July 6 seed-42 labeled-benign alerts. It is a worthwhile investigation, not evidence to erase those labels. Previous-day unlabeled tuning bought low FPR by reducing mean daily recall from 93% to 53%. At hypothetical 0.1% attack prevalence, keeping recall .9537 and FPR .0401 fixed gives precision .001×.9537/(.001×.9537+.999×.0401) ≈ 2.33%. This illustrates prevalence sensitivity, not a deployment forecast. `README.md:100–152`, `scripts/explain_false_positives.py:30–86`.

## 4. Detection engineering and analyst interpretation

| Hypothesis | What the score can observe and what the evidence establishes | Benign lookalike, likely miss, and useful corroboration |
|---|---|---|
| Port scanning | Repetitive/concentrated flow patterns; 99.73% recall on CICIDS PortScan. Exact ports in one class can produce identical inputs. | Inventory scanners generate similar windows. Sparse scans across many targets can evade destination histories. Count distinct actual ports per initiator/target in elapsed time. [Service discovery T1046](https://attack.mitre.org/techniques/T1046/) |
| Network reconnaissance | Changes in destination peer mix may flag some activity; UNSW Reconnaissance recall 0.84%. | Monitoring and discovery look alike. Correlate source fanout, failed connections and asset inventory. |
| Brute force | Repetition at a server; development contains FTP/SSH Patator, historical test Web Brute Force recall about 90%. | Retry storms and automated clients repeat. Single attempts across accounts disappear. Join user, service and authentication failure/success logs before attaching a technique. [T1110](https://attack.mitre.org/techniques/T1110/) |
| Unusual outbound | A novel destination is a different modeled entity, often with no history. No endpoint egress profile. | Software updates, CDNs and new applications change peers. Track initiator role, zone, service and first/last-seen edge. |
| Exfiltration | Large bidirectional flow size may shift a window. Neither egress volume nor content is identifiable. | Backups look similar; many ordinary-sized transfers may blend in. Use outbound bytes per unit time, sensitivity of the asset and destination trust. Map to T1041 only with evidence of a C2 channel. [T1041](https://attack.mitre.org/techniques/T1041/) |
| C2 | May see a change in classes or sizes. Fixed-count windows omit interarrival periodicity; CICIDS Bot recall about 0.07%. | Polling agents mimic beacons. Validate DNS/TLS identity, endpoint process and persistence across sessions. [Application-layer protocol T1071](https://attack.mitre.org/techniques/T1071/) |
| Lateral movement | Shared peer, unusual service use or burst are weak indicators. No user or remote login data; 0/23 eligible Infiltration flows. | Patching and administrator sessions look similar. Join east-west edges to remote authentication and host telemetry. [Remote services T1021](https://attack.mitre.org/techniques/T1021/) |
| Unusual protocol | Can distinguish TCP/UDP port classes against host history. All remaining protocols collapse. | New legitimate service and unknown protocol share ambiguity. Preserve protocol ID, service and negotiated application when available. |
| Abnormal volume | Strong CICIDS Hulk/PortScan results and 85.12% DDoS recall. Size and within-window regularity can change, but an isolated time compression cannot change the deployed raw score. | Maintenance bursts and scheduled backups. Track bytes/s, packets/s, connections/s and service health to establish impact. [Network denial of service T1498](https://attack.mitre.org/techniques/T1498/) |
| New host behavior | Global fallback after warm-up. Before 16 prior flows, the runtime returns no score. | Workstations, servers and gateways have different populations. Supply role prior, cold-start indicator and coverage metrics. |

## 5. Findings register

Severity reflects effect on evidence or operation. **D** = verified implementation defect; **M** = measured limitation; **R** = design risk; **E** = optional enhancement. Efforts are developer estimates in hours, not elapsed benchmark time. Each row links current behavior to evidence, a change, and a verification criterion.

| Finding / severity / confidence | Current implementation, evidence and consequence | Proposed implementation or pseudocode; effort, expected impact and validation |
|---|---|---|
| D1 High / high — timestamp units | `new.py:508,841,1272`; `benchmark.py:84,108–109`. Native integer times decoded as ns. All 300 tracked example timestamps are in 1970. Two events 60 s apart give 2/s instead of 2/60 per second. Distorts analyst timelines, cooldown and the candidate comparison. Plain combo thresholds have no elapsed-time term. | Retain timezone-aware times; use `(end-start).total_seconds()` or convert explicitly to ns. 5–10 h. Round-trip s/ms/us/ns; test 299/300/301 s and rerun suppression and multiscale. |
| M1 High / high — unresolved event order and availability | `cicids_to_clean.py:94–112,150–163`; `datasets.py:72–94`. Minute ties dominate test. UNSW attaches completed bytes to Stime; 531,160 rows have Ltime > Stime. An earlier start can reveal bytes unavailable when a later flow began. | Store start/end/available-at, raw ID and resolution. Score finalized flows by availability; group or permute ties in sensitivity tests. 12–24 h. Compare ranking and latency in export-time replay; exact CICIDS export time remains unverified. |
| M2 High / high — operating point fails transfer | `outputs/benchmark_summary.json:350–378,431–455`; `detector_bundle.py:284–319`. All UNSW peers OTHER, global host scales, recall 0.56%, FPR 6.36%. | Log fallback and unknown rates separately; test frozen, threshold-only and complete local baseline arms on a later day. 12–24 h. Quantifies minimum site-specific fitting required. |
| M3 High / high — reference test used in historical choices | `README.md:159–181`; `new.py:1269–1288`. Development selection postdates test publication; released suppression decision used test. Current code selects suppression on dev. | Freeze input hashes, candidate registry, policy and row populations before an untouched test. 8–16 h plus fresh data. Require a time-stamped manifest and single final evaluation. |
| M4 High / high — window coverage and label confounding | `new.py:477–512,1040–1045`; `scripts/ablate_nll.py:31–40`. Warm-up omits 126,922 test flows; family concentration, repeats and differing history policies limit inference. | Count every input as scored, warming, invalid or dropped; evaluate raw, eligible and episode denominators. 8–16 h. All partitions reconcile by family and role; compare equal row IDs. |
| M5 Medium / high — NLL increases cost and worsens this ablation | `outputs/benchmark_summary.json:533–555`; `detector_bundle.py:477–495`. NLL-free score wins at its own benign threshold on seed 42. Candidate registry omits it. | Add behavioral-only bundle variant which skips `model(x)`. 10–18 h. Require exact feature parity, compare on unseen days at matched workload and measure actual runtime savings. |
| D2 High / high — documented WSGI deployment serves uninitialized | `backend.py:63–66,204–229,276–286,601–618`; `README.md:204–208`. Importing app yielded health 200, model absent, ingest 503; explicit initialization restored scoring. | Factory loads once per process, readiness requires model; keep liveness separate. 3–6 h. Fresh process with documented launch must warm, score and explain. |
| D3 Medium / high — inconsistent ground truth | `datasets.py:12–46,76–93` reads lowercase numeric label while local header uses `Label`. Positive numeric with missing family can become BENIGN. `new.py:866–909,1227–1239,1257–1260` uses narrower benign sets and records labels_used_for_threshold=false despite selecting labeled benign rows. | Canonical binary truth = positive / benign / unknown, retain family separately, handle aliases/conflicts. 5–10 h. Fixture each missing/conflicting/case variant and reconcile every metric. No numeric/family membership conflicts found in local UNSW. |
| D4 Medium / high — live state changes outside the intended policy | `detector_bundle.py:446–465,502–516`; `backend.py:130–135`. Earlier event received later regresses last_seen and can be suppressed by a negative delta. A preview with update=False consumes cooldown. A below-threshold event can increment suppressed. Current bundle disables suppression. | Separate evaluate from commit, use `raw_crossing and blocked`, define late-event policy. 6–12 h. Preview twice then ingest; exercise ordered, late, retry, and below-threshold examples. |
| D5 Medium / high — schema coercion and invalid port interpretation | `cicids_to_clean.py:74–91,122–129,150–160`; `new.py:331–352` vs `preprocessing.py:71–119`. Missing IPs can stringify before drop; missing bytes become 0; negative, absent or hex ports can silently map to misleading classes. `benchmark.py:88,114–115` counts event classes as “port diversity” for CICIDS. | Parse numeric/hex in range, retain missing indicators and original ports; shared validation with drop counters. 8–16 h. Golden adapter examples for 0,1023,1024,49151,49152,65535 and invalid values. |
| R1 Medium / high — train/resume semantics | `new.py:938–939,960–996,1027–1035`. Train-day frequency filter precedes early-stop cut, optional unfiltered runs share validation, equal-width token models can resume on changed vocabularies. | Fit eligibility on train only, use separate early-stop data, compare schema/vocab/edges/sequence/source hashes on resume. 5–10 h. Changed same-size vocabulary must fail; future-only hosts must not affect fit. |
| R2 Medium / high — dependency and release provenance | `requirements.txt:7–33`; `.github/workflows/tests.yml:9–18`; `tests/test_runtime_artifacts.py:26–39`. Direct ML pins, floating remainder, real weights optional in CI. Published artifact more specific than a clone. | Lock and audit tested closure, fetch immutable release with trusted digest, require real smoke in release job. 8–16 h. Fresh install, load, deterministic probe and documented advisory dispositions. |
| R3 Medium / high — process-local and batch resource limits | `backend.py:99–159`; `detector_bundle.py:222–252,552–570`. Bounded live history is a strength. Restart resets state/IDs; horizontal workers split history. Batch constructs full record lists and row dictionaries. Model throughput omits API, correlation and export. | Stable IDs, partition by entity, checkpoint; chunk replay carrying state. 20–40 h. Compare scores through restart and chunk boundaries, record p95 end-to-end and peak RSS at fixed concurrency. |
| R4 Medium / high — input privacy and front-end supply chain | `frontend.html:9–32`; `backend.py:40–60,422–445,566–586`; `models/detector_bundle/bundle.json:11269–11470`. Browser executes third-party scripts, including mutable versions; APIs expose host and alert details. Loopback/CORS and size limit are appropriate for a local demo; no authenticated multi-user boundary demonstrated. | Bundle/pin JS, render error text as text, protect read/ingest roles, pseudonymize released topology and define retention. 10–20 h. Offline dashboard smoke, role separation and export review. No compromise established. |
| R5 Low / high — unrelated PE evaluation uses validation twice | `experiments/malware_tabnet_keras.py:438–450,468,487–515`. Category map includes validation; validation is used for temperature fitting and reported metrics. Distinct from flow results. | Fit category IDs on train; isolate calibration and final test. 3–6 h if this experiment is retained. Validate unseen categories map to 0. |
| E1 Low / high — trained positions and reproducibility | `new.py:636–646,915–917`. Position lookup evaluated on a fixed range before adding to model; archive has token embedding and fixed positional values without a trainable position layer. Seeding NumPy/TF alone does not establish deterministic refits. | If trainable positions are intended, construct positions inside a registered model layer. 3–6 h. Verify trainable variables, nonzero gradient, serialization and repeated fit; defer pending NLL’s value. |

## 6. Software verification and operational evidence

An external copy including the 28 MB model passed **169 tests** in 18.51 s, with 21 Keras/NumPy deprecation warnings. Python 3.11.9, TensorFlow 2.21.0, Keras 3.15.1, pandas 3.0.1 and scikit-learn 1.8.0. All 48 Python files parsed. Ruff 0.17.7 checks E9/F63/F7/F82 and pip check passed. Bandit 1.9.4 reported 15 low and two medium findings, the latter local AST-based benchmark operations at `scripts/performance_review.py:43,376`. These are scanner findings, without a demonstrated remote exploit. pip-audit 2.10.1 against the installed 60-package requirements closure flagged certifi, Flask, idna, Pillow, Pygments, requests, setuptools, urllib3 and Werkzeug. Advisory entries include aliases; this is neither a count of reachable flaws nor an assessment of every potential fresh installation. The Flask advisory has specific cache/session preconditions. [Flask advisory](https://github.com/advisories/GHSA-68rp-wp8r-4726)

A released-model probe produced 16 numerical token attributions after initialization. The exact decomposition of combo into |z| values is stronger analyst evidence than a gradient, which describes only local sensitivity of the neural prediction/NLL. The default single process, per-entity locks, bounded buffers, 64 KiB request cap, hash checks, explicit missing-model responses and feature parity tests are worth retaining. Hashes detect accidental mismatch; authenticity requires an independently trusted release. Offline fitting and serving have separate paths; sharing reducers and golden event/time fixtures has higher value than rewriting the stack.

Published seed-42 model-call p95 was 23.89 ms and batch throughput 5,606 windows/s on repeated input. Three-seed p95 mean 29.13 ms. `new.py:1290–1303`, `benchmark_metrics.py:221–244`, `outputs/metrics_summary.json:455–470`. The performance review reports about 1.6× whole offline scoring improvement for its 5,000-row workload; individual 20× stage measurements cannot be multiplied. Peak service RSS, sustained queue throughput, outage recovery and time-to-first-incident are unverified. No fresh multi-seed neural training, full zero-shot inference rerun, R execution, browser interaction, live SIEM deployment, PCAP reconstruction, tie-randomization effect or production attack validation was completed. Local datasets stayed local.

## 7. Experiments and advanced techniques in practical order

| Technique | Mathematics, integration and assumptions | Cost/difficulty and decision test |
|---|---|---|
| Event-time rate and direction | Count or sum directional bytes in trailing elapsed interval W; rate = sum/W. Add source and destination views. Requires correctly ordered available-at time and exporter semantics. Bursts separated by seconds and hours now differ. | Moderate, bounded time buckets; compare fixed-count, fixed-time and combined windows at same case budget. |
| Role pooling and Bayesian smoothing | p(k given host) = (n_hk + λ p_role(k))/(n_h+λ). Beta-binomial for binary repetition with a,b prior. Shrink sparse hosts smoothly instead of abruptly switching at 30 windows. | Low/moderate; sparse tables. Test known, new and low-volume entities separately. Size concentration priors on development blocks. |
| Conditional/joint and Markov | Estimate smoothed service given role, previous service and direction. Full joint tables scale as product of cardinalities; back off to lower-order marginals. Conditional entropy H=−Σp log p measures diversity, or score deviation of H from host baseline. Low H can be ordinary polling. | Low for one transition, moderate for entropy with finite-sample bias. Compare with observed frequency and Markov baselines, and existing max-share feature; measure incremental AP and precision@K. |
| Empirical tails and calibrated ensembles | Feature tail rank (1+# calibration scores ≥ s)/(n+1); calibrate final aggregate on separate benign blocks. Reserve separate selection days for weights or group-max rules. Overlapping windows undermine exchangeability and independent-tail interpretations. | Moderate. Compare component-wise tails, signed or two-sided rules and group-balanced mean at fixed false cases/hour. |
| Drift monitoring and cautious online updating | EWMA m_t=(1−λ)m_(t−1)+λx_t after scoring; monitor daily tail fractions, unseen peers and volume by role. Trusted maintenance windows/feedback enable delayed updates. Unlabeled adaptation can absorb attacks. | Moderate; constant state per stratum. Shadow frozen model, inject recorded shifts by replay, verify alarms and rollback before promotion. |
| Seasonality / time series | Fit robust hourly role baselines or count regression E[N]=exp(role+hour+weekday), with overdispersion if variance exceeds mean. Requires several comparable weeks and availability times. | Moderate. Rolling-origin evaluation including holidays, shifts and maintenance. Five capture days cannot support weekly claims. |
| Covariance / Mahalanobis | D²=(x−μ)ᵀΣ⁻¹(x−μ); shrink Σ toward diagonal to prevent singularity from related features. Avoid chi-square interpretation for mixed, clipped data; calibrate empirically. | Moderate for small d, O(d²) per score. Compare against removal/grouping of correlated features. |
| Isolation Forest, LOF, one-class SVM | Isolation depth, local neighbor-density ratio and kernel boundary respectively. Scale features using train data. Forest already screened, with only 0.15% development macro recall; revisit after correcting inputs. LOF novelty scoring and kernel SVM require representative sampling. | Forest moderate, full neighbor/kernel fits expensive on millions of overlapping rows. Benchmark only if residual error suggests nonlinear structure; include MAD, ordinary z and simple signed thresholds first. |
| Graph and sequential extensions | Model first-seen directed role/service edge and historical fanout before richer graphs. Smooth edge probabilities; estimate interarrival variation per recurring peer. Multi-step sequence models require sufficient comparable histories. | Moderate to high, sparse-edge state and churn. Test source-disjoint and time-disjoint cases; no evidence supports a larger neural architecture. |

**Defensible evaluation framework.** Pre-register available telemetry, operating population, start/end/export time, hypotheses and candidates. Use early benign blocks for fitting, separate time for early stopping, benign calibration blocks for thresholds, labeled development days for choices, then a later untouched test with all labels sealed. Keep raw immutable IDs and source-file hashes, reconcile duplicate exporters before projection, test tie permutation and order by completion. Define cold-start, missing labels and reset policy before testing. Monitor contamination and use both target-benign and all-benign-window sensitivity runs. Stratify by role, hour, sensor, unknown host and family; repeat across independently collected weeks/sites. Repeated seeds estimate optimization variability; bootstrap host/day or incident blocks for uncertainty and show family counts. A single small family or a handful of capture days limits interval precision.

Evaluate four claims separately: same-environment resampling tests interpolation and risks duplicate windows; later days test temporal stability; frozen cross-site deployment tests transfer of all fitted parameters; local benign refitting tests portability of the method with an onboarding cost. Add a threshold-only transfer arm. Never train on the period used to report the new site. For ablations freeze row IDs and context, refit affected training components, recalibrate every threshold and compare (i) peer literals vs role/OTHER, (ii) bytes vs counts, (iii) NLL, (iv) concentration/repeat groups, (v) all single-feature removals, (vi) time/role/direction and (vii) covariance-aware scoring. Compare both matched FPR and matched analyst workload. Report raw/deployed TP/FP/TN/FN, precision, recall, FNR, F1, macro recall, ROC and AP with prevalence, precision@K per shift (tie policy), false alerts/hour and per 10k benign, cases/host/day, fraction unscored and time to first qualifying case. Measure ingest-to-alert p50/p95/p99, sustained throughput and peak RSS with timestamps, cold/warm states and concurrent entities. Keep protocol development separate from the final frozen evaluation.

## 8. SOC workflow and target architecture

Normalize Zeek originator/responder addresses and ports, duration, service, bytes, packets and conn_state; retain UID for investigation. For NetFlow/IPFIX account for exporter templates, sampling, unidirectional vs biflow records, active timeout and repeated exports. Firewall allow/deny is a policy outcome, not authentication success. Require vendor-specific outcome and NAT mappings. These adapters are proposed; the existing HTTP endpoint consumes clean JSON. A first integration can emit durable newline-delimited JSON, then map endpoints to Elastic ECS or wrap records for Splunk HEC with scoped credentials and retry-safe IDs. [Zeek connection log](https://docs.zeek.org/en/current/reference/logs/conn.html) · [IPFIX standard](https://www.rfc-editor.org/info/rfc7011/) · [Elastic source fields](https://www.elastic.co/docs/reference/ecs/ecs-source) · [Splunk HEC](https://help.splunk.com/en/splunk-enterprise/get-started/get-data-in/9.4/get-data-with-http-event-collector/set-up-and-use-http-event-collector-in-splunk-web)

A proposed alert contract includes `case_id, event_id, sensor, source, destination, initiator_role, asset_role, service, start, end, available_at, received_at, first_seen, last_seen, count, baseline_scope, baseline_support, score, threshold, raw_crossing, suppression_reason, model_digest, schema_version, evidence_refs`. Include component name, observed value, reference median/scale and signed direction; expose the exact aggregate. Keep evidence access controlled. Severity should combine independently validated asset impact and evidence confidence. An analyst can verify a spike, inspect related flows and hosts, check a change ticket or auth logs, and record a disposition. Aggregate repeated crossings into a case while retaining every event and the first alert; suppressing individual flow labels can destroy measured flow recall even when case recall is preserved.

Maintenance, patch rollout and new services warrant time-limited, scoped exceptions with expiry and post-change review. Servers and workstations need different peers and traffic schedules; role pooling improves sparse coverage but can hide a compromised outlier in a broad group. Previously unseen devices need an explicit fallback and denominator. Nightly adaptation handles gradual legitimate change but can normalize persistent compromise. Low-volume attacks need longer peer histories or independent endpoint/authentication evidence. Track dropped/late events, lag, invalid schema, unknown/OTHER rates, evictions, bytes missing, score distribution, alert queue size and analyst dispositions by version.

```mermaid
flowchart LR
    A["Sensors and research adapters"] --> B["Validated flow with raw ID, roles and availability time"]
    B --> C["Partitioned ordered event stream and replay store"]
    C --> D["Source and destination histories, count and time windows"]
    D --> E["Shared feature computation"]
    E --> F["Frozen behavioral or optional NLL scorer"]
    G["Train, development and calibration manifests"] --> H["Versioned parameters, schema and policy"]
    H --> F
    F --> I["Raw score, coverage and evidence"]
    I --> J["Case grouping and durable output"]
    J --> K["Analyst, SIEM and dispositions"]
    I --> L["Drift and operational monitoring"]
    C --> M["Sealed chronological and cross-site evaluator"]
    H --> M
```

## 9. Scorecard

Scores assess engineering evidence at this revision. Production outcomes without supporting observations remain unverified.

| Category | /10 | Evidence |
|---|---:|---|
| Statistical correctness | 6 | Reasonable empirical cutoff and MAD handling, unit defect in time-dependent comparisons and correlated windows. |
| Mathematical sophistication | 7 | Conditional categorical model, robust multifeature baseline, policy and transfer experiments; limited dependence modeling. |
| Feature engineering | 5 | Useful complementary features; time, exact service, direction and outcomes lost. |
| Data integrity | 5 | Hashes and split counts, timestamp corruption and ambiguous ordering. |
| Experimental methodology | 6 | Explicit time splits, ablation and negative results; historical selection order compromised. |
| Detection effectiveness | 5 | Strong CICIDS burst families, weak Bot and transfer results; production effectiveness unverified. |
| False-positive management | 4 | Daily analysis is strong; 4% aggregate test FPR and no validated case workflow. |
| Generalizability | 3 | Independent network stress test fails; method after local refitting unverified. |
| Explainability | 8 | Exact component deviations and historical context; model saliency alone cannot attribute malicious intent. |
| Software architecture | 7 | Versioned bundle and bounded state; duplicate scoring paths and WSGI initialization issue. |
| Code quality | 7 | Clear runtime boundary and parity tests; coercion and time defects span modules. |
| Testing and reproducibility | 7 | 169 passing tests, local weights verified; unlocked closure, CI archive optional, full refit unverified. |
| SOC applicability | 4 | Local interactive investigation works; integrations and workload management unverified. |
| Production readiness | 3 | No demonstrated durable delivery, multi-worker state contract or operational SLO. |
| Technical portfolio value | 8 | Honest failed transfer, detailed ablation, data lineage and full serving path distinguish the project. |
| Overall | 6 | Credible research and engineering prototype with identifiable correctness and external-validity gaps. |

## 10. Prioritized roadmap

Hours are estimates for one developer, excluding data collection, waiting for new time periods and analyst labeling. Each phase has an observable completion condition.

| Phase / priority / effort / difficulty | Work and dependencies | Benefit, acceptance and validation |
|---|---|---|
| 1 / P0 / 12–24 h / moderate | D1, D4, D5. Shared temporal contract, typed adapters, cooldown commit rule. Needs raw samples and unit fixtures. | Correct chronology, rates and state. Same fixture produces expected calendar time, rate, suppression and score across CLI/API and all timestamp units. |
| 1 / P0 / 12–22 h / moderate | D3, R1, M3–4. Immutable split IDs, label policy, duplicate/coverage ledger, schema signature and early-stop separation. | Every row accounted for, train features invariant to future mutations. CI fails mismatched resume and unknown truth in calibration. |
| 1 / P0 / 3–6 h / low | D2. Working factory and model-aware readiness. Requires released artifact. | Documented WSGI and normal CLI both score after warm-up in fresh processes. |
| 2 / P1 / 16–32 h / moderate | M5. Package inference-free seven-feature score; compare single/group removals and temporal/directional features with golden data. | Model-free replay matches frozen variant and separately measured latency improves; promote only on preregistered validation criteria. |
| 2 / P1 / 14–28 h / moderate | M2, M4. Role fallback, cold coverage, case grouping. Needs role metadata and labeled episodes. | Show false cases/analyst-hour, incident recall and earliest detection for both raw and grouped alerts. |
| 3 / P1 / 24–48 h / moderate | Seal later time blocks, capture raw IDs/availability, reproduce candidate, cooldown and drift studies after unit repair. Benchmark baselines and all four validation regimes. | Publish hashes, raw/deployed counts, paired uncertainty, precision@K and timing/RSS with enough data to regenerate tables. |
| 4 / P2 / 16–32 h per shortlisted experiment / moderate–high | Try pooled counts, conditional entropy, covariance shrinkage or monitored EWMA only against a named residual failure. Requires Phase 3 baseline and enough history. | Retain an addition only on blocked comparisons at agreed budget with tolerable latency and subgroup losses. Require rollback for updates. |
| 5 / P1 for pilot / 30–60 h / moderate–high | R2–4. Ship one real adapter first, durable case output, auth, telemetry, pinned builds and one SIEM sink. | Replay known logs through real adapter, restart and redeliver without lost/duplicate cases, validate sink fields and operator access, publish measured load envelope. |

**Five highest-value improvements in development order:** correct and test time units and availability; reconcile ground truth and event coverage; preregister a fresh chronological evaluation; ship and benchmark the behavioral-only scorer with direction/time features; group detections into evidence-preserving cases and measure analyst workload. Fix the documented service launch immediately alongside the first item.

**Five largest weaknesses:** corrupted time-dependent diagnostics; reference test consulted in historical decisions; dataset order, identity and warm-up make flow scores overstate independent evidence; the shipped model adds cost and harms the available ablation; site-specific calibration and weak semantics leave both excessive benign alerts and missed low-volume activity.

**Portfolio and interview assessment.** For detection engineering and SOC roles, defend one investigated false-positive cluster, its alternative explanations and how an analyst would resolve it. For security engineering and security software roles, demonstrate typed input, a reproducible artifact, failure isolation and restart-safe ingest. For security data science and ML engineering, lead with the lost baseline comparison, temporal leakage audit, class-conditional failures and measured cost of serving. Expect questions such as “When were the bytes known?”, “What exactly is the unit of recall?”, “How can UNK be zero when every peer is unfamiliar?”, “What happens to precision at our prevalence?”, “Why 30 overlapping windows?”, and “Under what measured condition would you remove the Transformer?” The most professionally distinctive next result would be a reproducible time-correct replay on an independent sensor with a fixed analyst budget, case-level evidence and a simple model that earns its place. Another dashboard, larger network, or additional unbenchmarked algorithm adds little to that demonstration.

## Appendix. Reproduce the frequency benchmarks

Save the following code as `frequency_benchmarks.py` and run `python -B frequency_benchmarks.py .` from the repository root with the project environment active and `data/cicids_clean.csv` available.

```python
"""Run with the repository virtualenv: python -B frequency_benchmarks.py REPOSITORY."""
import sys
from pathlib import Path

import numpy as np
import pandas as pd

repo = Path(sys.argv[1]).resolve()
sys.path.insert(0, str(repo))
from benchmark_metrics import (
    attack_family_recalls, calibrate_threshold, diagnostic_metrics, frozen_operating_point,
)
from datasets import cicids_day_split

events = pd.read_csv(repo / "data" / "cicids_clean.csv")
events["timestamp"] = pd.to_datetime(events.timestamp, utc=True)
events = events.sort_values(["entity_id", "timestamp"]).reset_index(drop=True)
train, dev, test = cicids_day_split(events)
eligible = train.entity_id.map(train.entity_id.value_counts()).ge(10)
train = train[eligible & train.Label.eq("BENIGN")]
train = train.iloc[:int(0.9 * len(train))]
services = {value: i for i, value in enumerate(sorted(set(train.event_type)))}
hosts = {value: i for i, value in enumerate(sorted(set(train.entity_id)))}
k = len(services) + 1
h = len(hosts) + 1


def encode(frame):
    frame = frame.sort_values(["entity_id", "timestamp"])
    target = frame.event_type.map(services).fillna(k - 1).to_numpy(dtype=int)
    entity = frame.entity_id.map(hosts).fillna(h - 1).to_numpy(dtype=int)
    rank = frame.groupby("entity_id", sort=False).cumcount().to_numpy()
    return target, entity, np.roll(target, 1), rank, frame.Label.to_numpy()


target, entity, previous, rank, _ = encode(train)
counts = np.zeros((h, k), dtype="int64")
pairs = np.zeros((h, k, k), dtype="int64")
np.add.at(counts, (entity, target), 1)
within_host = rank > 0
np.add.at(pairs, (entity[within_host], previous[within_host], target[within_host]), 1)
prior = (counts.sum(axis=0) + 0.5) / (counts.sum() + 0.5 * k)
frequency = (counts + 20 * prior) / (counts.sum(axis=1, keepdims=True) + 20)
pooled_pairs = pairs.sum(axis=0)
backoff = (pooled_pairs + 20 * prior) / (pooled_pairs.sum(axis=1, keepdims=True) + 20)
transition = (pairs + 20 * backoff) / (pairs.sum(axis=2, keepdims=True) + 20)


def score(frame):
    target, entity, previous, rank, labels = encode(frame)
    eligible = rank >= 16
    probs = [frequency[entity, target], transition[entity, previous, target]]
    return [-np.log(p[eligible]) for p in probs], labels[eligible]


dev_scores, dev_labels = score(dev)
test_scores, test_labels = score(test)
for name, calibration, held_out in zip(("frequency", "transition"), dev_scores, test_scores):
    threshold = calibrate_threshold(calibration[dev_labels == "BENIGN"], 0.01)
    families = attack_family_recalls(test_labels, held_out, threshold)
    print(name, frozen_operating_point(test_labels, held_out, threshold))
    print("Macro recall", np.mean(list(families.values())), diagnostic_metrics(test_labels, held_out))
```
