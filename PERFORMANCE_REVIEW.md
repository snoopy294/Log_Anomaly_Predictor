Performance review of commit `c4c0ea14`, performed December 11, 2026.

**Result: five stages have parity-checked prototypes exceeding 20× on the measured workloads. A 20× end-to-end detector speedup has NOT been demonstrated. Production code and trained artifacts were not changed.**

The deliverable is a review, executable optimization experiments, and raw timing evidence. The prototypes are deliberately outside production paths. They are not drop-in replacements: production integration still needs empty-input handling, chunking, state/suppression preservation, and broader boundary tests.

**Implementation status (follow-up commit)**

The five stages that exceeded 20× are now in production code. Each new path is pinned to the code it replaced by `tests/test_performance_parity.py`, which keeps the old implementations as oracles. All 169 tests pass. Speedups below are production HEAD (`c4c0ea14`) versus the new code, median of five runs on the machine described further down. Repeated runs varied by roughly ±20%.

| Stage | Change | Measured | Parity |
|---|---|---:|---|
| Label normalization | `datasets.normalize_labels`, used by `adapt_unsw_nb15` | 203× (whole adapter: 17×) | Identical labels; infinite numeric label still raises |
| Cooldown suppression | `suppression_masks` reads columns into arrays once | 168× | Identical masks, including NaT, allowlist and all timestamp units |
| Recall-only evaluation | `attack_family_recalls`, used by candidate selection and threshold drift | 150× | Bit-identical recalls; NaN scores still raise |
| Window features | `DetectorRuntime.compute_window_features_batch`, chunked, fed to `score_event` by `score_events_batched` | 47× (feature stage) | Bit-identical features and tokens |
| Sequence construction | `make_sequences_from_events` over contiguous entity runs | 22.6× at step 1, 18–19× at step 3 | Identical arrays and dtypes |

Whole offline scoring (`score_events_batched`, real model, 5,000 CICIDS rows) is about **1.6×** faster with output identical to the previous code. The per-event replay loop still dominates, as the free-NLL bound below predicts. Two behavior fixes came with the change: batched scoring now matches live scoring when index labels repeat (it silently mismatched NLLs before), and it groups entities by `str(entity_id)` as the live runtime does. `scripts/performance_review.py` now takes its sequence and suppression baselines from `c4c0ea14`, so its comparisons still measure the pre-optimization code.

**Measured findings, ordered by practical importance**

Timings below are medians, in milliseconds, for the entire named workload, not per row. Every comparison checked outputs before timing. “20×” refers only to the stated stage. These ratios must not be multiplied together to predict pipeline performance.

| Priority | Finding and source | Workload | Existing → prototype | Speedup | 20× status |
|---|---|---|---:|---:|---|
| P1 | Recompute overlapping window features, `detector_bundle.py:296` | First 5,000 CICIDS rows; tokenization included | 498.10 → 15.58 ms | **31.96×** | Met for feature stage |
| P1 | Scalar pandas conversion for every UNSW label, `datasets.py:17,72` | First 20,000 UNSW rows | 654.35 → 5.22 ms | **125.45×** | Met for label stage |
| P1 | Python objects and per-entity DataFrames in sequence construction, `new.py:477` | First 200,000 CICIDS rows, step 1 | 2,123.88 → 94.21 ms | **22.55×** | Met for default sequence stage |
| P2 | Compute AUCs that callers discard, `benchmark.py:161`, `scripts/threshold_drift.py:64` | 100,000 synthetic labels, 12 attack families | 411.30 → 9.57 ms | **42.97×** | Met for recall-only stage |
| P2 | Construct a pandas row for every threshold crossing, `benchmark_metrics.py:178` | 50,000 crossings, four entities, cooldown 300s | 1,893.10 → 14.87 ms | **127.28×** | Met for suppression stage |
| P1 | Eager model execution, `detector_bundle.py:408` | Real bundle, one window | 29.02 → 2.51 ms | 11.55× | Below target |
| P1 | Eager batched inference and full-vocabulary host copy, `detector_bundle.py:355` | Real bundle, 512 windows | 90.27 → 41.47 ms | 2.18× | Below target |
| P2 | Scan full event frame for each alert packet, `new.py:295` | 200 selections from 200,000 CICIDS rows | 730.52 → 133.89 ms | 5.46× | Below target; excludes CSV I/O |
| P2 | Recount peer novelty each event, `benchmark.py:71` | 100,000 events, width 128, 10,000 possible peers | 638.85 → 136.96 ms | 4.66× | Below target |
| P3 | Python byte-frequency loop, `experiments/malware_tabnet_keras.py:100` | 1 MiB synthetic bytes | 31.15 → 4.52 ms | 6.89× | Below target; experimental path |

The five passing stage comparisons also exceed 20× using the conservative ratio `minimum recorded baseline / maximum recorded prototype`. This is evidence across these repetitions, not a confidence interval or a guarantee on other hardware or inputs. Step 3 sequence construction measured **19.92×**, so the sequence result is not an unconditional 20× claim.

**1. P1 — Offline replay repeats tokenization and feature work after batching inference.**

At `detector_bundle.py:344`, batch preprocessing already tokenizes each event. Replay then computes context IDs at line 402 even when NLL is supplied, and `_window_features` tokenizes the context and target again at line 298. With context length 16, that is 34 token computations per scored event during replay alone. Every overlapping window also repeats byte logarithms, uniqueness calculations, and scalar NumPy clipping. Ablations call `feature_contributions` again through `_score_features` at line 443.

The measured prototype sorts once, vectorizes token construction, identifies entity boundaries, and computes valid context-plus-target features in arrays. It matches the original eight feature values within 1e-12 on the sample. A first prototype that merely tokenized once but retained per-group work achieved only 12.07×; the contiguous version achieved 31.96×.

Recommended implementation: share token and feature arrays between batch inference and offline replay; reuse contribution values for ablations. Keep causal suppression/state updates in timestamp order. For live serving, retain each event's token and log-byte value in bounded entity state instead of retokenizing its history. The offline prototype does not establish a 20× live latency or complete scoring speedup.

Integration must preserve stable timestamp ties, warm-up, raw peer identities, unknown tokens, exact threshold decisions, existing runtime context, entity eviction, allowlists, cooldowns, and output row identity. Do not assume DataFrame index labels are unique. Do not round feature values without checking resulting alerts. Bound temporary arrays by chunks; the experimental vectorized feature implementation intentionally uses only 5,000 rows.

**2. P1 — UNSW normalization creates millions of one-element pandas Series.**

`normalize_label` calls `pd.to_numeric(pd.Series([numeric_label]))` for every row. `adapt_unsw_nb15` invokes it in a list comprehension over the full release. The prototype converts the numeric column once, normalizes label text once, and applies masks. This removes a pandas allocation/conversion for each event.

The 125.45× result is for normalization, not CSV reading, sorting, or the entire adapter. Missing values and representative fractional/nonnumeric labels also passed explicit parity checks. The local UNSW file has uppercase `Label`, while the adapter checks lowercase `label`; this benchmark intentionally follows current adapter behavior and supplies missing numeric labels. Any decision to change column handling should be treated as a separate semantic change. Infinite numeric labels and arbitrary object inputs are outside this prototype's validated contract.

**3. P1 — Sequence construction spends time building Python lists and thousands of groups.**

`new.py:492` appends a window view and five scalar/object values for every sequence, then stacks/copies the lists. Replacing only that inner loop with per-group sliding windows achieved 2.83×. Removing per-group DataFrame processing as well, using contiguous entity boundaries and a target-position mask, achieved 22.55× at step 1. The sort, token mapping, output arrays, labels, timestamps and row IDs are all included in timing and parity checks.

The step-3 result of 19.92× remains below target; it must not be rounded into a pass. The prototype's output layout still costs O(N × sequence_length) if a materialized training matrix is required. A streaming training input design could reduce memory further, but its training throughput and shuffle semantics were not measured.

**4. P2 — Candidate selection and drift studies calculate unused ranking metrics.**

`per_attack_metrics` sorts/calculates ROC-AUC and average precision for each attack family against the benign population. Candidate selection needs only recalls for its macro score; threshold drift also discards those ranking metrics, and repeats the call for three policies per day and score. The prototype factorizes labels, counts support/hits and returns exactly the same family recalls. That is 42.97× faster for the measured mixed-label frame.

Add a recall-only helper or an explicit `include_ranking=False` mode for those consumers. Keep the full calculations in published per-family reports that actually expose AUCs. Ranking metrics are threshold-independent and can be reused across policies when needed. Do not improve timing by silently dropping required report fields.

**5. P2 — Cooldown suppression uses expensive row access inside a serial loop.**

`suppression_masks` calls `frame.iloc[pos]` and `timestamps.iloc[pos]` for each candidate. Extract entity and timestamp arrays once, then retain the existing sequential last-accepted-alert algorithm. This measured 127.28×, including array conversion, with identical raw and kept masks. Do not replace it with a simple adjacent timestamp difference: rejected alerts must not reset the cooldown.

This workload has many threshold crossings. The benefit falls when crossings are sparse. Suppression is disabled in the released serving policy, so this improves policy evaluation and enabled cooldown workloads, not every deployed event. Production integration needs allowlist, timestamp-boundary and missing-time tests in addition to this no-allowlist fixture.

**6. P1 — Serving and offline runtime do not reuse the training pipeline's compiled inference approach.**

`new.py:690` already uses `tf.function` and gathers target probabilities on-device. `DetectorRuntime` instead calls the model eagerly and copies all vocabulary probabilities back before selecting a target. The loaded bundle has 11,258 outputs: a 512-row float32 probability array is 23,056,384 bytes, versus 2,048 bytes for 512 selected probabilities. This is an **11,258× reduction in returned elements**, not an equivalent time reduction; the dense output still has to be calculated.

A stable-shape compiled function gives 11.55× batch-one inference speedup and graph-plus-gather gives 2.18× batch-512 throughput improvement. Setting TensorFlow inter/intra-op threads to one in a fresh process gave 14.86× batch-one improvement relative to eager execution with the same thread setting, but only 1.58× for batch 512. Do not set one thread globally based on the single-event result.

Real `score_events_batched`, including preprocessing and replay, improved only **1.28×** with compiled inference. Exact context deduplication also failed to help beyond graph compilation on the measured 512-window sample: all 512 contexts were unique; the dedup prototype achieved 1.70× versus eager, slower than graph-plus-gather's 2.18×. Repeated-context caching remains workload-dependent, not a general 20× solution.

The 177.31× serial-to-batch model benchmark is a useful throughput comparison, but is **not a new optimization for the main offline path**, which already batches, and is not batch-one request latency. A live microbatcher would require queue/latency and per-entity causality work that was not tested.

**7. P2 — Alert export repeatedly scans and sorts the full data.**

`export_alert_packets` already sorts and assigns positions once, then filters every row again for every alert. Build an entity index once and lazily prepare only entities that actually have alerts; slice the existing target positions. The measured implementation includes index construction and preserves the original second sort's tie order. It achieved 5.46× for selection only. An initial eager cache of every entity was slower than the original; this is why “use groupby” alone is not a sufficient recommendation.

CSV writes and manifest serialization were not benchmarked. Whole-export speedup will be lower if those dominate. Larger frames or more exported alerts may improve the indexing payoff, but no 20× export claim is supported by this experiment. `plot_entity_timelines` has a similar repeated whole-frame scan, capped at 50 entities by default.

**8. P2 — Peer novelty is O(N × window_width), and a naive replacement regresses common inputs.**

`_peer_window_stats` shifts lists with `pop(0)` and scans the distinct current peers each event to count novel peers. Maintain current/history overlap incrementally, using ring positions or deques. The tested incremental-count prototype gives 4.66× for high cardinality but **0.81×** for four peers: it is slower on low-cardinality traffic. A compiled integer-array implementation is an untested next candidate. Neither asymptotic complexity nor this failed Python attempt proves that 20× is impossible.

`multi_timescale_features` also constructs token and port one-hot/cumulative arrays proportional to N × cardinality. CICIDS has few event types, but the general `proto_port` UNSW scheme can have far more. A bounded-window representation would remove that cardinality-driven memory risk. This memory finding was established from allocation shapes; no full high-cardinality OOM experiment was run.

**9. P2 — Whole-dataset materialization and quadratic window temporaries limit scaling.**

`DetectorRuntime.compute_nll_batch` concatenates all context windows before chunking inference (`detector_bundle.py:350`). At 2.54 million windows and width 16, that int32 matrix alone is about 162.6 MB; target/index arrays, NLL dicts, sorted frames and record dicts are additional. `score_events_batched` materializes all records and all result dicts. Model batching therefore does not imply bounded pipeline memory.

`new.py:534` constructs a `chunk × width × width` boolean equality tensor. Its default chunk of 100,000 needs 28.9 MB for width 17, but **1.6641 GB** for width 129, before reduction outputs and other arrays. `make_window_features` also concatenates three complete window matrices. Chunk before expansion and investigate incremental histograms or per-row sorted runs. The experimental vectorized review code is not a solution to these large-frame memory limits.

`scripts/assemble_unsw_full.py:36` loads all four parts and concatenates them before writing. Read/write chunks while preserving header/BOM behavior. Zero-shot scoring reads all 49 source columns despite requiring only a subset. These are confirmed unnecessary allocations/I/O, but there is no measured 20× wall-clock result or proof that 20× cannot be achieved for these paths.

**10. P2 — Repeated inference and duplicated analysis runs waste work, but reuse alone is not a 20× mechanism.**

`new.py:1125–1189` evaluates a split, computes NLL for summary metrics, computes it again for plots/calibration, then recomputes model outputs for top-k alert reporting. In the standard internal-test path, validation and internal test each incur four full forward traversals; training incurs two after fitting. Retain NLL and calculate the required metrics/top-k in a shared pass. Validation window features are also constructed twice (`1200`, `1232`). Keep required all-row top-k output semantics unless explicitly changing the report contract.

The ablation, drift and false-positive scripts separately replay the same development-plus-test stream. Persist a shared scoring artifact keyed by dataset content, bundle hashes, preprocessing/schema, causal ordering and requested fields. Do not reuse artifacts across different stream boundaries or policies.

The equal-cost forward-work model bounds four-to-one traversal reuse at 4×; three identical scoring runs consolidated into one are bounded by 3× for that shared stage. Other work makes the total gain smaller. These are bounds for the **reuse-only proposal**, not proof that the underlying inference algorithm cannot improve by 20×. Unequal per-pass costs require profiling before translating traversal counts into wall-clock bounds.

**11. P2/P3 — Training architecture and benchmark measurement require separate treatment.**

`new.py:618` sets `MultiHeadAttention(key_dim=d_model)` with four heads. With d_model=64 this uses 64 dimensions per head, versus 16 for a conventional total attention width of 64. Reducing it changes architecture and saved weights; it is not a semantics-preserving optimization of the released bundle. The attention projection/matmul work affected by this dimension change falls roughly fourfold, while other layers remain. Retraining, calibration and detection-quality evaluation are required; a 20× training claim is unproven.

One-hot training labels and the full softmax scale with vocabulary. A sparse label-smoothed loss could reduce target allocation, but must preserve the existing smoothed objective, metrics and gradients. Training already uses batching and prefetching. No epoch-level benchmark, retraining, mixed-precision accuracy experiment, or GPU benchmark was performed.

The default latency benchmark runs 10,000 eager batch-one calls (`new.py:1296` area), which alone can consume minutes on this CPU. That is measurement cost, not user-event throughput. Its batch callback retains all output tensors in a list and the generic benchmark does not explicitly synchronize GPU outputs. Use a representative, synchronized benchmark with bounded retained outputs; keep sample counts and uncertainty explicit. The measurements in this review force NumPy materialization and report medians, not reliable p95/p99 estimates from 20 observations.

**12. P3 — Smaller serving, dashboard, auxiliary and startup costs.**

| Area | Observation | Next step / 20× status |
|---|---|---|
| `backend.py:316–320` | Every stats poll reopens and parses offline metrics JSON | Cache with explicit refresh/mtime policy; endpoint improvement unmeasured |
| `backend.py:414` | Full argsort for top-k predictions | Partial selection or device top-k; preserve tie behavior; whole endpoint still includes inference; 20× unproven |
| `backend.py:123` | Scan up to the retained hour count under a global lock on every event | Prune at hour transitions; contention not profiled; 20× unproven |
| `backend.py:165` | Materialize all retained alerts before slicing requested limit | `islice` over reverse iterator; default bound is 1,000 alerts; whole request improvement unmeasured |
| `frontend.html:13,499,517,869` | Browser Babel compilation, repeated icon scan, four polling requests every five seconds including static schema | Precompile assets, fetch schema on load/version change, prevent overlapping polls; no browser startup/render benchmark, so no numeric claim |
| `experiments/malware_tabnet_keras.py:96` | Python per-byte entropy counting | NumPy histogram prototype gives 6.89×; whole PE extraction also includes hashing and parsing, unmeasured |
| `cicids_into_clean.R` | Per-row `mapply` protocol mapping | Vectorize or use existing vectorized Python adapter; R performance not measured |
| `run.bat`, `run.sh` | Repeat dependency-install/check work on launch/setup | Separate bootstrap from routine serve; network/package state makes timing workload-dependent; no 20× claim |

The converter's main Python mappings are already vectorized. Hashing is already streamed in chunks and serves artifact integrity; removing verification is not an acceptable speed optimization. Consolidation/rendering operate on small summaries, and no significant scaling bottleneck was established there. Saliency already caches its model clone; removing its lock without redesigning mutable embedding overrides would be unsafe. The R replay example intentionally makes serial HTTP calls; throughput changes require an actual batch API, not just a client loop rewrite.

**What the evidence can and cannot prove about 20×**

For a fixed workload, write total time as `T = U + O`, where U is work the proposal leaves unchanged. Even infinitely fast optimized work gives `speedup <= T/U`. A necessary condition for 20× is `U <= 0.05*T`. This is the precise scope in which an impossibility argument can be made.

The free-NLL experiment precomputes the exact NLL map outside timing, then makes batch NLL computation return it at effectively zero cost. It preserves actual replay and yields identical scored output. Default-thread medians were **239.88 ms baseline and 94.52 ms replay**, an idealized speedup of **2.54×**. With one TF thread, the result was **2.27×**. Even the most favorable recorded default baseline divided by the fastest oracle sample is under 3.5×. Thus, on this sample, changing only batch NLL computation cannot plausibly deliver 20× while replay remains as measured. This is an empirical unchanged-work bound, not a hardware-independent mathematical lower bound on replay.

The traversal-count and three-run reuse bounds above also rule out 20× for those narrowly defined reuse-only changes under their stated cost model.

For batch-one inference, alert export, peer novelty, nondefault sequence strides, memory redesign, entropy, frontend, and training, **20× remains unresolved**. The evidence records attempted improvements and limits; it does not prove that every possible algorithm, compiler, cache, accelerator or workload change must fail. Claiming such a proof would be false. A universal impossibility proof would require a specified machine, output/accuracy contract, workload and admissible algorithms, plus a genuine lower bound. “I tried one optimization” is not that proof.

**Reproduction, validation and scope**

- Raw timing JSON is not committed; regenerate it with the commands below. Timings vary between runs and machines (a rerun of the suppression case measured 116× against the 127× reported here).
- Executable prototypes: `scripts/performance_review.py`. Run `python scripts/performance_review.py --out performance-review-results.json`; or use `--suite cpu`, `--suite model`, `--suite extra`. For the threading comparison, run `--suite model --threads 1 --out performance-review-model-threads1.json` in a fresh process.
- Each case warms both paths, checks parity, then alternates timing order. Usually three timed samples per path; model batch cases use five and batch-one uses twenty. Raw samples, source hashes, environment and real bundle hashes are retained in JSON. They show real timing noise; no statistical confidence claim is made.
- Machine: native Windows, Intel Family 6 Model 197 CPU; Python 3.11.9, NumPy 2.4.2, pandas 3.0.1, TensorFlow 2.21.0, Keras 3.15.1. TensorFlow listed only CPU. No performance result is asserted for GPU/WSL or another machine.
- Sequence tests compare all six arrays exactly. Feature tests use 1e-12 tolerances; label and cooldown outputs match exactly. Model outputs use floating tolerances (rtol 2e-4, atol 1e-7); full scorer comparisons also check row structure, flags and nonnumeric fields on the sample. These are not exhaustive threshold-boundary tests.
- Data loading and model loading are outside individual timing cases. Sort/tokenization/index setup is included where stated. Data are local prefixes, not statistically representative samples of every attack/day. No full multi-million-row optimized scoring run or epoch-level training run was performed. Synthetic inputs are identified in the table/script.
- Existing suite: **156 passed**, 21 Keras/NumPy deprecation warnings, 16.10s. No production functions, bundle thresholds, model weights, published detection results or dataset files were modified.
- Static review covered production Python modules, all CLI scripts, the dashboard, both R files, the experimental malware pipeline, launch/build/dependency/CI files and relevant tests. Static coverage is not equivalent to profiling every execution path.

Recommended implementation order: share offline feature/token arrays; vectorize labels and sequences; remove discarded ranking work and pandas row access; then introduce compiled inference with separate batch-one/throughput tuning. Measure the complete pipeline after integrating these changes. Accept a 20× whole-system claim only after an end-to-end comparison preserves the agreed outputs on representative workloads.
