.PHONY: train train-cicids rebaseline results test serve demo select ablate drift explain-fp

# Quick run on the tiny synthetic sample (no attack labels, so no detection metrics)
train:
	python new.py --train_csv data/train_data.csv --plot

# Reference CICIDS2017 run behind the README results (GPU recommended)
train-cicids:
	python new.py --train_csv data/cicids_clean.csv --train_format clean \
	  --seq_len 16 --step 1 --min_events_per_entity 10 \
	  --split_mode cicids_days \
	  --dst_top_n 200 --bytes_num_buckets 8 --epochs 20 \
	  --train_only_label BENIGN --alert_score combo_score --target_fpr 0.01 --plot

# Retrain seeds 42-44 and regenerate every published result, the summary, and the README tables.
# Resumable while inputs match $(REBASELINE_OUT)/inputs.json; stops if data or scoring code changed.
# Clean rebuild into a new directory: make rebaseline REBASELINE_OUT=outputs/runs/rebaseline-YYYYMMDD
rebaseline:
	REBASELINE_OUT=$(or $(REBASELINE_OUT),outputs/runs/rebaseline) bash scripts/rebaseline.sh

# Regenerate README results tables from the consolidated benchmark summary
results:
	python scripts/render_results.py --summary outputs/benchmark_summary.json

test:
	python -m pytest tests -q

serve:
	python backend.py

demo: serve

# Development-only candidate selection with the frozen bundle
select:
	python scripts/select_candidate.py --csv data/cicids_clean.csv \
	  --bundle models/detector_bundle --out outputs/runs/candidate_selection/seed-42-rerun

# NLL-feature ablation with the frozen bundle
ablate:
	python scripts/ablate_nll.py --csv data/cicids_clean.csv \
	  --bundle models/detector_bundle --out outputs/runs/ablation/seed-42

# Per-day threshold drift study with the frozen bundle
drift:
	python scripts/threshold_drift.py --csv data/cicids_clean.csv \
	  --bundle models/detector_bundle --out outputs/runs/threshold_drift/seed-42

# Per-day false-positive breakdown with the frozen bundle
explain-fp:
	python scripts/explain_false_positives.py --csv data/cicids_clean.csv \
	  --bundle models/detector_bundle --out outputs/runs/false_positives/seed-42
