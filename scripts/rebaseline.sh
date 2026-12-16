#!/bin/bash
# Rerun every published CICIDS2017 result on the timestamp-fixed CSV.
# Resumable: each step is skipped if its final output already exists, but only
# while the inputs (data and scoring code) match the stamp in $R/inputs.json;
# otherwise the run stops instead of mixing stale outputs with new ones.
# Clean rebuild: REBASELINE_OUT=outputs/runs/rebaseline-<date> bash scripts/rebaseline.sh
set -e
export PYTHONUNBUFFERED=1
PY=${PYTHON:-python}
CSV=data/cicids_clean.csv
UNSW=data/unsw_nb15_full.csv
R=${REBASELINE_OUT:-outputs/runs/rebaseline}
log() { echo "[$(date '+%F %T')] $*"; }

$PY scripts/input_stamp.py check $R $CSV $UNSW

bundle_for() { echo $R/bundles/seed-$1; }
model_for() { echo $R/bundles/seed-$1/log_transformer.keras; }

for s in 42 43 44; do
  out=$R/cicids2017/seed-$s
  if [ -f $out/metrics_summary.json ]; then log "skip train $s"; continue; fi
  mkdir -p $(bundle_for $s)
  log "train $s"
  $PY new.py --train_csv $CSV --train_format clean \
    --seq_len 16 --step 1 --min_events_per_entity 10 --split_mode cicids_days \
    --dst_top_n 200 --bytes_num_buckets 8 --epochs 20 \
    --train_only_label BENIGN --alert_score combo_score --target_fpr 0.01 --plot \
    --alert_packets_dir $out/packets --seed $s --out_dir $out --bundle_dir $(bundle_for $s) \
    --best_model_path $(model_for $s) \
    --history_csv $out/training_history.csv > $R/train-$s.log 2>&1
done

step() {  # step <name> <final file> <out dir> <cmd...>
  local name=$1 done_file=$2 out=$3; shift 3
  if [ -f $done_file ]; then log "skip $name"; return; fi
  log "$name"
  "$@" > $R/$name.log 2>&1
}

step select $R/candidate_selection/seed-42-rerun/candidate_selection.json $R/candidate_selection/seed-42-rerun \
  $PY scripts/select_candidate.py --csv $CSV --bundle $R/bundles/seed-42 --out $R/candidate_selection/seed-42-rerun
step ablate $R/ablation/seed-42/ablation.json $R/ablation/seed-42 \
  $PY scripts/ablate_nll.py --csv $CSV --bundle $R/bundles/seed-42 --out $R/ablation/seed-42
for s in 42 43 44; do
  step drift-$s $R/threshold_drift/seed-$s/threshold_drift.json $R/threshold_drift/seed-$s \
    $PY scripts/threshold_drift.py --csv $CSV --bundle $(bundle_for $s) --out $R/threshold_drift/seed-$s
done
step explain-fp $R/false_positives/seed-42/false_positives.json $R/false_positives/seed-42 \
  $PY scripts/explain_false_positives.py --csv $CSV --bundle $R/bundles/seed-42 --out $R/false_positives/seed-42
step unsw $R/unsw_nb15_zero_shot/cicids-frozen/metrics.json $R/unsw_nb15_zero_shot/cicids-frozen \
  $PY scripts/score_zero_shot_unsw.py --csv $UNSW --bundle $R/bundles/seed-42 \
  --out $R/unsw_nb15_zero_shot/cicids-frozen
step behavior $R/behavior/comparison.json $R/behavior \
  $PY scripts/evaluate_behavior.py --csv $CSV --bundle $R/bundles/seed-42 --out $R/behavior

# Cheap; always rerun so the summary and README match the artifacts above.
log consolidate
$PY scripts/consolidate_benchmarks.py \
  --run "CICIDS2017 (cicids_days split)=$R/cicids2017/seed-42/metrics_summary.json" \
  --run "CICIDS2017 (cicids_days split)=$R/cicids2017/seed-43/metrics_summary.json" \
  --run "CICIDS2017 (cicids_days split)=$R/cicids2017/seed-44/metrics_summary.json" \
  --run "UNSW-NB15 zero-shot (frozen CICIDS seed 42)=$R/unsw_nb15_zero_shot/cicids-frozen/metrics.json" \
  --selection $R/candidate_selection/seed-42-rerun/candidate_selection.json \
  --ablation $R/ablation/seed-42/ablation.json \
  --drift $R/threshold_drift/seed-42/threshold_drift.json \
  --drift $R/threshold_drift/seed-43/threshold_drift.json \
  --drift $R/threshold_drift/seed-44/threshold_drift.json \
  --out outputs/benchmark_summary.json
$PY scripts/render_results.py --summary outputs/benchmark_summary.json
log ALL_DONE
