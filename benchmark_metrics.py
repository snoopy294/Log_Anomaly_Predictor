"""Metrics at frozen operating points; test labels never set thresholds here."""

from __future__ import annotations

import platform
import time
from typing import Callable

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score, roc_curve

from datasets import BENIGN_LABELS


def is_benign(labels) -> np.ndarray:
    return pd.Series(labels).fillna("").astype(str).str.strip().str.lower().isin(BENIGN_LABELS).to_numpy()


def calibrate_threshold(benign_scores, target_fpr: float) -> float:
    """Smallest threshold t whose FPR under the deployed rule `score >= t` on
    these benign scores is at most target_fpr.

    FPR(t) = #{s >= t} / n only changes at observed scores, and recall is
    non-increasing in t, so this t gives the most alerts any threshold can
    give without exceeding the target. Tied scores are counted as a block: if
    every candidate value would exceed the budget (e.g. all scores equal), the
    threshold is the next float above the maximum and the FPR is 0.
    Must be fed held-out benign windows (val), never the split being reported.
    """
    target = float(target_fpr)
    if not 0.0 <= target <= 1.0:
        raise ValueError(f"target_fpr must be in [0, 1], got {target_fpr!r}")
    s = np.asarray(benign_scores, dtype=np.float64)
    s = s[np.isfinite(s)]
    if len(s) == 0:
        raise ValueError("cannot calibrate a threshold on an empty benign population")
    values, counts = np.unique(s, return_counts=True)            # ascending
    at_or_above = np.cumsum(counts[::-1])[::-1]                  # #{s >= values[i]}
    budget = int(np.floor(target * len(s) + 1e-9))               # max false positives allowed
    feasible = np.flatnonzero(at_or_above <= budget)
    if len(feasible):
        return float(values[feasible[0]])
    return float(np.nextafter(values[-1], np.inf))


def frozen_operating_point(labels, scores, threshold: float, calibration: dict | None = None) -> dict:
    benign = is_benign(labels)
    truth = ~benign
    pred = np.asarray(scores, dtype=float) >= float(threshold)
    tp, fp = int((pred & truth).sum()), int((pred & benign).sum())
    tn, fn = int((~pred & benign).sum()), int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {
        "threshold": float(threshold),
        "calibration_population": calibration or {},
        "confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn},
        "recall": recall,
        "tpr": recall,
        "precision": precision,
        "f1": 2 * precision * recall / (precision + recall) if precision + recall else 0.0,
        "observed_test_fpr": fp / (fp + tn) if fp + tn else 0.0,
        "benign_alerts_per_10000_events": 10000 * fp / (fp + tn) if fp + tn else 0.0,
    }


def diagnostic_metrics(labels, scores) -> dict:
    truth = ~is_benign(labels)
    values = np.asarray(scores, dtype=float)
    if len(np.unique(truth)) < 2:
        return {"note": "single-class data; ranking metrics undefined"}
    fpr, tpr, _ = roc_curve(truth, values)
    idx = max(0, np.searchsorted(fpr, 0.01, side="right") - 1)
    return {
        "roc_auc": float(roc_auc_score(truth, values)),
        "pr_auc": float(average_precision_score(truth, values)),
        "test_roc_tpr_at_fpr_1pct": float(tpr[min(idx, len(tpr) - 1)]),
    }


def per_attack_metrics(labels, scores, threshold: float) -> dict:
    labels = pd.Series(labels).fillna("").astype(str)
    values = np.asarray(scores, dtype=float)
    benign = is_benign(labels)
    output = {}
    for family in sorted(labels.loc[~benign].unique()):
        attack = labels.to_numpy() == family
        population = benign | attack
        truth = attack[population]
        family_scores = values[population]
        pred = family_scores >= threshold
        false_negatives = int((truth & ~pred).sum())
        ranking_defined = len(np.unique(truth)) == 2
        output[family] = {
            "sample_count": int(truth.sum()),
            "false_negative_count": false_negatives,
            "recall": float(1 - false_negatives / truth.sum()),
            "roc_auc": float(roc_auc_score(truth, family_scores)) if ranking_defined else None,
            "pr_auc": float(average_precision_score(truth, family_scores)) if ranking_defined else None,
        }
    return output


def attack_family_recalls(labels, scores, threshold: float) -> dict[str, float]:
    """``{family: per_attack_metrics(...)[family]["recall"]}`` without the AUCs.

    For callers that only need recall (candidate selection, drift studies):
    one factorize and two bincounts instead of a ranking-metric pass per family.
    """
    labels = pd.Series(labels).fillna("").astype(str)
    codes, families = pd.factorize(labels, sort=True)
    values = np.asarray(scores, dtype=float)
    pred = values >= threshold
    total = np.bincount(codes, minlength=len(families))
    hits = np.bincount(codes[pred], minlength=len(families))
    attack = ~is_benign(families)
    # per_attack_metrics fails on non-finite scores wherever its AUC is defined
    # (benign rows present); keep failing there rather than silently counting
    # NaN as "no alert".
    # With both classes present every row is in some family's AUC population.
    if attack.any() and (~attack).any() and not np.isfinite(values).all():
        raise ValueError("Input contains NaN or infinity.")
    # Same expression as per_attack_metrics so the floats are bit-identical.
    return {str(families[i]): float(1 - (total[i] - hits[i]) / total[i])
            for i in np.flatnonzero(attack)}


def suppression_metrics(labels, raw_alert, suppressed_alert) -> dict:
    labels = pd.Series(labels)
    truth = ~is_benign(labels)
    raw, kept = np.asarray(raw_alert, bool), np.asarray(suppressed_alert, bool)
    raw_recall = float((raw & truth).sum() / truth.sum()) if truth.sum() else 0.0
    kept_recall = float((kept & truth).sum() / truth.sum()) if truth.sum() else 0.0
    return {
        "raw_alerts": int(raw.sum()),
        "post_suppression_alerts": int(kept.sum()),
        "alert_reduction": float(1 - kept.sum() / raw.sum()) if raw.sum() else 0.0,
        "retained_recall": kept_recall,
        "recall_loss": raw_recall - kept_recall,
        "enabled_by_default": bool(((raw & is_benign(labels)).sum() == 0 or
                                    (kept & is_benign(labels)).sum() <= .8 * (raw & is_benign(labels)).sum())
                                   and raw_recall - kept_recall <= .01),
    }


def select_suppression_policy(dev_frame: pd.DataFrame, score_col: str, threshold: float,
                              allowlist: set[str] | None, allowlist_margin: float,
                              dedup_seconds: int = 300) -> dict:
    """Decide on DEVELOPMENT data only whether the allowlist + cooldown policy
    ships. The decision rule is suppression_metrics' enabled_by_default; test
    labels never reach this function, so the policy is frozen before test."""
    ordered = dev_frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    raw, kept = suppression_masks(ordered, score_col, threshold, allowlist, allowlist_margin, dedup_seconds)
    dev = suppression_metrics(ordered["Label"], raw, kept)
    enabled = dev["enabled_by_default"]
    return {"selection_population": "development (validation) only",
            "enabled": enabled,
            "allowlist": sorted(map(str, allowlist or set())) if enabled else [],
            "allowlist_margin": float(allowlist_margin),
            "dedup_seconds": int(dedup_seconds) if enabled else 0,
            "candidate": {"allowlist_size": len(allowlist or ()), "dedup_seconds": int(dedup_seconds)},
            "development_metrics": dev}


def evaluate_policy(frame: pd.DataFrame, score_col: str, threshold: float, policy: dict) -> dict:
    """Frozen-test metrics for the raw threshold and for the deployed policy."""
    ordered = frame.sort_values("timestamp", kind="stable").reset_index(drop=True)
    raw, kept = suppression_masks(ordered, score_col, threshold, set(policy["allowlist"]),
                                  policy["allowlist_margin"], policy["dedup_seconds"])
    labels = ordered["Label"]
    return {"raw_threshold": _mask_operating_point(labels, raw),
            "deployed_policy": _mask_operating_point(labels, kept),
            "suppression": suppression_metrics(labels, raw, kept)}


def _mask_operating_point(labels, alerts) -> dict:
    benign = is_benign(labels)
    truth, pred = ~benign, np.asarray(alerts, bool)
    tp, fp = int((pred & truth).sum()), int((pred & benign).sum())
    tn, fn = int((~pred & benign).sum()), int((~pred & truth).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    return {"confusion": {"tp": tp, "fp": fp, "tn": tn, "fn": fn}, "precision": precision,
            "recall": recall, "observed_fpr": fp / (fp + tn) if fp + tn else 0.0,
            "alerts": int(pred.sum())}


def suppression_masks(frame: pd.DataFrame, score_col: str, threshold: float,
                      allowlist: set[str] | None = None, allowlist_margin: float = 0.0,
                      dedup_seconds: int = 300) -> tuple[np.ndarray, np.ndarray]:
    """Apply allowlist and per-entity cooldown before any export/top-k cap."""
    raw = frame[score_col].to_numpy(float) >= threshold
    kept = raw.copy()
    if allowlist:
        dst = frame["dst_parsed"].astype(str).isin(set(map(str, allowlist))).to_numpy()
        kept &= ~dst | (frame[score_col].to_numpy(float) >= threshold + allowlist_margin)
    if dedup_seconds > 0:
        # Pull columns into arrays once; row access via .iloc dominated the loop.
        # The algorithm stays sequential: a suppressed alert must not restart
        # the cooldown, so this cannot be a plain adjacent-difference test.
        candidates = np.flatnonzero(kept)
        entities = frame["entity_id"].to_numpy(object)[candidates]
        stamps = pd.to_datetime(frame["timestamp"], utc=True).dt.as_unit("ns")
        nanos = stamps.to_numpy("datetime64[ns]").view(np.int64)[candidates]
        missing = stamps.isna().to_numpy()[candidates]
        last: dict[str, int | None] = {}
        for pos, raw_entity, now, is_nat in zip(candidates.tolist(), entities, nanos.tolist(),
                                                missing.tolist()):
            entity = str(raw_entity)
            previous = last.get(entity, False)
            # NaT on either side compares False, matching (NaT - t).total_seconds() < d.
            if (previous is not False and previous is not None and not is_nat
                    and (now - previous) / 1_000_000_000 < dedup_seconds):
                kept[pos] = False
            else:
                last[entity] = None if is_nat else now
    return raw, kept


def latency_benchmark(score_one: Callable[[], object], score_batch: Callable[[int], object],
                      iterations: int = 10_000, warmup: int = 100, batch_size: int = 512) -> dict:
    for _ in range(warmup):
        score_one()
    samples = np.empty(iterations)
    for i in range(iterations):
        start = time.perf_counter()
        score_one()
        samples[i] = (time.perf_counter() - start) * 1000
    start = time.perf_counter()
    score_batch(iterations)
    elapsed = time.perf_counter() - start
    return {
        "batch_one_ms": {"p50": float(np.percentile(samples, 50)),
                         "p95": float(np.percentile(samples, 95)),
                         "p99": float(np.percentile(samples, 99))},
        "offline_throughput_windows_per_second": iterations / elapsed,
        "iterations": iterations,
        "warmup_iterations": warmup,
        "offline_batch_size": batch_size,
        "hardware": {"platform": platform.platform(), "processor": platform.processor()},
    }
