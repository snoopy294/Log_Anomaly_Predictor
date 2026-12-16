import importlib.util
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

spec = importlib.util.spec_from_file_location(
    "ablate_transformer", Path(__file__).resolve().parents[1] / "scripts" / "ablate_transformer.py")
ablate = importlib.util.module_from_spec(spec)
spec.loader.exec_module(ablate)


def _frame():
    t0 = pd.Timestamp("2017-07-04 09:00", tz="UTC")
    dev = pd.DataFrame({"timestamp": t0 + pd.to_timedelta(np.arange(1000), "s"),
                        "entity_id": "h", "Label": "BENIGN", "is_test": False,
                        "s": np.linspace(0, 1, 1000)})
    t1 = pd.Timestamp("2017-07-05 09:00", tz="UTC")
    labels = ["BENIGN"] * 900 + ["DoS"] * 80 + ["Bot"] * 20
    test = pd.DataFrame({"timestamp": t1 + pd.to_timedelta(np.arange(1000) * 10, "s"),
                         "entity_id": ["h"] * 900 + ["v"] * 80 + ["w"] * 20, "Label": labels,
                         "is_test": True,
                         "s": np.r_[np.linspace(0, 1, 900), np.full(80, 2.0), np.full(20, 0.5)]})
    return pd.concat([dev, test], ignore_index=True)


def test_evaluate_frozen_matched_budgets_and_blocks():
    frame = _frame()
    test = frame.loc[frame.is_test]
    episodes = ablate.attack_episodes(test)
    assert episodes.max() + 1 == 2  # one DoS run, one Bot run, gaps of 10 s
    result, blocks = ablate.evaluate(frame, "s", episodes)
    one = result["frozen"]["0.01"]
    assert one["per_family"] == {"Bot": 0.0, "DoS": 1.0}
    assert one["macro_family_recall"] == pytest.approx(0.5)
    assert result["matched"]["0.01"]["fpr"] <= 0.01
    assert result["budgets_per_day"]["100"] == {"alerts": 100, "precision": 0.8, "attack_rows": 80,
                                                "families": 1, "episodes": 1}
    caught = np.array(blocks["caught"])
    assert np.array(blocks["attacks"]).sum() == 100 and caught.sum() == 80


def test_macro_ignores_families_absent_from_a_resample():
    attacks = np.array([[10, 0], [10, 5]])
    caught = np.array([[5, 0], [10, 0]])
    assert ablate._macro(attacks, caught).tolist() == [0.5, 0.5]
