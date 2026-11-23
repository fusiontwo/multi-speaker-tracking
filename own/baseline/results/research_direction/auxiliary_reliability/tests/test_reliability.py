"""Counterexamples to common reliability-validation errors."""

from itertools import product
from pathlib import Path
import sys

import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score, roc_auc_score

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "code"))
from adjudicate import arbitrate, assess, FS, PAD
from bias_and_risk import bounds, robust_cut
from oracle_intervals import curve_at_cap
from statistics_eval import metrics


def test_source_disagreement_quarantines_a_previous_label():
    assert arbitrate("DISTINCT", ["LEAKAGE", "UNVERIFIABLE"]) == ("UNVERIFIABLE", "conflict")
    assert arbitrate("UNVERIFIABLE", ["UNVERIFIABLE"]) == ("UNVERIFIABLE", "insufficient")
    assert arbitrate("UNVERIFIABLE", ["DISTINCT", "DISTINCT"]) == ("DISTINCT", "added")


def test_no_reference_energy_offers_no_ownership_witness():
    rng = np.random.default_rng(123)
    raw = rng.normal(size=(3 * FS, 7)).astype("float32")
    stems = np.zeros((3 * FS + 2 * PAD, 8), dtype="float32")
    verdict = assess(raw, stems, np.ones((100, 8), bool))
    assert set(verdict.values()) == {"UNVERIFIABLE"}


def test_bounds_equal_exhaustive_unknown_label_completions():
    table = pd.DataFrame(
        {
            "label": ["DISTINCT", "LEAKAGE", "UNVERIFIABLE", "UNVERIFIABLE", "UNVERIFIABLE"],
            "score": [0.9, 0.7, 0.91, 0.2, 0.65],
        }
    )
    result = bounds(table, "score", 0.6)
    points = []
    for labels in product(["DISTINCT", "LEAKAGE"], repeat=3):
        t = table.assign(label=[*table.label[:2], *labels])
        pos = t.label.eq("DISTINCT")
        take = t.score >= 0.6
        points.append(
            [
                (take & ~pos).sum() / (~pos).sum(),
                (take & pos).sum() / take.sum(),
                (take & pos).sum() / pos.sum(),
            ]
        )
    for metric, column in zip(["FAR", "precision", "recall"], np.asarray(points).T):
        assert (result[metric + "_low"], result[metric + "_high"]) == (min(column), max(column))
    cut = robust_cut(table, "score")
    assert bounds(table, "score", cut)["FAR_high"] <= 0.1
    assert bounds(table, "score", np.nextafter(cut, -np.inf))["FAR_high"] > 0.1


def test_tied_negatives_are_inseparable_at_an_oracle_threshold():
    q = pd.DataFrame(
        {"label": ["DISTINCT", "LEAKAGE", "LEAKAGE", "DISTINCT"], "s": [0.9, 0.8, 0.8, 0.8]}
    )
    result = curve_at_cap(q, np.ones((1, 1)), np.zeros(4, int), "s", 0.5)
    assert result[0] == 0.5


def test_tied_cluster_auc_and_ap_against_sklearn():
    q = pd.DataFrame(
        {
            "label": ["LEAKAGE", "DISTINCT", "DISTINCT", "LEAKAGE", "UNVERIFIABLE"],
            "s": [0.5, 0.5, 0.3, 0.1, 0.99],
            "g": [1, 1, 2, 2, 1],
        }
    )
    r, _ = metrics(q, "s", "g", 0.4, "tied")
    truth = q.label.iloc[:4] == "DISTINCT"
    assert r["AUROC"] == roc_auc_score(truth, q.s.iloc[:4])
    assert np.isclose(r["AUPRC"], average_precision_score(truth, q.s.iloc[:4]))
    assert r["unknown_accepted"] == 1 and r["FP"] == 1
