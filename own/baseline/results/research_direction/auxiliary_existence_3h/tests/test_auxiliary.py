from pathlib import Path
import sys

import numpy as np
import pandas as pd
import pytest

CODE = Path(__file__).resolve().parents[1] / "code"
sys.path.insert(0, str(CODE))
from auxlib import FS
from certify import certification
from fit_aux import cut_at_far
from metrics_aux import metrics
from validate_aux import ranking
from verify_aux import predict
from witness import PAD, classify


def test_finite_sample_cap_respects_negative_ties():
    positive = np.array([False, False, False, False, True, True, True])
    values = np.array([0.9, 0.8, 0.8, 0.4, 0.95, 0.85, 0.8])
    accepted = values >= cut_at_far(positive, values, 0.50)
    assert accepted.tolist() == [True, False, False, False, True, True, False]
    assert ranking(values, positive, 0.50)[2] == 2


def test_pass_all_has_no_low_far_operating_point():
    sample = pd.DataFrame(
        dict(label=["DISTINCT", "LEAKAGE", "UNVERIFIABLE"], score=[1.0] * 3, decision=["ACCEPT"] * 3)
    )
    reported = metrics(sample, "No Verification")
    assert reported["recall_at_far10"] is None
    assert reported["known"] == 2 and reported["FP"] == 1
    assert reported["precision_bound_low"] == 1 / 3 and reported["precision_bound_high"] == 2 / 3


def test_silence_requires_direct_evidence_and_invalid_input_fails():
    rng = np.random.default_rng(197)
    primary = rng.normal(0.0, 0.02, FS).astype(np.float32)
    streams = np.column_stack([primary, np.zeros(FS)])
    ref = np.pad(primary[:, None], ((PAD, PAD), (0, 0)))
    record = classify(primary, streams, ref, np.ones(1))
    assert record["label"] == "ARTIFACT" and "silent auxiliary" in record["reason"]
    with pytest.raises(ValueError, match="seven synchronized"):
        predict(np.ones((FS, 1)), streams, {})


def test_same_leading_speaker_with_substantial_runner_up_is_unknown():
    metadata = dict(
        label=["LEAKAGE"] * 3,
        plausible_reference_sources=[2, 2, 1],
        aux_source_share=[0.91, 0.80, 1.0],
        aux_unique=[0.51, 0.51, 0.51],
        aux_margin=[0.47, 0.35, 0.51],
    )
    assert certification(pd.DataFrame(metadata)).label.tolist() == ["LEAKAGE", "UNVERIFIABLE", "LEAKAGE"]


def test_no_positive_unique_power_has_zero_source_share(monkeypatch):
    import witness

    rng = np.random.default_rng(29)
    signal = rng.normal(0.0, 0.03, FS).astype(np.float32)
    context = np.pad(signal[:, None], ((PAD, PAD), (0, 0)))

    def adverse_fold_error(wave, stems):
        return np.array([[-0.037], [-0.012]]), np.array([0.3, 0.3]), np.ones((2, 1))

    monkeypatch.setattr(witness, "source_scores", adverse_fold_error)
    record = classify(signal, np.column_stack([signal, signal]), context, np.ones(1))
    assert record["primary_source_share"] == record["aux_source_share"] == 0
    assert record["label"] == "UNVERIFIABLE"


def test_pair_resampling_with_only_negative_categories():
    from auxlib import MODES
    from metrics_aux import contrasts

    rows = [
        dict(id=str(i), parent=i, label=category, policy=policy, score=0.1)
        for i, category in enumerate(["LEAKAGE", "ARTIFACT"])
        for policy in MODES
    ]
    assert contrasts(pd.DataFrame(rows)) == []
