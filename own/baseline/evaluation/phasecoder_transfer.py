"""Explicit exploratory preprocessing/decoding, separate from official code."""
import numpy as np
from evaluation.locata import angular_error


def common_gain(windows, target):
    if not np.isfinite(windows).all() or not 0 < target <= 1:
        raise ValueError('Finite multichannel audio and target in (0,1] required')
    peak = float(np.max(np.abs(windows)))
    return (target / peak if peak else 1.), peak


def score(record, majority=True, signed=True):
    active = [s for s in record['sources'] if
              (s['activity_fraction'] >= .5 if majority else s['activity_fraction'] > 0)]
    k = record['azimuth_bin']
    if not isinstance(k, (int, np.integer)) or not 0 <= k <= 37:
        raise ValueError('Invalid original azimuth head bin')
    prediction = None if k == 37 else (-180 if signed else 0) + 10 * k
    errors = [] if prediction is None else [float(angular_error(prediction, s['azimuth_degrees'])) for s in active]
    error = min(errors) if errors else None
    correct = error is not None and error <= 10
    separation = min([float(angular_error(a['azimuth_degrees'], b['azimuth_degrees']))
                      for i, a in enumerate(active) for b in active[i+1:]], default=None)
    return dict(**record, vad_profile='majority' if majority else 'any',
        decoder='signed_hypothesis' if signed else 'readme_unsigned',
        active_source_count=len(active), predicted_azimuth_degrees=prediction,
        nearest_error_degrees=error, correct_at_10=bool(correct),
        source_true_positives=int(correct), abstention=prediction is None,
        penalized_error_degrees=(error if error is not None else 180.) if active else None,
        nearest_source_id=active[int(np.argmin(errors))]['speaker'] if errors else None,
        false_detection_on_silence=not active and prediction is not None,
        minimum_active_angular_separation=separation)
