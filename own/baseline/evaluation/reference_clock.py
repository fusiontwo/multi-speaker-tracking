"""Reference-only clock diagnostics. Never shift microphone channels or outputs."""
import numpy as np
from scipy.optimize import least_squares
from scipy.signal import correlate, correlation_lags


def measure_lag(microphone, playback, sample_rate, max_seconds=.25):
    x, y = np.asarray(microphone, dtype=float), np.asarray(playback, dtype=float)
    if x.ndim != 1 or x.shape != y.shape or len(x) < sample_rate:
        raise ValueError('Equal mono windows of at least one second required')
    if not np.isfinite(x).all() or not np.isfinite(y).all():
        raise ValueError('Nonfinite waveform')
    x, y = x-x.mean(), y-y.mean()
    denominator = np.linalg.norm(x)*np.linalg.norm(y)
    if denominator <= 1e-12:
        return dict(status='silent', lag_samples=None, correlation=None)
    correlation = correlate(x, y, mode='full', method='fft') / denominator
    lags = correlation_lags(len(x), len(y), mode='full')
    selected = np.flatnonzero(np.abs(lags) <= round(max_seconds*sample_rate))
    pos = int(np.argmax(np.abs(correlation[selected])))
    index = selected[pos]
    if pos in (0, len(selected)-1):
        return dict(status='search_boundary', lag_samples=float(lags[index]), correlation=float(correlation[index]))
    # Sub-sample parabola around the same absolute-correlation peak.
    left, center, right = np.abs(correlation[index-1:index+2])
    curvature = left-2*center+right
    offset = .5*(left-right)/curvature if curvature < 0 else 0.
    return dict(status='measured', lag_samples=float(lags[index]+offset),
        integer_lag_samples=int(lags[index]), correlation=float(correlation[index]))


def fit_clock(rows, sample_rate=16000):
    """One affine clock rate per recording, separate speaker delays.

    Only caller-designated calibration windows are allowed. Apparent rate drift
    is a phenomenological fit, not independently measured hardware clock drift.
    """
    if not rows or any(r['partition'] != 'calibration' for r in rows):
        raise ValueError('Only calibration records may fit the clock')
    speakers = sorted({r['speaker'] for r in rows})
    times = np.array([r['midpoint_seconds'] for r in rows], float)
    values = np.array([r['lag_samples'] for r in rows], float)
    if not np.isfinite(times).all() or not np.isfinite(values).all():
        raise ValueError('Finite measured lags required')
    origin = float(np.median(times))
    indices = np.array([speakers.index(r['speaker']) for r in rows])
    initial = [np.median(values[indices == i]) for i in range(len(speakers))]
    for i in range(len(speakers)):
        selected = times[indices == i]
        if len(selected) < 4 or np.ptp(selected) < 30:
            raise ValueError('Each speaker requires four calibration windows spanning 30 seconds')
    design = np.zeros((len(rows), len(speakers)+1))
    design[np.arange(len(rows)), indices] = 1
    design[:, -1] = (times-origin)*sample_rate*1e-6  # coefficient unit: ppm
    result = least_squares(lambda beta: design @ beta-values,
        np.r_[initial, 0.], jac=lambda beta: design.copy(), loss='soft_l1', f_scale=2.,
        bounds=(np.r_[np.full(len(speakers), -sample_rate*.25), -200.],
                np.r_[np.full(len(speakers), sample_rate*.25), 200.]),
        max_nfev=1000)
    if not result.success:
        raise RuntimeError('Clock fit did not converge: '+result.message)
    return dict(origin_seconds=origin, apparent_drift_ppm=float(result.x[-1]),
        speaker_intercepts_samples=dict(zip(speakers, map(float, result.x[:-1]))),
        fixed_delay_samples=dict(zip(speakers, map(float, initial))),
        sample_rate=sample_rate, fitted_windows=len(rows), optimizer_success=True)


def predict_lag(model, speaker, midpoint_seconds, affine=True):
    if affine:
        return (model['speaker_intercepts_samples'][speaker] +
            (midpoint_seconds-model['origin_seconds'])*model['sample_rate']*1e-6*model['apparent_drift_ppm'])
    return model['fixed_delay_samples'][speaker]
