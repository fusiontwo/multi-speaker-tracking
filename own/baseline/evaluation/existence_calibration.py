"""Development-fitted temperature for ordered existence-query probabilities.

This calibrates reference-count rank events, not recovered speech or identity.
Positive temperature preserves every 0.5 decision and the first-stop count.
"""
import numpy as np
from scipy.optimize import minimize_scalar
from scipy.special import expit


def logits(probabilities, epsilon=1e-6):
    p = np.asarray(probabilities, dtype=np.float64)
    if p.ndim != 2 or p.shape[1] != 9 or len(p) == 0:
        raise ValueError('Nonempty recording-by-nine probability array required')
    if not np.isfinite(p).all() or np.any((p < 0) | (p > 1)) or not 0 < epsilon < .5:
        raise ValueError('Invalid probability or clipping constant')
    p = np.clip(p, epsilon, 1 - epsilon)
    return np.log(p) - np.log1p(-p)


def rank_targets(counts):
    c = np.asarray(counts)
    if c.ndim != 1 or not len(c) or not np.isfinite(c).all() or np.any(c != np.floor(c)) or np.any((c < 1) | (c > 8)):
        raise ValueError('Observed integer counts from one to eight required')
    return (np.arange(9)[None] < c[:, None]).astype(np.float64)


def nll(z, y):
    return float(np.mean(np.logaddexp(0., z) - y * z))


def fit_temperature(probabilities, counts, epsilon=1e-6, bounds=(.05, 20.)):
    z, y = logits(probabilities, epsilon), rank_targets(counts)
    if z.shape != y.shape or not 0 < bounds[0] < 1 < bounds[1] < float('inf'):
        raise ValueError('Unaligned labels or invalid temperature bounds')
    objective = lambda log_t: nll(z / np.exp(log_t), y)
    fit = minimize_scalar(objective, bounds=np.log(bounds), method='bounded', options={'xatol': 1e-10})
    if not fit.success:
        raise RuntimeError('Temperature optimization failed')
    # Include unchanged and boundary candidates, so calibration cannot silently
    # return a worse development objective or miss a boundary optimum.
    options = [1., bounds[0], bounds[1], float(np.exp(fit.x))]
    temperature = min(options, key=lambda t: nll(z / t, y))
    return dict(temperature=temperature, epsilon=epsilon, bounds=list(bounds),
                boundary_solution=temperature in bounds, dev_recordings=len(y),
                dev_NLL_before=nll(z, y), dev_NLL_after=nll(z / temperature, y))


def apply_temperature(probabilities, calibration):
    temperature = calibration['temperature']
    if not np.isfinite(temperature) or temperature <= 0:
        raise ValueError('Positive finite temperature required')
    return expit(logits(probabilities, calibration['epsilon']) / temperature)


def scores(probabilities, counts, bins=10):
    p = np.asarray(probabilities, dtype=np.float64)
    z, y = logits(p), rank_targets(counts)
    if p.shape != y.shape or bins < 1:
        raise ValueError('Unaligned labels or invalid bins')
    intervals = np.minimum((p * bins).astype(int), bins - 1)
    reliability = []
    for index in range(bins):
        selected = intervals == index
        if selected.any():
            reliability.append(dict(bin=index, events=int(selected.sum()),
                mean_probability=float(p[selected].mean()), observed_frequency=float(y[selected].mean())))
    ece = sum(r['events'] * abs(r['mean_probability'] - r['observed_frequency']) for r in reliability) / p.size
    return dict(Brier=float(np.mean((p-y)**2)), NLL=nll(z, y),
                ECE_equal_width_10_bins=float(ece), reliability=reliability)


def first_stop(probabilities):
    p = np.asarray(probabilities)
    logits(p)  # validate without changing the decision probabilities
    return np.where((p <= .5).any(axis=1), (p <= .5).argmax(axis=1), 9)
