"""SLT-IME / MCA long-window cACGMM and overlap-mean aggregation.

Numerical EM is fgnt/pb_bss, not a k-means substitute. The target papers omit
iteration count, eigenvalue floor, covariance normalization, and mixture-weight
tying. Callers must supply those choices and save them with their results.
"""
from pathlib import Path
import sys
import types
import numpy as np


def trainer_class():
    # Distribution-only import avoids importing unrelated PESQ/SRMR evaluators.
    # No numerical source is patched. These package shells are explicitly logged.
    root = Path(__file__).resolve().parents[2]/'vendor/pb_bss/pb_bss'
    for name, path in (('pb_bss',root), ('pb_bss.distribution',root/'distribution')):
        if name not in sys.modules:
            module = types.ModuleType(name); module.__path__ = [str(path)]
            sys.modules[name] = module
    from pb_bss.distribution.cacgmm import CACGMMTrainer
    return CACGMMTrainer


def long_window_masks(stft, initial_activity, *, iterations, eigenvalue_floor,
                      covariance_norm, weight_constant_axis,
                      frame_shift=.016, window_seconds=90., hop_seconds=45.):
    """C,F,T complex input and S,T priors -> S+1,F,T, last stream noise.

    Initial posterior is d_s/sum_k d_k including always-active noise (SLT Eq.6).
    Priors establish global speaker indices; no GT or independent k-means labels.
    Padding is not added. Final short window is processed at its true length.
    """
    stft, activity = np.asarray(stft), np.asarray(initial_activity)
    if stft.ndim != 3 or not np.iscomplexobj(stft) or stft.shape[0] < 2:
        raise ValueError('Synchronized multichannel complex STFT required')
    C,F,T = stft.shape
    if activity.ndim != 2 or activity.shape[1] != T or not activity.shape[0]:
        raise ValueError('Expected nonempty globally indexed S,T activity')
    if not np.isfinite(stft).all() or not np.isfinite(activity).all() or np.any((activity<0)|(activity>1)):
        raise ValueError('Invalid STFT/activity')
    if iterations <= 0 or not 0 < eigenvalue_floor < 1:
        raise ValueError('Explicit positive iterations and eigenvalue floor required')
    W,H = round(window_seconds/frame_shift), round(hop_seconds/frame_shift)
    if not 0 < H <= W:
        raise ValueError('Invalid window/hop')
    priors = np.concatenate((activity, np.ones((1,T))), axis=0).astype(np.float64)
    priors /= priors.sum(axis=0,keepdims=True)
    total = np.zeros((activity.shape[0]+1,F,T), dtype=np.float64)
    counts = np.zeros(T); windows = []
    trainer = trainer_class()()
    for start in range(0,T,H):
        stop = min(T,start+W)
        y = stft[:,:,start:stop].transpose(1,2,0).astype(np.complex128)
        init = np.broadcast_to(priors[:,start:stop], (F,len(priors),stop-start)).copy()
        model = trainer.fit(y, initialization=init, iterations=iterations,
                            weight_constant_axis=tuple(weight_constant_axis),
                            covariance_norm=covariance_norm, eigenvalue_floor=eigenvalue_floor,
                            affiliation_eps=1e-10, hermitize=True)
        mask = model.predict(y).transpose(1,0,2)
        if not np.isfinite(mask).all():
            raise RuntimeError('Non-finite cACGMM mask')
        total[:,:,start:stop] += mask; counts[start:stop] += 1
        windows.append(dict(start_frame=start, end_frame=stop))
        if stop == T:
            break
    if np.any(counts == 0):
        raise RuntimeError('Uncovered STFT frames')
    return total/counts[None,None,:], dict(windows=windows, iterations=iterations,
        eigenvalue_floor=eigenvalue_floor, covariance_norm=covariance_norm,
        weight_constant_axis=list(weight_constant_axis),
        permutation_policy='speaker IDs inherited from initialization; no post-hoc GT alignment',
        source='pinned fgnt/pb_bss CACGMMTrainer', import_overlay='package init only; numerical files unchanged')


def activity_from_masks(masks, threshold=.2):
    if masks.ndim != 3 or masks.shape[0] < 2:
        raise ValueError('Expected speech plus noise masks [S+1,F,T]')
    return masks[:-1].mean(axis=1) > threshold
