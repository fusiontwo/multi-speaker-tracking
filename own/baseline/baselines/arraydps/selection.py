"""Paper section4.2 five-sample maximum-likelihood selection, without GT."""
import math
import torch


def mixture_snr(mixture, reference_images, epsilon=1e-12):
    """Literal original FCP.calc_snr on summed reference-channel source images."""
    if mixture.ndim!=1 or reference_images.ndim!=2 or reference_images.shape[1]!=len(mixture):
        raise ValueError('Need mono mixture and source-by-time reference images')
    if not torch.isfinite(mixture).all() or not torch.isfinite(reference_images).all():
        raise ValueError('Nonfinite mixture/output')
    reconstruction=reference_images.sum(0)
    error_energy=(mixture-reconstruction).square().sum(-1)
    signal_energy=mixture.square().sum(-1)
    return 10*(torch.log10(signal_energy+epsilon)-torch.log10(error_energy+epsilon))


def select_maximum_likelihood(scores):
    """Return first argmax; ties use smallest fixed trial index, never GT."""
    if len(scores)!=5 or not all(math.isfinite(x) for x in scores):
        raise ValueError('Exactly five finite mixture-SNR values required')
    return max(range(5),key=lambda i:scores[i])
