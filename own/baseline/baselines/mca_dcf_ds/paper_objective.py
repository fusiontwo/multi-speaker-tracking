"""MCA Eq.5 with DCF-DS Eqs.21--24's mask-domain MAE.

The released CSS trainer also contains a magnitude-domain alternative. It must
not be silently conflated with the printed mask-domain objective. Noise-head
supervision is not specified by those equations and is not invented here.
"""
import torch
import torch.nn.functional as F


def ratio_mask_target(source_magnitude, mixture_magnitude):
    if (source_magnitude.ndim != 4 or mixture_magnitude.shape != source_magnitude.shape[:1]+source_magnitude.shape[2:]
            or not torch.isfinite(source_magnitude).all() or not torch.isfinite(mixture_magnitude).all()
            or torch.any(source_magnitude < 0) or torch.any(mixture_magnitude <= 0)):
        raise ValueError('Finite nonnegative B,S,F,T source and strictly positive B,F,T mixture magnitudes required')
    # Eq.23 permits values above one after destructive mixture interference.
    # No hidden clipping or epsilon convention is introduced.
    return source_magnitude / mixture_magnitude[:, None]


def paper_joint_loss(activity_probabilities, activity_targets, estimated_masks, target_masks, diarization_weight=1.):
    if (activity_probabilities.ndim != 3 or estimated_masks.ndim != 4
            or activity_probabilities.shape != activity_targets.shape
            or estimated_masks.shape != target_masks.shape
            or estimated_masks.shape[:2] != activity_probabilities.shape[:2]
            or estimated_masks.shape[-1] != activity_probabilities.shape[-1]):
        raise ValueError('Aligned B,S,T activity and B,S,F,T mask targets required')
    if not isinstance(diarization_weight,(int,float)) or not 0<=diarization_weight<float('inf'):
        raise ValueError('Finite nonnegative diarization weight required')
    for value in [activity_probabilities, activity_targets, estimated_masks, target_masks]:
        if not torch.isfinite(value).all() or torch.any(value < 0):
            raise ValueError('Nonfinite or negative objective inputs')
    for value in [activity_probabilities, activity_targets, estimated_masks]:
        if torch.any(value>1): raise ValueError('Probabilities/masks must be within [0,1]')
    if torch.any((activity_targets!=0)&(activity_targets!=1)):
        raise ValueError('Binary supervised activity required')
    bce=F.binary_cross_entropy(activity_probabilities, activity_targets)
    mae=F.l1_loss(estimated_masks, target_masks)
    return dict(bce=bce,mask_mae=mae,total=diarization_weight*bce+mae)
