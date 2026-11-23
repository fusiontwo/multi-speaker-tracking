"""Beyond DER arXiv:2609.27315v1 equations (2)--(9).

These are the paper's loss components, NOT a pretrained EEND-TA replacement.
One recording per call avoids treating padding or absent speakers as negatives.
The caller supplies PIT slot candidates explicitly because the paper does not
fully specify the assignment domain relative to the first-stop ordering.
"""
import math
import torch
import torch.nn.functional as F
from scipy.optimize import linear_sum_assignment

def diarization_logits(frame_embeddings,attractors):
    return frame_embeddings @ F.normalize(attractors,p=2,dim=-1).T

def first_stop(existence_logits,threshold=.5):
    hits=torch.nonzero(existence_logits.sigmoid()<=threshold).flatten()
    return int(hits[0]) if len(hits) else existence_logits.numel()

def hungarian_match(activity_logits,targets,candidate_indices):
    """Eq. (3): minimize BCE with explicit permissible attractor slots."""
    T,N=activity_logits.shape;S=targets.shape[1]
    if targets.shape[0]!=T or len(candidate_indices)<S or len(set(candidate_indices))!=len(candidate_indices):raise ValueError('Invalid PIT domain')
    if any(i<0 or i>=N for i in candidate_indices):raise ValueError('Invalid slot')
    cost=F.binary_cross_entropy_with_logits(activity_logits[:,candidate_indices,None].expand(-1,-1,S),targets[:,None,:].expand(-1,len(candidate_indices),-1),reduction='none').mean(0)
    slots,refs=linear_sum_assignment(cost.detach().cpu().numpy())
    return [candidate_indices[int(slots[list(refs).index(s)])] for s in range(S)]

def log_softplus_negative(z):
    """log(softplus(-z)), including the high-confidence asymptote."""
    # Beyond 40, log(1 + exp(-z)) differs from exp(-z) by less than double precision.
    return torch.where(z > 40, -z, F.softplus(-z.clamp_max(40)).log())

def components(activity_logits,existence_logits,targets,matched_indices,alpha=1.,beta=1.,reduction='speaker',empty_weight=.1):
    # Torch treats a bare tuple as multidimensional indexing, even on the 1-D existence head.
    matched_indices = list(matched_indices)
    T,N=activity_logits.shape;S=targets.shape[1]
    if S==0 or T==0:raise ValueError('Paper does not define empty-reference/zero-frame reduction')
    if targets.shape!=(T,S) or existence_logits.shape!=(N,) or len(matched_indices)!=S or len(set(matched_indices))!=S:raise ValueError('Invalid shapes/matching')
    if any(i<0 or i>=N for i in matched_indices):raise ValueError('Invalid matched slot')
    if not torch.all((targets==0)|(targets==1)):raise ValueError('Binary references required')
    if alpha<=0 or beta<=0:raise ValueError('Positive gating exponents required')
    selected=activity_logits[:,matched_indices]
    diar=F.binary_cross_entropy_with_logits(selected,targets)
    existence=F.binary_cross_entropy_with_logits(existence_logits,(torch.arange(N,device=existence_logits.device)<S).to(existence_logits.dtype))
    # Eq. 5: p = exp(-w). Compute the complement from log(w) so that
    # simultaneous confident predictions retain gradients even at logits of 1000.
    z = existence_logits[matched_indices].double()[None, :]
    logits = selected.double()
    w = alpha * F.softplus(-z) + beta * F.softplus(-logits)
    log_w = torch.logaddexp(log_softplus_negative(z) + math.log(alpha),
                            log_softplus_negative(logits) + math.log(beta))
    # For w < exp(-38), 1-exp(-w) equals w to double precision. For
    # w > exp(38), the complement is 1 to double precision.
    log_complement = torch.where(log_w < -38, log_w,
                                 (-torch.expm1(-log_w.clamp(-38, 38).exp())).log())
    cell = torch.where(targets.bool(), w, -log_complement)
    if reduction=='duration':matched=cell.mean()
    elif reduction=='speaker':
        positive=targets.sum(0);negative=T-positive
        if torch.any(positive==0) or torch.any(negative==0):
            raise ValueError('Eq. (9) has undefined zero denominator; choose an explicitly documented extension before use')
        matched=(.5*((cell*targets).sum(0)/positive+(cell*(1-targets)).sum(0)/negative)).mean()
    else:raise ValueError(reduction)
    empty=[i for i in range(N) if i not in matched_indices]
    penalty=F.softplus(existence_logits[empty]).mean() if empty else existence_logits.sum()*0
    return dict(diar=diar,existence=existence,matched=matched,empty=penalty,gated=matched+empty_weight*penalty)

def objective(parts,kind='hybrid',existence_weight=.1,gated_weight=.5):
    if kind=='gated':return parts['gated']
    decoupled=parts['diar']+existence_weight*parts['existence']
    if kind=='baseline':return decoupled
    if kind=='hybrid':return decoupled+gated_weight*parts['gated']
    raise ValueError(kind)
