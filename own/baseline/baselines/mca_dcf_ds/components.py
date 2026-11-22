"""Independently verifiable MCA-DCF-DS equations, not a complete MCA pipeline."""
import torch
import torch.nn.functional as F

def mc_features(stft,diarization,reference=0):
    # STFT [B,C,T,F], activity [B,S,T]; Eq. (6) yields [B,S+C,T,F].
    if stft.ndim!=4 or diarization.ndim!=3 or not torch.is_complex(stft):raise ValueError('Complex B,C,T,F and B,S,T inputs required')
    B,C,T,Fq=stft.shape
    if C<2 or not 0<=reference<C or diarization.shape[0]!=B or diarization.shape[2]!=T:raise ValueError('Invalid multichannel/time/reference dimensions')
    if not torch.isfinite(stft).all() or not torch.isfinite(diarization).all() or torch.any((diarization<0)|(diarization>1)):
        raise ValueError('MC input requires finite STFT and activity probabilities, not NSD logits')
    phase=torch.angle(stft[:,[c for c in range(C) if c!=reference]]*stft[:,reference:reference+1].conj())
    return torch.cat([diarization[:,:,:,None].expand(-1,-1,-1,Fq),stft[:,reference:reference+1].abs(),phase],dim=1)

def clean_spatial_prior(spatial_masks,nsd_probabilities,spatial_threshold=.2,nsd_threshold=.5):
    # Eq. (10)--(13); masks [S_spatial,T,F]; NSD [S_nsd,T]. Only time
    # aligns: Eq.12 reduces over NSD speakers, so speaker counts/IDs may differ.
    if spatial_masks.ndim!=3 or nsd_probabilities.ndim!=2 or spatial_masks.shape[1]!=nsd_probabilities.shape[1]:
        raise ValueError('Align time dimensions before filtering')
    if not spatial_masks.shape[0] or not spatial_masks.shape[2] or not nsd_probabilities.shape[0]:
        raise ValueError('Nonempty speaker/frequency dimensions required')
    if not 0<=spatial_threshold<=1 or not 0<=nsd_threshold<=1:
        raise ValueError('Probability thresholds required')
    for value in (spatial_masks,nsd_probabilities):
        if not torch.isfinite(value).all() or torch.any((value<0)|(value>1)):
            raise ValueError('Finite probabilities required, not logits')
    spatial_activity=spatial_masks.mean(-1)>spatial_threshold
    overlap=(nsd_probabilities>nsd_threshold).sum(0)>1
    return spatial_activity & ~overlap[None,:]

def shifted_multichannel_sum(segments,offsets,length):
    """Eq. (14): identical sample indices and shifts for every channel; no resampling."""
    if len(segments)!=len(offsets) or not segments:raise ValueError('segments/offsets')
    C=segments[0].shape[0];out=segments[0].new_zeros(C,length)
    for x,start in zip(segments,offsets):
        if x.ndim!=2 or x.shape[0]!=C or start<0 or start+x.shape[1]>length:raise ValueError('Invalid segment/shift')
        out[:,start:start+x.shape[1]]+=x
    return out

def distillation(student_logits,teacher_probabilities,labels,alpha=.005):
    """Eq. (15) literally: w*log(w/z), NOT full Bernoulli KL.
    The published expression omits (1-w)*log((1-w)/(1-z)); it can be negative.
    Teacher is detached. BCE is Eq. (16)'s supervised term.
    """
    if student_logits.shape!=teacher_probabilities.shape or labels.shape!=student_logits.shape:raise ValueError('shape mismatch')
    w=teacher_probabilities.detach()
    if torch.any((w<0)|(w>1)):raise ValueError('teacher probability range')
    kd=(torch.xlogy(w,w)-w*F.logsigmoid(student_logits)).mean()
    bce=F.binary_cross_entropy_with_logits(student_logits,labels)
    return dict(kd=kd,bce=bce,total=(1-alpha)*bce+alpha*kd)
