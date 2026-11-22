"""Uniform 4 s / 2 s target-preserving inference, with explicit seam choice.

The paper specifies permutation-free concatenation but not overlap sample
selection or tail padding. This named reconstruction uses midpoint cuts and
right zero padding, keeping every real sample exactly once and never matching
output identities to GT or another chunk. Target phases must be supplied from
verified geometry/directions; this module does not invent localization inputs.
"""
import torch


def chunk_plan(samples,chunk,hop):
    if samples<=0 or chunk<=0 or not 0<hop<=chunk:
        raise ValueError('Require nonempty audio and 0 < hop <= chunk')
    starts=[0]
    while starts[-1]+chunk<samples:
        starts.append(starts[-1]+hop)
    boundaries=[0]+[(left+chunk+right)//2 for left,right in zip(starts,starts[1:])]+[samples]
    return [dict(start=start,real_end=min(samples,start+chunk),
                 keep_start=boundaries[i],keep_end=boundaries[i+1],
                 right_padding=max(0,start+chunk-samples)) for i,start in enumerate(starts)]


@torch.inference_mode()
def extract_session(model,waveform,target_phases,*,seam_policy):
    if seam_policy!='midpoint_cut_with_zero_tail_padding':
        raise ValueError('An explicit, supported unpublished seam convention is required')
    if model.training:
        raise ValueError('Session inference requires eval mode')
    if waveform.ndim!=2 or waveform.shape[0]<2 or target_phases.ndim!=3 or not len(target_phases):
        raise ValueError('Expected synchronized [microphone,sample] and [target,pair,frequency]')
    if not torch.isfinite(waveform).all() or not torch.isfinite(target_phases).all():
        raise ValueError('Non-finite input or supplied target phase')
    chunk,hop=4*model.sample_rate,2*model.sample_rate
    plan=chunk_plan(waveform.shape[-1],chunk,hop)
    outputs=waveform.new_empty((len(target_phases),waveform.shape[-1]))
    for region in plan:
        segment=waveform[:,region['start']:region['real_end']]
        if region['right_padding']:
            segment=torch.nn.functional.pad(segment,(0,region['right_padding']))
        for target,phase in enumerate(target_phases):
            prediction=model(segment[None],phase[None])
            if prediction.shape!=(1,chunk) or not torch.isfinite(prediction).all():
                raise ValueError('Invalid original-length chunk output')
            left,right=region['keep_start'],region['keep_end']
            outputs[target,left:right]=prediction[0,left-region['start']:right-region['start']]
    return outputs,dict(chunk_samples=chunk,hop_samples=hop,seam_policy=seam_policy,
        permutation_alignment=False,constant_verified_target_phase_per_session=True,chunks=plan)
