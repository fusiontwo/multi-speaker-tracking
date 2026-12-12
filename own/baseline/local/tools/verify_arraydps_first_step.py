"""Locate the first observed differences in the two published ArrayDPS sampler descriptions."""
import hashlib
import json
from pathlib import Path

import numpy as np

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
folder=root/'outputs/arraydps-0001-first-step'
published=base/'evidence/inputs/arraydps-five-author-observations.json'
prior=json.loads(published.read_bytes())['matched_seed_readme_control']
a,b=[folder/(name+'.npz') for name in ('paper','readme')]

def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()

def norm(x):
    return float(np.linalg.norm(x.astype(np.complex128 if np.iscomplexobj(x) else np.float64)))

with np.load(a,allow_pickle=False) as left,np.load(b,allow_pickle=False) as right:
    assert set(left.files)==set(right.files)
    stages={}
    for k in left.files:
        x,y=left[k],right[k]
        assert x.shape==y.shape and x.dtype==y.dtype
        row=dict(shape=list(x.shape),dtype=str(x.dtype),same=np.array_equal(x,y),max_absolute_error=float(np.max(np.abs(x-y))),
                 rms_difference=norm(x-y)/np.sqrt(x.size),sha256=[hashlib.sha256(v.tobytes()).hexdigest() for v in (x,y)])
        if k in ('schedule','gamma'):
            diff=np.flatnonzero(x!=y)
            row.update(first_distinct_index=int(diff[0]) if len(diff) else None,first_values=[x[:2].tolist(),y[:2].tolist()])
        if k=='first_sigma':
            row['values']=[x.item(),y.item()]
        stages[k]=row
    assert all(stages[k]['same'] for k in ('padded_mixture','iva','random_0','random_1'))
    assert stages['schedule']['first_distinct_index']==1 and stages['gamma']['first_distinct_index']==0
    for data,rescale in [(left,False),(right,True)]:
        iva,noise=data['iva'],data['random_0']
        # The implementation uses torch.std's sample standard deviation.
        factor=iva.std(axis=-1,ddof=1,keepdims=True)
        expected=.057*iva/factor if rescale else iva
        np.testing.assert_allclose(expected+noise*data['schedule'][0],data['initial_state'],rtol=1e-6,atol=2e-7)
    assert not stages['initial_state']['same'] and not stages['first_noisy_input']['same']
    assert not stages['first_denoised']['same'] and not stages['first_guided_score']['same']
    iva_std=left['iva'].std(axis=-1,ddof=1).ravel().tolist()
result=dict(index=prior['index'],seed=prior['seed'],device='cpu',full_run_device='cuda',mixture_sha256=prior['input_sha256'],
            checkpoint_sha256=sha(root/'models/arraydps/model_ckpt.pt'),full_run_comparison_sha256=sha(published),
            raw_tensor_archives={p.name:sha(p) for p in (a,b)},iva_standard_deviations=iva_std,
            sampler_sha256={name:sha(root/'src'/repo/'src/sampler_spatial_v1_reverb_iva_8kHz.py')
                            for name,repo in [('paper','arraydps-equations'),('readme','arraydps-paper')]},
            stages=stages,scope='Controlled CPU trace to the first guided score on the same raw input, seed and weights as the two completed 400-step GPU controls. Source separation scores are from those separate GPU runs.',
            SI_SDR_dB={k:prior[k]['SI_SDR_dB'] for k in ('paper','release_readme')})
out=base/'evidence/inputs/arraydps-first-step-0001.json'
out.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
print(iva_std,[(k,stages[k]['max_absolute_error']) for k in ('initial_state','first_noisy_input','first_denoised','first_guided_score')])
