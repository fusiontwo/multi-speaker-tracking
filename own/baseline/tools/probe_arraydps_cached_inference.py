"""Apply the independently tested FCP cache in one isolated full-length, same-seed Table 2 trial."""
import hashlib
import json
from pathlib import Path
import shutil
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import MethodType

import numpy as np
import soundfile as sf
import torch

from verify_arraydps_mixture_stft_cache import base, root, patch, digest, read_module

sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial import SRC, build_sampler, run
from arraydps_spatial_benchmark import restored_roster, trial_seed, verified

def main():
    output=root/'outputs/arraydps-table2-0000-cache-check'
    if output.exists(): raise FileExistsError(output)
    proofs={}
    for dev in ('cpu','cuda'):
        file=base/f'evidence/inputs/arraydps-mixture-stft-cache-{dev}.json'
        proof=json.loads(file.read_bytes())
        assert proof['patch_sha256']==digest(patch) and all(len(it['exact_product_sha256'])==8 for it in proof['runs'])
        proofs[dev]=digest(file)
    seed=trial_seed(2,4,0,0,False)
    control=root/'outputs/arraydps-table2-primary/0000/trial0'
    row=restored_roster(2)[0]
    verified(control,row,4,seed)
    prior=json.loads((control/'recordings.json').read_bytes())
    assert Path(sys.executable)==Path(prior['executable']) and prior['steps']==400
    checkpoint=root/'models/arraydps/model_ckpt.pt'
    checkpoint_hash=digest(checkpoint)
    assert checkpoint_hash==json.loads((base/'locks/direct.json').read_bytes())['arraydps/model_ckpt.pt']['sha256']
    path=root/'data/arraydps/merl-2mix-test/0000/mix.flac'
    raw_hash=digest(path)
    assert raw_hash==prior['mixture_sha256']==row['files']['mix']['sha256']
    audio,rate=sf.read(path,dtype='float32',always_2d=True)
    assert rate==8000 and len(audio)==prior['frames']
    audio=audio[:,np.array(prior['channels'])-1]
    assert hashlib.sha256(audio.tobytes()).hexdigest()==prior['analysis_pcm_sha256']
    torch.cuda.set_per_process_memory_fraction(prior['cuda_memory_fraction'])
    device=torch.device('cuda')
    sampler=build_sampler(2,4,400,device)
    with TemporaryDirectory() as temp:
        work=Path(temp);(work/'src').mkdir()
        native=SRC/'src/FCP.py'
        assert digest(native)==proof['original_sha256']
        shutil.copyfile(native,work/'src/FCP.py')
        subprocess.run(['patch','-s','-p1','-i',patch],cwd=work,check=True)
        assert digest(work/'src/FCP.py')==proof['patched_sha256']
        optimized=read_module('fcp_cached_trial',work/'src/FCP.py').FCP_V1
        state=None
        calls=prepared_count=0
        def forward(op,anchor,mixture,G_conj=None):
            nonlocal state,calls,prepared_count
            if state is None or state[0] is not mixture:
                state=optimized.prepare_mixture(op,mixture)
                prepared_count+=1
            calls+=1
            return optimized.forward(op,anchor,mixture,G_conj,prepared=state)
        sampler.spatialization.forward=MethodType(forward,sampler.spatialization)
        started=time.monotonic()
        result,likelihood=run(sampler,audio,2,device,seed)
        seconds=time.monotonic()-started
    assert calls==2*prior['steps']+1 and prepared_count==2
    with np.load(control/'reference_channel.npz',allow_pickle=False) as f:reference=f['estimates']
    assert result.shape==reference.shape and result.dtype==reference.dtype and np.isfinite(result).all() and np.isfinite(likelihood)
    candidate_hash=hashlib.sha256(result.tobytes()).hexdigest()
    output.mkdir(exist_ok=False)
    np.savez_compressed(output/'reference_channel.npz',estimates=result)
    record=dict(raw_sha256=raw_hash,checkpoint_sha256=checkpoint_hash,seed=seed,steps=400,frames=len(audio),
                conditioning_calls=calls,prepared_mixtures=prepared_count,original_receipt_sha256=digest(control/'recordings.json'),
                prerequisites=proofs,patch_sha256=digest(patch),original_estimates_sha256=prior['estimates_sha256'],
                candidate_estimates_sha256=candidate_hash,
                reference_seconds=prior['inference_seconds'],candidate_seconds=seconds,
                original_snr=prior['reconstruction_snr'],candidate_snr=likelihood,max_abs_sample_difference=float(np.abs(result-reference).max()),
                different_samples=int(np.count_nonzero(result!=reference)),candidate_peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                identical=bool(candidate_hash==prior['estimates_sha256'] and likelihood==prior['reconstruction_snr']))
    report=json.dumps(record,indent=2)+'\n'
    (output/'comparison.json').write_text(report)
    (base/'evidence/inputs/arraydps-same-seed-cached-full-trial.json').write_text(report)
    print(record['identical'],record['different_samples'],seconds)
if __name__=='__main__':main()
