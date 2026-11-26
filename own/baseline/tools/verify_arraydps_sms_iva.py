"""Compare the native 3-channel IVA initialization on SMS-WSJ demo room renders with author WAVs."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
from omegaconf import OmegaConf
import soundfile as sf
import torch

from compare_arraydps_iva import align,sha
base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/arraydps-paper'
sys.path.insert(0,str(src))
from src.dataset_sms_wsj import SMSWSJDataset
from src.sampler_spatial_v1_reverb_iva_8kHz import Sampler


def read(path):
    return json.loads(path.read_bytes())


def verify(uid):
    number=uid.split('_')[0]
    evidence=base/'evidence/inputs'
    proof=evidence/f'arraydps-sms-native-input-{number}-sox011.json'
    prepared=read(proof)
    assert sys.executable==prepared['python'] and torch.__version__==prepared['torch']
    pub=read(evidence/'arraydps-sms-author-iva.json')
    assert uid in pub['examples']
    obs=root/'outputs/arraydps-sms-demo-renders'/uid/'native-input'
    ds=SMSWSJDataset(str(obs),num_channels=3)
    assert ds.indices==[0,2,4] and ds.observation_files==[uid+'.wav']
    mixture=ds[0][0].contiguous()
    assert hashlib.sha256(mixture.numpy().tobytes()).hexdigest()==prepared['native_inputs']['3']['observation']['sha256']
    refs=[]
    for i in (1,2):
        key=f'demo_results/IVA/3ch_smswsj/{uid}/s{i}.wav'
        file=root/'data/arraydps/author-spatial'/key
        assert sha(file)==pub['files'][key]['file_sha256']
        wave,sr=sf.read(str(file),dtype='float32')
        assert sr==8000 and wave.shape==(mixture.shape[-1],)
        refs.append(wave)
    cfg=OmegaConf.load(src/'conf/conf_libritts_unet1d_attention_8k.yaml')
    assert subprocess.check_output(['git','-C',src,'diff'])==(base/'patches/arraydps-sampler-import.patch').read_bytes()
    for file in ('src/IVA.py','src/dataset_sms_wsj.py'):
        assert sha(src/file)==sha(root/'src/arraydps'/file)
    iva=Sampler(None,None,cfg,n_spks=2,n_ch=3).IVA
    out=obs.parent/'iva'
    out.mkdir(exist_ok=True)
    results={}
    with torch.no_grad():
        for name,n in [('standalone',0),('warm_start',(1<<(mixture.shape[-1]-1).bit_length())-mixture.shape[-1])]:
            path=out/(name+'.npz')
            state=out/(name+'.json')
            if state.exists():
                saved=read(state)
                assert saved['input_receipt_sha256']==sha(proof) and saved['archive_sha256']==sha(path)
            else:
                torch.manual_seed(0)
                pcm=iva(torch.nn.functional.pad(mixture.unsqueeze(0),(0,n)))[0,:,:mixture.shape[-1]].numpy()
                assert pcm.shape==np.shape(refs) and np.isfinite(pcm).all()
                np.savez_compressed(path,output=pcm)
                state.write_text(json.dumps(dict(input_receipt_sha256=sha(proof),archive_sha256=sha(path)),indent=2)+'\n')
            with np.load(path,allow_pickle=False) as archive:
                samples=archive['output']
            results[name]=dict(padding=n,waveform_file_sha256=sha(path),matching=align(np.stack(refs),samples))
    record=dict(example=uid,author_iva_receipt_sha256=sha(evidence/'arraydps-sms-author-iva.json'),source_commit=prepared['source_commit'],
                input_receipt_sha256=sha(proof),official_iva_sha256=sha(src/'src/IVA.py'),python=sys.executable,results=results,
                scope='IVA stage, separately for the published baseline without padding and the native diffusion padding rule. Source order is permutation-invariant.')
    (evidence/f'arraydps-sms-iva-{number}.json').write_text(json.dumps(record,indent=2)+'\n')
    print(uid,{k:[round(c['correlation'],6) for c in v['matching']] for k,v in results.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('example')
    torch.set_num_threads(1)
    verify(p.parse_args().example)
