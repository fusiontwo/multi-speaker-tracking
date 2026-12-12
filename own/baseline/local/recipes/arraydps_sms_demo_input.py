"""Write the five FGNT WAV roles for one render and verify the native ArrayDPS three/six-channel reader."""
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
source=root/'src/arraydps'
sys.path.insert(0,str(source))
from src.dataset_sms_wsj import SMSWSJDataset


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify(uid):
    number=uid.split('_')[0]
    proof=base/'evidence/inputs'/f'arraydps-sms-author-render-{number}.json'
    render=json.loads(proof.read_bytes())
    assert render['example']==uid
    folder=root/'outputs/arraydps-sms-demo-renders'/uid
    signals=folder/'signals.npz'
    assert sha(signals)==render['six_channel_outputs_sha256']
    rev=json.loads((base/'locks/sources.json').read_bytes())['arraydps']['commit']
    loader='src/dataset_sms_wsj.py'
    subprocess.run(['git','-C',source,'diff','--quiet',rev,'--',loader],check=True)
    dataset=folder/'native-input'
    legacy=torchaudio.__version__.split('+')[0]=='0.11.0'
    bridge=folder/'native-input-sox-011'
    hashes={}
    checks={}
    backend_checks={}
    with np.load(signals,allow_pickle=False) as values:
        for role,key in [('observation','observation'),('early','speech_reverberation_early'),('tail','speech_reverberation_tail')]:
            waves=values[key]
            waves=waves[None] if role=='observation' else waves
            for i,signal in enumerate(waves):
                filename=uid+('' if role=='observation' else f'_{i}')+'.wav'
                path=dataset/role/'test_eval92'/filename
                path.parent.mkdir(parents=True,exist_ok=True)
                if not path.exists():
                    tmp=path.with_suffix('.pending')
                    sf.write(str(tmp),signal.T,8000,format='WAV',subtype='FLOAT')
                    tmp.replace(path)
                data,rate=sf.read(str(path),dtype='float32',always_2d=True)
                assert sf.info(str(path)).subtype=='FLOAT' and rate==8000 and np.array_equal(data.T,signal)
                hashes[str(path.relative_to(dataset))]=sha(path)
                if legacy:
                    assert torchaudio.get_audio_backend()=='sox_io'
                    canonical,rate=torchaudio.load(str(path))
                    torchaudio.set_audio_backend('soundfile')
                    try:
                        secondary,rate_sf=torchaudio.load(str(path))
                    finally:
                        torchaudio.set_audio_backend('sox_io')
                    assert rate==rate_sf==8000 and np.array_equal(secondary.numpy(),signal)
                    mapped=bridge/path.relative_to(dataset)
                    mapped.parent.mkdir(parents=True,exist_ok=True)
                    if not mapped.exists():
                        temp=mapped.with_suffix('.pending')
                        sf.write(str(temp),canonical.numpy().T,8000,format='WAV',subtype='FLOAT')
                        temp.replace(mapped)
                    recovered,_=sf.read(str(mapped),dtype='float32',always_2d=True)
                    assert np.array_equal(recovered.T,canonical.numpy())
                    backend_checks[str(path.relative_to(dataset))]=dict(sox_reader_export_sha256=sha(mapped),
                        sample_values=signal.size,different=int(np.count_nonzero(canonical.numpy()!=signal)),
                        max_abs=float(np.max(np.abs(canonical.numpy()-signal))))
        for channels in (3,6):
            ds=SMSWSJDataset(str(dataset),num_channels=channels)
            assert len(ds)==1 and ds.observation_files==[uid+'.wav']
            assert ds.indices==([0,2,4] if channels==3 else list(range(6)))
            mix,early,tail=ds[0]
            if not legacy:
                prior=json.loads((base/'evidence/inputs'/f'arraydps-sms-native-input-{number}-sox011.json').read_bytes())
                assert prior['files']==hashes and prior['render_sha256']==sha(proof)
                for rel,saved in prior['float_wav_backend_comparison'].items():
                    assert sha(bridge/rel)==saved['sox_reader_export_sha256']
                restored=dict(zip(('observation','early','tail'),SMSWSJDataset(str(bridge),num_channels=channels)[0]))
            checks[str(channels)]={}
            for key,tensor,array in [('observation',mix,values['observation'][ds.indices]),
                    ('early',early,values['speech_reverberation_early'][:,ds.indices]),
                    ('tail',tail,values['speech_reverberation_tail'][:,ds.indices])]:
                a=tensor.contiguous().numpy()
                assert a.shape==array.shape and np.isfinite(a).all()
                digest=hashlib.sha256(a.tobytes()).hexdigest()
                item=dict(shape=list(a.shape),samples=a.size,sha256=digest,
                          different_from_float_wav=int(np.count_nonzero(a!=array)),max_abs=float(np.max(np.abs(a-array))))
                if legacy:
                    names=[uid+'.wav'] if key=='observation' else [f'{uid}_{i}.wav' for i in range(2)]
                    ref=[sf.read(str(bridge/key/'test_eval92'/n),dtype='float32',always_2d=True)[0].T[ds.indices] for n in names]
                    assert np.array_equal(a,ref[0] if key=='observation' else np.stack(ref))
                else:
                    assert np.array_equal(a,array)
                    bridged=restored[key].contiguous().numpy()
                    item['original_reader_via_export_sha256']=hashlib.sha256(bridged.tobytes()).hexdigest()
                    assert item['original_reader_via_export_sha256']==prior['native_inputs'][str(channels)][key]['sha256']
                checks[str(channels)][key]=item
    receipt=dict(example=uid,render_sha256=sha(proof),source_commit=rev,loader_sha256=sha(source/loader),
                 files=hashes,native_inputs=checks,float_wav_backend_comparison=backend_checks,
                 python=sys.executable,torch=torch.__version__,torchaudio=torchaudio.__version__,
                 scope='ArrayDPS reader on a six-channel reconstruction from two author PCM16 playback sources.')
    backend='sox011' if legacy else 'modern'
    (base/'evidence/inputs'/f'arraydps-sms-native-input-{number}-{backend}.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(uid,{k:v['observation']['shape'] for k,v in checks.items()},flush=True)

if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('example')
    verify(p.parse_args().example)
