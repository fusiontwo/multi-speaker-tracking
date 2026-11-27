"""Isolate the published training-objective discrepancy on one complete author demo."""
import hashlib
import json
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
from unittest.mock import patch

import numpy as np
import soundfile as sf
import torch
from torch.nn import functional as F

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
src = root/'src/spatex'
sys.path.insert(0,str(src))
from pact.inference import encode_azimuth, load_model

archived = '9f9f2b5fe55ddbe15522a45d574526f368a05c48'
released = json.loads((base/'locks/sources.json').read_bytes())['spatex']['commit']


def sha(data):
    return hashlib.sha256(data).hexdigest()


def blob(revision,path):
    return subprocess.check_output(['git','-C',src,'show',revision+':'+path])


def release_bytes(path):
    raw = (src/path).read_bytes()
    assert raw == blob(released,path), path
    return raw


def signal(scene,kind):
    channels = []
    files = {}
    for channel in range(1,scene['microphones']+1):
        name = f"docs/demo/audio/{scene['id']}/{kind}_mic{channel}.wav"
        files[name] = sha(release_bytes(name))
        values, rate = sf.read(src/name,dtype='float32')
        assert rate == 8000 and values.shape == (48000,)
        channels.append(values)
    return torch.from_numpy(np.stack(channels)).unsqueeze(0),files


def main():
    torch.set_num_threads(1)
    doc = json.loads(release_bytes('docs/demo/manifest.json'))
    scene, = [s for s in doc['scenes'] if s['id']=='fixed']
    assert scene['playback_gain']==1 and scene['duration']==6.0
    mix,mix_files=signal(scene,'mixture')
    target,target_files=signal(scene,'reference')
    checkpoint=src/'checkpoints/spatex_variable.pt'
    assert sha(release_bytes(str(checkpoint.relative_to(src))))==doc['checkpoint_sha256']
    train=blob(archived,'configs/archived/pact_full.json')
    manuscript=blob(archived,'configs/manuscript/pact_full.json')
    release=release_bytes('configs/spatex_variable.json')
    before,after=[json.loads(data)['model_params'] for data in (train,manuscript)]
    assert json.loads(release)['model_params']==before
    assert {k for k in before.keys()|after.keys() if before.get(k)!=after.get(k)}=={'act_loss_weight'}
    assert (before['act_loss_weight'],after['act_loss_weight'])==(0.1,0.)
    xyz=torch.tensor(scene['mic_xyz'],dtype=torch.float32).unsqueeze(0)
    mask=torch.ones(mix.shape[:2])
    clue=encode_azimuth(scene['azimuth']).unsqueeze(0)
    dest=root/'outputs/spatex-activity-objective-control'
    dest.mkdir(exist_ok=True)
    waveforms={}
    runs={}
    native_bce=F.binary_cross_entropy_with_logits
    with TemporaryDirectory() as temp, torch.inference_mode():
        for name,config in [('archived',train),('manuscript',manuscript)]:
            path=Path(temp)/(name+'.json')
            path.write_bytes(config)
            model=load_model(path,checkpoint,'cpu')
            bce=[]
            def capture(*args,**kwargs):
                value=native_bce(*args,**kwargs)
                bce.append(float(value))
                return value
            with patch.object(F,'binary_cross_entropy_with_logits',side_effect=capture):
                prediction,loss=model(mix,gt=target,azim_vec=clue,mic_mask=mask,mic_xyz=xyz)
            wave=prediction.detach().numpy()
            assert wave.shape==tuple(mix.shape) and np.isfinite(wave).all()
            waveforms[name]=wave
            np.save(dest/(name+'.npy'),wave,allow_pickle=False)
            runs[name]=dict(config_sha256=sha(config),loss=float(loss),activity_BCE=bce,
                            output_sha256=sha(wave.tobytes()),array_file_sha256=sha((dest/(name+'.npy')).read_bytes()))
    diff=waveforms['archived']-waveforms['manuscript']
    observed=runs['archived']['loss']-runs['manuscript']['loss']
    bce,=runs['archived']['activity_BCE']
    assert runs['manuscript']['activity_BCE']==[] and abs(observed-0.1*bce)<1e-6
    receipt=dict(source_revision=released,archive_revision=archived,checkpoint_sha256=doc['checkpoint_sha256'],
                 runtime=sys.executable,torch=torch.__version__,scene=scene['id'],input_files={**mix_files,**target_files},
                 network_sha256=sha(release_bytes('src/training/network_TACDeFTAN2.py')),frames=mix.shape[-1],
                 microphones=mix.shape[1],config_field='act_loss_weight',values=[0.1,0.0],runs=runs,
                 different_samples=int(np.count_nonzero(diff)),max_abs=float(np.abs(diff).max()),
                 loss_difference=observed,weighted_BCE=0.1*bce,
                 scope='Fixed release checkpoint, official six-second demo and evaluation forward with target. No retraining or change to benchmark runs.')
    assert receipt['different_samples']==0
    (base/'evidence/inputs/spatex-activity-objective-control.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(receipt['different_samples'],observed,0.1*bce,flush=True)


if __name__=='__main__':
    main()
