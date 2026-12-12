"""Trace three author-published multichannel scenes from the generator to original float outputs."""
import argparse
import hashlib
import json
from pathlib import Path
import sys

import numpy as np
import soundfile as sf
import torch
import torchaudio

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
src=root/'src/spatex'
sys.path.insert(0,str(src))
from pact import load_model,extract
from src.training import build_testsets as builder

def digest(path):return hashlib.sha256(path.read_bytes()).hexdigest()
def as_array(x):return x.detach().cpu().numpy() if isinstance(x,torch.Tensor) else np.asarray(x)

parser=argparse.ArgumentParser()
parser.add_argument('output',type=Path)
args=parser.parse_args()
args.output.mkdir(exist_ok=False,parents=True)
demo=src/'docs/demo'
manifest=json.loads((demo/'manifest.json').read_text())
checkpoint=src/'checkpoints/spatex_variable.pt'
config=src/'configs/spatex_variable.json'
assert digest(checkpoint)==manifest['checkpoint_sha256'] and digest(config)==manifest['configuration_sha256']
torch.set_num_threads(1)
net=load_model(config,checkpoint,'cpu')
builder.COMMON['input_dir']=str(root/'data/libri-verified/LibriSpeech')
report=[]
for scene in manifest['scenes']:
    name=scene['id']
    dest=args.output/name
    dest.mkdir()
    assert scene['sample_rate']==8000 and scene['playback_gain']==1.0
    ds,cfg=builder._make_dataset(scene['duration'],500,builder._subset_configs()[scene['subset']])
    sample=ds[int(scene['source_scene'])]
    m=int(sample['metadata']['n_valid_mics'])
    physical=as_array(sample['metadata']['mic_xyz'])[:m]
    checks={}
    for signal,playback in [('mixture','mixture'),('target','reference')]:
        pub=np.stack([sf.read(str(demo/'audio'/name/(playback+'_mic'+str(i)+'.wav')),dtype='int16')[0] for i in range(1,scene['microphones']+1)],axis=1)
        published=dest/('published-'+signal+'.wav')
        torchaudio.save(str(published),torch.from_numpy(pub.T.copy()),8000,encoding='PCM_S',bits_per_sample=16)
        generated=dest/('generated-'+signal+'.wav')
        builder._save_audio_int16(generated,sample[signal][:m],8000)
        regenerated,sr=sf.read(str(generated),dtype='int16',always_2d=True)
        assert sr==8000
        checks[signal]=dict(original_source_sha256=scene['source_hashes'][signal],restored_source_sha256=digest(published),
            generated_sha256=digest(generated),released_shape=list(pub.shape),regenerated_shape=list(regenerated.shape),
            max_pcm_difference=int(np.abs(pub.astype(np.int32)-regenerated.astype(np.int32)).max()) if pub.shape==regenerated.shape else None)
    signal,sr=sf.read(str(dest/'published-mixture.wav'),dtype='float32',always_2d=True)
    mix=torch.from_numpy(signal.T.copy()).unsqueeze(0)
    xyz=torch.tensor(scene['mic_xyz'],dtype=torch.float32).unsqueeze(0)
    with torch.inference_mode():pred=extract(net,mix,xyz,scene['azimuth'])[0].cpu().numpy().T
    published_pred,hz=sf.read(str(demo/scene['multichannel_download']),dtype='float32',always_2d=True)
    assert pred.shape==published_pred.shape and sr==hz==8000 and np.isfinite(pred).all()
    np.save(dest/'estimate.npy',pred)
    delta=np.abs(pred-published_pred)
    report.append(dict(scene=name,source_scene=scene['source_scene'],subset=scene['subset'],signals=checks,
        regenerated_azimuth=float(sample['metadata']['azim_deg']),released_azimuth=scene['azimuth'],
        max_geometry_difference=float(np.abs(physical-np.asarray(scene['mic_xyz'])).max()) if m==scene['microphones'] else None,
        released_output_sha256=digest(demo/scene['multichannel_download']),computed_array_sha256=digest(dest/'estimate.npy'),
        max_output_abs_error=float(delta.max()),mean_output_abs_error=float(delta.mean()),exact_float_samples=int((delta==0).sum()),
        total_float_samples=delta.size))
    print(name,checks,'output maximum absolute difference',float(delta.max()),flush=True)
(args.output/'recordings.json').write_text(json.dumps(dict(model_sha256=digest(checkpoint),manifest_sha256=digest(demo/'manifest.json'),scenes=report),indent=2)+'\n')
