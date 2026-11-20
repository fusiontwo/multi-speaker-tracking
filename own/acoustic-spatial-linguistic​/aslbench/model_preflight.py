"""Sequential real inference checks before committing the remaining overnight queue."""
import argparse
import gc
import json
import sys
import time
from pathlib import Path
import numpy as np
import soundfile as sf
import torch
from .common import ROOT,load_manifest,load_audio,dump,progress

def run(args):
    out=Path(args.output);out.mkdir(parents=True,exist_ok=True)
    from .models import AcousticModels
    acoustic=AcousticModels(asr=False,embedding=True)
    row=load_manifest('libricss','dev')[0];x=load_audio(row,start=3,end=12,mono=True)[:,0]
    embedding=acoustic.embed(x)
    if embedding.shape!=(192,) or not np.isfinite(embedding).all():raise RuntimeError('Invalid ECAPA embedding')
    dump(out/'ecapa.json',dict(shape=list(embedding.shape),norm=float(np.linalg.norm(embedding))))
    del acoustic;gc.collect();torch.cuda.empty_cache()
    sys.path.insert(0,str(ROOT/'vendor/speakerbeam/src'))
    from models.td_speakerbeam import TimeDomainSpeakerBeam
    state=torch.load(ROOT/'vendor/speakerbeam/example/model.pth',map_location='cpu',weights_only=False)
    tse=TimeDomainSpeakerBeam(**state['model_args']);tse.load_state_dict(state['state_dict']);tse.cuda().eval()
    mix,sr=sf.read(ROOT/'vendor/speakerbeam/example/mixture.wav',dtype='float32')
    enrollment,ersr=sf.read(ROOT/'vendor/speakerbeam/example/enrollment.wav',dtype='float32')
    if sr!=8000 or ersr!=8000:raise RuntimeError('SpeakerBeam example sample rate changed')
    with torch.inference_mode():y=tse(torch.tensor(mix[None],device='cuda'),torch.tensor(enrollment[None],device='cuda')).cpu().numpy()
    if y.shape[-1]!=len(mix) or not np.isfinite(y).all():raise RuntimeError('Invalid SpeakerBeam output')
    dump(out/'speakerbeam.json',dict(input_samples=len(mix),shape=list(y.shape),output_rms=float(np.sqrt(np.mean(y*y)))))
    del tse,state;gc.collect();torch.cuda.empty_cache()
    for name in ['text','audio']:
        start=time.monotonic()
        while not (ROOT/'models'/f'{name}.receipt.json').exists():
            if time.monotonic()-start>5400:raise RuntimeError(f'{name} download not ready after 90 min')
            progress('model_preflight',waiting_for=name);time.sleep(10)
        if name=='text':
            from .language_experiment import TextModel
            model=TextModel();res=model.generate('There is one speaker, spk_0. Return exactly JSON with speaker spk_0 and abstain false.',64)
        else:
            from .audio_language_experiment import AudioModel
            model=AudioModel();res=model.generate(x)
        dump(out/(name+'.json'),res)
        # Schema validity is measured, not repaired with fabricated output.
        if not isinstance(res['raw'],str) or not res['raw'].strip():raise RuntimeError(f'{name} returned an empty response')
        del model;gc.collect();torch.cuda.empty_cache()
    dump(out/'completion.json',dict(status='completed',note='Inference compatibility only; not a benchmark result.'))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--output',required=True);run(p.parse_args())
