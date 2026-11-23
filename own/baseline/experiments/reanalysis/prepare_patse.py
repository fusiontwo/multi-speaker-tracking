"""Rebuild the frozen PATSE test cache from locally held, hash-verified dry speech and noise."""
import argparse
from copy import deepcopy
from math import gcd
from pathlib import Path
from unittest.mock import patch

import numpy as np
from scipy.signal import resample_poly
import soundfile as sf

from baselines.patse import simulated_dialogues as sim
from evaluation.io import digest, read_jsonl
from experiments.patse_target_validation import PLAN, SCRATCH, OUT as TRAIN, read


def main(verify):
    plan=read(PLAN)
    assert digest(sim.ROOT/'scenes.jsonl')==plan['manifest']
    native={v['session']:v for v in read_jsonl(sim.ROOT/'scenes.jsonl')}
    paths={}
    for root in ('data_external/four_model_patse_sources','data_external/spatialnet_original/audio_cache'):
        paths.update({p.name:p for p in Path(root).rglob('*.flac')})
    noise={p.stem:p for p in Path('data_external/four_model_patse_sources').rglob('*.wav')}
    SCRATCH.mkdir(exist_ok=True)
    for sid in plan['rooms']['test']:
        for solo in ([False,True] if len(native[sid]['speakers'])==2 else [False]):
            tag=sid+('_single' if solo else '')
            meta=read(TRAIN/(tag+'_render.json'))
            target=SCRATCH/(tag+'.npz')
            def local_noise(item,commit,folder=None):
                name=meta['noise_sha256']
                path=noise[name]
                assert digest(path)==name
                wave,sr=sf.read(path,dtype='float32')
                g=gcd(sr,16000)
                return resample_poly(wave,16000//g,sr//g),name
            if verify or not target.exists():
                scene=deepcopy(native[sid])
                if solo:scene['speakers']=scene['speakers'][:1]
                for speaker in scene['speakers']:
                    for event in speaker['events']:
                        event['path']=str(paths[Path(event['path']).name])
                with patch.object(sim,'get_noise',local_noise):
                    x,y,m,info=sim.render(scene,None)
                assert info['rir_sha256']==meta['rir_sha256'] and abs(info['common_gain']-meta['common_gain'])<1.e-6
                if not target.exists():
                    # Publish only after native render and provenance verification.
                    staged=target.with_suffix('.pending.npz')
                    np.savez(staged,x=x,y=y,m=np.stack(m),plan=digest(PLAN))
                    staged.replace(target)
                else:
                    with np.load(target) as z:
                        for key,actual in [('x',x),('y',y),('m',np.stack(m))]:
                            np.testing.assert_array_equal(z[key],actual)
            with np.load(target) as z:
                assert str(z['plan'])==digest(PLAN)
            print(tag,flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--verify-existing',action='store_true',help='Render and compare every existing array sample too')
    main(parser.parse_args().verify_existing)
