"""Same-scene spectral interventions and physical microphone subsets, with frozen weights."""
from contextlib import ExitStack
import json
from pathlib import Path
import subprocess
import sys
import tempfile
from time import perf_counter

import numpy as np
import pandas as pd
import soundfile as sf
from scipy.signal import resample_poly
import torch

from baselines.spatialnet.infer_milestone import extract
from baselines.spatialnet.system import load_trained
from evaluation.io import digest, read_jsonl
from evaluation.metrics import si_sdr
from experiments.notsofar_extractor_analysis import assign,full_outputs
from experiments.notsofar_matched_extractors import OUT as ORIGINAL, CONFIG, MCA
from experiments.spatialnet_paper_streams import WEIGHTS
from experiments.spatialnet_representation_ablation import intervention
from experiments.reanalysis.census import OUT,read
from scripts.serial_experiments import save


def main():
    dst=OUT/'acoustics'
    dst.mkdir(exist_ok=True,parents=True)
    roster=ORIGINAL/'manifest.jsonl'
    cfg=read(CONFIG)
    assert digest(roster)==read(ORIGINAL/'protocol.json')['roster']
    windows={(s['source'],s['crop_start_sample']):s for s in read_jsonl(MCA/'sources.jsonl')}
    spatial=load_trained(WEIGHTS[10000],'cuda')[0].eval()
    torch.set_num_threads(2)
    actions=['full','remove_IPD','remove_ILD','remove_cross_band','remove_narrow_band',*cfg['subsets']]
    rows=[]
    for i,s in enumerate(read_jsonl(roster)):
        src=s['recordings'][0]['audio_paths'][0]
        assert digest(src)==s['pcm_sha256'] and digest(s['original_arrays'])==s['original_sha256']
        wave,sr=sf.read(src,dtype='float32',always_2d=True)
        col=read(s['metadata'])['columns']
        with np.load(s['original_arrays']) as z:
            y=z['gt_spk_direct_early_echoes'][:,0,:]/float(col['gt_spk_direct_early_echoes_scale']['values'])
        old=windows[s['source'],s['start']]
        sl=slice(old['score_start']//2+32,old['score_end']//2-32)
        ids=s['reference_slots']
        truth=resample_poly(y,1,2,axis=0)[sl][:,ids].T
        raw=resample_poly(wave[:,0].astype(float),1,2)[sl]
        baseline=[si_sdr(v,raw) for v in truth]
        for action in actions:
            result=dst/f'{i}_{action}.json'
            if result.exists():
                record=read(result)
                assert record['source_hash']==s['original_sha256'] and record['driver']==digest(__file__)
            else:
                t=perf_counter()
                if action in cfg['subsets']:
                    with tempfile.TemporaryDirectory(dir='/dev/shm',prefix='array-subset-') as tmp:
                        args=[sys.executable,'-m','baselines.arraydps.run','--manifest',str(roster),'--dataset',s['dataset'],
                              '--session',s['session'],'--recording','native','--start','0','--duration','3','--channels',
                              *map(str,cfg['subsets'][action]),'--speakers',str(len(ids)),'--speaker-count-source','oracle',
                              '--deterministic-backend','--output',tmp]
                        with (dst/f'{i}_{action}.log').open('w') as log:
                            subprocess.run(args,stdout=log,stderr=subprocess.STDOUT,check=True)
                        receipt=read(Path(tmp)/'run.json')
                        assert receipt['prior_parameter_graph']=='release' and receipt['steps']==400
                        output=full_outputs(Path(tmp),'trial0_reference_s{}.wav',len(ids),8000)
                        model=receipt['checkpoint_sha256']
                        cost=receipt['measurements'][0]['sampling_and_postfilter_seconds']
                else:
                    with ExitStack() as stack:
                        intervention(spatial,action,stack)
                        signals,_=extract(spatial,wave,sr,'cuda')
                    cost=perf_counter()-t
                    model=digest(WEIGHTS[10000])
                    output=resample_poly(signals.astype(float),1,2,axis=1)
                matches=assign(truth,output[:,sl])
                entries=[]
                for j,slot in enumerate(ids):
                    stream,value=matches.get(j,(None,None))
                    entries.append(dict(scene=s['source'],crop=i,target=slot,action=action,roster=len(ids),
                                        raw=baseline[j],stream=stream,SI_SDR=value,gain=None if value is None else value-baseline[j]))
                record=dict(driver=digest(__file__),source_hash=s['original_sha256'],weight=model,
                            inference_seconds=cost,score_start_8k=sl.start,score_stop_8k=sl.stop,rows=entries)
                save(result,record)
            rows.extend(record['rows'])
        print('completed crop',i,flush=True)
    pd.DataFrame(rows).to_csv(dst/'paired.csv',index=False)


if __name__=='__main__':
    main()
