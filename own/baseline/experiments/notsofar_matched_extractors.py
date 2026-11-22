"""Run the 400-step blind prior and the 1000-update Small model on the same original mixtures."""
import argparse
import fcntl
import json
from pathlib import Path
import subprocess
import time

import numpy as np
import soundfile as sf

from evaluation.io import digest,read_jsonl,write_jsonl

M=Path('results/metrics')
OUT=M/'notsofar_matched_extractors'
MCA=M/'mca_original_simulation/beamforming'
SPATIAL=M/'spatialnet_thousand_updates_libricss/model.pt'
SOURCE=Path('data_external/notsofar_simulation_ranges/receipt.json')
CONFIG=Path('configs/notsofar_matched_extractors.json')
PRIOR=Path('checkpoints/arraydps/model_ckpt.pt')


def prepare():
    OUT.mkdir(exist_ok=True)
    rows=json.loads(SOURCE.read_text())['records']
    activity=read_jsonl(MCA/'sources.jsonl')
    roster=[]
    for r in rows:
        if r['split']!='val':continue
        source=r['source'];start=r['start_sample'];key=source+'_'+str(start)
        selected=[s for s in activity if (s['source'],s['crop_start_sample'])==(source,start)]
        speakers=[s['slot'] for s in selected if s['scored']]
        if len(speakers)<2:continue
        d=OUT/key;d.mkdir(exist_ok=True)
        if digest(r['arrays'])!=r['arrays_sha256'] or digest(r['metadata'])!=r['metadata_sha256']:
            raise ValueError('Original data changed')
        a=np.load(r['arrays']);columns=json.loads(Path(r['metadata']).read_text())['columns']
        mix=(a['mixture']/float(columns['mixture_scale']['values'])).astype('float32')
        path=d/'native_mix.wav'
        if not path.exists():sf.write(path,mix,16000,subtype='FLOAT')
        x,rate=sf.read(path,dtype='float32',always_2d=True)
        if rate!=16000 or x.shape!=(48000,7) or not np.array_equal(x,mix):raise ValueError('Mixture changed on export')
        roster.append(dict(dataset='notsofar_simulation',session=key,split='val',source=source,start=start,
            reference_slots=speakers,original_arrays=r['arrays'],metadata=r['metadata'],original_sha256=r['arrays_sha256'],
            pcm_sha256=digest(path),recordings=[dict(recording='native',audio_paths=[str(path)],channels=7,sample_rate=16000)]))
    if len(roster)!=5 or sum(len(r['reference_slots']) for r in roster)!=13:raise ValueError('Unexpected multicondition roster')
    write_jsonl(OUT/'manifest.jsonl',roster)
    spec=dict(roster=digest(OUT/'manifest.jsonl'),config=digest(CONFIG),runner=digest(__file__),source=digest(SOURCE),
              mca=digest(MCA/'sources.jsonl'),spatialnet=digest(SPATIAL),arraydps=digest(PRIOR))
    path=OUT/'protocol.json'
    if path.exists() and json.loads(path.read_text())!=spec:raise ValueError('Unmatched experiment')
    path.write_text(json.dumps(spec,indent=2)+'\n')
    return roster


def run():
    import torch
    from baselines.spatialnet.system import SpatialSystem
    from baselines.spatialnet.continuous import stitch
    rows=prepare();cfg=json.loads(CONFIG.read_text())
    state=torch.load(SPATIAL,weights_only=True,map_location='cpu')
    if state['updates']!=1000:raise ValueError('Unexpected intermediate checkpoint')
    torch.manual_seed(cfg['seed']);torch.set_num_threads(2)
    model=SpatialSystem(state['config']);model.load_state_dict(state['state_dict'],strict=True);model.eval()
    runs=[]
    for r in rows:
        folder=OUT/r['session'];p=folder/'spatialnet.json'
        if not p.exists():
            wave,rate=sf.read(folder/'native_mix.wav',always_2d=True,dtype='float32')
            begin=time.perf_counter()
            with torch.inference_mode():y,windows=stitch(torch.from_numpy(wave.T),model,sample_rate=rate)
            seconds=time.perf_counter()-begin;outputs=[]
            for i,series in enumerate(y):
                path=folder/f'spatialnet_{i}.wav';sf.write(path,series.numpy(),rate,subtype='FLOAT');outputs.append(digest(path))
            p.write_text(json.dumps(dict(output_sha256=outputs,seconds=seconds,device='cpu',chunks=windows,input_sha256=r['pcm_sha256']))+'\n')
        for name,channels in cfg['subsets'].items():
            dest=folder/name;dest.mkdir(exist_ok=True)
            cmd=['.venv-gpu/bin/python','-u','-m','baselines.arraydps.run','--manifest',str(OUT/'manifest.jsonl'),'--dataset',r['dataset'],
                '--session',r['session'],'--recording','native','--start','0','--duration','3','--channels',*map(str,channels),'--speakers',str(len(r['reference_slots'])),
                '--speaker-count-source','oracle','--steps',str(cfg['steps']),'--seed',str(cfg['seed']),'--trials','1','--recipe',cfg['recipe'],'--output',str(dest)]
            file=dest/'run.json'
            if not file.exists():
                begin=time.perf_counter()
                with (dest/'execution.log').open('a') as log:subprocess.run(cmd,stdout=log,stderr=subprocess.STDOUT,check=True)
                (dest/'command.json').write_text(json.dumps(dict(argv=cmd,wall_seconds=time.perf_counter()-begin),indent=2)+'\n')
            receipt=json.loads(file.read_text())
            for k,v in dict(num_sources=len(r['reference_slots']),steps=400,trials=1,recipe='official_code',channels=channels,checkpoint_sha256=digest(PRIOR)).items():
                if receipt[k]!=v:raise ValueError('Wrong sampler profile')
            runs.append(dict(session=r['session'],subset=name,sha256=digest(file)))
            print(len(runs),10,r['session'],name,flush=True)
    (OUT/'inference_complete.json').write_text(json.dumps(dict(runs=runs,protocol_sha256=digest(OUT/'protocol.json')),indent=2)+'\n')


if __name__=='__main__':
    OUT.mkdir(exist_ok=True)
    guard=(OUT/'run.lock').open('a');fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
    run()
