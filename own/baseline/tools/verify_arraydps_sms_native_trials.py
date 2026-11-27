"""Score every 400-step separation and the authors' corresponding listening-demo tracks."""
import argparse
import csv
import hashlib
import json
from pathlib import Path
import statistics
import sys

import numpy as np
import soundfile as sf
import torch

from verify_arraydps_sms_iva import base, read, root, src
from src.FCP import FCP_V1
from src.dataset_sms_wsj import SMSWSJDataset
from sdr import batch_SDR_torch
sys.path.insert(0,str(base/'recipes'))
from arraydps_spatial_score import compare, digest, write_json, METRICS


def tracks(paths,hashes,n):
    values=[]
    for path,expected in zip(paths,hashes,strict=True):
        assert digest(path)==expected
        wave,hz=sf.read(path,dtype='float32')
        assert hz==8000 and wave.shape==(n,) and np.isfinite(wave).all()
        values.append(wave)
    return torch.from_numpy(np.stack(values))


def summarize(rows,chosen):
    metrics={k:[r['score']['metrics'][k] for r in rows] for k in METRICS}
    assert all(None not in v for v in metrics.values())
    return dict(trials=len(rows),maximum_likelihood_trial=chosen,
                mean={k:statistics.mean(v) for k,v in metrics.items()},
                population_std={k:statistics.pstdev(v) for k,v in metrics.items()},
                maximum={k:max(v) for k,v in metrics.items()},maximum_likelihood=rows[chosen]['score']['metrics'])


def check(room,independent,first):
    inp=base/'evidence/inputs'
    torch.set_num_threads(1)
    prepared=read(inp/f'arraydps-sms-native-input-{room}-sox011.json')
    uid=prepared['example']
    published=read(inp/'arraydps-sms-author-trials.json')
    previous=read(inp/f'arraydps-sms-paired-projection-{room}.json')
    assert previous['example']==uid and previous['author_trials_sha256']==digest(inp/'arraydps-sms-author-trials.json')
    folder=root/'outputs'/('arraydps-sms-native-release-room'+str(room)+('-independent' if independent else ''))
    completed,=list(folder.glob('attempt-*/completed.json'))
    dest=completed.parent
    native=read(completed)
    command=read(dest/'command.json')
    assert native['command_sha256']==digest(dest/'command.json') and digest(src/'separate.py')==command['entry_sha256']
    assert command['checkpoint_sha256']==digest(root/'models/arraydps/model_ckpt.pt')
    env='arraydps-independent' if independent else 'arraydps-gpu'
    assert command['python']==sys.executable==str(root/'env'/env/'bin/python') and command['seed']==0
    loader=SMSWSJDataset(str(root/'outputs/arraydps-sms-demo-renders'/uid/'native-input-sox-011'),num_channels=3)
    assert len(loader)==1
    mix,early,tail=loader[0]
    for role,tensor in [('observation',mix),('early',early),('tail',tail)]:
        assert hashlib.sha256(tensor.contiguous().numpy().tobytes()).hexdigest()==prepared['native_inputs']['3'][role]['sha256']
    reference=(early+tail)[:,0].contiguous()
    csv_file,=list(dest.rglob('sdr_mix_snr.csv'))
    assert native['metrics_sha256']==digest(csv_file)
    with csv_file.open() as fp:row,=csv.DictReader(fp)
    assert row==native['recorded']
    fcp=FCP_V1(n_fft=512,win_length=512,hop_length=128,lambda_reg=.002,n_frames_past=13,n_frames_future=0,fcp_epsilon=.001)
    count=native['trials']
    published_rows=[]
    local=[]
    cache=dest/'trial-scores'
    cache.mkdir(exist_ok=True)
    for i in range(1 if first else max(count,5)):
        cached=cache/f'{i}.json'
        if cached.exists():
            obs=read(cached)
            assert obs['raw_run']==digest(completed) and obs['scorer']==digest(base/'recipes/arraydps_spatial_score.py') and obs['script']==digest(Path(__file__))
        else:
            keys=[f'demo_results/arraydps/3ch_smswsj/{uid}/trial_{i}/s{k}.wav' for k in (1,2)]
            author=tracks([root/'data/arraydps/author-spatial'/k for k in keys],[published['files'][k]['file_sha256'] for k in keys],mix.shape[-1])
            obs=dict(trial=i,raw_run=digest(completed),script=digest(Path(__file__)),scorer=digest(base/'recipes/arraydps_spatial_score.py'),
                     author=dict(score=compare(reference.double().numpy(),author.double().numpy()),tracks=[published['files'][k]['file_sha256'] for k in keys]))
            if i<count:
                paths=[csv_file.parent/f'sample_0/trial_{i}/s{k}.wav' for k in (1,2)]
                hashes=[native['outputs'][str(p.relative_to(dest))] for p in paths]
                virtual=tracks(paths,hashes,mix.shape[-1])
                with torch.inference_mode():
                    _,mapped=fcp(virtual[None],mix.contiguous()[None])
                channel=mapped[0,:,0].contiguous()
                score=float(batch_SDR_torch(channel[None],reference[None]))
                snr=float(fcp.calc_snr(mix[0],channel.sum(0)))
                value=dict(virtual_files=hashes,serialized_virtual_rail_samples=int(((virtual>=32767./32768)|(virtual<=-1)).sum()),
                           native_csv_score=float(row[f'SDR{i}']),native_mix_snr=float(row[f'Mix SNR {i}']),
                           pcm16_reprojection_score=score,pcm16_reprojection_mix_snr=snr,source='FCP on released virtual PCM16 format')
                if 'projected' in native:
                    captured=native['projected'][i]
                    assert digest(dest/captured['file'])==captured['file_sha256'] and captured['native_score']==value['native_csv_score']
                    assert digest(dest/'reference-channel.npy')==native['reference_file_sha256']
                    assert np.array_equal(np.load(dest/'reference-channel.npy',allow_pickle=False),reference.numpy())
                    channel=torch.from_numpy(np.load(dest/captured['file'],allow_pickle=False))
                    value.update(source='Native pre-serialization float32 reference-channel estimate',float_file_sha256=captured['file_sha256'])
                value['score']=compare(reference.double().numpy(),channel.double().numpy())
                obs['local']=value
            write_json(cached,obs)
        published_rows.append(obs['author'])
        if 'local' in obs:local.append(obs['local'])
    result=dict(example=uid,verified_release_trials=count,source_commit=prepared['source_commit'],native_run=digest(completed),
                observer=env,checkpoint_sha256=command['checkpoint_sha256'],seed=command['seed'],
                local=local,author=published_rows,scope='One reconstructed listening-demo room, all available draws. The authors’ seed and full original multichannel reference are unavailable.')
    if not first:
        result['author_summary']=summarize(published_rows,previous['published_ml_trial'])
        result['local_summary']=summarize(local,max(range(count),key=lambda j:local[j]['native_mix_snr']))
        result['local_minus_author_ml']={k:result['local_summary']['maximum_likelihood'][k]-result['author_summary']['maximum_likelihood'][k] for k in METRICS}
    tag=('-independent' if independent else '')+('-pilot' if first else '')
    write_json(inp/f'arraydps-sms-native-scores-{room}{tag}.json',result)
    print(room,env,len(local),result.get('local_summary',{}),flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('room',type=int,choices=(0,15,999,1015,1120))
    p.add_argument('--independent',action='store_true')
    p.add_argument('--first',action='store_true')
    args=p.parse_args()
    check(args.room,args.independent,args.first)
