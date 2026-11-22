"""Resume the native PATSE room optimizer using the original FLAC bytes for each scene."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import copy
import hashlib
import json
import os
from pathlib import Path
import signal
import sys
import tempfile
from unittest.mock import patch

import numpy as np
from baselines.spatialnet.verified_source import DATA, VerifiedSpeech, original_hashes
from baselines.patse import simulated_dialogues as simulation
from baselines.patse import train_dialogues as training
from evaluation.io import digest,read_jsonl
from scripts.serial_experiments import save

PARENT=Path('results/metrics/patse_full_dialogue_pass')
OUT=Path('results/metrics/patse_full_dialogue_recovery')
PARITY=Path('results/logs/patse_recovered_mixer_parity.json')


class SceneAudio:
    def __init__(self):
        tree=json.loads((DATA/'librispeech_inventory.json').read_text())
        rows=[r for r in tree['rows'] if r['subset']=='train-clean-100']
        self.audio=VerifiedSpeech(rows,tree['repository'],tree['revision'],original_hashes())
        self.indices={row['id']:i for i,row in enumerate(rows)}

    def render(self,scene,commit,noise=None):
        scene=copy.deepcopy(scene)
        with tempfile.TemporaryDirectory(prefix='patse_room_',dir='/dev/shm') as root:
            events=[e for speaker in scene['speakers'] for e in speaker['events']]
            def localize(item):
                key,expected=item
                path=Path(root)/(key+'.flac')
                audio=self.audio.fetch(self.indices[key])
                if hashlib.sha256(audio).hexdigest()!=expected:
                    raise ValueError('The released source differs from the registered PATSE scene')
                path.write_bytes(audio)
            files={Path(e['path']).stem:e['sha256'] for e in events}
            with ThreadPoolExecutor(3) as pool:
                list(pool.map(localize,files.items()))
            for e in events:
                e['path']=str(Path(root)/Path(e['path']).name)
            return simulation.render(scene,commit,noise)


def validate(source):
    folder=simulation.ROOT/'first_1_each_split'
    fixture=json.loads((folder/'manifest.json').read_text())
    ref={s['session']:s for s in fixture['scenes']}
    rows=[]
    for scene in read_jsonl(simulation.ROOT/'scenes.jsonl'):
        sid=scene['session']
        if sid not in ref:continue
        x,targets,masks,meta=source.render(scene,json.loads(simulation.CONFIG.read_text())['dns_commit'])
        old={k:v for k,v in ref[sid].items() if k!='session'}
        # The saved full-precision RMS can differ with the BLAS summation order.
        # The entire window, target and silence mask are independently compared below.
        comparison={k:[v,old.get(k)] for k,v in meta.items()}
        print(sid,'recovery comparison',json.dumps(comparison),flush=True)
        if any(meta[k]!=old[k] for k in ['noise_sha256','rir_sha256']) or any(
             not np.isclose(meta[k],old[k],rtol=1e-12,atol=1e-12) for k in ['common_gain','achieved_noise_SNR_dB']):
            raise ValueError('RIR, DNS or level differs from the pre-reset rendering')
        count=0
        comparison={k:dict(samples=0,changed=0,max_abs=0.,max_ULP=0.) for k in ('mixture','reference')}
        for item in fixture['examples']:
            if item['session']!=sid:continue
            file=folder/item['path']
            if digest(file)!=item['sha256']:raise ValueError('Published comparison window changed')
            target=next(i for i,s in enumerate(scene['speakers']) if s['speaker']==item['target_id'])
            start=item['start_sample'];sl=slice(start,start+64000)
            with np.load(file) as saved:
                if not np.array_equal(saved['silent_mask'],masks[target][sl]):
                    raise ValueError('Different silence mask')
                for k,actual in [('mixture',x[:,sl]),('reference',targets[target,sl])]:
                    expected=saved[k]
                    if expected.dtype!=np.float32 or actual.dtype!=np.float32 or expected.shape!=actual.shape:
                        raise ValueError('Different signal clock or precision')
                    error=abs(actual.astype(float)-expected.astype(float))
                    ulps=error/np.abs(np.spacing(expected)).astype(float)
                    row=comparison[k]
                    row['samples']+=int(error.size)
                    row['changed']+=int(np.count_nonzero(error))
                    row['max_abs']=max(row['max_abs'],float(error.max()))
                    row['max_ULP']=max(row['max_ULP'],float(ulps.max()))
                    if not np.isfinite(ulps).all() or ulps.max()>1:
                        raise ValueError(f'Waveform differs beyond one float32 rounding unit: {item["id"]} {k} {row}')
            count+=1
        rows.append(dict(session=sid,windows=count,prior=old,signal_comparison=comparison,**meta))
    if len(rows)!=2 or sum(r['windows'] for r in rows)!=len(fixture['examples']):
        raise ValueError('Incomplete pre-reset reference windows')
    save(PARITY,dict(rooms=rows,original_window_manifest=digest(folder/'manifest.json'),reads=source.audio.read_counts,
         transport=digest('baselines/spatialnet/verified_source.py'),source=digest(__file__)))


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--validate',action='store_true')
    parser.add_argument('--stop-after-rooms',type=int)
    a=parser.parse_args()
    source=SceneAudio()
    if a.validate:
        validate(source)
        return
    parity=json.loads(PARITY.read_text())
    if parity['source']!=digest(__file__) or parity['transport']!=digest('baselines/spatialnet/verified_source.py'):
        raise ValueError('Changed source transport since native waveform validation')
    OUT.mkdir(exist_ok=True)
    import torch
    for name in ['protocol.json','latest.pt']:
        if not (OUT/name).exists():os.link(PARENT/name,OUT/name)
    boot=json.loads(Path('results/logs/host_incident_20261122/durable_checkpoints.json').read_text())['patse_full_dialogue_pass']
    if digest(PARENT/'latest.pt')!=boot['sha256'] or digest(OUT/'protocol.json')!=boot['protocol_sha256']:
        raise ValueError('The prescribed parent checkpoint or recipe changed')
    state=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True)
    n=len(state['rooms'])
    del state
    proof=dict(parent=boot['sha256'],parent_rooms=boot['durable_rooms'],parity=digest(PARITY),native_protocol=digest(OUT/'protocol.json'))
    save(OUT/'restoration.json',proof)
    def render(scene,commit,noise):
        nonlocal n
        values=source.render(scene,commit,noise)
        n+=1
        if a.stop_after_rooms==n:
            os.kill(os.getpid(),signal.SIGTERM)
        return values
    if a.stop_after_rooms is None or n<a.stop_after_rooms:
        args=['patse','--output',str(OUT),'--epochs','1','--resume']
        with patch.object(sys,'argv',args),patch.object(training,'render',render):
            training.main()
    if a.stop_after_rooms is not None:
        state=torch.load(OUT/'latest.pt',map_location='cpu',weights_only=True)
        if len(state['rooms'])!=a.stop_after_rooms or n!=a.stop_after_rooms or not state['optimizer']['state']:
            raise ValueError('Missing durable room-boundary checkpoint')
        snap=OUT/f'milestone_{n}.pt'
        if not snap.exists():os.link(OUT/'latest.pt',snap)
        save(OUT/f'milestone_{n}.json',dict(**proof,rooms=n,last=state['rooms'][-1],reads=source.audio.read_counts,
                checkpoint_sha256=digest(snap),full_training_completed=False))


if __name__=='__main__':
    main()
