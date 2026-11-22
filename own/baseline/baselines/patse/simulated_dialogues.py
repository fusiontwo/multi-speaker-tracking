"""Replayable PATSE supervised scenes using original LibriSpeech, DNS noise and physical gpuRIR."""
import argparse
import csv
import gzip
import hashlib
import json
import math
from pathlib import Path
import re
from urllib.parse import quote

import numpy as np
import requests
import soundfile as sf
from scipy.signal import oaconvolve,resample_poly

from evaluation.io import digest,read_jsonl,write_jsonl

CONFIG=Path('configs/patse_simulation.json')
TREE=Path('docs/sources/original_assets_20261122/dns_noise_tree.json.gz')
SPEECH=Path('data_external/spatialnet_original/librispeech_100_files.jsonl')
LABELS=Path('docs/sources/asset_search/libri_replay_test.csv')
ROOT=Path('data_external/patse_simulation')


def make_plan():
    cfg=json.loads(CONFIG.read_text())
    params=cfg['paper_parameters']
    tree=json.loads(gzip.decompress(TREE.read_bytes()))
    if tree['sha']!=cfg['dns_noise_tree'] or tree['truncated']:
        raise ValueError('Invalid official DNS noise tree')
    noises=sorted((i['path'],i['sha']) for i in tree['tree'] if i['path'].lower().endswith('.wav'))
    excluded={i for row in csv.DictReader(LABELS.open()) for i in re.findall(r'spk\d+-(\d+)',row['session_key'])}
    utterances={}
    for row in read_jsonl(SPEECH):
        path=Path(row['path'])
        if path.suffix=='.flac' and path.stem.split('-')[0] not in excluded:
            info=sf.info(path)
            if info.samplerate!=16000 or info.channels!=1:
                raise ValueError('Unexpected LibriSpeech format')
            utterances.setdefault(path.stem.split('-')[0],[]).append(dict(path=str(path),samples=info.frames,sha256=row['sha256']))
    rng=np.random.default_rng(cfg['seed'])
    speakers=rng.permutation(sorted(utterances)).tolist()
    pool={'train':speakers[25:],'dev':speakers[:25]}
    order=iter(rng.permutation(len(noises)).tolist())
    rows=[]
    for split,num in cfg['scenes'].items():
        for i in range(num):
            seed=int(rng.integers(1,2**31))
            local=np.random.default_rng(seed)
            room=local.uniform(params['room_min_m'],params['room_max_m'])
            radius=float(local.uniform(.45,.95))
            center=np.append(local.uniform(radius+.12,room[:2]-radius-.12),local.uniform(1.05,1.45))
            theta=local.uniform(0,2*np.pi)+np.arange(4)*np.pi/2
            microphones=center+params['array_radius_m']*np.column_stack((np.cos(theta),np.sin(theta),np.zeros(4)))
            sources=[]
            for j,sp in enumerate(local.choice(pool[split],size=2+i%2,replace=False)):
                for _ in range(10000):
                    t=local.uniform(0,2*np.pi)
                    pos=center+radius*np.array([np.cos(t),np.sin(t),0])
                    if all(np.linalg.norm(pos-s['xyz'])>=params['min_speaker_spacing_m'] for s in sources):
                        break
                else:
                    raise ValueError('Could not place speakers at required separation')
                events=[]
                cursor=int(local.uniform(.25,6)*16000)
                while cursor<960000:
                    original=utterances[sp][int(local.integers(len(utterances[sp])))]
                    used=min(original['samples'],960000-cursor)
                    events.append(dict(start_sample=cursor,used_samples=used,**original))
                    cursor+=used+int(local.uniform(.25,6.)*16000)
                sources.append(dict(speaker=sp,xyz=pos.tolist(),attenuation_db=0. if j==0 else float(local.uniform(0,5)),events=events))
            noise_name,noise_sha=noises[next(order)]
            rows.append(dict(session=f'{split}_{i:04d}',split=split,seed=seed,room=room.tolist(),center=center.tolist(),
                             microphones=microphones.tolist(),RT60=float(local.uniform(*params['rt60_s'])),speakers=sources,
                             noise=dict(name=noise_name,git_blob=noise_sha,xyz=local.uniform(.1,room-.1).tolist(),
                                        snr_db=float(local.uniform(0,20)))))
    ROOT.mkdir(exist_ok=True,parents=True)
    write_jsonl(ROOT/'scenes.jsonl',rows)
    receipt=dict(scenes=cfg['scenes'],planned_hours={k:v/60 for k,v in cfg['scenes'].items()},
                 available_speakers={k:len(v) for k,v in pool.items()},excluded_replay_speakers=sorted(excluded),
                 inputs={str(p):digest(p) for p in (CONFIG,TREE,SPEECH,LABELS)},plan_sha256=digest(ROOT/'scenes.jsonl'),
                 purpose='Deterministic independent reconstruction of 56 hours of scene specifications')
    (ROOT/'plan.json').write_text(json.dumps(receipt,indent=2)+'\n')
    print(json.dumps(receipt),flush=True)


def get_noise(item,commit,folder=None):
    folder=ROOT/'noise' if folder is None else Path(folder)
    folder.mkdir(exist_ok=True)
    base=f'microsoft/DNS-Challenge/{commit}/datasets/noise/'+quote(item['name'],safe='')
    pointer=requests.get('https://raw.githubusercontent.com/'+base,timeout=(10,60))
    pointer.raise_for_status()
    raw=pointer.content
    if hashlib.sha1(f'blob {len(raw)}\0'.encode()+raw).hexdigest()!=item['git_blob']:
        raise ValueError('DNS Git pointer mismatch')
    match=re.search(rb'oid sha256:([0-9a-f]{64})\nsize (\d+)',raw)
    if not match:
        raise ValueError('Expected a DNS Git-LFS pointer')
    sha=match[1].decode()
    path=folder/(sha+'.wav')
    if not path.exists():
        response=requests.get('https://media.githubusercontent.com/media/'+base,timeout=(15,90))
        response.raise_for_status()
        if len(response.content)!=int(match[2]) or hashlib.sha256(response.content).hexdigest()!=sha:
            raise ValueError('DNS noise bytes differ from official Git LFS')
        path.write_bytes(response.content)
    if digest(path)!=sha:
        raise ValueError('Corrupt cached noise')
    noise,sr=sf.read(path,dtype='float32')
    if noise.ndim!=1 or not len(noise):
        raise ValueError('A mono DNS point source is required')
    g=math.gcd(sr,16000)
    return resample_poly(noise,16000//g,sr//g),sha


def render(scene,commit,noise_folder=None):
    import gpuRIR
    sr,n=16000,960000
    room=scene['room']
    microphone=np.array(scene['microphones'])
    positions=np.array([s['xyz'] for s in scene['speakers']]+[scene['noise']['xyz']])
    tmax=gpuRIR.att2t_SabineEstimator(40,scene['RT60'])
    rir=gpuRIR.simulateRIR(room,gpuRIR.beta_SabineEstimation(room,scene['RT60']),positions,microphone,
                           gpuRIR.t2n(tmax,room),tmax,sr)
    target=[];masks=[]
    for r,s in zip(rir,scene['speakers']):
        dry=np.zeros(n,np.float32)
        active=np.zeros(n,dtype=bool)
        for event in s['events']:
            if digest(event['path'])!=event['sha256']:
                raise ValueError('LibriSpeech source provenance mismatch')
            audio,f=sf.read(event['path'],dtype='float32')
            if f!=sr or audio.shape!=(event['samples'],):
                raise ValueError('Unexpected dry source')
            begin=event['start_sample'];end=begin+event['used_samples']
            dry[begin:end]=audio[:end-begin]
            active[begin:min(n,end+r.shape[1]-1)]=True
        x=oaconvolve(dry[None,:],r,axes=1)[:,:n].astype(np.float32)
        energy=np.linalg.norm(x[0].astype(np.float64))/np.sqrt(n)
        if energy<=0:
            raise ValueError('Silent speech source')
        target.append(x*(10**(-s['attenuation_db']/20)/energy))
        masks.append(~active)
    speech=np.stack(target)
    mixture=speech.sum(0)
    noise,sha=get_noise(scene['noise'],commit,noise_folder)
    noise=np.resize(noise,n)
    noise=oaconvolve(noise[None,:],rir[-1],axes=1)[:,:n]
    signal_rms=np.sqrt(np.mean(mixture[0].astype(float)**2))
    noise_rms=np.sqrt(np.mean(noise[0].astype(float)**2))
    if noise_rms<=0:
        raise ValueError('Silent point noise')
    factor=signal_rms/noise_rms*10**(-scene['noise']['snr_db']/20)
    mixture+=noise*factor
    gain=.9/max(abs(mixture).max(),abs(speech).max())
    if not np.isfinite(mixture).all():
        raise ValueError('Nonfinite simulated mixture')
    return (mixture*gain).astype(np.float32),(speech[:,0]*gain).astype(np.float32),masks,dict(
        noise_sha256=sha,rir_sha256=hashlib.sha256(rir.tobytes()).hexdigest(),
        achieved_noise_SNR_dB=float(20*np.log10(signal_rms/(factor*noise_rms))),common_gain=float(gain))


def render_training(count):
    cfg=json.loads(CONFIG.read_text())
    plan=ROOT/'scenes.jsonl'
    output=ROOT/f'first_{count}_each_split'
    output.mkdir(exist_ok=True,parents=True)
    rows=[];receipts=[]
    for s in read_jsonl(plan):
        if int(s['session'].split('_')[1])>=count:
            continue
        x,targets,masks,receipt=render(s,cfg['dns_commit'])
        for target,speaker in enumerate(s['speakers']):
            direction=np.array(speaker['xyz'])-s['center']
            direction/=np.linalg.norm(direction)
            for start in range(0,x.shape[1]-64000+1,32000):
                sl=slice(start,start+64000)
                mask=masks[target][sl]
                if not mask.any() or mask.all():
                    continue
                uid=f"{s['session']}_t{target}_{start}"
                path=output/(uid+'.npz')
                np.savez_compressed(path,mixture=x[:,sl],reference=targets[target,sl],silent_mask=mask,
                    microphones_m=np.array(s['microphones'],np.float32),source_direction=direction.astype(np.float32),
                    sound_speed_m_s=343.,sample_rate=16000)
                rows.append(dict(id=uid,path=path.name,sha256=digest(path),split=s['split'],session=s['session'],
                    speaker_ids=[a['speaker'] for a in s['speakers']],source_utterance_ids=sorted({Path(e['path']).stem for a in s['speakers'] for e in a['events']}),
                    room_id=s['session'],target_id=speaker['speaker'],geometry_provenance='gpuRIR virtual-room geometry in hashed 56 h plan',
                    reference_provenance='Original LibriSpeech reverberant image at microphone 0',activity_provenance='Scheduled source + full finite FIR tail',start_sample=start))
        receipts.append(dict(session=s['session'],**receipt))
    (output/'manifest.json').write_text(json.dumps(dict(schema='patse_aligned_supervision_v1',purpose='research_training',examples=rows,
        plan_sha256=digest(plan),scenes=receipts,renderer_sha256=digest(__file__)),indent=2)+'\n')
    print('Rendered',len(receipts),'sessions and',len(rows),'supervised windows',flush=True)


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--plan',action='store_true')
    parser.add_argument('--render-first-each-split',type=int)
    args=parser.parse_args()
    if args.plan:make_plan()
    if args.render_first_each_split:
        if not 1<=args.render_first_each_split<=3000:raise ValueError('Unexpected scene count')
        render_training(args.render_first_each_split)
