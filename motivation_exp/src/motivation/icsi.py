"""Read locally licensed ICSI MRT; preserve natural turn order and original annotations."""
import argparse
import collections
import hashlib
import io
import json
import re
import subprocess
import xml.etree.ElementTree as ET
import zipfile
from pathlib import Path
import numpy as np
import soundfile as sf
from .common import ROOT,PARENT,dump,provenance

DATA=PARENT/'ICSI'
def normalize(s):
    s=s.lower().replace('_',' ').replace('’',"'")
    s=re.sub(r"[^a-z0-9' ]",' ',s)
    return ' '.join(s.split())

def read_meeting(meeting):
    with zipfile.ZipFile(DATA/'annotations/ICSI_original_transcripts.zip') as z:
        raw=z.read(f'transcripts/{meeting}.mrt')
    root=ET.fromstring(raw)
    parts={p.get('Name'):p.attrib for p in root.findall('.//Participant')}
    channels={p.get('Name'):p.attrib for p in root.findall('.//Channel')}
    segs=[]
    for i,e in enumerate(root.findall('.//Segment')):
        text=normalize(' '.join(e.itertext()))
        if not text or not e.get('Participant'): continue
        segs.append(dict(id=f'{meeting}_{i:05d}',speaker=e.get('Participant'),start=float(e.get('StartTime')),
            end=float(e.get('EndTime')),text=text,uncertain=e.find('.//Uncertain') is not None,
            channel=parts[e.get('Participant')].get('Channel')))
    return dict(meeting=meeting,participants=parts,channels=channels,segments=segs,
        transcript_sha256=hashlib.sha256(raw).hexdigest(),notes=' '.join(root.find('.//Notes').itertext()) if root.find('.//Notes') is not None else '')

def decode(meeting,channel,start,end):
    cmd=[str(DATA/'tools/sph2pipe-2.5/sph2pipe'),'-f','wav','-t',f'{start:.6f}:{end:.6f}',
         str(DATA/'Signals'/meeting/f'{channel}.sph')]
    p=subprocess.run(cmd,capture_output=True,check=True)
    x,sr=sf.read(io.BytesIO(p.stdout),dtype='float32')
    if sr!=16000: raise ValueError(sr)
    return x

def prepare():
    with zipfile.ZipFile(DATA/'annotations/ICSI_original_transcripts.zip') as z:
        ids=sorted(Path(n).stem for n in z.namelist() if n.endswith('.mrt'))
    inventory=[]
    for mid in ids:
        m=read_meeting(mid); counts=collections.Counter(s['speaker'] for s in m['segments'])
        inventory.append(dict(meeting=mid,active_speakers=len(counts),registered=len(m['participants']),
            utterances=len(m['segments']),with_personal_channel=sum(bool(m['participants'][s].get('Channel')) for s in counts),
            speakers=dict(counts)))
    dump(ROOT/'results/audit/icsi_inventory.json',inventory)
    # Deterministic windows selected before ASR; no outcome selection. All are exploratory, no final-test claims.
    windows=[('Bmr001',120,240),('Bmr001',480,600),('Bed004',120,240),('Bed004',480,600),
             ('Bmr024',120,240),('Bmr024',480,600),('Buw001',120,240),('Buw001',2160,2280)]
    scenes=[]
    for mid,start,end in windows:
        m=read_meeting(mid); sid=f'{mid}_{start}_{end}'
        segs=[dict(s,start=s['start']-start,end=s['end']-start) for s in m['segments'] if s['start']>=start and s['end']<=end]
        # Far-field table microphones only; exclude all headsets and PDA microphones.
        chs=[k for k,v in m['channels'].items() if v.get('Mic')=='c2' and (DATA/'Signals'/mid/f'{k}.sph').exists()]
        arrays=[decode(mid,c,start,end) for c in chs];n=min(map(len,arrays));x=np.stack([v[:n] for v in arrays],axis=1)
        path=ROOT/'data/icsi'/f'{sid}.wav';path.parent.mkdir(parents=True,exist_ok=True);sf.write(path,x,16000,subtype='PCM_16')
        activity=np.zeros((len(set(s['speaker'] for s in segs)),int((end-start)*100)),bool)
        spks=sorted(set(s['speaker'] for s in segs))
        for s in segs: activity[spks.index(s['speaker']),int(s['start']*100):int(s['end']*100)]=1
        overlap=(activity.sum(0)>1)
        for s in segs:
            a,b=int(s['start']*100),int(s['end']*100)
            s['overlap_fraction']=float(np.mean(overlap[a:b])) if b>a else 0
        scene=dict(id=sid,meeting=mid,start_original=start,end_original=end,duration=n/16000,level='C',
            split='exploratory',natural_conversation=True,speaker_count=len(spks),segments=segs,channels=chs,
            audio=str(path),overlap_ratio=float(overlap.sum()/max(1,(activity.sum(0)>0).sum())),
            positions=None,playback_mapping=None,transcript_sha256=m['transcript_sha256'],
            boundary_policy='Only fully contained reference utterances scored; boundary speech remains in audio.')
        scenes.append(scene)
    dump(ROOT/'data/icsi/scenes.json',scenes)
    dump(ROOT/'results/audit/dataset_preparation.json',provenance({'windows':windows,'scenes':len(scenes)}))
    print([(s['id'],s['speaker_count'],len(s['segments']),s['channels']) for s in scenes])

if __name__=='__main__': prepare()
