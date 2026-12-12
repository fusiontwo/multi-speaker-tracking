"""Pair publisher audio and forced RTTM using release meeting and device IDs."""
from collections import defaultdict
from contextlib import ExitStack
import hashlib
import json
from pathlib import Path
import requests
import numpy as np
import soundfile as sf

ROOT=(Path(__file__).resolve().parents[1]/'.artifacts').resolve()
DATA=ROOT/'data'
out=DATA/'nemotron-eval'
out.mkdir(exist_ok=True)
rows=[]
def add(condition,uid,audio,ref):
    assert ref.is_file() and {v.split()[1] for v in ref.read_text().splitlines() if v.strip()}=={uid}
    with sf.SoundFile(audio) as f:
        assert f.samplerate==16000 and f.channels==1
        frames=f.frames
    rows.append(dict(condition=condition,session=uid,frames=frames,file=str(audio),ref=str(ref),
                     sha256=hashlib.sha256(audio.read_bytes()).hexdigest(),
                     reference_sha256=hashlib.sha256(ref.read_bytes()).hexdigest()))

ali=DATA/'alimeeting'
verified=json.loads((ali/'manifest.json').read_text())
assert verified['archive_sha256']=='42407625b774a44fe34f2f25ca99116f090bec901f5ab81196b89f683a8b7bfa'
by_meeting=defaultdict(list)
for member in verified['files']:
    p=ali/member['file']
    uid='_'.join(p.stem.split('_')[:2])
    if p.parent.name=='far':
        add('ali-far',uid,p,ROOT/'src/forced/AliMeeting/Test_Ali_far'/(uid+'.rttm'))
    else:
        by_meeting[uid].append(p)
near_unaligned = {}
for uid,files in sorted(by_meeting.items()):
    audio=out/(uid+'.flac')
    with ExitStack() as stack:
        channels=[stack.enter_context(sf.SoundFile(p)) for p in sorted(files)]
        assert all(f.samplerate==16000 for f in channels)
        if len({f.frames for f in channels})!=1:
            near_unaligned[uid]={p.name:f.frames for p,f in zip(sorted(files),channels)}
            continue
        if not audio.exists():
            with sf.SoundFile(audio,mode='w',samplerate=16000,channels=1,subtype='PCM_24') as target:
                for blocks in zip(*(f.blocks(blocksize=65536,dtype='float32') for f in channels)):
                    target.write(np.mean(blocks,axis=0))
    add('ali-near',uid,audio,ROOT/'src/forced/AliMeeting/Test_Ali_far'/(uid+'.rttm'))
folder=DATA/'nsf-audio/benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'
devices=defaultdict(set)
codes=defaultdict(set)
for audio in folder.glob('*/sc_*/ch0.wav'):
    devices[audio.parent.name].add(audio.parents[1].name.removeprefix('MTG_'))
for ref in (DATA/'nsf-forced/eval').glob('*.rttm'):
    codes[ref.stem[6:]].add(ref.stem[1:6])
lock=json.loads((Path(__file__).resolve().parents[1]/'locks/chime8-map.json').read_text())
mapfile=ROOT/'docs/chime8-map.json'
if not mapfile.exists():
    response=requests.get(lock['url'],timeout=30)
    response.raise_for_status()
    mapfile.write_bytes(response.content)
assert hashlib.sha256(mapfile.read_bytes()).hexdigest()==lock['sha256']
official=json.loads(mapfile.read_text())['sessions_map']['notsofar1']
mapping={}
for code,meetings in codes.items():
    candidates=[name for name,roster in devices.items() if roster==meetings]
    assert len(candidates)==1
    device=candidates[0]
    mapping[code]=device
    for meeting in sorted(meetings):
        uid='S'+meeting+code
        assert official['MTG_'+meeting+'_'+device.removeprefix('sc_')+'_sc']==uid
        add('nsf-sc',uid,folder/('MTG_'+meeting)/device/'ch0.wav',DATA/'nsf-forced/eval'/(uid+'.rttm'))
assert len(set(mapping.values()))==7
counts={key:sum(v['condition']==key for v in rows) for key in ('ali-near','ali-far','nsf-sc')}
assert counts=={'ali-near':20-len(near_unaligned),'ali-far':20,'nsf-sc':160},counts
(out/'near-unaligned.json').write_text(json.dumps(near_unaligned,indent=2)+'\n')
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
(out/'devices.json').write_text(json.dumps(mapping,indent=2)+'\n')
print(counts,mapping)
