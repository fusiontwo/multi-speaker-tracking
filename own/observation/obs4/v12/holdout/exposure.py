"""Read-only pre-V12 usage audit, without scoring, no signal processing."""
import json
from pathlib import Path
here=Path('v12/holdout')
ids={r['id'] for r in json.load(open(here/'holdout.json'))}
used={}
raw=[]
for p in Path('.').rglob('*'):
    if 'v12' in p.parts or '.cache' in p.parts or not p.is_file():continue
    if any(k in p.name for k in ids):raw.append(str(p))
    if p.suffix in {'.csv','.json','.jsonl','.txt','.md','.tsv','.log','.py'}:
        b=p.read_bytes()
        if any(k.encode() in b for k in ids):used[str(p)]=sorted(k for k in ids if k.encode() in b)
print('OBS4 file names:',raw,'content ID references:',used)
obs3=[r for r in map(json.loads,open('../obs3/manifests/meetings.jsonl')) if r['meeting'] in ids]
print('OBS3 prior:',[(r['meeting'],r['role'],r['seven_channels']) for r in obs3])
official=Path('/home/yereum/speech-official-XyMSS1/data')
for x in sorted(official.glob('nsf-*')):
    files=[p for p in x.rglob('*') if p.is_file()]
    print(x,len(files),'files, WAV',sum(p.suffix=='.wav' for p in files),'mc_plaza_0',sum(p.parent.name=='mc_plaza_0' for p in files))
all_old=set()
folds={}
for k in ['train','dev','test']:
    d=json.load(open('v9/configs/'+k+'.json'))
    folds[k]=set(r['id'] for r in d)
    all_old.update(r['id'] for r in d)
traindev={p for k in ('train','dev') for r in json.load(open('v9/configs/'+k+'.json')) for p in r['spk']}
cand=list(Path('../../data/notsofar/raw/benchmark-datasets').glob('*/*/MTG/*/gt_meeting_metadata.json'))
print(len(cand),'eval metadata, train+dev alias disjoint',sum(not (set(json.load(open(p))['ParticipantAliases'])&traindev) for p in cand))
