"""Verify NOTSOFAR test bytes against Microsoft and compare the authors' released training RTTM to CHiME."""
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import subprocess
import sys

import requests

base = Path(__file__).resolve().parents[1]
root = (base/'.artifacts').resolve()
lock = json.loads((base/'locks/nsf-close.json').read_text())
repo, revision = lock['id'], lock['sha']
normalizer_source = root/'src/chime-utils'
source_revision = subprocess.check_output(['git','-C',str(normalizer_source),'rev-parse','HEAD'],text=True).strip()
assert source_revision == '152882404f572d40769ef02bf91c5a9a9cfc9c78'
sys.path.insert(0,str(normalizer_source))
from chime_utils.text_norm import get_txt_norm
normalize = get_txt_norm('chime8')
out = root/'data/diarizen-nsf-reference'
out.mkdir(exist_ok=True)
source = root/'data/nsf-audio'
test = json.loads((root/'data/diarization-benchmarks/nsf/manifest.json').read_text())
selection = {}
for r in test:
    wav = source/'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'/r['uid'].split('_sc_')[0]/('sc_'+r['uid'].split('_sc_')[1])/'ch0.wav'
    for p in (wav,wav.parents[1]/'gt_transcription.json'):
        selection[str(p.relative_to(source))] = p
keys = sorted(selection)
assert len(test)==160 and len(keys)==240
primary = {}
endpoint = f'https://huggingface.co/api/datasets/{repo}/paths-info/{revision}'
for i in range(0,len(keys),48):
    q = requests.post(endpoint,data={'paths':keys[i:i+48]},timeout=45)
    q.raise_for_status()
    primary.update({row['path']:row for row in q.json()})
assert set(primary)==set(selection)
objects = []
for path,local in sorted(selection.items()):
    raw = local.read_bytes()
    item = primary[path]
    sha = hashlib.sha256(raw).hexdigest()
    blob_id = hashlib.sha1(b'blob '+str(len(raw)).encode()+b'\x00'+raw).hexdigest()
    assert len(raw)==item['size']
    if 'lfs' in item: assert sha==item['lfs']['oid']
    else: assert blob_id==item['oid']
    objects.append(dict(path=path,bytes=len(raw),sha256=sha,git_oid=item['oid']))
(base/'evidence/inputs/nsf-microsoft-origin.json').write_text(json.dumps(dict(repo=repo,revision=revision,files=objects),indent=2)+'\n')

maps = json.loads((root/'docs/chime8-map.json').read_text())['sessions_map']['notsofar1']
inverse = {s: str(k.split('_',2)[0]+'_'+k.split('_',2)[1]) for k,s in maps.items()}
refs = defaultdict(list)
train = root/'src/diarizen/recipes/diar_ssl/data/NSF/train_sc/rttm'
for line in train.read_text().splitlines():
    parts=line.split()
    start,duration=map(Decimal,parts[3:5])
    refs[parts[1]].append((start,start+duration,parts[7]))
meetings = sorted({inverse[s] for s in refs})
assert len(refs)==526 and len(meetings)==108
cache=out/'train-sc'
cache.mkdir(exist_ok=True)
def obtain(meeting):
    name=f'benchmark-datasets/train_set/240501.1_train/MTG/{meeting}/gt_transcription.json'
    p=cache/(meeting+'.json')
    if not p.is_file():
        q=requests.get(f'https://huggingface.co/datasets/{repo}/resolve/{revision}/{name}',timeout=40)
        q.raise_for_status()
        tmp=p.with_suffix('.partial')
        tmp.write_bytes(q.content)
        tmp.replace(p)
    return meeting,json.loads(p.read_bytes(),parse_float=Decimal)
with ThreadPoolExecutor(6) as pool:
    training=dict(pool.map(obtain,meetings))
checks=[]
for uid,turns in sorted(refs.items()):
    raw=training[inverse[uid]]
    items=[r for r in raw if normalize(r['text'])]
    def timings(rows):return Counter((r['start_time'],r['end_time']) for r in rows)
    published=Counter((s,e) for s,e,_ in turns)
    raw_time=timings(raw)
    norm_time=timings(items)
    # Compare anonymized speaker partitions independently of the arbitrary numeric IDs.
    def partitions(events):
        spk=defaultdict(list)
        for s,e,who in events: spk[who].append((s,e))
        return sorted(tuple(sorted(segs)) for segs in spk.values())
    checks.append(dict(uid=uid,meeting=inverse[uid],raw_turns=len(raw),normalized_turns=len(items),published_turns=len(turns),
        original_time_equal=raw_time==published,normalized_time_equal=norm_time==published,
        normalized_speaker_partition_equal=partitions((r['start_time'],r['end_time'],r['speaker_id']) for r in items)==partitions(turns),
        published_only=sum((published-norm_time).values()),normalized_only=sum((norm_time-published).values())))
normalized_test=[]
for row in test:
    uid=row['uid']
    gt=source/'benchmark-datasets/eval_set/240629.1_eval_small_with_GT/MTG'/uid.split('_sc_')[0]/'gt_transcription.json'
    raw=json.loads(gt.read_bytes(),parse_float=Decimal)
    selected=[r for r in raw if normalize(r['text'])]
    fn=out/(uid+'.rttm')
    lines=[f"SPEAKER {uid} 1 {r['start_time']} {r['end_time']-r['start_time']} <NA> <NA> {r['speaker_id']} <NA> <NA>\n" for r in selected]
    fn.write_text(''.join(lines))
    normalized_test.append(dict(uid=uid,original=len(raw),normalized=len(selected),sha256=hashlib.sha256(fn.read_bytes()).hexdigest()))
combined=out/'rttm'
combined.write_text(''.join((out/(r['uid']+'.rttm')).read_text() for r in normalized_test))
result=dict(source=source_revision,reference_sha256=hashlib.sha256(train.read_bytes()).hexdigest(),
    training_original_exact=sum(r['original_time_equal'] for r in checks),training_normalized_exact=sum(r['normalized_time_equal'] for r in checks),
    training_speaker_partition_exact=sum(r['normalized_speaker_partition_equal'] for r in checks),training=checks,
    test_rttm_sha256=hashlib.sha256(combined.read_bytes()).hexdigest(),test=normalized_test,
    interpretation='Official CHiME text normalization is a reference diagnostic. DiariZen does not release test_sc/rttm.')
(base/'evidence/inputs/diarizen-nsf-reference.json').write_text(json.dumps(result,indent=2)+'\n')
print({k:v for k,v in result.items() if k not in ('training','test')},flush=True)
