"""Validate every synthetic cut against the independently published EMMA reference."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import sys
from fetch_reference_assets import acquire

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
acquire('emma')
sys.path.insert(0,str(root/'src/ts-asr/src'))
from txt_norm import get_text_norm
from lhotse import CutSet
from functools import lru_cache
normalize=lru_cache(maxsize=None)(get_text_norm('whisper_nsf'))
cases=[]
for n in (1,2,3):
    title=f'test-clean-{n}mix'
    cases.append((f'librispeechmix_{title}',f'librispeechmix/librispeechmix_cutset_{title}.jsonl.gz',title+'-',2620))
for n in (2,3):
    for label,suffix in [('clean',''),('both','_noisy')]:
        cases.append((f'libri{n}mix_{label}',f'librimix/librimix_cutset_libri{n}mix_test-clean{suffix}.jsonl.gz',label+'_',3000))
report={}
def key(uid,spk,start,end,words):
    return (uid,str(spk),round(float(start)*1e6),round(float(end)*1e6),normalize(words))
for name,path,prefix,expected in cases:
    published=root/'docs/emma'/(name+'.json')
    manifest=root/'data/manifests'/path
    reference=Counter(key(s['session_id'],s['speaker'],s['start_time'],s['end_time'],s['words']) for s in json.loads(published.read_text()))
    actual=Counter()
    cuts=CutSet.from_file(manifest)
    ids=set()
    for cut in cuts:
        assert cut.id not in ids
        ids.add(cut.id)
        for s in cut.supervisions:actual[key(prefix+cut.id,s.speaker,s.start,s.end,s.text)]+=1
    assert len(ids)==expected
    missing,extra=reference-actual,actual-reference
    report[name]=dict(cuts=len(ids),published_segments=reference.total(),reconstructed_segments=actual.total(),
                      matched=(reference&actual).total(),official_only=missing.total(),reconstructed_only=extra.total(),
                      official_examples=list(missing)[:5],reconstructed_examples=list(extra)[:5],
                      cutset_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),reference_sha256=hashlib.sha256(published.read_bytes()).hexdigest())
    print(name,len(ids),(reference&actual).total(),missing.total(),extra.total(),flush=True)
(base/'evidence/inputs/dicow-synthetic-references.json').write_text(json.dumps(report,indent=2)+'\n')
