"""Compare score-time transcript multisets against the authors' EMMA release."""
from collections import Counter
from functools import lru_cache
import gzip
import hashlib
import json
from pathlib import Path
import sys
from fetch_reference_assets import acquire

base = Path(__file__).resolve().parents[1]
root = (base / '.artifacts').resolve()
acquire('emma')
sys.path.insert(0, str(root/'src/ts-asr/src'))
from txt_norm import get_text_norm

normalize = lru_cache(maxsize=None)(get_text_norm('whisper_nsf'))
sessions = {r['uid']: r['chime8_session'] for r in json.loads((root/'data/diarization-benchmarks/nsf/manifest.json').read_text())}
speakers = json.loads((root/'docs/chime8-map.json').read_text())['spk_map']['notsofar1']
report = {}
for release, source in [
    ('ami-sdm', 'ami/ami-sdm_cutset_test.jsonl.gz'),
    ('ami-ihm-mix', 'ami/ami-ihm-mix_cutset_test.jsonl.gz'),
    ('notsofar1-small-sdm','notsofar1/notsofar1_sdm_eval_set_240629.1_eval_small_with_GT_cutset.jsonl.gz'),
]:
    reference = root/'docs/emma'/(release+'.json')
    manifest = root/'data/manifests'/source
    def key(session, speaker, start, end, words):
        return (session, speaker, round(float(start)*1000000), round(float(end)*1000000), words)
    official = Counter(key(s['session_id'],s['speaker'],s['start_time'],s['end_time'],s['words']) for s in json.loads(reference.read_text()))
    rebuilt = Counter()
    with gzip.open(manifest,'rt') as f:
        for line in f:
            cut=json.loads(line)
            assert cut['start']==0
            for s in cut['supervisions']:
                session = s['recording_id']
                speaker = s['speaker']
                if release=='ami-ihm-mix':
                    session=cut['recording']['id']
                if release.startswith('notsofar'):
                    session, speaker = sessions[session],speakers[speaker]
                rebuilt[key(session,speaker,s['start'],s['start']+s['duration'],s['text'])]+=1
    def transform(rows, mode):
        result=Counter()
        for (session,speaker,start,end,words),n in rows.items():
            k=(session,speaker,start,end)
            if mode=='normalized':k+= (normalize(words),)
            elif mode=='raw':k+= (words,)
            result[k]+=n
        return result
    comparisons={}
    for mode in ('timing','raw','normalized'):
        left,right=transform(official,mode),transform(rebuilt,mode)
        miss,extra=left-right,right-left
        comparisons[mode]={'official_only':miss.total(),'reconstructed_only':extra.total(),
                           'matched':(left&right).total(),'examples_official':list(miss)[:8],'examples_reconstructed':list(extra)[:8]}
    report[release]=dict(official_sha256=hashlib.sha256(reference.read_bytes()).hexdigest(),
                         cutset_sha256=hashlib.sha256(manifest.read_bytes()).hexdigest(),segments=official.total(),
                         comparisons=comparisons)
    print(release,official.total(),[(k,v['matched']) for k,v in comparisons.items()],flush=True)
(base/'evidence/inputs/dicow-reference-comparison.json').write_text(json.dumps(report,indent=2)+'\n')
