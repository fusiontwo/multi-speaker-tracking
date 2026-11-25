"""Check audio-region and annotation conventions against upstream per-file scorer examples."""
import hashlib
import json
from pathlib import Path
import re
import requests

import soundfile as sf
from pyannote.core import Segment,Timeline
from pyannote.database.util import load_rttm,load_uem
from pyannote.metrics.diarization import DiarizationErrorRate

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
rev='0c6d72ac70c2dca2b11b236f5ca3d54d0c133109'
records=[]
stored=base/'evidence/inputs/pyannote-scorer-protocol.json'
pinned={r['dataset']:r['published_files'] for r in json.loads(stored.read_text())} if stored.exists() else {}
for key in ['AMI','AMI-SDM','AISHELL','AliMeeting','AVA']:
    files=[root/'docs'/('pyannote-v3-'+key+suffix) for suffix in ('.rttm','.eval')]
    for p in files:
        if not p.exists():
            url=f'https://raw.githubusercontent.com/pyannote/hf-speaker-diarization-3.1/{rev}/reproducible_research/{key}.SpeakerDiarization.Benchmark.test{p.suffix}'
            res=requests.get(url,timeout=45)
            res.raise_for_status()
            p.write_bytes(res.content)
        if key in pinned:
            assert hashlib.sha256(p.read_bytes()).hexdigest()==pinned[key][p.name]
    hypo=load_rttm(files[0])
    table={}
    for line in files[1].read_text().splitlines():
        parts=line.split()
        if parts and parts[0] in hypo:
            table[parts[0]]=[float(s) for s in parts[1:]]
    assert len(table)==len(hypo)==(16 if key.startswith('AMI') else 54 if key=='AVA' else 20)
    participants=load_rttm(root/'src/diarizen/recipes/diar_ssl/data/AMI_AliMeeting_AISHELL4/test/AliMeeting/rttm') if key=='AliMeeting' else {}
    result=[]
    for uid,expected in sorted(table.items()):
        if key.startswith('AMI'):
            truth=load_rttm(root/'src/pyami/only_words/rttms/test'/(uid+'.rttm'))[uid]
            uem=load_uem(root/'src/pyami/uems/test'/(uid+'.uem'))[uid]
        elif key=='AVA':
            archive=root/'data/ava-avd'
            truth=load_rttm(archive/(uid+'.rttm'))[uid]
            start,end=json.loads((archive/'bounds.json').read_text())[uid]
            uem=Timeline([Segment(0,(int(end*16000)-int(start*16000))/16000)],uri=uid)
        else:
            if key=='AISHELL':
                truth=load_rttm(root/'data/aishell4/test/TextGrid'/(uid+'.rttm'))[uid]
                raw=root/'data/aishell4/test/wav'/(uid+'.flac')
            else:
                truth=participants[uid]
                raw=root/'data/alimeeting/far'/(uid+'.flac')
            f=sf.info(raw)
            uem=Timeline([Segment(0,f.frames/f.samplerate)],uri=uid)
        d=DiarizationErrorRate(collar=0,skip_overlap=False)(truth,hypo[uid],uem=uem,detailed=True)
        obs=[100*d['diarization error rate'],d['total'],d['correct'],d['false alarm'],d['missed detection'],d['confusion']]
        fields=['DER_percent','total','correct','false_alarm','missed_detection','confusion']
        shown=[expected[i] for i in (0,1,2,4,6,8)]
        result.append(dict(uid=uid,difference_from_printed=dict(zip(fields,[b-a for a,b in zip(shown,obs)]))))
    records.append(dict(dataset=key,repo='pyannote/hf-speaker-diarization-3.1',revision=rev,
                        published_files={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in files},per_recording=result))
    print(key,{k:round(max(abs(i['difference_from_printed'][k]) for i in result),4) for k in fields},flush=True)
(base/'evidence/inputs/pyannote-scorer-protocol.json').write_text(json.dumps(records,indent=2)+'\n')
