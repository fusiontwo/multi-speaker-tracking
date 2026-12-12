"""Materialize official single-channel NOTSOFAR annotations and versioned MSDWild few.val references."""
import argparse
from collections import defaultdict
from decimal import Decimal
import hashlib
import json
from pathlib import Path
import zlib

import requests
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser()
parser.add_argument('corpus',choices=['nsf','msdwild'])
args=parser.parse_args()
out=root/'data/diarization-benchmarks'/args.corpus
out.mkdir(parents=True,exist_ok=True)
def sha(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def record(uid,path,reference,**more):
    info=sf.info(path)
    assert info.channels==1 and info.samplerate==16000 and reference
    ref=out/(uid+'.rttm')
    ref.write_text('\n'.join(reference)+'\n')
    return dict(uid=uid,file=str(path.resolve()),sha256=sha(path),frames=info.frames,ref=str(ref),reference_sha256=sha(ref),**more)

rows=[]
if args.corpus=='nsf':
    locked=json.loads((base/'locks/nsf-audio.json').read_text())
    assets={r['rfilename']:r for r in locked['files']}
    mapped=json.loads((root/'docs/chime8-map.json').read_text())['sessions_map']['notsofar1']
    original=root/'data/nsf-audio'
    for p in sorted(original.rglob('sc_*/ch0.wav')):
        meeting=p.parents[1].name
        mic=p.parent.name
        uid=meeting+'_'+mic
        chime=mapped[meeting+'_'+mic.removeprefix('sc_')+'_sc']
        gt=p.parents[1]/'gt_transcription.json'
        blob=assets[str(gt.relative_to(original))]
        data=gt.read_bytes()
        assert (hashlib.sha256(data).hexdigest()==blob['lfs']['sha256'] if 'lfs' in blob else
                hashlib.sha1(b'blob '+str(len(data)).encode()+b'\0'+data).hexdigest()==blob['blobId'])
        lines=[]
        for entry in json.loads(data,parse_float=Decimal):
            t=entry['start_time'];length=entry['end_time']-t
            speaker=entry['speaker_id']
            assert length>0 and len(speaker.split())==1
            lines.append(f'SPEAKER {uid} 1 {t} {length} <NA> <NA> {speaker} <NA> <NA>')
        row=record(uid,p,lines,original_gt_sha256=hashlib.sha256(data).hexdigest(),chime8_session=chime)
        assert row['sha256']==assets[str(p.relative_to(original))]['lfs']['sha256']
        rows.append(row)
    assert len(rows)==len({r['uid'] for r in rows})==160
else:
    lock=json.loads((base/'locks/msdwild-official.json').read_text())
    fn='few.val.rttm'
    pub=root/'docs'/fn
    if not pub.exists():
        url=f"https://raw.githubusercontent.com/{lock['repo']}/{lock['revision']}/rttms/{fn}"
        req=requests.get(url,timeout=30);req.raise_for_status();pub.write_bytes(req.content)
    assert sha(pub)==lock['references']['few.val']
    grouped=defaultdict(list)
    for line in pub.read_text().splitlines():grouped[line.split()[1]].append(line)
    assert set(grouped)==set(lock['files']) and len(grouped)==490
    for uid,lines in sorted(grouped.items()):
        p=root/'data/msdwild/raw_wav'/(uid+'.wav')
        data=p.read_bytes()
        meta=lock['files'][uid]
        assert len(data)==meta['bytes'] and f'{zlib.crc32(data):08x}'==meta['crc32']
        rows.append(record(uid,p,lines,zip_crc32=meta['crc32']))
(out/'rttm').write_text(''.join(Path(row['ref']).read_text() for row in rows))
(out/'manifest.json').write_text(json.dumps(rows,indent=2)+'\n')
print(len(rows),sum(r['frames'] for r in rows)/16000/3600,'hours')
