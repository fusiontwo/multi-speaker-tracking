"""Transcribe each exact enrollment clip and each complete main turn independently on channel one."""
import csv
import json
import os
from pathlib import Path
import numpy as np
import soundfile as sf
from faster_whisper import WhisperModel
dst=Path(__file__).resolve().parents[1]/'results'/os.environ.get('OVERNIGHT_RUN_ID','20261203T233924KST')/'ten_speaker_probe'
folder=dst/'asr';folder.mkdir(exist_ok=True)
cfg=json.loads((dst/'design.json').read_text())
registration=json.loads((dst/'enrollment.json').read_text())
with (dst/'blind_audio.csv').open() as f:rows=list(csv.DictReader(f))
# All main whole turns are longer than our selected one-second windows. Use an explicit blind panel.
whole=set(json.loads((dst/'whole_turn_ids.json').read_text()))
targets=[r for r in rows if r['recording']=='prior' or r['id'] in whole]
assert len(targets)==29
ck=next((Path.home()/'.cache/huggingface/hub/models--mobiuslabsgmbh--faster-whisper-large-v3-turbo/snapshots').glob('*/model.bin')).parent
decoder=WhisperModel(str(ck),device='cpu',compute_type='int8',cpu_threads=2,num_workers=1,local_files_only=True)
for r in targets:
    p=folder/(r['id']+'.json')
    if p.exists():continue
    start=int(np.ceil(float(r['start'])*16000));end=int(np.floor(float(r['end'])*16000))
    with sf.SoundFile(cfg['paths'][r['recording']]) as f:
        f.seek(start);x=np.concatenate([block[:,0].copy() for block in f.blocks(blocksize=16000,frames=end-start,dtype='float32')])
    result,_=decoder.transcribe(x,language='en',beam_size=1,condition_on_previous_text=False,vad_filter=False)
    text=' '.join(s.text.strip() for s in result).strip()
    tmp=p.with_suffix('.partial');tmp.write_text(json.dumps(dict(text=text,frames=len(x),checkpoint=str(ck)))+'\n');tmp.replace(p)
texts={r['id']:json.loads((folder/(r['id']+'.json')).read_text())['text'] for r in targets}
turns=sorted((r for r in targets if r['recording']=='main'),key=lambda r:float(r['start']))
jobs=[]
for r in turns:
    jobs.append(dict(condition='ten_preprobe_asr',meeting_id='UMA_Earnings21_4385388',utterance_id=r['id'],
                     profile={s:[texts[u]] for s,u in sorted(registration.items())},
                     history=[texts[t['id']] for t in turns if float(t['end'])<=float(r['start'])][-10:],text=texts[r['id']]))
tmp=dst/'language_requests.partial';tmp.write_text(json.dumps(jobs)+'\n');tmp.replace(dst/'language_requests.json')
