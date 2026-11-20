"""Falsify an acoustic recovery claim with a bounded decoding-only control."""
import json
import numpy as np
import soundfile as sf
from .common import ROOT,dump,provenance
from .models import Models
from .metrics import errors
from .synthetic import sources

def main():
    model=Models(diarize=False);rows=[]
    for scene in json.loads((ROOT/'data/icsi/scenes.json').read_text()):
        x,sr=sf.read(scene['audio'],dtype='float32',always_2d=True)
        for u in scene['segments']:
            if u['end']-u['start']>1.:continue
            a=max(0,int((u['start']-.15)*sr));b=min(len(x),int((u['end']+.15)*sr))
            r=model.transcribe(x[a:b,0],no_repeat_ngram_size=3,max_new_tokens=32)
            old=json.loads((ROOT/'results/real/actions'/f'{u["id"]}.json').read_text())['actions']['local_ch0']
            rows.append(dict(id=u['id'],scene=scene['id'],duration=u['end']-u['start'],text=u['text'],
                original_wer=old['wer'],original_success=old['success'],original_words=len(old['text'].split()),
                bounded=dict(**r,**errors(u['text'],r['text']))))
        dump(ROOT/'results/decoder_control.json',dict(rows=rows,provenance=provenance({'max_duration':1.,'oracle':'reference utterance intervals only','no_repeat_ngram_size':3,'max_new_tokens':32,'adaptive_exploration':'Triggered by runaway repetitions; no final-test claim'})))
        print('decoder control',scene['id'],flush=True)
    src=[]
    for s in sources():
        x,_=sf.read(s['path'],dtype='float32');r=model.transcribe(x)
        src.append(dict(speaker=s['speaker'],text=s['text'],asr=r,metrics=errors(s['text'],r['text'])))
    dump(ROOT/'results/source_asr_control.json',src)

if __name__=='__main__':main()
