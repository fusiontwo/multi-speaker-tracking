"""Supplemental transfer to official NOTSOFAR training meetings; no learning. Redact annotations before inference."""
import sys
import json
import subprocess
from tempfile import TemporaryDirectory
from pathlib import Path
from concurrent.futures import ProcessPoolExecutor
from common import CONFIG,MANIFEST,MODEL,SCRATCH,digest,read,save
from protected import ROOT
import features
import reference

def select():
    rows=[]
    for s in map(json.loads,MANIFEST.open()):
        if s['dataset']!='notsofar' or s['split']!='train':continue
        rec=next(r for r in s['recordings'] if r['recording']==CONFIG['array'])
        rows.append(dict(session=s['session'],split='train',cohort='official_train_transfer',room=s['metadata']['Room'],
                         files=rec['audio_paths'],frames=rec['frames']))
    assert len(rows)==72
    save(ROOT/'train_audio.json',rows)

def extract(row):
    features.OUT=ROOT
    with TemporaryDirectory(dir=SCRATCH) as temp:
        net=Path(temp)/'net'
        subprocess.run([features.BIN/'nnet3-copy','--nnet-config='+str(MODEL/'extract.config'),MODEL/'final.raw',net],check=True,stderr=subprocess.DEVNULL)
        features.extract(row,temp,net,features.fingerprint(),{})

def label(row):
    reference.OUT=ROOT
    return reference.evaluate(row)

def main(op):
    if op=='cohort':select();return
    if op=='features':
        fun=extract;rows=read(ROOT/'train_audio.json')
    else:
        assert (ROOT/'train_blind_seal.json').is_file()
        rows=[q for q in map(json.loads,MANIFEST.open()) if q['dataset']=='notsofar' and q['split']=='train'];fun=label
    with ProcessPoolExecutor(3) as ex:list(ex.map(fun,rows))

if __name__=='__main__':main(sys.argv[1])
