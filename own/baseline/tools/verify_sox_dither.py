"""Isolate SoX auto-dither in the released AISHELL downmix before comparing raw reruns."""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile

import numpy as np
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
parser=argparse.ArgumentParser(description=__doc__)
parser.add_argument('--model',choices=('diarizen','diarizen-v2'),default='diarizen')
model=parser.parse_args().model
source=root/'data/aishell4/test/wav/S_R003S02C01.flac'
def digest(path):
    with path.open('rb') as s:return hashlib.file_digest(s,'sha256').hexdigest()
published=json.loads((base/'locks/aishell4.json').read_text())
pair=next(r for r in published['files'] if r['rfilename'].endswith('/'+source.name))
assert digest(source)==pair['lfs']['sha256']
sox=shutil.which('sox') or str(root/'tools/sox/usr/bin/sox')
env=dict(os.environ)
if sox.startswith(str(root/'tools/sox')):
    env['LD_LIBRARY_PATH']=str(root/'tools/sox/usr/lib/x86_64-linux-gnu')+':'+env.get('LD_LIBRARY_PATH','')
def probe_dither():
    tests={}
    with tempfile.TemporaryDirectory(dir='/dev/shm') as directory:
        folder=Path(directory)
        raw=folder/'source.wav'
        with sf.SoundFile(source) as f:
            rate=f.samplerate
            sf.write(raw,f.read(rate*4,dtype='int16'),rate,subtype='PCM_16')
        for label,options in [('published',[]),('dither_off_control',['-D'])]:
            waves=[]
            hashes=[]
            logs=[]
            for i in range(2):
                out=folder/(label+str(i)+'.wav')
                proc=subprocess.run([sox,'-V3',*options,str(raw),'-c','1',str(out)],capture_output=True,env=env,check=True,text=True)
                hashes.append(digest(out))
                waves.append(sf.read(out,dtype='int16')[0].astype(np.int32))
                logs.append([l.strip() for l in proc.stderr.splitlines() if 'effects chain:' in l])
            delta=waves[0]-waves[1]
            tests[label]=dict(SHA256=hashes,effects=logs[0],max_abs_diff=int(np.abs(delta).max()),different_samples=int(np.count_nonzero(delta)),total_samples=len(delta))
    return tests

if model=='diarizen':
    tests=probe_dither()
else:
    control=json.loads((base/'evidence/inputs/diarizen-sox-dither.json').read_bytes())
    assert control['raw_sha256']==pair['lfs']['sha256'] and control['first_seconds']==4 and control['probe']==source.name
    tests=control['controls']
    assert tests['published']['different_samples']>0 and tests['dither_off_control']['different_samples']==0
r=root/'outputs'
files=[]
def ledger(folder):return {r['uri']:r for ln in (folder/'preprocessing.jsonl').read_text().splitlines() if (r:=json.loads(ln))}
one=r/(model+'-aishell4-sox');two=r/(model+'-independent-aishell4')
a,b=ledger(one),ledger(two)
assert len(a)==len(b)==20 and a.keys()==b.keys()
for uid in a:
    assert a[uid]['source_sha256']==b[uid]['source_sha256']
    paths=[folder/(uid+'.flac') for folder in (one,two)]
    for p,doc in zip(paths,(a,b)):assert digest(p)==doc[uid]['lossless_sha256']
    hist={}
    with sf.SoundFile(paths[0]) as left,sf.SoundFile(paths[1]) as right:
        assert left.frames==right.frames and left.samplerate==right.samplerate==16000
        assert left.channels==right.channels==1 and left.subtype==right.subtype=='PCM_16'
        for block in left.blocks(blocksize=262144,dtype='int16'):
            diff=block.astype(np.int32)-right.read(len(block),dtype='int16')
            vals,counts=np.unique(diff,return_counts=True)
            for v,n in zip(vals,counts):hist[int(v)]=hist.get(int(v),0)+int(n)
    files.append(dict(id=uid,primary_sha256=a[uid]['lossless_sha256'],repeat_sha256=b[uid]['lossless_sha256'],difference_histogram=hist))
report=dict(probe=source.name,raw_sha256=pair['lfs']['sha256'],first_seconds=4,first_sample=0,controls=tests,recordings=files)
if model!='diarizen':
    report['controls_source_sha256']=digest(base/'evidence/inputs/diarizen-sox-dither.json')
(base/'evidence/inputs'/(model+'-sox-dither.json')).write_text(json.dumps(report,indent=2)+'\n')
print(tests,'complete meetings',len(files),flush=True)
