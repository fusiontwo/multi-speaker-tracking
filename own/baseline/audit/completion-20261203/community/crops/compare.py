"""Compare the two release readers and independent file samples on every actual embedding window."""
import hashlib
import importlib.util
import json
import math
import os
from pathlib import Path
import shutil
import subprocess
import time
import wave

import numpy as np
import torch
from pyannote.core import Segment, SlidingWindow

HERE=Path(__file__).resolve().parent
ROOT=HERE.parents[3]
ART=(ROOT/'.artifacts').resolve()
ROSTER=ART/'outputs/community-benchmark-msdwild/recordings.json'
REVISIONS={'august':('community-benchmark-20250814','365704d3364f2d71e9b1aced6cca4ddbea6d3e6c'),
           'release':('community','a1ed3bb0440d33d18622e1cb6b138431cfaf4f7a')}
WINDOW=10
RATE=16000

def sha(raw):
    return hashlib.sha256(raw).hexdigest()

def save(path,data):
    tmp=path.with_suffix('.pending')
    tmp.write_text(json.dumps(data,indent=1)+'\n')
    tmp.replace(path)

def readers():
    result={}
    sources={}
    for name,(tree,revision) in REVISIONS.items():
        root=ART/'src'/tree
        relative='src/pyannote/audio/core/io.py'
        source=root/relative
        raw=source.read_bytes()
        assert raw==subprocess.check_output(['git','-C',root,'show',revision+':'+relative])
        spec=importlib.util.spec_from_file_location('reader_'+name,source)
        module=importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        result[name]=module.Audio(sample_rate=RATE,mono='downmix')
        sources[name]=sha(raw)
    return result,sources

def native(readers,file,window,length):
    previous,r0=readers['august'].crop(file,window,duration=length,mode='pad')
    release,r1=readers['release'].crop(file,window,mode='pad')
    assert r0==r1==RATE
    return previous.numpy()[0],release.numpy()[0]

def controls(rr):
    fixture={'waveform':torch.arange(3200,dtype=torch.float32).reshape(1,-1),'sample_rate':RATE}
    for t in (0,0.75):
        window=Segment(t/RATE,(32+t)/RATE)
        older,newer=native(rr,fixture,window,32/RATE)
        np.testing.assert_array_equal(older,np.arange(32))
        np.testing.assert_array_equal(newer,np.arange(32)+int(t>0))

def inspect(row,rr,identity):
    path=Path(row['source'])
    assert sha(path.read_bytes())==row['input_sha256']
    with wave.open(str(path)) as wav:
        assert (wav.getnchannels(),wav.getsampwidth(),wav.getframerate())==(1,2,RATE)
        pcm=np.frombuffer(wav.readframes(wav.getnframes()),dtype='<i2').astype('f4')/32768
    whole={}
    for key,reader in rr.items():
        values,sr=reader({'audio':path})
        whole[key]=sr==RATE and np.array_equal(values.numpy()[0],pcm)
    n=1+max(0,math.ceil((len(pcm)-RATE*WINDOW)/RATE))
    grid=SlidingWindow(start=0.,duration=WINDOW,step=1.)
    aligned=hashlib.sha256()
    divergences=[]
    for idx in range(n):
        chunk=grid[idx]
        assert (chunk.start,chunk.end)==(idx,idx+WINDOW)
        offset=idx*RATE
        ref=np.zeros(WINDOW*RATE,'f4')
        real=pcm[offset:offset+len(ref)]
        ref[:len(real)]=real
        old,new=native(rr,{'audio':path},chunk,WINDOW)
        hashes=[sha(arr.tobytes()) for arr in (ref,old,new)]
        aligned.update(bytes.fromhex(hashes[0]))
        if len(set(hashes))>1 or old.shape!=ref.shape or new.shape!=ref.shape:
            diff={}
            for k,v in [('august',old),('release',new)]:
                overlap=min(len(ref),len(v))
                pos=np.flatnonzero(ref[:overlap]!=v[:overlap])
                diff[k]=dict(samples=len(v),differing=int(len(pos)),first=int(pos[0]) if len(pos) else None)
            divergences.append(dict(window=idx,sha256=hashes,differences=diff))
    return dict(uri=row['uri'],source_sha256=row['input_sha256'],windows=n,whole_matches=whole,
                divergent_windows=divergences,ordered_reference_digest=aligned.hexdigest(),identity=identity)

def main():
    torch.set_num_threads(1)
    rr,code=readers()
    controls(rr)
    roster=json.loads(ROSTER.read_bytes())
    assert len({s['uri'] for s in roster})==len(roster)==490
    source=sha(Path(__file__).read_bytes())
    identity=dict(io_sha256=code,observer=source,roster=sha(ROSTER.read_bytes()),registration=sha((HERE/'registration.md').read_bytes()))
    dest=HERE/'meetings'
    dest.mkdir(exist_ok=True)
    rows=[]
    for row in roster:
        file=dest/(row['uri']+'.json')
        if not file.exists():
            result=inspect(row,rr,identity)
            save(file,result)
        result=json.loads(file.read_bytes())
        assert result['identity']==identity and result['uri']==row['uri'] and result['source_sha256']==row['input_sha256']
        rows.append(result)
    save(HERE/'result.json',dict(identity=identity,meetings=len(rows),windows=sum(x['windows'] for x in rows),
        divergent_windows=sum(len(x['divergent_windows']) for x in rows),
        whole_file_mismatches={k:[x['uri'] for x in rows if not x['whole_matches'][k]] for k in rr},
        records={r['uri']:sha((dest/(r['uri']+'.json')).read_bytes()) for r in rows}))

if __name__=='__main__':
    main()
