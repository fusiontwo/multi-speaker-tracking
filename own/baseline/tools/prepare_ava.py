"""Rebuild AVA-AVD test clips using the dataset authors' waveform and RTTM bounds."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import subprocess
import tarfile

import numpy as np
import requests
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
corpus=root/'data/ava-avd'
parser=argparse.ArgumentParser()
parser.add_argument('--fixed-windows',action='store_true',help='use the AVA 900, 1200, 1500 second benchmark windows')
args=parser.parse_args()
out=corpus/'fixed-window' if args.fixed_windows else corpus
out.mkdir(exist_ok=True)
upstream=root/'src/ava-avd'
sha=lambda b:hashlib.sha256(b).hexdigest()
assert subprocess.check_output(['git','-C',str(upstream),'rev-parse','HEAD'],text=True).strip()=='8e89732abf101a324b4e02bafbba33095a248335'
splits=upstream/'dataset/split'
ids=(splits/'test.list').read_text().splitlines()
assert len(ids)==len(set(ids))==54
files={Path(p).stem:p for p in (splits/'video.list').read_text().splitlines()}
groups={}
for uid in ids:groups.setdefault(uid[:-5],[]).append(uid)
assert len(groups)==18
package=corpus/'annotations.tar.gz'
with package.open('rb') as f:
    assert hashlib.file_digest(f,'sha256').hexdigest()=='7358c3b028dc2b3d42b1ba4fcd99efeb9f11c2ecd33a18c4328647104cb85834'
bounds={}
with tarfile.open(package) as tar:
    for uid in ids:
        data=tar.extractfile('rttms/'+uid+'.rttm').read()
        lines=[ln.split() for ln in data.decode().splitlines() if ln.strip()]
        assert all(ln[1]==uid for ln in lines)
        low=min(float(ln[3]) for ln in lines)
        high=max(float(ln[3])+float(ln[4]) for ln in lines)
        (corpus/(uid+'.original.rttm')).write_bytes(data)
        if args.fixed_windows:
            low=900+300*(int(uid[-2:])-1)
            high=low+300
        for line in lines:line[3]=f'{float(line[3])-low:.6f}'
        (out/(uid+'.rttm')).write_text(''.join(' '.join(ln)+'\n' for ln in lines))
        bounds[uid]=(low,high)
(out/'bounds.json').write_text(json.dumps(bounds,indent=2)+'\n')

def process(group):
    video,clips=group
    url='https://s3.amazonaws.com/ava-dataset/trainval/'+files[video]
    head=requests.head(url,timeout=30)
    head.raise_for_status()
    end=max(int(bounds[k][1]*16000) for k in clips)
    command=['ffmpeg','-nostdin','-hide_banner','-v','error','-reconnect','1','-reconnect_streamed','1',
             '-reconnect_delay_max','5','-i',url,'-qscale:a','0','-ac','1','-vn','-threads','6','-ar','16000','-f','s16le','-']
    # Use the authors' full-prefix decoder and integer sample indices. End after the last reference.
    with subprocess.Popen(command,stdout=subprocess.PIPE,stderr=subprocess.DEVNULL) as proc:
        try:pcm=proc.stdout.read(2*end)
        finally:proc.terminate();proc.stdout.close();proc.wait()
    if len(pcm)!=2*end:raise RuntimeError(f'{video}: decoded {len(pcm)//2} of {end} required samples')
    wave=np.frombuffer(pcm,dtype='<i2')
    records=[]
    for uid in clips:
        low,high=bounds[uid]
        selected=wave[int(low*16000):int(high*16000)]
        dest=out/(uid+'.flac')
        sf.write(dest,selected,16000,subtype='PCM_16')
        reproduced,rate=sf.read(dest,dtype='int16')
        assert rate==16000 and np.array_equal(selected,reproduced)
        ref=out/(uid+'.rttm')
        records.append(dict(uid=uid,file=str(dest),sha256=sha(dest.read_bytes()),pcm_sha256=sha(selected.tobytes()),
                            ref=str(ref),reference_sha256=sha(ref.read_bytes()),frames=len(selected),source_url=url,
                            source_etag=head.headers.get('ETag'),source_bytes=int(head.headers['Content-Length']),
                            prefix_samples=end,prefix_pcm_sha256=sha(pcm),offset=low))
    (out/(video+'.clips.json')).write_text(json.dumps(records,indent=2)+'\n')
    print(video,len(records),flush=True)
    return records
if __name__=='__main__':
    allrows=[]
    with ThreadPoolExecutor(3) as pool:
        for rows in pool.map(process,groups.items()):allrows.extend(rows)
    assert len(allrows)==54
    (out/'manifest.json').write_text(json.dumps(allrows,indent=2)+'\n')
