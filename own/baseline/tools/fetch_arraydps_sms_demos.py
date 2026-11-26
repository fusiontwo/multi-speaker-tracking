"""Preserve the five published SMS-WSJ mixtures and their clean and anechoic demo tracks."""
from concurrent.futures import ThreadPoolExecutor
import argparse
import hashlib
import json
from pathlib import Path
import re
from urllib.request import urlopen
import wave

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
revision='11473a599130de39069f90e99d326e3cce560686'
repo='ArrayDPS/ArrayDPSDemo'
folder=root/'data/arraydps/author-spatial'
evidence=base/'evidence/inputs'


def sha(data):
    return hashlib.sha256(data).hexdigest()


def fetch(iva):
    with urlopen(f'https://api.github.com/repos/{repo}/git/trees/{revision}?recursive=1',timeout=25) as response:
        tree=json.load(response)
    assert tree['sha']==revision and not tree['truncated']
    blobs={v['path']:v['sha'] for v in tree['tree'] if v['type']=='blob'}
    def verified_file(name):
        path=folder/name
        data=path.read_bytes() if path.is_file() else None
        if data is None:
            with urlopen(f'https://raw.githubusercontent.com/{repo}/{revision}/{name}',timeout=45) as response:
                data=response.read()
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[name]
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            pending=path.with_suffix('.pending')
            pending.write_bytes(data)
            pending.replace(path)
        return path,data
    _,html=verified_file('index.html')
    pattern=(r'src="(demo_results/IVA/3ch_smswsj/[^" ?]+\.wav)"' if iva else
             r'src="(demo_results/(?:mixture|anechoic|clean)/smswsj/[^" ?]+\.wav)"')
    paths=re.findall(pattern,html.decode())
    assert len(set(paths))==len(paths)==(10 if iva else 25)
    def one(name):
        path,data=verified_file(name)
        with wave.open(str(path),'rb') as wav:
            rate,channels,frames,width=wav.getframerate(),wav.getnchannels(),wav.getnframes(),wav.getsampwidth()
            assert rate==8000 and channels==1 and width==2 and frames>0
            pcm=wav.readframes(frames)
            assert len(pcm)==frames*width
        return name,dict(file_sha256=sha(data),pcm_sha256=sha(pcm),blob=blobs[name],frames=frames,channels=channels,rate=rate,width=width)
    with ThreadPoolExecutor(max_workers=4) as pool:
        files=dict(pool.map(one,paths))
    ids=sorted({re.search(r'\d+_[a-z0-9]{8}_[a-z0-9]{8}',p)[0] for p in paths})
    assert len(ids)==5
    for uid in ids:
        selected=[d for n,d in files.items() if uid in n]
        assert len(selected)==(2 if iva else 5)
    receipt=dict(repo=repo,revision=revision,index_sha256=sha(html),examples=ids,files=files,
                 scope='The paper authors publish mono 8 kHz PCM16 playback for these five examples. Multichannel benchmark inputs require separate verification.')
    if iva:
        assert ids==json.loads((evidence/'arraydps-sms-author-ground-truth.json').read_bytes())['examples']
    name='arraydps-sms-author-iva.json' if iva else 'arraydps-sms-author-ground-truth.json'
    (evidence/name).write_text(json.dumps(receipt,indent=2)+'\n')
    print([(u,[d['frames'] for p,d in files.items() if u in p]) for u in ids],flush=True)

if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--iva',action='store_true')
    fetch(parser.parse_args().iva)
