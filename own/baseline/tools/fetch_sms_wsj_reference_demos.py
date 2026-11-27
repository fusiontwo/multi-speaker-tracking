"""Fetch the ten published reference-channel SMS-WSJ mixtures and images cited by the ArrayDPS demo."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
from urllib.request import urlopen
import wave

from bs4 import BeautifulSoup
import numpy as np

from fetch_arraydps_sms_demos import evidence, root

repo='zqwang7/zqwang7.github.io'
rev='0bb1f86ef82ae6fd271ab5460cb84c025c8e186e'
directory='demos/UNSSOR-demo/'
api='https://api.github.com/repos/'+repo+'/contents/'+directory
cdn='https://raw.githubusercontent.com/'+repo+'/'+rev+'/'+directory
dest=root/'data/sms-wsj-unssor-demos'


def request(url):
    with urlopen(url,timeout=30) as resp:
        return resp.read()


def sha(data):
    return hashlib.sha256(data).hexdigest()


def pcm(path):
    with wave.open(str(path),'rb') as f:
        assert (f.getnchannels(),f.getsampwidth(),f.getframerate())==(1,2,8000)
        return np.frombuffer(f.readframes(f.getnframes()),dtype='<i2')


def main():
    paths=['UNSSOR_SMSWSJ_demo.html','demo_wavs/Mixture','demo_wavs/Clean_Speaker_Images']
    with ThreadPoolExecutor(max_workers=3) as pool:
        metadata=list(pool.map(lambda p:json.loads(request(api+p+'?ref='+rev)),paths))
    blobs={r['path'][len(directory):]:r for r in [metadata[0],*metadata[1],*metadata[2]]}
    def fetch(name):
        path=dest/name
        data=path.read_bytes() if path.exists() else request(cdn+name+'?source=full')
        assert len(data)==blobs[name]['size']
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==blobs[name]['sha']
        if not path.exists():
            path.parent.mkdir(parents=True,exist_ok=True)
            tmp=path.with_suffix('.pending')
            tmp.write_bytes(data)
            tmp.replace(path)
        return data
    document=fetch(paths[0])
    assert document==request('https://zqwang7.github.io/demos/UNSSOR-demo/index.html')
    official=json.loads((evidence/'arraydps-sms-author-ground-truth.json').read_bytes())
    ids=official['examples']
    examples={}
    for tr in BeautifulSoup(document,'html.parser').find_all('tr'):
        cells=tr.find_all('td',recursive=False)
        if not cells:
            continue
        label=cells[0].get_text(strip=True)
        if label.startswith('Utterance ID:'):
            uid=cells[0].strong.get_text(strip=True)
            assert uid not in examples
            examples[uid]={}
        elif label.startswith('Mixture (') or label=='Clean speaker images':
            files=[a['src'].removeprefix('./').replace('//','/') for c in cells for a in c.select('audio')]
            assert all(uid in f and f in blobs for f in files)
            if len(files)==1:
                assert label=='Mixture (row 0a)'
                examples[uid].update(mixture=files[0],published_mixture_sdr_db=[float(c.get_text(strip=True)) for c in cells[3:5]])
            else:
                assert len(files)==2 and label=='Clean speaker images'
                examples[uid]['images']=files
    assert len(examples)==10 and set(ids).issubset(examples)
    names=[name for v in examples.values() for name in [v['mixture'],*v['images']]]
    assert len(set(names))==30
    with ThreadPoolExecutor(max_workers=4) as pool:
        files={name:dict(file_sha256=sha(data),blob=blobs[name]['sha']) for name,data in zip(names,pool.map(fetch,names),strict=True)}
    for uid,v in examples.items():
        all_tracks=[v['mixture'],*v['images']]
        signals=[pcm(dest/name) for name in all_tracks]
        assert all(s.shape==signals[0].shape for s in signals)
        v['frames']=len(signals[0])
        if uid in ids:
            author=[]
            for role in ('mixture','clean'):
                author.extend(sorted(k for k in official['files'] if k.startswith('demo_results/'+role+'/smswsj/') and uid in k))
            assert len(author)==3
            matches=[]
            for wave1,key in zip(signals,author,strict=True):
                path=root/'data/arraydps/author-spatial'/key
                assert sha(path.read_bytes())==official['files'][key]['file_sha256']
                wave2=pcm(path)
                assert wave1.shape==wave2.shape
                matches.append(dict(arraydps_file=key,identical_pcm=bool(np.array_equal(wave1,wave2)),
                    absolute_max_pcm16=int(abs(wave1.astype('int32')-wave2).max()),
                    correlation=float(np.corrcoef(wave1,wave2)[0,1])))
            v['arraydps_comparison']=matches
    report=dict(repository=repo,revision=rev,index_sha256=sha(document),inputs=files,examples=examples,
                scope='Single first-microphone mixtures and clean reverberant images. The prior study used six channels for inference. '
                      'No other recorded microphone, raw anechoic speaker track or full evaluation is included in these 30 WAVs.')
    (evidence/'arraydps-sms-unssor-reference.json').write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    print(len(names),len(examples),sum(v['frames'] for v in examples.values()),[(k,[m['absolute_max_pcm16'] for m in v['arraydps_comparison']]) for k,v in examples.items() if 'arraydps_comparison' in v],flush=True)


if __name__=='__main__':
    main()
