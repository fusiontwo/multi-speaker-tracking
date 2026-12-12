"""Identify the dry speech in released six-second targets against the publisher-verified LibriSpeech corpus."""
import argparse
import hashlib
import json
from pathlib import Path
import sys
from unittest.mock import patch

import numpy as np
from scipy import signal
import soundfile as sf

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
sys.path.insert(0,str(root/'src/spatex'))
from src.training import build_testsets as builder, dataset as dataset_module


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def utterance(subset,index):
    builder.COMMON['input_dir']=str(root/'data/libri-verified/LibriSpeech')
    dataset,_=builder._make_dataset(6.,500,builder._subset_configs()[subset])
    class Selected(Exception):
        pass
    def stop_at_first_read(path,*args):
        raise Selected(path)
    with patch.object(dataset_module,'_load_wav',stop_at_first_read):
        try:
            dataset[index]
        except Selected as selected:
            return Path(selected.args[0])
    raise AssertionError('No target utterance was requested.')


def waveform(path):
    data,sr=sf.read(path,dtype='float32',always_2d=True)
    assert sr in (8000,16000)
    pcm=signal.resample_poly(data[:,0],1,sr//4000)
    return signal.lfilter([1.,-.85],[1.],pcm).astype(np.float32)


def search(clean,query):
    n,m=len(clean),len(query)
    # Account for the unknown crop within the utterance and propagation through the room.
    lo,hi=-800,max(0,n-m)+800
    lags=np.arange(max(lo,1-m),min(hi,n-1)+1)
    power=np.r_[0.,np.cumsum(clean.astype(np.float64)**2)]
    energy=power[np.minimum(n,lags+m)]-power[np.maximum(0,lags)]
    correlation=signal.correlate(clean,query,mode='full',method='fft')[lags+m-1]
    scale=np.sqrt(energy*float(np.dot(query,query)))
    normalized=np.divide(correlation,scale,out=np.zeros_like(scale),where=scale>1e-10)
    k=int(np.abs(normalized).argmax())
    return float(normalized[k]),int(lags[k])


def parts(clean,query,lag):
    result=[]
    for indices in np.array_split(np.arange(len(query)),4):
        positions=indices+lag
        segment=np.zeros(len(indices),dtype=np.float32)
        valid=(positions>=0)&(positions<len(clean))
        segment[valid]=clean[positions[valid]]
        target=query[indices]
        scale=float(np.linalg.norm(segment)*np.linalg.norm(target))
        result.append(float(segment@target/scale) if scale>1e-10 else None)
    return result


def main(pilot):
    inputs=base/'evidence/inputs'
    source=read(inputs/'librispeech-test-clean.json')
    audio=root/'data/libri-verified'
    files={audio/k:v for k,v in source['files'].items() if k.endswith('.flac')}
    assert len(files)==2620
    scenes=read(inputs/'spatex-published-scenes.json')['scenes']
    queries={}
    expected={}
    for scene in scenes[:1] if pilot else scenes:
        name=scene['scene']
        expected[name]=utterance(scene['subset'],int(scene['source_scene']))
        for group,key in [('generated','generated_sha256'),('published','restored_source_sha256')]:
            path=root/'outputs/spatex-author-scenes'/name/(group+'-target.wav')
            assert sha(path)==scene['signals']['target'][key]
            queries[(name,group)]=(path,waveform(path))
    if pilot:
        candidates=sorted(set(sorted(files)[:24])|set(expected.values()))
    else:
        candidates=sorted(files)
    ranks={k:[] for k in queries}
    for path in candidates:
        assert sha(path)==files[path]
        clean=waveform(path)
        for k,(_,q) in queries.items():
            value,lag=search(clean,q)
            ranks[k].append((abs(value),value,lag,path))
    rows=[]
    for (name,group),ranked in ranks.items():
        ranked.sort(reverse=True)
        query_file,q=queries[name,group]
        def detail(entry):
            magnitude,value,lag,path=entry
            return dict(file=str(path.relative_to(audio)),sha256=files[path],absolute_correlation=magnitude,
                        signed_correlation=value,lag_at_4khz=lag,quarter_correlations=parts(waveform(path),q,lag))
        expected_rank=next(i for i,r in enumerate(ranked,1) if r[-1]==expected[name])
        assert group!='generated' or expected_rank==1
        rows.append(dict(scene=name,role=group,target_sha256=sha(query_file),candidates=len(ranked),
                         actual_generator_request=str(expected[name].relative_to(audio)),requested_rank=expected_rank,
                         requested_match=detail(ranked[expected_rank-1]),top_two=[detail(r) for r in ranked[:2]]))
    result=dict(corpus_sha256=source['archive_sha256'],source_selector_sha256=sha(Path(dataset_module.__file__)),
                downsampled_hz=4000,physical_delay_margin_seconds=.2,preemphasis=.85,
                scope='Target speech evidence for the three released six-second demonstrations. The 500 two-second evaluation scenes are separate.',
                results=rows)
    dest=inputs/('spatex-demo-utterances-pilot.json' if pilot else 'spatex-demo-utterances.json')
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(result,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    print([(r['scene'],r['role'],r['requested_rank'],r['top_two'][0]['file'],
            [round(x['absolute_correlation'],4) for x in r['top_two']]) for r in rows],flush=True)


def read(path):
    return json.loads(path.read_bytes())


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
