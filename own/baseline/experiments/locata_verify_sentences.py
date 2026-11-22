"""Recover VCTK sentence identities from real LOCATA playback with strict acoustic verification."""
from collections import defaultdict,Counter
from concurrent.futures import ThreadPoolExecutor
import gzip
import hashlib
import io
import json
from pathlib import Path
import struct
import zlib

import numpy as np
from scipy.signal import correlate,correlation_lags,resample_poly
import soundfile as sf
from baselines.patse.transcribe import tokens
from evaluation.io import digest,read_jsonl,write_jsonl
from scripts.vctk_source_index import ROOT as INDEX,URL,SIZE
from scripts.fetch_locata import RangeReader

ROOT=Path('results/metrics/locata_acoustic_asr')
CFG=Path('configs/locata_lexical_verification.json')


def retrieve_member(name,meta):
    offset,compressed,raw_size,crc=meta
    rd=RangeReader(URL,SIZE)
    blob=rd.fetch(offset,offset+compressed+len(name.encode())+512)
    if blob[:4]!=b'PK\x03\x04':raise ValueError('ZIP local file signature mismatch')
    method=struct.unpack_from('<H',blob,8)[0]
    namelen,extra=struct.unpack_from('<HH',blob,26)
    if blob[30:30+namelen].decode()!=name:raise ValueError('ZIP filename mismatch')
    start=30+namelen+extra
    payload=blob[start:start+compressed]
    if len(payload)!=compressed:raise ValueError('Incomplete ZIP member')
    if method==8:payload=zlib.decompress(payload,-15)
    elif method!=0:raise ValueError('Unknown VCTK ZIP compression')
    if len(payload)!=raw_size or zlib.crc32(payload)!=crc:raise ValueError('Invalid VCTK member CRC')
    return payload


def acoustic_match(source,recording,rules):
    ref=resample_poly(source.astype(float),1,6)
    target=resample_poly(recording.astype(float),1,6)
    ref-=np.mean(ref);target-=np.mean(target)
    correlation=correlate(target,ref,mode='full',method='fft')
    lag=int(correlation_lags(len(target),len(ref))[int(np.argmax(correlation))])
    # Absolute cross-correlation selects an offset only. Energy coverage and local tests decide acceptance.
    a=max(0,-lag);b=min(len(ref),len(target)-lag)
    if b<=a:return dict(accept=False,reason='empty intersection')
    x=ref[a:b];y=target[a+lag:b+lag]
    dot=lambda l,r: float(np.dot(l,r)/(max(np.linalg.norm(l)*np.linalg.norm(r),1e-30)))
    cosine=dot(x,y)
    captured=float(np.dot(x,x)/max(np.dot(ref,ref),1e-30))
    pad=(-len(ref))%160
    frames=np.pad(ref,(0,pad)).reshape(-1,160)
    power=np.mean(frames**2,axis=1)
    active=np.flatnonzero(power>power.max()*.005**2)
    if len(active)==0:return dict(accept=False,reason='empty source')
    ins=160*active[0]>=a and min(len(ref),160*(active[-1]+1))<=b
    scores=[]
    for j in range(a,b,1600):
        k=min(j+1600,b)
        t=ref[j:k]
        if len(t)>=160 and np.mean(t*t)>power.max()*.005**2:
            scores.append(dot(t,target[lag+j:lag+k]))
    good=float(np.mean(np.array(scores)>=rules['minimum_200ms_active_window_cosine'])) if scores else 0.
    ok=(cosine>=rules['minimum_full_signal_cosine'] and captured>=rules['required_captured_energy']
        and ins and good>=rules['required_active_window_fraction'])
    return dict(accept=bool(ok),lag_8k_samples=lag,full_cosine=cosine,captured_energy=captured,
                active_bounds_contained=bool(ins),local_pass_fraction=good,
                start_s=(lag+active[0]*160)/8000,end_s=(lag+min(len(ref),(active[-1]+1)*160))/8000)


def main():
    rules=json.loads(CFG.read_text())
    index=json.loads(gzip.decompress((INDEX/'transcripts.json.gz').read_bytes()))
    audios=json.loads(gzip.decompress((INDEX/'flac_members.json.gz').read_bytes()))
    if len(index)<40000 or not audios:raise ValueError('Incomplete original corpus index')
    originals=read_jsonl(ROOT/'predictions.jsonl')
    sessions={s['session']:Path(s['recordings'][0]['audio_paths'][0]).parent for s in
              read_jsonl('results/metrics/locata_arraydps/sessions.jsonl')}
    by_gram=defaultdict(set);texts=defaultdict(set)
    for k,txt in index.items():
        words=tokens(txt);texts[tuple(words)].add(k)
        for n in range(2,6):
            for j in range(len(words)-n+1):
                by_gram[tuple(words[j:j+n])].add(k)
    candidates={};all_ids=set()
    for r in originals:
        if r['kind']!='playback':continue
        h=r['hypothesis'];scores=Counter()
        for n in range(2,6):
            for j in range(len(h)-n+1):
                hits=by_gram.get(tuple(h[j:j+n]),set())
                if len(hits)<=12:
                    for k in hits:scores[k]+=n*n/len(hits)
        chosen=[k for k,_ in sorted(scores.items(),key=lambda kv:(-kv[1],kv[0])) if len(texts[tuple(tokens(index[k]))])<=12][:12]
        candidates[(r['session'],r['speaker'])]=chosen;all_ids.update(chosen)
    cache=INDEX/'candidates';cache.mkdir(exist_ok=True)
    def pull(name):
        path=cache/Path(name).name
        if not path.exists() or zlib.crc32(path.read_bytes())!=audios[name][3]:
            data=retrieve_member(name,audios[name])
            part=path.with_suffix('.partial');part.write_bytes(data);part.replace(path)
        return path
    names=[n for n in audios if Path(n).stem.rsplit('_',1)[0] in all_ids]
    print('Fetching',len(names),'original candidate microphones for',len(candidates),'tracks',flush=True)
    with ThreadPoolExecutor(10) as pool:
        for i,_ in enumerate(pool.map(pull,names),1):
            if i%100==0:print('Verified candidate files',i,flush=True)
    audit=[];confirmed=[]
    for (session,speaker),choices in candidates.items():
        wav,sr=sf.read(sessions[session]/f'audio_source_{speaker}.wav')
        if sr!=48000:raise ValueError('Playback sample rate mismatch')
        for k in choices:
            matched=[]
            for path in sorted(cache.glob(k+'_mic*.flac')):
                source,f=sf.read(path)
                if f!=48000:raise ValueError('VCTK sample rate mismatch')
                m=acoustic_match(source,wav,rules)
                row=dict(session=session,speaker=speaker,vctk_id=k,microphone=path.stem.rsplit('_',1)[1],
                         vctk_sha256=digest(path),**m)
                audit.append(row)
                if m['accept']:matched.append(row)
            if matched:
                best=max(matched,key=lambda x:x['full_cosine'])
                confirmed.append(dict(**best,reference=index[k]))
    write_jsonl(ROOT/'verification_candidates.jsonl',audit)
    write_jsonl(ROOT/'verified_sentences.jsonl',confirmed)
    summary=dict(tracks=len(candidates),candidate_files=len(names),comparisons=len(audit),verified=len(confirmed),
        tracks_with_verified=len({(r['session'],r['speaker']) for r in confirmed}),protocol_sha256=digest(CFG),
        acoustic_code_sha256=digest(__file__),source_receipt_sha256=digest(INDEX/'receipt.json'),
        scope='Original corpus text only for complete, waveform-verified sentences. Other material has no verified word reference.')
    (ROOT/'verified_summary.json').write_text(json.dumps(summary,indent=2)+'\n')
    print(json.dumps(summary,indent=2))


if __name__=='__main__':
    main()
