"""Estimate reusable inter-microphone delays on speaker-disjoint calibration recordings."""
import csv
import hashlib
import io
import json
import os
from pathlib import Path
import re
from urllib.parse import quote
from itertools import combinations

import numpy as np
import requests
from scipy.signal import correlate,correlation_lags
import soundfile as sf
from huggingface_hub import HfApi
from evaluation.io import digest

ROOT=Path('results/metrics/patse_replay_transfer')
CFG=Path('configs/patse_replay_transfer.json')
CSV=Path('docs/sources/asset_search/libri_replay_test.csv')
DATASET='real-recordings/LibriReplay-DOA'
REV='3dbff9bef0a6b5466c050e79d661334c1a112ca7'
PAIRS=list(combinations(range(4),2))


def assets():
    if receipt := os.environ.get('LIBRIREPLAY_SNAPSHOT_RECEIPT'):
        snapshot=json.loads(Path(receipt).read_text())
        if (snapshot['repo'],snapshot['revision'])!=(DATASET,REV):
            raise ValueError('Wrong LibriReplay snapshot')
        return {k:v['sha256'] for k,v in snapshot['files'].items() if k.endswith('.wav')}
    api=HfApi().dataset_info(DATASET,revision=REV,files_metadata=True)
    return {p.rfilename:(p.lfs.sha256 if p.lfs else p.blob_id) for p in api.siblings}


def audio(path,index):
    from requests.adapters import HTTPAdapter
    from urllib3.util.retry import Retry
    local=Path('data_external/libri_replay_doa')/REV/path
    if local.is_file():
        if digest(local)!=index[path]:raise ValueError('Cached LibriReplay audio differs from original LFS')
        return read_audio(local)
    with requests.Session() as sess:
        sess.mount('https://',HTTPAdapter(max_retries=Retry(total=4,backoff_factor=.5,status_forcelist=(429,500,502,503,504))))
        response=sess.get(f'https://huggingface.co/datasets/{DATASET}/resolve/{REV}/'+quote(path),timeout=(20,120));response.raise_for_status()
    if hashlib.sha256(response.content).hexdigest()!=index[path]:raise ValueError('Audio differs from original LFS')
    return read_audio(io.BytesIO(response.content))


def read_audio(source):
    x,sr=sf.read(source,dtype='float32',always_2d=True)
    if sr!=16000 or not np.isfinite(x).all():raise ValueError('Unexpected LibriReplay header')
    return x


def split(data):
    names={r['session_key'] for r in data}
    speakers=lambda n:set(re.findall(r'spk\d+-(\d+)',n))
    ranking=lambda n:(int(re.search(r'ovlp_(\d+)',n)[1]),hashlib.sha256(('2026|'+n).encode()).digest())
    calibration=sorted([n for n in names if len(speakers(n))==3],key=ranking)[:3]
    held_out=set().union(*(speakers(n) for n in calibration))
    test=sorted(n for n in names if not (speakers(n)&held_out))
    return calibration,test


def delays(mix,source):
    ref=source[:,0].astype(np.float64);ref-=ref.mean()
    clock=correlation_lags(len(mix),len(ref))
    peaks=[];strength=[]
    for i in range(4):
        signal=mix[:,i].astype(np.float64);signal-=signal.mean()
        corr=correlate(signal,ref,method='fft')
        if i==0:
            pos=int(np.argmax(abs(corr)))
            anchor=pos
        else:
            lo=max(1,anchor-64);hi=min(len(corr)-1,anchor+65)
            pos=lo+int(np.argmax(abs(corr[lo:hi])))
        if not 0<pos<len(corr)-1:raise ValueError('Unresolved registration boundary')
        y=abs(corr[pos-1:pos+2])
        fine=.5*(y[0]-y[2])/(y[0]-2*y[1]+y[2]) if y[0]-2*y[1]+y[2]<0 else 0.
        peaks.append(float(clock[pos]+np.clip(fine,-.5,.5)))
        strength.append(float(y[1]/(np.linalg.norm(signal)*np.linalg.norm(ref))))
    return np.array(peaks),strength


def main():
    ROOT.mkdir(exist_ok=True)
    rows=list(csv.DictReader(CSV.open()));index=assets();cal,test=split(rows)
    plan=dict(calibration=cal,evaluation=test,speaker_disjoint=True,selection_sha256=digest(CFG),
        dataset_revision=REV,index_sha256=digest(CSV),checkpoint_sha256=digest('results/metrics/patse_paired_room_supervision/best.pt'),
        file_map={r['recorded_path']:index[r['recorded_path']] for r in rows if r['session_key'] in set(test+cal)})
    lock=ROOT/'protocol.json'
    if lock.exists() and json.loads(lock.read_text())!=plan:raise ValueError('Frozen cohort changed')
    lock.write_text(json.dumps(plan,indent=2)+'\n')
    results=[]
    for name in cal:
        current=[r for r in rows if r['session_key']==name]
        clean={r['speaker_id']:audio(r['clean_path'],index) for r in current[:3]}
        if len(clean)!=3:raise ValueError('Expected all calibration slots')
        for loc in sorted({r['location'] for r in current}):
            group=[r for r in current if r['location']==loc]
            mix=audio(group[0]['recorded_path'],index)
            if mix.shape[1]!=4:raise ValueError('Expected four original sensors')
            for r in group:
                slots,score=delays(mix,clean[r['speaker_id']])
                results.append(dict(session=name,location=loc,speaker=r['speaker_id'],peaks_samples=slots.tolist(),
                    relative_samples=(slots-slots[0]).tolist(),normalized_correlation=score,
                    clean_sha256=index[r['clean_path']],recorded_sha256=index[r['recorded_path']]))
            print(name,loc,flush=True)
    profiles=[]
    for loc in sorted({r['location'] for r in results}):
        for slot in ('spk0','spk1','spk2'):
            group=[r for r in results if r['location']==loc and r['speaker']==slot]
            v=np.array([r['relative_samples'] for r in group])
            med=np.median(v,axis=0)
            pair=np.array([med[i]-med[j] for i,j in PAIRS])
            profiles.append(dict(location=loc,speaker=slot,microphone_delay_samples=med.tolist(),
                pair_delay_samples=pair.tolist(),within_diameter_and_one_sample=bool(max(abs(pair))<=.064/343*16000+1),
                max_between_session_deviation_samples=float(np.max(abs(v-med))),
                minimum_correlation=float(np.min([r['normalized_correlation'] for r in group]))))
    (ROOT/'calibration.json').write_text(json.dumps(dict(profiles=profiles,measurements=results,
        code_sha256=digest(__file__),protocol_sha256=digest(lock)),indent=2)+'\n')
    print('Physical-bound checks:',sum(p['within_diameter_and_one_sample'] for p in profiles),'of',len(profiles))


if __name__=='__main__':
    main()
