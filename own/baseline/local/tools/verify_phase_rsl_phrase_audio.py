"""Check whether the duration-order hypothesis at 35 degrees is supported by the original playback signals."""
import hashlib
import io
import json
from pathlib import Path
import sqlite3
import tarfile

import numpy as np
from scipy import signal
from scipy.io import wavfile

from verify_audio_archive import OrderedRanges, SOURCES
from verify_phase_rsl_test_conditions import base, read, root, sha


def archive_record(name):
    results=[]
    for env in ('','-independent'):
        path=root/'outputs'/('phase-rsl-dev-fractional'+env)/'probabilities.sqlite3'
        with sqlite3.connect(path.as_uri()+'?mode=ro',uri=True) as db:
            row,=db.execute('SELECT rowid,raw_sha,frames FROM recordings WHERE member=?',(name,))
            results.append(row)
    assert results[0][1:]==results[1][1:]
    return results[0]


def recover(target, member, expected):
    if not target.is_file():
        url,size,_=SOURCES['rsl2019']
        source=OrderedRanges(url,size,workers=3)
        try:
            with io.BufferedReader(source,buffer_size=1<<18) as buffer, tarfile.open(fileobj=buffer,mode='r|gz') as archive:
                for item in archive:
                    if item.name==member:
                        data=archive.extractfile(item).read()
                        assert hashlib.sha256(data).hexdigest()==expected
                        tmp=target.with_suffix('.pending')
                        tmp.write_bytes(data)
                        tmp.replace(target)
                        break
        finally:
            source.pool.shutdown(cancel_futures=True)
    assert sha(target)==expected


def features(path):
    rate,wav=wavfile.read(path)
    assert rate==48000 and wav.dtype==np.int16 and wav.shape[1] in (4,6)
    raw=wav[:,1:5] if wav.shape[1]==6 else wav
    return signal.resample_poly(raw.astype(np.float64),1,6,axis=0)


def compare(a,b):
    rows=[]
    for channel in range(a.shape[1]):
        x=a[:,channel]-a[:,channel].mean()
        y=b[:,channel]-b[:,channel].mean()
        trace=signal.correlate(x,y,method='fft')
        i=int(np.argmax(abs(trace)))
        shift=int(signal.correlation_lags(len(x),len(y))[i])
        first=max(0,shift)
        finish=min(len(x),len(y)+shift)
        section=[]
        for start in range(first,finish-1999,2000):
            u=x[start:start+2000]
            v=y[start-shift:start-shift+2000]
            section.append(float(np.corrcoef(u,v)[0,1]))
        rows.append(dict(lag_8k=shift,overlap_samples=finish-first,
                         normalized_peak=float(trace[i]/(np.linalg.norm(x)*np.linalg.norm(y))),
                         aligned_250ms_correlations=section))
    return rows


def main():
    inputs=base/'evidence/inputs'
    plan=read(inputs/'phase-rsl-utterance-order-full.json')
    exact,=[v for v in plan['raw_waveforms'] if '/RSL_100_35/' in v['member']]
    assert exact['wave_samples']==exact['lexical_samples']==142849
    source=read(inputs/'phase-rsl-dev-local-independent.json')
    template=Path(source['member_source']).parent
    # In the primary source decode, select the earliest released F001 phrase 23
    # before looking at waveforms, direction scores, or acoustic similarities.
    database=root/'outputs/phase-rsl-dev-fractional/probabilities.sqlite3'
    with sqlite3.connect(database.as_uri()+'?mode=ro',uri=True) as db:
        name,=db.execute("SELECT member FROM recordings WHERE member LIKE '%F001_23.wav' ORDER BY rowid LIMIT 1").fetchone()
    index,expected,frames=archive_record(name)
    recovered=root/'data/rsl2019-origin'/Path(name).name
    recover(recovered,name,expected)
    names=dict(released_35_phrase16=exact['member'],numeric_control_135_phrase16='RSL2019/100cm/RSL_100_135/RSL_100_135_F001_16.wav',
               same_position_phrase16=name.replace('_23.wav','_16.wav'),same_position_phrase23=name)
    waves={}
    records={}
    for label,member in names.items():
        path=recovered if member==name else template/member
        _,digest,n=archive_record(member)
        assert sha(path)==digest
        waves[label]=features(path)
        records[label]=dict(member=member,sha256=digest,frames=n,samples_8k=len(waves[label]))
    scores={}
    for left in ('released_35_phrase16','numeric_control_135_phrase16'):
        for right in ('same_position_phrase16','same_position_phrase23'):
            scores[left+'__'+right]=compare(waves[left],waves[right])
    # Validate identical-input lag and normalization using a real held waveform.
    self_check=compare(waves['released_35_phrase16'],waves['released_35_phrase16'])
    assert all(v['lag_8k']==0 and np.isclose(v['normalized_peak'],1.0) for v in self_check)
    out=inputs/'phase-rsl-utterance-order-waveforms.json'
    result=dict(archive_sha256=read(inputs/'phase-rsl-complete-corpus-inventory.json')['archive_sha256'],
                paired_output_roster_sha256=sha(inputs/'phase-rsl-dev-independent.json'),
                length_control_sha256=sha(inputs/'phase-rsl-utterance-order-full.json'),
                recovered_member_order=index,raw=records,comparisons=scores,
                scope='Four fixed same-speaker waveform comparisons. Peak absolute full-wave correlation over lag at 8 kHz, same four raw microphones. The highest-magnitude signed correlation is reported on each channel. No estimated label is substituted into PhaseCoder inference or scoring.')
    if out.exists():
        assert read(out)==result
    else:
        tmp=out.with_suffix('.pending');tmp.write_text(json.dumps(result,indent=2)+'\n');tmp.replace(out)
    for pair,rows in scores.items():
        print(pair,[round(row['normalized_peak'],4) for row in rows],flush=True)


if __name__=='__main__':
    main()
