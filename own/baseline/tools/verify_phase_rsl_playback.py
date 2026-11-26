"""Test whether the ReSpeaker's auxiliary playback channel contains a usable speech reference in RSL2019."""
import argparse
import hashlib
import json
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy.stats import spearmanr

base=Path(__file__).resolve().parents[1]
root=(base/'.artifacts').resolve()
evidence=base/'evidence/inputs'


def sha(path):
    with path.open('rb') as stream:
        return hashlib.file_digest(stream,'sha256').hexdigest()


def check(row,folder):
    wav=folder/Path(row['member']).name
    assert sha(wav)==row['sha256']
    squares=[]
    peak=np.zeros(6,np.int32)
    samples=np.zeros(6,np.int64)
    total=np.zeros(6,np.float64)
    with sf.SoundFile(wav) as inp:
        assert inp.channels==6 and inp.samplerate==48000 and inp.frames==row['frames'] and inp.subtype=='PCM_16'
        for pcm in inp.blocks(blocksize=12000*16,dtype='int16',always_2d=True):
            peak=np.maximum(peak,np.abs(pcm.astype(np.int32)).max(axis=0))
            samples+=np.count_nonzero(pcm,axis=0)
            power=np.square(pcm,dtype=np.float64)
            total+=power.sum(axis=0)
            length=len(pcm)//12000*12000
            if length:
                squares.append(power[:length].reshape(-1,12000,6).mean(axis=1))
    rms=np.sqrt(np.concatenate(squares))
    assert len(rms)==row['frames']//12000
    med=np.median(rms,axis=0)
    q=np.percentile(rms,[5,95],axis=0)
    common=(q[0]>0)&(q[1]>0)
    range_db=[float(20*np.log10(q[1,i]/q[0,i])) if common[i] else None for i in range(6)]
    rho=[spearmanr(rms[:,i],rms[:,5]).statistic if np.ptp(rms[:,i])>0 and np.ptp(rms[:,5])>0 else None for i in (0,1)]
    return dict(member=row['member'],audio_sha256=row['sha256'],frames=row['frames'],windows=len(rms),
                rms_pcm16=np.sqrt(total/row['frames']).tolist(),median_window_rms_pcm16=med.tolist(),
                window_rms_p95_minus_p05_db=range_db,peak_absolute_pcm16=peak.tolist(),nonzero_samples=samples.tolist(),
                window_rms_spearman_playback_with_processed_and_mic1=rho)


def main(pilot):
    folder=root/'data/rsl2019-origin'
    manifest=folder/'manifest.json'
    data=json.loads(manifest.read_bytes())
    assert data['archive_sha256']=='068678d948cc71eb98fb5ffa2e750ababa3c38ab6a4a64f2d68720d67323a762'
    inputs=data['files'][:1] if pilot else data['files']
    rows=[check(row,folder) for row in inputs]
    if not pilot:
        prior=json.loads((evidence/'phase-rsl-playback-pilot.json').read_bytes())
        assert prior['members']==rows[:1] and len(rows)==80
    def bounds(values):
        valid=[v for v in values if v is not None]
        return dict(valid=len(valid),min=min(valid),median=float(np.median(valid)),max=max(valid)) if valid else dict(valid=0)
    report=dict(corpus_manifest_sha256=sha(manifest),archive_sha256=data['archive_sha256'],
                hardware_note='The vendor documents ch0 processed, ch1–4 raw microphones, ch5 merged playback for six-channel firmware.',
                hardware_url='https://wiki.seeedstudio.com/ReSpeaker_Mic_Array_v2.0/',window_seconds=.25,
                scope='Signal diagnostics only. No activity threshold was selected and no reference VAD mask was inferred.',
                recordings=len(rows),playback_peak_pcm16=bounds(r['peak_absolute_pcm16'][5] for r in rows),
                playback_rms_pcm16=bounds(r['rms_pcm16'][5] for r in rows),
                playback_dynamic_db=bounds(r['window_rms_p95_minus_p05_db'][5] for r in rows),
                mic1_dynamic_db=bounds(r['window_rms_p95_minus_p05_db'][1] for r in rows),
                envelope_spearman_playback_mic1=bounds(r['window_rms_spearman_playback_with_processed_and_mic1'][1] for r in rows),
                members=rows)
    dest=evidence/('phase-rsl-playback'+('-pilot' if pilot else '')+'.json')
    tmp=dest.with_suffix('.pending')
    tmp.write_text(json.dumps(report,indent=2,allow_nan=False)+'\n')
    tmp.replace(dest)
    print({k:v for k,v in report.items() if isinstance(v,dict)},flush=True)


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--pilot',action='store_true')
    main(p.parse_args().pilot)
