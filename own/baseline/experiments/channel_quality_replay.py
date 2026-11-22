"""Audio-only energy-contrast heuristic, explicitly not measured SNR."""
from datetime import datetime, timezone
import json
from pathlib import Path
import time
import numpy as np
import soundfile as sf

from evaluation.io import digest, write_jsonl

ROOT=Path('results/metrics/channel_quality_replay')
SUBSETS={'channel2':[0,1], 'channel4':[0,2,4,6], 'channel7':list(range(7))}


def energy_contrast(wave, rate):
    if rate!=16000 or wave.ndim!=2 or wave.shape[1]!=7 or len(wave)<rate:
        raise ValueError('One or more seconds of original7ch16k required')
    count=len(wave)//rate
    energy=np.square(wave[:count*rate].reshape(count,rate,7),dtype=np.float64).mean(axis=1)
    low,high=np.quantile(energy,[.1,.9],axis=0)
    quality=10*np.log10((high+1e-12)/(low+1e-12))
    scores={name:float(quality[subset].mean()) for name,subset in SUBSETS.items()}
    choice=max(SUBSETS,key=lambda name:scores[name])
    return dict(channel_energy_p10=low.tolist(),channel_energy_p90=high.tolist(),
        channel_energy_contrast_db=quality.tolist(),subset_scores=scores,choice=choice,
        analysis_frames=count,excluded_tail_samples=len(wave)-count*rate)


def main():
    ROOT.mkdir(parents=True,exist_ok=False)
    plan_path=Path('results/metrics/nsd_initialized_spatial/plan.json')
    protocol=dict(created_utc=datetime.now(timezone.utc).isoformat(),source_sha256=digest(__file__),
        plan_sha256=digest(plan_path),subsets=SUBSETS,split='test',
        rule='Mean per-channel10log10((P90+1e-12)/(P10+1e-12)) of nonoverlapping1s waveform mean-square energy; max wins, insertion-order ties',
        threshold_tuning=False,reference_annotations_read=False,
        interpretation='Unsupervised temporal-energy contrast proxy only, not annotated SNR or calibrated channel quality',
        scope='Post-hoc scheduling replay on previously inspected corpus; no trained-baseline modification')
    (ROOT/'protocol.json').write_text(json.dumps(protocol,indent=2)+'\n')
    start=time.perf_counter();rows=[]
    for entry in json.loads(plan_path.read_text()):
        if entry['split']!='test':continue
        begin=time.perf_counter();item=entry['input'];path=item['audio_path']
        if digest(path)!=entry['source_audio_sha256']:raise ValueError('Source changed')
        wave,rate=sf.read(path,dtype='float32',always_2d=True)
        result=energy_contrast(wave,rate)
        rows.append(dict(session=item['session'],index=entry['index'],source_sha256=entry['source_audio_sha256'],
            seconds=time.perf_counter()-begin,**result))
        print(json.dumps(dict(recordings=len(rows),choice=result['choice'])),flush=True)
    write_jsonl(ROOT/'features.jsonl',rows)
    (ROOT/'completion.json').write_text(json.dumps(dict(recordings=len(rows),
        feature_pass_seconds=time.perf_counter()-start,feature_sha256=digest(ROOT/'features.jsonl'),
        runtime_scope='Full audio hash/read, all feature computation and serialization; process startup recorded separately'),indent=2)+'\n')


if __name__=='__main__':main()
