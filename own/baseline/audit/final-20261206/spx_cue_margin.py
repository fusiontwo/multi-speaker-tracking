"""Measure continuous speaker preference under existing cue and level changes using saved SI-SNR only."""
from collections import defaultdict
import json
from pathlib import Path
import statistics
import time

d=Path(__file__).resolve().parent
base=d.parents[1]/'.artifacts/outputs/spatex-fixed4-single-radial-20261203/matched-supervision'
def measure(rows):
    grouped=defaultdict(list);by_scene=defaultdict(dict)
    for row in rows:
        a,b=row['si_snr'][:2]
        pref_a=a[0]-a[1];pref_b=b[0]-b[1]
        shift=pref_a-pref_b
        grouped[row['level']].append((shift,pref_a>0 and pref_b<0))
        by_scene[row['scene']][row['level']]=(pref_a,pref_b)
    factor=[]
    for values in by_scene.values():
        if {-9,9}<=values.keys():
            factor.append(abs(statistics.mean(values[-9])-statistics.mean(values[9])))
    out={str(k):dict(n=len(vals),toward_target=sum(shift>0 for shift,_ in vals),
            joint=sum(pass_pair for _,pass_pair in vals),median_signed_cue_shift_db=statistics.median(x for x,_ in vals),
            median_abs_cue_shift_db=statistics.median(abs(x) for x,_ in vals)) for k,vals in grouped.items()}
    if factor:out['level_effect']=dict(n=len(factor),median_abs_18db_gain_reversal_effect_db=statistics.median(factor))
    return out
def run():
    output=d/'spx-cue-margins.json'
    if output.exists():return
    t=time.monotonic();details={}
    for arm in ('single','paired','corrected'):
        p=base/arm/'levels/eval-128.json'
        obj=json.loads(p.read_bytes())
        for part in ('rows','validation'):details[f'{arm}/levels128/{part}']=measure(obj[part])
        for path in sorted((d/'bearing-swap'/arm).glob('*-dev.json')):
            obj=json.loads(path.read_bytes())
            details[f'{arm}/adam{obj["global_step"]}/{path.stem}']=measure(obj['rows'])
    output.write_text(json.dumps(dict(results=details,seconds=time.monotonic()-t,
        definition='For fixed audio and enrollment, preference is SI-SNR against speaker A minus SI-SNR against B. Signed cue shift is preference with cue A minus preference with cue B. The level effect is the absolute change of average preference over both cues when reversing relative gain from -9 to +9 dB.'),indent=1))
if __name__=='__main__':run()
