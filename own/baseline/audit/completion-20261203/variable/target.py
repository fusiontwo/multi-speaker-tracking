"""Close the 1,000-scene target independently while the separate 500-scene control finishes."""
import hashlib
import json
import sys
from fractions import Fraction
from pathlib import Path
from time import sleep
HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from fp32_b import TARGETS, put, score
from fp32_b_result import bound
import summarize

def measure():
    means={};matching_lags={};hashes={};different=0
    for k in TARGETS:
        rows=summarize.raw_rows(k,live=True)
        if len(rows)<500:return
        assert set(rows)=={f'{i:06}' for i in range(500)}
        n=score.MICS[k]; pairs=n*(n-1)//2
        totals={'lag':0,'native_lag':0}
        comp=0
        binding=hashlib.sha256()
        for uid,r in sorted(rows.items()):
            assert r['mics']==n and r['id']==uid and r['subset']==k
            binding.update(json.dumps([uid,r['inputs'],r['output_sha256']],separators=(',',':')).encode())
            for field in totals:
                a,b=r['ref'][field],r['pred'][field]
                assert len(a)==len(b)==pairs and all(-8<=x<=8 and isinstance(x,int) for x in a+b)
                totals[field]+=sum(abs(t-s) for t,s in zip(a,b,strict=True))
            comp+=sum(i==j for side in ('ref','pred') for i,j in zip(r[side]['lag'],r[side]['native_lag'],strict=True))
            different+=r['ref']['lag']!=r['ref']['native_lag'] or r['pred']['lag']!=r['pred']['native_lag']
        means[k]={field:Fraction(err*125,500*pairs) for field,err in totals.items()}
        matching_lags[k]=dict(exact=comp,total=500*2*pairs)
        hashes[k]=binding.hexdigest()
    paper,band=bound()
    pool={field:sum(m[field] for m in means.values())/2 for field in ('lag','native_lag')}
    control=len(summarize.raw_rows('1_4ch_fixed',live=True))
    put(HERE/'target-1000.json',dict(complete_scenes=1000,subsets_us={k:{f:float(x) for f,x in m.items()} for k,m in means.items()},
        pooled_us=float(pool['lag']),pooled_exact_fraction_us=str(pool['lag']),official_us=float(pool['native_lag']),
        exact_lags=matching_lags,scenes_with_any_scorer_lag_difference=different,paper=paper,
        delta_from_printed_us=float(pool['lag'])-paper,rounds_to_printed=round(float(pool['lag']),2)==paper,
        inside_previous_posthoc_band=abs(float(pool['lag'])-paper)<=band,existing_posthoc_band_us=band,
        subset_aggregate_bindings=hashes,control_completed_at_target_receipt=control,strict_change=False))
    print(pool,control,flush=True)
    return True
if __name__=='__main__':
    while not measure():sleep(10)
