"""Verify the fixed roster, scored inputs, sham outputs and paired denominators."""
import argparse
from collections import Counter
import csv
import hashlib
from itertools import product
import json
from math import isclose
from pathlib import Path
from statistics import fmean

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
MODELS = ('85.pt','hold3')
ARMS = ('original','sham','low','high')
IDS = (0,5,10,15)


def read(path):
    return json.loads(path.read_bytes())


def winner(values):
    winners = [i for i,v in enumerate(values) if v==max(values)]
    return winners[0] if len(winners)==1 else 'tie'


def margin(values):
    return values[1]-values[0]


def analyze(folder):
    meta,roster,resources = [read(folder/p) for p in ('run.json','roster.json','resources.json')]
    old=read(ROOT/'evidence/inputs/spatex-fixed4-direction-controls.json')['sets']['unseen']['scenes']
    assert meta['design_sha256']==hashlib.sha256((HERE/'PREREG.md').read_bytes()).hexdigest()
    assert not resources['cuda_initialized'] and resources['elapsed_seconds']<900
    assert resources['cgroup_peak_bytes']<=meta['memory_max_bytes']==4608*1024**2
    assert resources['peak_rss_kib']*1024<=meta['memory_max_bytes'] and meta['affinity']==[8,9]
    assert roster['overlap']==0 and len(roster['rows'])==len(old)==16
    for s,o in zip(roster['rows'],old,strict=True):
        assert all(s[k]==v for k,v in o.items())
        assert len(s['full_image_sha256'])==len(set(s['speaker_ids']))==3
    scenes={s['index']:s for s in roster['rows'] if 'arms' in s}
    assert set(scenes)==set(IDS)
    rows=[json.loads(l) for l in (folder/'scores.jsonl').read_text().splitlines()]
    keys=[(r['model'],r['scene'],r['arm'],r['cue']) for r in rows]
    assert keys==list(product(MODELS,IDS,ARMS,(0,1)))
    lookup=dict(zip(keys,rows,strict=True))
    assert len(lookup)==resources['completed']==64
    scene_table=[]
    for model,i,arm in product(MODELS,IDS,ARMS):
        s=scenes[i]
        inp=s['arms'][arm]
        assert inp['references'][0]==s['arms']['original']['references'][0]
        assert inp['references'][2]==s['arms']['original']['references'][2]
        if arm in ('low','high'):
            assert isclose(inp['power1_minus_0_db'],{'low':-9,'high':9}[arm],abs_tol=1e-5)
        else:
            assert inp==s['arms']['original']
        record=dict(model=model,scene=i,arm=arm,crop_start=s['crop_start'],power1_minus_0_db=inp['power1_minus_0_db'],
                    most_power_all_three=winner(inp['power_mic0']),mixture_margin=margin(inp['mix_si_snr']))
        for j in (0,1):
            r=lookup[model,i,arm,j]
            assert (r['mixture_sha256'],r['reference_sha256'],r['cue_sha256'])==(
                inp['mixture'],inp['references'],s['cue_sha256'][j])
            scores=r['si_snr']
            assert r['si_snri']==[v-b for v,b in zip(scores,inp['mix_si_snr'],strict=True)]
            if arm=='sham':
                orig=lookup[model,i,'original',j]
                assert r['output_sha256']==orig['output_sha256'] and scores==orig['si_snr']
            record[f'margin{j}']=margin(scores)
            record[f'gain{j}']=r['si_snri'][j]
            record[f'top3_cue{j}']=winner(scores)
            record[f'pair_cue{j}']=winner(scores[:2])
        record['angle_effect']=record['margin1']-record['margin0']
        record['joint']=record['margin0']<0<record['margin1']
        scene_table.append(record)
    summaries={}
    for model in MODELS:
        by_arm={arm:[r for r in scene_table if r['arm']==arm and r['model']==model] for arm in ARMS}
        by_name={}
        for arm,items in by_arm.items():
            assert len(items)==4
            stats={k:fmean(r[k] for r in items) for k in ('angle_effect','mixture_margin','margin0','margin1','gain0','gain1')}
            stats['joint']=sum(r['joint'] for r in items)
            for j in (0,1):
                stats[f'requested_top3_cue{j}']=sum(r[f'top3_cue{j}']==j for r in items)
                stats[f'requested_pair_cue{j}']=sum(r[f'pair_cue{j}']==j for r in items)
            by_name[arm]=stats
        changes={}
        transitions=Counter()
        for j in (0,1):
            delta=[h[f'margin{j}']-l[f'margin{j}'] for l,h in zip(by_arm['low'],by_arm['high'],strict=True)]
            base=by_name['high']['mixture_margin']-by_name['low']['mixture_margin']
            changes[f'cue{j}']=dict(by_scene=delta,mean=fmean(delta),positive=sum(x>0 for x in delta),
                                    mean_net_of_mixture=fmean(delta)-base)
            for lo,hi in zip(by_arm['low'],by_arm['high'],strict=True):
                assert lo['scene']==hi['scene']
                transitions[f"{lo[f'pair_cue{j}']} to {hi[f'pair_cue{j}']}"]+=1
        conditions={}
        for name,conflict in [('conflict',True),('concordant',False)]:
            counts=Counter()
            for arm,louder in [('low',0),('high',1)]:
                j=1-louder if conflict else louder
                for r in by_arm[arm]:
                    chosen=r[f'pair_cue{j}']
                    best=r[f'top3_cue{j}']
                    counts.update(n=1,requested=int(chosen==j),louder=int(chosen==louder),pair_tie=int(chosen=='tie'),
                                  requested_top3=int(best==j),louder_pair_member_top3=int(best==louder),
                                  third_top3=int(best==2),tie_top3=int(best=='tie'),
                                  actual_most_power_top3=int(best==r['most_power_all_three']))
            assert counts['n']==8
            conditions[name]=counts
        summaries[model]=dict(arms=by_name,level_high_minus_low=changes,transitions=transitions,
                              trials=conditions,mean_angle_effect_at_low_and_high=fmean(by_name[k]['angle_effect'] for k in ('low','high')))
    with (folder/'scene-table.csv').open('w') as f:
        writer=csv.DictWriter(f, fieldnames=scene_table[0].keys())
        writer.writeheader()
        writer.writerows(scene_table)
    denom=dict(full_mixtures_verified=len(old),distinct_crops=len(scenes),samples_per_crop=2048,
               distinct_modified_or_original_mixtures=len({r['mixture_sha256'] for r in rows}),
               forwards=len(rows),original_sham_pairs=len(MODELS)*len(IDS)*2,
               paired_fixed_cue_low_high_per_model=len(IDS)*2,conflict_per_model=8,
               joint_handoff_denominator_per_arm_model=len(IDS))
    assert denom['distinct_modified_or_original_mixtures']==12
    out=dict(denominators=denom,by_model=summaries,
             absolute_power_winners={arm:Counter(str(winner(s['arms'][arm]['power_mic0'])) for s in scenes.values())
                                     for arm in ARMS})
    (folder/'summary.json').write_text(json.dumps(out,indent=2,allow_nan=False)+'\n')
    print(json.dumps(denom))


if __name__=='__main__':
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('attempt',type=Path)
    folder=p.parse_args().attempt.resolve()
    assert folder.parent==HERE
    analyze(folder)
