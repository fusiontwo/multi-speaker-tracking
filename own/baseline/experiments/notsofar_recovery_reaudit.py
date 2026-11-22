"""Independent continuous-time audit of the fixed-identity 80-meeting recovery oracle."""
from collections import defaultdict
from itertools import combinations
import json
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from evaluation.io import digest, read_jsonl
from scripts.serial_experiments import save


PREVIOUS=Path('results/recovery_oracle/notsofar_sc_array')
ROOT=PREVIOUS/'reaudit'
SRC=Path('results/metrics/notsofar_challenge_sc_nsd/test')
MANIFEST=Path('results/manifests/sessions.jsonl')
METHODS=('plaza_nsd','rock_sc','rock_nsd')
STAGES=('spectral_clustering','SC_initialized_NSD')
NS=1_000_000_000


def read(path):
    return json.loads(path.read_text())


def interval_union(rows):
    groups=defaultdict(list)
    for r in rows:
        groups[r['speaker']].append((r['start'],r['end']))
    output={}
    for name,spans in groups.items():
        merged=[]
        for a,b in sorted(spans):
            if b<=a:continue
            if not merged or a>merged[-1][1]:merged.append([a,b])
            elif b>merged[-1][1]:merged[-1][1]=b
        output[name]=merged
    return output


def grid(spans,edges):
    active={}
    for name,parts in spans.items():
        mask=np.zeros(len(edges)-1,dtype=bool)
        for a,b in parts:
            lo,hi=edges.searchsorted([round(a*NS),round(b*NS)])
            mask[lo:hi]=True
        active[name]=mask
    return active


def association(initial,other,dt,eligible):
    left=sorted(initial);right=sorted(other)
    w=dt*eligible
    matrix=np.array([[(w*(initial[a]&other[b])).sum() for b in right] for a in left],dtype=np.int64).reshape(len(left),len(right))
    ix,jx=linear_sum_assignment(matrix,maximize=True)
    return {right[j]:left[i] for i,j in zip(ix,jx) if matrix[i,j]>0}


def legacy_overlap(segments,lo,hi):
    return sum(min(hi,b)-max(lo,a) for a,b in segments if a<hi and b>lo)


def added_islands(add,correct,dt):
    padded=np.diff(np.r_[False,add,False].astype(np.int8))
    full=partial=false=0
    for a,b in zip(np.flatnonzero(padded==1),np.flatnonzero(padded==-1)):
        n=(dt[a:b]*correct[a:b]).sum();length=dt[a:b].sum()
        if n==0:false+=1
        elif n==length:full+=1
        else:partial+=1
    return full,partial,false


def main():
    ROOT.mkdir(exist_ok=True)
    previous=read(PREVIOUS/'summary.json');old_matrix=PREVIOUS/'per_utterance.csv.gz';maps=PREVIOUS/'identity_mappings.json'
    if digest(old_matrix)!=previous['records_sha256'] or digest(maps)!=previous['identity_sha256']:raise ValueError('Prior evidence changed')
    original=pd.read_csv(old_matrix,float_precision='round_trip').set_index('utterance_id',verify_integrity=True)
    old_maps=read(maps)
    roster=read(SRC/'completion.json')['receipts']
    manifests={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar' and s['split']=='test'}
    by_meeting=defaultdict(list)
    for key in roster:by_meeting[key.split('/')[0]].append(key)
    rows=[];activity=[];checks=[];keys=set()
    for sid,devices in sorted(by_meeting.items()):
        s=manifests[sid];keys.add(sid)
        signals=[];meta=[];scored=[]
        for key in sorted(devices):
            folder=SRC/key;seal=folder/'complete.json'
            if digest(seal)!=roster[key]:raise ValueError(key)
            info=read(seal)
            for f in ('profiles.json','metrics.json'):
                if digest(folder/f)!=info['files'][f]:raise ValueError(str(folder/f))
            tracks=read(folder/'profiles.json')
            signals.extend(interval_union(tracks[k]) for k in STAGES)
            scored.append(read(folder/'metrics.json')[STAGES[0]]['scored_uem']);meta.append(info)
        if len(signals)!=4 or meta[0]['recording']!='mc_plaza_0' or not meta[1]['recording'].startswith('mc_rockfall_'):raise ValueError(devices)
        if scored[0]!=scored[1] or len(scored[0])!=1:raise ValueError('Unexpected scored regions')
        lo,hi=scored[0][0];span=min(inf['source_seconds'] for inf in meta)
        if digest(s['utterances'][0]['annotation_source'])!=s['annotation_sha256']:raise ValueError('Changed native transcript')
        native=read(Path(s['utterances'][0]['annotation_source']))
        # The manifest supplies stable IDs. Check every reference against the source transcript.
        for u in s['utterances']:
            j=int(u['utterance_id'].rsplit(':',1)[1]);raw=native[j]
            if (u['speaker'],u['start'],u['end'])!=(raw['speaker_id'],raw['start_time'],raw['end_time']):raise ValueError('Raw annotation mismatch')
        reference=interval_union(s['utterances'])
        times={0,round(lo*NS),round(hi*NS),round(span*NS)}
        for tracks in [*signals,reference]:
            for parts in tracks.values():
                times.update(round(z*NS) for part in parts for z in part)
        for u in s['utterances']:times.update([round(u['start']*NS),round(u['end']*NS)])
        edges=np.array(sorted(times),dtype=np.int64);dt=np.diff(edges)
        region=(edges[:-1]>=round(lo*NS))&(edges[1:]<=round(hi*NS));full=(edges[:-1]>=0)&(edges[1:]<=round(span*NS))
        ref=grid(reference,edges);base,plaza,rock,rock_nsd=[grid(t,edges) for t in signals]
        base_map=association(ref,base,dt,region); rock_map=association(base,rock,dt,full)
        chained={k:base_map[v] for k,v in rock_map.items() if v in base_map}
        old=old_maps[sid]
        if base_map!=old['fixed_plaza_evaluation_map'] or rock_map!=old['estimated_rock_to_plaza'] or chained!=old['composed_rock_evaluation_map']:
            raise ValueError('Independent speaker association changed: '+sid)
        silence=~np.logical_or.reduce(list(ref.values()));zero=np.zeros(len(dt),dtype=bool)
        for name,track in zip(METHODS,[plaza,rock,rock_nsd]):
            slots=track if name=='plaza_nsd' else {rock_map.get(k,'unmatched_rock_'+k):v for k,v in track.items()}
            mapped={k:ref.get(base_map.get(k),zero) for k in slots}
            correct_active=np.logical_or.reduce([v & mapped[k] for k,v in slots.items()]) if slots else zero
            total=wrong=silent=duplicate=full_support=mixed_support=no_support=0
            for slot,sig in slots.items():
                added=sig & ~base.get(slot,zero) & region;correct=mapped[slot]
                wrong_label=added & ~correct
                total+=int(dt[added].sum());wrong+=int(dt[wrong_label].sum());silent+=int(dt[added & silence].sum())
                duplicate+=int(dt[wrong_label & correct_active].sum())
                a,b,c=added_islands(added,correct,dt);full_support+=a;mixed_support+=b;no_support+=c
            activity.append(dict(session=sid,action=name,added_speaker_s=total/NS,incorrect_added_speaker_s=wrong/NS,
                added_in_reference_silence_s=silent/NS,wrong_ID_during_speech_s=(wrong-silent)/NS,
                incorrect_concurrent_with_correct_output_s=duplicate/NS,fully_supported_events=full_support,
                mixed_support_events=mixed_support,unsupported_events=no_support))
        evaluated=[]
        for z,m in zip(signals,[base_map,base_map,chained,chained]):
            evaluated.append({v:z.get(k,[]) for k,v in m.items()})
        for u in s['utterances']:
            a=max(u['start'],lo);b=min(u['end'],hi)
            if b<=a:continue
            uid=u['utterance_id'];prior=original.loc[uid];speaker=u['speaker']
            if (prior.speaker,prior.start,prior.end)!=(speaker,u['start'],u['end']):raise ValueError(uid)
            idx,end=edges.searchsorted([round(a*NS),round(b*NS)])
            ratios=[legacy_overlap(x.get(speaker,[]),a,b)/(b-a) for x in evaluated]
            outside=max(abs(ratios[i]-prior[k]) for i,k in enumerate(('before',*METHODS)))
            if outside>1e-10:raise ValueError((uid,outside))
            start_miss=ratios[0]<.05;start_hit=ratios[0]>=.5
            row=dict(session=sid,utterance_id=uid,speaker=speaker,duration=b-a,speaker_total_s=prior.speaker_duration,
                overlap_ratio=prior.overlap_ratio,reference_speakers=len(ref),initial=ratios[0],initial_miss=start_miss,
                initial_covered=start_hit,middle=not (start_miss or start_hit))
            # Independently rerun decisions with exact nanosecond clocks; expose threshold sensitivity.
            exact=[]
            for tracked,mapping in zip([base,plaza,rock,rock_nsd],[base_map,base_map,chained,chained]):
                slots=[k for k,v in mapping.items() if v==speaker]
                correct=tracked.get(slots[0],zero) if slots else zero
                exact.append(int(dt[idx:end][correct[idx:end]].sum()))
            length=int(edges[end]-edges[idx])
            for i,name in enumerate(METHODS,1):
                is_hit=ratios[i]>=.5
                gain=start_miss and is_hit;damage=start_hit and not is_hit
                if (gain,damage)!=(prior[name+'_recovers'],prior[name+'_damages']):raise ValueError((uid,name,'original threshold disagreement'))
                row.update({name:ratios[i],name+'_gain':gain,name+'_damage':damage,name+'_middle_gain':row['middle'] and is_hit,
                    name+'_still_below_05':ratios[i]<.05,name+'_clock_gain':20*exact[0]<length and 2*exact[i]>=length,
                    name+'_clock_damage':2*exact[0]>=length and 2*exact[i]<length})
            rows.append(row);checks.append(outside)
    frame=pd.DataFrame(rows)
    if len(keys)!=80 or len(frame)!=19331 or set(frame.utterance_id)!=set(original.index) or frame.utterance_id.duplicated().any():
        raise ValueError('Different cohort')
    gains=frame[[k+'_gain' for k in METHODS]].to_numpy()
    frame['recovery_pattern']=[''.join('1' if x else '0' for x in v) for v in gains]
    frame['oracle_gain']=gains.any(axis=1)
    frame['all_actions_below_05']=frame.initial_miss & frame[[k+'_still_below_05' for k in METHODS]].all(axis=1)
    if not np.array_equal(frame.oracle_gain,original.loc[frame.utterance_id].oracle_recovers):raise ValueError('Oracle turn identities differ')
    counts=frame.groupby('session')[[k+'_gain' for k in METHODS]+[k+'_damage' for k in METHODS]+['oracle_gain','initial_miss','initial_covered','middle']].sum()
    arr=counts.to_numpy();rng=np.random.default_rng(2026);boot=arr[rng.integers(0,len(arr),size=(4000,len(arr)))].sum(axis=1)
    gap_ci=np.quantile((boot[:,6]-boot[:,:3].max(axis=1))/boot[:,7],[.025,.975]).tolist()
    summary=[];total_miss=int(frame.initial_miss.sum());total_covered=int(frame.initial_covered.sum())
    for i,name in enumerate(METHODS):
        m=int(gains[:,i].sum());damage=int(frame[name+'_damage'].sum());partial=int(frame[name+'_middle_gain'].sum())
        summary.append(dict(action=name,recovered=m,damage=damage,unique=int((gains[:,i] & (gains.sum(axis=1)==1)).sum()),
            recovery_recall=m/total_miss,damage_rate=damage/total_covered,severe_recovery_minus_damage=m-damage,
            middle_to_covered=partial,net_all_covered=m+partial-damage,
            net_per_all_turns_CI95=np.quantile((boot[:,i]-boot[:,3+i])/(boot[:,7]+boot[:,8]+boot[:,9]),[.025,.975]).tolist(),
            exact_clock_recovered=int(frame[name+'_clock_gain'].sum()),exact_clock_damage=int(frame[name+'_clock_damage'].sum())))
    oracle=int(frame.oracle_gain.sum());best=max(v['recovered'] for v in summary)
    old_stats=previous['actions']
    if any((v['recovered'],v['damage'],v['unique'])!=(o['recovered'],o['damaged'],o['uniquely_recovered']) for v,o in zip(summary,old_stats)) or (oracle,best)!=(previous['oracle'],previous['best_fixed']):
        raise ValueError('Prior headline counts differ')
    if not np.allclose(gap_ci,previous['gap_recall_CI95']):raise ValueError('Paired uncertainty changed')
    outcomes=frame[frame.initial_miss].recovery_pattern.value_counts().to_dict()
    cells=[dict(pattern=format(i,'03b'),turns=outcomes.get(format(i,'03b'),0)) for i in range(8)]
    act=pd.DataFrame(activity);ar=act.groupby('action',sort=False).sum(numeric_only=True).reset_index()
    intersections=[dict(left=a,right=b,both=int((frame[a+'_gain']&frame[b+'_gain']).sum())) for a,b in combinations(METHODS,2)]
    strata=[]
    for feature,bins in [('speaker_total_s',[0,10,30,60,120,np.inf]),('overlap_ratio',[-1e-6,0,.25,.5,.75,1.000001])]:
        labels=pd.cut(frame[feature],bins=bins,include_lowest=True)
        for label,g in frame.groupby(labels,observed=True):
            strata.append(dict(feature=feature,bin=str(label),turns=len(g),meetings=g.session.nunique(),initial_misses=int(g.initial_miss.sum()),
                remaining_below_05_for_all=int(g.all_actions_below_05.sum()),any_recovery=int(g.oracle_gain.sum())))
    outputs={'turns.csv.gz':frame,'actions.csv':pd.DataFrame(summary),'exclusive_patterns.csv':pd.DataFrame(cells),
             'pairwise.csv':pd.DataFrame(intersections),'added_activity.csv':ar,'added_activity_by_meeting.csv':act,'strata.csv':pd.DataFrame(strata)}
    for filename,df in outputs.items():df.to_csv(ROOT/filename,index=False,compression={'method':'gzip','mtime':0} if filename.endswith('.gz') else None)
    save(ROOT/'summary.json',dict(recordings=80,array_recordings=160,turns=len(frame),initial_miss=total_miss,
        initial_covered=total_covered,initial_middle=int(frame.middle.sum()),old_source_sha256=digest(old_matrix),native_roster_sha256=digest(SRC/'completion.json'),
        native_annotation_manifest_sha256=digest(MANIFEST),mapping_sha256=digest(maps),independent_matching_meetings=len(keys),
        max_abs_coverage_error=max(checks),actions=summary,exclusive_patterns=cells,pairwise=intersections,added_activity=ar.to_dict('records'),
        oracle=oracle,best_fixed=best,oracle_gap=oracle-best,gap_recall_CI95=gap_ci,
        exact_clock_oracle=int(frame[[a+'_clock_gain' for a in METHODS]].any(axis=1).sum()),
        exact_clock_best_fixed=max(r['exact_clock_recovered'] for r in summary),
        recovered_by_two_or_more=int((gains.sum(axis=1)>=2).sum()),duplicate_action_successes=int(gains.sum()-oracle),
        best_fixed_net_including_keep=max(0,max(x['severe_recovery_minus_damage'] for x in summary)),
        meeting_oracle_net_including_keep=int(np.maximum(0,(arr[:,:3]-arr[:,3:6]).max(axis=1)).sum()),
        ideal_turn_oracle_net_including_keep=oracle,initial_misses_still_below_05_every_action=int(frame.all_actions_below_05.sum()),
        source_sha256=digest(__file__),tables_sha256={n:digest(ROOT/n) for n in outputs},scope='Local test, frozen source and thresholds. All actions share the same 19,331 scored reference turns. Per-turn oracle may keep the original prediction and uses ground truth. Whole-meeting actions are realizable offline; meeting oracle still sees labels. A newly emitted activity event is a maximal continuous added predicted-ID interval relative to Plaza SC, clipped to UEM. False events have zero overlap with the assigned reference identity. Unmapped identities receive zero fixed-ID support. Event counts and speaker-seconds cannot be subtracted from utterance-level gains. No acoustic hallucination or lexical precision is implied.'))
    print(json.dumps(dict(actions=summary,patterns=cells,activity=ar.to_dict('records'),oracle=oracle,gap=oracle-best),indent=2))


if __name__=='__main__':main()
