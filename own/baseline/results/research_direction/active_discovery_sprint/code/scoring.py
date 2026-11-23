"""Time-ordered, evaluation-only ID binding. A future match never repairs a first-publication score."""
from collections import Counter
import numpy as np
from common import CONFIG, SCRATCH


def refs(sid):
    with np.load(SCRATCH/(sid+'.ref.npz')) as f:return dict(f)


def score_session(events,ref,mono=None,details=False):
    owner=ref['owner'];K=len(ref['first']);n=len(owner)
    # The name for an anonymous public ID is assigned at its first current, source-supported observation.
    # Duplicate IDs for a person remain aliases and do not displace that person's first public handle.
    public_to_person={};person_to_public={};first_correct={};first_detect={};last_handle={}
    credited=set();ever_emitted=set();seen_handle=set()
    z=Counter();logs=[];births=[]
    times=ref['first']
    for v in events:
        b=int(v['block']);j=int(v['branch']);t=float(v['emit_s']);act=v['action'];k=int(v['track'])
        if act!='DEFER':
            assert k>=0 and ((act=='NEW')==(k not in seen_handle)),(k,act)
            seen_handle.add(k)
        if not ref['uem'][b]:continue
        y=int(owner[b,j]);supported=y>=0
        if supported and y not in first_detect:first_detect[y]=b+1.
        registered_before=y in person_to_public
        tag=''
        ok=False
        z['queries']+=1
        if j:z['aux_queries']+=1
        if act=='DEFER':
            z['deferred']+=1
        else:
            if supported and k not in public_to_person:
                public_to_person[k]=y
                if not registered_before:person_to_public[y]=k
            ok=supported and person_to_public.get(y)==k and public_to_person.get(k)==y
            if act=='NEW':
                z['new']+=1
                if supported:
                    tag='correct' if ok and not registered_before else 'duplicate'
                else:tag='silence' if y==-1 else 'unresolved'
                z['birth_'+tag]+=1
                if j:
                    z['aux_new']+=1
                    z['aux_correct_new']+=int(tag=='correct')
                if tag=='correct':
                    z['correct_at_first_appearance_2s']+=int(t-times[y]<=2)
                births.append((b,j,k,y,tag,t))
            elif act=='REUSE':
                z['reuse']+=1
                z['reuse_supported']+=int(supported)
                z['reuse_correct']+=int(ok)
                z['reuse_registered_opportunities']+=int(registered_before)
                z['reuse_correct_previously_registered']+=int(ok and registered_before)
            else:raise ValueError(act)
            if supported:
                # Ignore two streams citing the same person in the same block when counting transitions.
                if y in last_handle and last_handle[y][0]!=b:
                    z['transitions']+=1
                    z['switches']+=int(last_handle[y][1]!=k)
                if y not in last_handle or last_handle[y][0]!=b:last_handle[y]=(b,k)
            if ok:
                credited.add((b,y));first_correct.setdefault(y,t)
            ever_emitted.add((b,k))
        if details:logs.append(dict(**v,witness=y,witness_type=str(ref['kind'][b,j]),registered_before=registered_before,
                                    correct=bool(ok),birth_label=tag))
    true_pairs=set(zip(*np.nonzero((ref['coverage']>=.20)&ref['uem'][:,None])))
    z['correct_activity']=len(credited)
    z['false_or_unconfirmed_activity']=len(ever_emitted)-len(credited)
    z['emitted_activity']=len(ever_emitted)
    z['reference_activity']=len(true_pairs)
    z['reference_people']=K
    z['discovered_people']=len(first_correct)
    z['detected_people']=len(first_detect)
    z['audio_seconds']=int(ref['uem'].sum())
    if mono is not None:
        z['baseline_correct']=len(mono['credited'])
        z['retained']=len(credited&mono['credited'])
        z['damaged']=len(mono['credited']-credited)
        z['recovered']=len(credited-mono['credited'])
        z['missed_by_baseline']=len(true_pairs-mono['credited'])
    people=[]
    for y,t0 in enumerate(times):
        arrival_overlap=bool(ref['initial_overlap'][y])
        detect=max(0.,first_detect[y]-t0) if y in first_detect else None
        delay=max(0.,first_correct[y]-t0) if y in first_correct else None
        baseline=mono['first'].get(y) if mono is not None else None
        missed=mono is not None and (baseline is None or baseline-t0>30)
        row=dict(person=y,first_ref=float(t0),overlap_on_arrival=arrival_overlap,baseline_missed30=missed,
                 detection_delay=detect,first_correct_delay=delay,remaining_s=n-t0)
        people.append(row)
        for deadline in CONFIG['confirmation_deadlines_s']:
            # Count only reference people with full follow-up. Nonregistrations count as failures.
            if n-t0>=deadline:
                z[f'eligible{deadline}']+=1
                good=delay is not None and delay<=deadline
                z[f'within{deadline}']+=int(good)
                if deadline==30:
                    z['restricted_delay30_sum']+=min(delay if delay is not None else deadline,deadline)
                    z['overlooked30']+=int(missed)
                    z['rescued30']+=int(missed and good)
                    z['overlap_arrivals']+=int(arrival_overlap)
                    z['overlap_within30']+=int(arrival_overlap and good)
    return dict(metrics=z,people=people,credited=credited,first=first_correct,logs=logs,births=births)


def rates(z):
    def frac(key,den):
        n=z.get(den,0)
        return z.get(key,0)/n if n else 0.
    return dict(first_id_accuracy=frac('birth_correct','new'),
                false_new_per_hour=3600*(z.get('birth_duplicate',0)+z.get('birth_silence',0))/max(1,z['audio_seconds']),
                unresolved_new_fraction=frac('birth_unresolved','new'),
                false_or_unconfirmed_per_hour=3600*(z.get('new',0)-z.get('birth_correct',0))/max(1,z['audio_seconds']),
                reuse_accuracy=frac('reuse_correct','reuse'),reuse_prebound_accuracy=frac('reuse_correct_previously_registered','reuse_registered_opportunities'),
                speaker_recall=frac('discovered_people','reference_people'),candidate_recall=frac('detected_people','reference_people'),
                recall5=frac('within5','eligible5'),recall15=frac('within15','eligible15'),
                recall30=frac('within30','eligible30'),recall60=frac('within60','eligible60'),
                restricted_delay30=frac('restricted_delay30_sum','eligible30'),abstention=frac('deferred','queries'),
                switch_rate=frac('switches','transitions'),retained_activity=frac('retained','baseline_correct'),
                recovered_activity=frac('recovered','missed_by_baseline'),
                overlooked30_recall=frac('rescued30','overlooked30'),overlap_arrival_recall30=frac('overlap_within30','overlap_arrivals'),
                correct_activity_recall=frac('correct_activity','reference_activity'),
                correct_activity_precision=frac('correct_activity','emitted_activity'))
