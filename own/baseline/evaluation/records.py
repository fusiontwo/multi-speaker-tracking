from bisect import bisect_right, bisect_left
from .intervals import by_speaker, activity_segments, duration, intersect,merge

def overlapping_pieces(pieces, starts, ends, intervals):
    """Yield duration and activity for intersections with ordered, disjoint UEM spans."""
    for lo, hi in intervals:
        left = bisect_right(ends, lo)
        right = bisect_left(starts, hi)
        for a, b, active in pieces[left:right]:
            yield min(b, hi) - max(a, lo), active


def ground_truth_records(session):
    if not session.get('uem'):return []
    sp=by_speaker(session['utterances'],session['uem']);seg=activity_segments(sp,session['uem']);out=[];last={}
    starts=[a for a,_,_ in seg]; ends=[b for _,b,_ in seg]
    totals={s:duration(v) for s,v in sp.items()}
    for u in sorted(session['utterances'],key=lambda u:(u['start'],u['end'],u['speaker'])):
        s=u['speaker'];iv=intersect([[u['start'],u['end']]],session['uem']);dur=duration(iv)
        if not dur:continue
        ov=0.;con=0;hist={}
        for dt,active in overlapping_pieces(seg,starts,ends,iv):
            if dt:
                n=len(active);con=max(con,n);hist[n]=hist.get(n,0)+dt
                if n>1:ov+=dt
        first=s not in last
        out.append(dict(dataset=session['dataset'],session=session['session'],recording=None,split=session['split'],
            leakage_group=session['leakage_group'],ground_truth_speaker=s,utterance_id=u['utterance_id'],
            start=u['start'],end=u['end'],duration=u['duration'],scored_duration=dur,
            speaker_total_speaking_duration=totals[s],total_speaker_count=len(sp),
            concurrent_speaker_count=con,concurrent_duration=hist,overlap_duration=ov,overlap_ratio=ov/dur,
            first_appearance=first,reappearance_gap=None if first else max(0,u['start']-last[s]),
            spatial_metadata=None,baseline_prediction=None,speaker_level_miss=None,utterance_level_miss=None,
            overlap_induced_miss=None,speaker_confusion=None,asr_error=None,recovery_action=None,
            channel_subset=None,recovery_success=None,false_recovery=None,compute_cost=None,runtime=None,
            annotation_kind=u.get('annotation_kind','lexical'),prediction_status='not_run'))
        last[s]=max(last.get(s,0),u['end'])
    return out

def attach_prediction(session,recording,baseline,hypothesis,metrics,miss_recall_threshold=.05):
    """Session-global mapping; utterance miss uses mapped activity recall < 0.05.

    Exact-zero speaker miss and the paper's <5% criterion are kept separately.
    Confusion is attribution loss where enough hypothesis streams are active;
    overlap-induced miss requires reference concurrency > hypothesis concurrency.
    """
    records=ground_truth_records(session);uem=metrics['scored_uem'];r=by_speaker(session['utterances'],uem);h=by_speaker(hypothesis,uem)
    mapping=metrics['mapping'];mapped={speaker:[] for speaker in r}
    for hs,rs in mapping.items():mapped[rs].extend(h.get(hs,[]))
    combined={'r:'+k:v for k,v in r.items()}|{'h:'+k:v for k,v in h.items()};pieces=activity_segments(combined,uem)
    starts=[a for a,_,_ in pieces]; ends=[b for _,b,_ in pieces]
    speaker_totals={s:(duration(v),duration(intersect(v,mapped.get(s,[])))) for s,v in r.items()}
    for row in records:
        s=row['ground_truth_speaker'];iv=intersect([[row['start'],row['end']]],uem);den=duration(iv)
        if not den:row['prediction_status']='excluded_by_scoring';continue
        coverage=duration(intersect(iv,mapped.get(s,[])));spden,spcov=speaker_totals[s]
        conf=ovmiss=0.
        for dt,active in overlapping_pieces(pieces,starts,ends,iv):
            rs={x[2:] for x in active if x.startswith('r:')};hs={x[2:] for x in active if x.startswith('h:')}
            if dt and s in rs and s not in {mapping.get(x) for x in hs}:
                if len(rs)>1 and len(hs)<len(rs):ovmiss+=dt
                if len(hs)>=len(rs):conf+=dt
        row.update(recording=recording,baseline_prediction=baseline,prediction_status='scored',
            mapped_activity_recall=coverage/den,speaker_recall=spcov/spden if spden else None,
            speaker_level_miss=spcov==0,paper_missed_speaker=spcov/spden<.05 if spden else None,
            utterance_level_miss=coverage/den<miss_recall_threshold,overlap_induced_miss=ovmiss>0,
            overlap_miss_seconds=ovmiss,speaker_confusion=conf>0,confusion_seconds=conf)
    return records
