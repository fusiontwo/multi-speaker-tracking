"""Exact activity gains/damage under a fixed session speaker assignment.

These are speaker-time diagnostics, not lexical recovery or acoustic fidelity.
Same-speaker overlapping intervals are merged before counting. Reference silence,
wrong identity during speech and unassigned IDs are explicitly separated.
"""
from .intervals import by_speaker, merge, duration, intersect, subtract


def identity_activity_ledger(reference, before, after, uem, mapping):
    ref=by_speaker(reference,uem)
    old=by_speaker(before,uem)
    new=by_speaker(after,uem)
    if len(set(mapping.values())) != len(mapping) or not set(mapping.values()) <= set(ref):
        raise ValueError('Injective hypothesis-to-reference session mapping required')
    union_ref=merge([iv for intervals in ref.values() for iv in intervals])
    mapped_old={s:[] for s in ref};mapped_new={s:[] for s in ref}
    for h,r in mapping.items():
        mapped_old[r]=old.get(h,[])
        mapped_new[r]=new.get(h,[])
    speakers=[]
    for speaker, intervals in ref.items():
        a=intersect(intervals,mapped_old[speaker]);b=intersect(intervals,mapped_new[speaker])
        gained=duration(subtract(b,a));lost=duration(subtract(a,b))
        da,db=duration(a),duration(b)
        assert abs((db-da)-(gained-lost))<1e-7
        speakers.append(dict(speaker=speaker,reference_seconds=duration(intervals),
            before_correct_seconds=da,after_correct_seconds=db,
            gained_correct_seconds=gained,lost_correct_seconds=lost,
            before_exact_miss=da==0,after_exact_miss=db==0))
    totals={}
    for name,hyp in [('before',old),('after',new)]:
        silence=wrong=unassigned=correct=0.
        for h,intervals in hyp.items():
            silence+=duration(subtract(intervals,union_ref))
            during_speech=duration(intersect(intervals,union_ref))
            match=duration(intersect(intervals,ref[mapping[h]])) if h in mapping else 0.
            correct+=match
            if h in mapping:wrong+=during_speech-match
            else:unassigned+=during_speech
        total=sum(duration(v) for v in hyp.values())
        assert abs(total-silence-wrong-unassigned-correct)<1e-7
        totals[name]=dict(predicted_speaker_seconds=total,correct_identity_seconds=correct,
            predicted_during_reference_silence_seconds=silence,
            wrong_mapped_identity_during_reference_speech_seconds=wrong,
            unassigned_identity_during_reference_speech_seconds=unassigned)
    return dict(speakers=speakers,stages=totals,
        gained_correct_seconds=sum(s['gained_correct_seconds'] for s in speakers),
        lost_correct_seconds=sum(s['lost_correct_seconds'] for s in speakers))
