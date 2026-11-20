"""Exact cp/tcpWER for fragmented diarization outputs exceeding 20 labels.

MeetEval 0.4.3 limits the public cpWER entrypoint to 20 labels as an input
sanity check. This adapter keeps its preprocessing, edit distances and
Hungarian assignment, including every false speaker and every word. It sums
assigned pairs directly so more than 52 unmatched speakers do not exhaust
the library's alphabetic fallback labels. No ORC/MIMO search is changed.
"""
import dataclasses

def extended_cp_score(reference,hypothesis,collar=None):
    from meeteval.io.seglst import SegLST,asseglst
    from meeteval.wer.preprocess import preprocess
    from meeteval.wer.wer.cp import CPErrorRate,_minimum_permutation_assignment
    from meeteval.wer.wer.error_rate import ErrorRate
    if collar is None:
        from meeteval.wer.wer.siso import _siso_error_rate
        from meeteval.wer.matching.cy_levenshtein import levenshtein_distance
        ref,hyp,ro,ho=preprocess(asseglst(reference),asseglst(hypothesis),
            keep_keys=('speaker','words'),remove_empty_segments=False,
            reference_sort='segment_if_available',hypothesis_sort='segment_if_available',segment_representation='segment')
        ref={k:[w for words in v.T['words'] for w in words] for k,v in ref.groupby('speaker').items()}
        hyp={k:[w for words in v.T['words'] for w in words] for k,v in hyp.groupby('speaker').items()}
        distance_fn=levenshtein_distance;score_fn=_siso_error_rate;missing=[]
    else:
        from meeteval.wer.wer.time_constrained import time_constrained_siso_levenshtein_distance,_time_constrained_siso_error_rate
        ref,hyp,ro,ho=preprocess(asseglst(reference),asseglst(hypothesis),
            keep_keys=('start_time','end_time','words','speaker'),remove_empty_segments=False,
            reference_sort='segment',hypothesis_sort='segment',collar=collar,
            reference_pseudo_word_level_timing='character_based',hypothesis_pseudo_word_level_timing='character_based_points',
            segment_representation='word')
        ref=ref.groupby('speaker');hyp=hyp.groupby('speaker')
        distance_fn=time_constrained_siso_levenshtein_distance;score_fn=_time_constrained_siso_error_rate;missing=SegLST([])
    if max(len(ref),len(hyp))>2048:raise RuntimeError('More than 2048 speaker labels: retain hypotheses and inspect before expensive scoring')
    assignment,distance,_=_minimum_permutation_assignment(ref,hyp,distance_fn,missing)
    er=sum((score_fn(ref.get(r,missing),hyp.get(h,missing)) for r,h in assignment),start=ErrorRate.zero())
    if distance!=er.errors:raise AssertionError('Assignment and aligned edit counts disagree')
    return CPErrorRate(er.errors,er.length,insertions=er.insertions,deletions=er.deletions,substitutions=er.substitutions,
        missed_speaker=max(0,len(ref)-len(hyp)),falarm_speaker=max(0,len(hyp)-len(ref)),scored_speaker=len(ref),
        assignment=assignment,reference_self_overlap=ro,hypothesis_self_overlap=ho)

def cp_and_tcp(reference,hypothesis):
    import meeteval
    count=max(len({r['speaker'] for r in reference}),len({r['speaker'] for r in hypothesis}))
    if count>20:
        return extended_cp_score(reference,hypothesis),extended_cp_score(reference,hypothesis,collar=5)
    return meeteval.wer.cp_word_error_rate(reference,hypothesis),meeteval.wer.time_constrained_minimum_permutation_word_error_rate(reference,hypothesis,collar=5)
