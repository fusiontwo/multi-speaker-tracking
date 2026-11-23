"""Whole-recording identity assignment and native word/duplication diagnostics."""
from collections import Counter
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import linear_sum_assignment

from evaluation.io import read_jsonl
from experiments.reanalysis.census import OUT,read,mask,intervals,ns
from experiments.reanalysis.observations import ARC,MANIFEST


def global_assignment(s,pred):
    ref=intervals(s['utterances']);hyp=intervals(pred);uem=[(ns(a),ns(b),'use') for a,b in s['uem']]
    ticks=np.unique([t for a,b,_ in ref+hyp+uem for t in (a,b)])
    rs,r=mask(ref,ticks);hs,h=mask(hyp,ticks);_,score=mask(uem,ticks)
    dt=np.diff(ticks)*score[:,0]
    joint=(r*dt[:,None]).T@h.astype(np.int64)
    rows,cols=linear_sum_assignment(joint,maximize=True)
    return {rs[i]:hs[j] for i,j in zip(rows,cols) if joint[i,j]>0},ticks,hs,h


def coverage(ticks,active,lo,hi):
    overlap=np.minimum(ticks[1:],ns(hi))-np.maximum(ticks[:-1],ns(lo))
    return float(overlap.clip(min=0)@active)/float(ns(hi)-ns(lo))


def main():
    ss={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    turns=pd.read_csv(OUT/'matched_turns.csv.gz',dtype={'slot':str})
    rows=[];diag=[]
    for i in range(36):
        clip=read(OUT/'matched'/f'{i:02}_spatial.json')
        m=read(OUT/'matched'/f'{i:02}_mca.json')
        ds=clip['dataset'];sid=clip['session'];s=ss[ds,sid]
        src=ARC/'arraydps/meetings'/f'case_{i:02}'/'score.json'
        actions=dict(**clip['actions'],**m['actions'],arraydps=read(src)['scores']['oracle'])
        for action,p in actions.items():
            sc=p['score']
            hypotheses={k:v.split() for k,v in p['hyp'].items()}
            grams=[Counter(zip(w,w[1:],w[2:])) for w in hypotheses.values()]
            cross=sum(sum((left&right).values()) for j,left in enumerate(grams) for right in grams[j+1:])
            diag.append(dict(case=i,dataset=ds,action=action,words=sc['length'],I=sc['insertions'],D=sc['deletions'],S=sc['substitutions'],
                      extra_hyp_slots=sc['falarm_speaker'],missing_hyp_slots=sc['missed_speaker'],emitted=len(hypotheses),
                      within_stream_repeated_trigram=sum(sum(n-1 for n in v.values()) for v in grams),
                      cross_stream_identical_trigram=cross))
        segs=m.get('session_activity')
        if segs is None:
            segs=read(OUT/'native_activity'/(sid+'.json'))['segments']
        ids,ticks,hs,h=global_assignment(s,segs)
        a=clip['start'];b=a+clip['duration']
        for v in turns[(turns['case']==i)&turns.action.eq('mca')].itertuples():
            sp=str(v.ground_truth_speaker);slot=ids.get(sp);lo=max(a,v.start);hi=min(b,v.end)
            cov=coverage(ticks,h[:,hs.index(slot)],lo,hi) if slot is not None else 0.
            same=slot is not None and v.slot==slot
            rows.append(dict(dataset=ds,session=sid,recording=v.recording,case=i,utterance_id=v.utterance_id,start=lo,end=hi,
                      ground_truth_speaker=sp,recording_assigned_slot=slot,crop_assigned_slot=v.slot,same_slot=same,activity_coverage=cov,
                      temporal_capture=cov>=.5,prior_diarization_miss=v.utterance_miss,prior_word_errors=v.before_edits,
                      crop_word_errors=v.edits,lexical_recovery=v.recovery_success,id_confirmed_lexical_recovery=v.recovery_success and same and cov>=.5))
    pd.DataFrame(rows).to_csv(OUT/'mca_fixed_identity.csv',index=False)
    pd.DataFrame(diag).to_csv(OUT/'word_diagnostics.csv',index=False)


if __name__=='__main__':
    main()
