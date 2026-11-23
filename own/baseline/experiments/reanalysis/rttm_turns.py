"""Preserve the organizer's meeting assignment and time-constrained alignment at turn level."""
from collections import Counter
from pathlib import Path
import meeteval
import pandas as pd
from meeteval.wer.wer.time_constrained import align

from evaluation.io import digest,read_jsonl
from experiments.mca_rttm_error_audit import NORMALIZE,df_to_seglst
from experiments.reanalysis.census import OUT,METRICS,read
from experiments.reanalysis.observations import MANIFEST


def main():
    sessions={s['session']:s for s in read_jsonl(MANIFEST) if s['dataset']=='notsofar'}
    turns=[];unassigned=[]
    for sid in read(METRICS/'paper_qualification/mca/cohort.json')['order']:
        s=sessions[sid];folder=METRICS/'baseline_qualification/mca_spatial_repair'/sid/'rttm_asr'
        cfg=read(folder/'protocol.json');tag=sid+'_'+cfg['recording']
        ann=Path(s['utterances'][0]['annotation_source'])
        orig=pd.DataFrame(read(ann));orig['session_id']=tag
        index={(v['speaker'],round(v['start'],6),round(v['end'],6),v['text']):v for v in s['utterances']}
        assert len(index)==len(s['utterances'])
        ref=df_to_seglst(orig).map(lambda r:dict(r,utterance_id=index[r['speaker'],round(float(r['start_time']),6),
                      round(float(r['end_time']),6),r['words']]['utterance_id'],words=NORMALIZE(r['words'])))
        for stage in ['raw','separated']:
            src=folder/stage/'words.jsonl';score=read(folder/stage/'scored.json')
            assert digest(src)==score['words'] and digest(ann)==score['reference']
            hyp=meeteval.io.SegLST([dict(r,words=NORMALIZE(r['words'])) for r in read_jsonl(src)])
            official=meeteval.wer.tcpwer(reference=ref,hypothesis=hyp,collar=5)[tag]
            owners={r['utterance_id']:dict(dataset='notsofar',session=sid,recording=cfg['recording'],utterance_id=r['utterance_id'],
                   ground_truth_speaker=r['speaker'],start=r['start_time'],end=r['end_time'],reference=r['words'],
                   hypothesis=[],predicted_speaker=None,stage=stage,I=0,D=0,S=0,correct=0,source=str(src)) for r in ref}
            totals=Counter()
            for speaker,track in official.assignment:
                tokens=list(align(ref.filter(lambda x:x['speaker']==speaker),hyp.filter(lambda x:x['speaker']==track),
                                  collar=5,style='seglst'))
                before=None;nxt=None
                ahead=[]
                for a,_ in reversed(tokens):
                    if a is not None:nxt=a['utterance_id']
                    ahead.append(nxt)
                for (a,b),following in zip(tokens,reversed(ahead)):
                    if a is not None:before=a['utterance_id']
                    uid=a['utterance_id'] if a is not None else following or before
                    kind='I' if a is None else 'D' if b is None else 'correct' if a['words']==b['words'] else 'S'
                    totals[kind]+=1
                    if uid is None:
                        unassigned.append(dict(session=sid,stage=stage,slot=track,word=b['words'],source=str(src)))
                    else:
                        v=owners[uid];v[kind]+=1;v['predicted_speaker']=track
                        if b is not None:v['hypothesis'].append(b['words'])
            assert (totals['I'],totals['D'],totals['S'])==(score['insertions'],score['deletions'],score['substitutions'])
            for v in owners.values():
                v['hypothesis']=' '.join(v['hypothesis'])
                v['words']=len(v['reference'].split())
                v['edits']=v['I']+v['D']+v['S']
                assert v['words']==v['correct']+v['D']+v['S']
                turns.append(v)
    df=pd.DataFrame(turns)
    key=['session','utterance_id']
    raw=df.query("stage=='raw'")[key+['edits','hypothesis']].rename(columns={'edits':'before_edits','hypothesis':'before_hypothesis'})
    df=df.merge(raw,on=key,validate='many_to_one')
    df['recovery_success']=df.before_edits.gt(0)&df.edits.eq(0)&df.words.gt(0)
    df['damage']=df.before_edits.eq(0)&df.edits.gt(0)&df.words.gt(0)
    df['false_recovery']=df.before_edits.gt(0)&df.edits.gt(0)&df.hypothesis.ne(df.before_hypothesis)&df.words.gt(0)
    df.to_csv(OUT/'mca_rttm_turns.csv.gz',index=False)
    pd.DataFrame(unassigned,columns=['session','stage','slot','word','source']).to_csv(OUT/'mca_rttm_unmatched.csv',index=False)


if __name__=='__main__':
    main()
