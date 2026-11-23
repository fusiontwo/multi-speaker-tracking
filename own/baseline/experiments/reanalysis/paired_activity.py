"""Beyond DER versus the actual estimated-enrollment NSD front end on the same recordings."""
import pandas as pd
from evaluation.io import read_jsonl
from experiments.reanalysis.census import OUT,read,evaluate
from experiments.reanalysis.observations import MANIFEST,interval


def main():
    ss={(s['dataset'],s['session']):s for s in read_jsonl(MANIFEST)}
    scores=[];speakers=[];turns=[]
    for i in range(36):
        path=OUT/'matched'/f'{i:02}_mca.json'
        m=read(path);sid=m['session'];rec=m['recording'];ds=m['dataset']
        if 'session_activity' in m:
            segments=m['session_activity']
        else:
            path=OUT/'native_activity'/(sid+'.json');segments=read(path)['segments']
        seal=dict(elapsed_s=m['full_meeting_seconds'],recording=rec)
        r,sp,ut,_=evaluate(ss[ds,sid],segments,seal,path,len(m['streams']),.5,m['model'],model_name='MC branch NSD with SC enrollment')
        r['count_definition']='SC enrollment roster';scores.append(r);speakers.extend(sp);turns.extend(ut)
    pd.DataFrame(scores).rename(columns={'first_stop':'enrolled'}).to_csv(OUT/'mca_activity_recordings.csv',index=False)
    pd.DataFrame(speakers).to_csv(OUT/'mca_activity_speakers.csv',index=False)
    new=pd.DataFrame(turns).rename(columns={'first_stop':'enrolled'})
    base=pd.read_csv(OUT/'utterances.csv.gz')
    v=new.merge(base[['dataset','session','recording','utterance_id','utterance_miss','prediction']],on=['dataset','session','recording','utterance_id'],
                suffixes=('','_beyond'),validate='one_to_one')
    assert len(v)==len(new)
    v.to_csv(OUT/'paired_activity_turns.csv.gz',index=False)
    rows=[]
    for ds,d in v.groupby('dataset'):
        for name,factor in [('all',['all']*len(d)),('speaker_total_s',pd.cut(d.speaker_total_duration,[0,30,60,120,1e6])),
                             ('reappearance',pd.cut(d.gap,[-1,30,1e6],right=False)),('overlap',pd.cut(d.overlap_ratio.clip(0,1),[-.01,0,.25,.75,1]))]:
            for k,g in d.assign(bin=factor).groupby('bin',observed=True):
                for metric in ['utterance_miss','utterance_miss_beyond','both','only_mca','only_beyond']:
                    g=g.assign(both=g.utterance_miss & g.utterance_miss_beyond,only_mca=g.utterance_miss & ~g.utterance_miss_beyond,
                               only_beyond=~g.utterance_miss & g.utterance_miss_beyond)
                    rows.append(dict(dataset=ds,condition=name,level=str(k),metric=metric,**interval(g,metric)))
    pd.DataFrame(rows).to_csv(OUT/'paired_activity_summary.csv',index=False)


if __name__=='__main__':
    main()
