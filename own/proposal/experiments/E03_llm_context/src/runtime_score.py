"""Separate actual rerun agreement from accuracy, with independent fixed-ID scoring."""
import sqlite3
from study import *
dst=out(3)
dbfile=dst/'runtime_audit.sqlite'
truth=aligned().set_index(KEY)
main=pd.read_csv(dst/'predictions.csv',keep_default_na=False)
rows=[]
for (model,split),g in main[main.condition.eq('base10')].groupby(['model','split']):
    archive=g[model];changed=archive.ne(g.prediction);before=archive.ne(g.speaker);after=g.prediction.ne(g.speaker)|g.status.ne('ok')
    pp,lo,hi=cluster(g,after.astype(int)-before.astype(int),np.ones(len(g)))
    rows.append(dict(model=model,split=split,n=len(g),meetings=g.meeting_id.nunique(),changes=changed.sum(),agreement=1-changed.mean(),
                     old_errors=before.sum(),fresh_errors=after.sum(),from_correct=(~before&after).sum(),to_correct=(before&~after).sum(),delta_pp=pp,low=lo,high=hi))
csv(pd.DataFrame(rows),dst/'baseline_rerun_agreement.csv')
if not dbfile.exists():raise SystemExit(0)
with sqlite3.connect('file:'+str(dbfile)+'?mode=ro',uri=True) as db:
    t=pd.DataFrame([dict(variant=v,mode=mode,meeting_id=m,utterance_id=u,**json.loads(data)) for v,mode,m,u,data in db.execute('select * from audit')])
if t.empty:raise SystemExit(0)
t=t.merge(truth[['speaker']].reset_index(),on=KEY,validate='many_to_one')
csv(t,dst/'runtime_replay_records.csv')
groups=[]
for (v,mode),g in t.groupby(['variant','mode']):
    groups.append(dict(variant=v,mode=mode,n=len(g),meetings=g.meeting_id.nunique(),archive_agree=(g.prediction==g.archive_prediction).sum(),errors=(g.prediction!=g.speaker).sum(),archive_errors=(g.archive_prediction!=g.speaker).sum()))
csv(pd.DataFrame(groups),dst/'runtime_environment_agreement.csv')
compar=[]
for first,second in [(('original_8t_1k','predecessor'),('two_threads_1k','predecessor')),
                     (('two_threads_1k','predecessor'),('two_threads_16k','predecessor')),
                     (('two_threads_16k','predecessor'),('two_threads_16k','predecessor_probabilities')),
                     *(( (v,'predecessor'),(v,'uncached')) for v in t.variant.unique())]:
    a=t[t.variant.eq(first[0])&t['mode'].eq(first[1])].set_index(KEY)
    b=t[t.variant.eq(second[0])&t['mode'].eq(second[1])].set_index(KEY)
    ix=a.index.intersection(b.index)
    compar.append(dict(a='/'.join(first),b='/'.join(second),n=len(ix),changed=a.loc[ix,'prediction'].ne(b.loc[ix,'prediction']).sum()))
csv(pd.DataFrame(compar),dst/'runtime_factor_contrasts.csv')
