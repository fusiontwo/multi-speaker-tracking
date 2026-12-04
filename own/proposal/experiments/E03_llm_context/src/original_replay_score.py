"""Score new original-command replays separately from broad-context ablation samples."""
import sqlite3
from study import *
p=out(3)/'original_replay.sqlite'
if not p.is_file():raise SystemExit(0)
with sqlite3.connect('file:'+str(p)+'?mode=ro',uri=True) as db:
    f=pd.read_sql_query('select * from records order by idx',db).rename(columns={'meeting':'meeting_id','id':'utterance_id'})
if f.empty:raise SystemExit(0)
original=read_details('Qwen').reset_index()
f=f.merge(original[KEY+['predicted_speaker','prompt_sha256','prompt_length']],on=KEY,validate='one_to_one').merge(aligned()[KEY+['speaker','split']],on=KEY,validate='one_to_one')
assert f.prompt_hash.eq(f.prompt_sha256).all() and f.tokens.eq(f.prompt_length).all()
f['prediction']=f.response.str.strip();f['changed']=f.prediction.ne(f.predicted_speaker);f['new_error']=f.prediction.ne(f.speaker);f['archive_error']=f.predicted_speaker.ne(f.speaker)
csv(f,out(3)/'original_command_predictions.csv');res=[]
for split,g in [('all',f),*list(f.groupby('split'))]:
    delta,lo,hi=cluster(g,g.new_error.astype(int)-g.archive_error.astype(int),np.ones(len(g)))
    res.append(dict(split=split,n=len(g),meetings=g.meeting_id.nunique(),agreement=1-g.changed.mean(),changed=g.changed.sum(),
                    archived_errors=g.archive_error.sum(),replay_errors=g.new_error.sum(),delta_pp=delta,low=lo,high=hi,
                    restarts=g.start_of_session.sum(),median_seconds=g.elapsed.median()))
csv(pd.DataFrame(res),out(3)/'original_command_agreement.csv')
