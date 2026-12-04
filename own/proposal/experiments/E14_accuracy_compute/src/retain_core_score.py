"""Score identical gate decisions and distinguish a suffix-only policy from core-history retention."""
from study import *
dst=out(14)
if not (dst/'retained_core_ready.json').exists():
    raise SystemExit(0)
z=pd.concat([pd.read_csv(f) for f in (dst/'retained_core_traces').glob('*.csv')],ignore_index=True)
gold=aligned().query("split=='eval_set'")
z=z.merge(gold[KEY+['speaker','duration']],on=KEY,validate='one_to_one')
assert len(z)==616 and z.trigger.sum()==394
for policy in ['suffix_only','retained4','matched_buffer']:
    z.loc[~z.trigger,policy]=z.loc[~z.trigger,'fixed4']
    assert z[policy].notna().all()
previous=pd.read_csv(dst/'causal_policy_predictions.csv')
for old,new in [('buffered','matched_buffer'),('unbuffered','suffix_only')]:
    joined=z.merge(previous[previous.policy.eq(old)][KEY+['prediction']],on=KEY,validate='one_to_one')
    assert joined[new].eq(joined.prediction).all()
rows=[]
for before,after in [('suffix_only','retained4'),('retained4','matched_buffer'),('fixed6','retained4'),('fixed6','matched_buffer')]:
    a=z[before].ne(z.speaker);b=z[after].ne(z.speaker)
    gain,low,high=cluster(z,a.astype(int)-b.astype(int),np.ones(len(z)))
    rows.append(dict(baseline=before,policy=after,n=len(z),triggered=z.trigger.sum(),meetings=z.meeting_id.nunique(),
                     before_errors=a.sum(),after_errors=b.sum(),recovered=(a&~b).sum(),introduced=(~a&b).sum(),
                     net_pp=gain,low=low,high=high))
csv(pd.DataFrame(rows),dst/'retained_core_contrasts.csv')
use=z[z.trigger]
csv(pd.DataFrame([dict(policy=v,n=len(use),mean_cpu_ms=use[v+'_cpu_ms'].mean(),mean_wall_ms=use[v+'_wall_ms'].mean(),
                       preactivation_extra_frame_pairs=(15*(use[v+'_extra_frames']-use.retained4_extra_frames)).sum())
                  for v in ['retained4','matched_buffer']]),dst/'retained_core_conditional_cost.csv')
