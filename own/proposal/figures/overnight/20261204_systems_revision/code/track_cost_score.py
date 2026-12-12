from shared import *
import numpy as np,pandas as pd
from statistics_revision import fold
def run():
    design=readj(RES/'sparse_track_design.json')
    files=sorted((RES/'track_cost').glob('*.csv'));assert len(files)==34
    t=pd.concat([pd.read_csv(f) for f in files]);assert len(t)==5*3324
    bind=pd.read_csv(DATA/'sparse_track_decisions.csv.gz',dtype={'threshold':str});seg=pd.read_csv(DATA/'segment_values.csv').query("protocol=='detected'")
    gate=pd.read_csv(DATA/'gate_decisions.csv').query("protocol=='detected'")
    seg['segment']=seg.segment.astype(int);gate['segment']=gate.segment.astype(int)
    for m,g in t.groupby('method'):
        if m in ('all_singletons','dev_stopping'):
            k='always' if m=='all_singletons' else design['chosen']
            h=g.merge(bind[bind.threshold==k],on=['meeting_id','segment'],validate='one_to_one')
            assert len(h)==3324 and h.prediction_x.eq(h.prediction_y).all() and h.voice.eq(h.called).all()
        else:
            h=g.merge(seg,on=['meeting_id','segment'],validate='one_to_one',suffixes=('','_ref'))
            if m=='single_gate':
                h=h.merge(gate[['meeting_id','segment','called']],on=['meeting_id','segment'],validate='one_to_one');p=np.where(h.called,h.fusion,h.voice_ref)
            elif m=='duration':p=np.where(h.duration<=readj(src(14)/'endpoint_config.json')['duration_threshold'],h.spatial,h.voice_ref)
            else:p=h.spatial
            assert h.prediction.eq(p).all(),m
    rows=[];base=t[t.method=='single_gate'].set_index(['meeting_id','segment'])
    for m,g in t.groupby('method'):
        b=base.reindex(pd.MultiIndex.from_frame(g[['meeting_id','segment']]))
        row=dict(method=m,n=len(g),meetings=g.meeting_id.nunique(),voice=int(g.voice.sum()),spatial=int(g.space.sum()))
        for s in ['wall_ms','cpu_ms']:
            row[s],row[s+'_lo'],row[s+'_hi']=fold(g,g[s],1,scale=1)
            row[s+'_saved_pct'],row[s+'_saved_pct_lo'],row[s+'_saved_pct_hi']=fold(g,b[s].to_numpy()-g[s],b[s].to_numpy())
        rows.append(row)
    pd.DataFrame(rows).to_csv(RES/'track_cost_rates.csv',index=False)
if __name__=='__main__':run()
