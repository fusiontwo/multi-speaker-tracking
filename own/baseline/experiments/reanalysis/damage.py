"""Sensitivity to reference-external insertions and acoustic leakage on annotated solo speech."""
import numpy as np
import pandas as pd

from evaluation.io import read_jsonl,digest
from experiments.reanalysis.census import OUT,METRICS,read


def main():
    u=pd.read_csv(OUT/'unassigned_insertions.csv')
    extra=u.groupby(['case','action']).I.sum().rename('extra_words')
    p=pd.read_csv(OUT/'matched_turns.csv.gz').join(extra,on=['case','action'])
    p['extra_words']=p.extra_words.fillna(0).astype(int)
    strict=p.edits.eq(0)&p.extra_words.eq(0)
    p['strict_gain']=p.before_edits.gt(0)&strict
    p['strict_damage']=p.before_edits.eq(0)&~strict
    ids=pd.read_csv(OUT/'mca_fixed_identity.csv')
    p=p.merge(ids[['case','utterance_id','id_confirmed_lexical_recovery']],on=['case','utterance_id'],validate='many_to_one')
    p['strict_identity_gain']=np.where(p.action.eq('mca'),p.strict_gain&p.id_confirmed_lexical_recovery,np.nan)
    p.groupby(['dataset','action']).agg(turns=('utterance_id','size'),gain=('recovery_success','sum'),damage=('damage','sum'),
                 gain_clean_extra=('strict_gain','sum'),damage_clean_extra=('strict_damage','sum'),
                 id_and_no_extra_gain=('strict_identity_gain',lambda v:v.sum(min_count=1))).to_csv(OUT/'stricter_recovery.csv')
    rows=[]
    for sid in read(METRICS/'paper_qualification/mca/cohort.json')['order']:
        loc=METRICS/'baseline_qualification/mca_spatial_repair'/sid/'rttm_asr'
        f=loc/'solo_leakage.jsonl';meta=read(loc/'error_audit.json')
        assert digest(f)==meta['solo_audio_leakage']['ledger']
        for row in read_jsonl(f):
            rows.append(dict(row,session=sid,source=str(f)))
    d=pd.DataFrame(rows)
    d.to_csv(OUT/'mca_solo_leakage.csv.gz',index=False)


if __name__=='__main__':
    main()
