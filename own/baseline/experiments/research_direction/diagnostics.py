"""Turn-level sensitivity, frame-to-action cross-tabs, source binding and switch counts."""
from collections import Counter
import hashlib
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import average_precision_score
from .common import AUDIT, MANIFEST, MODEL, OLD, OUT, digest, plan, read, save, sessions


def main():
    blocks=pd.read_csv(OUT/'scored_blocks.csv.gz',keep_default_na=False)
    blocks=blocks[blocks.split=='test']
    # Retrospective ranking comparison at identical review volume, on shared score support.
    candidates=blocks[(blocks.base_k==1)&(blocks.vad>=.6)].copy()
    alt=pd.read_csv(OUT/'residual_blind.csv.gz',usecols=['session','block','rank']).rename(columns={'rank':'residual'})
    candidates=candidates.merge(alt,on=['session','block'],validate='one_to_one').query('residual>=0')
    k=int(candidates.trial.sum())
    rows=[]
    for method in ['rank','residual']:
        order=candidates.sort_values([method,'session','block'],ascending=[False,True,True])
        rows.append(dict(method=method,eligible=len(order),undercount=int(order.missing_count.sum()),reviews=k,
                         hits=int(order.iloc[:k].missing_count.sum()),
                         average_precision=average_precision_score(order.missing_count,order[method])))
    pd.DataFrame(rows).to_csv(OUT/'matched_alerts.csv',index=False)
    sources=sessions(); events=[];switches=Counter(); birth=[]
    tables=pd.read_csv(OUT/'new_tracks.csv',keep_default_na=False)
    for sid,sub in blocks.groupby('session'):
        row=sources[sid]; t=sub.block.to_numpy()+.5
        prior={}
        for u in sorted(row['utterances'],key=lambda u:u['start']):
            sp=u['speaker'];a=u['start'];b=u['end']
            gap=a-prior[sp] if sp in prior else None
            prior[sp]=max(b,prior.get(sp,0))
            if gap is not None and gap<30:continue
            typ='first' if gap is None else 'long'
            q=sub[(t>=a)&(t<min(a+2,b)) & (sub.truth==sp)&(sub.base_k==1)&sub.has_gallery&(sub.vad>=.6)]
            entry=dict(session=sid,turn=u['utterance_id'],event=typ,eligible=bool(len(q)))
            if len(q):
                z=q.iloc[0]
                entry.update({k:int(z[k]) for k in ['keep','acoustic','spatial','fusion','fusion_gated','known']})
            events.append(entry)
        # Return to the same reference in successive *eligible single-speaker runs*.
        # Other speakers may intervene. Compare the first solo grid point with the last previously observed for that person.
        last={};prev=None;prev_block=None
        for z in sub.itertuples():
            if z.ref_k!=1 or z.base_k!=1:
                prev=None;continue
            continuing=prev==z.truth and z.block==prev_block+1
            if not continuing and z.truth in last:
                switches['comparable_returns']+=1
                switches['changed_slot']+=last[z.truth]!=z.base_ref
            prev=z.truth;prev_block=z.block;last[z.truth]=z.base_ref
        for z in tables[tables.session==sid].itertuples():
            q=sub[sub.emit==z.track];first=q.iloc[0]; t0=first.block+.5
            ref=[u for u in row['utterances'] if u['speaker']==z.reference]
            birth.append(dict(session=sid,track=z.track,reference=z.reference,first_block=first.block,
                              correct_at_birth=bool(first.gain),prior_ref_turns=sum(u['end']<=t0 for u in ref),
                              distinct_supported_turns=z.turns,correct_blocks=z.correct_blocks,false_blocks=z.false_blocks))
    pd.DataFrame(events).to_csv(OUT/'return_events.csv',index=False)
    pd.DataFrame(birth).to_csv(OUT/'birth_events.csv',index=False)
    cross=blocks.groupby(['trial','missing_count','gain','damage']).size().rename('blocks').reset_index()
    cross.to_csv(OUT/'detection_actions.csv',index=False)
    regs=[]
    for m in read(AUDIT)['registered']:
        f=Path(m['checkpoint'])
        if f.is_dir():
            h=hashlib.sha256()
            for fi in sorted(p for p in f.rglob('*') if p.is_file()):
                h.update(str(fi.relative_to(f)).encode());h.update(fi.read_bytes())
            check=h.hexdigest()
        else:check=digest(f)
        assert check==m['sha256'] and digest(m['config'])==m['config_sha256']
        regs.append(dict(model=m['model'],sha256=check,checkpoint=str(f),config_sha256=m['config_sha256']))
    files=['paired_activity_turns.csv.gz','mca_activity_speakers.csv','mca_activity_recordings.csv','array_sdr.csv','bearing_sweep.csv',
           'libricss_asr.csv.gz','feature_overlap.csv','matched_summary.csv','complementarity.csv','channel_budget_replay.csv',
           'matched_cost.csv','mca_charged_cost.csv','mca_rttm_transitions.csv']
    save(OUT/'provenance.json',dict(frozen_commit='900789627',checkpoints=regs,manifest=digest(MANIFEST),
          sc_xvector=digest(MODEL/'final.raw'),sources={str(OLD/p):digest(OLD/p) for p in files},
          activity={sid:digest(path) for sid,_,path in plan()},switches=dict(switches)))


if __name__=='__main__':
    main()
