"""Dataset exposure, paired per-speaker subset sensitivity and verified artifact counts."""
import json
import subprocess
from pathlib import Path
import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl
from experiments.reanalysis.census import OUT,read


def main():
    census=pd.read_csv(OUT/'concurrency.csv.gz')
    census['UEM_s']=census.end-census.start
    census['overlap_s']=census.UEM_s*census.concurrency.ge(2)
    v=census.groupby(['dataset','split']).agg(UEM_s=('UEM_s','sum'),overlap_s=('overlap_s','sum'),peak=('concurrency','max')).reset_index()
    v['overlap_ratio']=v.overlap_s/v.UEM_s
    v.to_csv(OUT/'dataset_overlap.csv',index=False)
    d=pd.DataFrame(read_jsonl('results/failure_analysis/spatial_channel_utterances.jsonl')).query("split=='test'").copy()
    d['net']=d.recovery_success.astype(int)-d.damaged_previous_activity.astype(int)
    s=d.groupby(['session','ground_truth_speaker','action'],as_index=False).agg(eligible=('initial_miss','sum'),
           gain=('recovery_success','sum'),damage=('damaged_previous_activity','sum'),net=('net','sum'),turns=('utterance_id','size'))
    s.to_csv(OUT/'channel_speakers.csv',index=False)
    v=pd.read_csv(OUT/'mca_rttm_turns.csv.gz')
    g=v[v.words.gt(0)].groupby('stage')[['words','I','D','S','recovery_success','damage','false_recovery']].sum()
    g.to_csv(OUT/'mca_rttm_transitions.csv')
    check=read(OUT/'validation/real_rescores.json')['mca']
    extra=pd.read_csv(OUT/'mca_rttm_unmatched.csv')
    for k in g.index:
        rows=[r for r in check if r['stage']==k]
        assert g.loc[k,'words']==sum(r['words'] for r in rows)
        assert v[v.stage.eq(k)].I.sum()+extra.stage.eq(k).sum()==sum(r['edits']['insertions'] for r in rows)
    base='41b77abb9';archive='9d803d44c'
    names=subprocess.check_output(['git','diff','--relative','--name-only',base,archive,'--','.'],text=True).splitlines()
    removed=[p for p in names if not p.startswith('results/')]
    preserved=[p for p in names if p.startswith('results/')]
    prefix=subprocess.check_output(['git','rev-parse','--show-prefix'],text=True).strip()
    assert all(not Path(p).exists() for p in removed)
    assert len(preserved)==90 and len(removed)==23
    for p in preserved:
        assert subprocess.check_output(['git','rev-parse',archive+':'+prefix+p],text=True).strip()==subprocess.check_output(['git','hash-object',p],text=True).strip()
    asset=dict(base=base,preserved_commit=archive,removed_files=removed,recoverable_outputs=preserved,
               active_dependency_scan='No baseline caller of experiments.scope, configs/scope or scripts/scope_feasibility.sh in the active Python/config/shell import scan.',
               scheduler_check='No SCOPE entrypoint in inspected user crontab or installed user/system unit definitions. Existing multispeaker-baselines.service invokes shared scripts.serial_experiments and was inactive.')
    (OUT/'cleanup.json').write_text(json.dumps(asset,indent=2)+'\n')


if __name__=='__main__':
    main()
