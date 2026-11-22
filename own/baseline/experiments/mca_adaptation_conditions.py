"""Compare pooled and recording-wise outcomes of the complete five-epoch local adaptation."""
import argparse
import json
from pathlib import Path
import tempfile

import numpy as np
import pandas as pd

from evaluation.io import digest,read_jsonl
from experiments.beyond_der_ami_analysis import nist_score
from experiments.figures import plt, save as save_figure
from experiments.notsofar_challenge_diarizers import official_reference
from scripts.serial_experiments import save


def main():
    ap=argparse.ArgumentParser();ap.add_argument('split',choices=['dev','test'])
    split=ap.parse_args().split;base=Path('results/metrics/mca_five_epoch_local_teacher')/split
    src=base/'summary.json';source=json.loads(src.read_text())
    ledger=base/'failure_all/summary.json';turns=json.loads(ledger.read_text())
    rows=[];checks={}
    sessions={s['session']:s for s in read_jsonl('results/manifests/sessions.jsonl') if s['dataset']=='libricss' and s['split']==split}
    for p in sorted(base.glob('[0-9][0-9][0-9]/complete.json')):
        r=json.loads(p.read_text());sid=r['session']
        if digest(p)!=source['receipts'][sid]:raise ValueError('Changed recording adaptation')
        before,after=[r['metrics'][m] for m in ('before','after')]
        ref=before['reference_speaker_seconds']
        if not np.isclose(ref,after['reference_speaker_seconds'],rtol=0,atol=1e-8):raise ValueError('Different scoring regions')
        initial=Path('results/metrics/nsd_full_cohort')/split/p.parent.name/'nsd/summary.json'
        predictions=[json.loads(initial.read_text())['prediction'],json.loads((p.parent/'prediction.json').read_text())]
        checks[sid]={}
        with tempfile.TemporaryDirectory() as tmp:
            work=Path(tmp);rttm,uem=official_reference(sessions[sid],work)
            for state,metric,pred in zip(('before','after'),(before,after),predictions,strict=True):
                measured=nist_score('input',pred,rttm,uem,work)
                if max(abs(metric[k]-v) for k,v in measured.items())>.005001:raise ValueError('NIST mismatch')
                checks[sid][state]=measured
        timing=json.loads((p.parent/'training_epochs.json').read_text())
        label=sid.split('_session',1)[0].removeprefix('overlap_ratio_')
        rows.append(dict(session=sid,condition=label,reference_s=ref,before=before['DER'],after=after['DER'],
            delta_pp=100*(after['DER']-before['DER']),training_s=sum(v['seconds'] for v in timing),
            epochs=len(timing),examples=r['total_training_windows']))
    df=pd.DataFrame(rows)
    if len(df)!=turns['recordings'] or set(df.session)!=set(source['receipts']) or not df.epochs.eq(5).all():
        raise ValueError('Incomplete adaptation cohort')
    den=df.reference_s.sum();weighted=df.reference_s*df.delta_pp
    df['pooled_delta_without_recording_pp']=(weighted.sum()-weighted)/(den-df.reference_s)
    delta=weighted.sum()/den
    if not np.isclose(delta,100*(turns['after_DER']-turns['before_DER'])):raise ValueError('Aggregate changed')
    profile=df.groupby('condition').apply(lambda g:pd.Series({'count':len(g),'before':np.average(g.before,weights=g.reference_s),
        'after':np.average(g.after,weights=g.reference_s)}),include_groups=False).reset_index()
    fig,ax=plt.subplots(figsize=(5.4,2.9),layout='constrained')
    def condition_label(value):
        overlap,sil=value.split('_sil')
        return f'{float(overlap):g}% overlap'+(f' ({sil.replace("_","–")} s gaps)' if float(overlap)==0 else '')
    profile['label']=[condition_label(v) for v in profile.condition]
    for y,r in profile.iterrows():
        ax.plot(100*np.array([r.before,r.after]),[y,y],color='#bbc7c8',lw=2)
    yy=np.arange(len(profile))
    ax.plot(100*profile.before,yy,'o',color='#416779',label='Before adaptation',ms=4.5)
    ax.plot(100*profile.after,yy,'s',color='#a56043',label='After five epochs',ms=4.5)
    ax.set_yticks(yy,profile.label);ax.invert_yaxis();ax.set_xlabel('Diarization error rate (%)');ax.grid(axis='x',alpha=.2)
    fig.legend(*ax.get_legend_handles_labels(),loc='outside lower center',ncols=2,fontsize=8,frameon=False)
    name='libricss_adaptation_by_condition_'+split
    save_figure(fig,name,'Original LibriCSS overlap and silence conditions before and after recording-specific adaptation with a locally trained teacher. Each condition pools its reference speaker time. The same native estimated identity inventory, frame grid and NIST reference are used before and after. All five training epochs are included per recording. The six development conditions share one parent session.',profile)
    fp=base/'failure_all/recording_adaptation.csv';df.to_csv(fp,index=False)
    save(base/'failure_all/condition_effects.json',dict(recordings=len(df),parents=turns['parents'],improved=int(df.delta_pp.lt(0).sum()),
        worsened=int(df.delta_pp.gt(0).sum()),ties=int(df.delta_pp.eq(0).sum()),pooled_delta_pp=delta,
        mean_recording_delta_pp=df.delta_pp.mean(),median_recording_delta_pp=df.delta_pp.median(),total_training_s=df.training_s.sum(),
        lowest_training_s=df.training_s.min(),highest_training_s=df.training_s.max(),figure=name,records_sha256=digest(fp),
        nist=checks,source_sha256=digest(src),turns_sha256=digest(ledger),code_sha256=digest(__file__),scope='Descriptive result for the available local teacher and fixed five-epoch adaptation. '
        'Pooled changes weight reference speaker time. The leave-one-recording-out column is a sensitivity diagnostic. Development has one independent parent.'))


if __name__=='__main__':
    main()
