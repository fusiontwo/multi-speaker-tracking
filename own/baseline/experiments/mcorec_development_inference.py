"""Score actual reference activity on the labeled MCoRec development set with frozen local models."""
from dataclasses import asdict
import gzip
import hashlib
import json
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch

from baselines.beyond_der.data import features
from baselines.beyond_der.model import decode_segments
from baselines.beyond_der.run import load_checkpoint
from evaluation.io import digest,load_audio,read_jsonl
from evaluation.intervals import by_speaker
from evaluation.metrics import diarization,cluster_bootstrap
from evaluation.records import attach_prediction
from experiments.beyond_der_ami_analysis import nist_score
from experiments.mcorec_roster import PROFILES
from experiments.figures import plt,save as save_figure
from scripts.serial_experiments import save

ROOT=Path('results/metrics/mcorec_development_diarization')
FAIL=Path('results/failure_analysis/mcorec_development_diarization')
MANIFEST=Path('results/manifests/sessions.jsonl')


def main():
    ROOT.mkdir(exist_ok=True);FAIL.mkdir(exist_ok=True)
    sessions=[s for s in read_jsonl(MANIFEST) if s['dataset']=='mcorec' and s['split']=='dev']
    if len(sessions)!=25:raise ValueError('Different original development split')
    models={};weights={};torch.manual_seed(2026);torch.set_num_threads(2);torch.backends.mha.set_fastpath_enabled(False)
    for profile in PROFILES:
        ck=Path('checkpoints')/('beyond_der_local_'+profile)/'averaged.pt';weights[profile]=digest(ck)
        net,frontend,meta=load_checkpoint(ck,'cpu');net.eval()
        if len(meta['averaging'])!=10:raise ValueError('Different checkpoint averaging')
        dev=set(meta['training_provenance']['dev_groups']);train=set(meta['training_provenance']['train_groups'])
        if any(s['leakage_group'] in train or s['leakage_group'] not in dev for s in sessions):raise ValueError('Unexpected model selection membership')
        models[profile]=(net,frontend)
    source=dict(weights=weights,seed=2026,manifest_sha256=digest(MANIFEST),driver=digest(__file__),scorer=digest('vendor/dscore/scorelib/md-eval-22.pl'),
        device='cpu',cpu_threads=2,thresholds=dict(activity=.5,existence=.5,turn_miss_recall=.05),split='dev',
        scope='Every native mono central recording on publisher development split. These sessions participated in checkpoint selection. No development sample is a held-out test result.')
    rule=ROOT/'protocol.json'
    if rule.is_file() and json.loads(rule.read_text())!=source:raise ValueError('Changed development protocol')
    save(rule,source);records=[];sources={}
    for s in sessions:
        sid=s['session'];folder=ROOT/sid;folder.mkdir(exist_ok=True);completed=folder/'complete.json'
        if not completed.is_file():
            rec=s['recordings'][0];t=time.perf_counter();w,sr=load_audio(rec)
            if w.shape!=(rec['frames'],1) or sr!=16000:raise ValueError('Unexpected native channel clock')
            x=features(w,sr,models['baseline'][1]);t_front=time.perf_counter()-t
            ledger={};results={}
            with tempfile.TemporaryDirectory() as tmp:
                d=Path(tmp);ref=d/'ref.rttm';uem=d/'score.uem'
                ref.write_text(''.join(f'SPEAKER input 1 {a:.9f} {b-a:.9f} <NA> <NA> {spk} <NA> <NA>\n' for spk,intervals in by_speaker(s['utterances'],s['uem']).items() for a,b in intervals))
                uem.write_text(''.join(f'input 1 {a:.9f} {b:.9f}\n' for a,b in s['uem']))
                for profile,(net,frontend) in models.items():
                    if frontend!=models['baseline'][1]:raise ValueError('Changed model frontend')
                    generator=torch.Generator().manual_seed(int.from_bytes(hashlib.sha256(f'2026|mcorec|{sid}'.encode()).digest()[:8],'little'))
                    t=time.perf_counter()
                    with torch.inference_mode():
                        out=net(x[None],generator=generator)
                        count,turns=decode_segments(out,len(w)/sr,frontend.frame_shift/1000,.5,.5)
                    model_s=time.perf_counter()-t
                    score=diarization(s['utterances'],turns,s['uem'])
                    independent=nist_score('input',{'segments':turns},ref,uem,d)
                    if max(abs(score[k]-v) for k,v in independent.items())>.005001:raise ValueError('NIST component mismatch')
                    rows=attach_prediction(s,rec['recording'],profile,turns,score)
                    outfile=FAIL/f'{sid}_{profile}.jsonl.gz'
                    with gzip.open(outfile.with_suffix('.part'),'wt') as f:
                        for r in rows:f.write(json.dumps(r,ensure_ascii=False,allow_nan=False)+'\n')
                    outfile.with_suffix('.part').replace(outfile)
                    results[profile]=dict(first_stop=count,model_s=model_s,segments=turns)
                    ledger[profile]=dict(profile=profile,first_stop=count,model_s=model_s,nist=independent,turns=len(rows),
                        record_path=str(outfile),record_sha256=digest(outfile),**score)
            save(folder/'predictions.json',results);save(completed,dict(session=sid,profiles=ledger,protocol_sha256=digest(rule),
                 audio_sha256=digest(rec['audio_paths'][0]),audio_s=len(w)/sr,frontend_s=t_front,predictions_sha256=digest(folder/'predictions.json')))
        native=json.loads(completed.read_text())
        if native['protocol_sha256']!=digest(rule) or digest(folder/'predictions.json')!=native['predictions_sha256']:raise ValueError('Changed native evidence')
        for key,v in native['profiles'].items():
            if digest(v['record_path'])!=v['record_sha256']:raise ValueError('Changed per-turn scores')
            records.append(dict(session=sid,profile=key,first_stop=v['first_stop'],ref_count=v['reference_count'],turns=v['turns'],
                audio_s=native['audio_s'],frontend_s=native['frontend_s'],model_s=v['model_s'],JER=v['JER'],**v['nist']))
        sources[sid]=digest(completed);print('verified',sid,flush=True)
    table=pd.DataFrame(records);path=ROOT/'sessions.csv';table.to_csv(path,index=False)
    result=[];groups=[];labels=['TA','TA hybrid α=1','TA hybrid α=2','EDA']
    for profile in PROFILES:
        sub=table[table.profile==profile];den=sub.reference_speaker_seconds.sum()
        kinds={k:sub[k].sum()/den for k in ('miss_seconds','false_alarm_seconds','confusion_seconds')}
        result.append(dict(profile=profile,DER=sum(kinds.values()),components=kinds,mean_session_JER=sub.JER.mean(),
                           first_stop_MAE=(sub.first_stop-sub.ref_count).abs().mean(),RTF=(sub.model_s.sum()+sub.frontend_s.sum())/sub.audio_s.sum(),referenced_turns=int(sub.turns.sum())))
        for s in sessions:
            with gzip.open(FAIL/f"{s['session']}_{profile}.jsonl.gz",'rt') as f:
                rr=[json.loads(l) for l in f]
            for r in rr:
                if r['prediction_status']=='scored':
                    groups.append(dict(session=s['session'],profile=profile,miss=int(r['utterance_level_miss']),overlap=r['overlap_ratio']>0))
    frame=pd.DataFrame(groups);fig,ax=plt.subplots(figsize=(6.05,2.65),layout='constrained');points=[]
    for i,(overlap,label,color) in enumerate([(False,'No overlap','#457c83'),(True,'Any overlap','#9a5238')]):
        for k,profile in enumerate(PROFILES):
            group=frame[(frame.profile==profile)&(frame.overlap==overlap)];v=cluster_bootstrap(group.to_dict('records'),'miss')
            points.append(dict(profile=profile,overlap=overlap,**v));y=k+(i-.5)*.22
            ax.hlines(y,100*v['ci_low'],100*v['ci_high'],color=color);ax.scatter(100*v['mean'],y,s=19,color=color,marker=['o','D'][i],label=label if k==0 else None)
    ax.set(yticks=range(4),yticklabels=labels,xlabel='Utterance miss rate (%)');ax.invert_yaxis();ax.grid(axis='x',alpha=.18)
    fig.legend(loc='outside lower center',ncol=2,frameon=False,fontsize=7)
    name='mcorec_development_turn_misses'
    save_figure(fig,name,'Speaker-mapped activity recall below 5% defines an utterance miss on MCoRec development audio. Points pool utterances by any reference overlap and intervals resample 25 sessions. All four locally fitted diarizers used these development sessions for checkpoint selection. Inference takes only the native mono microphone. Timed reference speech is unavailable for the public test split.',pd.DataFrame(points))
    save(ROOT/'summary.json',dict(recordings=len(sources),conditions=len(records),profiles=result,turn_records=len(frame),
        receipts=sources,figure=name,table_sha256=digest(path),figure_table_sha256=digest(Path('results/tables')/(name+'.csv')),rule_sha256=digest(rule),scope=source['scope']))


if __name__=='__main__':main()
