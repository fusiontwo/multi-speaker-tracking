"""Paired error accounting, descriptive plots and auditable recovery/harm tables."""
import argparse
import csv
from collections import Counter
import html
import json
from pathlib import Path

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import numpy as np

from common import *
from evaluate import cpwer,diar_metrics,token_recall


def csv_out(path,rows):
    if not rows:return
    fields=list(dict.fromkeys(k for r in rows for k in r))
    with Path(path).open('w',newline='',encoding='utf-8-sig') as f:
        w=csv.DictWriter(f,fieldnames=fields);w.writeheader();w.writerows(rows)


def aggregate(rows):
    if not rows:return None
    n=sum(r['metrics']['n_words'] for r in rows)
    return dict(turns=len(rows),n_words=n,wer=sum(r['metrics']['errors'] for r in rows)/max(n,1),
                deletion_rate=sum(r['metrics']['deletions'] for r in rows)/max(n,1),
                empty=sum(r['metrics']['empty'] for r in rows),success=sum(r['metrics']['success'] for r in rows),
                asr_seconds=sum(r['asr']['seconds'] for r in rows),
                enhancement_seconds=sum(r.get('enhancement_seconds',0) for r in rows),
                vad_seconds=sum(r.get('vad_seconds',0) for r in rows))


def savefig(fig,name):
    fig.savefig(OUT/'plots'/f'{name}.png',dpi=170,bbox_inches='tight')
    fig.savefig(OUT/'plots'/f'{name}.pdf',bbox_inches='tight');plt.close(fig)


def main():
    (OUT/'plots').mkdir(exist_ok=True);(OUT/'tables').mkdir(exist_ok=True)
    base=[read(p) for p in sorted((OUT/'e1').glob('yeti_*.json'))]
    spatial=[read(p) for p in sorted((OUT/'e2').glob('yeti_*.json'))] if (OUT/'e2').exists() else []
    rows=base+spatial;reference=refs();actions=['dry']+[f'mic_{i:02d}' for i in range(1,17)]
    actions += [a for a in ('gt_das16','gt_gss16') if any(r['action']==a for r in spatial)]
    clean=[r for r in rows if r['clean_reference']]
    summaries=[]
    for scope,subset in [('all_reference',rows),('clean_reference',clean)]:
        for action in actions:
            a=[r for r in subset if r['action']==action]
            if a:summaries.append(dict(scope=scope,action=action,**aggregate(a)))
        oracle=[]
        for uid in sorted({r['utterance_id'] for r in subset}):
            choices=[r for r in subset if r['utterance_id']==uid and r['action'].startswith('mic_')]
            if len(choices)==16:oracle.append(min(choices,key=lambda r:r['metrics']['errors']))
        if oracle:summaries.append(dict(scope=scope,action='oracle_best_mic',**aggregate(oracle),
                                        search_asr_seconds=sum(r['asr']['seconds'] for r in subset if r['action'].startswith('mic_'))))
    csv_out(OUT/'tables/utterance_metrics.csv',[dict(utterance_id=r['utterance_id'],output=r['output'],role=r['role'],
                clean_reference=r['clean_reference'],action=r['action'],asr_seconds=r['asr']['seconds'],
                enhancement_seconds=r.get('enhancement_seconds',0),**r['metrics']) for r in rows])
    csv_out(OUT/'tables/asr_summary.csv',summaries)
    per_speaker=[]
    for scope,subset in [('all_reference',rows),('clean_reference',clean)]:
        for output in range(1,11):
            for action in actions:
                group=[r for r in subset if r['output']==output and r['action']==action]
                if group:per_speaker.append(dict(scope=scope,output=output,action=action,**aggregate(group)))
    csv_out(OUT/'tables/per_speaker_asr.csv',per_speaker)
    heat=np.full((10,len(actions)),np.nan);support=[]
    for i in range(10):
        for j,action in enumerate(actions):
            a=[r for r in rows if r['output']==i+1 and r['action']==action]
            if a:heat[i,j]=aggregate(a)['wer']*100
        support.append(sum(t['output_speaker_number']==i+1 and not t['clean_reference'] for t in reference))
    fig,ax=plt.subplots(figsize=(15,6));im=ax.imshow(heat,aspect='auto',cmap='YlOrRd',vmin=0,vmax=max(30,np.nanmax(heat)))
    ax.set(xticks=np.arange(len(actions)),xticklabels=actions,yticks=np.arange(10),
           yticklabels=[f'S{i+1}'+('*' if support[i] else '') for i in range(10)],ylabel='Output speaker',
           title='E1/E2: Complete-turn WER (%) — all references; * includes uncertain turns')
    plt.setp(ax.get_xticklabels(),rotation=65,ha='right')
    for i in range(10):
        for j in range(len(actions)):
            if np.isfinite(heat[i,j]):ax.text(j,i,f'{heat[i,j]:.1f}',ha='center',va='center',fontsize=7)
    fig.colorbar(im,ax=ax);savefig(fig,'speaker_channel_wer')
    # Paired speaker results; clean panel naturally excludes S8, whose only full turn has an inaudible tag.
    fig,ax=plt.subplots(figsize=(12,5));width=.23;positions=np.arange(10)
    comparison=['dry','mic_01']+(['gt_gss16'] if 'gt_gss16' in actions else [])
    for j,action in enumerate(comparison):
        ax.bar(positions+(j-1)*width,heat[:,actions.index(action)],width,label=action)
    ax.set(xticks=positions,xticklabels=[f'S{i+1}' for i in range(10)],ylabel='WER (%)',title='Dry source vs recorded speech (all-reference diagnostic)')
    ax.legend();savefig(fig,'dry_vs_recorded')
    mic1={r['utterance_id']:r for r in clean if r['action']=='mic_01'}
    changes=[];harm=[];rank=[]
    for action in actions[1:]:
        a=[r for r in clean if r['action']==action and r['utterance_id'] in mic1]
        recovered=sum(not mic1[r['utterance_id']]['metrics']['success'] and r['metrics']['success'] for r in a)
        damaged=sum(mic1[r['utterance_id']]['metrics']['success'] and not r['metrics']['success'] for r in a)
        changes.append(dict(action=action,recovered=recovered,damaged=damaged,net=recovered-damaged,
                            error_reduction=sum(mic1[r['utterance_id']]['metrics']['errors']-r['metrics']['errors'] for r in a)))
        for r in a:
            b=mic1[r['utterance_id']];delta=b['metrics']['errors']-r['metrics']['errors']
            record=dict(utterance_id=r['utterance_id'],output=r['output'],action=action,baseline_wer=b['metrics']['wer'],
                        action_wer=r['metrics']['wer'],error_reduction=delta,reference=r['metrics']['reference'],
                        baseline_text=b['asr']['text'],action_text=r['asr']['text'],oracle_timing=True,
                        oracle_activity=action=='gt_gss16',asr_seconds=r['asr']['seconds'],enhancement_seconds=r.get('enhancement_seconds',0))
            if delta>0:rank.append(record)
            if delta<0:harm.append(record)
    rank.sort(key=lambda r:r['error_reduction'],reverse=True);harm.sort(key=lambda r:r['error_reduction'])
    csv_out(OUT/'tables/recovery_harm_real.csv',changes);csv_out(OUT/'tables/ranked_recoverable_failures.csv',rank)
    csv_out(OUT/'tables/newly_damaged_real.csv',harm)
    fig,ax=plt.subplots(figsize=(12,4));xx=np.arange(len(changes))
    ax.bar(xx-.18,[r['recovered'] for r in changes],.36,label='Recovered to WER <=20%')
    ax.bar(xx+.18,[-r['damaged'] for r in changes],.36,label='Newly damaged below success threshold')
    ax.set(xticks=xx,xticklabels=[r['action'] for r in changes],ylabel='Turns',title='Paired recovery and harm vs Mic 1 — 15 clean-reference turns')
    plt.setp(ax.get_xticklabels(),rotation=65,ha='right');ax.legend();savefig(fig,'recovery_harm_real')
    predicted={}
    ref_text={sp:' '.join(t['text'] for t in reference if t['speaker']==sp) for sp in sorted({r['speaker'] for r in reference})}
    real_activity=[];source_activity=[]
    for name,target in [('reference_recording_estimated.rttm',real_activity),('reference_playback.rttm',source_activity)]:
        for line in (RUN/'ground_truth'/name).read_text().splitlines():
            p=line.split();s=float(p[3]);target.append(dict(speaker=p[7],start=s,end=s+float(p[4])))
    vad_rows=[];reference_by_id={r['utterance_id']:r for r in reference}
    for row in base:
        ref=reference_by_id[row['utterance_id']]
        dry=row['action']=='dry';offset=ref['playback_start'] if dry else ref['start']
        grid=np.arange(0,row['duration'],.01);truth=np.zeros(len(grid),bool);detected=np.zeros(len(grid),bool)
        for s in source_activity if dry else real_activity:
            if s['speaker']==ref['speaker']:truth|=(grid>=s['start']-offset)&(grid<s['end']-offset)
        for s in row['vad']:detected|=(grid>=s['start'])&(grid<s['end'])
        coverage=float((truth&detected).sum()/max(truth.sum(),1))
        vad_rows.append(dict(utterance_id=row['utterance_id'],output=row['output'],action=row['action'],
                             speech_coverage=coverage,missed_utterance_coverage50=coverage<.5,
                             fine_speech_missed_seconds=float((truth&~detected).sum()/100),
                             false_detection_seconds=float((~truth&detected).sum()/100),
                             caveat='GT-cut diagnostic; estimated RTTM, no collar; VAD was not used to gate ASR.'))
    csv_out(OUT/'tables/vad_utterance_diagnostics.csv',vad_rows)
    for name,truth,duration in [('diarization',real_activity,read(RUN/'completion_summary.json')['recorded_seconds']),
                                ('source_diarization',source_activity,read(RUN/'completion_summary.json')['playback_seconds'])]:
        path=OUT/name/'full.json'
        if path.exists():
            d=read(path);predicted[name]=dict(seconds=d['seconds'],collar0=diar_metrics(truth,d['segments'],duration),
                                           collar100ms=diar_metrics(truth,d['segments'],duration,.1))
    diagnostic=[]
    for action in ('pred_raw','pred_gss16'):
        path=OUT/'e2'/f'{action}_full.json'
        if not path.exists():continue
        x=read(path);words=x['words'];streams={sp:' '.join(w['word'] for w in sorted(words,key=lambda w:w['start']) if w['speaker']==sp)
                                             for sp in sorted({w['speaker'] for w in words})}
        predicted[action]=dict(seconds=x['seconds'],cpwer=cpwer(ref_text,streams))
        mapping=predicted['diarization']['collar0']['mapping'];segments=x['diarization']['segments']
        for row in reference:
            interval=[a for a in real_activity if a['speaker']==row['speaker'] and a['start']>=row['start']-.05 and a['end']<=row['end']+.05]
            speech=sum(a['end']-a['start'] for a in interval)
            # Coverage is computed on a union mask, avoiding double counting overlapping predictions.
            lo,hi=row['start'],row['end'];grid=np.arange(lo,hi,.01);gt=np.zeros(len(grid),bool);any_pred=np.zeros(len(grid),bool);own=np.zeros(len(grid),bool)
            for s in interval:gt|=(grid>=s['start'])&(grid<s['end'])
            for s in segments:
                mask=(grid>=s['start'])&(grid<s['end']);any_pred|=mask
                if mapping.get(s['speaker'])==row['speaker']:own|=mask
            cov=float((gt&any_pred).sum()/max(gt.sum(),1));assigned=float((gt&own).sum()/max(gt.sum(),1))
            selected=[w for w in words if lo<=.5*(w['start']+w['end'])<hi and mapping.get(w['speaker'])==row['speaker']]
            text=' '.join(w['word'] for w in sorted(selected,key=lambda w:w['start']));s=score(row['text'],text)
            unassigned=[w for w in words if lo<=.5*(w['start']+w['end'])<hi]
            agnostic=score(row['text'],' '.join(w['word'] for w in sorted(unassigned,key=lambda w:w['start'])))
            kind='speech_detection_miss' if cov<.5 else 'speaker_attribution_miss' if assigned<.5 else 'recognition_error' if not s['success'] else 'success'
            diagnostic.append(dict(action=action,utterance_id=row['utterance_id'],output=row['output_speaker_number'],
                                   clean_reference=row['clean_reference'],union_activity_coverage=cov,assigned_activity_coverage=assigned,
                                   speaker_agnostic_gt_window_wer=agnostic['wer'],speaker_agnostic_gt_window_text=agnostic['hypothesis'],
                                   failure_type=kind,scope='diagnostic GT-time/identity matching; whole-stream cpWER accounts for all insertions',**s))
    csv_out(OUT/'tables/predicted_failure_taxonomy.csv',diagnostic)
    dump(OUT/'real_results.json',dict(asr=summaries,recovery_harm=changes,predicted=predicted,
                                     caveat='One room/session, fixed voices/devices/positions; GT times estimated. No real-data clean source-image SI-SDR.'))
    syn=[read(p) for p in sorted((OUT/'e3').glob('*__*.json'))] if (OUT/'e3').exists() else []
    synthetic={}
    if syn:
        methods=['mic01','fixed_front_das16','pred_gss16','oracle_target_das16','oracle_target_mvdr16']
        curves=[];changes=[];added=[];isolated=[];ranked_syn=[];harm_syn=[]
        for r in syn:
            if r['condition']=='B_only':isolated.append(dict(scene=r['scene'],output=r['b_output'],action=r['action'],**r['target']))
        for action in methods:
            for level in (-3,-9,-15):
                mix=[r for r in syn if r['action']==action and r['condition']=='overlap' and r['level_db']==level]
                noise=[r for r in syn if r['action']==action and r['condition']=='noise_control' and r['level_db']==level]
                if not mix:continue
                curves.append(dict(action=action,level_db=level,n=len(mix),
                                   target_token_recall=float(np.mean([r['target']['token_recall'] for r in mix])),
                                   lexical_recovery_rate=float(np.mean([r['target']['lexical_recovered'] for r in mix])),
                                   timed_lexical_recovery_rate=float(np.mean([r['target']['timed_lexical_recovered'] for r in mix])),
                                   noise_false_lexical_rate=float(np.mean([r['target']['lexical_false_detection'] for r in noise])) if noise else None,
                                   mean_action_seconds=float(np.mean([r['asr_seconds']+r['enhancement_seconds']+r['diarization_seconds'] for r in mix]))))
        baselines={r['scene']:r for r in syn if r['action']=='mic01'}
        strong={r['scene']:r for r in syn if r['action']=='pred_gss16'}
        remaining=[]
        for r in syn:
            if r['action']!='oracle_target_mvdr16' or r['condition']!='overlap':continue
            b=strong[r['scene']]
            if b['target']['lexical_recovered']:continue
            remaining.append(dict(scene=r['scene'],a_output=r['a_output'],b_output=r['b_output'],level_db=r['level_db'],
                onset=r['onset'],target=r['target']['text'],predicted_speakers=b['diarization']['predicted_speakers'],
                strong_recall=b['target']['token_recall'],oracle_recall=r['target']['token_recall'],
                strong_text=' | '.join(t['text'] for t in b['outputs']),oracle_text=' | '.join(t['text'] for t in r['outputs']),
                diagnosis='only_one_candidate' if b['diarization']['predicted_speakers']==1 else 'candidate_present_recognition_error'))
        remaining.sort(key=lambda r:(r['level_db'],r['a_output'],r['b_output'],r['onset']))
        csv_out(OUT/'tables/strong_baseline_remaining_failures.csv',remaining)
        for action in methods[1:]:
            compare=[r for r in syn if r['action']==action and r['condition']=='overlap' and r['scene'] in baselines]
            changes.append(dict(action=action,n=len(compare),
                recovered=sum(not baselines[r['scene']]['target']['lexical_recovered'] and r['target']['lexical_recovered'] for r in compare),
                damaged=sum(baselines[r['scene']]['target']['lexical_recovered'] and not r['target']['lexical_recovered'] for r in compare)))
            for r in compare:
                b=baselines[r['scene']]
                item=dict(scene=r['scene'],action=action,a_output=r['a_output'],b_output=r['b_output'],
                          level_db=r['level_db'],onset=r['onset'],target=r['target']['text'],
                          baseline_recall=b['target']['token_recall'],action_recall=r['target']['token_recall'],
                          recall_gain=r['target']['token_recall']-b['target']['token_recall'],
                          baseline_text=' | '.join(t['text'] for t in b['outputs']),
                          action_text=' | '.join(t['text'] for t in r['outputs']),
                          oracle_known_target=r['oracle_known_target'],
                          action_seconds=r['asr_seconds']+r['enhancement_seconds']+r['diarization_seconds'])
                if not b['target']['lexical_recovered'] and r['target']['lexical_recovered']:ranked_syn.append(item)
                if b['target']['lexical_recovered'] and not r['target']['lexical_recovered']:harm_syn.append(item)
        scenes={s['id']:s for s in read(OUT/'synthetic/scenes.json')}
        for r in syn:
            if not r['action'].startswith('oracle_target') or r['scene'] not in baselines:continue
            b=baselines[r['scene']];scene=scenes[r['scene']]
            reference={t['speaker']:t['text'] for t in scene['references']}
            streams={'base_'+t['stream']:t['text'] for t in b['outputs']}
            streams.update({'extra_'+t['stream']:t['text'] for t in r['outputs']})
            extra=cpwer(reference,streams)
            added.append(dict(scene=r['scene'],condition=r['condition'],action=r['action'],
                              baseline_cpwer=b['cpwer']['cpwer'],append_cpwer=extra['cpwer'],
                              error_reduction=b['cpwer']['errors']-extra['errors'],
                              extra_stream_insertions=extra['extra_stream_insertions']))
        csv_out(OUT/'tables/overlap_recall.csv',curves);csv_out(OUT/'tables/recovery_harm_synthetic.csv',changes)
        presenter_pairs=[];presenter_summary=[]
        for method in ('fixed_front_das16','pred_gss16'):
            for condition in ('overlap','noise_control'):
                group=[r for r in syn if r['action']==method and r['condition']==condition]
                pairs=[]
                for r in group:
                    b=baselines[r['scene']]
                    a0=next(s for s in b['cpwer']['per_speaker'] if s['speaker']=='A')
                    a1=next(s for s in r['cpwer']['per_speaker'] if s['speaker']=='A')
                    pairs.append(dict(scene=r['scene'],action=method,condition=condition,
                        baseline_wer=a0['wer'],action_wer=a1['wer'],error_reduction=a0['errors']-a1['errors'],
                        baseline_text=a0['hypothesis'],action_text=a1['hypothesis'],reference=a0['reference']))
                presenter_pairs+=pairs
                presenter_summary.append(dict(action=method,condition=condition,n=len(pairs),
                    fewer_errors=sum(r['error_reduction']>0 for r in pairs),more_errors=sum(r['error_reduction']<0 for r in pairs),
                    unchanged=sum(r['error_reduction']==0 for r in pairs),net_error_reduction=sum(r['error_reduction'] for r in pairs)))
        csv_out(OUT/'tables/presenter_recovery_harm.csv',presenter_pairs)
        csv_out(OUT/'tables/presenter_recovery_harm_summary.csv',presenter_summary)
        ranked_syn.sort(key=lambda r:(r['recall_gain'],-r['action_seconds']),reverse=True)
        csv_out(OUT/'tables/ranked_synthetic_recoveries.csv',ranked_syn)
        csv_out(OUT/'tables/newly_damaged_synthetic.csv',harm_syn)
        csv_out(OUT/'tables/isolated_audience_controls.csv',isolated);csv_out(OUT/'tables/append_target_stream_cost.csv',added)
        whole=[]
        for method in methods:
            for condition in ('A_only','B_only','overlap','noise_control'):
                group=[r for r in syn if r['action']==method and r['condition']==condition]
                if not group:continue
                refs_n=sum(r['cpwer']['n_words'] for r in group)
                ar=[next(t for t in r['cpwer']['per_speaker'] if t['speaker']=='A') for r in group if r['a_output'] is not None]
                br=[next(t for t in r['cpwer']['per_speaker'] if t['speaker']=='B') for r in group if r['condition'] in ('B_only','overlap')]
                whole.append(dict(action=method,condition=condition,n=len(group),
                                  cpwer=sum(r['cpwer']['errors'] for r in group)/max(refs_n,1),
                                  presenter_wer=sum(t['errors'] for t in ar)/max(sum(t['n_words'] for t in ar),1) if ar else None,
                                  audience_wer=sum(t['errors'] for t in br)/max(sum(t['n_words'] for t in br),1) if br else None,
                                  target_only_method=method.startswith('oracle_target'),
                                  note='Target-only stream is not a full two-speaker system; see append_target_stream_cost.csv'))
        csv_out(OUT/'tables/synthetic_whole_stream.csv',whole)
        absent=[]
        for method in methods:
            group=[r for r in syn if r['action']==method and r['condition']=='noise_control']
            if not group:continue
            absent.append(dict(action=method,n=len(group),
                false_target_lexical_rate=float(np.mean([r['target']['lexical_false_detection'] for r in group])),
                extra_output_stream_rate=float(np.mean([len(r['outputs'])>1 for r in group])),
                nonempty_output_rate=float(np.mean([any(normalize(t['text']) for t in r['outputs']) for r in group])),
                mean_output_words=float(np.mean([sum(len(normalize(t['text']).split()) for t in r['outputs']) for r in group])),
                interpretation='Oracle target output when B absent: nonempty speech is leakage/hallucination risk if appended; fixed baselines must still transcribe A.'))
        csv_out(OUT/'tables/absence_controls.csv',absent)
        fig,axes=plt.subplots(1,2,figsize=(12,4));xx=np.arange(len(changes))
        axes[0].bar(xx-.18,[r['recovered'] for r in changes],.36,label='B newly recovered')
        axes[0].bar(xx+.18,[-r['damaged'] for r in changes],.36,label='B newly missed')
        axes[0].set(xticks=xx,xticklabels=[r['action'] for r in changes],ylabel='Scenes',title='Target lexical success changes vs Mic 1')
        ps=[r for r in presenter_summary if r['condition']=='overlap'];xx=np.arange(len(ps))
        axes[1].bar(xx-.18,[r['fewer_errors'] for r in ps],.36,label='A fewer word errors')
        axes[1].bar(xx+.18,[-r['more_errors'] for r in ps],.36,label='A more word errors')
        axes[1].set(xticks=xx,xticklabels=[r['action'] for r in ps],ylabel='Scenes',title='Presenter changes: full-output methods')
        for ax in axes:plt.setp(ax.get_xticklabels(),rotation=25,ha='right');ax.legend(fontsize=8)
        fig.tight_layout();savefig(fig,'recovery_harm_synthetic')
        fig,axes=plt.subplots(1,2,figsize=(12,4))
        for action in methods:
            a=sorted([r for r in curves if r['action']==action],key=lambda r:r['level_db'])
            if not a:continue
            style='--' if action.startswith('oracle') else '-'
            axes[0].plot([r['level_db'] for r in a],[r['lexical_recovery_rate'] for r in a],style,marker='o',label=action)
            axes[1].plot([r['level_db'] for r in a],[r['noise_false_lexical_rate'] for r in a],style,marker='o',label=action)
        axes[0].set(xlabel='B/A observed component level (dB)',ylabel='Target lexical recovery rate',ylim=(-.03,1.03),title='Synthetic short audience phrases')
        axes[1].set(xlabel='Paired overlap condition level (dB)',ylabel='False target lexical detection rate',ylim=(-.03,1.03),title='False target-phrase matches: B absent')
        axes[1].text(.5,.45,'Zero target-phrase matches does not mean zero extra words.\nKnown-target filters still output residual presenter speech;\nsee append_target_stream_cost.csv.',transform=axes[1].transAxes,ha='center',fontsize=9)
        for ax in axes:ax.set_xticks([-15,-9,-3])
        axes[0].legend(fontsize=7);axes[1].legend(fontsize=7);savefig(fig,'overlap_recall_and_false_detections')
        fig,axes=plt.subplots(1,2,figsize=(9,5))
        for ax,method in zip(axes,('pred_gss16','oracle_target_mvdr16')):
            matrix=np.zeros((8,3))
            for i,sp in enumerate(range(3,11)):
                for j,level in enumerate((-3,-9,-15)):
                    group=[r for r in syn if r['condition']=='overlap' and r['action']==method and r['b_output']==sp and r['level_db']==level]
                    matrix[i,j]=np.mean([r['target']['lexical_recovered'] for r in group]) if group else np.nan
            im=ax.imshow(matrix,vmin=0,vmax=1,cmap='YlGn',aspect='auto')
            ax.set(xticks=range(3),xticklabels=['-3','-9','-15'],yticks=range(8),yticklabels=[f'S{x}' for x in range(3,11)],
                   xlabel='B/A component level (dB)',title=method)
            for i in range(8):
                for j in range(3):ax.text(j,i,f'{matrix[i,j]*100:.0f}%',ha='center',va='center')
        fig.suptitle('Target lexical recovery: four repeated scenes per cell, one phrase per speaker')
        fig.tight_layout();savefig(fig,'audience_overlap_recovery')
        rows_syn=[]
        for r in syn:
            row=dict(scene=r['scene'],condition=r['condition'],action=r['action'],a_output=r['a_output'],b_output=r['b_output'],level_db=r['level_db'],onset=r['onset'],
                     asr_seconds=r['asr_seconds'],enhancement_seconds=r['enhancement_seconds'],diarization_seconds=r['diarization_seconds'],
                     cpwer=r['cpwer']['cpwer'],predicted_speakers=r['diarization']['predicted_speakers'])
            row.update({k:r['target'].get(k) for k in ('token_recall','timed_token_recall','lexical_recovered','lexical_false_detection')})
            rows_syn.append(row)
        csv_out(OUT/'tables/synthetic_actions.csv',rows_syn)
        synthetic=dict(curves=curves,recovery_harm=changes,actions_completed=len(syn),
                       mixed_scene_count=96,absence_control_count=96,
                       caution='Repeated mixtures of 2 presenter clips and 8 audience clips; not independent real overlaps. Lexical recall is not identity accuracy. Oracle filters use known target calibration.')
        dump(OUT/'synthetic_results.json',synthetic)
    print(json.dumps(dict(real_asr=[s for s in summaries if s['scope']=='clean_reference' and s['action'] in ('dry','mic_01','gt_gss16','oracle_best_mic')],
                          predicted={k:v.get('cpwer',{}).get('cpwer') for k,v in predicted.items()},synthetic=synthetic),ensure_ascii=False,indent=2))


if __name__=='__main__':main()
